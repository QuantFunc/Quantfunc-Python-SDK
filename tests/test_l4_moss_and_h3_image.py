"""L4 unit & mutation tests for MiniMax-H3-Image & MOSS-Image pipelines, CLI, examples, and M_SDK_13b."""

from __future__ import annotations

import ctypes
import importlib.util
import inspect
import json
import math
import struct
import sys
import textwrap
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from conftest import FakeQFLib
from test_minimax_h3_vae import _build_synthetic_vae_checkpoint
from test_minimax_h3_vae_native import MockVaeEngineLib

import quantfunc
import quantfunc.cli as cli
import quantfunc.models.base as base_mod
import quantfunc.models.minimax_h3_vae as minimax_h3_vae_mod
import quantfunc.native.loader as loader_mod
import quantfunc.pipelines.minimax_h3_image as h3_img_pipe_mod
from quantfunc.models.minimax_h3_image import QuantFuncMiniMaxH3ImageTransformer2DModel
from quantfunc.models.minimax_h3_vae import QuantFuncMiniMaxH3VideoVAE
from quantfunc.models.moss_image import QuantFuncMOSSImageTransformer2DModel
from quantfunc.native import capi
from quantfunc.pipelines._common import resolve_pipeline_execution_device
from quantfunc.pipelines.minimax_h3_image import (
    QuantFuncMiniMaxH3ImagePipeline,
    build_h3_image_sigmas,
    load_minimax_h3_image_pipeline,
)
from quantfunc.pipelines.moss_image import (
    MOSS_CHAT_TEMPLATE,
    MOSS_EDIT_FORMATS,
    MOSS_IMAGE_DEFAULT_GUIDANCE_SCALE,
    MOSS_IMAGE_DEFAULT_SHIFT,
    MOSS_IMAGE_DEFAULT_STEPS,
    QuantFuncMOSSImagePipeline,
    build_moss_image_sigmas,
    decode_moss_image_latent,
    encode_moss_image_latent,
    load_moss_image_pipeline,
)
from quantfunc.pipelines.serving import ServingPipeline
from quantfunc.sampling.res_multistep import FlowMatchResMultistepScheduler
from quantfunc.sampling.sigmas import build_linear_sigmas, interpolate_anchor_sigmas

REPO_ROOT = Path(__file__).resolve().parent.parent


def _write_safetensors(
    path: Path,
    tensors: dict[str, tuple[list[int], str, bytes]],
    metadata: dict[str, str] | None = None,
) -> Path:
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = dict(metadata)
    payload = bytearray()
    offset = 0
    for key, (shape, dtype, raw) in tensors.items():
        header[key] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + len(raw)],
        }
        payload.extend(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        fh.write(bytes(payload))
    return path


def _make_h3_image_ckpt(path: Path, *, pdd_steps: int = 6) -> Path:
    raw = struct.pack("<2f", 1.0, 2.0)
    return _write_safetensors(
        path,
        {
            "final_layer.video_out.weight": ([pdd_steps * 96, 128], "F32", raw),
            "video_patch_proj.weight": ([128, 96], "F32", raw),
        },
    )


def _make_moss_ckpt(path: Path, *, in_channels: int = 128, latent_channels: int = 128) -> Path:
    raw = struct.pack("<2f", 1.0, 2.0)
    return _write_safetensors(
        path,
        {
            "model.diffusion_model.video_embedder.weight": ([3072, in_channels], "F32", raw),
            "model.diffusion_model.final_linear_video.weight": ([latent_channels, 3072], "F32", raw),
        },
    )


def _load_example_module(filename: str) -> Any:
    ex_path = REPO_ROOT / "examples" / filename
    spec = importlib.util.spec_from_file_location(f"_test_ex_{Path(filename).stem}", ex_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ── Test 12 + M_SDK_13b: MiniMax-H3-Image pipeline, sigmas & T=1 VAE routes ───


def test_h3_image_pipeline_sigmas_loader_and_t1_vae(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdd_anchors = (1.0, 0.85, 0.70, 0.50, 0.30, 0.15, 0.0)

    # (a) build_h3_image_sigmas across 1/4/6/8/12/20 steps & empty pdd_sigmas
    def _assert_6_step_anchors_match() -> None:
        s6 = build_h3_image_sigmas(6, pdd_sigmas=pdd_anchors)
        assert len(s6) == 7
        max_diff = max(abs(a - b) for a, b in zip(s6, pdd_anchors, strict=True))
        assert max_diff < 1e-6, f"6-step anchor mismatch max_diff={max_diff}"

    _assert_6_step_anchors_match()
    for steps in (1, 4, 8, 12, 20):
        got = build_h3_image_sigmas(steps, pdd_sigmas=pdd_anchors)
        expected = interpolate_anchor_sigmas(steps, pdd_anchors, shift=1.0)
        assert len(got) == steps + 1
        assert got[0] == pytest.approx(1.0)
        assert got[-1] == pytest.approx(0.0)
        assert max(abs(a - b) for a, b in zip(got, expected, strict=True)) < 1e-6

    assert build_h3_image_sigmas(1, pdd_sigmas=()) == build_linear_sigmas(1, shift=1.0)
    assert build_h3_image_sigmas(4, pdd_sigmas=None) == build_linear_sigmas(4, shift=1.0)

    for bad_steps in (0, -1, True, 1.5, "6"):
        with pytest.raises(ValueError):
            build_h3_image_sigmas(bad_steps)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        build_h3_image_sigmas(6, pdd_sigmas="not_a_seq")  # type: ignore[arg-type]

    # Mutation M_SDK_13b: mutating build_h3_image_sigmas interpolation to shift=3.0 MUST turn assertion RED
    orig_interp = h3_img_pipe_mod.interpolate_anchor_sigmas
    with monkeypatch.context() as mp:
        mp.setattr(
            h3_img_pipe_mod,
            "interpolate_anchor_sigmas",
            lambda num_steps, anchors, *, shift=1.0: orig_interp(num_steps, anchors, shift=3.0),
        )
        with pytest.raises((AssertionError, pytest.fail.Exception)):
            _assert_6_step_anchors_match()
    _assert_6_step_anchors_match()

    # (b) load_minimax_h3_image_pipeline + prompt / prompt_embeds / image edit / PyTorch T=1 VAE (1024 & 1008)
    from PIL import Image

    ckpt = _make_h3_image_ckpt(tmp_path / "minimax_h3_image_w4a8.safetensors", pdd_steps=6)
    vae_ckpt, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "minimax_h3_vae.safetensors",
        arch="sol",
        num_layers=1,
        dim=256,
        heads=4,
        dim_head=64,
        ffn_dim=512,
        convrot_groupsize=256,
    )

    seen_prompts: list[str] = []

    class _FakeH3Tokenizer:
        def __call__(self, text: str, return_tensors: str = "pt", **kw: Any) -> dict[str, Any]:
            del return_tensors, kw
            seen_prompts.append(text)
            return {
                "input_ids": torch.ones((1, 5), dtype=torch.long),
                "attention_mask": torch.ones((1, 5), dtype=torch.long),
                "text_token_tags": torch.tensor([1, 0, 0, 0, 1], dtype=torch.long),
            }

    class _FakeH3TextEncoder:
        def __call__(self, input_ids: torch.Tensor, **kw: Any) -> Any:
            del kw
            return SimpleNamespace(
                last_hidden_state=torch.ones((int(input_ids.shape[0]), int(input_ids.shape[1]), 5120), dtype=torch.float32) * 0.05
            )

    lib = FakeQFLib()
    pipe = load_minimax_h3_image_pipeline(
        ckpt,
        vae_path=vae_ckpt,
        text_encoder=_FakeH3TextEncoder(),
        tokenizer=_FakeH3Tokenizer(),
        torch_dtype=torch.float32,
        lib=lib,
    )
    assert isinstance(pipe, QuantFuncMiniMaxH3ImagePipeline)
    assert isinstance(pipe.transformer, QuantFuncMiniMaxH3ImageTransformer2DModel)
    assert isinstance(pipe.vae, QuantFuncMiniMaxH3VideoVAE)
    assert pipe.vae._native_handle is None  # Pure PyTorch fallback on CPU load
    assert isinstance(pipe.scheduler, FlowMatchResMultistepScheduler)
    assert pipe.scheduler.sampler_mode == "euler"

    # Prompt encoding + PyTorch T=1 decode at 1024x1024
    out_1024 = pipe(
        prompt="a mossy ceramic teapot",
        width=1024,
        height=1024,
        output_type="pil",
    )
    assert len(out_1024.images) == 1
    assert out_1024.images[0].size == (1024, 1024)
    assert seen_prompts[-1] == "a mossy ceramic teapot"
    assert len(lib.steps) == 6
    assert lib.steps[-1]["dims"] == [1, 24, 1, 64, 64]

    # Precomputed prompt_embeds + reference image edit + PyTorch T=1 odd 1008x1008
    ref_pil = Image.new("RGB", (64, 64), color=(120, 80, 40))
    steps_before = len(lib.steps)
    out_1008 = pipe(
        prompt_embeds=torch.randn((1, 7, 5120), dtype=torch.float32),
        image=ref_pil,
        text_token_tags=[1, 0, 0, 0, 1, 0, 0],
        width=1008,
        height=1008,
        output_type="pil",
    )
    assert out_1008.images[0].size == (1008, 1008)
    assert len(lib.steps) - steps_before == 6
    assert lib.steps[-1]["dims"] == [1, 24, 1, 64, 64]  # 63x63 padded -> 64x64 -> cropped back to 63x63
    last_opts = lib.sessions[-1]["options"]
    assert last_opts["text_vision_row_ranges"] == [[1, 3], [5, 2]]
    assert len(last_opts["av_conds"]) == 1 and last_opts["av_conds"][0]["kind"] == "image"

    from quantfunc.pipelines.media import pil_to_tensor

    sol_enc_ckpt, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "minimax_h3_vae_enc.safetensors",
        arch="sol",
        num_layers=1,
        dim=64,
        heads=1,
        dim_head=64,
        ffn_dim=128,
        convrot_groupsize=64,
        has_encoder=True,
    )
    vae_enc = QuantFuncMiniMaxH3VideoVAE.from_pretrained(sol_enc_ckpt, device="cpu")
    pipe_enc = load_minimax_h3_image_pipeline(
        ckpt,
        vae=vae_enc,
        torch_dtype=torch.float32,
        lib=FakeQFLib(),
    )
    try:
        px_4d = pil_to_tensor(ref_pil, size=(64, 64), dtype=torch.float32, normalize="0_1")
        px_5d = px_4d.unsqueeze(2)
        px_neg1 = pil_to_tensor(ref_pil, size=(64, 64), dtype=torch.float32, normalize="neg1_pos1")
        lat_pil = pipe_enc._prepare_ref_conditions(
            ref_pil, target_width=1024, target_height=1024, device=torch.device("cpu"), dtype=torch.float32
        )[0]["latent"]
        lat_4d = pipe_enc._prepare_ref_conditions(
            px_4d, target_width=1024, target_height=1024, device=torch.device("cpu"), dtype=torch.float32
        )[0]["latent"]
        lat_5d = pipe_enc._prepare_ref_conditions(
            px_5d, target_width=1024, target_height=1024, device=torch.device("cpu"), dtype=torch.float32
        )[0]["latent"]
        lat_neg1 = pipe_enc._prepare_ref_conditions(
            px_neg1, target_width=1024, target_height=1024, device=torch.device("cpu"), dtype=torch.float32
        )[0]["latent"]
        assert lat_pil.shape == (1, 24, 1, 4, 4)
        assert torch.allclose(lat_4d, lat_pil, atol=1e-5)
        assert torch.allclose(lat_5d, lat_pil, atol=1e-5)
        assert torch.allclose(lat_neg1, lat_pil, atol=1e-5)

        # Unaligned 3ch RGB tensor [1, 3, 40, 40] aligns to multiple 32 -> [1, 24, 1, 2, 2]
        lat_unaligned = pipe_enc._prepare_ref_conditions(
            px_4d[:, :, :40, :40],
            target_width=1024,
            target_height=1024,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )[0]["latent"]
        assert lat_unaligned.shape == (1, 24, 1, 2, 2)
    finally:
        pipe_enc.transformer.close()

    # scheduler="res_multistep" preserves sampler_mode instead of hardcoding "euler"; invalid rejected
    pipe_rm_h3 = load_minimax_h3_image_pipeline(
        ckpt,
        vae=vae_enc,
        scheduler="res_multistep",
        torch_dtype=torch.float32,
        lib=FakeQFLib(),
    )
    try:
        assert isinstance(pipe_rm_h3.scheduler, FlowMatchResMultistepScheduler)
        assert pipe_rm_h3.scheduler.sampler_mode == "res_multistep"
    finally:
        pipe_rm_h3.transformer.close()

    with pytest.raises(ValueError, match="Unsupported MiniMax-H3-Image scheduler"):
        load_minimax_h3_image_pipeline(ckpt, scheduler="lcm", torch_dtype=torch.float32, lib=FakeQFLib())

    # Invalid width/height not multiple of 16 -> ValueError
    with pytest.raises(ValueError, match="multiple"):
        pipe(prompt_embeds=torch.randn((1, 4, 5120)), width=1000, height=1024, output_type="latent")
    with pytest.raises(ValueError, match="multiple"):
        pipe(prompt_embeds=torch.randn((1, 4, 5120)), width=1024, height=1000, output_type="latent")

    pipe.transformer.close()

    # (c) Mock native qf_vae_* route verifying QF_VAE_FLAG_STILL_FRAME_SINGLE on T=1 for 1024 & 1008
    monkeypatch.delenv("QF_VAE_BACKEND", raising=False)
    mock_vae_lib = MockVaeEngineLib(rgb01_decode_value=0.6)
    loader_mod._bind(mock_vae_lib)
    with monkeypatch.context() as mp:
        mp.setattr(minimax_h3_vae_mod, "load_lib", lambda **_kw: mock_vae_lib)
        native_vae = QuantFuncMiniMaxH3VideoVAE.from_pretrained(vae_ckpt, device="cuda", dtype="fp32")

    lib_native = FakeQFLib()
    pipe_native = load_minimax_h3_image_pipeline(
        ckpt,
        vae=native_vae,
        torch_dtype=torch.float32,
        lib=lib_native,
    )
    try:
        res_n_1024 = pipe_native(
            prompt_embeds=torch.randn((1, 6, 5120), dtype=torch.float32),
            width=1024,
            height=1024,
            output_type="pt",
        )
        assert res_n_1024.images.shape == (1, 3, 1024, 1024)
        rec_1024 = mock_vae_lib.vae_decode_records[-1]
        assert rec_1024["dims"] == (1, 24, 1, 64, 64)
        assert (rec_1024["flags"] & capi.QF_VAE_FLAG_STILL_FRAME_SINGLE) != 0
        assert (rec_1024["flags"] & capi.QF_VAE_FLAG_APPLY_LATENT_DENORM) != 0

        res_n_1008 = pipe_native(
            prompt_embeds=torch.randn((1, 6, 5120), dtype=torch.float32),
            width=1008,
            height=1008,
            output_type="pil",
        )
        assert res_n_1008.images[0].size == (1008, 1008)
        rec_1008 = mock_vae_lib.vae_decode_records[-1]
        assert rec_1008["dims"] == (1, 24, 1, 63, 63)
        assert (rec_1008["flags"] & capi.QF_VAE_FLAG_STILL_FRAME_SINGLE) != 0
    finally:
        native_vae.close()
        pipe_native.transformer.close()


# ── Test 13: MOSS-Image pipeline, chat template, Flux2 bn/fallback, Serving ───


def test_moss_image_pipeline_loader_vae_modes_and_serving(tmp_path: Path) -> None:
    # Module-level constants stay module-local (not hoisted to top-level quantfunc.__init__)
    assert MOSS_IMAGE_DEFAULT_SHIFT == 5.0
    assert MOSS_IMAGE_DEFAULT_STEPS == 20
    assert MOSS_IMAGE_DEFAULT_GUIDANCE_SCALE == 3.0
    assert len(MOSS_EDIT_FORMATS) == 3
    from PIL import Image
    assert set(MOSS_EDIT_FORMATS.keys()) == {
        "ai-toolkit",
        "ai-toolkit (kv_cache off)",
        "Moss-Image-Edit",
    }
    assert MOSS_CHAT_TEMPLATE == "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n"
    for scalar_name in (
        "MOSS_IMAGE_DEFAULT_SHIFT",
        "MOSS_IMAGE_DEFAULT_STEPS",
        "MOSS_IMAGE_DEFAULT_GUIDANCE_SCALE",
    ):
        assert not hasattr(quantfunc, scalar_name)
    for pub_name in (
        "QuantFuncMOSSImageTransformer2DModel",
        "QuantFuncMOSSImagePipeline",
        "load_moss_image_pipeline",
        "build_moss_image_sigmas",
    ):
        assert hasattr(quantfunc, pub_name)

    sigmas_def = build_moss_image_sigmas()
    assert len(sigmas_def) == 21 and sigmas_def[0] == pytest.approx(1.0) and sigmas_def[-1] == 0.0
    assert sigmas_def == build_linear_sigmas(20, shift=5.0)
    with pytest.raises(ValueError):
        build_moss_image_sigmas(0)
    with pytest.raises(ValueError):
        build_moss_image_sigmas(20, shift=0.0)

    seen_texts: list[str] = []

    class _FakeMossTok:
        def __call__(self, text: str | list[str], return_tensors: str = "pt", **_kw: Any) -> dict[str, torch.Tensor]:
            del return_tensors
            if isinstance(text, list):
                bsz = len(text)
                seen_texts.extend(text)
                n_tok = 9 if any("stone bridge" in t for t in text) else 5
            else:
                bsz = 1
                seen_texts.append(text)
                n_tok = 9 if "stone bridge" in text else 5
            return {
                "input_ids": torch.ones((bsz, n_tok), dtype=torch.long),
                "attention_mask": torch.ones((bsz, n_tok), dtype=torch.long),
            }

    class _FakeMossTE:
        def __call__(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, output_hidden_states: bool = False) -> Any:
            del attention_mask
            assert output_hidden_states is True
            h = torch.ones((int(input_ids.shape[0]), int(input_ids.shape[1]), 4096), dtype=torch.float32) * 0.25
            return SimpleNamespace(hidden_states=[h * 0.5, h])

    class _FakeFlux2BnVAE:
        def __init__(self) -> None:
            self.config = SimpleNamespace(latent_channels=32, batch_norm_eps=1e-4)
            self.bn = SimpleNamespace(
                running_mean=torch.linspace(-0.5, 0.5, 128),
                running_var=torch.full((128,), 3.0),
            )
            self.encoded_calls: int = 0
            self.decoded_tensors: list[torch.Tensor] = []

        def encode(self, x: torch.Tensor) -> Any:
            self.encoded_calls += 1
            raw_z = torch.ones((int(x.shape[0]), 32, int(x.shape[-2]) // 8, int(x.shape[-1]) // 8), dtype=x.dtype)
            return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: raw_z))

        def decode(self, z: torch.Tensor) -> Any:
            self.decoded_tensors.append(z.detach().clone())
            return SimpleNamespace(sample=torch.zeros((int(z.shape[0]), 3, int(z.shape[-2]) * 8, int(z.shape[-1]) * 8), dtype=z.dtype))

    class _FakeFallbackVAE:
        def __init__(self) -> None:
            self.config = SimpleNamespace(scaling_factor=0.5, shift_factor=0.25)
            self.decoded_tensors: list[torch.Tensor] = []

        def encode(self, x: torch.Tensor) -> Any:
            raw_z = torch.full((int(x.shape[0]), 128, int(x.shape[-2]) // 16, int(x.shape[-1]) // 16), 1.25, dtype=x.dtype)
            return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: raw_z))

        def decode(self, z: torch.Tensor) -> Any:
            self.decoded_tensors.append(z.detach().clone())
            return SimpleNamespace(sample=torch.zeros((int(z.shape[0]), 3, int(z.shape[-2]) * 16, int(z.shape[-1]) * 16), dtype=z.dtype))

    # Exact Flux2 bn patchify/unpatchify round-trip math verification
    bn_vae = _FakeFlux2BnVAE()
    enc_bn = encode_moss_image_latent(bn_vae, torch.zeros((1, 3, 64, 64)), latent_channels=128)
    assert enc_bn.shape == (1, 128, 4, 4)
    exp_std = torch.sqrt(bn_vae.bn.running_var.view(1, 128, 1, 1) + 1e-4)
    exp_mean = bn_vae.bn.running_mean.view(1, 128, 1, 1)
    assert torch.allclose(enc_bn, (1.0 - exp_mean) / exp_std, atol=1e-5)

    decode_moss_image_latent(bn_vae, enc_bn)
    assert bn_vae.decoded_tensors[-1].shape == (1, 32, 8, 8)
    assert torch.allclose(bn_vae.decoded_tensors[-1], torch.ones((1, 32, 8, 8)), atol=1e-5)

    # Exact scaling_factor / shift_factor fallback math verification
    fb_vae = _FakeFallbackVAE()
    enc_fb = encode_moss_image_latent(fb_vae, torch.zeros((1, 3, 64, 64)), latent_channels=128)
    assert enc_fb.shape == (1, 128, 4, 4)
    assert torch.allclose(enc_fb, torch.full_like(enc_fb, (1.25 - 0.25) * 0.5), atol=1e-6)
    decode_moss_image_latent(fb_vae, enc_fb)
    assert fb_vae.decoded_tensors[-1].shape == (1, 128, 4, 4)
    assert torch.allclose(fb_vae.decoded_tensors[-1], torch.full_like(enc_fb, 1.25), atol=1e-6)

    # Load pipeline with default scheduler="res_multistep" and scheduler="euler"
    ckpt_128 = _make_moss_ckpt(tmp_path / "moss_128.safetensors", in_channels=128)
    ckpt_256 = _make_moss_ckpt(tmp_path / "moss_256.safetensors", in_channels=256)

    lib_rm = FakeQFLib()
    pipe_rm = load_moss_image_pipeline(
        transformer_path=ckpt_128,
        vae=bn_vae,
        text_encoder=_FakeMossTE(),
        tokenizer=_FakeMossTok(),
        scheduler="res_multistep",
        lib=lib_rm,
        torch_dtype=torch.float32,
    )
    assert isinstance(pipe_rm, QuantFuncMOSSImagePipeline)
    assert isinstance(pipe_rm.transformer, QuantFuncMOSSImageTransformer2DModel)
    assert isinstance(pipe_rm.scheduler, FlowMatchResMultistepScheduler)
    assert pipe_rm.scheduler.sampler_mode == "res_multistep"
    assert pipe_rm.scheduler.config.shift == pytest.approx(5.0)

    out_chat = pipe_rm(
        prompt="a stone bridge",
        negative_prompt="blurry",
        width=64,
        height=64,
        num_inference_steps=4,
        guidance_scale=3.0,
        output_type="pt",
    )
    assert out_chat.images.shape == (1, 3, 64, 64)
    assert seen_texts[0] == "<|im_start|>user\na stone bridge<|im_end|>\n<|im_start|>assistant\n<think>\n"
    assert seen_texts[1] == "<|im_start|>user\nblurry<|im_end|>\n<|im_start|>assistant\n<think>\n"
    assert bn_vae.decoded_tensors[-1].shape == (1, 32, 8, 8)
    exp_sigmas_4 = build_moss_image_sigmas(4, shift=5.0)[:-1]
    assert len(lib_rm.steps) == 8  # 4 CFG pairs (attach_hooks=True -> StagedSchedule timestep_scale=1000.0)
    for step_idx in range(4):
        c_step = lib_rm.steps[2 * step_idx]
        u_step = lib_rm.steps[2 * step_idx + 1]
        assert c_step["sigma"] == pytest.approx(exp_sigmas_4[step_idx], abs=1e-5)
        assert u_step["sigma"] == pytest.approx(exp_sigmas_4[step_idx], abs=1e-5)
        assert c_step["step_index"] == step_idx
        assert u_step["step_index"] == step_idx

    # Non-CFG + attach_hooks=False must also pass exact sigmas & monotonic step_index 0..num_steps-1
    lib_nohook = FakeQFLib()
    pipe_nohook = load_moss_image_pipeline(
        transformer_path=ckpt_128,
        vae=bn_vae,
        text_encoder=_FakeMossTE(),
        tokenizer=_FakeMossTok(),
        scheduler="res_multistep",
        attach_hooks=False,
        lib=lib_nohook,
        torch_dtype=torch.float32,
    )
    try:
        _ = pipe_nohook(
            prompt="a bridge",
            width=64,
            height=64,
            num_inference_steps=4,
            guidance_scale=1.0,
            output_type="latent",
        )
        assert [s["step_index"] for s in lib_nohook.steps] == [0, 1, 2, 3]
        for got_s, exp_s in zip((s["sigma"] for s in lib_nohook.steps), exp_sigmas_4, strict=True):
            assert got_s == pytest.approx(exp_s, abs=1e-5)
    finally:
        pipe_nohook.transformer.close()

    # Multi-prompt batch execution (prompt=["a", "b"]) + Moss-Image-Edit with PIL image
    lib_batch = FakeQFLib()
    pipe_batch = load_moss_image_pipeline(
        transformer_path=ckpt_128,
        vae=bn_vae,
        text_encoder=_FakeMossTE(),
        tokenizer=_FakeMossTok(),
        scheduler="res_multistep",
        lib=lib_batch,
        torch_dtype=torch.float32,
    )
    try:
        out_batch = pipe_batch(
            prompt=["alpha scene", "beta scene"],
            width=64,
            height=64,
            num_inference_steps=2,
            guidance_scale=1.0,
            output_type="pt",
        )
        assert out_batch.images.shape == (2, 3, 64, 64)
        assert len(lib_batch.steps) == 4  # 2 steps x 2 batch items

        # Moss-Image-Edit format with PIL image skips vision token injection & routes index_timestep_zero_text_start
        edit_pil = Image.new("RGB", (64, 64), color=(10, 20, 30))
        seen_before = len(seen_texts)
        _ = pipe_batch(
            prompt="make sky twilight",
            image=edit_pil,
            edit_format="Moss-Image-Edit",
            width=64,
            height=64,
            num_inference_steps=2,
            guidance_scale=1.0,
            output_type="pt",
        )
        assert "<|image|>" not in seen_texts[seen_before]
        assert lib_batch.sessions[-1]["options"]["ref_latents_method"] == "index_timestep_zero_text_start"
        assert lib_batch.steps[-1]["kind"] == "step_refs"
    finally:
        pipe_batch.transformer.close()

    # _prepare_scheduler via bypass_explicit_sigma_shift avoids double-shift when scheduler has shift=5.0
    class _ShiftAwareFakeSched:
        def __init__(self, shift_val: float = 5.0) -> None:
            self.config: dict[str, Any] = {"shift": shift_val}
            self.sigmas: torch.Tensor | None = None
            self.timesteps: torch.Tensor | None = None

        def set_timesteps(
            self,
            num_inference_steps: int,
            device: Any = None,
            sigmas: Sequence[float] | None = None,
        ) -> None:
            del num_inference_steps
            assert sigmas is not None
            sh = float(self.config["shift"])
            arr = [sh * s / (1.0 + (sh - 1.0) * s) if sh != 1.0 else float(s) for s in sigmas]
            self.timesteps = torch.tensor([v * 1000.0 for v in arr], dtype=torch.float32, device=device)
            self.sigmas = torch.tensor([*arr, 0.0], dtype=torch.float32, device=device)

    raw_sigmas = [1.0, 0.75, 0.5, 0.25, 0.0]
    shift_sched = _ShiftAwareFakeSched(5.0)
    pipe_rm.scheduler = shift_sched
    _ = pipe_rm._prepare_scheduler(raw_sigmas, torch.device("cpu"))
    assert shift_sched.config["shift"] == 5.0  # restored
    assert shift_sched.sigmas is not None
    assert shift_sched.sigmas.tolist() == pytest.approx(raw_sigmas, abs=1e-6)

    if importlib.util.find_spec("diffusers") is not None:
        from diffusers import FlowMatchEulerDiscreteScheduler

        diff_sched = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=5.0)
        pipe_rm.scheduler = diff_sched
        _ = pipe_rm._prepare_scheduler(raw_sigmas, torch.device("cpu"))
        assert float(diff_sched.config["shift"]) == pytest.approx(5.0)
        assert diff_sched.sigmas.tolist() == pytest.approx(raw_sigmas, abs=1e-6)

    pipe_rm.transformer.close()

    with pytest.raises(ValueError):
        load_moss_image_pipeline(transformer_path=ckpt_128, scheduler="lcm", lib=FakeQFLib(), torch_dtype=torch.float32)

    # Passthrough with 256ch control + rope_options + context_attention_bias + all 3 MOSS_EDIT_FORMATS + fallback VAE
    lib_edit = FakeQFLib()
    pipe_edit = load_moss_image_pipeline(
        transformer_path=ckpt_256,
        vae=fb_vae,
        text_encoder=_FakeMossTE(),
        tokenizer=_FakeMossTok(),
        scheduler="euler",
        default_ref_latents_method="index_timestep_zero_text_start",
        default_rope_options={"scale_x": 0.75, "scale_y": 0.75},
        lib=lib_edit,
        torch_dtype=torch.float32,
    )
    assert pipe_edit.scheduler.sampler_mode == "euler"

    pos_e = torch.randn((1, 13, 4096), dtype=torch.float32)
    neg_e = torch.randn((1, 5, 4096), dtype=torch.float32)
    ctrl_lat = torch.randn((1, 128, 4, 4), dtype=torch.float32)
    ref_lat = torch.randn((1, 128, 4, 4), dtype=torch.float32)
    bias_pos = torch.full((1, 13), 0.15, dtype=torch.float32)

    for fmt, (exp_method, _) in MOSS_EDIT_FORMATS.items():
        sess_before = len(lib_edit.sessions)
        res_fmt = pipe_edit(
            prompt_embeds=pos_e,
            negative_prompt_embeds=neg_e,
            width=64,
            height=64,
            num_inference_steps=2,
            guidance_scale=3.0,
            rope_options={"scale_x": 0.5, "scale_y": 0.5},
            context_attention_bias=bias_pos,
            concat_latent_image=ctrl_lat,
            ref_latents=[ref_lat],
            edit_format=fmt,
            output_type="pt",
        )
        assert res_fmt.images.shape == (1, 3, 64, 64)
        assert fb_vae.decoded_tensors[-1].shape == (1, 128, 4, 4)
        sess_opts = lib_edit.sessions[-1]["options"]
        assert len(lib_edit.sessions) == sess_before + 1
        assert sess_opts["ref_latents_method"] == exp_method
        assert sess_opts["rope_options"] == {"scale_x": 0.5, "scale_y": 0.5}
        assert len(sess_opts["context_attention_biases"]) == 1
        assert lib_edit.steps[-1]["kind"] == "step_refs"
        assert lib_edit.steps[-1]["dims"] == [1, 256, 4, 4]
        assert lib_edit.steps[-1]["ref_dims"] == [[1, 256, 4, 4]]
        assert lib_edit.steps[-1]["image_slots"] == [0]

    for bad_kw in (
        {"edit_format": "flux_kontext"},
        {"ref_latents_method": "offset"},
        {"sigmas": [0.5, 0.9, 0.0]},
        {"sigmas": [True, 0.0]},
        {"sigmas": [0.5, -0.1, 0.0]},
        {"sigmas": [float("nan"), 0.0]},
    ):
        with pytest.raises(ValueError):
            pipe_edit(prompt_embeds=pos_e, width=64, height=64, num_inference_steps=2, output_type="latent", **bad_kw)

    # ServingPipeline multi-request: persistent defaults survive; transient refs/biases do NOT leak
    pipe_srv = load_moss_image_pipeline(
        transformer_path=ckpt_128,
        vae=fb_vae,
        scheduler="res_multistep",
        default_ref_latents_method="index_timestep_zero_text_start",
        default_rope_options={"scale_x": 0.8},
        lib=FakeQFLib(),
        torch_dtype=torch.float32,
    )
    srv = ServingPipeline(pipe_srv)
    try:
        r1 = srv.generate(
            prompt_embeds=pos_e,
            negative_prompt_embeds=neg_e,
            width=64,
            height=64,
            num_inference_steps=2,
            guidance_scale=3.0,
            ref_latents=[ref_lat],
            context_attention_bias=bias_pos,
            output_type="latent",
        )
        assert r1.images.shape == (1, 128, 4, 4)
        assert pipe_srv.transformer._active_ref_latents is None
        assert pipe_srv.transformer._ctx_biases_by_key == {}

        srv_lib: FakeQFLib = pipe_srv.transformer._handle.lib
        steps_before_r2 = len(srv_lib.steps)
        r2 = srv.generate(
            prompt_embeds=pos_e,
            width=64,
            height=64,
            num_inference_steps=2,
            guidance_scale=1.0,
            output_type="pt",
        )
        assert r2.images.shape == (1, 3, 64, 64)
        r2_opts = srv_lib.sessions[-1]["options"]
        assert r2_opts["ref_latents_method"] == "index_timestep_zero_text_start"
        assert math.isclose(r2_opts["rope_options"]["scale_x"], 0.8, rel_tol=1e-6)
        assert "context_attention_biases" not in r2_opts
        assert all(s["kind"] == "step" for s in srv_lib.steps[steps_before_r2:])
    finally:
        srv.close()
        pipe_edit.transformer.close()


# ── Test 14: CLI (doctor / estimate-vram / serve / render) & 2 new examples ────


def test_cli_doctor_vram_render_serve_and_examples(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from PIL import Image

    monkeypatch.delenv("QUANTFUNC_API_KEY", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))

    # (a) doctor --json
    assert cli.main(["doctor", "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["sdk_version"] == "0.1.13"
    assert doc["auth"]["status"] == "unconfigured"
    assert "minimax_h3_image" in doc["registered_models"]
    assert "moss_image" in doc["registered_models"]

    # (b) estimate-vram --arch minimax_h3_image / moss_image + aliases + invalid path
    h3_ckpt = _make_h3_image_ckpt(tmp_path / "h3_img.safetensors", pdd_steps=6)
    moss_ckpt = _make_moss_ckpt(tmp_path / "moss_img.safetensors", in_channels=128)
    vae_ckpt, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "h3_vae.safetensors",
        arch="sol",
        num_layers=1,
        dim=256,
        heads=4,
        dim_head=64,
        ffn_dim=512,
        convrot_groupsize=256,
    )

    vram_lib = FakeQFLib(estimate_resident_bytes=987654321)
    seen_estimate_arches: list[str] = []
    orig_val_create = vram_lib._validate_create_json

    def _spy_val_create(raw_cfg: Any) -> Any:
        parsed, st, err = orig_val_create(raw_cfg)
        if isinstance(parsed, dict) and "model_arch" in parsed:
            seen_estimate_arches.append(str(parsed["model_arch"]))
        return parsed, st, err

    monkeypatch.setattr(vram_lib, "_validate_create_json", _spy_val_create)
    monkeypatch.setattr(cli, "load_lib", lambda **_kw: vram_lib)
    for arch_flag, wpath, expected_arch in (
        ("minimax_h3_image", h3_ckpt, "minimax_h3_image"),
        ("h3-image", h3_ckpt, "minimax_h3_image"),
        ("moss_image", moss_ckpt, "moss_image"),
        ("moss", moss_ckpt, "moss_image"),
        ("moss-img", moss_ckpt, "moss_image"),
    ):
        assert cli.main(["estimate-vram", str(wpath), "--arch", arch_flag, "--json"]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["bytes"] == 987654321
        assert seen_estimate_arches[-1] == expected_arch

    assert cli.main(["estimate-vram", str(tmp_path / "missing.safetensors"), "--arch", "moss", "--json"]) == 1
    capsys.readouterr()

    # (c) _build_serving_pipeline_from_args (serve) positive & negative fail-closed checks
    parser = cli.build_parser()
    serve_lib = FakeQFLib()
    with monkeypatch.context() as mp:
        mp.setattr(base_mod, "load_lib", lambda **_kw: serve_lib)
        mp.setattr(loader_mod, "load_lib", lambda **_kw: serve_lib)

        # Positive minimax_h3_image with --vae-path
        args_h3i = parser.parse_args(
            [
                "serve",
                "--model",
                "h3-image",
                "--model-id",
                str(h3_ckpt),
                "--transformer-path",
                str(h3_ckpt),
                "--vae-path",
                str(vae_ckpt),
                "--dtype",
                "float32",
            ]
        )
        arch_h3i, srv_h3i = cli._build_serving_pipeline_from_args(args_h3i)
        try:
            assert arch_h3i == "minimax_h3_image"
            assert isinstance(srv_h3i._pipe, QuantFuncMiniMaxH3ImagePipeline)
            assert isinstance(srv_h3i._pipe.vae, QuantFuncMiniMaxH3VideoVAE)
            assert srv_h3i._pipe.scheduler.sampler_mode == "euler"
        finally:
            srv_h3i.close()

        # Positive moss_image with persistent --ref-latents-method and --rope-scale-x/y over multi-request ServingPipeline
        args_moss = parser.parse_args(
            [
                "serve",
                "--model",
                "moss",
                "--model-id",
                str(moss_ckpt),
                "--transformer-path",
                str(moss_ckpt),
                "--ref-latents-method",
                "index_timestep_zero_text_start",
                "--rope-scale-x",
                "0.5",
                "--rope-scale-y",
                "0.75",
                "--dtype",
                "float32",
            ]
        )
        arch_moss, srv_moss = cli._build_serving_pipeline_from_args(args_moss)
        try:
            assert arch_moss == "moss_image"
            assert isinstance(srv_moss._pipe, QuantFuncMOSSImagePipeline)
            xfm = srv_moss._pipe.transformer
            assert xfm._default_ref_latents_method == "index_timestep_zero_text_start"
            assert xfm._default_rope_options == {"scale_x": 0.5, "scale_y": 0.75}
            pos_e = torch.randn((1, 4, 4096), dtype=torch.float32)
            srv_moss.generate(prompt_embeds=pos_e, width=64, height=64, num_inference_steps=2, guidance_scale=1.0, output_type="latent")
            srv_moss.generate(prompt_embeds=pos_e, width=64, height=64, num_inference_steps=2, guidance_scale=1.0, output_type="latent")
            opts2 = serve_lib.sessions[-1]["options"]
            assert opts2["ref_latents_method"] == "index_timestep_zero_text_start"
            assert opts2["rope_options"] == {"scale_x": 0.5, "scale_y": 0.75}
        finally:
            srv_moss.close()

    # Fail-closed rejections in _build_serving_pipeline_from_args & _cmd_serve
    for bad_arch in ("ltx25", "krea2", "qwenimage21"):
        bad_args = parser.parse_args(
            ["serve", "--model", bad_arch, "--model-id", "m/id", "--vae-path", str(vae_ckpt)]
        )
        with pytest.raises(ValueError, match="--vae-path"):
            cli._build_serving_pipeline_from_args(bad_args)
        assert cli.main(["serve", "--model", bad_arch, "--model-id", "m/id", "--vae-path", str(vae_ckpt)]) == 1
        capsys.readouterr()

    for bad_arch in ("minimax_h3_image", "minimax_h3", "ltx25", "krea2", "qwenimage21"):
        for extra_flags in (
            ["--ref-latents-method", "index"],
            ["--rope-scale-x", "0.5"],
            ["--rope-scale-y", "0.5"],
        ):
            bad_args = parser.parse_args(["serve", "--model", bad_arch, "--model-id", "m/id", *extra_flags])
            with pytest.raises(ValueError, match="--ref-latents-method"):
                cli._build_serving_pipeline_from_args(bad_args)

    with pytest.raises(ValueError, match="REF_LATENTS_METHODS|--ref-latents-method"):
        cli._build_serving_pipeline_from_args(
            parser.parse_args(["serve", "--model", "moss_image", "--model-id", "m/id", "--ref-latents-method", "offset"])
        )
    assert cli.main(["serve", "--model", "moss_image", "--model-id", "m/id", "--ref-latents-method", "offset"]) == 1

    for new_arch in ("minimax_h3_image", "moss_image"):
        with pytest.raises(ValueError, match="--connectors"):
            cli._build_serving_pipeline_from_args(
                parser.parse_args(["serve", "--model", new_arch, "--model-id", "m/id", "--connectors", "c.safetensors"])
            )
    capsys.readouterr()

    # (d) render positive (default output.png & explicit path) + negative rejections
    render_calls: list[dict[str, Any]] = []

    class _FakeRenderPipe:
        def __call__(self, **kw: Any) -> Any:
            render_calls.append(kw)
            w = int(kw.get("width", 64))
            h = int(kw.get("height", 64))
            return SimpleNamespace(images=[Image.new("RGB", (w, h), color=(30, 60, 90))])

    monkeypatch.chdir(tmp_path)
    with monkeypatch.context() as mp:
        mp.setattr(cli, "_load_cli_pipeline", lambda *a, **kw: _FakeRenderPipe())
        assert cli.main(["render", "--model", "minimax_h3_image", "--model-id", "m/h3i", "--prompt", "teapot", "--width", "64", "--height", "64"]) == 0
        default_png = tmp_path / "output.png"
        assert default_png.is_file()
        with Image.open(default_png) as im:
            assert im.size == (64, 64)

        moss_png = tmp_path / "sub" / "moss_out.png"
        assert (
            cli.main(
                [
                    "render",
                    "--model",
                    "moss_image",
                    "--model-id",
                    "m/moss",
                    "--prompt",
                    "conservatory",
                    "--width",
                    "64",
                    "--height",
                    "64",
                    "--ref-latents-method",
                    "index",
                    "--rope-scale-x",
                    "0.5",
                    "--rope-scale-y",
                    "0.5",
                    "--output",
                    str(moss_png),
                ]
            )
            == 0
        )
        assert moss_png.is_file()
        with Image.open(moss_png) as im:
            assert im.size == (64, 64)
        assert render_calls[-1]["ref_latents_method"] == "index"
        assert render_calls[-1]["rope_options"] == {"scale_x": 0.5, "scale_y": 0.5}

    # Negative render commands must return rc == 1
    for bad_render_argv in (
        ["render", "--model", "ltx25", "--model-id", "m", "--prompt", "p", "--vae-path", str(vae_ckpt)],
        ["render", "--model", "krea2", "--model-id", "m", "--prompt", "p", "--vae-path", str(vae_ckpt)],
        ["render", "--model", "qwenimage21", "--model-id", "m", "--prompt", "p", "--vae-path", str(vae_ckpt)],
        ["render", "--model", "minimax_h3_image", "--model-id", "m", "--prompt", "p", "--connectors", "c.safetensors"],
        ["render", "--model", "moss_image", "--model-id", "m", "--prompt", "p", "--connectors", "c.safetensors"],
        ["render", "--model", "minimax_h3_image", "--model-id", "m", "--prompt", "p", "--audio-cond-noise-aug", "0.5"],
        ["render", "--model", "moss_image", "--model-id", "m", "--prompt", "p", "--audio-cond-noise-aug", "0.5"],
        ["render", "--model", "moss_image", "--model-id", "m", "--prompt", "p", "--ref-latents-method", "offset"],
        ["render", "--model", "minimax_h3_image", "--model-id", "m", "--prompt", "p", "--ref-latents-method", "index"],
    ):
        assert cli.main(bad_render_argv) == 1
    capsys.readouterr()

    # (e) Execute examples/moss_image_t2i.py and examples/minimax_h3_image_t2i.py under mocked pipelines -> valid PNGs
    moss_ex = _load_example_module("moss_image_t2i.py")
    moss_ex_out = tmp_path / "ex_moss.png"
    moss_ex_args = moss_ex.parse_args(
        [
            "--transformer",
            str(moss_ckpt),
            "--width",
            "64",
            "--height",
            "64",
            "--steps",
            "2",
            "--output",
            str(moss_ex_out),
        ]
    )
    with monkeypatch.context() as mp:
        mp.setattr(moss_ex, "parse_args", lambda *_a, **_kw: moss_ex_args)
        mp.setattr(moss_ex, "load_moss_image_pipeline", lambda *a, **kw: _FakeRenderPipe())
        moss_ex.main()
    assert moss_ex_out.is_file()
    with Image.open(moss_ex_out) as im:
        assert im.size == (64, 64)

    h3i_ex = _load_example_module("minimax_h3_image_t2i.py")
    h3i_ex_out = tmp_path / "ex_h3i.png"
    h3i_ex_args = h3i_ex.parse_args(
        [
            "--transformer",
            str(h3_ckpt),
            "--width",
            "64",
            "--height",
            "64",
            "--steps",
            "2",
            "--output",
            str(h3i_ex_out),
        ]
    )
    with monkeypatch.context() as mp:
        mp.setattr(h3i_ex, "parse_args", lambda *_a, **_kw: h3i_ex_args)
        mp.setattr(h3i_ex, "load_minimax_h3_image_pipeline", lambda *a, **kw: _FakeRenderPipe())
        h3i_ex.main()
    assert h3i_ex_out.is_file()
    with Image.open(h3i_ex_out) as im:
        assert im.size == (64, 64)


def test_pipeline_execution_device_resolution_no_cuda_downgrade(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify H3-Image & MOSS-Image pipelines never downgrade CUDA inputs or real CDLL engines to CPU."""

    class _StubCDLL(ctypes.CDLL):
        def __init__(self) -> None:
            self._handle = 0

    _FakeCudaTensor = type(
        "_FakeCudaTensor",
        (torch.Tensor,),
        {"device": property(lambda self: torch.device("cuda:0"))},
    )

    h3_ckpt = _make_h3_image_ckpt(tmp_path / "minimax_h3_image_dev_test.safetensors", pdd_steps=6)
    moss_ckpt = _make_moss_ckpt(tmp_path / "moss_image_dev_test.safetensors", in_channels=128)
    vae_ckpt, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "h3_vae_dev_test.safetensors",
        arch="sol",
        num_layers=1,
        dim=64,
        heads=1,
        dim_head=64,
        ffn_dim=128,
        convrot_groupsize=64,
        has_encoder=True,
    )
    cpu_vae = QuantFuncMiniMaxH3VideoVAE.from_pretrained(vae_ckpt, device="cpu")

    pipe_h3 = load_minimax_h3_image_pipeline(
        h3_ckpt,
        vae=cpu_vae,
        torch_dtype=torch.float32,
        lib=FakeQFLib(),
    )
    pipe_moss = load_moss_image_pipeline(
        transformer_path=moss_ckpt,
        scheduler="res_multistep",
        torch_dtype=torch.float32,
        lib=FakeQFLib(),
    )
    try:
        # Baseline: fresh transformers anchor on CPU; FakeQFLib (not CDLL) resolves to CPU even when CUDA exists
        assert pipe_h3.transformer.device == torch.device("cpu")
        assert pipe_moss.transformer.device == torch.device("cpu")
        with monkeypatch.context() as mp:
            mp.setattr(torch.cuda, "is_available", lambda: True)
            assert resolve_pipeline_execution_device(pipe_h3.transformer) == torch.device("cpu")
            assert resolve_pipeline_execution_device(pipe_moss.transformer) == torch.device("cpu")

        # Priority 1 & 2: CUDA/non-CPU latents or prompt_embeds override transformer.device == cpu
        cpu_t = torch.zeros((1, 4, 5120), dtype=torch.float32)
        fake_cuda_embeds = torch.zeros((1, 4, 5120), dtype=torch.float32).as_subclass(_FakeCudaTensor)
        fake_cuda_latents = torch.zeros((1, 24, 1, 8, 8), dtype=torch.float32).as_subclass(_FakeCudaTensor)
        meta_t = torch.empty((1, 4, 5120), device="meta")

        assert pipe_h3._execution_device(prompt_embeds=fake_cuda_embeds) == torch.device("cuda:0")
        assert pipe_h3._execution_device(latents=fake_cuda_latents, prompt_embeds=cpu_t) == torch.device("cuda:0")
        assert resolve_pipeline_execution_device(pipe_moss.transformer, prompt_embeds=fake_cuda_embeds) == torch.device("cuda:0")
        assert resolve_pipeline_execution_device(pipe_moss.transformer, latents=fake_cuda_latents, prompt_embeds=cpu_t) == torch.device("cuda:0")
        # Meta tensor must not win over fallback logic
        assert resolve_pipeline_execution_device(pipe_h3.transformer, latents=meta_t, prompt_embeds=meta_t) == torch.device("cpu")

        # Priority 3: explicit non-CPU transformer.device wins even when prompt_embeds/latents are on CPU
        fake_xfm_cuda1 = SimpleNamespace(device=torch.device("cuda:1"), _lib=FakeQFLib(), _device_id=0)
        assert resolve_pipeline_execution_device(fake_xfm_cuda1) == torch.device("cuda:1")
        assert resolve_pipeline_execution_device(fake_xfm_cuda1, prompt_embeds=cpu_t) == torch.device("cuda:1")

        # Priority 4: real ctypes.CDLL handle + torch.cuda.is_available() resolves to cuda:<_device_id>,
        # NEVER downgraded to cpu by CPU prompt_embeds or CPU latents (prevents QF:K_RT_15)
        for pipe_obj, call_fn_name in (
            (pipe_h3, "encode_prompt"),
            (pipe_moss, "_encode_single_prompt"),
        ):
            with monkeypatch.context() as mp:
                mp.setattr(torch.cuda, "is_available", lambda: True)
                mp.setattr(pipe_obj.transformer, "_lib", _StubCDLL())
                mp.setattr(pipe_obj.transformer, "_device_id", 2)
                assert resolve_pipeline_execution_device(pipe_obj.transformer) == torch.device("cuda:2")
                assert resolve_pipeline_execution_device(pipe_obj.transformer, prompt_embeds=cpu_t) == torch.device("cuda:2")
                assert (
                    resolve_pipeline_execution_device(
                        pipe_obj.transformer,
                        latents=torch.zeros((1, 4, 4, 4), dtype=torch.float32),
                        prompt_embeds=cpu_t,
                    )
                    == torch.device("cuda:2")
                )

                mp.setattr(pipe_obj.transformer, "_device_id", 0)
                seen_devices: list[torch.device] = []

                def _stop_after_capture(*_a: Any, _seen: list[torch.device] = seen_devices, **kw: Any) -> Any:
                    _seen.append(kw["device"])
                    raise RuntimeError("_STOP_DEVICE_CAPTURE")

                mp.setattr(pipe_obj, call_fn_name, _stop_after_capture)
                with pytest.raises(RuntimeError, match="_STOP_DEVICE_CAPTURE"):
                    pipe_obj(prompt="a teapot", width=64 if pipe_obj is pipe_moss else 128, height=64 if pipe_obj is pipe_moss else 128)
                assert seen_devices == [torch.device("cuda:0")]

        # Live CUDA end-to-end verification when GPU hardware is visible (e.g., GPU pytest gate)
        if torch.cuda.is_available():
            cuda_dev = torch.device("cuda:0")
            cuda_embeds = torch.randn((1, 4, 5120), device=cuda_dev, dtype=torch.float32)
            cuda_latents = torch.randn((1, 24, 1, 8, 8), device=cuda_dev, dtype=torch.float32)

            seen_h3_devices: list[tuple[torch.device, torch.device]] = []

            class _CudaSpyTransformer:
                device = torch.device("cpu")
                dtype = torch.float32
                _preset = pipe_h3.transformer._preset
                _device_id = 0
                _lib = pipe_h3.transformer._lib
                pdd_steps = 6
                pdd_sigmas = pipe_h3.transformer.pdd_sigmas

                def _video_in_channels(self) -> int:
                    return 24

                def _text_dim(self) -> int:
                    return 5120

                def _spatial_scale(self) -> int:
                    return 16

                def _patch_sizes(self) -> tuple[int, int, int]:
                    return (1, 2, 2)

                def set_sample_sigmas(self, *_a: Any, **_kw: Any) -> None:
                    pass

                def set_image_conditions(self, *_a: Any, **_kw: Any) -> None:
                    pass

                def reset_request_state(self) -> None:
                    pass

                def __call__(
                    self,
                    hs: torch.Tensor,
                    *,
                    encoder_hidden_states: torch.Tensor,
                    **_kw: Any,
                ) -> Any:
                    seen_h3_devices.append((hs.device, encoder_hidden_states.device))
                    return SimpleNamespace(sample=torch.zeros_like(hs))

            pipe_cuda_h3 = QuantFuncMiniMaxH3ImagePipeline(
                transformer=_CudaSpyTransformer(),  # type: ignore[arg-type]
                vae=cpu_vae,
            )
            out_cuda = pipe_cuda_h3(
                prompt_embeds=cuda_embeds,
                latents=cuda_latents,
                width=128,
                height=128,
                num_inference_steps=2,
                output_type="pil",
            )
            assert len(out_cuda.images) == 1
            assert out_cuda.images[0].size == (128, 128)
            assert len(seen_h3_devices) == 2
            assert all(hs_d == cuda_dev and enc_d == cuda_dev for hs_d, enc_d in seen_h3_devices)

            # Also verify MOSS-Image with CUDA prompt_embeds & latents keeps CUDA device
            seen_moss_devices: list[tuple[torch.device, torch.device]] = []

            class _CudaSpyMossTransformer:
                device = torch.device("cpu")
                dtype = torch.float32
                latent_channels = 128
                _device_id = 0
                _lib = pipe_moss.transformer._lib

                def _spatial_scale(self) -> int:
                    return 16

                def reset_request_state(self) -> None:
                    pass

                def __call__(
                    self,
                    hs: torch.Tensor,
                    *,
                    encoder_hidden_states: torch.Tensor,
                    **_kw: Any,
                ) -> Any:
                    seen_moss_devices.append((hs.device, encoder_hidden_states.device))
                    return (torch.zeros_like(hs),)

            pipe_cuda_moss = QuantFuncMOSSImagePipeline(
                transformer=_CudaSpyMossTransformer(),  # type: ignore[arg-type]
                scheduler=FlowMatchResMultistepScheduler(num_train_timesteps=1000, shift=5.0),
            )
            out_moss_lat = pipe_cuda_moss(
                prompt_embeds=torch.randn((1, 4, 4096), device=cuda_dev, dtype=torch.float32),
                latents=torch.randn((1, 128, 4, 4), device=cuda_dev, dtype=torch.float32),
                width=64,
                height=64,
                num_inference_steps=2,
                guidance_scale=1.0,
                output_type="latent",
            )
            assert out_moss_lat.images.device == cuda_dev
            assert len(seen_moss_devices) == 2
            assert all(hs_d == cuda_dev and enc_d == cuda_dev for hs_d, enc_d in seen_moss_devices)

        # Standard CPU fp32 nn.Module VAE (Conv3d with bias, zero internal casts) + bf16 (CUDA on GPU) H3-Image
        from PIL import Image

        class _StrictCpuFp32ConvVAE(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.enc_conv = torch.nn.Conv3d(
                    3, 24, kernel_size=(1, 16, 16), stride=(1, 16, 16), bias=True, dtype=torch.float32
                )
                self.dec_conv = torch.nn.Conv3d(
                    24, 3, kernel_size=(1, 1, 1), stride=1, bias=True, dtype=torch.float32
                )
                self.config = SimpleNamespace(
                    pixel_norm_type="imagenet",
                    latents_mean=[0.0] * 24,
                    latents_std=[1.0] * 24,
                    spatial_compression=16,
                )

            def encode(self, x: torch.Tensor) -> Any:
                lat = self.enc_conv(x)
                return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: lat))

            def decode(self, z: torch.Tensor, return_dict: bool = False) -> Any:
                proj = self.dec_conv(z)
                px = torch.nn.functional.interpolate(
                    proj[:, :, 0, :, :], scale_factor=16, mode="nearest"
                ).unsqueeze(2)
                return (px,) if not return_dict else SimpleNamespace(sample=px)

        eff_bf16_dev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        strict_cpu_vae = _StrictCpuFp32ConvVAE()
        seen_bf16_refs: list[torch.Tensor] = []
        seen_bf16_steps: list[tuple[torch.device, torch.dtype]] = []

        class _CudaBf16SpyTransformer:
            device = torch.device("cpu")
            dtype = torch.bfloat16
            _preset = pipe_h3.transformer._preset
            _device_id = 0
            _lib = pipe_h3.transformer._lib
            pdd_steps = 6
            pdd_sigmas = pipe_h3.transformer.pdd_sigmas

            def _video_in_channels(self) -> int:
                return 24

            def _text_dim(self) -> int:
                return 5120

            def _spatial_scale(self) -> int:
                return 16

            def _patch_sizes(self) -> tuple[int, int, int]:
                return (1, 2, 2)

            def set_sample_sigmas(self, *_a: Any, **_kw: Any) -> None:
                pass

            def set_image_conditions(self, *, refs: Any = None, **_kw: Any) -> None:
                if refs:
                    for entry in refs:
                        seen_bf16_refs.append(entry["latent"])

            def reset_request_state(self) -> None:
                pass

            def __call__(
                self,
                hs: torch.Tensor,
                *,
                encoder_hidden_states: torch.Tensor,
                **_kw: Any,
            ) -> Any:
                seen_bf16_steps.append((hs.device, hs.dtype))
                assert encoder_hidden_states.device == eff_bf16_dev
                assert encoder_hidden_states.dtype == torch.bfloat16
                return SimpleNamespace(sample=torch.zeros_like(hs))

        pipe_bf16_strict = QuantFuncMiniMaxH3ImagePipeline(
            transformer=_CudaBf16SpyTransformer(),  # type: ignore[arg-type]
            vae=strict_cpu_vae,
        )
        bf16_embeds = torch.randn((1, 4, 5120), device=eff_bf16_dev, dtype=torch.bfloat16)

        t2i_out = pipe_bf16_strict(
            prompt_embeds=bf16_embeds,
            width=128,
            height=128,
            num_inference_steps=2,
            output_type="pil",
        )
        assert len(t2i_out.images) == 1 and t2i_out.images[0].size == (128, 128)
        assert seen_bf16_steps == [(eff_bf16_dev, torch.bfloat16), (eff_bf16_dev, torch.bfloat16)]

        ref_pil = Image.new("RGB", (64, 64), color=(140, 90, 50))
        edit_out = pipe_bf16_strict(
            prompt_embeds=bf16_embeds,
            image=ref_pil,
            width=128,
            height=128,
            num_inference_steps=2,
            output_type="pil",
        )
        assert len(edit_out.images) == 1 and edit_out.images[0].size == (128, 128)
        assert len(seen_bf16_refs) == 1
        assert seen_bf16_refs[0].device == eff_bf16_dev
        assert seen_bf16_refs[0].dtype == torch.bfloat16

        # BUG-5 regression E2E: CDLL CUDA transformer + CPU prompt_embeds (TE offload) on FLUX.2 & Wan
        # must execute on cuda:0 and auto-stage CPU conditioning tensors onto cuda:0 (no QF:K_RT_15)
        if torch.cuda.is_available():
            from contextlib import nullcontext

            from quantfunc.pipelines.flux2 import QuantFuncFlux2Pipeline
            from quantfunc.pipelines.wan import QuantFuncWanPipeline

            cuda_dev0 = torch.device("cuda:0")
            stub_cdll = _StubCDLL()

            seen_flux2_devs: list[tuple[torch.device, torch.device, torch.device]] = []

            class _CdLLSpyFlux2Transformer:
                device = torch.device("cpu")
                dtype = torch.float32
                latent_channels = 128
                guidance_embed = False
                _device_id = 0
                _lib = stub_cdll

                def _spatial_scale(self) -> int:
                    return 16

                def effective_condition_select(self) -> Any:
                    return None

                def reset_request_state(self) -> None:
                    pass

                def end_session_if_open(self) -> None:
                    pass

                def cache_context(self, _name: str) -> Any:
                    return nullcontext()

                def __call__(
                    self,
                    hs: torch.Tensor,
                    *,
                    encoder_hidden_states: torch.Tensor,
                    ref_latents: Any = None,
                    **_kw: Any,
                ) -> tuple[torch.Tensor]:
                    ref_d = ref_latents[0].device if ref_latents else hs.device
                    seen_flux2_devs.append((hs.device, encoder_hidden_states.device, ref_d))
                    return (torch.zeros_like(hs),)

            pipe_klein_cpu_pe = QuantFuncFlux2Pipeline(transformer=_CdLLSpyFlux2Transformer())  # type: ignore[arg-type]
            out_klein = pipe_klein_cpu_pe(
                prompt_embeds=torch.randn((1, 4, 12288), device="cpu", dtype=torch.float32),
                ref_latents=[torch.randn((1, 128, 4, 4), device="cpu", dtype=torch.float32)],
                width=64,
                height=64,
                num_inference_steps=2,
                guidance_scale=1.0,
                output_type="latent",
            )
            assert out_klein.images.device == cuda_dev0
            assert len(seen_flux2_devs) == 2
            assert all(d == (cuda_dev0, cuda_dev0, cuda_dev0) for d in seen_flux2_devs)

            seen_wan_devs: list[tuple[torch.device, torch.device]] = []

            class _CdLLSpyWanTransformer:
                device = torch.device("cpu")
                dtype = torch.float32
                in_channels = 16
                out_channels = 16
                _preset = None
                _device_id = 0
                _lib = stub_cdll

                def _spatial_scale(self) -> int:
                    return 8

                def reset_request_state(self) -> None:
                    pass

                def end_session_if_open(self) -> None:
                    pass

                def can_batch_cfg_pair(self, *_a: Any, **_kw: Any) -> bool:
                    return False

                def cache_context(self, _name: str) -> Any:
                    return nullcontext()

                def __call__(
                    self,
                    hs: torch.Tensor,
                    enc: torch.Tensor,
                    **_kw: Any,
                ) -> Any:
                    seen_wan_devs.append((hs.device, enc.device))
                    return SimpleNamespace(sample=torch.zeros_like(hs))

            pipe_wan_cpu_pe = QuantFuncWanPipeline(transformer=_CdLLSpyWanTransformer())  # type: ignore[arg-type]
            out_wan = pipe_wan_cpu_pe(
                prompt_embeds=torch.randn((1, 4, 4096), device="cpu", dtype=torch.float32),
                negative_prompt_embeds=torch.randn((1, 4, 4096), device="cpu", dtype=torch.float32),
                height=32,
                width=32,
                num_frames=5,
                num_inference_steps=2,
                guidance_scale=5.0,
                output_type="latent",
            )
            assert out_wan.frames.device == cuda_dev0
            assert len(seen_wan_devs) == 4
            assert all(hs_d == cuda_dev0 and enc_d == cuda_dev0 for hs_d, enc_d in seen_wan_devs)
    finally:
        pipe_h3.transformer.close()
        pipe_moss.transformer.close()


def test_moss_refine_default_override_and_call_restore(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """S03 + M-S2: MOSS default step-0 refine on >=0.0.28, explicit 0.0 override, __call__ non-clobbering merge + finally restore."""
    moss_ckpt = _make_moss_ckpt(tmp_path / "moss_s03.safetensors", in_channels=128)
    lib28 = FakeQFLib(engine_version=(0, 0, 28))
    pipe = load_moss_image_pipeline(
        moss_ckpt,
        lib=lib28,
        torch_dtype=torch.float32,
        attach_hooks=False,
    )
    try:
        # 1. Default MOSS on >=0.0.28 emits 5.0 / first (omitting refine_algo so engine selects)
        pos = torch.randn((1, 8, 4096), dtype=torch.float32)
        pipe(
            prompt_embeds=pos,
            width=64,
            height=64,
            num_inference_steps=4,
            guidance_scale=1.0,
            output_type="latent",
        )
        opts_def = lib28.sessions[-1]["options"]
        assert opts_def["refine_step_pct"] == pytest.approx(5.0)
        assert "refine_algo" not in opts_def
        assert opts_def["refine_step_anchor"] == "first"

        # 2. Explicit 0.0 suppresses Engine 25% fallback & QF_REFINE_STEP_PCT env (without exposing refine_algo)
        monkeypatch.setenv("QF_REFINE_STEP_PCT", "25")
        monkeypatch.setenv("QF_REFINE_ALGO", "2xq4")
        pipe.transformer.set_refine_options(refine_step_pct=0.0)
        pipe(
            prompt_embeds=pos,
            width=64,
            height=64,
            num_inference_steps=4,
            guidance_scale=1.0,
            output_type="latent",
        )
        opts_zero = lib28.sessions[-1]["options"]
        assert opts_zero["refine_step_pct"] == pytest.approx(0.0)
        assert "refine_algo" not in opts_zero

        # 2b. refine_algo is rejected fail-closed on transformer.set_refine_options & pipe.__call__
        assert not hasattr(pipe.transformer, "refine_algo")
        with pytest.raises(TypeError, match="refine_algo"):
            pipe.transformer.set_refine_options(refine_step_pct=10.0, refine_algo="2xq4")  # type: ignore[call-arg]
        with pytest.raises(TypeError, match="refine_algo"):
            pipe(
                prompt_embeds=pos,
                width=64,
                height=64,
                num_inference_steps=2,
                guidance_scale=1.0,
                output_type="latent",
                refine_algo="2xq4",  # type: ignore[call-arg]
            )

        # 3. Pre-configure pair (20.0, 'last'): __call__(refine_step_pct=0.0) preserves siblings & restores in finally
        pipe.transformer.set_refine_options(
            refine_step_pct=20.0,
            refine_step_anchor="last",
        )
        observed_during_call: list[tuple[float | None, str | None]] = []

        def _capture_step(_pipe: Any, _idx: int, _t: Any, _cb: Any) -> None:
            observed_during_call.append(pipe.transformer._snapshot_refine_options())

        pipe(
            prompt_embeds=pos,
            width=64,
            height=64,
            num_inference_steps=2,
            guidance_scale=1.0,
            output_type="latent",
            refine_step_pct=0.0,
            callback_on_step_end=_capture_step,
        )
        assert observed_during_call and all(snap == (0.0, "last") for snap in observed_during_call)
        assert lib28.sessions[-1]["options"]["refine_step_pct"] == pytest.approx(0.0)
        assert "refine_algo" not in lib28.sessions[-1]["options"]
        assert pipe.transformer._snapshot_refine_options() == (20.0, "last")

        # 3b. Calling with restored pct=20.0 omits refine_algo even when QF_REFINE_ALGO env is set
        pipe(
            prompt_embeds=pos,
            width=64,
            height=64,
            num_inference_steps=2,
            guidance_scale=1.0,
            output_type="latent",
        )
        opts_restored = lib28.sessions[-1]["options"]
        assert opts_restored["refine_step_pct"] == pytest.approx(20.0)
        assert "refine_algo" not in opts_restored
        assert opts_restored["refine_step_anchor"] == "last"

        # 4. Exception during __call__ STILL restores exact prior 2-tuple atomically
        def _boom(_pipe: Any, _idx: int, _t: Any, _cb: Any) -> None:
            raise RuntimeError("injected step failure")

        with pytest.raises(RuntimeError, match="injected step failure"):
            pipe(
                prompt_embeds=pos,
                width=64,
                height=64,
                num_inference_steps=2,
                guidance_scale=1.0,
                output_type="latent",
                refine_step_pct=10.0,
                callback_on_step_end=_boom,
            )
        assert pipe.transformer._snapshot_refine_options() == (20.0, "last")

        # 5. Mutation M-S2: removing finally restore in QuantFuncMOSSImagePipeline.__call__ turns restore check RED!
        call_src = textwrap.dedent(inspect.getsource(QuantFuncMOSSImagePipeline.__call__))
        mut_src = call_src.replace("if prev_refine is not None:", "if False:", 1)
        assert mut_src != call_src
        import quantfunc.pipelines.moss_image as moss_pipe_mod

        ns_mut: dict[str, Any] = {}
        exec(mut_src, moss_pipe_mod.__dict__, ns_mut)
        with monkeypatch.context() as mp:
            mp.setattr(QuantFuncMOSSImagePipeline, "__call__", ns_mut["__call__"])
            pipe(
                prompt_embeds=pos,
                width=64,
                height=64,
                num_inference_steps=2,
                guidance_scale=1.0,
                output_type="latent",
                refine_step_pct=0.0,
            )
            with pytest.raises(AssertionError):
                assert pipe.transformer._snapshot_refine_options() == (20.0, "last")
        pipe.transformer.set_refine_options(refine_step_pct=20.0, refine_step_anchor="last")
    finally:
        pipe.transformer.close()


def test_h3_image_default_refine_and_zero_suppress(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Track 3 v2.2: MiniMax-H3-Image has _ENGINE_HAS_DEFAULT_REFINE=False and single-key native refine_steps on >=0.0.30."""
    ckpt = _make_h3_image_ckpt(tmp_path / "h3_img_def_ref.safetensors")
    lib30 = FakeQFLib(engine_version=(0, 0, 30))
    m_img = QuantFuncMiniMaxH3ImageTransformer2DModel.from_pretrained(
        ckpt, lib=lib30, torch_dtype=torch.float32
    )
    try:
        monkeypatch.delenv("QF_REFINE_STEP_PCT", raising=False)
        assert m_img._ENGINE_HAS_DEFAULT_REFINE is False
        opts_def = m_img._build_base_session_options(total_steps=6)
        assert "refine_step_pct" not in opts_def
        assert "refine_steps" not in opts_def
        assert "refine_algo" not in opts_def
        assert "refine_step_anchor" not in opts_def

        # P0 #3: On Engine >= 0.0.30, explicit refine_steps=0 unconditionally emits {"refine_steps": 0}
        # even when _ENGINE_HAS_DEFAULT_REFINE is False and QF_REFINE_STEP_PCT is unset
        m_img.set_refine_options(refine_steps=0)
        opts_zero = m_img._build_base_session_options(total_steps=6)
        assert opts_zero["refine_steps"] == 0
        assert "refine_step_pct" not in opts_zero
        assert "refine_algo" not in opts_zero
        assert "refine_step_anchor" not in opts_zero

        # Explicit refine_steps=2 + anchor='ends' emits native integer refine_steps on 0.0.30 (single-key wire)
        m_img.set_refine_options(refine_steps=2, refine_step_anchor="ends")
        opts_ends = m_img._build_base_session_options(total_steps=6)
        assert opts_ends["refine_steps"] == 2
        assert "refine_step_pct" not in opts_ends
        assert opts_ends["refine_step_anchor"] == "ends"
        assert "refine_algo" not in opts_ends

        # Legacy 0.0.29 Mutation UT-A2-M4: flipping _ENGINE_HAS_DEFAULT_REFINE toggles legacy 0.0 suppression
        lib29 = FakeQFLib(engine_version=(0, 0, 29))
        m_img.set_refine_options(refine_steps=0)
        with monkeypatch.context() as mp:
            mp.setattr(m_img, "_lib", lib29)
            mp.setattr(m_img, "_cached_engine_default_refine", None, raising=False)
            assert "refine_step_pct" not in m_img._build_base_session_options(total_steps=6)
            mp.setattr(m_img, "_ENGINE_HAS_DEFAULT_REFINE", True)
            mp.setattr(m_img, "_cached_engine_default_refine", None, raising=False)
            mut_opts = m_img._build_base_session_options(total_steps=6)
            assert mut_opts.get("refine_step_pct") == pytest.approx(0.0)
    finally:
        m_img.close()


def _install_h3_image_fast_clip_spy(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    import quantfunc.models.clip as clip_mod

    created: list[Any] = []

    class _SpyFastClip:
        def __init__(self, weights_path: Any, **kw: Any) -> None:
            self.weights_path = str(weights_path)
            self.init_kwargs = dict(kw)
            self.device_id = int(kw.get("device_id", 0))
            self.info = SimpleNamespace(hidden_size=5120, num_layers=50, vocab_size=151936, act_dtype_id=2)
            self.encode_calls: list[dict[str, Any]] = []
            self.close_calls = 0
            self._closed = False
            created.append(self)

        @property
        def is_closed(self) -> bool:
            return self._closed

        def _resolve_output_device(self, _torch_mod: Any) -> torch.device:
            return torch.device("cpu")

        def encode(self, input_ids: Any = None, **kw: Any) -> torch.Tensor:
            self.encode_calls.append({"input_ids": input_ids, **kw})
            seq = int(input_ids.shape[1]) if torch.is_tensor(input_ids) else 4
            return torch.ones((1, seq, 5120), dtype=torch.float32) * 0.1

        def close(self) -> None:
            self.close_calls += 1
            self._closed = True

    monkeypatch.setattr(clip_mod, "FastClipEncoder", _SpyFastClip)
    return created


def test_h3_image_text_encoder_path_and_tokenizer_resolution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify H3-Image text_encoder_path adapter mounting and tokenizer dir/parent/embedded resolution."""
    import quantfunc.pipelines.minimax_h3 as h3_pipe_mod

    ckpt = _make_h3_image_ckpt(tmp_path / "h3_img_te.safetensors")
    created_tes = _install_h3_image_fast_clip_spy(monkeypatch)
    tok_load_paths: list[str] = []

    class _FakeAutoTok:
        @staticmethod
        def from_pretrained(path: str) -> Any:
            tok_load_paths.append(path)

            def _tok(text: Any, **_kw: Any) -> dict[str, torch.Tensor]:
                n = 4 if isinstance(text, str) else 3
                return {"input_ids": torch.ones((1, n), dtype=torch.long), "attention_mask": torch.ones((1, n), dtype=torch.long)}

            return _tok

    fake_transformers = SimpleNamespace(AutoTokenizer=_FakeAutoTok)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    # (a) Tokenizer resolved from model_id_or_path/tokenizer
    model_dir = tmp_path / "model_root"
    (model_dir / "tokenizer").mkdir(parents=True)
    clip_file = tmp_path / "clips" / "qwen3_vl.safetensors"
    _write_safetensors(clip_file, {"dummy.weight": ([1], "F32", struct.pack("<f", 1.0))})

    xfm = QuantFuncMiniMaxH3ImageTransformer2DModel.from_pretrained(ckpt, lib=FakeQFLib(), torch_dtype=torch.float32)
    try:
        pipe_a = load_minimax_h3_image_pipeline(
            model_dir,
            transformer=xfm,
            text_encoder_path=clip_file,
            text_encoder_nvfp4_exec_mode="mxfp8",
            attach_hooks=False,
        )
        assert isinstance(pipe_a.text_encoder, h3_pipe_mod._DiffusersFastClipAdapter)
        assert created_tes[-1].init_kwargs["nvfp4_exec_mode"] == "mxfp8"
        assert tok_load_paths[-1] == str(model_dir / "tokenizer")
        cond_a, uncond_a, _ = pipe_a.encode_prompt("hi")
        assert cond_a.shape == (1, 4, 5120) and uncond_a is None
        pipe_a.close()
        assert created_tes[-1].close_calls == 1

        # (b) Tokenizer resolved from text_encoder_path.parent when model_id_or_path is a file
        (clip_file.parent / "tokenizer_config.json").write_text("{}", encoding="utf-8")
        pipe_b = load_minimax_h3_image_pipeline(
            ckpt,
            transformer=xfm,
            text_encoder_path=clip_file,
            attach_hooks=False,
        )
        assert tok_load_paths[-1] == str(clip_file.parent)
        cond_b, _, _ = pipe_b.encode_prompt("hi")
        assert cond_b.shape == (1, 4, 5120)
        pipe_b.close()

        # (c) Embedded *_tokenizer_json in safetensors metadata
        emb_clip = tmp_path / "embedded_only" / "qwen3_emb.safetensors"
        _write_safetensors(
            emb_clip,
            {"dummy.weight": ([1], "F32", struct.pack("<f", 1.0))},
            metadata={
                "bad_tokenizer_json": "{not-valid",
                "qwen3_tokenizer_json": json.dumps({"version": "1.0"}),
            },
        )

        class _FakeTokObj:
            def token_to_id(self, tok: str) -> int | None:
                return 9 if tok == "<|endoftext|>" else None

            def encode(self, text: str) -> Any:
                n = max(1, len(text.split()) + 1)
                return SimpleNamespace(ids=list(range(1, 1 + n)), attention_mask=[1] * n)

        class _FakeTokenizerCls:
            @staticmethod
            def from_str(raw: str) -> Any:
                parsed = json.loads(raw)
                assert parsed["version"] == "1.0"
                return _FakeTokObj()

        monkeypatch.setitem(sys.modules, "tokenizers", SimpleNamespace(Tokenizer=_FakeTokenizerCls))
        pipe_c = load_minimax_h3_image_pipeline(
            ckpt,
            transformer=xfm,
            text_encoder_path=emb_clip,
            attach_hooks=False,
        )
        assert isinstance(pipe_c.tokenizer, h3_img_pipe_mod._EmbeddedJsonTokenizer)
        cond_c, _, _ = pipe_c.encode_prompt("hi")
        assert cond_c.shape == (1, 2, 5120)
        batch_tok = pipe_c.tokenizer(["a", "a b c"], return_tensors="pt", padding=True)
        assert tuple(batch_tok["input_ids"].shape) == (2, 4)
        assert batch_tok["input_ids"][0, 3].item() == 9
        assert batch_tok["attention_mask"][0, 3].item() == 0
        pipe_c.close()

        # (d) Negative: mutual exclusion & invalid nvfp4_exec_mode
        te_before = len(created_tes)
        with pytest.raises(ValueError, match="text_encoder.*text_encoder_path"):
            load_minimax_h3_image_pipeline(
                ckpt,
                transformer=xfm,
                text_encoder=object(),
                text_encoder_path=emb_clip,
                attach_hooks=False,
            )
        with pytest.raises(ValueError, match="nvfp4_exec_mode"):
            load_minimax_h3_image_pipeline(
                ckpt,
                transformer=xfm,
                text_encoder_path=emb_clip,
                text_encoder_nvfp4_exec_mode="invalid",
                attach_hooks=False,
            )
        assert len(created_tes) == te_before
    finally:
        xfm.close()


def test_h3_image_no_tokenizer_prompt_embeds_ok_and_prompt_raises(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When neither dirs nor safetensors provide a tokenizer, prompt_embeds works and prompt= raises clearly."""
    ckpt = _make_h3_image_ckpt(tmp_path / "h3_img_notok.safetensors")
    bare_clip = tmp_path / "bare" / "clip.safetensors"
    _write_safetensors(bare_clip, {"dummy.weight": ([1], "F32", struct.pack("<f", 1.0))})
    created_tes = _install_h3_image_fast_clip_spy(monkeypatch)

    pipe = load_minimax_h3_image_pipeline(
        ckpt,
        text_encoder_path=bare_clip,
        torch_dtype=torch.float32,
        lib=FakeQFLib(),
        attach_hooks=False,
    )
    try:
        assert pipe.tokenizer is None
        assert pipe.text_encoder is not None
        # Positive: precomputed prompt_embeds succeeds without tokenizer
        emb = torch.randn((1, 4, 5120), dtype=torch.float32)
        cond, uncond, _ = pipe.encode_prompt(None, prompt_embeds=emb)
        assert cond.shape == (1, 4, 5120) and uncond is None
        out = pipe(
            prompt_embeds=emb,
            width=64,
            height=64,
            num_inference_steps=1,
            output_type="latent",
        )
        assert out.images.shape[0] == 1
        # Negative: prompt string raises explicit error mentioning tokenizer
        with pytest.raises(RuntimeError, match="tokenizer"):
            pipe.encode_prompt("hello")
        with pytest.raises(RuntimeError, match="tokenizer"):
            pipe(prompt="hello", width=64, height=64, num_inference_steps=1, output_type="latent")
    finally:
        pipe.close()
    assert created_tes[-1].close_calls == 1


def test_h3_image_close_ownership(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify H3-Image pipe.close() ownership, idempotency, mid-init cleanup, and M13 mutation arm."""
    ckpt = _make_h3_image_ckpt(tmp_path / "h3_img_own.safetensors")
    bare_clip = tmp_path / "own" / "clip.safetensors"
    _write_safetensors(bare_clip, {"dummy.weight": ([1], "F32", struct.pack("<f", 1.0))})
    created_tes = _install_h3_image_fast_clip_spy(monkeypatch)

    class _SpyObj:
        def __init__(self, tag: str, log: list[str]) -> None:
            self.tag = tag
            self._log = log
            self.close_calls = 0

        def close(self) -> None:
            self.close_calls += 1
            self._log.append(self.tag)

    events: list[str] = []
    ext_xfm = _SpyObj("ext_xfm", events)
    ext_xfm.dtype = torch.float32
    ext_vae = _SpyObj("ext_vae", events)

    # 1. Native pipeline owning only text_encoder leaves external transformer & vae untouched
    with load_minimax_h3_image_pipeline(
        ckpt,
        transformer=ext_xfm,
        vae=ext_vae,
        text_encoder_path=bare_clip,
        attach_hooks=False,
    ) as pipe_own_te:
        assert isinstance(pipe_own_te, QuantFuncMiniMaxH3ImagePipeline)
        assert pipe_own_te._owned_components == (pipe_own_te.text_encoder,)
        te_spy = created_tes[-1]
    pipe_own_te.close()
    assert te_spy.close_calls == 1
    assert ext_xfm.close_calls == 0
    assert ext_vae.close_calls == 0

    # 2. Native pipeline owning all 3 closes all 3 idempotently
    created_xfms: list[_SpyObj] = []
    created_vaes: list[_SpyObj] = []
    monkeypatch.setattr(
        QuantFuncMiniMaxH3ImageTransformer2DModel,
        "from_pretrained",
        classmethod(lambda cls, *_a, **_kw: (created_xfms.append(_SpyObj("xfm", events)) or created_xfms[-1])),
    )
    monkeypatch.setattr(
        QuantFuncMiniMaxH3VideoVAE,
        "from_pretrained",
        classmethod(lambda cls, *_a, **_kw: (created_vaes.append(_SpyObj("vae", events)) or created_vaes[-1])),
    )
    pipe_all = load_minimax_h3_image_pipeline(
        ckpt,
        vae_path=ckpt,
        text_encoder_path=bare_clip,
        attach_hooks=False,
    )
    te_all = created_tes[-1]
    pipe_all.close()
    pipe_all.close()
    assert te_all.close_calls == 1
    assert created_vaes[-1].close_calls == 1
    assert created_xfms[-1].close_calls == 1

    # 3. External pipeline_cls with close(): chains existing close() and closes owned TE only
    class _ExtImgPipeWithClose:
        def __init__(self, *, transformer: Any, vae: Any = None, text_encoder: Any = None, **_kw: Any) -> None:
            self.transformer = transformer
            self.vae = vae
            self.text_encoder = text_encoder
            self.ext_close_calls = 0

        @classmethod
        def from_pretrained(cls, *_a: Any, **kw: Any) -> Any:
            return cls(**kw)

        def close(self) -> None:
            self.ext_close_calls += 1

    pipe_ext = load_minimax_h3_image_pipeline(
        ckpt,
        transformer=ext_xfm,
        vae=ext_vae,
        text_encoder_path=bare_clip,
        pipeline_cls=_ExtImgPipeWithClose,
        attach_hooks=False,
    )
    te_ext = created_tes[-1]
    pipe_ext.close()
    pipe_ext.close()
    assert pipe_ext.ext_close_calls == 1
    assert te_ext.close_calls == 1
    assert ext_xfm.close_calls == 0
    assert ext_vae.close_calls == 0

    # 4. Mid-construction failure cleans up (te, vae, xfm) in reverse order
    class _BoomPipe:
        @classmethod
        def from_pretrained(cls, *_a: Any, **_kw: Any) -> Any:
            raise RuntimeError("boom h3 img")

    events.clear()
    orig_close_te = created_tes[-1].__class__.close

    def _tracked_close(self_te: Any) -> None:
        events.append("te")
        orig_close_te(self_te)

    monkeypatch.setattr(created_tes[-1].__class__, "close", _tracked_close)
    with pytest.raises(RuntimeError, match="boom h3 img"):
        load_minimax_h3_image_pipeline(
            ckpt,
            vae_path=ckpt,
            text_encoder_path=bare_clip,
            pipeline_cls=_BoomPipe,
            attach_hooks=False,
        )
    assert events == ["te", "vae", "xfm"]
    assert created_tes[-1].close_calls == 1
    assert created_vaes[-1].close_calls == 1
    assert created_xfms[-1].close_calls == 1

    # 5. Mutation M13 (image): removing created_text_encoder from except cleanup turns leak check RED
    src = textwrap.dedent(inspect.getsource(h3_img_pipe_mod.load_minimax_h3_image_pipeline))
    mut_src = src.replace(
        "for obj in (created_text_encoder, created_vae, created_transformer):",
        "for obj in (created_vae, created_transformer):",
        1,
    )
    assert mut_src != src
    ns_mut: dict[str, Any] = {}
    exec(mut_src, h3_img_pipe_mod.__dict__, ns_mut)
    with pytest.raises(RuntimeError, match="boom h3 img"):
        ns_mut["load_minimax_h3_image_pipeline"](
            ckpt,
            vae_path=ckpt,
            text_encoder_path=bare_clip,
            pipeline_cls=_BoomPipe,
            attach_hooks=False,
        )
    with pytest.raises(AssertionError):
        assert created_tes[-1].close_calls == 1

    # Mutation M13 (image pipe.close): closing external transformer instead of owned components turns assertion RED
    close_src = textwrap.dedent(inspect.getsource(QuantFuncMiniMaxH3ImagePipeline.close))
    mut_close_src = close_src.replace(
        "close_pipeline_components(*self._owned_components)",
        "close_pipeline_components(self.transformer)",
        1,
    )
    assert mut_close_src != close_src
    ns_close: dict[str, Any] = {}
    exec(mut_close_src, h3_img_pipe_mod.__dict__, ns_close)
    with monkeypatch.context() as mp:
        mp.setattr(QuantFuncMiniMaxH3ImagePipeline, "close", ns_close["close"])
        p_mut = load_minimax_h3_image_pipeline(
            ckpt,
            transformer=ext_xfm,
            text_encoder_path=bare_clip,
            attach_hooks=False,
        )
        p_mut.close()
        with pytest.raises(AssertionError):
            assert created_tes[-1].close_calls == 1
        with pytest.raises(AssertionError):
            assert ext_xfm.close_calls == 0


def test_h3_image_fastclip_skips_h2d_tokenizer_contract_and_header_vuln(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify H3-Image skips H2D for FastClip, enforces tokenizer/header contracts, and aligns multi-GPU te_device_id."""
    import quantfunc.pipelines.minimax_h3 as h3_pipe_mod
    from quantfunc.core.config import ParallelConfig

    ckpt = _make_h3_image_ckpt(tmp_path / "h3_img_r2.safetensors")
    clip_file = tmp_path / "clips_r2" / "clip.safetensors"
    _write_safetensors(clip_file, {"dummy.weight": ([1], "F32", struct.pack("<f", 1.0))})
    created_tes = _install_h3_image_fast_clip_spy(monkeypatch)

    # 1. _encode_single_prompt skips H2D for _DiffusersFastClipAdapter (dict and tensor tokenizer outputs)
    xfm = QuantFuncMiniMaxH3ImageTransformer2DModel.from_pretrained(ckpt, lib=FakeQFLib(), torch_dtype=torch.float32)
    try:
        pipe = load_minimax_h3_image_pipeline(
            ckpt,
            transformer=xfm,
            text_encoder_path=clip_file,
            attach_hooks=False,
        )
        te_spy = created_tes[-1]
        assert pipe.text_encoder._accepts_host_tokens is True
        monkeypatch.setattr(te_spy, "_resolve_output_device", lambda _t: torch.device("cuda:0"))
        monkeypatch.setattr(
            h3_img_pipe_mod,
            "_resolve_module_device",
            lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("H2D device resolution must be skipped for FastClip")),
        )

        # Dict output from tokenizer stays on CPU
        pipe.tokenizer = lambda _txt, **_kw: {
            "input_ids": torch.ones((1, 3), dtype=torch.long),
            "attention_mask": torch.ones((1, 3), dtype=torch.long),
        }
        cond_d, _, _ = pipe.encode_prompt("hi")
        assert cond_d.shape == (1, 3, 5120)
        assert te_spy.encode_calls[-1]["input_ids"].device.type == "cpu"
        assert te_spy.encode_calls[-1]["attention_mask"].device.type == "cpu"

        # Bare tensor output from tokenizer stays on CPU
        pipe.tokenizer = lambda _txt, **_kw: torch.ones((1, 2), dtype=torch.long)
        cond_t, _, _ = pipe.encode_prompt("hi")
        assert cond_t.shape == (1, 2, 5120)
        assert te_spy.encode_calls[-1]["input_ids"].device.type == "cpu"
        pipe.close()

        # Non-host text encoder still invokes _resolve_module_device
        dev_calls: list[str] = []
        monkeypatch.setattr(
            h3_img_pipe_mod,
            "_resolve_module_device",
            lambda _m, fb: (dev_calls.append("called") or fb),
        )

        def _non_host_te(input_ids: Any = None, attention_mask: Any = None, **_kw: Any) -> Any:
            del attention_mask
            return torch.ones((1, int(input_ids.shape[1]), 5120), dtype=torch.float32)

        pipe_ext_te = QuantFuncMiniMaxH3ImagePipeline(
            transformer=xfm,
            text_encoder=_non_host_te,
            tokenizer=lambda _txt, **_kw: {
                "input_ids": torch.ones((1, 2), dtype=torch.long),
                "attention_mask": torch.ones((1, 2), dtype=torch.long),
            },
        )
        pipe_ext_te.encode_prompt("hi")
        assert dev_calls == ["called"]

        # 2. _EmbeddedJsonTokenizer full contract (empty prompt, truncation, padding, return_tensors, pad_id chain)
        class _ChainTok:
            def __init__(
                self,
                *,
                padding: Any = None,
                token_map: dict[str, int] | None = None,
                model_max_length: int | None = None,
                truncation: Any = None,
                empty_for_blank: bool = True,
                bad_mask: bool = False,
            ) -> None:
                self.padding = padding
                self._map = dict(token_map or {})
                self.model_max_length = model_max_length
                self.truncation = truncation
                self._empty_for_blank = empty_for_blank
                self._bad_mask = bad_mask

            def token_to_id(self, tok: str) -> int | None:
                return self._map.get(tok)

            def encode(self, text: str) -> Any:
                if text == "" and self._empty_for_blank:
                    return SimpleNamespace(ids=[], attention_mask=([1] if self._bad_mask else []))
                toks = text.split()
                ids = list(range(10, 10 + len(toks)))
                mask = [1] * (len(ids) + (1 if self._bad_mask else 0))
                return SimpleNamespace(ids=ids, attention_mask=mask)

        # pad_token_id fallback chain: padding["pad_id"] -> <|endoftext|> -> <pad> -> </s> -> 0
        assert h3_img_pipe_mod._EmbeddedJsonTokenizer(_ChainTok(padding={"pad_id": 42}, token_map={"<|endoftext|>": 9})).pad_token_id == 42
        assert h3_img_pipe_mod._EmbeddedJsonTokenizer(_ChainTok(token_map={"<|endoftext|>": 9, "<pad>": 7})).pad_token_id == 9
        assert h3_img_pipe_mod._EmbeddedJsonTokenizer(_ChainTok(token_map={"<pad>": 7, "</s>": 2})).pad_token_id == 7
        assert h3_img_pipe_mod._EmbeddedJsonTokenizer(_ChainTok(token_map={"</s>": 2})).pad_token_id == 2
        assert h3_img_pipe_mod._EmbeddedJsonTokenizer(_ChainTok()).pad_token_id == 0

        tok_emb = h3_img_pipe_mod._EmbeddedJsonTokenizer(_ChainTok(token_map={"<|endoftext|>": 9}))
        # Empty prompt "" (default negative_prompt=None under do_cfg=True) produces seq_len >= 1
        empty_out = tok_emb("", return_tensors="pt", padding=True, truncation=True)
        assert empty_out["input_ids"].tolist() == [[9]]
        assert empty_out["attention_mask"].tolist() == [[1]]

        # End-to-end CFG with negative_prompt=None uses empty prompt safely
        pipe_cfg = QuantFuncMiniMaxH3ImagePipeline(
            transformer=xfm,
            text_encoder=h3_pipe_mod._DiffusersFastClipAdapter(te_spy),
            tokenizer=tok_emb,
        )
        cond_cfg, uncond_cfg, _ = pipe_cfg.encode_prompt("a b", negative_prompt=None, do_cfg=True)
        assert cond_cfg.shape == (1, 2, 5120) and uncond_cfg is not None and uncond_cfg.shape == (1, 1, 5120)

        # Truncation & max_length
        trunc_out = tok_emb("a b c d", return_tensors="pt", truncation=True, max_length=2)
        assert trunc_out["input_ids"].tolist() == [[10, 11]]
        assert trunc_out["attention_mask"].tolist() == [[1, 1]]
        trunc_str = tok_emb("a b c d", return_tensors=None, truncation="longest_first", max_length=2)
        assert trunc_str == {"input_ids": [[10, 11]], "attention_mask": [[1, 1]]}
        no_trunc = tok_emb("a b c d", return_tensors=None, truncation="do_not_truncate", max_length=2)
        assert len(no_trunc["input_ids"][0]) == 4

        tok_default_max = h3_img_pipe_mod._EmbeddedJsonTokenizer(_ChainTok(model_max_length=2))
        assert tok_default_max("a b c d", return_tensors=None, truncation=True)["input_ids"] == [[10, 11]]
        tok_cfg_max = h3_img_pipe_mod._EmbeddedJsonTokenizer(_ChainTok(truncation={"max_length": 3}))
        assert tok_cfg_max("a b c d", return_tensors=None, truncation=True)["input_ids"] == [[10, 11, 12]]

        # Padding modes & return_tensors=None
        pad_max = tok_emb(["a", "a b"], return_tensors=None, padding="max_length", max_length=4)
        assert pad_max["input_ids"] == [[10, 9, 9, 9], [10, 11, 9, 9]]
        assert pad_max["attention_mask"] == [[1, 0, 0, 0], [1, 1, 0, 0]]
        pad_none = tok_emb(["a", "a b c"], return_tensors=None, padding="do_not_pad")
        assert [len(r) for r in pad_none["input_ids"]] == [1, 3]
        pad_false = tok_emb(["a", "a b c"], return_tensors=None, padding=False)
        assert [len(r) for r in pad_false["input_ids"]] == [1, 3]
        pad_longest = tok_emb(["a", "a b c"], return_tensors=None, padding="longest")
        assert [len(r) for r in pad_longest["input_ids"]] == [3, 3]

        # Negative validation
        with pytest.raises(ValueError, match="max_length"):
            tok_emb("a", padding="max_length")
        for bad_call in (
            {"text": "a", "return_tensors": "np"},
            {"text": "a", "padding": "invalid"},
            {"text": "a", "padding": 123},
            {"text": "a", "truncation": "invalid"},
            {"text": "a", "max_length": 0},
            {"text": "a", "max_length": -2},
            {"text": "a", "max_length": True},
            {"text": []},
            {"text": b"bytes"},
            {"text": bytearray(b"bytes")},
            {"text": None},
            {"text": ["ok", 123]},
        ):
            with pytest.raises(ValueError):
                tok_emb(**bad_call)  # type: ignore[arg-type]

        bad_mask_tok = h3_img_pipe_mod._EmbeddedJsonTokenizer(_ChainTok(bad_mask=True))
        with pytest.raises(ValueError, match="attention_mask"):
            bad_mask_tok("a b")

        # 3. Malformed / malicious safetensors headers & NUL model_id_or_path (Dim 3 security negative tests)
        def _write_raw(name: str, data: bytes) -> Path:
            p = tmp_path / "bad_headers" / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
            return p

        monkeypatch.setitem(
            sys.modules,
            "tokenizers",
            SimpleNamespace(Tokenizer=SimpleNamespace(from_str=lambda _s: _ChainTok())),
        )
        malformed_files = (
            _write_raw("short_len.safetensors", b"\x01\x02\x03\x04"),
            _write_raw("zero_hdr.safetensors", struct.pack("<Q", 0)),
            _write_raw("huge_hdr.safetensors", struct.pack("<Q", h3_img_pipe_mod._MAX_SAFETENSORS_HEADER_BYTES + 1)),
            _write_raw("fake_64mib_10b.safetensors", struct.pack("<Q", h3_img_pipe_mod._MAX_SAFETENSORS_HEADER_BYTES) + b"{}"),
            _write_raw("trunc_hdr.safetensors", struct.pack("<Q", 100) + b"{}"),
            _write_raw("bad_json.safetensors", struct.pack("<Q", 4) + b"{bad"),
            _write_raw("list_hdr.safetensors", struct.pack("<Q", 5) + b"[1,2]"),
            _write_raw("bad_meta.safetensors", struct.pack("<Q", 21) + b'{"__metadata__": [1]}'),
        )
        for mf in malformed_files:
            assert h3_img_pipe_mod._try_load_embedded_safetensors_tokenizer(mf) is None

        bad_meta_exact = json.dumps({"__metadata__": ["oops"]}).encode("utf-8")
        assert (
            h3_img_pipe_mod._try_load_embedded_safetensors_tokenizer(
                _write_raw("list_meta.safetensors", struct.pack("<Q", len(bad_meta_exact)) + bad_meta_exact)
            )
            is None
        )
        ws_meta = json.dumps({"__metadata__": {"qwen3_tokenizer_json": "   \n"}}).encode("utf-8")
        assert (
            h3_img_pipe_mod._try_load_embedded_safetensors_tokenizer(
                _write_raw("ws_meta.safetensors", struct.pack("<Q", len(ws_meta)) + ws_meta)
            )
            is None
        )

        # Missing `tokenizers` module returns None cleanly
        good_meta = json.dumps({"__metadata__": {"qwen3_tokenizer_json": json.dumps({"version": "1.0"})}}).encode("utf-8")
        valid_emb = _write_raw("valid_emb.safetensors", struct.pack("<Q", len(good_meta)) + good_meta)
        monkeypatch.setitem(sys.modules, "tokenizers", None)
        assert h3_img_pipe_mod._try_load_embedded_safetensors_tokenizer(valid_emb) is None

        # NUL byte in model_id_or_path fails closed
        with pytest.raises(ValueError):
            h3_img_pipe_mod._resolve_h3_image_tokenizer("bad\x00dir", clip_file)
        with pytest.raises(ValueError):
            load_minimax_h3_image_pipeline(
                "bad\x00dir",
                transformer=xfm,
                text_encoder_path=clip_file,
                attach_hooks=False,
            )

        # 4. _try_load_dir_tokenizer: tokenizer.json-only positive & AutoTokenizer failure fallback
        tok_json_dir = tmp_path / "tok_json_only"
        tok_json_dir.mkdir()
        (tok_json_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
        seen_paths: list[str] = []

        class _OkAutoTok:
            @staticmethod
            def from_pretrained(path: str) -> Any:
                seen_paths.append(path)
                return "ok-tok"

        monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=_OkAutoTok))
        assert h3_img_pipe_mod._try_load_dir_tokenizer(tok_json_dir) == "ok-tok"
        assert seen_paths == [str(tok_json_dir)]

        class _FailAutoTok:
            @staticmethod
            def from_pretrained(_path: str) -> Any:
                raise RuntimeError("broken tokenizer dir")

        monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=_FailAutoTok))
        assert h3_img_pipe_mod._try_load_dir_tokenizer(tok_json_dir) is None

        # 5. load_minimax_h3_image_pipeline: all 6 text_encoder_* & multi-GPU te_device_id priority
        for extra_kw, exp_dev in (
            ({"device_id": 2, "devices": [3], "parallel": {"devices": [4, 5]}}, 2),
            ({"parallel": ParallelConfig(devices=(2, 3)), "devices": [4]}, 4),
            ({"parallel": {"devices": [3, 4]}, "devices": [5]}, 5),
            ({"devices": [4]}, 4),
            ({"parallel": ParallelConfig(devices=()), "devices": [5]}, 5),
        ):
            p = load_minimax_h3_image_pipeline(
                ckpt,
                transformer=xfm,
                text_encoder_path=clip_file,
                text_encoder_attention_backend="int8",
                text_encoder_sparse_attn="balanced",
                text_encoder_offload_mode="resident",
                text_encoder_vram_budget_mb=4096,
                text_encoder_unload_after_encode=True,
                text_encoder_nvfp4_exec_mode="w4a16",
                attach_hooks=False,
                **extra_kw,
            )
            assert created_tes[-1].init_kwargs == {
                "device_id": exp_dev,
                "attention_backend": "int8",
                "sparse_attn": "balanced",
                "offload_mode": "resident",
                "vram_budget_mb": 4096,
                "unload_after_encode": True,
                "nvfp4_exec_mode": "w4a16",
                "config_json": None,
                "vision_config": None,
                "allow_minimax_vision_fallback": True,
            }
            p.close()

        # External transformer on cuda:1 propagates device_id=1 when no explicit device arg is given
        cuda1_xfm = SimpleNamespace(device=torch.device("cuda:1"), dtype=torch.float32)
        p_cuda1 = load_minimax_h3_image_pipeline(
            ckpt,
            transformer=cuda1_xfm,
            text_encoder_path=clip_file,
            attach_hooks=False,
        )
        assert created_tes[-1].init_kwargs["device_id"] == 1
        p_cuda1.close()

        # bool device_id rejected before creating FastClipEncoder
        te_before = len(created_tes)
        for bad_dev_kw in (
            {"device_id": True},
            {"devices": [True]},
            {"parallel": {"devices": [False]}},
        ):
            with pytest.raises(ValueError):
                load_minimax_h3_image_pipeline(
                    ckpt,
                    transformer=xfm,
                    text_encoder_path=clip_file,
                    attach_hooks=False,
                    **bad_dev_kw,
                )
        assert len(created_tes) == te_before
    finally:
        xfm.close()


def test_moss_image_pipeline_fp32_interstep_and_boundary_cast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S4: MOSS-Image keeps sample_latents FP32 in sched.step while casting model_latents/cond/ctrl/refs to BF16."""
    ckpt = _make_moss_ckpt(tmp_path / "moss_fp32.safetensors", in_channels=128)

    class _DummyMossVAE:
        config = SimpleNamespace(scaling_factor=0.5, shift_factor=0.25)

        def encode(self, x: torch.Tensor) -> SimpleNamespace:
            return SimpleNamespace(
                latents=torch.full((int(x.shape[0]), 128, 4, 4), 0.5, dtype=x.dtype, device=x.device)
            )

        def decode(self, z: torch.Tensor) -> SimpleNamespace:
            return SimpleNamespace(sample=torch.zeros((int(z.shape[0]), 3, 64, 64), dtype=z.dtype))

    pipe = load_moss_image_pipeline(
        transformer_path=ckpt,
        vae=_DummyMossVAE(),
        scheduler="euler",
        lib=FakeQFLib(),
        torch_dtype=torch.bfloat16,
    )
    seen_calls: list[dict[str, Any]] = []
    seen_sched_dtypes: list[torch.dtype] = []

    def _spy_moss(hidden_states: torch.Tensor, **kw: Any) -> tuple[torch.Tensor]:
        refs = kw.get("ref_latents")
        ctrl = kw.get("concat_latent_image")
        seen_calls.append(
            {
                "x_dtype": hidden_states.dtype,
                "ctx_dtype": kw["encoder_hidden_states"].dtype,
                "ctrl_dtype": ctrl.dtype if torch.is_tensor(ctrl) else None,
                "ref_dtypes": [r.dtype for r in refs] if refs is not None else [],
            }
        )
        return (torch.full_like(hidden_states, 1e-3, dtype=torch.bfloat16),)

    orig_step = pipe.scheduler.step

    def _spy_step(model_output: torch.Tensor, timestep: Any, sample: torch.Tensor, **kw: Any) -> Any:
        seen_sched_dtypes.append(sample.dtype)
        return orig_step(model_output, timestep, sample, **kw)

    monkeypatch.setattr(pipe.transformer, "forward", _spy_moss)
    monkeypatch.setattr(pipe.scheduler, "step", _spy_step)

    pos = torch.randn(1, 8, 2560, dtype=torch.bfloat16)
    neg = torch.randn(1, 8, 2560, dtype=torch.bfloat16)
    ctrl_lat = torch.randn(1, 128, 4, 4, dtype=torch.bfloat16)
    img_ref = torch.rand(1, 3, 64, 64, dtype=torch.float32)
    sigs_8 = [1.0 - i / 8.0 for i in range(9)]

    try:
        for cfg_scale, expected_calls in ((3.0, 16), (1.0, 8)):
            for init_lat in (
                None,
                torch.ones((1, 128, 4, 4), dtype=torch.bfloat16),
                torch.ones((1, 128, 4, 4), dtype=torch.float32),
            ):
                cb_dtypes: list[torch.dtype] = []
                seen_calls.clear()
                seen_sched_dtypes.clear()
                out = pipe(
                    prompt_embeds=pos,
                    negative_prompt_embeds=neg,
                    concat_latent_image=ctrl_lat,
                    image=img_ref,
                    latents=init_lat,
                    width=64,
                    height=64,
                    sigmas=sigs_8,
                    guidance_scale=cfg_scale,
                    output_type="latent",
                    callback_on_step_end=lambda _p, _i, _t, kw: cb_dtypes.append(kw["latents"].dtype),
                )
                assert out.images.dtype == torch.float32
                assert cb_dtypes == [torch.float32] * 8
                assert seen_sched_dtypes == [torch.float32] * 8
                assert len(seen_calls) == expected_calls
                assert all(c["x_dtype"] == torch.bfloat16 for c in seen_calls)
                assert all(c["ctx_dtype"] == torch.bfloat16 for c in seen_calls)
                assert all(c["ctrl_dtype"] == torch.bfloat16 for c in seen_calls)
                assert all(c["ref_dtypes"] == [torch.bfloat16] for c in seen_calls)
                if init_lat is not None:
                    assert float((out.images - 0.999).abs().max().item()) < 1e-5

        # Real diffusers.FlowMatchEulerDiscreteScheduler with BF16 pred must keep sample_latents FP32
        diffusers_mod = pytest.importorskip("diffusers")
        df_sched = diffusers_mod.FlowMatchEulerDiscreteScheduler()
        orig_df_step = df_sched.step
        df_sample_dtypes: list[torch.dtype] = []

        def _spy_df_step(model_output: torch.Tensor, timestep: Any, sample: torch.Tensor, **kw: Any) -> Any:
            df_sample_dtypes.append(sample.dtype)
            return orig_df_step(model_output, timestep, sample, **kw)

        monkeypatch.setattr(df_sched, "step", _spy_df_step)
        pipe_df = QuantFuncMOSSImagePipeline(transformer=pipe.transformer, vae=_DummyMossVAE(), scheduler=df_sched)
        ctrl_fp32 = torch.randn(1, 128, 4, 4, dtype=torch.float32)
        cb_df: list[torch.dtype] = []
        seen_calls.clear()
        out_df = pipe_df(
            prompt_embeds=pos,
            concat_latent_image=ctrl_fp32,
            latents=torch.ones((1, 128, 4, 4), dtype=torch.float32),
            width=64,
            height=64,
            sigmas=sigs_8,
            guidance_scale=1.0,
            output_type="latent",
            callback_on_step_end=lambda _p, _i, _t, kw: cb_df.append(kw["latents"].dtype),
        )
        assert out_df.images.dtype == torch.float32
        assert cb_df == [torch.float32] * 8
        assert df_sample_dtypes == [torch.float32] * 8
        assert all(c["x_dtype"] == torch.bfloat16 for c in seen_calls)
        assert all(c["ctrl_dtype"] == torch.float32 for c in seen_calls)
        assert float((out_df.images - 0.999).abs().max().item()) < 1e-5

        for bad_lat in (
            torch.zeros((1, 128, 4, 4), dtype=torch.int64),
            torch.zeros((1, 128, 4, 4), dtype=torch.bool),
            "bad",
            [1.0],
        ):
            with pytest.raises(ValueError):
                pipe(
                    prompt_embeds=pos,
                    latents=bad_lat,  # type: ignore[arg-type]
                    width=64,
                    height=64,
                    num_inference_steps=2,
                    guidance_scale=1.0,
                    output_type="latent",
                )
    finally:
        pipe.transformer.close()


def test_minimax_h3_image_forwards_hf_config_source_to_fast_clip_adapter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Final CR R1->R2 parity: load_minimax_h3_image_pipeline forwards hf_config_source=model_id_or_path."""
    import quantfunc.pipelines.minimax_h3_image as h3_img_pipe_mod

    hf_repo_dir = tmp_path / "h3_image_hf_repo"
    (hf_repo_dir / "text_encoder").mkdir(parents=True)
    (hf_repo_dir / "text_encoder" / "config.json").write_text(
        '{"vision_config": {"deepstack_visual_indexes": [5, 11, 17]}}',
        encoding="utf-8",
    )
    clip_file = tmp_path / "q3vl_fast_clip.safetensors"
    clip_file.write_bytes(b"clip")
    stub_xfm = SimpleNamespace(device=torch.device("cpu"), dtype=torch.float32)

    seen_calls: list[dict[str, Any]] = []

    def _spy_load_adapter(te_path: Any, **kw: Any) -> Any:
        seen_calls.append({"te_path": te_path, **kw})
        return SimpleNamespace(close=lambda: None)

    monkeypatch.setattr(h3_img_pipe_mod, "_load_h3_fast_clip_adapter", _spy_load_adapter)
    monkeypatch.setattr(h3_img_pipe_mod, "_resolve_h3_image_tokenizer", lambda *_a, **_kw: None)

    p = load_minimax_h3_image_pipeline(
        hf_repo_dir,
        transformer=stub_xfm,
        text_encoder_path=clip_file,
        attach_hooks=False,
    )
    try:
        assert len(seen_calls) == 1
        assert seen_calls[0]["te_path"] == clip_file
        assert seen_calls[0]["hf_config_source"] == hf_repo_dir
    finally:
        p.close()

    # Mutation: dropping hf_config_source=model_id_or_path breaks parity with minimax_h3.py (RED!)
    src = textwrap.dedent(inspect.getsource(h3_img_pipe_mod.load_minimax_h3_image_pipeline))
    assert "hf_config_source=model_id_or_path," in src
    ns_mut = dict(h3_img_pipe_mod.load_minimax_h3_image_pipeline.__globals__)
    exec(compile(src.replace("hf_config_source=model_id_or_path,", "", 1), "<mut:h3i_hf_cfg>", "exec"), ns_mut)
    seen_calls.clear()
    p_mut = ns_mut["load_minimax_h3_image_pipeline"](
        hf_repo_dir,
        transformer=stub_xfm,
        text_encoder_path=clip_file,
        attach_hooks=False,
    )
    try:
        with pytest.raises(AssertionError):
            assert seen_calls[0].get("hf_config_source") == hf_repo_dir
    finally:
        p_mut.close()

