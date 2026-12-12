"""L2 model tests and M_SDK mutation arms for MOSS-Image and MiniMax-H3-Image.

Covers Design Rev 2 Tests #7-#11 and Mutation Arms M_SDK_5, M_SDK_6, M_SDK_7,
M_SDK_8, M_SDK_10, M_SDK_11, and M_SDK_12 using FakeQFLib on pure CPU tensors
(runs cleanly in both CPU-only and GPU-enabled pytest invocations).
"""

from __future__ import annotations

import dataclasses
import json
import logging
import struct
from pathlib import Path
from typing import Any

import pytest
import torch
from conftest import FakeQFLib

import quantfunc.models.base as base_mod
import quantfunc.models.minimax_h3_image as h3img_mod
import quantfunc.models.moss_image as moss_mod
from quantfunc.core.checkpoint import sniff_safetensors_header
from quantfunc.core.config import WIRE_QUALITY_RATIO_KEY
from quantfunc.core.lora import convert_lora_file
from quantfunc.models import (
    AutoQuantFuncTransformer,
    QuantFuncMiniMaxH3ImageTransformer2DModel,
    QuantFuncMiniMaxH3Transformer3DModel,
    QuantFuncMOSSImageTransformer2DModel,
    Transformer2DModelOutput,
)
from quantfunc.native.errors import InvalidArgError, UnsupportedError
from quantfunc.native.handle import REF_LATENTS_METHODS

_H3_IMAGE_PDD_SIGMAS: list[float] = [
    1.0,
    0.9675236940383911,
    0.8875485062599182,
    0.75,
    0.5327739119529724,
    0.23200887441635132,
    0.0,
]
_H3_TEXT_DIM = 5120
_H3_LATENT_CH = 24
_MOSS_TEXT_DIM = 4096
_MOSS_LATENT_CH = 128

_PROTECTED_NEW_TOKENS: tuple[str, ...] = (
    "ffn_up_gate",
    "ffn_down",
    "video_embedder",
    "text_embedder",
    "shared_block_modulation",
    "video_head_modulation",
    "final_linear_video",
    "qkv_proj",
    "out_proj",
    "adaln_proj",
    "video_patch_proj",
    "video_out",
)


def _write_safetensors(
    path: Path,
    tensors: dict[str, tuple[list[int], str, bytes]],
    metadata: dict[str, str] | None = None,
) -> Path:
    """Write a minimal valid safetensors file using stdlib only."""
    header: dict[str, Any] = {}
    if metadata is not None:
        header["__metadata__"] = dict(metadata)
    payload = bytearray()
    offset = 0
    for name, (shape, dtype, raw) in tensors.items():
        header[name] = {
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


def _make_h3_image_ckpt(
    path: Path,
    *,
    pdd_steps: int = 6,
    patch_in_dim: int = 96,
    hidden_dim: int = 16,
    metadata: dict[str, str] | None = None,
) -> Path:
    """Build a minimal MiniMax-H3-Image safetensors checkpoint."""
    vo_rows = pdd_steps * patch_in_dim
    vp_raw = b"\x00" * (hidden_dim * patch_in_dim * 4)
    vo_raw = b"\x00" * (vo_rows * hidden_dim * 4)
    te_raw = b"\x00" * (8 * _H3_TEXT_DIM * 4)
    return _write_safetensors(
        path,
        {
            "video_patch_proj.weight": ([hidden_dim, patch_in_dim], "F32", vp_raw),
            "final_layer.video_out.weight": ([vo_rows, hidden_dim], "F32", vo_raw),
            "text_embedder.linear_1.weight": ([8, _H3_TEXT_DIM], "F32", te_raw),
            "blocks.0.attn.qkv_proj.weight": ([8, 8], "F32", b"\x00" * (8 * 8 * 4)),
        },
        metadata=metadata,
    )


def _make_moss_ckpt(
    path: Path,
    *,
    in_channels: int = _MOSS_LATENT_CH,
    latent_channels: int = _MOSS_LATENT_CH,
    hidden_dim: int = 16,
    metadata: dict[str, str] | None = None,
) -> Path:
    """Build a minimal MOSS-Image safetensors checkpoint."""
    ve_raw = b"\x00" * (hidden_dim * in_channels * 4)
    fl_raw = b"\x00" * (latent_channels * hidden_dim * 4)
    te_raw = b"\x00" * (8 * _MOSS_TEXT_DIM * 4)
    return _write_safetensors(
        path,
        {
            "video_embedder.weight": ([hidden_dim, in_channels], "F32", ve_raw),
            "final_linear_video.weight": ([latent_channels, hidden_dim], "F32", fl_raw),
            "text_embedder.linear_1.weight": ([8, _MOSS_TEXT_DIM], "F32", te_raw),
            "shared_block_modulation.weight": ([8, 8], "F32", b"\x00" * (8 * 8 * 4)),
            "video_head_modulation.weight": ([8, 8], "F32", b"\x00" * (8 * 8 * 4)),
        },
        metadata=metadata,
    )


def _make_lora_file(
    path: Path,
    *,
    metadata: dict[str, str] | None = None,
    keys: dict[str, tuple[list[int], str, bytes]] | None = None,
) -> Path:
    raw4 = struct.pack("<4f", 0.1, 0.2, 0.3, 0.4)
    tensors = keys or {
        "transformer_blocks.0.attn.to_q.lora_A.weight": ([2, 2], "F32", raw4),
        "transformer_blocks.0.attn.to_q.lora_B.weight": ([2, 2], "F32", raw4),
    }
    return _write_safetensors(path, tensors, metadata=metadata)


# ── Test #7: min_engine_version + F4c LoRA family disambiguation + _PROTECTED_TOKENS ──


def test_base_min_engine_version_and_f4c_lora_disambiguation(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # (a) _check_min_engine_version threshold & end-to-end load enforcement
    for ok_ver in ((0, 0, 25), (0, 1, 0), None):
        base_mod._check_min_engine_version(
            FakeQFLib(engine_version=ok_ver),
            "0.0.25",
            arch="moss_image",
        )

    with pytest.raises(UnsupportedError, match="update-engine"):
        base_mod._check_min_engine_version(
            FakeQFLib(engine_version=(0, 0, 24)),
            "0.0.25",
            arch="moss_image",
        )

    h3_img_ckpt = _make_h3_image_ckpt(tmp_path / "minimax-h3-image-bf16.safetensors")
    moss_ckpt = _make_moss_ckpt(tmp_path / "moss-image-bf16.safetensors")
    h3_av_ckpt = _write_safetensors(
        tmp_path / "minimax-h3-fl2va-bf16.safetensors",
        {"dummy.weight": ([2], "F32", struct.pack("<2f", 1.0, 2.0))},
    )

    for cls, ckpt in (
        (QuantFuncMiniMaxH3ImageTransformer2DModel, h3_img_ckpt),
        (QuantFuncMOSSImageTransformer2DModel, moss_ckpt),
    ):
        with pytest.raises(UnsupportedError, match="update-engine"):
            cls.from_pretrained(
                ckpt,
                lib=FakeQFLib(engine_version=(0, 0, 24)),
                torch_dtype=torch.float32,
            )
        for ok_ver in ((0, 0, 25), (0, 1, 0), None):
            m = cls.from_pretrained(
                ckpt,
                lib=FakeQFLib(engine_version=ok_ver),
                torch_dtype=torch.float32,
            )
            m.close()

    # (b) F4c LoRA family disambiguation (minimax-h3 <-> minimax-h3-image <-> moss-image)
    lora_h3_img_meta = _make_lora_file(
        tmp_path / "custom_style.safetensors",
        metadata={"base_model": "minimax-h3-image"},
    )
    lora_h3_img_alias = _make_lora_file(
        tmp_path / "my_minimax-h3-img_adapter.safetensors",
        metadata={"ss_base_model_version": "minimax-h3-img"},
    )
    lora_h3_av = _make_lora_file(
        tmp_path / "av_style.safetensors",
        metadata={"base_model": "minimax-h3"},
    )
    lora_moss = _make_lora_file(
        tmp_path / "moss_style.safetensors",
        metadata={"base_model": "moss-image"},
    )

    lib = FakeQFLib(engine_version=(0, 0, 25))
    m_av = QuantFuncMiniMaxH3Transformer3DModel.from_pretrained(h3_av_ckpt, lib=lib, torch_dtype=torch.float32)
    m_h3i = QuantFuncMiniMaxH3ImageTransformer2DModel.from_pretrained(h3_img_ckpt, lib=lib, torch_dtype=torch.float32)
    m_moss = QuantFuncMOSSImageTransformer2DModel.from_pretrained(moss_ckpt, lib=lib, torch_dtype=torch.float32)
    try:
        with caplog.at_level(logging.WARNING):
            # H3-Image LoRA -> H3 AV must warn (and vice versa)
            for foreign_img_lora in (lora_h3_img_meta, lora_h3_img_alias):
                caplog.clear()
                warns = m_av.preflight_lora(foreign_img_lora)
                assert any("mismatch" in w and "excluded" in w for w in warns)
                m_av.load_lora(foreign_img_lora, scale=0.8)
                assert any("mismatch" in r.message for r in caplog.records)

            caplog.clear()
            warns_rev = m_h3i.preflight_lora(lora_h3_av)
            assert any("family mismatch" in w for w in warns_rev)
            m_h3i.load_lora(lora_h3_av, scale=0.8)
            assert any("family mismatch" in r.message for r in caplog.records)

            # Same-family LoRA must emit zero warnings
            assert m_h3i.preflight_lora(lora_h3_img_meta) == []
            assert m_h3i.preflight_lora(lora_h3_img_alias) == []
            assert m_av.preflight_lora(lora_h3_av) == []
            assert m_moss.preflight_lora(lora_moss) == []

            # moss_image <-> minimax_h3_image cross-load must warn
            warns_moss_on_h3i = m_h3i.preflight_lora(lora_moss)
            assert any("family mismatch" in w and "moss_image" in w for w in warns_moss_on_h3i)
            warns_h3i_on_moss = m_moss.preflight_lora(lora_h3_img_meta)
            assert any("family mismatch" in w and "minimax_h3_image" in w for w in warns_h3i_on_moss)
    finally:
        m_av.close()
        m_h3i.close()
        m_moss.close()

    # Kohya _PROTECTED_TOKENS integrity across convert_lora_file
    raw4 = struct.pack("<4f", 0.5, 0.25, 0.125, 0.0625)
    kohya_keys: dict[str, tuple[list[int], str, bytes]] = {
        "lora_unet_transformer_blocks_0_ffn_up_gate.lora_down.weight": ([2, 2], "F32", raw4),
        "lora_unet_transformer_blocks_0_ffn_up_gate.lora_up.weight": ([2, 2], "F32", raw4),
        "lora_unet_transformer_blocks_0_ffn_down.lora_down.weight": ([2, 2], "F32", raw4),
        "lora_unet_transformer_blocks_0_ffn_down.lora_up.weight": ([2, 2], "F32", raw4),
        "lora_unet_video_embedder.lora_down.weight": ([2, 2], "F32", raw4),
        "lora_unet_video_embedder.lora_up.weight": ([2, 2], "F32", raw4),
        "lora_unet_text_embedder.lora_down.weight": ([2, 2], "F32", raw4),
        "lora_unet_text_embedder.lora_up.weight": ([2, 2], "F32", raw4),
        "lora_unet_shared_block_modulation.lora_down.weight": ([2, 2], "F32", raw4),
        "lora_unet_shared_block_modulation.lora_up.weight": ([2, 2], "F32", raw4),
        "lora_unet_video_head_modulation.lora_down.weight": ([2, 2], "F32", raw4),
        "lora_unet_video_head_modulation.lora_up.weight": ([2, 2], "F32", raw4),
        "lora_unet_final_linear_video.lora_down.weight": ([2, 2], "F32", raw4),
        "lora_unet_final_linear_video.lora_up.weight": ([2, 2], "F32", raw4),
        "lora_unet_transformer_blocks_0_qkv_proj.lora_down.weight": ([2, 2], "F32", raw4),
        "lora_unet_transformer_blocks_0_qkv_proj.lora_up.weight": ([2, 2], "F32", raw4),
        "lora_unet_transformer_blocks_0_out_proj.lora_down.weight": ([2, 2], "F32", raw4),
        "lora_unet_transformer_blocks_0_out_proj.lora_up.weight": ([2, 2], "F32", raw4),
        "lora_unet_transformer_blocks_0_adaln_proj.lora_down.weight": ([2, 2], "F32", raw4),
        "lora_unet_transformer_blocks_0_adaln_proj.lora_up.weight": ([2, 2], "F32", raw4),
        "lora_unet_video_patch_proj.lora_down.weight": ([2, 2], "F32", raw4),
        "lora_unet_video_patch_proj.lora_up.weight": ([2, 2], "F32", raw4),
        "lora_unet_final_layer_video_out.lora_down.weight": ([2, 2], "F32", raw4),
        "lora_unet_final_layer_video_out.lora_up.weight": ([2, 2], "F32", raw4),
    }
    kohya_src = _write_safetensors(tmp_path / "kohya_track2.safetensors", kohya_keys)
    kohya_dst = tmp_path / "kohya_track2_peft.safetensors"
    convert_lora_file(kohya_src, kohya_dst)
    conv_hdr = sniff_safetensors_header(kohya_dst)
    conv_tensor_keys = [k for k in conv_hdr if k != "__metadata__"]
    expected_modules = {
        "transformer_blocks.0.ffn_up_gate",
        "transformer_blocks.0.ffn_down",
        "video_embedder",
        "text_embedder",
        "shared_block_modulation",
        "video_head_modulation",
        "final_linear_video",
        "transformer_blocks.0.qkv_proj",
        "transformer_blocks.0.out_proj",
        "transformer_blocks.0.adaln_proj",
        "video_patch_proj",
        "final_layer.video_out",
    }
    for mod in expected_modules:
        assert f"{mod}.lora_A.weight" in conv_tensor_keys
        assert f"{mod}.lora_B.weight" in conv_tensor_keys
    for tok in _PROTECTED_NEW_TOKENS:
        assert any(tok in k for k in conv_tensor_keys)


# ── Test #8: H3-Image load, dual-key config, transformer-only PDD, dense, zero API key ──


def test_h3_image_load_pdd_config_and_dense_zero_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("QUANTFUNC_API_KEY", raising=False)
    lib = FakeQFLib(engine_version=(0, 0, 25))

    # (a) Dual-key compatibility: (in_channels, text_embed_dim) and (latents_dim, text_dim)
    dir_alias = tmp_path / "h3_img_alias_dir"
    (dir_alias / "transformer").mkdir(parents=True)
    (dir_alias / "model_index.json").write_text(
        json.dumps({"_class_name": "MiniMaxH3ImagePipeline"}),
        encoding="utf-8",
    )
    (dir_alias / "transformer" / "config.json").write_text(
        json.dumps(
            {
                "_class_name": "MiniMaxH3ImageTransformer2DModel",
                "in_channels": _H3_LATENT_CH,
                "text_embed_dim": _H3_TEXT_DIM,
                "patch_size": [1, 2, 2],
                "pdd_steps": 6,
                "pdd_sigmas": _H3_IMAGE_PDD_SIGMAS,
            }
        ),
        encoding="utf-8",
    )
    ckpt_alias = _make_h3_image_ckpt(dir_alias / "transformer" / "diffusion_pytorch_model.safetensors")

    m_alias = QuantFuncMiniMaxH3ImageTransformer2DModel.from_pretrained(
        dir_alias, lib=lib, torch_dtype=torch.float32
    )
    try:
        assert m_alias._video_in_channels() == _H3_LATENT_CH
        assert m_alias._text_dim() == _H3_TEXT_DIM
        assert m_alias.pdd_steps == 6
        assert len(m_alias.pdd_sigmas) == 7
    finally:
        m_alias.close()

    # (b) __metadata__["config"] ignores root pdd_steps and reads ONLY transformer sub-object
    ckpt_meta_root_ignored = _make_h3_image_ckpt(
        tmp_path / "minimax-h3-image-meta-root.safetensors",
        pdd_steps=6,
        metadata={
            "config": json.dumps(
                {
                    "pdd_steps": 99,
                    "pdd_sigmas": [1.0, 0.0],
                    "transformer": {"pdd_steps": 6, "pdd_sigmas": _H3_IMAGE_PDD_SIGMAS},
                }
            )
        },
    )
    m_root = QuantFuncMiniMaxH3ImageTransformer2DModel.from_pretrained(
        ckpt_meta_root_ignored, lib=lib, torch_dtype=torch.float32
    )
    try:
        assert m_root.pdd_steps == 6
    finally:
        m_root.close()

    # (c) Metadata override pdd_steps=1 omitting pdd_sigmas clears preset's 7-element pdd_sigmas
    ckpt_pdd1 = _make_h3_image_ckpt(
        tmp_path / "minimax-h3-image-pdd1.safetensors",
        pdd_steps=1,
        metadata={"config": json.dumps({"transformer": {"pdd_steps": 1}})},
    )
    m_pdd1 = QuantFuncMiniMaxH3ImageTransformer2DModel.from_pretrained(
        ckpt_pdd1, lib=lib, torch_dtype=torch.float32
    )
    try:
        assert m_pdd1.pdd_steps == 1
        assert m_pdd1.pdd_sigmas == ()
        x_pdd1 = torch.ones(1, _H3_LATENT_CH, 16, 16, dtype=torch.float32)
        ctx_pdd1 = torch.randn(1, 6, _H3_TEXT_DIM, dtype=torch.float32)
        out_pdd1 = m_pdd1(x_pdd1, encoder_hidden_states=ctx_pdd1, timestep=0.5)
        assert tuple(out_pdd1.sample.shape) == (1, _H3_LATENT_CH, 16, 16)
    finally:
        m_pdd1.close()

    # (d) Header validation: video_out.shape[0] != pdd_steps * video_patch_proj.shape[1] fails
    ckpt_bad_hdr = _make_h3_image_ckpt(
        tmp_path / "minimax-h3-image-bad-rows.safetensors",
        pdd_steps=1,  # produces 96 rows while default config pdd_steps=6 requires 576
    )
    with pytest.raises(ValueError, match="video_out"):
        QuantFuncMiniMaxH3ImageTransformer2DModel.from_pretrained(
            ckpt_bad_hdr, lib=lib, torch_dtype=torch.float32
        )

    # (e) & (f) AutoQuantFuncTransformer.from_pretrained dispatch + zero API key + pure dense default
    m_auto_dir = AutoQuantFuncTransformer.from_pretrained(dir_alias, lib=lib, torch_dtype=torch.float32)
    m_auto_file = AutoQuantFuncTransformer.from_pretrained(ckpt_alias, lib=lib, torch_dtype=torch.float32)
    try:
        assert isinstance(m_auto_dir, QuantFuncMiniMaxH3ImageTransformer2DModel)
        assert isinstance(m_auto_file, QuantFuncMiniMaxH3ImageTransformer2DModel)
        m_auto_file.set_sample_sigmas([1.0, 0.5, 0.0])
        x = torch.randn(1, _H3_LATENT_CH, 16, 16, dtype=torch.float32)
        ctx = torch.randn(1, 6, _H3_TEXT_DIM, dtype=torch.float32)
        _ = m_auto_file(x, encoder_hidden_states=ctx, timestep=1.0)
        sess_opts = lib.sessions[-1]["options"]
        assert sess_opts[WIRE_QUALITY_RATIO_KEY] == pytest.approx(1.0)
        assert "sparse" not in sess_opts
    finally:
        m_auto_dir.close()
        m_auto_file.close()


# ── Test #9: H3-Image odd 1008x1008 pad/crop, 2048, 4D/5D, velocity sign, image refs, rejections ──


def test_h3_image_forward_padding_refs_and_rejections(tmp_path: Path) -> None:
    lib = FakeQFLib(engine_version=(0, 0, 25), echo_scale=1.0)
    ckpt = _make_h3_image_ckpt(tmp_path / "minimax-h3-image-fwd.safetensors")
    m = QuantFuncMiniMaxH3ImageTransformer2DModel.from_pretrained(ckpt, lib=lib, torch_dtype=torch.float32)
    try:
        assert m.data_direction is False
        m.set_sample_sigmas([1.0, 0.75, 0.5, 0.0])
        ctx = torch.randn(1, 7, _H3_TEXT_DIM, dtype=torch.float32)

        # (a1) Odd 1008x1008 -> 63x63 padded to 64x64 (1024x1024), cropped back to 63x63
        x_63_5d = torch.full((1, _H3_LATENT_CH, 1, 63, 63), 2.5, dtype=torch.float32)
        out_5d = m(x_63_5d, encoder_hidden_states=ctx, timestep=0.75)
        assert isinstance(out_5d, Transformer2DModelOutput)
        assert tuple(out_5d.sample.shape) == (1, _H3_LATENT_CH, 1, 63, 63)
        assert lib.sessions[-1]["width"] == 1024
        assert lib.sessions[-1]["height"] == 1024
        assert lib.steps[-1]["dims"] == [1, _H3_LATENT_CH, 1, 64, 64]
        assert lib.steps[-1]["sigma"] == pytest.approx(0.75)
        assert torch.allclose(out_5d.sample, x_63_5d)

        # 4D tensor restores 4D + return_dict=False returns 1-tuple
        x_63_4d = torch.full((1, _H3_LATENT_CH, 63, 63), 1.5, dtype=torch.float32)
        (out_4d,) = m(x_63_4d, encoder_hidden_states=ctx, timestep=0.75, return_dict=False)
        assert tuple(out_4d.shape) == (1, _H3_LATENT_CH, 63, 63)
        assert torch.allclose(out_4d, x_63_4d)

        # (a2) data_direction=True flips sigma = 1 - t AND negates output velocity
        (out_dd,) = m(x_63_4d, encoder_hidden_states=ctx, timestep=0.25, data_direction=True, return_dict=False)
        assert lib.steps[-1]["sigma"] == pytest.approx(0.75)
        assert torch.allclose(out_dd, -x_63_4d)

        # (a3) 2048x2048 (128x128 latent)
        x_2048 = torch.randn(1, _H3_LATENT_CH, 128, 128, dtype=torch.float32)
        out_2048 = m(x_2048, encoder_hidden_states=ctx, timestep=0.5)
        assert tuple(out_2048.sample.shape) == (1, _H3_LATENT_CH, 128, 128)
        assert lib.sessions[-1]["width"] == 2048
        assert lib.sessions[-1]["height"] == 2048

        # (b) image_refs (kind="image") + text_token_tags -> text_vision_row_ranges via qf_xfm_step
        ref_4d = torch.randn(1, _H3_LATENT_CH, 32, 32, dtype=torch.float32)
        tags = [1, 0, 0, 0, 1, 0, 0]
        m.set_image_conditions(refs=[{"kind": "image", "latent": ref_4d}], text_token_tags=tags)
        _ = m(torch.randn(1, _H3_LATENT_CH, 16, 16, dtype=torch.float32), encoder_hidden_states=ctx, timestep=0.5)
        assert lib.steps[-1]["kind"] == "step"
        sess_opts = lib.sessions[-1]["options"]
        assert len(sess_opts["av_conds"]) == 1
        assert sess_opts["av_conds"][0]["kind"] == "image"
        assert sess_opts["av_conds"][0]["latent_dims"] == [1, _H3_LATENT_CH, 1, 32, 32]
        assert sess_opts["text_vision_row_ranges"] == [[1, 3], [5, 2]]

        # (c) Fail-closed rejections + reset_request_state clears transient state
        m.reset_request_state()
        x16 = torch.randn(1, _H3_LATENT_CH, 16, 16, dtype=torch.float32)
        # sample_sigmas cleared by reset_request_state() -> missing when pdd_steps=6 raises ValueError
        with pytest.raises(ValueError, match="sample_sigmas"):
            m(x16, encoder_hidden_states=ctx, timestep=0.5)

        sig_kw: dict[str, Any] = {"sample_sigmas": [1.0, 0.0]}
        with pytest.raises(ValueError, match="batch"):
            m(torch.randn(2, _H3_LATENT_CH, 16, 16), encoder_hidden_states=ctx, timestep=0.5, **sig_kw)
        with pytest.raises(ValueError, match="T=1"):
            m(torch.randn(1, _H3_LATENT_CH, 2, 16, 16), encoder_hidden_states=ctx, timestep=0.5, **sig_kw)
        with pytest.raises(ValueError, match="audio_hidden_states"):
            m(x16, encoder_hidden_states=ctx, timestep=0.5, audio_hidden_states=torch.randn(1, 8, 2, 16), **sig_kw)
        with pytest.raises(ValueError, match="kind='image'"):
            m(x16, encoder_hidden_states=ctx, timestep=0.5, image_refs=[{"kind": "audio", "latent": ref_4d}], **sig_kw)
        with pytest.raises(ValueError, match="kind='image'"):
            m(x16, encoder_hidden_states=ctx, timestep=0.5, image_refs=[{"kind": "video", "latent": ref_4d}], **sig_kw)
        with pytest.raises(ValueError, match="audio_cond_noise_aug"):
            m(x16, encoder_hidden_states=ctx, timestep=0.5, audio_cond_noise_aug=0.25, **sig_kw)
        with pytest.raises(ValueError, match="mask"):
            m(x16, encoder_hidden_states=ctx, timestep=0.5, mask=torch.ones(1, 1, 16, 16), **sig_kw)
        with pytest.raises(ValueError, match="control"):
            m(x16, encoder_hidden_states=ctx, timestep=0.5, control=torch.zeros(1, _H3_LATENT_CH, 16, 16), **sig_kw)
        with pytest.raises(ValueError, match="multiples of patch"):
            m(
                x16,
                encoder_hidden_states=ctx,
                timestep=0.5,
                image_refs=[{"kind": "image", "latent": torch.randn(1, _H3_LATENT_CH, 33, 32)}],
                **sig_kw,
            )
    finally:
        m.close()


# ── Test #10: MOSS-Image 128ch T2I, 256/384/512 control widening, B>1 split, dense, zero key ──


def test_moss_image_control_widening_batch_split_and_dense(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("QUANTFUNC_API_KEY", raising=False)
    lib = FakeQFLib(engine_version=(0, 0, 25), echo_scale=1.0)
    ctx = torch.randn(1, 8, _MOSS_TEXT_DIM, dtype=torch.float32)

    # (a) Dynamic video_embedder.weight channel probing (128/256/384/512 -> out 128)
    for in_ch in (128, 256, 384, 512):
        ckpt = _make_moss_ckpt(tmp_path / f"moss-image-{in_ch}ch.safetensors", in_channels=in_ch)
        m = AutoQuantFuncTransformer.from_pretrained(ckpt, lib=lib, torch_dtype=torch.float32)
        try:
            assert isinstance(m, QuantFuncMOSSImageTransformer2DModel)
            assert m.latent_channels == _MOSS_LATENT_CH
            assert m.in_channels == in_ch
            assert m.text_dim == _MOSS_TEXT_DIM

            x = torch.full((1, _MOSS_LATENT_CH, 16, 16), 3.0, dtype=torch.float32)
            if in_ch == _MOSS_LATENT_CH:
                out = m(x, encoder_hidden_states=ctx, timestep=0.6)
                assert tuple(out.sample.shape) == (1, _MOSS_LATENT_CH, 16, 16)
                assert lib.steps[-1]["dims"] == [1, _MOSS_LATENT_CH, 16, 16]
                assert torch.allclose(out.sample, x)
                with pytest.raises(ValueError, match="control"):
                    m(x, encoder_hidden_states=ctx, timestep=0.6, concat_latent_image=x.clone())
            else:
                ctrl = torch.full((1, in_ch - _MOSS_LATENT_CH, 16, 16), -1.0, dtype=torch.float32)
                out = m(x, encoder_hidden_states=ctx, timestep=0.6, concat_latent_image=ctrl)
                assert tuple(out.sample.shape) == (1, _MOSS_LATENT_CH, 16, 16)
                assert lib.steps[-1]["dims"] == [1, in_ch, 16, 16]
                assert torch.allclose(out.sample, x)

            # (c) Zero API key + preset default quality ratio (0.85) for single-pass T2I
            assert lib.sessions[-1]["options"][WIRE_QUALITY_RATIO_KEY] == pytest.approx(0.85)
            # quality_enhance=True forces full 1.0 quality ratio
            m.set_quality_enhance(True)
            m.reset_request_state()
            if in_ch == _MOSS_LATENT_CH:
                m(x, encoder_hidden_states=ctx, timestep=0.6)
            else:
                ctrl_qe = torch.full((1, in_ch - _MOSS_LATENT_CH, 16, 16), -1.0, dtype=torch.float32)
                m(x, encoder_hidden_states=ctx, timestep=0.6, concat_latent_image=ctrl_qe)
            assert lib.sessions[-1]["options"][WIRE_QUALITY_RATIO_KEY] == pytest.approx(1.0)
            m.set_quality_enhance(False)
        finally:
            m.close()

    # (b) B=2 batch splitting into two B=1 C-API calls + (d) foreign-arch kwargs rejected
    ckpt_128 = tmp_path / "moss-image-128ch.safetensors"
    lib_b = FakeQFLib(engine_version=(0, 0, 25), echo_scale=1.0)
    mb = QuantFuncMOSSImageTransformer2DModel.from_pretrained(ckpt_128, lib=lib_b, torch_dtype=torch.float32)
    try:
        x2 = torch.cat(
            [
                torch.full((1, _MOSS_LATENT_CH, 8, 8), 1.25, dtype=torch.float32),
                torch.full((1, _MOSS_LATENT_CH, 8, 8), -2.5, dtype=torch.float32),
            ],
            dim=0,
        )
        ctx2 = torch.randn(2, 10, _MOSS_TEXT_DIM, dtype=torch.float32)
        t2 = torch.tensor([0.9, 0.35], dtype=torch.float32)
        out2 = mb(x2, encoder_hidden_states=ctx2, timestep=t2)
        assert tuple(out2.sample.shape) == (2, _MOSS_LATENT_CH, 8, 8)
        assert len(lib_b.steps) == 2
        assert lib_b.steps[0]["dims"] == [1, _MOSS_LATENT_CH, 8, 8]
        assert lib_b.steps[1]["dims"] == [1, _MOSS_LATENT_CH, 8, 8]
        assert lib_b.steps[0]["sigma"] == pytest.approx(0.9)
        assert lib_b.sessions[-1]["options"][WIRE_QUALITY_RATIO_KEY] == pytest.approx(1.0)
        assert lib_b.steps[1]["sigma"] == pytest.approx(0.35)
        assert torch.allclose(out2.sample, x2)

        x1 = torch.randn(1, _MOSS_LATENT_CH, 8, 8, dtype=torch.float32)
        ctx1 = torch.randn(1, 8, _MOSS_TEXT_DIM, dtype=torch.float32)
        for kw_name, kw_val in (
            ("audio_hidden_states", torch.zeros(1, 8, 2, 16)),
            ("sample_sigmas", [1.0, 0.0]),
            ("av_conditions", [{"kind": "video"}]),
            ("control", torch.zeros(1, _MOSS_LATENT_CH, 8, 8)),
            ("keyframes", [{"frame_index": 0}]),
            ("denoise_mask", torch.ones(1, 1, 8, 8)),
            ("audio_dims", [1, 8, 2, 16]),
            ("audio_scale", 1.0),
            ("unknown_extra_arg", 123),
            ("unknown_none_arg", None),
        ):
            with pytest.raises(ValueError, match=kw_name):
                mb(x1, encoder_hidden_states=ctx1, timestep=0.5, **{kw_name: kw_val})
    finally:
        mb.close()


# ── Test #11: MOSS-Image RoPE, 4 ref methods, ref pad, CA bias state machine, Tier-3, persistent ──


def test_moss_image_edit_biases_state_machine_and_persistent_defaults(tmp_path: Path) -> None:
    ckpt_256 = _make_moss_ckpt(tmp_path / "moss-image-edit-256ch.safetensors", in_channels=256)
    x = torch.randn(1, _MOSS_LATENT_CH, 16, 16, dtype=torch.float32)
    ctrl = torch.randn(1, _MOSS_LATENT_CH, 16, 16, dtype=torch.float32)
    ctx_c = torch.full((1, 42, _MOSS_TEXT_DIM), 1.0, dtype=torch.float32)
    ctx_u = torch.full((1, 17, _MOSS_TEXT_DIM), 2.0, dtype=torch.float32)
    bias_c = torch.full((42,), 0.25, dtype=torch.float32)
    bias_u = torch.full((17,), -0.5, dtype=torch.float32)

    # (a) Dynamic per-key CA bias discovery in Step 0 -> 1 option rotation preserving ctx_key=1/2, Steps 1..19 = 0 rotations
    lib_dyn = FakeQFLib(engine_version=(0, 0, 25))
    m_dyn = QuantFuncMOSSImageTransformer2DModel.from_pretrained(ckpt_256, lib=lib_dyn, torch_dtype=torch.float32)
    try:
        sigmas_20 = [1.0 - (i * 0.045) for i in range(20)]
        # Step 0: cond then uncond dynamically adds key 1 and key 2
        m_dyn(x, encoder_hidden_states=ctx_c, timestep=sigmas_20[0], concat_latent_image=ctrl, context_attention_bias=bias_c)
        assert lib_dyn.steps[-1]["cfg_context_key"] == 1
        m_dyn(x, encoder_hidden_states=ctx_u, timestep=sigmas_20[0], concat_latent_image=ctrl, context_attention_bias=bias_u)
        assert lib_dyn.steps[-1]["cfg_context_key"] == 2
        assert len(lib_dyn.sessions) == 2
        bound_entries = lib_dyn.sessions[-1]["options"]["context_attention_biases"]
        assert [e["cfg_context_key"] for e in bound_entries] == [1, 2]

        # Steps 1..19: zero rotations across all 19 remaining CFG pairs
        for s in sigmas_20[1:]:
            m_dyn(x, encoder_hidden_states=ctx_c, timestep=s, concat_latent_image=ctrl, context_attention_bias=bias_c)
            assert lib_dyn.steps[-1]["cfg_context_key"] == 1
            m_dyn(x, encoder_hidden_states=ctx_u, timestep=s, concat_latent_image=ctrl, context_attention_bias=bias_u)
            assert lib_dyn.steps[-1]["cfg_context_key"] == 2
        assert len(lib_dyn.sessions) == 2
    finally:
        m_dyn.close()

    # (b) Pre-bound set_context_attention_biases -> 20 CFG steps share a single session (1 session_begin)
    lib_pre = FakeQFLib(engine_version=(0, 0, 25))
    m_pre = QuantFuncMOSSImageTransformer2DModel.from_pretrained(ckpt_256, lib=lib_pre, torch_dtype=torch.float32)
    try:
        m_pre.set_context_attention_biases({1: bias_c, 2: bias_u})
        for s in [1.0 - (i * 0.045) for i in range(20)]:
            m_pre(x, encoder_hidden_states=ctx_c, timestep=s, concat_latent_image=ctrl, context_attention_bias=bias_c)
            m_pre(x, encoder_hidden_states=ctx_u, timestep=s, concat_latent_image=ctrl, context_attention_bias=bias_u)
        assert len(lib_pre.sessions) == 1
    finally:
        m_pre.close()

    # (c) Tier-3 explicit SamplingSession forbids mutating/adding/removing bias mid-session
    lib_t3 = FakeQFLib(engine_version=(0, 0, 25))
    m_t3 = QuantFuncMOSSImageTransformer2DModel.from_pretrained(ckpt_256, lib=lib_t3, torch_dtype=torch.float32)
    try:
        m_t3.set_context_attention_biases({1: bias_c})
        with m_t3.sampling_session(width=256, height=256, num_steps=4, cond_dtype=torch.float32, do_cfg=True):
            m_t3(x, encoder_hidden_states=ctx_c, timestep=1.0, concat_latent_image=ctrl, context_attention_bias=bias_c)
            with pytest.raises(InvalidArgError, match="mismatch"):
                m_t3(x, encoder_hidden_states=ctx_c, timestep=0.8, concat_latent_image=ctrl, context_attention_bias=bias_c * 2.0)
            with pytest.raises(InvalidArgError, match="mismatch"):
                m_t3(x, encoder_hidden_states=ctx_u, timestep=0.8, concat_latent_image=ctrl, context_attention_bias=bias_u)
            with pytest.raises(InvalidArgError, match="missing required context_attention_bias"):
                m_t3(x, encoder_hidden_states=ctx_c, timestep=0.8, concat_latent_image=ctrl)
            with pytest.raises(InvalidArgError, match="cannot modify context_attention_biases"):
                m_t3.set_context_attention_biases({1: bias_c * 2.0})
    finally:
        m_t3.close()

    # Regression: external handle session_end() resets _ctx_assigner so next biased step matches key=1
    lib_ext = FakeQFLib(engine_version=(0, 0, 25))
    m_ext = QuantFuncMOSSImageTransformer2DModel.from_pretrained(ckpt_256, lib=lib_ext, torch_dtype=torch.float32)
    try:
        m_ext(x, encoder_hidden_states=ctx_c, timestep=1.0, concat_latent_image=ctrl, context_attention_bias=bias_c)
        assert lib_ext.steps[-1]["cfg_context_key"] == 1
        assert lib_ext.sessions[-1]["options"]["context_attention_biases"][0]["cfg_context_key"] == 1

        # Simulate external C-API session termination behind tracker's back
        m_ext._handle.end_session_if_open()
        assert m_ext._handle.current_session is None

        m_ext(x, encoder_hidden_states=ctx_u, timestep=0.8, concat_latent_image=ctrl, context_attention_bias=bias_u)
        opts_b = lib_ext.sessions[-1]["options"]["context_attention_biases"]
        assert len(opts_b) == 1
        assert opts_b[0]["cfg_context_key"] == lib_ext.steps[-1]["cfg_context_key"] == 1
    finally:
        m_ext.close()

    # (d) ref_latents 128ch -> 256ch right padding, qf_xfm_step_refs, image_slots==[0]*N, 4 methods + "offset" fail
    # (e) reset_request_state() clears transient overrides & biases while keeping persistent defaults
    lib_edit = FakeQFLib(engine_version=(0, 0, 25))
    m_edit = QuantFuncMOSSImageTransformer2DModel.from_pretrained(
        ckpt_256,
        lib=lib_edit,
        torch_dtype=torch.float32,
        default_rope_options={"scale_x": 1.5, "scale_y": 1.25},
        default_ref_latents_method="index_timestep_zero",
    )
    try:
        ref_a = torch.full((1, _MOSS_LATENT_CH, 8, 8), 2.0, dtype=torch.float32)
        ref_b = torch.full((1, _MOSS_LATENT_CH, 12, 12), 3.0, dtype=torch.float32)
        m_edit.set_rope_options({"scale_x": 2.0})
        m_edit.set_ref_latents_method("index_timestep_zero_isolated")
        m_edit.set_ref_latents([ref_a, ref_b])
        m_edit.set_context_attention_biases({1: bias_c})

        m_edit(x, encoder_hidden_states=ctx_c, timestep=1.0, concat_latent_image=ctrl, context_attention_bias=bias_c)
        assert lib_edit.steps[-1]["kind"] == "step_refs"
        assert lib_edit.steps[-1]["ref_dims"] == [[1, 256, 8, 8], [1, 256, 12, 12]]
        assert lib_edit.steps[-1]["image_slots"] == [0, 0]
        assert lib_edit.sessions[-1]["options"]["rope_options"] == {"scale_x": 2.0}
        assert lib_edit.sessions[-1]["options"]["ref_latents_method"] == "index_timestep_zero_isolated"

        # Reset clears request overrides + active refs + transient biases, keeps constructor defaults
        m_edit.reset_request_state()
        m_edit(x, encoder_hidden_states=ctx_c, timestep=1.0, concat_latent_image=ctrl)
        assert lib_edit.steps[-1]["kind"] == "step"
        opts_after_reset = lib_edit.sessions[-1]["options"]
        assert opts_after_reset["rope_options"] == {"scale_x": 1.5, "scale_y": 1.25}
        assert opts_after_reset["ref_latents_method"] == "index_timestep_zero"
        assert "context_attention_biases" not in opts_after_reset

        # Persistent setter updates survive reset_request_state()
        m_edit.set_rope_options({"scale_x": 1.75, "shift_x": 0.5}, persistent=True)
        m_edit.set_ref_latents_method("index", persistent=True)
        m_edit.reset_request_state()

        # Verify all 4 methods accepted & "offset" rejected
        for method in sorted(REF_LATENTS_METHODS):
            m_edit.reset_request_state()
            m_edit(
                x,
                encoder_hidden_states=ctx_c,
                timestep=1.0,
                concat_latent_image=ctrl,
                ref_latents=[ref_a],
                ref_latents_method=method,
            )
            assert lib_edit.sessions[-1]["options"]["ref_latents_method"] == method

        m_edit.reset_request_state()
        m_edit(
            x,
            encoder_hidden_states=ctx_c,
            timestep=1.0,
            concat_latent_image=ctrl,
            ref_latents=[ref_a],
        )
        assert lib_edit.sessions[-1]["options"]["rope_options"] == {"scale_x": 1.75, "shift_x": 0.5}
        assert lib_edit.sessions[-1]["options"]["ref_latents_method"] == "index"

        with pytest.raises(ValueError, match="Unsupported MOSS-Image ref_latents_method"):
            m_edit(
                x,
                encoder_hidden_states=ctx_c,
                timestep=1.0,
                concat_latent_image=ctrl,
                ref_latents=[ref_a],
                ref_latents_method="offset",
            )
    finally:
        m_edit.close()


# ── Mutation Arms: M_SDK_5, M_SDK_6, M_SDK_7, M_SDK_8, M_SDK_10, M_SDK_11, M_SDK_12 ──


def test_mutation_h3_image_and_moss_invariants(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    h3_img_ckpt = _make_h3_image_ckpt(tmp_path / "minimax-h3-image-mut.safetensors")
    h3_av_ckpt = _write_safetensors(
        tmp_path / "minimax-h3-fl2va-mut.safetensors",
        {"dummy.weight": ([2], "F32", struct.pack("<2f", 1.0, 2.0))},
    )
    moss_128_ckpt = _make_moss_ckpt(tmp_path / "moss-image-mut-128.safetensors", in_channels=128)
    moss_256_ckpt = _make_moss_ckpt(tmp_path / "moss-image-mut-256.safetensors", in_channels=256)

    # M_SDK_5: Removing F4c _LORA_FAMILY_EXCLUDE_ALIASES silently drops H3-Image -> H3 AV warning
    lora_h3i = _make_lora_file(tmp_path / "style_minimax-h3-img.safetensors", metadata={"base_model": "minimax-h3-image"})
    m_av = QuantFuncMiniMaxH3Transformer3DModel.from_pretrained(h3_av_ckpt, lib=FakeQFLib(), torch_dtype=torch.float32)
    try:
        assert len(m_av.preflight_lora(lora_h3i)) > 0
    finally:
        m_av.close()

    monkeypatch.setattr(base_mod, "_LORA_FAMILY_EXCLUDE_ALIASES", {})
    m_av_mut = QuantFuncMiniMaxH3Transformer3DModel.from_pretrained(h3_av_ckpt, lib=FakeQFLib(), torch_dtype=torch.float32)
    try:
        mut_warnings = m_av_mut.preflight_lora(lora_h3i)
        with pytest.raises(AssertionError):
            assert len(mut_warnings) > 0
    finally:
        m_av_mut.close()
        monkeypatch.undo()

    # M_SDK_6: Negating H3-Image output on data_direction=False breaks sign & Euler convergence invariants
    lib_m6 = FakeQFLib(engine_version=(0, 0, 25), echo_scale=1.0)
    m6 = QuantFuncMiniMaxH3ImageTransformer2DModel.from_pretrained(h3_img_ckpt, lib=lib_m6, torch_dtype=torch.float32)
    try:
        x_pos = torch.full((1, _H3_LATENT_CH, 16, 16), 2.0, dtype=torch.float32)
        ctx_h3 = torch.randn(1, 6, _H3_TEXT_DIM, dtype=torch.float32)
        dt = 0.5

        # Positive baseline: v > 0 and Euler step x_next = x - dt * v shrinks magnitude toward 0
        v_ok = m6(x_pos, encoder_hidden_states=ctx_h3, timestep=1.0, sample_sigmas=[1.0, 0.5, 0.0]).sample
        assert bool((v_ok > 0).all().item())
        assert float((x_pos - dt * v_ok).abs().mean().item()) < float(x_pos.abs().mean().item())

        # Mutate real internal _apply_velocity_direction helper -> positive sign & Euler convergence turn RED
        monkeypatch.setattr(
            h3img_mod,
            "_apply_velocity_direction",
            lambda vel, *, data_direction: vel if data_direction else -vel,
        )
        v_bad = m6(x_pos, encoder_hidden_states=ctx_h3, timestep=1.0, sample_sigmas=[1.0, 0.5, 0.0]).sample
        with pytest.raises(AssertionError):
            assert bool((v_bad > 0).all().item())
        with pytest.raises(AssertionError):
            assert float((x_pos - dt * v_bad).abs().mean().item()) < float(x_pos.abs().mean().item())
    finally:
        m6.close()
        monkeypatch.undo()

    # M_SDK_7: H3-Image (a) skip pad/crop, (b) fallback root PDD, (c) silent fallback on missing sample_sigmas
    # (7a) Skip pad & skip crop
    lib_m7a = FakeQFLib(engine_version=(0, 0, 25), echo_scale=1.0)
    m7a = QuantFuncMiniMaxH3ImageTransformer2DModel.from_pretrained(h3_img_ckpt, lib=lib_m7a, torch_dtype=torch.float32)
    try:
        x_odd = torch.randn(1, _H3_LATENT_CH, 1, 63, 63, dtype=torch.float32)
        ctx_h3 = torch.randn(1, 6, _H3_TEXT_DIM, dtype=torch.float32)
        monkeypatch.setattr(h3img_mod.F, "pad", lambda t, pad, *a, **kw: t)
        out_nopad = m7a(x_odd, encoder_hidden_states=ctx_h3, timestep=1.0, sample_sigmas=[1.0, 0.0])
        assert out_nopad.sample.shape == (1, _H3_LATENT_CH, 1, 63, 63)
        with pytest.raises(AssertionError):
            assert lib_m7a.sessions[-1]["width"] == 1024
        monkeypatch.undo()

        # Mutate real internal _crop_spatial_padding helper -> padded 64x64 leaks out of forward()
        monkeypatch.setattr(h3img_mod, "_crop_spatial_padding", lambda vo, orig_h, orig_w: vo)
        out_uncropped = m7a(x_odd, encoder_hidden_states=ctx_h3, timestep=1.0, sample_sigmas=[1.0, 0.0])
        with pytest.raises(AssertionError):
            assert tuple(out_uncropped.sample.shape) == (1, _H3_LATENT_CH, 1, 63, 63)
    finally:
        m7a.close()
        monkeypatch.undo()

    # (7b) Fallback reading top-level root pdd_steps breaks transformer-only PDD isolation
    ckpt_root_leak = _make_h3_image_ckpt(
        tmp_path / "minimax-h3-image-root-leak.safetensors",
        pdd_steps=6,
        metadata={
            "config": json.dumps(
                {
                    "pdd_steps": 3,
                    "pdd_sigmas": [1.0, 0.5, 0.25, 0.0],
                    "transformer": {"pdd_steps": 6, "pdd_sigmas": _H3_IMAGE_PDD_SIGMAS},
                }
            )
        },
    )
    orig_meta_parse = h3img_mod._parse_strict_metadata_config

    def _broken_root_fallback(raw_cfg: str, *, weights_path: str) -> dict[str, Any]:
        doc = orig_meta_parse(raw_cfg, weights_path=weights_path)
        if "pdd_steps" in doc:
            doc["transformer"] = {"pdd_steps": doc["pdd_steps"], "pdd_sigmas": doc["pdd_sigmas"]}
        return doc

    monkeypatch.setattr(h3img_mod, "_parse_strict_metadata_config", _broken_root_fallback)
    with pytest.raises(ValueError, match="video_out"):
        QuantFuncMiniMaxH3ImageTransformer2DModel.from_pretrained(
            ckpt_root_leak, lib=FakeQFLib(), torch_dtype=torch.float32
        )
    monkeypatch.undo()

    # (7c) Silent fallback to self.pdd_sigmas when sample_sigmas missing breaks ValueError guard
    lib_m7c = FakeQFLib(engine_version=(0, 0, 25))
    m7c = QuantFuncMiniMaxH3ImageTransformer2DModel.from_pretrained(h3_img_ckpt, lib=lib_m7c, torch_dtype=torch.float32)
    try:
        monkeypatch.setattr(m7c, "_resolve_sample_sigmas", lambda step_sigmas: list(m7c.pdd_sigmas))
        try:
            m7c(
                torch.randn(1, _H3_LATENT_CH, 16, 16),
                encoder_hidden_states=torch.randn(1, 6, _H3_TEXT_DIM),
                timestep=1.0,
            )
            raised_m7c = False
        except ValueError:
            raised_m7c = True
        with pytest.raises(AssertionError):
            assert raised_m7c
    finally:
        m7c.close()
        monkeypatch.undo()

    # M_SDK_8: MOSS-Image (a) drop CA bias rotation, (b) skip Tier-3 bias digest guard, (c) mis-allocate velocity_out as in_channels
    x_m = torch.randn(1, _MOSS_LATENT_CH, 8, 8, dtype=torch.float32)
    ctrl_m = torch.randn(1, _MOSS_LATENT_CH, 8, 8, dtype=torch.float32)
    ctx_mc = torch.randn(1, 12, _MOSS_TEXT_DIM, dtype=torch.float32)
    ctx_mu = torch.randn(1, 8, _MOSS_TEXT_DIM, dtype=torch.float32)
    bias_mc = torch.ones(12, dtype=torch.float32)
    bias_mu = torch.full((8,), -1.0, dtype=torch.float32)

    # (8a) Dropping CA bias normalization skips Step-0 options rotation
    lib_m8a = FakeQFLib(engine_version=(0, 0, 25))
    m8a = QuantFuncMOSSImageTransformer2DModel.from_pretrained(moss_128_ckpt, lib=lib_m8a, torch_dtype=torch.float32)
    try:
        monkeypatch.setattr(moss_mod, "_normalize_step_bias_tensor", lambda *a, **kw: None)
        m8a(x_m, encoder_hidden_states=ctx_mc, timestep=1.0, context_attention_bias=bias_mc)
        m8a(x_m, encoder_hidden_states=ctx_mu, timestep=1.0, context_attention_bias=bias_mu)
        with pytest.raises(AssertionError):
            assert len(lib_m8a.sessions) == 2
    finally:
        m8a.close()
        monkeypatch.undo()

    # (8b) Constant bias digest neutralizes Tier-3 bias mutation rejection
    lib_m8b = FakeQFLib(engine_version=(0, 0, 25))
    m8b = QuantFuncMOSSImageTransformer2DModel.from_pretrained(moss_128_ckpt, lib=lib_m8b, torch_dtype=torch.float32)
    try:
        monkeypatch.setattr(
            moss_mod,
            "_bias_vals_and_digest",
            lambda raw_vals, *, field: ([float(v) for v in raw_vals], b"STALE"),
        )
        monkeypatch.setattr(
            moss_mod,
            "_normalize_step_bias_tensor",
            lambda bias, *, batch, seq_lens: [([float(v) for v in bias.tolist()], b"STALE")] * batch if bias is not None else None,
        )
        m8b.set_context_attention_biases({1: bias_mc})
        with m8b.sampling_session(width=128, height=128, num_steps=4, cond_dtype=torch.float32):
            try:
                m8b(x_m, encoder_hidden_states=ctx_mc, timestep=1.0, context_attention_bias=bias_mc * 3.0)
                raised_m8b = False
            except InvalidArgError:
                raised_m8b = True
            with pytest.raises(AssertionError):
                assert raised_m8b
    finally:
        m8b.close()
        monkeypatch.undo()

    # (8c) Returning velocity_out with in_channels=256 instead of latent_channels=128 fails output shape invariant
    lib_m8c = FakeQFLib(engine_version=(0, 0, 25))
    m8c = QuantFuncMOSSImageTransformer2DModel.from_pretrained(moss_256_ckpt, lib=lib_m8c, torch_dtype=torch.float32)
    try:
        orig_empty = moss_mod.torch.empty
        monkeypatch.setattr(
            moss_mod.torch,
            "empty",
            lambda shape, *a, **kw: orig_empty(
                (shape[0], m8c.in_channels, shape[2], shape[3])
                if len(shape) == 4 and shape[1] == m8c.latent_channels
                else shape,
                *a,
                **kw,
            ),
        )
        out_bad_ch = m8c(x_m, encoder_hidden_states=ctx_mc, timestep=1.0, concat_latent_image=ctrl_m)
        with pytest.raises(AssertionError):
            assert out_bad_ch.sample.shape[1] == _MOSS_LATENT_CH
    finally:
        m8c.close()
        monkeypatch.undo()

    # M_SDK_10: Corrupted default_quality_ratio breaks preset quality ratio contract
    orig_load_preset = base_mod.QuantFuncBaseTransformer._load_preset_metadata

    def _mutated_preset(cls: Any, arch: str | None) -> Any:
        preset = orig_load_preset.__func__(cls, arch)
        if preset is not None and arch == "minimax_h3_image":
            return dataclasses.replace(preset, default_quality_ratio=0.80)
        if preset is not None and arch == "moss_image":
            return dataclasses.replace(preset, default_quality_ratio=1.0)
        return preset

    monkeypatch.setattr(base_mod.QuantFuncBaseTransformer, "_load_preset_metadata", classmethod(_mutated_preset))
    lib_m10 = FakeQFLib(engine_version=(0, 0, 25))
    m10_h3 = QuantFuncMiniMaxH3ImageTransformer2DModel.from_pretrained(h3_img_ckpt, lib=lib_m10, torch_dtype=torch.float32)
    m10_moss = QuantFuncMOSSImageTransformer2DModel.from_pretrained(moss_128_ckpt, lib=lib_m10, torch_dtype=torch.float32)
    try:
        m10_h3(torch.randn(1, _H3_LATENT_CH, 16, 16), encoder_hidden_states=torch.randn(1, 6, _H3_TEXT_DIM), timestep=1.0, sample_sigmas=[1.0, 0.0])
        with pytest.raises(AssertionError):
            assert lib_m10.sessions[-1]["options"][WIRE_QUALITY_RATIO_KEY] == pytest.approx(1.0)
        m10_moss(x_m, encoder_hidden_states=ctx_mc, timestep=1.0)
        with pytest.raises(AssertionError):
            assert lib_m10.sessions[-1]["options"][WIRE_QUALITY_RATIO_KEY] == pytest.approx(0.85)
    finally:
        m10_h3.close()
        m10_moss.close()
        monkeypatch.undo()

    # M_SDK_11: Making base._check_min_engine_version a no-op lets v0.0.24 engine load succeed
    monkeypatch.setattr(base_mod, "_check_min_engine_version", lambda *a, **kw: None)
    for cls, ckpt in (
        (QuantFuncMOSSImageTransformer2DModel, moss_128_ckpt),
        (QuantFuncMiniMaxH3ImageTransformer2DModel, h3_img_ckpt),
    ):
        try:
            leaked = cls.from_pretrained(
                ckpt,
                lib=FakeQFLib(engine_version=(0, 0, 24)),
                torch_dtype=torch.float32,
            )
            leaked.close()
            raised_m11 = False
        except UnsupportedError:
            raised_m11 = True
        with pytest.raises(AssertionError):
            assert raised_m11
    monkeypatch.undo()

    # M_SDK_12: Breaking MOSS B=2 split / 128->256 ref padding / image_slots==[0] fails FakeQFLib contract
    lib_m12 = FakeQFLib(engine_version=(0, 0, 25))
    m12 = QuantFuncMOSSImageTransformer2DModel.from_pretrained(moss_256_ckpt, lib=lib_m12, torch_dtype=torch.float32)
    try:
        # (12a) Sending unsplit B=2 directly to _run_step fails FakeQFLib strict B==1 check
        orig_run_step = m12._run_step

        def _unsplit_step(*, latent_in: torch.Tensor, **kw: Any) -> Any:
            doubled = torch.cat([latent_in, latent_in], dim=0).contiguous()
            return orig_run_step(latent_in=doubled, **kw)

        monkeypatch.setattr(m12, "_run_step", _unsplit_step)
        with pytest.raises(InvalidArgError, match="moss_image latent_in"):
            m12(x_m, encoder_hidden_states=ctx_mc, timestep=1.0, concat_latent_image=ctrl_m)
        m12.end_session_if_open()
        monkeypatch.undo()

        # (12b) Dropping 128->256 right zero-pad before qf_xfm_step_refs fails FakeQFLib ref_dims[1]==in_channels check
        orig_step_refs = m12._run_step_refs
        ref_128 = torch.randn(1, _MOSS_LATENT_CH, 8, 8, dtype=torch.float32)

        def _unpadded_refs(*, ref_latents: list[torch.Tensor], **kw: Any) -> Any:
            return orig_step_refs(
                ref_latents=[r[:, :_MOSS_LATENT_CH].contiguous() for r in ref_latents],
                **kw,
            )

        monkeypatch.setattr(m12, "_run_step_refs", _unpadded_refs)
        with pytest.raises(InvalidArgError, match="must equal in_channels=256"):
            m12(x_m, encoder_hidden_states=ctx_mc, timestep=1.0, concat_latent_image=ctrl_m, ref_latents=[ref_128])
        m12.end_session_if_open()
        monkeypatch.undo()

        # (12c) Passing non-zero image_slots=[1] fails FakeQFLib strict all-zero slot check
        monkeypatch.setattr(
            m12,
            "_run_step_refs",
            lambda **kw: orig_step_refs(**{**kw, "image_slots": [1] * len(kw["ref_latents"])}),
        )
        with pytest.raises(InvalidArgError, match="all 0"):
            m12(x_m, encoder_hidden_states=ctx_mc, timestep=1.0, concat_latent_image=ctrl_m, ref_latents=[ref_128])
    finally:
        m12.close()
        monkeypatch.undo()
