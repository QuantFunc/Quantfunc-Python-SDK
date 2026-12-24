"""Unit, trust-boundary, equivalence, Phase 2 pipeline wiring, and M1-M8 mutation tests for MiniMax-H3 VAE.

All tests execute cleanly on pure CPU (zero GPU required, ``CUDA_VISIBLE_DEVICES=""``).
"""

from __future__ import annotations

import json
import math
import os
import shutil
import struct
import subprocess
import sys
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file as st_save_file
from test_layering_and_hygiene import (
    REPO_ROOT,
    check_layering_dag,
    check_no_hardcoded_model_geometry,
)

from quantfunc.core import checkpoint, quant_ops
from quantfunc.models import minimax_h3_vae
from quantfunc.models.minimax_h3_vae import (
    DEFAULT_LATENTS_MEAN,
    DEFAULT_LATENTS_STD,
    IMAGENET_MEAN,
    IMAGENET_STD,
    AutoencoderKLOutput,
    CausalConv3d,
    DecoderOutput,
    EncoderFCN3D,
    QuantFuncMiniMaxH3VideoVAE,
    detect_minimax_h3_vae_checkpoint,
    resolve_vae_compute_dtype,
)

# ── Synthetic safetensors builders ───────────────────────────────────────────


def _write_raw_safetensors(
    path: Path,
    header_obj: Any,
    payload: bytes = b"",
    *,
    declared_header_len: int | None = None,
    raw_header_bytes: bytes | None = None,
) -> Path:
    if raw_header_bytes is None:
        raw_hdr = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
    else:
        raw_hdr = raw_header_bytes
    hdr_len = len(raw_hdr) if declared_header_len is None else declared_header_len
    path.write_bytes(struct.pack("<Q", hdr_len) + raw_hdr + payload)
    return path


def _quantize_linear_weight(
    w_fp32: torch.Tensor,
    *,
    convrot: bool,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    w_src = quant_ops.rotate_weight(w_fp32, group_size) if convrot else w_fp32
    scale = w_src.abs().max(dim=-1, keepdim=True).values.clamp_min(1e-6) / 127.0
    w_i8 = (w_src / scale).round().clamp(-127, 127).to(torch.int8)
    return w_i8, scale.to(torch.float32)


def _encode_comfy_quant(obj: Mapping[str, Any] | bytes) -> torch.Tensor:
    raw = obj if isinstance(obj, bytes) else json.dumps(obj).encode("utf-8")
    return torch.tensor(list(raw), dtype=torch.uint8)


def _build_synthetic_vae_checkpoint(
    path: Path,
    *,
    arch: str = "sol",
    prefix: str = "decoder.",
    num_layers: int = 2,
    quant: str = "int8_convrot",  # "int8_convrot", "int8_tensorwise", "dense"
    convrot_groupsize: int = 256,
    dim: int = 256,
    heads: int = 4,
    dim_head: int = 64,
    ffn_dim: int = 512,
    latent_channels: int = 24,
    vae_ratio: int = 16,
    vae_ratio_t: int = 4,
    has_encoder: bool = True,
    encoder_ch: int = 4,
    dense_dtype: torch.dtype = torch.float32,
    include_pqc: bool = True,
    pqc_prefixed: bool = False,
    qc_prefixed: bool = False,
    include_metadata: bool = True,
    metadata_num_layers: int = 36,
    use_v2_quant_meta: bool = False,
    bare_int8_no_descriptor: bool = False,
    register_count: int = 4,
    proj_out_scale: float = 0.02,
    proj_out_bias_per_pt: tuple[float, float, float, float] | None = None,
    seed: int = 42,
) -> tuple[Path, dict[str, torch.Tensor]]:
    """Build a valid synthetic MiniMax-H3 VAE checkpoint and return ``(path, fp32_ref_weights)``."""
    g = torch.Generator().manual_seed(seed)

    def _randn(*shape: int, scale: float = 0.05) -> torch.Tensor:
        return torch.randn(shape, generator=g, dtype=torch.float32) * scale

    tensors: dict[str, torch.Tensor] = {}
    ref_fp32: dict[str, torch.Tensor] = {}
    v2_layers: dict[str, dict[str, Any]] = {}

    b_prefix = f"{prefix}blocks." if arch == "sol" else f"{prefix}transformer_blocks."

    # Wrapper decoder tensors
    x_w = _randn(dim, latent_channels, scale=0.08)
    x_b = _randn(dim, scale=0.02)
    tensors[f"{prefix}x_embedder.weight"] = x_w.to(dense_dtype)
    tensors[f"{prefix}x_embedder.bias"] = x_b.to(dense_dtype)
    ref_fp32[f"{prefix}x_embedder.weight"] = x_w
    ref_fp32[f"{prefix}x_embedder.bias"] = x_b

    if register_count > 0:
        rt = _randn(1, register_count, dim, scale=0.05)
        tensors[f"{prefix}register_tokens"] = rt.to(dense_dtype)
        ref_fp32[f"{prefix}register_tokens"] = rt

    if arch == "vit3d":
        tensors[f"{prefix}mask_token"] = torch.zeros(1, 1, dim, dtype=dense_dtype)

    no_w = torch.ones(dim, dtype=torch.float32)
    no_b = torch.zeros(dim, dtype=torch.float32)
    tensors[f"{prefix}norm_out.weight"] = no_w.to(dense_dtype)
    tensors[f"{prefix}norm_out.bias"] = no_b.to(dense_dtype)
    ref_fp32[f"{prefix}norm_out.weight"] = no_w
    ref_fp32[f"{prefix}norm_out.bias"] = no_b

    out_proj_dim = 3 * vae_ratio_t * vae_ratio * vae_ratio
    po_w = _randn(out_proj_dim, dim, scale=proj_out_scale)
    if proj_out_bias_per_pt is not None:
        po_b = torch.zeros(3, vae_ratio_t, vae_ratio, vae_ratio, dtype=torch.float32)
        for pt_i, val in enumerate(proj_out_bias_per_pt):
            po_b[:, pt_i, :, :] = val
        po_b = po_b.reshape(-1)
    else:
        po_b = _randn(out_proj_dim, scale=0.02)
    tensors[f"{prefix}proj_out.weight"] = po_w.to(dense_dtype)
    tensors[f"{prefix}proj_out.bias"] = po_b.to(dense_dtype)
    ref_fp32[f"{prefix}proj_out.weight"] = po_w
    ref_fp32[f"{prefix}proj_out.bias"] = po_b

    if include_pqc:
        pqc_k = f"{prefix}post_quant_conv" if pqc_prefixed else "post_quant_conv"
        pqc_w = torch.eye(latent_channels, dtype=torch.float32).view(latent_channels, latent_channels, 1, 1, 1)
        pqc_b = torch.zeros(latent_channels, dtype=torch.float32)
        tensors[f"{pqc_k}.weight"] = pqc_w.to(dense_dtype)
        tensors[f"{pqc_k}.bias"] = pqc_b.to(dense_dtype)
        ref_fp32[f"{pqc_k}.weight"] = pqc_w
        ref_fp32[f"{pqc_k}.bias"] = pqc_b

    # Transformer blocks
    for i in range(num_layers):
        b = f"{b_prefix}{i}."
        for vname, base_val in (("norm1.weight", 1.0), ("norm2.weight", 1.0), ("scale1", 0.2), ("scale2", 0.2)):
            vec = torch.full((dim,), base_val, dtype=torch.float32) + _randn(dim, scale=0.02)
            tensors[b + vname] = vec.to(dense_dtype)
            ref_fp32[b + vname] = vec

        lin_specs = (
            ("attn.to_qkv", 3 * dim, dim),
            ("attn.to_out", dim, dim),
            ("ff.w1", 2 * ffn_dim, dim),
            ("ff.w2", dim, ffn_dim),
        )
        for sname, out_f, in_f in lin_specs:
            base_k = f"{b}{sname}"
            w_f = _randn(out_f, in_f, scale=0.05)
            b_f = _randn(out_f, scale=0.01)
            ref_fp32[f"{base_k}.weight"] = w_f
            ref_fp32[f"{base_k}.bias"] = b_f
            tensors[f"{base_k}.bias"] = b_f.to(dense_dtype)

            if quant == "dense":
                tensors[f"{base_k}.weight"] = w_f.to(dense_dtype)
            else:
                use_rot = quant == "int8_convrot"
                w_i8, ws = _quantize_linear_weight(w_f, convrot=use_rot, group_size=convrot_groupsize)
                tensors[f"{base_k}.weight"] = w_i8
                tensors[f"{base_k}.weight_scale"] = ws
                qdesc: dict[str, Any] = {"format": "int8_tensorwise", "convrot": use_rot}
                if use_rot:
                    qdesc["convrot_groupsize"] = convrot_groupsize
                if use_v2_quant_meta:
                    v2_layers[base_k] = qdesc
                elif not bare_int8_no_descriptor:
                    tensors[f"{base_k}.comfy_quant"] = _encode_comfy_quant(qdesc)

    # Optional encoder + quant_conv
    ch_mult = (1, 1, 1, 1, 1, 1)
    space_down = (2, 2, 2, 2, 1, 1)
    time_down = (1, 2, 2, 1, 1, 1)
    num_res_blocks = 1
    if has_encoder:
        enc = EncoderFCN3D(
            ch=encoder_ch,
            ch_mult=ch_mult,
            space_down=space_down,
            time_down=time_down,
            num_res_blocks=num_res_blocks,
            in_channels=3,
            z_channels=latent_channels,
            double_z=True,
        )
        with torch.no_grad():
            for pname, param in enc.named_parameters():
                if pname.endswith(".weight"):
                    if param.ndim == 1:
                        param.fill_(1.0)
                    else:
                        param.copy_(_randn(*param.shape, scale=0.04))
                else:
                    param.zero_()
                tensors[f"encoder.{pname}"] = param.detach().to(dense_dtype)
                ref_fp32[f"encoder.{pname}"] = param.detach().clone()

        qc_k = f"{prefix}quant_conv" if qc_prefixed else "quant_conv"
        qc_w = torch.eye(2 * latent_channels, dtype=torch.float32).view(
            2 * latent_channels, 2 * latent_channels, 1, 1, 1
        )
        qc_b = torch.zeros(2 * latent_channels, dtype=torch.float32)
        tensors[f"{qc_k}.weight"] = qc_w.to(dense_dtype)
        tensors[f"{qc_k}.bias"] = qc_b.to(dense_dtype)
        ref_fp32[f"{qc_k}.weight"] = qc_w
        ref_fp32[f"{qc_k}.bias"] = qc_b

    # Latents mean/std tensors
    lm = torch.tensor(DEFAULT_LATENTS_MEAN[:latent_channels], dtype=torch.float32)
    ls = torch.tensor(DEFAULT_LATENTS_STD[:latent_channels], dtype=torch.float32)
    tensors["latents_mean"] = lm.to(dense_dtype)
    tensors["latents_std"] = ls.to(dense_dtype)

    metadata: dict[str, str] = {}
    if include_metadata:
        source_cfg: dict[str, Any] = {
            "in_channels": 3,
            "out_ch": 3,
            "z_channels": latent_channels,
            "embed_dim": latent_channels,
            "vae_ratio": vae_ratio,
            "vae_ratio_t": vae_ratio_t,
            "pixel_norm_type": "imagenet",
            "vit_decoder_kwargs": {
                "dim_head": dim_head,
                "heads": heads,
                "num_layers": metadata_num_layers,
                "rope_dim_ratio": 0.75,
                "rope_theta": 100.0,
            },
        }
        if has_encoder:
            source_cfg.update(
                {
                    "ch": encoder_ch,
                    "ch_mult": list(ch_mult),
                    "space_down": list(space_down),
                    "time_down": list(time_down),
                    "num_res_blocks": num_res_blocks,
                }
            )
        metadata["minimax_h3_video_vae"] = json.dumps(
            {
                "latents_mean": lm.tolist(),
                "latents_std": ls.tolist(),
                "vae_clip_length": 17,
                "vae_token_drop": 3,
                "source_config": source_cfg,
            }
        )
    if use_v2_quant_meta:
        metadata["_quantization_metadata"] = json.dumps({"format_version": "1.0", "layers": v2_layers})

    st_save_file(tensors, str(path), metadata=metadata or None)
    return path, ref_fp32


# ── U01: Sol INT8 ConvRot detection ignoring metadata num_layers=36 trap ─────


def test_detect_sol_metadata_trap(tmp_path: Path) -> None:
    ckpt, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "sol_trap.safetensors",
        arch="sol",
        prefix="decoder.",
        num_layers=4,
        quant="int8_convrot",
        convrot_groupsize=256,
        metadata_num_layers=36,
    )
    info = detect_minimax_h3_vae_checkpoint(ckpt)
    assert info.arch == "sol"
    assert info.prefix == "decoder."
    assert info.num_layers == 4  # Ignores metadata num_layers=36!
    assert info.quant == "int8_convrot"
    assert info.convrot_groupsize == 256
    assert info.has_encoder is True
    assert info.post_quant_conv_key == "post_quant_conv.weight"
    assert info.quant_conv_key == "quant_conv.weight"

    vae = QuantFuncMiniMaxH3VideoVAE.from_pretrained(ckpt, device="cpu")
    assert vae.arch == "sol"
    assert vae.num_layers == 4
    assert vae.quant == "int8_convrot"
    assert len(vae.decoder.blocks) == 4


# ── U02: S2-S6 detection, dual prefixes, missing metadata, forward parity ────


def test_detect_and_forward_s2_s3_s6(tmp_path: Path) -> None:
    z_in = torch.randn(1, 24, 2, 2, 2, generator=torch.Generator().manual_seed(7))

    # S2: Prefixless Sol (decoder-only, no post_quant_conv -> identity)
    s2_ckpt, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "s2_prefixless_sol.safetensors",
        arch="sol",
        prefix="",
        num_layers=2,
        quant="int8_convrot",
        has_encoder=False,
        include_pqc=False,
        include_metadata=False,
    )
    info_s2 = detect_minimax_h3_vae_checkpoint(s2_ckpt)
    assert info_s2.arch == "sol"
    assert info_s2.prefix == ""
    assert info_s2.num_layers == 2
    assert info_s2.has_encoder is False
    assert info_s2.post_quant_conv_key is None
    assert info_s2.heads == 4 and info_s2.dim_head == 64
    vae_s2 = QuantFuncMiniMaxH3VideoVAE.from_pretrained(s2_ckpt, device="cpu")
    out_s2 = vae_s2.decode(z_in).sample
    assert out_s2.shape == (1, 3, 5, 32, 32)
    assert torch.isfinite(out_s2).all()

    # S3 (Sol Dense) vs S6 (v2 _quantization_metadata convrot=False) vs S6 bare INT8
    s3_ckpt, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "s3_sol_dense.safetensors",
        arch="sol",
        prefix="decoder.",
        num_layers=2,
        quant="dense",
        pqc_prefixed=True,
        qc_prefixed=True,
        seed=99,
    )
    s6_v2_ckpt, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "s6_v2_meta.safetensors",
        arch="sol",
        prefix="decoder.",
        num_layers=2,
        quant="int8_tensorwise",
        use_v2_quant_meta=True,
        pqc_prefixed=True,
        qc_prefixed=True,
        seed=99,
    )
    s6_bare_ckpt, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "s6_bare_i8.safetensors",
        arch="sol",
        prefix="decoder.",
        num_layers=2,
        quant="int8_tensorwise",
        bare_int8_no_descriptor=True,
        pqc_prefixed=True,
        qc_prefixed=True,
        seed=99,
    )
    info_s3 = detect_minimax_h3_vae_checkpoint(s3_ckpt)
    info_s6_v2 = detect_minimax_h3_vae_checkpoint(s6_v2_ckpt)
    info_s6_bare = detect_minimax_h3_vae_checkpoint(s6_bare_ckpt)
    assert info_s3.quant == "dense"
    assert info_s3.post_quant_conv_key == "decoder.post_quant_conv.weight"
    assert info_s3.quant_conv_key == "decoder.quant_conv.weight"
    assert info_s6_v2.quant == "int8_tensorwise"
    assert info_s6_bare.quant == "int8_tensorwise"

    vae_s3 = QuantFuncMiniMaxH3VideoVAE.from_pretrained(s3_ckpt, device="cpu")
    vae_s6_v2 = QuantFuncMiniMaxH3VideoVAE.from_pretrained(s6_v2_ckpt, device="cpu")
    vae_s6_bare = QuantFuncMiniMaxH3VideoVAE.from_pretrained(s6_bare_ckpt, device="cpu")
    out_s3 = vae_s3.decode(z_in).sample
    out_s6_v2 = vae_s6_v2.decode(z_in).sample
    out_s6_bare = vae_s6_bare.decode(z_in).sample

    assert torch.allclose(out_s6_v2, out_s6_bare, atol=1e-6)
    cos = F.cosine_similarity(out_s3.flatten(), out_s6_v2.flatten(), dim=0).item()
    assert cos > 0.995, f"Expected INT8 plain to align with dense reference, got cos={cos}"

    # S4 & S5: Standard video VAE INT8 ConvRot vs FP16 dense detection + forward numerical parity
    s4_ckpt, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "s4_vit3d_int8.safetensors",
        arch="vit3d",
        num_layers=2,
        quant="int8_convrot",
        dense_dtype=torch.float32,
        seed=123,
    )
    s5_ckpt, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "s5_vit3d_fp16.safetensors",
        arch="vit3d",
        num_layers=2,
        quant="dense",
        dense_dtype=torch.float16,
        seed=123,
    )
    assert detect_minimax_h3_vae_checkpoint(s4_ckpt).arch == "vit3d"
    assert detect_minimax_h3_vae_checkpoint(s4_ckpt).quant == "int8_convrot"
    assert detect_minimax_h3_vae_checkpoint(s5_ckpt).arch == "vit3d"
    assert detect_minimax_h3_vae_checkpoint(s5_ckpt).quant == "dense"

    vae_s4 = QuantFuncMiniMaxH3VideoVAE.from_pretrained(s4_ckpt, device="cpu", tiling=False)
    vae_s5 = QuantFuncMiniMaxH3VideoVAE.from_pretrained(s5_ckpt, device="cpu", tiling=False)
    out_s4 = vae_s4.decode(z_in).sample
    out_s5 = vae_s5.decode(z_in).sample
    assert out_s4.shape == out_s5.shape == (1, 3, 5, 32, 32)
    cos_36l = F.cosine_similarity(out_s4.flatten(), out_s5.flatten(), dim=0).item()
    assert cos_36l > 0.995, f"Expected 36L INT8 ConvRot to align with 36L dense, got cos={cos_36l}"

    # Local directory loading with subfolder="vae" & 2D post_quant_conv.weight
    repo_dir = tmp_path / "local_repo"
    (repo_dir / "vae").mkdir(parents=True)
    sub_ckpt, _ = _build_synthetic_vae_checkpoint(
        repo_dir / "vae" / "model.safetensors",
        arch="sol",
        num_layers=1,
        dim=64,
        heads=1,
        dim_head=64,
        ffn_dim=128,
        convrot_groupsize=64,
        has_encoder=False,
    )
    # Rewrite post_quant_conv.weight as 2D [C, C] to exercise 2D pqc path
    from safetensors import safe_open

    pqc2d_tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(sub_ckpt), framework="pt", device="cpu") as sf:
        for k in sf.keys():
            t = sf.get_tensor(k)
            if k == "post_quant_conv.weight":
                t = t.reshape(24, 24)
            pqc2d_tensors[k] = t
    st_save_file(pqc2d_tensors, str(sub_ckpt))

    vae_from_dir = QuantFuncMiniMaxH3VideoVAE.from_pretrained(repo_dir, subfolder="vae", device="cpu")
    assert vae_from_dir.arch == "sol"
    assert vae_from_dir.post_quant_conv is not None
    assert tuple(vae_from_dir.post_quant_conv.weight.shape) == (24, 24, 1, 1, 1)
    assert vae_from_dir.decode(z_in[:, :, :1, :1, :1]).sample.shape == (1, 3, 1, 16, 16)

    vae_from_dir_fn = QuantFuncMiniMaxH3VideoVAE.from_pretrained(
        repo_dir, subfolder="vae", filename="model.safetensors", device="cpu"
    )
    assert vae_from_dir_fn.arch == "sol"


# ── U03: Hardened checkpoint.py & S7 trust-boundary fail-closed matrix ───────


def test_trust_boundary_rejects_all_malformed(tmp_path: Path) -> None:
    # 1. checkpoint.py hardening: directory, FIFO (must NOT block!), broken symlink
    with pytest.raises(ValueError, match="not a regular file"):
        checkpoint.sniff_safetensors_header(tmp_path)

    if hasattr(os, "mkfifo"):
        fifo = tmp_path / "pipe.safetensors"
        os.mkfifo(fifo)
        with pytest.raises(ValueError, match="not a regular file"):
            checkpoint.sniff_safetensors_header(fifo)

    broken_link = tmp_path / "broken.safetensors"
    broken_link.symlink_to(tmp_path / "nonexistent_target.safetensors")
    with pytest.raises(FileNotFoundError):
        checkpoint.sniff_safetensors_header(broken_link)

    # 2. header_len==0, oversized header, truncated header vs st_size, non-standard JSON, RecursionError
    zero_hdr = _write_raw_safetensors(
        tmp_path / "zero_hdr.safetensors", None, raw_header_bytes=b"", declared_header_len=0
    )
    with pytest.raises(ValueError, match="Implausible"):
        checkpoint.sniff_safetensors_header(zero_hdr)

    oversized_hdr = _write_raw_safetensors(
        tmp_path / "oversized_hdr.safetensors",
        {"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}},
        payload=b"\x00" * 4,
    )
    with pytest.raises(ValueError, match="Implausible"):
        checkpoint.sniff_safetensors_header(oversized_hdr, max_header_bytes=8)

    trunc_st = _write_raw_safetensors(
        tmp_path / "trunc_decl.safetensors",
        {"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}},
        payload=b"",
        declared_header_len=500,
    )
    with pytest.raises(ValueError, match="Truncated"):
        checkpoint.sniff_safetensors_header(trunc_st)

    for bad_const in (b'{"a": NaN}', b'{"a": Infinity}', b'{"a": -Infinity}'):
        bad_json = _write_raw_safetensors(
            tmp_path / f"const_{abs(hash(bad_const))}.safetensors",
            None,
            raw_header_bytes=bad_const,
        )
        with pytest.raises(ValueError, match="Non-standard JSON constant"):
            checkpoint.sniff_safetensors_header(bad_json)

    # Deeply nested JSON -> RecursionError normalized to ValueError across checkpoint, quant_ops, vae
    deep_json = b"[" * 10000 + b"]" * 10000
    deep_st = _write_raw_safetensors(tmp_path / "deep.safetensors", None, raw_header_bytes=deep_json)
    with pytest.raises(ValueError, match="Malformed safetensors header JSON"):
        checkpoint.sniff_safetensors_header(deep_st)
    with pytest.raises(ValueError, match="Malformed .comfy_quant"):
        quant_ops.parse_comfy_quant_entry(deep_json)
    with pytest.raises(ValueError, match="Malformed _quantization_metadata"):
        quant_ops.parse_quantization_metadata_map({"_quantization_metadata": deep_json.decode("ascii")})

    # 3. validate_offsets=True catches OOB, reversed, negative, bool, unknown dtype, byte-span mismatch, overlap
    bad_offset_headers: list[tuple[dict[str, Any], str]] = [
        ({"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 16]}}, "Out-of-bounds"),
        ({"a": {"dtype": "F32", "shape": [1], "data_offsets": [8, 4]}}, "Out-of-bounds"),
        ({"a": {"dtype": "F32", "shape": [1], "data_offsets": [-1, 4]}}, "Out-of-bounds"),
        ({"a": {"dtype": "F32", "shape": [1], "data_offsets": [True, 4]}}, "Non-integer"),
        ({"a": {"dtype": "UNKNOWN", "shape": [1], "data_offsets": [0, 4]}}, "Unsupported or invalid dtype"),
        ({"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 8]}}, "Byte span mismatch"),
        (
            {
                "a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
                "b": {"dtype": "F32", "shape": [1], "data_offsets": [2, 6]},
            },
            "Overlapping data_offsets",
        ),
    ]
    for idx, (hdr, pattern) in enumerate(bad_offset_headers):
        p = _write_raw_safetensors(tmp_path / f"bad_off_{idx}.safetensors", hdr, payload=b"\x00" * 8)
        # Default validate_offsets=False remains backwards-compatible
        assert isinstance(checkpoint.sniff_safetensors_header(p), dict)
        with pytest.raises(ValueError, match=pattern):
            checkpoint.sniff_safetensors_header(p, validate_offsets=True)

    # .comfy_quant shape[0] != end - start rejected by single-FD sniff_safetensors_header_with_slices
    bad_cq_span = _write_raw_safetensors(
        tmp_path / "bad_cq_span.safetensors",
        {"layer.comfy_quant": {"dtype": "U8", "shape": [10], "data_offsets": [0, 2]}},
        payload=b"{}",
    )
    with pytest.raises(ValueError, match="Byte span mismatch"):
        checkpoint.sniff_safetensors_header_with_slices(
            bad_cq_span, slice_predicate=lambda k: k.endswith(".comfy_quant"), validate_offsets=True
        )
    with pytest.raises(ValueError, match="does not match byte span"):
        checkpoint.sniff_safetensors_header_with_slices(
            bad_cq_span, slice_predicate=lambda k: k.endswith(".comfy_quant"), validate_offsets=False
        )

    # 4. S7 Audio VAE & foreign Flux/DiT checkpoints
    audio_ckpt = tmp_path / "audio.safetensors"
    st_save_file({"pre_block.attn.zero_k_bias": torch.zeros(4)}, str(audio_ckpt))
    with pytest.raises(ValueError, match="Audio VAE"):
        detect_minimax_h3_vae_checkpoint(audio_ckpt)

    foreign_ckpt = tmp_path / "flux.safetensors"
    st_save_file({"decoder.mid_block.resnets.0.conv1.weight": torch.zeros(4, 4, 3, 3)}, str(foreign_ckpt))
    with pytest.raises(ValueError, match="not a supported"):
        detect_minimax_h3_vae_checkpoint(foreign_ckpt)

    # 5. Build valid base tensor dict and mutate each trust boundary one by one
    base_ckpt, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "base_valid.safetensors",
        arch="sol",
        num_layers=2,
        quant="int8_convrot",
        dim=64,
        heads=1,
        dim_head=64,
        ffn_dim=128,
        convrot_groupsize=64,
        has_encoder=False,
    )
    from safetensors import safe_open

    base_tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(base_ckpt), framework="pt", device="cpu") as sf:
        for k in sf.keys():
            base_tensors[k] = sf.get_tensor(k)

    # 5a. Non-contiguous block index (0 and 2, missing 1)
    gap_tensors = {
        (k.replace("blocks.1.", "blocks.2.") if "blocks.1." in k else k): v
        for k, v in base_tensors.items()
    }
    gap_p = tmp_path / "gap.safetensors"
    st_save_file(gap_tensors, str(gap_p))
    with pytest.raises(ValueError, match="Non-contiguous"):
        detect_minimax_h3_vae_checkpoint(gap_p)

    # 5b. Missing weight_scale
    no_ws = {k: v for k, v in base_tensors.items() if k != "decoder.blocks.0.attn.to_qkv.weight_scale"}
    no_ws_p = tmp_path / "no_ws.safetensors"
    st_save_file(no_ws, str(no_ws_p))
    with pytest.raises(ValueError, match="weight_scale"):
        detect_minimax_h3_vae_checkpoint(no_ws_p)

    # 5c. Wrong-shape weight_scale
    bad_ws_sh = dict(base_tensors)
    bad_ws_sh["decoder.blocks.0.attn.to_qkv.weight_scale"] = torch.ones(17, 1)
    bad_ws_sh_p = tmp_path / "bad_ws_sh.safetensors"
    st_save_file(bad_ws_sh, str(bad_ws_sh_p))
    with pytest.raises(ValueError, match="weight_scale shape"):
        detect_minimax_h3_vae_checkpoint(bad_ws_sh_p)

    # 5d. Non-positive or non-finite weight_scale rejected on load
    for bad_val, tag in ((0.0, "zero"), (-1.0, "neg"), (float("nan"), "nan"), (float("inf"), "inf")):
        t_mut = dict(base_tensors)
        ws_bad = t_mut["decoder.blocks.0.attn.to_qkv.weight_scale"].clone()
        ws_bad[0, 0] = bad_val
        t_mut["decoder.blocks.0.attn.to_qkv.weight_scale"] = ws_bad
        p_mut = tmp_path / f"bad_ws_{tag}.safetensors"
        st_save_file(t_mut, str(p_mut))
        with pytest.raises(ValueError):
            QuantFuncMiniMaxH3VideoVAE.from_pretrained(p_mut, device="cpu")

    # 5e. .comfy_quant > 64 KiB, malformed JSON, bool convrot_groupsize, non-power-of-4, non-dividing, nvfp4
    bad_cq_payloads: list[tuple[str, bytes]] = [
        ("oversized", b"{" + b" " * (quant_ops.MAX_COMFY_QUANT_BYTES + 16) + b"}"),
        ("bad_utf8", b"\xff\xfe\xfd"),
        ("bad_json", b"{not valid json"),
        ("json_list", b"[1, 2, 3]"),
        ("json_nan", b'{"format":"int8_tensorwise","x":NaN}'),
        ("bool_gs", b'{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":true}'),
        ("pow2_not_4", b'{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":8}'),
        ("non_div_gs", b'{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}'),
        ("nvfp4", b'{"format":"nvfp4"}'),
        ("fp8", b'{"format":"float8_e4m3fn"}'),
    ]
    for tag, raw_b in bad_cq_payloads:
        t_mut = dict(base_tensors)
        t_mut["decoder.blocks.0.attn.to_qkv.comfy_quant"] = _encode_comfy_quant(raw_b)
        p_mut = tmp_path / f"bad_cq_{tag}.safetensors"
        st_save_file(t_mut, str(p_mut))
        with pytest.raises(ValueError):
            detect_minimax_h3_vae_checkpoint(p_mut)

    # 5f. Metadata heads * dim_head != dim rejected
    bad_heads_p = tmp_path / "bad_heads.safetensors"
    bad_meta = {
        "minimax_h3_video_vae": json.dumps(
            {"source_config": {"vit_decoder_kwargs": {"heads": 3, "dim_head": 64}}}
        )
    }
    st_save_file(base_tensors, str(bad_heads_p), metadata=bad_meta)
    with pytest.raises(ValueError, match="head geometry"):
        detect_minimax_h3_vae_checkpoint(bad_heads_p)

    # 5g. Non-positive latents_std rejected
    bad_ls = dict(base_tensors)
    ls_t = bad_ls["latents_std"].clone()
    ls_t[0] = 0.0
    bad_ls["latents_std"] = ls_t
    bad_ls_p = tmp_path / "bad_ls.safetensors"
    st_save_file(bad_ls, str(bad_ls_p))
    with pytest.raises(ValueError, match="latents_std"):
        QuantFuncMiniMaxH3VideoVAE.from_pretrained(bad_ls_p, device="cpu")

    # 5h. Unsupported format inside _quantization_metadata rejected + odd swiglu width rejected
    bad_v2_p = tmp_path / "bad_v2_nvfp4.safetensors"
    no_cq = {k: v for k, v in base_tensors.items() if not k.endswith(".comfy_quant")}
    st_save_file(
        no_cq,
        str(bad_v2_p),
        metadata={
            "_quantization_metadata": json.dumps(
                {"layers": {"decoder.blocks.0.attn.to_qkv": {"format": "nvfp4"}}}
            )
        },
    )
    with pytest.raises(ValueError, match="Unsupported quantization format"):
        detect_minimax_h3_vae_checkpoint(bad_v2_p)

    with pytest.raises(ValueError, match="even last dimension"):
        quant_ops.apply_input_act(torch.zeros(1, 5), "swiglu")

    # 5i. Deeply nested minimax_h3_video_vae metadata -> RecursionError normalized to ValueError
    deep_meta_p = tmp_path / "deep_h3_meta.safetensors"
    st_save_file(base_tensors, str(deep_meta_p), metadata={"minimax_h3_video_vae": deep_json.decode("ascii")})
    with pytest.raises(ValueError, match="Malformed minimax_h3_video_vae metadata"):
        detect_minimax_h3_vae_checkpoint(deep_meta_p)

    # 5j. bool / None / container metadata for rope_theta, rope_dim_ratio, ch -> ValueError (never TypeError!)
    for bad_vit_kw in (
        {"rope_theta": True},
        {"rope_theta": None},
        {"rope_theta": [100.0]},
        {"rope_dim_ratio": False},
        {"rope_dim_ratio": None},
        {"rope_dim_ratio": {"v": 0.75}},
    ):
        p_bad_kw = tmp_path / f"bad_vit_{abs(hash(str(bad_vit_kw)))}.safetensors"
        st_save_file(
            base_tensors,
            str(p_bad_kw),
            metadata={"minimax_h3_video_vae": json.dumps({"source_config": {"vit_decoder_kwargs": bad_vit_kw}})},
        )
        with pytest.raises(ValueError):
            detect_minimax_h3_vae_checkpoint(p_bad_kw)

    # 5k. Encoder empty conv1 shape & bool/None ch metadata -> ValueError (never IndexError/TypeError!)
    enc_ckpt, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "enc_base_bad.safetensors",
        arch="sol",
        num_layers=1,
        dim=64,
        heads=1,
        dim_head=64,
        ffn_dim=128,
        convrot_groupsize=64,
        has_encoder=True,
    )
    enc_tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(enc_ckpt), framework="pt", device="cpu") as sf:
        for k in sf.keys():
            enc_tensors[k] = sf.get_tensor(k)

    bad_c1 = dict(enc_tensors)
    bad_c1["encoder.down.0.block.0.conv1.weight"] = torch.tensor(1.0)  # 0D empty shape []
    bad_c1_p = tmp_path / "bad_enc_c1_empty.safetensors"
    st_save_file(bad_c1, str(bad_c1_p))
    with pytest.raises(ValueError, match="conv1.weight shape"):
        detect_minimax_h3_vae_checkpoint(bad_c1_p)

    for bad_ch in (True, None, [4]):
        p_bad_ch = tmp_path / f"bad_ch_{abs(hash(str(bad_ch)))}.safetensors"
        st_save_file(
            enc_tensors,
            str(p_bad_ch),
            metadata={"minimax_h3_video_vae": json.dumps({"source_config": {"ch": bad_ch}})},
        )
        with pytest.raises(ValueError, match="Invalid ch"):
            detect_minimax_h3_vae_checkpoint(p_bad_ch)

    # 5l. _load_linear weight shape mismatch guard (defense-in-depth if file/stream mismatches header)
    orig_safe_open = safe_open

    class _TamperedSafeOpen:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self._inner = orig_safe_open(*args, **kwargs)

        def __enter__(self) -> _TamperedSafeOpen:
            self._sf = self._inner.__enter__()
            return self

        def __exit__(self, *args: Any) -> Any:
            return self._inner.__exit__(*args)

        def keys(self) -> Any:
            return self._sf.keys()

        def get_tensor(self, name: str) -> torch.Tensor:
            if name == "decoder.blocks.0.attn.to_qkv.weight":
                return torch.zeros((4, 4), dtype=torch.int8)
            return self._sf.get_tensor(name)

    import safetensors as st_mod

    orig_attr = st_mod.safe_open
    st_mod.safe_open = _TamperedSafeOpen  # type: ignore[assignment]
    try:
        with pytest.raises(ValueError, match="Weight shape mismatch"):
            QuantFuncMiniMaxH3VideoVAE.from_pretrained(base_ckpt, device="cpu")
    finally:
        st_mod.safe_open = orig_attr


# ── U04: Int8ConvRotLinear identity, out_dtype, _apply lock, torch._int_mm ───


def test_int8_linear_convrot_dtype_lock_and_int_mm(monkeypatch: pytest.MonkeyPatch) -> None:
    g = torch.Generator().manual_seed(11)
    in_f, out_f, gs = 256, 128, 256
    w_fp32 = torch.randn(out_f, in_f, generator=g, dtype=torch.float32) * 0.2
    b_fp32 = torch.randn(out_f, generator=g, dtype=torch.float32) * 0.05
    w_i8, ws = _quantize_linear_weight(w_fp32, convrot=True, group_size=gs)

    layer = quant_ops.Int8ConvRotLinear(
        in_f,
        out_f,
        convrot=True,
        convrot_groupsize=gs,
        weight=w_i8,
        weight_scale=ws,
        bias_tensor=b_fp32,
    )

    # 1. Pure CPU math identity with input_act=("rms_norm", "swiglu") + gated residual
    x = torch.randn(2, 5, in_f, generator=g, dtype=torch.float32)
    norm_w = torch.randn(in_f, generator=g, dtype=torch.float32)
    res = torch.randn(2, 5, out_f, generator=g, dtype=torch.float32)
    res_s = torch.randn(out_f, generator=g, dtype=torch.float32)

    y_ref = res + res_s * F.linear(F.rms_norm(x, (in_f,), weight=norm_w, eps=1e-5), w_fp32, b_fp32)
    y_q = layer(
        x,
        input_act="rms_norm",
        input_act_weight=norm_w,
        input_act_eps=1e-5,
        residual=res,
        residual_scale=res_s,
    )
    assert F.cosine_similarity(y_ref.flatten(), y_q.flatten(), dim=0).item() > 0.998

    x_swi = torch.randn(2, 4, 2 * in_f, generator=g, dtype=torch.float32)
    gate, up = x_swi.chunk(2, dim=-1)
    y_swi_ref = F.linear(F.silu(gate) * up, w_fp32, b_fp32)
    y_swi_q = layer(x_swi, input_act="swiglu")
    assert F.cosine_similarity(y_swi_ref.flatten(), y_swi_q.flatten(), dim=0).item() > 0.998

    # 2. _apply locks weight=int8 and weight_scale=float32 across .half()/.bfloat16()/.to()
    for transform in (
        lambda m: m.half(),
        lambda m: m.to(torch.float16),
        lambda m: m.bfloat16(),
        lambda m: m.to(dtype=torch.float32),
    ):
        transform(layer)
        assert layer.weight.dtype == torch.int8
        assert layer.weight_scale.dtype == torch.float32
    layer.half()
    assert layer.bias is not None and layer.bias.dtype == torch.float16
    layer.float()
    assert layer.bias is not None and layer.bias.dtype == torch.float32

    # 3. Mock comfy_kitchen.int8_linear: assert out_dtype == x.dtype (NEVER None!)
    ck_calls: list[dict[str, Any]] = []

    def _mock_ck_int8_linear(
        x_in: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        bias: torch.Tensor | None = None,
        out_dtype: torch.dtype | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        ck_calls.append(
            {
                "x_dtype": x_in.dtype,
                "w_dtype": weight.dtype,
                "ws_dtype": weight_scale.dtype,
                "out_dtype": out_dtype,
                **kwargs,
            }
        )
        assert out_dtype is not None and out_dtype == x_in.dtype
        assert weight.dtype == torch.int8
        assert weight_scale.dtype == torch.float32
        return torch.zeros((*x_in.shape[:-1], weight.shape[0]), dtype=out_dtype, device=x_in.device)

    fake_ck = SimpleNamespace(int8_linear=_mock_ck_int8_linear)
    monkeypatch.setattr(quant_ops, "_get_comfy_kitchen", lambda: fake_ck)
    monkeypatch.setattr(quant_ops, "_is_cuda_tensor", lambda t: True)

    for dt in (torch.float16, torch.bfloat16, torch.float32):
        out_ck = layer(torch.randn(1, 3, in_f, dtype=dt))
        assert out_ck.dtype == dt
    assert [c["out_dtype"] for c in ck_calls] == [torch.float16, torch.bfloat16, torch.float32]

    # 4. Path A: mock CUDA without comfy_kitchen -> torch._int_mm column-major + M<=16 pad-to-17 + N%8!=0 fallback
    monkeypatch.setattr(quant_ops, "_get_comfy_kitchen", lambda: None)
    int_mm_calls: list[dict[str, Any]] = []

    def _mock_int_mm(a_i8: torch.Tensor, b_i8: torch.Tensor) -> torch.Tensor:
        assert a_i8.dtype == torch.int8 and b_i8.dtype == torch.int8
        assert a_i8.shape[0] >= 17, f"Expected M padded to >=17, got {a_i8.shape[0]}"
        # Critical invariant: RHS b_i8 MUST be column-major view weight.t() with stride (1, K), NOT contiguous!
        assert b_i8.stride() == (1, a_i8.shape[1]), f"Expected column-major stride (1, K), got {b_i8.stride()}"
        assert not b_i8.is_contiguous(), "RHS must NOT be .t().contiguous()!"
        int_mm_calls.append({"a_shape": tuple(a_i8.shape), "b_shape": tuple(b_i8.shape), "b_stride": b_i8.stride()})
        return torch.matmul(a_i8.to(torch.int32), b_i8.to(torch.int32))

    monkeypatch.setattr(torch, "_int_mm", _mock_int_mm)

    for m_rows in (1, 16, 17):
        xm = torch.randn(m_rows, in_f, generator=g, dtype=torch.float32)
        ym = layer(xm)
        ym_ref = F.linear(xm, w_fp32, b_fp32)
        assert ym.shape == (m_rows, out_f)
        assert F.cosine_similarity(ym.flatten(), ym_ref.flatten(), dim=0).item() > 0.998
    assert [c["a_shape"][0] for c in int_mm_calls] == [17, 17, 17]

    # Multi-chunk FP32 dequantize branch (m > chunk_rows)
    monkeypatch.setattr(quant_ops, "_INT_MM_DEQUANT_CHUNK_BYTES", 2048)
    x_multi = torch.randn(24, in_f, generator=g, dtype=torch.float32)
    y_multi = layer(x_multi)
    y_multi_ref = F.linear(x_multi, w_fp32, b_fp32)
    assert y_multi.shape == (24, out_f)
    assert F.cosine_similarity(y_multi.flatten(), y_multi_ref.flatten(), dim=0).item() > 0.998

    # Unaligned N=10 skips torch._int_mm and uses Path B cleanly
    n_unaligned = 10
    w_un = torch.randn(n_unaligned, in_f, generator=g, dtype=torch.float32) * 0.2
    w_un_i8, ws_un = _quantize_linear_weight(w_un, convrot=True, group_size=gs)
    layer_un = quant_ops.Int8ConvRotLinear(
        in_f, n_unaligned, bias=False, convrot=True, convrot_groupsize=gs, weight=w_un_i8, weight_scale=ws_un
    )
    prev_calls = len(int_mm_calls)
    x_un = torch.randn(4, in_f, generator=g, dtype=torch.float32)
    y_un = layer_un(x_un)
    assert len(int_mm_calls) == prev_calls, "N=10 (non-multiple of 8) must NOT call torch._int_mm"
    assert F.cosine_similarity(y_un.flatten(), F.linear(x_un, w_un).flatten(), dim=0).item() > 0.998


# ── U05: Mixed F32 dense + I8 block alignment & CPU dtype guards ─────────────


def test_f32_dense_mixed_checkpoint_alignment(tmp_path: Path) -> None:
    assert resolve_vae_compute_dtype("auto", torch.device("cuda")) == torch.float16
    assert resolve_vae_compute_dtype("auto", torch.device("cpu")) == torch.float32
    # Standard diffusers idiom: allow loading fp16 weights on CPU so callers can `.to("cuda")`
    assert resolve_vae_compute_dtype("fp16", torch.device("cpu")) == torch.float16

    ckpt, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "vit3d_f32_dense_i8_blocks.safetensors",
        arch="vit3d",
        num_layers=2,
        quant="int8_convrot",
        dim=64,
        heads=1,
        dim_head=64,
        ffn_dim=128,
        convrot_groupsize=64,
        dense_dtype=torch.float32,
        has_encoder=True,
    )

    # Loading fp16 on CPU succeeds (ready for `.to("cuda")`), but executing while still on CPU rejects cleanly!
    vae_fp16_cpu = QuantFuncMiniMaxH3VideoVAE.from_pretrained(ckpt, device="cpu", torch_dtype=torch.float16)
    assert vae_fp16_cpu.dtype == torch.float16
    assert vae_fp16_cpu.decoder.x_embedder.weight.dtype == torch.float16
    assert vae_fp16_cpu.decoder.blocks[0].attn.to_qkv.weight.dtype == torch.int8
    assert vae_fp16_cpu.decoder.blocks[0].attn.to_qkv.weight_scale.dtype == torch.float32
    assert vae_fp16_cpu.latents_mean.dtype == torch.float32
    with pytest.raises(ValueError, match="float16"):
        vae_fp16_cpu.decode(torch.randn(1, 24, 1, 2, 2, dtype=torch.float16))
    with pytest.raises(ValueError, match="float16"):
        vae_fp16_cpu.decode_tiled(torch.randn(1, 24, 1, 2, 2, dtype=torch.float16))
    with pytest.raises(ValueError, match="float16"):
        vae_fp16_cpu.encode(torch.randn(1, 3, 1, 32, 32, dtype=torch.float16))

    # Load-time proj_out absmax > 60000 protection under from_pretrained(..., torch_dtype=torch.float16)
    from safetensors import safe_open

    hi_tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(ckpt), framework="pt", device="cpu") as sf:
        for k in sf.keys():
            t = sf.get_tensor(k)
            if k == "decoder.proj_out.weight":
                t = t.clone()
                t[0, 0] = 65000.0
            hi_tensors[k] = t
    hi_ckpt = tmp_path / "vit3d_proj_out_hi.safetensors"
    st_save_file(hi_tensors, str(hi_ckpt))
    vae_hi = QuantFuncMiniMaxH3VideoVAE.from_pretrained(hi_ckpt, device="cpu", torch_dtype=torch.float16)
    assert vae_hi.decoder._proj_out_keep_fp32 is True
    assert vae_hi.decoder.proj_out.weight.dtype == torch.float32
    assert torch.isfinite(vae_hi.decoder.proj_out.weight).all()

    # CPU auto -> fp32
    vae_f32 = QuantFuncMiniMaxH3VideoVAE.from_pretrained(ckpt, device="cpu", dtype="auto")
    assert vae_f32.dtype == torch.float32

    # Mixed F32 dense aligned uniformly to bfloat16 on CPU with INT8 & FP32 buffers locked
    vae_bf16 = QuantFuncMiniMaxH3VideoVAE.from_pretrained(ckpt, device="cpu", torch_dtype=torch.bfloat16)
    assert vae_bf16.dtype == torch.bfloat16
    assert vae_bf16.decoder.x_embedder.weight.dtype == torch.bfloat16
    assert vae_bf16.decoder.norm_out.weight.dtype == torch.bfloat16
    assert vae_bf16.decoder.proj_out.weight.dtype == torch.bfloat16
    assert vae_bf16.post_quant_conv is not None and vae_bf16.post_quant_conv.weight.dtype == torch.bfloat16
    assert vae_bf16.encoder is None and vae_bf16.quant_conv is None
    vae_bf16._ensure_encoder()
    assert vae_bf16.encoder is not None and vae_bf16.encoder.conv_in.weight.dtype == torch.bfloat16
    for blk in vae_bf16.decoder.blocks:
        assert blk.norm1.weight.dtype == torch.bfloat16
        assert blk.scale1.dtype == torch.bfloat16
        assert isinstance(blk.attn.to_qkv, quant_ops.Int8ConvRotLinear)
        assert blk.attn.to_qkv.weight.dtype == torch.int8
        assert blk.attn.to_qkv.weight_scale.dtype == torch.float32
        assert blk.attn.to_qkv.bias is not None and blk.attn.to_qkv.bias.dtype == torch.bfloat16
    assert vae_bf16.latents_mean.dtype == torch.float32 and vae_bf16.latents_mean.shape == (24,)
    assert vae_bf16.latents_std.dtype == torch.float32 and vae_bf16.latents_std.shape == (24,)

    out_bf16 = vae_bf16.decode(torch.randn(1, 24, 1, 2, 2, dtype=torch.bfloat16)).sample
    assert out_bf16.dtype == torch.bfloat16 and out_bf16.shape == (1, 3, 1, 32, 32)
    assert torch.isfinite(out_bf16).all()

    # proj_out absmax > 60000 protection under runtime .half()
    with torch.no_grad():
        vae_f32.decoder.proj_out.weight[0, 0] = 65000.0
    vae_f32.half()
    assert vae_f32.decoder._proj_out_keep_fp32 is True
    assert vae_f32.decoder.proj_out.weight.dtype == torch.float32
    assert torch.isfinite(vae_f32.decoder.proj_out.weight).all()


# ── U06: Sol 3D shifted-window geometry + global tokens + periodic 3D RoPE ───


def _analytical_sol_rope_row(
    t: int,
    y: int,
    x: int,
    *,
    t_global_offset: int,
    parity: int,
    time_block: int = 5,
    window: int = 16,
    time_shift: int = 2,
    space_shift: int = 8,
    rot_dim: int = 48,
    theta: float = 100.0,
) -> torch.Tensor:
    s = space_shift if parity else 0
    st = time_shift if parity else 0
    tm = (t + t_global_offset + st) % time_block
    ym = (y + s) % window
    xm = (x + s) % window
    coords = [
        ((tm + 0.5) / time_block) * 2.0 - 1.0,
        ((ym + 0.5) / window) * 2.0 - 1.0,
        ((xm + 0.5) / window) * 2.0 - 1.0,
    ]
    freq_dim = rot_dim // 6
    mats: list[list[list[float]]] = []
    for axis in range(3):
        for f in range(freq_dim):
            inv_f = 1.0 / (theta ** (f / float(freq_dim)))
            ang = 2.0 * math.pi * coords[axis] * inv_f
            c, sn = math.cos(ang), math.sin(ang)
            mats.append([[c, -sn], [sn, c]])
    return torch.tensor(mats, dtype=torch.float32)  # [24, 2, 2]


def test_sol_window_geometry_and_rope() -> None:
    for t_len in (1, 2, 5, 7, 12):
        for h_len, w_len in ((1, 1), (17, 19), (32, 48)):
            for t_off in (0, 5, 10):
                plan = quant_ops.build_shifted_window_3d_plan(
                    t_len, h_len, w_len, t_global_offset=t_off
                )
                pixels = t_len * h_len * w_len
                nb = (t_len + 4) // 5
                assert plan.pixels == pixels
                assert plan.num_blocks == nb
                assert plan.globals == nb * 5
                assert plan.rows == pixels + nb * 5

                # 1. Every pixel covered strictly once in both parities
                for parity in (0, 1):
                    seen_q: list[int] = []
                    for bk in plan.local_buckets[parity]:
                        assert len(bk.q_rows) == bk.sequences * bk.query_length
                        assert len(bk.k_rows) == bk.sequences * bk.key_length
                        seen_q.extend(bk.q_rows)
                    assert len(seen_q) == pixels
                    assert set(seen_q) == set(range(pixels))

                # 2. parity=1 cross-block windows include 10 global keys when T >= 6
                if t_len >= 6:
                    max_extra_p1 = max(bk.key_length - bk.query_length for bk in plan.local_buckets[1])
                    max_extra_p0 = max(bk.key_length - bk.query_length for bk in plan.local_buckets[0])
                    assert max_extra_p1 == 10
                    assert max_extra_p0 == 5

                # 3. Global buckets cover every global token strictly once
                seen_g: list[int] = []
                for gbk in plan.global_buckets:
                    assert gbk.query_length == 5
                    seen_g.extend(gbk.q_rows)
                assert sorted(seen_g) == list(range(pixels, plan.rows))

    # 4. Periodic 3D RoPE exact match + global identity rows
    t_len, h_len, w_len = 7, 17, 19
    pixels = t_len * h_len * w_len
    num_globals = 10
    eye2 = torch.eye(2, dtype=torch.float32).view(1, 1, 2, 2)
    for t_off in (0, 5, 10):
        for parity in (0, 1):
            table = quant_ops.build_periodic_3d_rope_for_grid(
                t_len,
                h_len,
                w_len,
                time_block=5,
                window_h=16,
                window_w=16,
                time_shift=2,
                space_shift=8,
                rot_dim=48,
                theta=100.0,
                parity=parity,
                t_global_offset=t_off,
                num_globals=num_globals,
                device="cpu",
                dtype=torch.float32,
            )
            assert table.shape == (1, pixels + num_globals, 1, 24, 2, 2)
            # Global rows MUST be exact identity matrices
            glob_part = table[0, pixels:, 0]
            assert torch.allclose(glob_part, eye2.expand_as(glob_part), atol=0.0)
            # Spot-check pixel rows across boundaries against analytical formula
            for t, y, x in ((0, 0, 0), (2, 8, 8), (4, 15, 15), (5, 16, 18), (6, 9, 17)):
                idx = (t * h_len + y) * w_len + x
                expected = _analytical_sol_rope_row(t, y, x, t_global_offset=t_off, parity=parity)
                err = (table[0, idx, 0] - expected).abs().max().item()
                assert err < 1e-6, f"RoPE mismatch at ({t},{y},{x}), parity={parity}, off={t_off}: {err}"

    # 5. fused_rms_rope_split_half leaves global rows rotated by identity and trailing dims unrotated
    q_in = torch.randn(1, pixels + num_globals, 2, 64)
    k_in = torch.randn(1, pixels + num_globals, 2, 64)
    q_ref_norm = F.rms_norm(q_in, (64,), weight=torch.ones(64), eps=1e-5)
    q_out, k_out = quant_ops.fused_rms_rope_split_half_(
        q_in.clone(), k_in.clone(), table, torch.ones(64), epsilon=1e-5, rot_dim=48
    )
    assert torch.allclose(q_out[:, pixels:, :, :], q_ref_norm[:, pixels:, :, :], atol=1e-6)
    assert torch.allclose(q_out[..., 48:], q_ref_norm[..., 48:], atol=1e-6)
    assert torch.isfinite(k_out).all()


# ── U07: Frame count law T_lat in (1,2,5,7,12,32,37), T=1 pt==3, non-finite ──


def test_frame_count_t1_and_nonfinite_reject(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pt_vals = (0.1, 0.2, 0.3, 0.77)
    sol_ckpt, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "sol_frames.safetensors",
        arch="sol",
        num_layers=1,
        quant="int8_convrot",
        dim=64,
        heads=1,
        dim_head=64,
        ffn_dim=128,
        convrot_groupsize=64,
        has_encoder=True,
        proj_out_scale=0.0,  # zero weight -> output equals proj_out bias!
        proj_out_bias_per_pt=pt_vals,
    )
    vit_ckpt, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "vit3d_frames.safetensors",
        arch="vit3d",
        num_layers=1,
        quant="int8_convrot",
        dim=64,
        heads=1,
        dim_head=64,
        ffn_dim=128,
        convrot_groupsize=64,
        has_encoder=False,
        proj_out_scale=0.0,
        proj_out_bias_per_pt=pt_vals,
    )
    sol_vae = QuantFuncMiniMaxH3VideoVAE.from_pretrained(sol_ckpt, device="cpu", tiling=False)
    vit_vae = QuantFuncMiniMaxH3VideoVAE.from_pretrained(vit_ckpt, device="cpu", tiling=False)

    expected_map = {1: 1, 2: 5, 5: 17, 7: 22, 12: 39, 32: 107, 37: 124}
    for t_lat, exp_f in expected_map.items():
        assert exp_f == 4 * t_lat - 3 * ((t_lat + 4) // 5)
        assert sol_vae.decode_output_shape((1, 24, t_lat, 1, 1)) == (1, 3, exp_f, 16, 16)
        assert vit_vae.decode_output_shape((1, 24, t_lat, 1, 1)) == (1, 3, exp_f, 16, 16)

        z = torch.randn(1, 24, t_lat, 1, 1)
        out_sol = sol_vae.decode(z).sample
        out_vit = vit_vae.decode(z).sample
        assert out_sol.shape == (1, 3, exp_f, 16, 16)
        assert out_vit.shape == (1, 3, exp_f, 16, 16)
        if t_lat == 1:
            # Verify T=1 retains strictly pt==3 (0.77), NOT pt==0 (0.1)
            assert torch.allclose(out_sol, torch.full_like(out_sol, 0.77), atol=1e-5)
            assert torch.allclose(out_vit, torch.full_like(out_vit, 0.77), atol=1e-5)

    # Verify T == 1 still-image decode repeats to full time_block=5 for BOTH lightweight & standard video VAEs
    # in BOTH decode() AND decode_tiled(), matching manual 5-latent repeat + first-valid-frame slice!
    sol_real_ckpt, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "sol_t1_rep.safetensors",
        arch="sol",
        num_layers=2,
        dim=64,
        heads=1,
        dim_head=64,
        ffn_dim=128,
        convrot_groupsize=64,
        has_encoder=False,
        seed=71,
    )
    vit_real_ckpt, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "vit_t1_rep.safetensors",
        arch="vit3d",
        num_layers=2,
        dim=64,
        heads=1,
        dim_head=64,
        ffn_dim=128,
        convrot_groupsize=64,
        has_encoder=False,
        seed=71,
    )
    sol_r = QuantFuncMiniMaxH3VideoVAE.from_pretrained(sol_real_ckpt, device="cpu", tiling=False)
    vit_r = QuantFuncMiniMaxH3VideoVAE.from_pretrained(vit_real_ckpt, device="cpu", tiling=False)

    z1 = torch.randn(1, 24, 1, 2, 2, generator=torch.Generator().manual_seed(77))
    z5 = z1.repeat(1, 1, 5, 1, 1)

    sol_seen_t: list[int] = []
    orig_fwd_sol = sol_r.decoder.forward_sol

    def _spy_fwd_sol(z_sub: torch.Tensor, **kw: Any) -> torch.Tensor:
        sol_seen_t.append(int(z_sub.shape[2]))
        return orig_fwd_sol(z_sub, **kw)

    vit_seen_t: list[int] = []
    orig_fwd_vit = vit_r.decoder.forward_vit3d

    def _spy_fwd_vit(z_clip: torch.Tensor, **kw: Any) -> torch.Tensor:
        vit_seen_t.append(int(z_clip.shape[2]))
        return orig_fwd_vit(z_clip, **kw)

    monkeypatch.setattr(sol_r.decoder, "forward_sol", _spy_fwd_sol)
    monkeypatch.setattr(vit_r.decoder, "forward_vit3d", _spy_fwd_vit)

    sol_t1 = sol_r.decode(z1).sample
    sol_t1_tiled = sol_r.decode_tiled(z1, tile_x=2, tile_y=2, overlap=0).sample
    sol_t5_first = sol_r.decode(z5).sample[:, :, :1, :, :]
    assert sol_seen_t[:2] == [5, 5], f"Expected Sol T==1 to repeat to 5, saw {sol_seen_t}"
    assert sol_t1.shape == (1, 3, 1, 32, 32)
    assert torch.allclose(sol_t1, sol_t5_first, atol=1e-5)
    assert torch.allclose(sol_t1_tiled, sol_t5_first, atol=1e-5)

    vit_t1 = vit_r.decode(z1).sample
    vit_t1_tiled = vit_r.decode_tiled(z1, tile_x=2, tile_y=2, overlap=0).sample
    vit_t5_raw = vit_r._decode_vit3d_direct(z5)[:, :, 3:4, :, :]
    assert vit_seen_t[:2] == [5, 5], f"Expected 36L T==1 to repeat to 5, saw {vit_seen_t}"
    assert vit_t1.shape == (1, 3, 1, 32, 32)
    assert torch.allclose(vit_t1, vit_t5_raw, atol=1e-5)
    assert torch.allclose(vit_t1_tiled, vit_t5_raw, atol=1e-5)

    # Non-finite input rejection (never silent nan_to_num!)
    for bad_scalar in (float("nan"), float("inf"), float("-inf")):
        z_bad = torch.zeros(1, 24, 1, 1, 1)
        z_bad[0, 0, 0, 0, 0] = bad_scalar
        with pytest.raises(ValueError, match="non-finite"):
            sol_vae.decode(z_bad)
        with pytest.raises(ValueError, match="non-finite"):
            sol_vae.decode_tiled(z_bad)
        with pytest.raises(ValueError, match="non-finite"):
            sol_vae.decode_normalized_latents_to_pixels(z_bad)

        x_bad = torch.zeros(1, 3, 1, 16, 16)
        x_bad[0, 0, 0, 0, 0] = bad_scalar
        with pytest.raises(ValueError, match="non-finite"):
            sol_vae.encode(x_bad)
        with pytest.raises(ValueError, match="non-finite"):
            sol_vae.encode_pixels_to_normalized_latents(x_bad)


# ── U08: EncoderFCN3D parity (T=1 & T>=5), non-mult-16 reject, decoder-only ──


def test_encoder_parity_t1_t5_and_non_mult16_reject(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. CausalConv3d T=1 exact equivalence to explicit front zero padding
    conv = CausalConv3d(4, 6, kernel_size=3, stride=(2, 1, 1), padding=(1, 1, 1))
    x1 = torch.randn(1, 4, 1, 4, 4, generator=torch.Generator().manual_seed(5))
    y_fast = conv(x1)
    x1_ref = F.pad(F.pad(x1, (1, 1, 1, 1, 0, 0), mode="reflect"), (0, 0, 0, 0, 2, 0), mode="constant")
    y_ref = F.conv3d(x1_ref, conv.weight, conv.bias, stride=(2, 1, 1))
    assert torch.allclose(y_fast, y_ref, atol=1e-6)

    # 1b. Mock CUDA FP16 comfy_kitchen.group_norm_silu_pad3d reflect-pad guard on 1x1 vs 4x4
    kitchen_calls: list[tuple[int, int]] = []

    def _mock_gn_silu_pad3d(
        x_in: torch.Tensor,
        w: torch.Tensor | None,
        b: torch.Tensor | None,
        num_groups: int,
        eps: float,
        pad5: tuple[int, int, int, int, int],
        silu: bool = True,
    ) -> torch.Tensor:
        pl, pr, pt_s, pb, front = pad5
        kitchen_calls.append((x_in.shape[-2], x_in.shape[-1]))
        # Mimic real comfy_kitchen eager fallback: reflect pad crashes if H<=max(pt,pb) or W<=max(pl,pr)!
        if silu and w is not None:
            x_in = F.silu(x_in)
        if any((pl, pr, pt_s, pb)):
            x_in = F.pad(x_in, (pl, pr, pt_s, pb, 0, 0), mode="reflect")
        if front:
            x_in = F.pad(x_in, (0, 0, 0, 0, front, 0), mode="constant")
        return x_in

    fake_ck_conv = SimpleNamespace(group_norm_silu_pad3d=_mock_gn_silu_pad3d)
    monkeypatch.setattr(quant_ops, "_get_comfy_kitchen", lambda: fake_ck_conv)
    monkeypatch.setattr(quant_ops, "_is_cuda_tensor", lambda t: True)
    conv8 = CausalConv3d(8, 8, kernel_size=3, stride=1, padding=1).bfloat16()
    # 1x1 spatial MUST bypass kitchen reflect-pad kernel and fall back to replicate cleanly (zero crash!)
    out_1x1 = conv8(torch.randn(1, 8, 1, 1, 1, dtype=torch.bfloat16))
    assert out_1x1.shape == (1, 8, 1, 1, 1) and torch.isfinite(out_1x1).all()
    assert kitchen_calls == []
    # 4x4 spatial safely takes kitchen fused pad path
    out_4x4 = conv8(torch.randn(1, 8, 1, 4, 4, dtype=torch.bfloat16))
    assert out_4x4.shape == (1, 8, 1, 4, 4)
    assert kitchen_calls == [(4, 4)]
    monkeypatch.undo()

    # 2. Full VAE encode() on T=1 (4D & 5D), T=5, T=17, T=22, edge H=16,W=16, and _tiled_encode
    ckpt, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "enc_test.safetensors",
        arch="sol",
        num_layers=1,
        dim=64,
        heads=1,
        dim_head=64,
        ffn_dim=128,
        convrot_groupsize=64,
        has_encoder=True,
    )
    vae = QuantFuncMiniMaxH3VideoVAE.from_pretrained(ckpt, device="cpu", tiling=False)
    assert vae.encoder is None and vae.quant_conv is None

    x_4d = torch.randn(1, 3, 32, 32)
    post_4d = vae.encode(x_4d).latent_dist
    assert vae.encoder is not None and vae.quant_conv is not None
    post_5d = vae.encode(x_4d.unsqueeze(2)).latent_dist
    assert post_4d.mode().shape == (1, 24, 1, 2, 2)
    assert torch.allclose(post_4d.mode(), post_5d.mode(), atol=1e-6)

    # Edge-case 16x16 single-latent spatial encoding
    post_16 = vae.encode(torch.randn(1, 3, 1, 16, 16)).latent_dist
    assert post_16.mode().shape == (1, 24, 1, 1, 1)

    # Exercise _tiled_encode on 64x64 with tile_size=32, tile_overlap_min=16 (and overlap=0)
    vae_tiled_enc = QuantFuncMiniMaxH3VideoVAE.from_pretrained(
        ckpt, device="cpu", tiling=True, tile_size=32, tile_overlap_min=16
    )
    x_64 = torch.randn(1, 3, 1, 64, 64, generator=torch.Generator().manual_seed(88))
    post_tiled = vae_tiled_enc.encode(x_64).latent_dist.mode()
    assert post_tiled.shape == (1, 24, 1, 4, 4) and torch.isfinite(post_tiled).all()
    vae_tiled_enc.tile_overlap_min = 0
    post_tiled_ov0 = vae_tiled_enc.encode(x_64).latent_dist.mode()
    assert post_tiled_ov0.shape == (1, 24, 1, 4, 4) and torch.isfinite(post_tiled_ov0).all()

    # Raw EncoderFCN3D clip_length=17 outputs 5 temporal tokens; encode() with token_drop=3 yields 2
    x_17 = torch.randn(1, 3, 17, 32, 32)
    raw_enc_17 = vae.encoder(x_17)
    assert raw_enc_17.shape == (1, 48, 5, 2, 2)
    assert vae.encode(torch.randn(1, 3, 5, 32, 32)).latent_dist.mode().shape == (1, 24, 2, 2, 2)
    assert vae.encode(x_17).latent_dist.mode().shape == (1, 24, 2, 2, 2)
    assert vae.encode(torch.randn(1, 3, 22, 32, 32)).latent_dist.mode().shape == (1, 24, 7, 2, 2)

    # 3. Non-multiple of 16 spatial dimensions rejected
    for bad_hw in ((18, 32), (32, 30), (8, 8), (15, 16)):
        with pytest.raises(ValueError, match="multiples of spatial_compression_ratio"):
            vae.encode(torch.randn(1, 3, 1, bad_hw[0], bad_hw[1]))

    # 4. Decoder-only Sol checkpoint rejects encode() with RuntimeError
    dec_only_ckpt, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "dec_only.safetensors",
        arch="sol",
        num_layers=1,
        dim=64,
        heads=1,
        dim_head=64,
        ffn_dim=128,
        convrot_groupsize=64,
        has_encoder=False,
    )
    dec_only_vae = QuantFuncMiniMaxH3VideoVAE.from_pretrained(dec_only_ckpt, device="cpu")
    with pytest.raises(RuntimeError, match="decoder-only"):
        dec_only_vae.encode(torch.randn(1, 3, 1, 32, 32))


# ── U09: Monotonic OOM backoff, post-except release, non-OOM rethrow, FFN chunk ─


def test_sol_oom_monotonic_and_ffn_chunk_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Strict monotonicity of next_oom_temporal_chunk for all c in {15,10,6,5,4,3,2}
    for c in (15, 10, 6, 5, 4, 3, 2):
        cur: int | None = c
        seen: list[int] = []
        while cur is not None:
            seen.append(cur)
            nxt = quant_ops.next_oom_temporal_chunk(cur, time_block=5)
            if nxt is not None:
                assert nxt < cur, f"Non-monotonic temporal backoff: {cur} -> {nxt}"
            cur = nxt
        assert seen[-1] == 1

    # 2. Strict monotonicity of next_oom_spatial_tile down to (1, 1) -> None
    tile: tuple[int, int] | None = (8, 5)
    area_prev = 100
    while tile is not None:
        assert tile[0] * tile[1] < area_prev
        area_prev = tile[0] * tile[1]
        tile = quant_ops.next_oom_spatial_tile(tile[0], tile[1])
    assert area_prev == 1

    # 3. Full Sol OOM backoff state transitions + post-except release verification
    ckpt, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "sol_oom.safetensors",
        arch="sol",
        num_layers=1,
        dim=64,
        heads=1,
        dim_head=64,
        ffn_dim=128,
        convrot_groupsize=64,
        has_encoder=False,
    )
    vae = QuantFuncMiniMaxH3VideoVAE.from_pretrained(ckpt, device="cpu")

    # 3a. FFN row-chunk parity (chunk_rows=4 vs full rows)
    z_ffn = torch.randn(1, 24, 2, 2, 2, generator=torch.Generator().manual_seed(3))
    vae._ffn_chunk_rows_override = None
    out_full = vae.decode(z_ffn).sample
    vae._ffn_chunk_rows_override = 4
    out_chunked = vae.decode(z_ffn).sample
    vae._ffn_chunk_rows_override = None
    assert (out_full - out_chunked).abs().max().item() < 1e-5

    # 3b. Spy release_device_memory to assert sys.exc_info() == (None, None, None) (outside except!)
    exc_info_during_release: list[Any] = []
    real_release = quant_ops.release_device_memory

    def _spy_release(device: torch.device | None = None) -> None:
        exc_info_during_release.append(sys.exc_info())
        real_release(device)

    monkeypatch.setattr(quant_ops, "release_device_memory", _spy_release)

    # Simulate OOM until spatial tiling (1, 1, 2, 2)
    calls_seen: list[tuple[int, int, int, int]] = []
    real_subclip = vae._decode_sol_subclip

    def _flaky_subclip(
        z_sub: torch.Tensor,
        *,
        t_global_offset: int,
        budget_bytes: int,
        emit_t_len: int | None = None,
    ) -> torch.Tensor:
        sig = (z_sub.shape[0], z_sub.shape[2], z_sub.shape[3], z_sub.shape[4])
        calls_seen.append(sig)
        # Fail while B>1 or T>1 or H>2 or W>2 -> forces B=2->1, T=7->5->1, spatial->(2,2)
        if sig[0] > 1 or sig[1] > 1 or sig[2] > 2 or sig[3] > 2:
            raise RuntimeError("CUDA out of memory. Tried to allocate 256 MiB")
        return real_subclip(
            z_sub,
            t_global_offset=t_global_offset,
            budget_bytes=budget_bytes,
            emit_t_len=emit_t_len,
        )

    monkeypatch.setattr(vae, "_decode_sol_subclip", _flaky_subclip)
    z_oom = torch.randn(2, 24, 7, 4, 4)
    out_oom = vae.decode(z_oom).sample
    assert out_oom.shape == (2, 3, 22, 64, 64)
    assert torch.isfinite(out_oom).all()
    assert len(exc_info_during_release) >= 4
    assert all(ei == (None, None, None) for ei in exc_info_during_release)
    # Confirm we visited B=2, then B=1, T=7->5->1, then spatial tile (2,2)
    assert (2, 7, 4, 4) in calls_seen
    assert (1, 7, 4, 4) in calls_seen
    assert (1, 5, 4, 4) in calls_seen
    assert (1, 1, 4, 4) in calls_seen
    assert (1, 1, 2, 2) in calls_seen

    # 3c. Terminal OOM at (1, 1) re-raises OOM (must terminate!)
    def _always_oom(*args: Any, **kwargs: Any) -> torch.Tensor:
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(vae, "_decode_sol_subclip", _always_oom)
    with pytest.raises(RuntimeError, match="out of memory"):
        vae.decode(torch.randn(1, 24, 2, 2, 2))

    # 3d. Non-OOM RuntimeError propagates immediately without calling release_device_memory
    exc_info_during_release.clear()

    def _non_oom(*args: Any, **kwargs: Any) -> torch.Tensor:
        raise RuntimeError("boom: logic error")

    monkeypatch.setattr(vae, "_decode_sol_subclip", _non_oom)
    with pytest.raises(RuntimeError, match="boom: logic error"):
        vae.decode(torch.randn(1, 24, 2, 2, 2))
    assert exc_info_during_release == []


# ── U10: Standard video VAE 2D+T batch decode (t_batch > 1) parity, OOM backoff & overlap=0 ─


def test_36l_2d_t_batch_and_oom(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ckpt_36l, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "vit3d_batch.safetensors",
        arch="vit3d",
        num_layers=1,
        dim=64,
        heads=1,
        dim_head=64,
        ffn_dim=128,
        convrot_groupsize=64,
        has_encoder=False,
    )
    vae = QuantFuncMiniMaxH3VideoVAE.from_pretrained(
        ckpt_36l, device="cpu", tiling=True, tile_size=32, tile_overlap_min=16
    )

    # T_lat=12 -> 2 temporal clips of 7 tokens each; H=4, W=4 (64x64px) -> 3x3 tiles of 32x32px
    z = torch.randn(1, 24, 12, 4, 4, generator=torch.Generator().manual_seed(21))

    vae._t_batch_override = 1
    vae._tile_batch_override = 1
    out_serial = vae.decode(z).sample

    vae._t_batch_override = 2
    vae._tile_batch_override = 9
    out_batched = vae.decode(z).sample
    assert out_serial.shape == (1, 3, 39, 64, 64)
    assert (out_serial - out_batched).abs().max().item() < 1e-5

    # Simulate OOM on first 2 batches -> drops t_batch=2->1, then tile_batch=8->4 and succeeds
    seen_batches: list[int] = []
    real_direct = vae._decode_vit3d_direct

    def _flaky_direct(z_clip: torch.Tensor) -> torch.Tensor:
        seen_batches.append(z_clip.shape[0])
        if z_clip.shape[0] > 4:
            raise RuntimeError("CUDA out of memory")
        return real_direct(z_clip)

    monkeypatch.setattr(vae, "_decode_vit3d_direct", _flaky_direct)
    vae._t_batch_override = 2
    vae._tile_batch_override = 8
    out_oom = vae.decode(z).sample
    assert (out_serial - out_oom).abs().max().item() < 1e-5
    assert 8 in seen_batches and 4 in seen_batches

    # Zero-overlap decode_tiled (overlap == 0) on BOTH standard and lightweight video VAEs (no [:-0] empty slice!)
    monkeypatch.setattr(vae, "_decode_vit3d_direct", real_direct)
    vae._t_batch_override = None
    vae._tile_batch_override = None
    out_zero_ov_36l = vae.decode_tiled(z[:, :, :2, :, :], tile_x=2, tile_y=2, overlap=0).sample
    assert out_zero_ov_36l.shape == (1, 3, 5, 64, 64)
    assert torch.isfinite(out_zero_ov_36l).all()

    sol_ckpt, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "sol_zero_ov.safetensors",
        arch="sol",
        num_layers=1,
        dim=64,
        heads=1,
        dim_head=64,
        ffn_dim=128,
        convrot_groupsize=64,
        has_encoder=False,
    )
    sol_vae = QuantFuncMiniMaxH3VideoVAE.from_pretrained(sol_ckpt, device="cpu")
    out_zero_ov_sol = sol_vae.decode_tiled(z[:, :, :2, :, :], tile_x=2, tile_y=2, overlap=0).sample
    assert out_zero_ov_sol.shape == (1, 3, 5, 64, 64)
    assert torch.isfinite(out_zero_ov_sol).all()

    # Sol decode_tiled with tile_t=2 multi-temporal chunks
    out_sol_tile_t = sol_vae.decode_tiled(z[:, :, :7, :2, :2], tile_x=2, tile_y=2, overlap=0, tile_t=5).sample
    assert out_sol_tile_t.shape == (1, 3, 22, 32, 32)
    assert torch.isfinite(out_sol_tile_t).all()

    # decode_tiled strict shape validation (B=0, T=0, H=0, W=0, wrong C=16, 4D)
    for bad_z in (
        torch.zeros(0, 24, 1, 2, 2),
        torch.zeros(1, 24, 0, 2, 2),
        torch.zeros(1, 24, 1, 0, 2),
        torch.zeros(1, 24, 1, 2, 0),
        torch.zeros(1, 16, 1, 2, 2),
        torch.zeros(1, 24, 2, 2),
    ):
        with pytest.raises(ValueError):
            sol_vae.decode_tiled(bad_z)
        with pytest.raises(ValueError):
            vae.decode_tiled(bad_z)


def test_thread_safe_caches_and_canonical_device_key() -> None:
    assert quant_ops._canonical_device_key(torch.device("cpu")) == ("cpu", None)
    assert quant_ops._canonical_device_key(torch.device("cuda:0")) == ("cuda", 0)
    assert quant_ops._canonical_device_key(torch.device("cuda:1")) == ("cuda", 1)

    def _worker(idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        gs = 4 if (idx % 2) == 0 else 16
        dt = torch.float32 if (idx % 3) == 0 else torch.bfloat16
        mat = quant_ops.regular_orthogonal_matrix(gs, device="cpu", dtype=dt)
        lut = quant_ops.build_periodic_3d_rope_table(5, 4 + (idx % 3), 4, 48, 100.0, device="cpu", dtype=dt)
        return mat, lut

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_worker, range(40)))
    assert len(results) == 40
    for mat, lut in results:
        assert torch.isfinite(mat).all() and torch.isfinite(lut).all()


# ── U12: Diffusers normalization contract, convenience APIs, .device/.dtype ──


def test_diffusers_contract_and_properties(tmp_path: Path) -> None:
    ckpt, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "contract_vae.safetensors",
        arch="sol",
        num_layers=1,
        dim=64,
        heads=1,
        dim_head=64,
        ffn_dim=128,
        convrot_groupsize=64,
        has_encoder=True,
    )
    vae = QuantFuncMiniMaxH3VideoVAE.from_pretrained(ckpt, device="cpu")

    # Config & property contract
    assert vae.pixel_norm_type == "imagenet"
    assert vae.config.pixel_norm_type == "imagenet"
    assert vae.config.latent_channels == 24
    assert vae.config.clip_length == 17
    assert len(vae.config.latents_mean) == 24
    assert len(vae.config.latents_std) == 24
    assert vae.spatial_compression_ratio == 16
    assert vae.tokens_chunk_size == 5
    assert vae.device == torch.device("cpu")
    assert vae.dtype == torch.float32
    assert vae.latents_mean.shape == (24,) and vae.latents_mean.dtype == torch.float32
    assert vae.latents_std.shape == (24,) and vae.latents_std.dtype == torch.float32

    # decode(z_denorm) stays in ImageNet space; decode_normalized_latents_to_pixels applies both transforms once
    z_norm = torch.randn(1, 24, 1, 2, 2, generator=torch.Generator().manual_seed(31))
    z_denorm = vae.denormalize_latents(z_norm)
    dec_out = vae.decode(z_denorm, return_dict=True)
    assert isinstance(dec_out, DecoderOutput)
    raw_sample = dec_out.sample
    assert torch.allclose(vae.decode(z_denorm, return_dict=False)[0], raw_sample, atol=1e-6)

    im_mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1, 1)
    im_std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1, 1)
    expected_pixels = (raw_sample.float() * im_std + im_mean).clamp(0.0, 1.0)
    standalone_pixels = vae.decode_normalized_latents_to_pixels(z_norm, clamp=True)
    assert (expected_pixels - standalone_pixels).abs().max().item() < 1e-6

    # encode(x_imagenet) returns unnormalized moments; encode_pixels_to_normalized_latents normalizes both ends
    pixels_0_1 = torch.rand(1, 3, 1, 32, 32, generator=torch.Generator().manual_seed(33))
    x_im = vae.normalize_pixels(pixels_0_1)
    enc_out = vae.encode(x_im, return_dict=True)
    assert isinstance(enc_out, AutoencoderKLOutput)
    raw_lat = enc_out.latent_dist.mode()
    assert torch.allclose(vae.encode(x_im, return_dict=False)[0].mode(), raw_lat, atol=1e-6)
    norm_lat_manual = vae.normalize_latents(raw_lat)
    norm_lat_helper = vae.encode_pixels_to_normalized_latents(pixels_0_1)
    assert (norm_lat_manual - norm_lat_helper).abs().max().item() < 1e-6

    # .device & .dtype work in clean pure-PyTorch subprocess with diffusers blocked
    probe = f"""
import sys
sys.modules["diffusers"] = None
import torch
from quantfunc.models.minimax_h3_vae import QuantFuncMiniMaxH3VideoVAE
vae = QuantFuncMiniMaxH3VideoVAE.from_pretrained({str(ckpt)!r}, device="cpu")
assert vae.device == torch.device("cpu")
assert vae.dtype == torch.float32
assert sys.modules["diffusers"] is None
vae.bfloat16()
assert vae.dtype == torch.bfloat16
assert vae.latents_mean.dtype == torch.float32
assert vae.latents_std.dtype == torch.float32
"""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = str(REPO_ROOT) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    proc = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


# ── Mutation Arms M1–M7 (REAL production-code mutations; every rule MUST turn RED!) ─


def test_m1_metadata_trap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ckpt, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "m1_sol.safetensors",
        arch="sol",
        num_layers=4,
        metadata_num_layers=36,
        dim=64,
        heads=1,
        dim_head=64,
        ffn_dim=128,
        convrot_groupsize=64,
        has_encoder=False,
    )

    def _assert_u01_rule() -> None:
        info = minimax_h3_vae.detect_minimax_h3_vae_checkpoint(ckpt)
        assert info.num_layers == 4

    # Clean production detector passes
    _assert_u01_rule()

    # Real production mutation: detector trusts metadata num_layers=36 -> U01 assertion turns RED!
    real_detect = minimax_h3_vae.detect_minimax_h3_vae_checkpoint

    def _mutated_detect(path: str | os.PathLike[str]) -> Any:
        from dataclasses import replace

        info = real_detect(path)
        hdr = checkpoint.sniff_safetensors_header(path)
        meta_layers = json.loads(hdr["__metadata__"]["minimax_h3_video_vae"])["source_config"][
            "vit_decoder_kwargs"
        ]["num_layers"]
        return replace(info, num_layers=meta_layers)

    monkeypatch.setattr(minimax_h3_vae, "detect_minimax_h3_vae_checkpoint", _mutated_detect)
    with pytest.raises(AssertionError):
        _assert_u01_rule()


def test_m2_sol_parity_and_global_rope(monkeypatch: pytest.MonkeyPatch) -> None:
    def _assert_parity1_cross_block() -> None:
        plan = quant_ops.build_shifted_window_3d_plan(7, 16, 16)
        assert max(bk.key_length - bk.query_length for bk in plan.local_buckets[1]) == 10

    _assert_parity1_cross_block()

    # Real production mutation: drop parity=1 time/space shifts -> U06 assertion turns RED!
    real_plan = quant_ops.build_shifted_window_3d_plan
    monkeypatch.setattr(
        quant_ops,
        "build_shifted_window_3d_plan",
        lambda *a, **kw: real_plan(*a, **{**kw, "time_shift": 0, "space_shift": 0}),
    )
    with pytest.raises(AssertionError):
        _assert_parity1_cross_block()
    monkeypatch.undo()

    # Real production mutation: corrupt global rows' identity RoPE -> U06 assertion turns RED!
    eye2 = torch.eye(2).view(1, 1, 2, 2)

    def _assert_global_rope_identity() -> None:
        table = quant_ops.build_periodic_3d_rope_for_grid(
            2, 2, 2, time_block=5, window_h=16, window_w=16, time_shift=2, space_shift=8,
            rot_dim=48, theta=100.0, parity=0, num_globals=5,
        )
        assert torch.allclose(table[0, 8:, 0], eye2.expand_as(table[0, 8:, 0]), atol=1e-4)

    _assert_global_rope_identity()
    real_rope = quant_ops.build_periodic_3d_rope_for_grid

    def _mutated_rope(*a: Any, **kw: Any) -> torch.Tensor:
        tbl = real_rope(*a, **kw).clone()
        tbl[0, 8:, 0] = tbl[0, 0:1, 0]
        return tbl

    monkeypatch.setattr(quant_ops, "build_periodic_3d_rope_for_grid", _mutated_rope)
    with pytest.raises(AssertionError):
        _assert_global_rope_identity()


def test_m3_frame_drop_and_zero_overlap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ckpt, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "m3_sol.safetensors",
        arch="sol",
        num_layers=1,
        dim=64,
        heads=1,
        dim_head=64,
        ffn_dim=128,
        convrot_groupsize=64,
        has_encoder=False,
    )
    vae = QuantFuncMiniMaxH3VideoVAE.from_pretrained(ckpt, device="cpu")
    z_t1 = torch.randn(1, 24, 1, 2, 2)

    # 1. Real production mutation on decoder.token_drop (3 -> 0) breaks T=1 -> 1 frame invariant
    assert vae.decode(z_t1).sample.shape[2] == 1
    monkeypatch.setattr(vae.decoder, "token_drop", 0)
    with pytest.raises(AssertionError):
        assert vae.decode(z_t1).sample.shape[2] == 1
    monkeypatch.undo()

    # 2. Real production mutation removing `if ov_right > 0:` guard inside _stitch_2d_tiles -> RED!
    z_ov0 = torch.randn(1, 24, 1, 2, 4)
    assert vae.decode_tiled(z_ov0, tile_x=2, tile_y=2, overlap=0).sample.shape == (1, 3, 1, 32, 64)

    def _unguarded_stitch(
        decoded_grid: Any,
        y_idx: Any,
        y_len: Any,
        y_overlap: Any,
        x_idx: Any,
        x_len: Any,
        x_overlap: Any,
        height: int,
        width: int,
    ) -> torch.Tensor:
        # Buggy unguarded `[:-ov_right]` when ov_right == 0 collapses width to 0!
        cols = [
            tile[..., :, : -x_overlap[j]] if j < len(x_idx) - 1 else tile
            for j, tile in enumerate(decoded_grid[0])
        ]
        return torch.cat(cols, dim=-1)

    monkeypatch.setattr(minimax_h3_vae, "_stitch_2d_tiles", _unguarded_stitch)
    with pytest.raises(AssertionError):
        assert vae.decode_tiled(z_ov0, tile_x=2, tile_y=2, overlap=0).sample.shape == (1, 3, 1, 32, 64)


def test_m4_double_denorm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ckpt, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "m4_vae.safetensors",
        arch="sol",
        num_layers=1,
        dim=64,
        heads=1,
        dim_head=64,
        ffn_dim=128,
        convrot_groupsize=64,
        has_encoder=False,
    )
    vae = QuantFuncMiniMaxH3VideoVAE.from_pretrained(ckpt, device="cpu")
    z_norm = torch.randn(1, 24, 1, 2, 2, generator=torch.Generator().manual_seed(41))
    z_denorm = vae.denormalize_latents(z_norm)
    expected_pixels = vae.denormalize_pixels(vae.decode(z_denorm).sample, clamp=False)

    def _assert_single_denorm() -> None:
        # Diffusers pipeline applies ImageNet denorm ONCE to vae.decode(z_denorm).sample
        pipe_pixels = vae.denormalize_pixels(vae.decode(z_denorm).sample, clamp=False)
        assert (pipe_pixels - expected_pixels).abs().max().item() < 1e-5

    _assert_single_denorm()

    # Real production mutation: decode() erroneously performs ImageNet denorm -> double-denorm > 0.2 -> RED!
    real_decode = vae.decode

    def _buggy_decode(z: torch.Tensor, return_dict: bool = True) -> Any:
        raw = real_decode(z, return_dict=True).sample
        corrupted = vae.denormalize_pixels(raw, clamp=False)
        return DecoderOutput(sample=corrupted) if return_dict else (corrupted,)

    monkeypatch.setattr(vae, "decode", _buggy_decode)
    err = (vae.denormalize_pixels(vae.decode(z_denorm).sample, clamp=False) - expected_pixels).abs().max().item()
    assert err > 0.2
    with pytest.raises(AssertionError):
        _assert_single_denorm()


def test_m5_convrot_and_dtype_lock_mutations(monkeypatch: pytest.MonkeyPatch) -> None:
    g = torch.Generator().manual_seed(55)
    w_fp32 = torch.randn(64, 64, generator=g, dtype=torch.float32) * 0.2
    w_i8, ws = _quantize_linear_weight(w_fp32, convrot=True, group_size=64)
    layer = quant_ops.Int8ConvRotLinear(64, 64, bias=False, convrot=True, convrot_groupsize=64, weight=w_i8, weight_scale=ws)
    x = torch.randn(4, 64, generator=g, dtype=torch.float32)
    y_ref = F.linear(x, w_fp32)
    assert F.cosine_similarity(layer(x).flatten(), y_ref.flatten(), dim=0).item() > 0.998

    # 1. Real production mutation: skipping online rotate_activation collapses cosine similarity (< 0.3) -> RED!
    monkeypatch.setattr(quant_ops, "rotate_activation", lambda t, gs: t)
    cos_mut = F.cosine_similarity(layer(x).flatten(), y_ref.flatten(), dim=0).item()
    assert abs(cos_mut) < 0.3
    with pytest.raises(AssertionError):
        assert cos_mut > 0.998
    monkeypatch.undo()

    # 2. Real production mutation: removing Int8ConvRotLinear._apply lock lets .half() downcast weight_scale -> RED!
    layer_mut = quant_ops.Int8ConvRotLinear(64, 64, bias=False, convrot=True, convrot_groupsize=64, weight=w_i8, weight_scale=ws)
    layer_mut.half()
    assert layer_mut.weight_scale.dtype == torch.float32
    monkeypatch.setattr(quant_ops.Int8ConvRotLinear, "_apply", nn.Module._apply)
    layer_mut.half()
    with pytest.raises(AssertionError):
        assert layer_mut.weight_scale.dtype == torch.float32
    monkeypatch.undo()

    # 3. Real production mutation: fused_int8_linear omits out_dtype (passes None) to ck.int8_linear -> RED!
    captured: list[torch.dtype | None] = []
    fake_ck = SimpleNamespace(
        int8_linear=lambda x_in, w, ws_in, bias=None, out_dtype=None, **kw: (
            captured.append(out_dtype) or torch.zeros(x_in.shape, dtype=out_dtype or torch.bfloat16)
        )
    )
    monkeypatch.setattr(quant_ops, "_get_comfy_kitchen", lambda: fake_ck)
    monkeypatch.setattr(quant_ops, "_is_cuda_tensor", lambda t: True)
    x_fp16 = torch.randn(2, 64, dtype=torch.float16)

    layer(x_fp16)
    assert captured[-1] == torch.float16

    def _mutated_fused_linear(x_in: torch.Tensor, w: torch.Tensor, ws_in: torch.Tensor, bias: Any = None, **kw: Any) -> torch.Tensor:
        return fake_ck.int8_linear(x_in, w, ws_in, bias=bias, out_dtype=None)

    monkeypatch.setattr(quant_ops, "fused_int8_linear", _mutated_fused_linear)
    layer(x_fp16)
    with pytest.raises(AssertionError):
        assert captured[-1] == x_fp16.dtype


def test_m6_oom_backoff_and_except_release(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Real production mutation: clamping chunk_t in {2,3,4} to max(5, ...) breaks strict monotonicity -> RED!
    assert quant_ops.next_oom_temporal_chunk(4, 5) == 1
    monkeypatch.setattr(
        quant_ops,
        "next_oom_temporal_chunk",
        lambda cur, tb=5: max(tb, ((cur // 2) // tb) * tb) if cur > 1 else None,
    )
    with pytest.raises(AssertionError):
        assert quant_ops.next_oom_temporal_chunk(4, 5) < 4  # type: ignore[operator]
    monkeypatch.undo()

    # 2. Real production mutation: invoking release_device_memory INSIDE except block -> spy turns RED!
    ckpt, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "m6_sol.safetensors",
        arch="sol",
        num_layers=1,
        dim=64,
        heads=1,
        dim_head=64,
        ffn_dim=128,
        convrot_groupsize=64,
        has_encoder=False,
    )
    vae = QuantFuncMiniMaxH3VideoVAE.from_pretrained(ckpt, device="cpu")
    exc_seen: list[Any] = []
    monkeypatch.setattr(quant_ops, "release_device_memory", lambda dev=None: exc_seen.append(sys.exc_info()))

    real_subclip = vae._decode_sol_subclip
    attempts = {"n": 0}

    def _oom_once(
        z_sub: torch.Tensor,
        *,
        t_global_offset: int,
        budget_bytes: int,
        emit_t_len: int | None = None,
    ) -> torch.Tensor:
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RuntimeError("CUDA out of memory")
        return real_subclip(
            z_sub,
            t_global_offset=t_global_offset,
            budget_bytes=budget_bytes,
            emit_t_len=emit_t_len,
        )

    monkeypatch.setattr(vae, "_decode_sol_subclip", _oom_once)
    z_2 = torch.randn(1, 24, 2, 1, 1)
    vae.decode(z_2)
    assert len(exc_seen) == 1 and exc_seen[0] == (None, None, None)

    # Mutate run_with_oom_backoff to release INSIDE except handler -> turns RED!
    def _mutated_backoff(init_state: Any, run_fn: Any, next_fn: Any, *, device: Any = None) -> Any:
        st = init_state
        while True:
            try:
                return run_fn(st)
            except Exception as exc:
                if not quant_ops.is_oom_error(exc):
                    raise
                quant_ops.release_device_memory(device)  # BUG: inside except!
                nxt = next_fn(st)
                if nxt is None:
                    raise
                st = nxt

    monkeypatch.setattr(minimax_h3_vae, "run_with_oom_backoff", _mutated_backoff)
    exc_seen.clear()
    attempts["n"] = 0
    vae.decode(z_2)
    with pytest.raises(AssertionError):
        assert len(exc_seen) == 1 and exc_seen[0] == (None, None, None)


def test_m7_sdk_layering(tmp_path: Path) -> None:
    copy_root = tmp_path / "sdk_m7"
    shutil.copytree(REPO_ROOT / "quantfunc", copy_root / "quantfunc")

    # Baseline clean tree must pass both gates
    assert check_layering_dag(copy_root) == []
    assert check_no_hardcoded_model_geometry(copy_root) == []

    # 1. Inject model name into L1 quantfunc/core/quant_ops.py -> check_layering_dag MUST turn RED!
    qops_copy = copy_root / "quantfunc" / "core" / "quant_ops.py"
    orig_qops = qops_copy.read_text(encoding="utf-8")
    qops_copy.write_text(orig_qops + "\n_LEAK = 'minimax'\n", encoding="utf-8")
    errs_name = check_layering_dag(copy_root)
    assert any("Model-name leak" in e for e in errs_name), f"Expected model-name leak, got {errs_name}"

    # 2. Inject L1 -> L2 upward import into quantfunc/core/quant_ops.py -> MUST turn RED!
    qops_copy.write_text(
        orig_qops + "\ndef _up():\n    from quantfunc.models.minimax_h3_vae import IMAGENET_MEAN\n    return IMAGENET_MEAN\n",
        encoding="utf-8",
    )
    errs_up = check_layering_dag(copy_root)
    assert any("Upward import violation" in e for e in errs_up), f"Expected upward violation, got {errs_up}"
    qops_copy.write_text(orig_qops, encoding="utf-8")

    # 3. Inject hardcoded geometry arithmetic `x * 16` into L2 minimax_h3_vae.py -> MUST turn RED!
    vae_copy = copy_root / "quantfunc" / "models" / "minimax_h3_vae.py"
    orig_vae = vae_copy.read_text(encoding="utf-8")
    vae_copy.write_text(orig_vae + "\ndef _bad_geom(x):\n    return x * 16\n", encoding="utf-8")
    errs_geom = check_no_hardcoded_model_geometry(copy_root)
    assert any("Hardcoded geometry constant 16" in e for e in errs_geom), (
        f"Expected geometry gate failure, got {errs_geom}"
    )
    vae_copy.write_text(orig_vae, encoding="utf-8")


# ── Phase 2: Facade lazy exports, L4 load_minimax_h3_pipeline & encode_h3_image_latent ─


def test_phase2_lazy_top_level_exports_without_optional_deps() -> None:
    script = """
import sys

BLOCKED = (
    "diffusers",
    "transformers",
    "accelerate",
    "huggingface_hub",
    "modelscope",
    "fastapi",
    "uvicorn",
    "pydantic",
    "av",
    "imageio_ffmpeg",
    "PIL",
    "numpy",
    "safetensors",
    "comfy_kitchen",
)
for mod in BLOCKED:
    sys.modules[mod] = None

import quantfunc
import quantfunc.pipelines

for sym in ("QuantFuncMiniMaxH3VideoVAE", "detect_minimax_h3_vae_checkpoint", "H3VaeSpec"):
    assert sym in quantfunc.__all__, f"Missing {sym} from quantfunc.__all__"

for mod in BLOCKED:
    assert sys.modules.get(mod) is None, f"Optional dependency eagerly imported before access: {mod}"

vae_cls = quantfunc.QuantFuncMiniMaxH3VideoVAE
detect_fn = quantfunc.detect_minimax_h3_vae_checkpoint
spec_cls = quantfunc.H3VaeSpec

from quantfunc.models import (
    H3VAECheckpointInfo,
    H3VaeSpec as ModelsH3VaeSpec,
    QuantFuncMiniMaxH3VideoVAE as ModelsVAE,
    detect_minimax_h3_vae_checkpoint as models_detect,
)

assert vae_cls is ModelsVAE
assert detect_fn is models_detect
assert spec_cls is ModelsH3VaeSpec
assert spec_cls is H3VAECheckpointInfo

for mod in BLOCKED:
    assert sys.modules.get(mod) is None, f"Optional dependency imported when resolving L2 VAE exports: {mod}"
"""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = str(REPO_ROOT) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_phase2_load_minimax_h3_pipeline_vae_wiring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from quantfunc.models import minimax_h3_vae
    from quantfunc.pipelines.minimax_h3 import load_minimax_h3_pipeline

    def _no_native_lib(**_kw: Any) -> Any:
        raise FileNotFoundError("isolated pure-CPU wiring test")

    monkeypatch.setattr(minimax_h3_vae, "load_lib", _no_native_lib)

    sol_ckpt, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "pipe_sol_int8.safetensors",
        arch="sol",
        num_layers=1,
        dim=64,
        heads=1,
        dim_head=64,
        ffn_dim=128,
        convrot_groupsize=64,
        has_encoder=True,
    )
    vit3d_ckpt, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "pipe_36l_int8.safetensors",
        arch="vit3d",
        num_layers=1,
        dim=64,
        heads=1,
        dim_head=64,
        ffn_dim=128,
        convrot_groupsize=64,
        has_encoder=False,
    )

    class _MiniXfm:
        _is_quantfunc_transformer = True

        def end_session_if_open(self) -> tuple[bool, bool]:
            return (False, True)

    captured_calls: list[dict[str, Any]] = []

    class _FakeH3PipeCls:
        @classmethod
        def from_pretrained(cls, model_id: str, transformer: Any, **kwargs: Any) -> Any:
            captured_calls.append({"model_id": model_id, "transformer": transformer, **kwargs})
            return SimpleNamespace(
                model_id=model_id,
                transformer=transformer,
                vae=kwargs.get("vae"),
                scheduler=None,
            )

    xfm = _MiniXfm()

    # (a) Positive: load Sol INT8 VAE via vae_path with explicit vae_dtype & vae_attention_mode
    pipe_sol = load_minimax_h3_pipeline(
        "MiniMaxAI/MiniMax-H3",
        transformer=xfm,
        vae_path=sol_ckpt,
        vae_dtype="bf16",
        vae_attention_mode="sdpa",
        attach_hooks=False,
        scheduler=None,
        pipeline_cls=_FakeH3PipeCls,
    )
    assert isinstance(pipe_sol.vae, QuantFuncMiniMaxH3VideoVAE)
    assert pipe_sol.vae.arch == "sol"
    assert pipe_sol.vae.quant == "int8_convrot"
    assert pipe_sol.vae.dtype == torch.bfloat16
    assert pipe_sol.vae.attention_mode == "sdpa"
    dec_out = pipe_sol.vae.decode(torch.randn(1, 24, 1, 2, 2, dtype=torch.bfloat16))
    assert dec_out.sample.shape == (1, 3, 1, 32, 32) and torch.isfinite(dec_out.sample).all()

    # (b) Positive: vae_path inherits torch_dtype when vae_dtype is None (standard INT8)
    pipe_36l = load_minimax_h3_pipeline(
        "MiniMaxAI/MiniMax-H3",
        transformer=xfm,
        vae_path=vit3d_ckpt,
        torch_dtype=torch.bfloat16,
        attach_hooks=False,
        scheduler=None,
        pipeline_cls=_FakeH3PipeCls,
    )
    assert isinstance(pipe_36l.vae, QuantFuncMiniMaxH3VideoVAE)
    assert pipe_36l.vae.arch == "vit3d"
    assert pipe_36l.vae.dtype == torch.bfloat16

    # (c) Positive: explicit vae=None alongside vae_path is accepted (no false conflict)
    pipe_vae_none = load_minimax_h3_pipeline(
        "MiniMaxAI/MiniMax-H3",
        transformer=xfm,
        vae=None,
        vae_path=sol_ckpt,
        attach_hooks=False,
        scheduler=None,
        pipeline_cls=_FakeH3PipeCls,
    )
    assert isinstance(pipe_vae_none.vae, QuantFuncMiniMaxH3VideoVAE)
    assert pipe_vae_none.vae.arch == "sol"

    # (d) Positive: explicit pre-instantiated vae without vae_path forwards cleanly
    preloaded = QuantFuncMiniMaxH3VideoVAE.from_pretrained(sol_ckpt, device="cpu")
    pipe_direct = load_minimax_h3_pipeline(
        "MiniMaxAI/MiniMax-H3",
        transformer=xfm,
        vae=preloaded,
        attach_hooks=False,
        scheduler=None,
        pipeline_cls=_FakeH3PipeCls,
    )
    assert pipe_direct.vae is preloaded

    # (e) Positive: omitting both vae and vae_path does not inject 'vae' kwarg
    captured_calls.clear()
    pipe_default = load_minimax_h3_pipeline(
        "MiniMaxAI/MiniMax-H3",
        transformer=xfm,
        attach_hooks=False,
        scheduler=None,
        pipeline_cls=_FakeH3PipeCls,
    )
    assert pipe_default.vae is None
    assert "vae" not in captured_calls[-1]

    # (f) Negative: passing BOTH non-None vae and vae_path fails closed before cls.from_pretrained
    captured_calls.clear()
    with pytest.raises(ValueError, match="Cannot pass both 'vae' and 'vae_path'"):
        load_minimax_h3_pipeline(
            "MiniMaxAI/MiniMax-H3",
            transformer=xfm,
            vae=preloaded,
            vae_path=sol_ckpt,
            attach_hooks=False,
            scheduler=None,
            pipeline_cls=_FakeH3PipeCls,
        )
    assert captured_calls == []

    # (g) Negative: invalid Audio VAE checkpoint fails closed with ValueError
    audio_ckpt = tmp_path / "audio_vae.safetensors"
    st_save_file({"pre_block.attn.zero_k_bias": torch.zeros(4)}, str(audio_ckpt))
    with pytest.raises(ValueError, match="Audio VAE"):
        load_minimax_h3_pipeline(
            "MiniMaxAI/MiniMax-H3",
            transformer=xfm,
            vae_path=audio_ckpt,
            attach_hooks=False,
            scheduler=None,
            pipeline_cls=_FakeH3PipeCls,
        )
    assert captured_calls == []


def test_phase2_encode_h3_image_latent_imagenet_and_legacy_compat(tmp_path: Path) -> None:
    from PIL import Image

    from quantfunc.pipelines.media import pil_to_tensor
    from quantfunc.pipelines.minimax_h3 import encode_h3_image_latent

    # Non-symmetric RGB image (near white + dark blue) so ImageNet vs [-1, 1] differs dramatically
    img = Image.new("RGB", (32, 32), color=(250, 120, 15))
    px_0_1 = pil_to_tensor(img, size=(32, 32), dtype=torch.float32, normalize="0_1").unsqueeze(2)
    im_mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1, 1)
    im_std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1, 1)
    expected_im_input = (px_0_1 - im_mean) / im_std
    expected_neg1_input = px_0_1 * 2.0 - 1.0
    assert (expected_im_input - expected_neg1_input).abs().max().item() > 1.0

    # (a) Real QuantFuncMiniMaxH3VideoVAE: matches encode_pixels_to_normalized_latents bit-for-bit
    sol_ckpt, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "enc_sol_int8.safetensors",
        arch="sol",
        num_layers=1,
        dim=64,
        heads=1,
        dim_head=64,
        ffn_dim=128,
        convrot_groupsize=64,
        has_encoder=True,
    )
    vae = QuantFuncMiniMaxH3VideoVAE.from_pretrained(sol_ckpt, device="cpu")
    seen_inputs: list[torch.Tensor] = []
    orig_encode = vae.encode

    def _spy_encode(x: torch.Tensor, return_dict: bool = True) -> Any:
        seen_inputs.append(x.detach().clone())
        return orig_encode(x, return_dict=return_dict)

    vae.encode = _spy_encode  # type: ignore[method-assign]

    lat_via_pipe = encode_h3_image_latent(SimpleNamespace(vae=vae), img, 32, 32)
    lat_via_vae = encode_h3_image_latent(vae, img, 32, 32)
    vae.encode = orig_encode  # type: ignore[method-assign]
    lat_direct = vae.encode_pixels_to_normalized_latents(px_0_1)

    assert len(seen_inputs) == 2
    assert (seen_inputs[0] - expected_im_input).abs().max().item() < 1e-6
    assert (lat_via_pipe - lat_direct).abs().max().item() < 1e-6
    assert (lat_via_vae - lat_direct).abs().max().item() < 1e-6

    # (b) Diffusers-style stub with config.pixel_norm_type == "imagenet" but NO normalize_pixels()
    stub_inputs: list[torch.Tensor] = []
    raw_lat = torch.ones(1, 24, 1, 2, 2, dtype=torch.float32) * 0.5

    class _DiffusersStyleH3VAE:
        device = torch.device("cpu")
        dtype = torch.float32
        config = SimpleNamespace(
            pixel_norm_type="imagenet",
            latents_mean=list(DEFAULT_LATENTS_MEAN),
            latents_std=list(DEFAULT_LATENTS_STD),
        )

        def encode(self, x: torch.Tensor) -> Any:
            stub_inputs.append(x.detach().clone())
            return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: raw_lat.clone()))

    encode_h3_image_latent(SimpleNamespace(vae=_DiffusersStyleH3VAE()), img, 32, 32)
    assert len(stub_inputs) == 1
    assert (stub_inputs[0] - expected_im_input).abs().max().item() < 1e-6

    # (c) Legacy mock VAE without pixel_norm_type retains [-1, 1] pixel normalization
    legacy_inputs: list[torch.Tensor] = []

    class _LegacyVAE:
        device = torch.device("cpu")
        dtype = torch.float32
        config = SimpleNamespace(scaling_factor=1.0)

        def encode(self, x: torch.Tensor) -> Any:
            legacy_inputs.append(x.detach().clone())
            return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: raw_lat.clone()))

    encode_h3_image_latent(SimpleNamespace(vae=_LegacyVAE()), img, 32, 32)
    assert len(legacy_inputs) == 1
    assert (legacy_inputs[0] - expected_neg1_input).abs().max().item() < 1e-6


def test_m8_phase2_pipeline_wiring_mutations(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from PIL import Image

    import quantfunc.pipelines.minimax_h3 as h3_pipe_mod
    from quantfunc.pipelines.media import pil_to_tensor

    sol_ckpt, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "m8_sol.safetensors",
        arch="sol",
        num_layers=1,
        dim=64,
        heads=1,
        dim_head=64,
        ffn_dim=128,
        convrot_groupsize=64,
        has_encoder=True,
    )
    vae = QuantFuncMiniMaxH3VideoVAE.from_pretrained(sol_ckpt, device="cpu")

    class _MiniXfm:
        _is_quantfunc_transformer = True

        def end_session_if_open(self) -> tuple[bool, bool]:
            return (False, True)

    class _FakePipeCls:
        @classmethod
        def from_pretrained(cls, model_id: str, transformer: Any, **kwargs: Any) -> Any:
            return SimpleNamespace(model_id=model_id, transformer=transformer, vae=kwargs.get("vae"), scheduler=None)

    # M8(a): Mutating real _validate_h3_vae_args to a no-op lets conflicting vae + vae_path pass -> RED!
    def _assert_conflict_rejected() -> None:
        with pytest.raises(ValueError, match="Cannot pass both 'vae' and 'vae_path'"):
            h3_pipe_mod.load_minimax_h3_pipeline(
                "MiniMaxAI/MiniMax-H3",
                transformer=_MiniXfm(),
                vae=vae,
                vae_path=sol_ckpt,
                attach_hooks=False,
                scheduler=None,
                pipeline_cls=_FakePipeCls,
            )

    _assert_conflict_rejected()
    with monkeypatch.context() as mp:
        mp.setattr(h3_pipe_mod, "_validate_h3_vae_args", lambda *_a, **_kw: None)
        with pytest.raises(pytest.fail.Exception):
            _assert_conflict_rejected()

    # M8(b): Mutating real _uses_imagenet_pixel_norm to always return False sends [-1, 1] pixels -> RED!
    img = Image.new("RGB", (32, 32), color=(250, 120, 15))
    px_0_1 = pil_to_tensor(img, size=(32, 32), dtype=torch.float32, normalize="0_1").unsqueeze(2)
    expected_lat = vae.encode_pixels_to_normalized_latents(px_0_1)

    def _assert_imagenet_parity() -> None:
        got = h3_pipe_mod.encode_h3_image_latent(SimpleNamespace(vae=vae), img, 32, 32)
        assert (got - expected_lat).abs().max().item() < 1e-6

    _assert_imagenet_parity()
    with monkeypatch.context() as mp:
        mp.setattr(h3_pipe_mod, "_uses_imagenet_pixel_norm", lambda _v: False)
        with pytest.raises(AssertionError):
            _assert_imagenet_parity()


def test_h3_preset_excludes_4bit_vae() -> None:
    """S08: minimax_h3 preset excludes all 4-bit H3 Video VAE filenames while still matching locked H3 DiT checkpoints."""
    import fnmatch

    from quantfunc.core.checkpoint import PresetMetadata

    meta = PresetMetadata.from_arch("minimax_h3")
    assert "*vae*" in meta.exclude_file_hints

    def _matches(fname: str) -> bool:
        low = fname.lower()
        if any(fnmatch.fnmatch(low, pat.lower()) for pat in meta.exclude_file_hints):
            return False
        return any(fnmatch.fnmatch(low, pat.lower()) for pat in meta.file_hints)

    for vae_fname in (
        "minimax_h3_video_vae_36L_quantfunc_int4.safetensors",
        "minimax_h3_video_vae_36L_quantfunc_nvfp4.safetensors",
        "minimax_h3_fast_vae_24L_quantfunc_int4.safetensors",
        "minimax_h3_fast_vae_24L_quantfunc_nvfp4.safetensors",
    ):
        assert not _matches(vae_fname), f"H3 DiT preset must exclude VAE file {vae_fname!r}"

    for dit_fname in (
        "minimax_h3_ref2va_4step_quantfunc_int4.safetensors",
        "minimax_h3_ref2va_4step_quantfunc_nvfp4.safetensors",
        "minimax_h3_ref2va_4step_quantfunc_int8convRot.safetensors",
        "minimax_h3_fl2va_6step_quantfunc_int4.safetensors",
        "minimax_h3_fl2va_6step_quantfunc_nvfp4.safetensors",
        "minimax_h3_fl2va_6step_quantfunc_int8convRot.safetensors",
        "minimax_h3_ref2va_6step_quantfunc_int4.safetensors",
        "minimax_h3_ref2va_6step_quantfunc_nvfp4.safetensors",
        "minimax_h3_ref2va_6step_quantfunc_int8convRot.safetensors",
    ):
        assert _matches(dit_fname), f"H3 DiT preset failed to match {dit_fname!r}"
