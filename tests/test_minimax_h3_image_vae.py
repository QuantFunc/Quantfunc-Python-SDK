"""Unit, trust-boundary, PyTorch-fallback parity, native routing, pipeline, and M20 mutation tests for H3-Image & PH3-Image VAE.

All tests execute cleanly on pure CPU using mock C-API libraries when simulating CUDA.
"""

from __future__ import annotations

import ctypes
import inspect
import json
import math
import re
import textwrap
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn
from conftest import FakeQFLib, _decode_cstr, _deref
from safetensors import safe_open
from safetensors.torch import save_file as st_save_file
from test_l4_moss_and_h3_image import _make_h3_image_ckpt
from test_minimax_h3_vae import _build_synthetic_vae_checkpoint, _quantize_linear_weight
from test_minimax_h3_vae_native import MockVaeEngineLib, _patch_cuda_to_for_cpu_fallback

import quantfunc.pipelines.minimax_h3_image as h3_img_pipe_mod
from quantfunc.core import quant_ops
from quantfunc.models import minimax_h3_vae
from quantfunc.models.minimax_h3_vae import (
    DEFAULT_LATENTS_MEAN,
    DEFAULT_LATENTS_STD,
    QuantFuncMiniMaxH3VideoVAE,
    detect_minimax_h3_vae_checkpoint,
)
from quantfunc.native import capi, loader
from quantfunc.pipelines.minimax_h3_image import load_minimax_h3_image_pipeline

REPO_ROOT = Path(__file__).resolve().parent.parent


class _ImageAwareMockVaeEngineLib(MockVaeEngineLib):
    """MockVaeEngineLib supporting image VAE `vae_arch` rejection & T=1 output shapes."""

    def __init__(self, *, unsupported_arches: tuple[str, ...] = (), **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.unsupported_arches = set(unsupported_arches)

    def _impl_vae_create(self, params_ptr: Any, out_ptr: Any) -> int:
        params = _deref(params_ptr)
        raw_cfg = _decode_cstr(params.config_json) if params is not None else ""
        cfg = json.loads(raw_cfg) if raw_cfg else {}
        vae_arch = cfg.get("vae_arch", "")
        if vae_arch in self.unsupported_arches:
            self.vae_created.append(
                {
                    "weights_path": _decode_cstr(params.weights_path),
                    "device_id": int(params.device_id),
                    "config": cfg,
                }
            )
            return self._fail(capi.QF_ERR_UNSUPPORTED, f"unsupported vae_arch={vae_arch}")
        return super()._impl_vae_create(params_ptr, out_ptr)


def _build_image_vae_checkpoint(
    path: Path,
    *,
    variant: str = "image_2d",  # "image_2d" or "ph3_image"
    prefix: str = "decoder.",
    num_layers: int = 1,
    quant: str = "dense",
    convrot_groupsize: int = 64,
    dim: int = 64,
    heads: int = 1,
    dim_head: int = 64,
    ffn_dim: int = 128,
    latent_channels: int = 24,
    vae_ratio: int = 16,
    pqc_ndim: int | None = None,
    qc_ndim: int = 5,
    enc_conv_ndim: int = 5,
    include_mask_token: bool | None = None,
    has_encoder: bool = False,
    encoder_ch: int = 4,
    dense_dtype: torch.dtype = torch.float32,
    include_metadata: bool = False,
    metadata_override: dict[str, Any] | None = None,
    include_latents_stats_tensors: bool = True,
    register_count: int = 4,
    seed: int = 101,
) -> Path:
    """Build a synthetic MiniMax-H3-Image (`image_2d`) or `PH3ImageVAE` (`ph3_image`) checkpoint."""
    g = torch.Generator().manual_seed(seed)

    def _randn(*shape: int, scale: float = 0.05) -> torch.Tensor:
        return torch.randn(shape, generator=g, dtype=torch.float32) * scale

    if pqc_ndim is None:
        pqc_ndim = 4 if variant == "image_2d" else 5
    if include_mask_token is None:
        include_mask_token = variant == "image_2d"

    tensors: dict[str, torch.Tensor] = {}
    b_prefix = f"{prefix}transformer_blocks."

    tensors[f"{prefix}x_embedder.weight"] = _randn(dim, latent_channels, scale=0.08).to(dense_dtype)
    tensors[f"{prefix}x_embedder.bias"] = _randn(dim, scale=0.02).to(dense_dtype)
    if register_count > 0:
        tensors[f"{prefix}register_tokens"] = _randn(1, register_count, dim, scale=0.05).to(dense_dtype)
    if include_mask_token:
        tensors[f"{prefix}mask_token"] = torch.zeros(1, 1, dim, dtype=dense_dtype)

    tensors[f"{prefix}norm_out.weight"] = torch.ones(dim, dtype=dense_dtype)
    tensors[f"{prefix}norm_out.bias"] = torch.zeros(dim, dtype=dense_dtype)

    out_proj_dim = 3 * 1 * vae_ratio * vae_ratio  # 768 when vae_ratio=16
    tensors[f"{prefix}proj_out.weight"] = _randn(out_proj_dim, dim, scale=0.02).to(dense_dtype)
    tensors[f"{prefix}proj_out.bias"] = _randn(out_proj_dim, scale=0.02).to(dense_dtype)

    pqc_w = torch.eye(latent_channels, dtype=torch.float32)
    pqc_w = (
        pqc_w.view(latent_channels, latent_channels, 1, 1)
        if pqc_ndim == 4
        else pqc_w.view(latent_channels, latent_channels, 1, 1, 1)
    )
    tensors["post_quant_conv.weight"] = pqc_w.to(dense_dtype)
    tensors["post_quant_conv.bias"] = torch.zeros(latent_channels, dtype=dense_dtype)

    for i in range(num_layers):
        b = f"{b_prefix}{i}."
        for vname, base_val in (("norm1.weight", 1.0), ("norm2.weight", 1.0), ("scale1", 0.2), ("scale2", 0.2)):
            tensors[b + vname] = (torch.full((dim,), base_val, dtype=torch.float32) + _randn(dim, scale=0.02)).to(
                dense_dtype
            )
        for sname, out_f, in_f in (
            ("attn.to_qkv", 3 * dim, dim),
            ("attn.to_out", dim, dim),
            ("ff.w1", 2 * ffn_dim, dim),
            ("ff.w2", dim, ffn_dim),
        ):
            base_k = f"{b}{sname}"
            w_f = _randn(out_f, in_f, scale=0.05)
            tensors[f"{base_k}.bias"] = _randn(out_f, scale=0.01).to(dense_dtype)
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
                tensors[f"{base_k}.comfy_quant"] = torch.tensor(
                    list(json.dumps(qdesc).encode("utf-8")), dtype=torch.uint8
                )

    if has_encoder:
        ch_mult = (1, 1, 1, 1, 1, 1)
        space_down = (2, 2, 2, 2, 1, 1)
        time_down = (1, 1, 1, 1, 1, 1)
        enc = minimax_h3_vae.EncoderFCN3D(
            ch=encoder_ch,
            ch_mult=ch_mult,
            space_down=space_down,
            time_down=time_down,
            num_res_blocks=1,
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
                t_val = param.detach()
                if enc_conv_ndim == 4 and t_val.ndim == 5 and (pname == "conv_in.weight" or ".conv1.weight" in pname):
                    t_val = t_val[:, :, -1, :, :].contiguous()
                tensors[f"encoder.{pname}"] = t_val.to(dense_dtype)

        qc_w = torch.eye(2 * latent_channels, dtype=torch.float32)
        qc_w = (
            qc_w.view(2 * latent_channels, 2 * latent_channels, 1, 1)
            if qc_ndim == 4
            else qc_w.view(2 * latent_channels, 2 * latent_channels, 1, 1, 1)
        )
        tensors["quant_conv.weight"] = qc_w.to(dense_dtype)
        tensors["quant_conv.bias"] = torch.zeros(2 * latent_channels, dtype=dense_dtype)

    if include_latents_stats_tensors:
        tensors["latents_mean"] = torch.tensor(DEFAULT_LATENTS_MEAN[:latent_channels], dtype=torch.float32).to(dense_dtype)
        tensors["latents_std"] = torch.tensor(DEFAULT_LATENTS_STD[:latent_channels], dtype=torch.float32).to(dense_dtype)

    metadata: dict[str, str] | None = None
    if include_metadata or metadata_override is not None:
        h3_meta = dict(metadata_override or {})
        if not h3_meta:
            h3_meta = {
                "source_config": {
                    "out_ch": 3,
                    "vae_ratio": vae_ratio,
                    "vae_ratio_t": 1,
                    "vit_decoder_kwargs": {
                        "dim_head": dim_head,
                        "heads": heads,
                        "rope_dim_ratio": 0.5 if variant == "image_2d" else 0.75,
                        "rope_theta": 100.0,
                    },
                }
            }
        metadata = {"minimax_h3_video_vae": json.dumps(h3_meta)}

    st_save_file(tensors, str(path), metadata=metadata)
    return path


def _build_header_only_safetensors(
    path: Path,
    tensor_specs: dict[str, tuple[str, list[int]]],
    metadata: dict[str, str] | None = None,
) -> Path:
    """Write a valid safetensors file with exact tensor shapes in header and zeroed payload."""
    import struct

    dtype_nbytes = {"F16": 2, "BF16": 2, "F32": 4, "I8": 1, "U8": 1}
    hdr: dict[str, Any] = {}
    if metadata is not None:
        hdr["__metadata__"] = metadata
    offset = 0
    for name, (dt, shape) in tensor_specs.items():
        nbytes = math.prod(shape) * dtype_nbytes[dt]
        hdr[name] = {"dtype": dt, "shape": shape, "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        fh.write(b"\x00" * offset)
    return path


# ── U38.1: Header detection (`image_2d` / `ph3_image`) + fail-closed rejections ─


def test_detect_image_2d_and_ph3_image_plus_fail_closed_rejections(tmp_path: Path) -> None:
    # 1. Exact official MiniMax-H3-Image geometry (dim=1024, heads=16, ffn=4096, 4D pqc, 5D qc)
    official_img_specs: dict[str, tuple[str, list[int]]] = {
        "decoder.x_embedder.weight": ("F16", [1024, 24]),
        "decoder.x_embedder.bias": ("F16", [1024]),
        "decoder.norm_out.weight": ("F16", [1024]),
        "decoder.norm_out.bias": ("F16", [1024]),
        "decoder.proj_out.weight": ("F16", [768, 1024]),
        "decoder.proj_out.bias": ("F16", [768]),
        "decoder.register_tokens": ("F16", [1, 4, 1024]),
        "decoder.mask_token": ("F16", [1, 1, 1024]),
        "post_quant_conv.weight": ("F16", [24, 24, 1, 1]),
        "post_quant_conv.bias": ("F16", [24]),
        "encoder.conv_in.weight": ("F16", [128, 3, 3, 3, 3]),
        "encoder.conv_out.weight": ("F16", [48, 1024, 3, 3, 3]),
        "quant_conv.weight": ("F16", [48, 48, 1, 1, 1]),
        "quant_conv.bias": ("F16", [48]),
    }
    enc_ch = [128, 256, 256, 512, 512, 1024]
    for lvl, oc in enumerate(enc_ch):
        official_img_specs[f"encoder.down.{lvl}.block.0.conv1.weight"] = ("F16", [oc, oc, 3, 3, 3])
        if lvl < 4:
            official_img_specs[f"encoder.down.{lvl}.downsample.conv.weight"] = ("F16", [oc, oc, 3, 3, 3])
    for i in range(24):
        bp = f"decoder.transformer_blocks.{i}."
        official_img_specs[bp + "norm1.weight"] = ("F16", [1024])
        official_img_specs[bp + "norm2.weight"] = ("F16", [1024])
        official_img_specs[bp + "scale1"] = ("F16", [1024])
        official_img_specs[bp + "scale2"] = ("F16", [1024])
        official_img_specs[bp + "attn.to_qkv.weight"] = ("F16", [3072, 1024])
        official_img_specs[bp + "attn.to_out.weight"] = ("F16", [1024, 1024])
        official_img_specs[bp + "ff.w1.weight"] = ("F16", [8192, 1024])
        official_img_specs[bp + "ff.w2.weight"] = ("F16", [1024, 4096])

    official_hdr_ckpt = _build_header_only_safetensors(tmp_path / "h3_img_official.safetensors", official_img_specs)
    info_off = detect_minimax_h3_vae_checkpoint(official_hdr_ckpt)
    assert info_off.arch == "image_2d"
    assert info_off.num_layers == 24
    assert info_off.dim == 1024
    assert info_off.heads == 16
    assert info_off.dim_head == 64
    assert info_off.ffn_dim == 4096
    assert info_off.rot_dim == 32
    assert info_off.vae_ratio == 16
    assert info_off.vae_ratio_t == 1
    assert info_off.clip_length == 1
    assert info_off.token_drop == 0
    assert info_off.register_count == 4
    assert info_off.has_encoder is True
    assert info_off.post_quant_conv_key == "post_quant_conv.weight"
    assert info_off.quant_conv_key == "quant_conv.weight"

    # 2. Consistent 4D encoder.conv_in [ch, 3, 3, 3] + 4D quant_conv.weight [48, 48, 1, 1] accepted for image_2d decode
    img_4d_enc = _build_image_vae_checkpoint(
        tmp_path / "img_4d_enc.safetensors",
        variant="image_2d",
        has_encoder=True,
        pqc_ndim=4,
        qc_ndim=4,
        enc_conv_ndim=4,
    )
    info_4d_enc = detect_minimax_h3_vae_checkpoint(img_4d_enc)
    assert info_4d_enc.arch == "image_2d"
    assert info_4d_enc.vae_ratio_t == 1
    assert info_4d_enc.rot_dim == 32
    assert info_4d_enc.has_encoder is True

    # 2b. Mismatched (5D encoder.conv_in + 4D quant_conv) and (4D encoder.conv_in + 5D quant_conv) fail closed!
    bad_5d_enc_4d_qc = _build_image_vae_checkpoint(
        tmp_path / "bad_5d_enc_4d_qc.safetensors",
        variant="image_2d",
        has_encoder=True,
        pqc_ndim=4,
        qc_ndim=4,
        enc_conv_ndim=5,
    )
    with pytest.raises(ValueError, match="Mismatched dimensions"):
        detect_minimax_h3_vae_checkpoint(bad_5d_enc_4d_qc)

    bad_4d_enc_5d_qc = _build_image_vae_checkpoint(
        tmp_path / "bad_4d_enc_5d_qc.safetensors",
        variant="image_2d",
        has_encoder=True,
        pqc_ndim=4,
        qc_ndim=5,
        enc_conv_ndim=4,
    )
    with pytest.raises(ValueError, match="Mismatched dimensions"):
        detect_minimax_h3_vae_checkpoint(bad_4d_enc_5d_qc)

    # 2c. Decoder-only 2D post_quant_conv [24, 24], 5D pqc without mask_token + rope_dim_ratio=0.5 -> image_2d
    pqc_2d_specs = {
        k: v
        for k, v in official_img_specs.items()
        if not k.startswith(("encoder.", "quant_conv.")) and k != "decoder.mask_token"
    }
    pqc_2d_specs["post_quant_conv.weight"] = ("F16", [24, 24])
    info_pqc2d = detect_minimax_h3_vae_checkpoint(
        _build_header_only_safetensors(tmp_path / "img_pqc2d.safetensors", pqc_2d_specs)
    )
    assert info_pqc2d.arch == "image_2d" and info_pqc2d.vae_ratio_t == 1

    img_5d_pqc_no_mask = _build_image_vae_checkpoint(
        tmp_path / "img_5d_pqc_no_mask.safetensors",
        variant="image_2d",
        dim=128,
        heads=2,
        ffn_dim=256,
        pqc_ndim=5,
        include_mask_token=False,
        include_metadata=True,
    )
    info_5d_hint = detect_minimax_h3_vae_checkpoint(img_5d_pqc_no_mask)
    assert info_5d_hint.arch == "image_2d" and info_5d_hint.rot_dim == 32

    # 3. Quantized int8_convrot image_2d detection
    img_i8 = _build_image_vae_checkpoint(
        tmp_path / "img_i8.safetensors",
        variant="image_2d",
        quant="int8_convrot",
        dim=256,
        heads=4,
        ffn_dim=512,
        convrot_groupsize=256,
    )
    info_i8 = detect_minimax_h3_vae_checkpoint(img_i8)
    assert info_i8.arch == "image_2d"
    assert info_i8.quant == "int8_convrot"
    assert info_i8.convrot_groupsize == 256
    assert info_i8.rot_dim == 32

    # 4. Exact PH3ImageVAE official geometry (dim=2048, heads=32, ffn=8192, 5D pqc, no mask_token)
    ph3_specs: dict[str, tuple[str, list[int]]] = {
        "decoder.x_embedder.weight": ("F16", [2048, 24]),
        "decoder.norm_out.weight": ("F16", [2048]),
        "decoder.proj_out.weight": ("F16", [768, 2048]),
        "decoder.register_tokens": ("F16", [1, 4, 2048]),
        "post_quant_conv.weight": ("F16", [24, 24, 1, 1, 1]),
    }
    for i in range(36):
        bp = f"decoder.transformer_blocks.{i}."
        ph3_specs[bp + "norm1.weight"] = ("F16", [2048])
        ph3_specs[bp + "norm2.weight"] = ("F16", [2048])
        ph3_specs[bp + "scale1"] = ("F16", [2048])
        ph3_specs[bp + "scale2"] = ("F16", [2048])
        ph3_specs[bp + "attn.to_qkv.weight"] = ("F16", [6144, 2048])
        ph3_specs[bp + "attn.to_out.weight"] = ("F16", [2048, 2048])
        ph3_specs[bp + "ff.w1.weight"] = ("F16", [16384, 2048])
        ph3_specs[bp + "ff.w2.weight"] = ("F16", [2048, 8192])

    ph3_hdr_ckpt = _build_header_only_safetensors(tmp_path / "ph3_official.safetensors", ph3_specs)
    info_ph3 = detect_minimax_h3_vae_checkpoint(ph3_hdr_ckpt)
    assert info_ph3.arch == "ph3_image"
    assert info_ph3.num_layers == 36
    assert info_ph3.dim == 2048
    assert info_ph3.heads == 32
    assert info_ph3.rot_dim == 48
    assert info_ph3.vae_ratio_t == 1
    assert info_ph3.clip_length == 1
    assert info_ph3.token_drop == 0

    # 5. Negative fail-closed: Flux2 VAE (MOSS-Image), mixed Flux2+H3, Audio VAE, wrong proj_out, invalid rot_dim, 4D pqc/qc on Video VAE, NaN
    flux2_ckpt = tmp_path / "flux2-vae.safetensors"
    st_save_file(
        {
            "decoder.conv_in.weight": torch.zeros(512, 32, 3, 3),
            "decoder.up_blocks.0.resnets.0.conv1.weight": torch.zeros(512, 512, 3, 3),
            "bn.running_mean": torch.zeros(128),
            "bn.running_var": torch.ones(128),
        },
        str(flux2_ckpt),
    )
    with pytest.raises(ValueError, match="AutoencoderKLFlux2|decoder\\.up_blocks"):
        detect_minimax_h3_vae_checkpoint(flux2_ckpt)

    # Unprefixed up_blocks.* Flux2 rejection
    flux2_unprefixed = tmp_path / "flux2_unprefixed.safetensors"
    st_save_file({"up_blocks.0.resnets.0.conv1.weight": torch.zeros(4, 4, 3, 3)}, str(flux2_unprefixed))
    with pytest.raises(ValueError, match="AutoencoderKLFlux2"):
        detect_minimax_h3_vae_checkpoint(flux2_unprefixed)

    hybrid_flux2 = tmp_path / "hybrid_flux2.safetensors"
    hybrid_tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(img_4d_enc), framework="pt", device="cpu") as sf:
        for k in sf.keys():
            hybrid_tensors[k] = sf.get_tensor(k)
    hybrid_tensors["decoder.up_blocks.0.resnets.0.conv1.weight"] = torch.zeros(4, 4, 3, 3)
    st_save_file(hybrid_tensors, str(hybrid_flux2))
    with pytest.raises(ValueError, match="AutoencoderKLFlux2"):
        detect_minimax_h3_vae_checkpoint(hybrid_flux2)

    audio_ckpt = tmp_path / "audio_vae.safetensors"
    st_save_file({"pre_block.attn.zero_k_bias": torch.zeros(4)}, str(audio_ckpt))
    with pytest.raises(ValueError, match="Audio VAE"):
        detect_minimax_h3_vae_checkpoint(audio_ckpt)

    # Wrong proj_out out_dim (e.g. 512, 1200, 192) -> fail-closed
    for bad_out in (512, 1200, 192):
        bad_po_specs = dict(official_img_specs)
        bad_po_specs["decoder.proj_out.weight"] = ("F16", [bad_out, 1024])
        bad_po_specs["decoder.proj_out.bias"] = ("F16", [bad_out])
        bad_po_p = _build_header_only_safetensors(tmp_path / f"bad_po_{bad_out}.safetensors", bad_po_specs)
        with pytest.raises(ValueError):
            detect_minimax_h3_vae_checkpoint(bad_po_p)

    # Invalid rot_dim for image_2d (13 % 4 != 0)
    bad_rot = _build_image_vae_checkpoint(
        tmp_path / "bad_rot.safetensors",
        variant="image_2d",
        metadata_override={"source_config": {"vit_decoder_kwargs": {"rope_dim_ratio": 0.2}}},
    )
    with pytest.raises(ValueError, match="rot_dim"):
        detect_minimax_h3_vae_checkpoint(bad_rot)

    # Invalid rot_dim for ph3_image (45 % 6 != 0)
    bad_ph3_rot = _build_image_vae_checkpoint(
        tmp_path / "bad_ph3_rot.safetensors",
        variant="ph3_image",
        pqc_ndim=5,
        include_mask_token=False,
        metadata_override={"source_config": {"vae_ratio_t": 1, "vit_decoder_kwargs": {"rope_dim_ratio": 0.7}}},
    )
    with pytest.raises(ValueError, match="rot_dim"):
        detect_minimax_h3_vae_checkpoint(bad_ph3_rot)

    # Image encoder with mismatching explicit time_down product != vae_ratio_t (4 != 1)
    bad_img_td = _build_image_vae_checkpoint(
        tmp_path / "bad_img_td.safetensors",
        variant="image_2d",
        has_encoder=True,
        pqc_ndim=4,
        qc_ndim=5,
        enc_conv_ndim=5,
        metadata_override={"source_config": {"vae_ratio_t": 1, "time_down": [1, 2, 2, 1, 1, 1]}},
    )
    with pytest.raises(ValueError, match="time_down"):
        detect_minimax_h3_vae_checkpoint(bad_img_td)

    # Standard & lightweight video VAEs with 4D post_quant_conv / quant_conv / encoder.conv_in -> rejected
    vid_ckpt, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "vid_base.safetensors", arch="vit3d", num_layers=1, dim=64, heads=1, ffn_dim=128, convrot_groupsize=64, has_encoder=True
    )
    vid_tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(vid_ckpt), framework="pt", device="cpu") as sf:
        for k in sf.keys():
            vid_tensors[k] = sf.get_tensor(k)

    bad_vid_pqc = dict(vid_tensors)
    bad_vid_pqc["post_quant_conv.weight"] = torch.eye(24).view(24, 24, 1, 1)
    st_save_file(bad_vid_pqc, str(tmp_path / "bad_vid_pqc.safetensors"))
    with pytest.raises(ValueError, match="Video VAE"):
        detect_minimax_h3_vae_checkpoint(tmp_path / "bad_vid_pqc.safetensors")

    bad_vid_qc = dict(vid_tensors)
    bad_vid_qc["quant_conv.weight"] = torch.eye(48).view(48, 48, 1, 1)
    bad_vid_qc["encoder.conv_in.weight"] = bad_vid_qc["encoder.conv_in.weight"][:, :, -1, :, :].contiguous()
    st_save_file(bad_vid_qc, str(tmp_path / "bad_vid_qc.safetensors"))
    with pytest.raises(ValueError, match="Video VAE"):
        detect_minimax_h3_vae_checkpoint(tmp_path / "bad_vid_qc.safetensors")

    bad_vid_conv_in = dict(vid_tensors)
    bad_vid_conv_in["encoder.conv_in.weight"] = bad_vid_conv_in["encoder.conv_in.weight"][:, :, -1, :, :].contiguous()
    st_save_file(bad_vid_conv_in, str(tmp_path / "bad_vid_conv_in.safetensors"))
    with pytest.raises(ValueError, match="Mismatched|encoder\\.conv_in"):
        detect_minimax_h3_vae_checkpoint(tmp_path / "bad_vid_conv_in.safetensors")

    sol_enc_ckpt, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "sol_enc_base.safetensors", arch="sol", num_layers=1, dim=64, heads=1, ffn_dim=128, convrot_groupsize=64, has_encoder=True
    )
    sol_tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(sol_enc_ckpt), framework="pt", device="cpu") as sf:
        for k in sf.keys():
            sol_tensors[k] = sf.get_tensor(k)
    bad_sol_pqc = dict(sol_tensors)
    bad_sol_pqc["post_quant_conv.weight"] = torch.eye(24).view(24, 24, 1, 1)
    st_save_file(bad_sol_pqc, str(tmp_path / "bad_sol_pqc.safetensors"))
    with pytest.raises(ValueError, match="Video VAE"):
        detect_minimax_h3_vae_checkpoint(tmp_path / "bad_sol_pqc.safetensors")

    bad_sol_qc = dict(sol_tensors)
    bad_sol_qc["quant_conv.weight"] = torch.eye(48).view(48, 48, 1, 1)
    bad_sol_qc["encoder.conv_in.weight"] = bad_sol_qc["encoder.conv_in.weight"][:, :, -1, :, :].contiguous()
    st_save_file(bad_sol_qc, str(tmp_path / "bad_sol_qc.safetensors"))
    with pytest.raises(ValueError, match="Video VAE"):
        detect_minimax_h3_vae_checkpoint(tmp_path / "bad_sol_qc.safetensors")

    # Lightweight video VAE with vae_ratio_t=1 in metadata -> rejected
    sol_ckpt, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "sol_bad_rt.safetensors", arch="sol", num_layers=1, dim=64, heads=1, ffn_dim=128, convrot_groupsize=64, vae_ratio_t=1
    )
    with pytest.raises(ValueError, match="Lightweight video VAE requires vae_ratio_t="):
        detect_minimax_h3_vae_checkpoint(sol_ckpt)

    # Non-finite NaN weight in post_quant_conv rejected at load time
    nan_tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(img_4d_enc), framework="pt", device="cpu") as sf:
        for k in sf.keys():
            nan_tensors[k] = sf.get_tensor(k)
    nan_tensors["post_quant_conv.weight"] = nan_tensors["post_quant_conv.weight"].clone()
    nan_tensors["post_quant_conv.weight"][0, 0, 0, 0] = float("nan")
    nan_p = tmp_path / "img_nan_pqc.safetensors"
    st_save_file(nan_tensors, str(nan_p))
    with pytest.raises(ValueError, match="non-finite"):
        QuantFuncMiniMaxH3VideoVAE.from_pretrained(nan_p, device="cpu")


# ── U38.2: decode_output_shape (frames=1, NOT -2!) & init invariants ────────


def test_decode_output_shape_and_init_invariants_image_vs_video(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Even if metadata carries video vae_clip_length=17, vae_token_drop=3, vae_ratio_t=1 overrides to (1, 0)
    img_ckpt = _build_image_vae_checkpoint(
        tmp_path / "img_trap_meta.safetensors",
        variant="image_2d",
        metadata_override={"vae_clip_length": 17, "vae_token_drop": 3, "source_config": {"vae_ratio_t": 1}},
    )
    ph3_ckpt = _build_image_vae_checkpoint(tmp_path / "ph3_shape.safetensors", variant="ph3_image")
    sol_ckpt, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "sol_shape.safetensors", arch="sol", num_layers=1, dim=64, heads=1, ffn_dim=128, convrot_groupsize=64
    )

    vae_img = QuantFuncMiniMaxH3VideoVAE.from_pretrained(img_ckpt, device="cpu")
    vae_ph3 = QuantFuncMiniMaxH3VideoVAE.from_pretrained(ph3_ckpt, device="cpu")
    vae_sol = QuantFuncMiniMaxH3VideoVAE.from_pretrained(sol_ckpt, device="cpu")

    for v in (vae_img, vae_ph3):
        assert v.vae_ratio_t == 1
        assert v.clip_length == 1
        assert v.token_drop == 0
        assert v.frame_pre_padding == 0
        assert v.tokens_chunk_size == 1
        assert v._time_block == 1
        assert v.decoder is not None and v.decoder.time_block == 1 and v.decoder.token_drop == 0
        # Crucial U38 invariant: frames == 1, NEVER -2!
        assert v.decode_output_shape((1, 24, 1, 64, 64)) == (1, 3, 1, 1024, 1024)
        assert v.decode_output_shape((2, 24, 1, 3, 5)) == (2, 3, 1, 48, 80)
        assert v.decode_output_shape((1, 24, 64, 64)) == (1, 3, 1024, 1024)
        with monkeypatch.context() as mp:
            mp.setattr(v, "token_drop", 3)
            assert v.decode_output_shape((1, 24, 1, 64, 64)) == (1, 3, 1, 1024, 1024)
        with pytest.raises(ValueError, match="T=1"):
            v.decode_output_shape((1, 24, 2, 64, 64))

    # Native-backed decode_output_shape also gives frames=1
    lib = _ImageAwareMockVaeEngineLib()
    loader._bind(lib)
    with monkeypatch.context() as mp:
        mp.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib)
        vae_nat = QuantFuncMiniMaxH3VideoVAE.from_pretrained(img_ckpt, device="cuda", dtype="fp16")
    try:
        assert vae_nat.decode_output_shape((1, 24, 1, 64, 64)) == (1, 3, 1, 1024, 1024)
        assert vae_nat.decode_output_shape((1, 24, 64, 64)) == (1, 3, 1024, 1024)
    finally:
        vae_nat.close()

    # Video VAE invariants remain intact
    assert vae_sol.vae_ratio_t == 4
    assert vae_sol.tokens_chunk_size == 5
    assert vae_sol.token_drop == 3
    assert vae_sol.decode_output_shape((1, 24, 1, 64, 64)) == (1, 3, 1, 1024, 1024)
    assert vae_sol.decode_output_shape((1, 24, 2, 64, 64)) == (1, 3, 5, 1024, 1024)
    with pytest.raises(ValueError, match="5D"):
        vae_sol.decode_output_shape((1, 24, 64, 64))


# ── U38.3: PyTorch fallback 4D roundtrip, 2D RoPE / PH3 fixed-t, no 17-frame repeat ─


def test_python_fallback_4d_roundtrip_pqc_qc_rope_and_no_17x_repeat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    img_ckpt = _build_image_vae_checkpoint(
        tmp_path / "img_py.safetensors",
        variant="image_2d",
        has_encoder=True,
        pqc_ndim=4,
        qc_ndim=5,
        enc_conv_ndim=5,
        register_count=4,
    )
    img_4d_enc_ckpt = _build_image_vae_checkpoint(
        tmp_path / "img_4d_enc_py.safetensors",
        variant="image_2d",
        has_encoder=True,
        pqc_ndim=4,
        qc_ndim=4,
        enc_conv_ndim=4,
        register_count=4,
    )
    ph3_ckpt = _build_image_vae_checkpoint(
        tmp_path / "ph3_py.safetensors",
        variant="ph3_image",
        dim=128,
        heads=2,
        ffn_dim=256,
        pqc_ndim=5,
        register_count=4,
    )

    vae_img = QuantFuncMiniMaxH3VideoVAE.from_pretrained(img_ckpt, device="cpu", tiling=True, tile_size=32, tile_overlap_min=16)
    vae_ph3 = QuantFuncMiniMaxH3VideoVAE.from_pretrained(ph3_ckpt, device="cpu", tiling=True, tile_size=32, tile_overlap_min=16)

    assert vae_img.post_quant_conv is not None
    assert tuple(vae_img.post_quant_conv.weight.shape) == (24, 24, 1, 1, 1)
    assert vae_img.encoder is None and vae_img.quant_conv is None
    assert vae_ph3.encoder is None and vae_ph3.quant_conv is None

    # Spy on decoder forward and build_nd_rope_table
    seen_t_img: list[int] = []
    rope_calls_img: list[dict[str, Any]] = []
    orig_fwd_img = vae_img.decoder.forward_vit3d
    orig_rope = quant_ops.build_nd_rope_table

    def _spy_fwd_img(z_clip: torch.Tensor, **kw: Any) -> torch.Tensor:
        seen_t_img.append(int(z_clip.shape[2]))
        return orig_fwd_img(z_clip, **kw)

    def _spy_rope(coords: torch.Tensor, *, rot_dim: int, theta: float = 100.0, n_dim: int = 3, dtype: Any = None) -> torch.Tensor:
        rope_calls_img.append({"coords": coords.detach().clone(), "rot_dim": rot_dim, "n_dim": n_dim, "theta": theta})
        return orig_rope(coords, rot_dim=rot_dim, theta=theta, n_dim=n_dim, dtype=dtype)

    monkeypatch.setattr(vae_img.decoder, "forward_vit3d", _spy_fwd_img)
    monkeypatch.setattr(minimax_h3_vae, "build_nd_rope_table", _spy_rope)

    # Asymmetric H=3, W=5 untiled + 4x4 tiled
    vae_img_untiled = QuantFuncMiniMaxH3VideoVAE.from_pretrained(img_ckpt, device="cpu", tiling=False)
    z_asym_4d = torch.randn(1, 24, 3, 5, generator=torch.Generator().manual_seed(17))
    z_asym_5d = z_asym_4d.unsqueeze(2)
    out_4d = vae_img_untiled.decode(z_asym_4d).sample
    out_5d = vae_img_untiled.decode(z_asym_5d).sample
    assert out_4d.shape == (1, 3, 48, 80) and torch.isfinite(out_4d).all()
    assert out_5d.shape == (1, 3, 1, 48, 80)
    assert torch.allclose(out_4d.unsqueeze(2), out_5d, atol=1e-6)

    # Verify 2D RoPE geometry on asymmetric H=3, W=5 against analytical FP64 reference
    rc_asym = rope_calls_img[0]
    assert rc_asym["n_dim"] == 2
    assert rc_asym["rot_dim"] == 32
    assert tuple(rc_asym["coords"].shape) == (1, 3 * 5 + 5, 2)
    # Check suffix coordinates are 0 -> identity RoPE cos=1, sin=0
    assert torch.allclose(rc_asym["coords"][:, 15:, :], torch.zeros(1, 5, 2), atol=1e-6)
    tbl_asym = orig_rope(rc_asym["coords"], rot_dim=32, theta=100.0, n_dim=2, dtype=torch.float32)
    eye2 = torch.eye(2).view(1, 1, 1, 2, 2).expand(5, 1, 16, 2, 2)
    assert torch.allclose(tbl_asym[0, 15:], eye2, atol=1e-6)
    # Check pixel (h=2, w=4) -> idx = 2*5 + 4 = 14
    exp_h = ((2.5 / 3.0) * 2.0 - 1.0)
    exp_w = ((4.5 / 5.0) * 2.0 - 1.0)
    assert rc_asym["coords"][0, 14, 0].item() == pytest.approx(exp_h, abs=1e-6)
    assert rc_asym["coords"][0, 14, 1].item() == pytest.approx(exp_w, abs=1e-6)

    # Tiled & normalized decode on 4D [1, 24, 4, 4]
    seen_t_img.clear()
    rope_calls_img.clear()
    z_4d = torch.randn(1, 24, 4, 4, generator=torch.Generator().manual_seed(29))
    dec_4d = vae_img.decode(z_4d, return_dict=False)[0]
    tiled_4d = vae_img.decode_tiled(z_4d, tile_x=2, tile_y=2, overlap=1).sample
    tiled_ov0_4d = vae_img.decode_tiled(z_4d, tile_x=2, tile_y=2, overlap=0).sample
    px_4d_clamped = vae_img.decode_normalized_latents_to_pixels(z_4d, clamp=True)
    px_4d_raw = vae_img.decode_normalized_latents_to_pixels(z_4d, clamp=False)

    assert dec_4d.shape == (1, 3, 64, 64) and torch.isfinite(dec_4d).all()
    assert tiled_4d.shape == (1, 3, 64, 64) and torch.isfinite(tiled_4d).all()
    assert tiled_ov0_4d.shape == (1, 3, 64, 64) and torch.isfinite(tiled_ov0_4d).all()
    assert px_4d_clamped.shape == (1, 3, 64, 64) and px_4d_clamped.dtype == torch.float32
    assert float(px_4d_clamped.min()) >= 0.0 and float(px_4d_clamped.max()) <= 1.0
    assert px_4d_raw.shape == (1, 3, 64, 64) and torch.isfinite(px_4d_raw).all()
    assert all(t == 1 for t in seen_t_img), f"Image VAE must NEVER repeat to 17/5 frames, saw {seen_t_img}"
    assert all(rc["n_dim"] == 2 and rc["rot_dim"] == 32 for rc in rope_calls_img)

    seen_t_img.clear()
    with monkeypatch.context() as mp:
        mp.setattr(vae_img, "tokens_chunk_size", 17)
        no_rep_out = vae_img.decode(z_4d[:, :, :2, :2]).sample
    assert no_rep_out.shape == (1, 3, 32, 32)
    assert seen_t_img == [1]

    # Encode -> decode round-trip (triggers lazy encoder load)
    px_in = torch.rand(1, 3, 32, 32, generator=torch.Generator().manual_seed(31))
    z_enc_norm = vae_img.encode_pixels_to_normalized_latents(px_in)
    assert vae_img.encoder is not None and vae_img.quant_conv is not None
    assert tuple(vae_img.quant_conv.weight.shape) == (48, 48, 1, 1, 1)
    assert z_enc_norm.shape == (1, 24, 1, 2, 2) and torch.isfinite(z_enc_norm).all()
    px_rt = vae_img.decode_normalized_latents_to_pixels(z_enc_norm.squeeze(2), clamp=True)
    assert px_rt.shape == (1, 3, 32, 32) and torch.isfinite(px_rt).all()

    # 4D encoder.conv_in + 4D quant_conv: decode loads & decodes cleanly, encode() fails closed in _ensure_encoder without silent truncation
    vae_4d_enc = QuantFuncMiniMaxH3VideoVAE.from_pretrained(img_4d_enc_ckpt, device="cpu", tiling=False)
    assert vae_4d_enc.decode(z_4d[:, :, :2, :2]).sample.shape == (1, 3, 32, 32)
    with pytest.raises(ValueError, match="Encoder parameter 'encoder\\.conv_in\\.weight'.*5D"):
        vae_4d_enc.encode(px_in)

    # Direct normalize_latents / denormalize_latents 4D positive, 5D positive, and 3D/6D negative
    z_raw_4d = torch.randn(2, 24, 3, 5, generator=torch.Generator().manual_seed(41))
    z_norm_4d = vae_img.normalize_latents(z_raw_4d)
    assert z_norm_4d.shape == z_raw_4d.shape
    assert torch.allclose(vae_img.denormalize_latents(z_norm_4d), z_raw_4d, atol=1e-5)
    z_norm_5d = vae_img.normalize_latents(z_raw_4d.unsqueeze(2))
    assert z_norm_5d.shape == (2, 24, 1, 3, 5)
    assert torch.allclose(z_norm_4d.unsqueeze(2), z_norm_5d, atol=1e-6)
    assert torch.allclose(vae_img.denormalize_latents(z_norm_5d), z_raw_4d.unsqueeze(2), atol=1e-5)
    for bad_nd in (torch.zeros(1, 24, 4), torch.zeros(1, 24, 1, 1, 4, 4)):
        with pytest.raises(ValueError, match="4D or 5D"):
            vae_img.normalize_latents(bad_nd)
        with pytest.raises(ValueError, match="4D or 5D"):
            vae_img.denormalize_latents(bad_nd)

    # _normalize_latent_for_decode & decode_output_shape negatives (3D/6D, zero/negative dims, wrong channels, NaN/Inf, T>1)
    for bad_shape_t in (
        torch.zeros(1, 24, 4),
        torch.zeros(1, 24, 1, 1, 4, 4),
        torch.zeros(1, 16, 4, 4),
        torch.zeros(1, 24, 0, 4),
        torch.zeros(0, 24, 4, 4),
        torch.full((1, 24, 4, 4), float("nan")),
        torch.full((1, 24, 4, 4), float("inf")),
    ):
        with pytest.raises(ValueError):
            vae_img.decode(bad_shape_t)
        with pytest.raises(ValueError):
            vae_img.decode_tiled(bad_shape_t)
        with pytest.raises(ValueError):
            vae_img.decode_normalized_latents_to_pixels(bad_shape_t)

    for bad_out_sh in ((1, 24, 4), (1, 24, 1, 1, 4, 4), (1, 24, 0, 4), (0, 24, 4, 4), (1, 24, -2, 4)):
        with pytest.raises(ValueError):
            vae_img.decode_output_shape(bad_out_sh)

    z_t2 = torch.zeros(1, 24, 2, 4, 4)
    with pytest.raises(ValueError, match="T=1"):
        vae_img.decode(z_t2)
    with pytest.raises(ValueError, match="T=1"):
        vae_img.decode_tiled(z_t2)
    with pytest.raises(ValueError, match="T=1"):
        vae_img.decode_normalized_latents_to_pixels(z_t2)
    with pytest.raises(ValueError, match="T=1"):
        vae_img.encode(torch.zeros(1, 3, 2, 32, 32))

    # PH3ImageViT Python fallback: n_dim=3, rot_dim=48, fixed t = 2*(0.5/7)-1, no 17-frame repeat
    seen_t_ph3: list[int] = []
    rope_calls_ph3: list[dict[str, Any]] = []
    orig_fwd_ph3 = vae_ph3.decoder.forward_vit3d

    def _spy_fwd_ph3(z_clip: torch.Tensor, **kw: Any) -> torch.Tensor:
        seen_t_ph3.append(int(z_clip.shape[2]))
        return orig_fwd_ph3(z_clip, **kw)

    def _spy_rope_ph3(coords: torch.Tensor, *, rot_dim: int, theta: float = 100.0, n_dim: int = 3, dtype: Any = None) -> torch.Tensor:
        rope_calls_ph3.append({"coords": coords.detach().clone(), "rot_dim": rot_dim, "n_dim": n_dim})
        return orig_rope(coords, rot_dim=rot_dim, theta=theta, n_dim=n_dim, dtype=dtype)

    monkeypatch.setattr(vae_ph3.decoder, "forward_vit3d", _spy_fwd_ph3)
    monkeypatch.setattr(minimax_h3_vae, "build_nd_rope_table", _spy_rope_ph3)

    out_ph3_4d = vae_ph3.decode(z_4d).sample
    tiled_ph3_4d = vae_ph3.decode_tiled(z_4d, tile_x=2, tile_y=2, overlap=1).sample
    px_ph3_4d = vae_ph3.decode_normalized_latents_to_pixels(z_4d, clamp=True)
    assert out_ph3_4d.shape == (1, 3, 64, 64) and torch.isfinite(out_ph3_4d).all()
    assert tiled_ph3_4d.shape == (1, 3, 64, 64) and torch.isfinite(tiled_ph3_4d).all()
    assert px_ph3_4d.shape == (1, 3, 64, 64) and torch.isfinite(px_ph3_4d).all()
    assert all(t == 1 for t in seen_t_ph3)
    assert rope_calls_ph3 and all(rc["n_dim"] == 3 and rc["rot_dim"] == 48 for rc in rope_calls_ph3)
    exp_t = 2.0 * (0.5 / 7.0) - 1.0
    img_t_vals = rope_calls_ph3[0]["coords"][0, :-5, 0]
    assert torch.allclose(img_t_vals, torch.full_like(img_t_vals, exp_t), atol=1e-6)
    assert torch.allclose(rope_calls_ph3[0]["coords"][0, -5:, :], torch.zeros(5, 3), atol=1e-6)

    # FP16 proj_out FP32 lock + real torch.bfloat16 execution path for image_2d and ph3_image
    vae_img_f16 = QuantFuncMiniMaxH3VideoVAE.from_pretrained(img_ckpt, device="cpu", torch_dtype=torch.float16)
    vae_ph3_f16 = QuantFuncMiniMaxH3VideoVAE.from_pretrained(ph3_ckpt, device="cpu", torch_dtype=torch.float16)
    assert vae_img_f16.decoder._proj_out_keep_fp32 is True and vae_img_f16.decoder.proj_out.weight.dtype == torch.float32
    assert vae_ph3_f16.decoder._proj_out_keep_fp32 is True and vae_ph3_f16.decoder.proj_out.weight.dtype == torch.float32

    img_bf16_ckpt = _build_image_vae_checkpoint(
        tmp_path / "img_bf16.safetensors",
        variant="image_2d",
        has_encoder=True,
        pqc_ndim=4,
        qc_ndim=5,
        enc_conv_ndim=5,
        dense_dtype=torch.bfloat16,
    )
    ph3_bf16_ckpt = _build_image_vae_checkpoint(
        tmp_path / "ph3_bf16.safetensors",
        variant="ph3_image",
        dim=128,
        heads=2,
        ffn_dim=256,
        pqc_ndim=5,
        dense_dtype=torch.bfloat16,
    )
    vae_img_bf16 = QuantFuncMiniMaxH3VideoVAE.from_pretrained(img_bf16_ckpt, device="cpu", torch_dtype=torch.bfloat16)
    vae_ph3_bf16 = QuantFuncMiniMaxH3VideoVAE.from_pretrained(ph3_bf16_ckpt, device="cpu", torch_dtype=torch.bfloat16)
    assert vae_img_bf16.dtype == torch.bfloat16 and vae_ph3_bf16.dtype == torch.bfloat16
    assert vae_img_bf16.decoder.proj_out.weight.dtype == torch.bfloat16
    assert vae_ph3_bf16.decoder.proj_out.weight.dtype == torch.bfloat16
    z_4d_bf16 = torch.randn((1, 24, 4, 4), dtype=torch.bfloat16)
    for v_bf16 in (vae_img_bf16, vae_ph3_bf16):
        d_bf = v_bf16.decode(z_4d_bf16).sample
        t_bf = v_bf16.decode_tiled(z_4d_bf16, tile_x=2, tile_y=2, overlap=1).sample
        p_bf = v_bf16.decode_normalized_latents_to_pixels(z_4d_bf16, clamp=True)
        assert d_bf.shape == (1, 3, 64, 64) and d_bf.dtype == torch.bfloat16 and torch.isfinite(d_bf).all()
        assert t_bf.shape == (1, 3, 64, 64) and t_bf.dtype == torch.bfloat16 and torch.isfinite(t_bf).all()
        assert p_bf.shape == (1, 3, 64, 64) and p_bf.dtype == torch.float32 and torch.isfinite(p_bf).all()
    enc_bf = vae_img_bf16.encode(torch.zeros((1, 3, 32, 32), dtype=torch.bfloat16)).latent_dist.mode()
    assert enc_bf.shape == (1, 24, 1, 2, 2) and enc_bf.dtype == torch.bfloat16 and torch.isfinite(enc_bf).all()


# ── U38.4: Native routing, 4D normalization, no STILL_FRAME_SINGLE, Unsupported fallback ─


def test_native_routing_4d_no_still_flag_and_unsupported_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("QF_VAE_BACKEND", raising=False)
    # 25-symbol CAPI freeze check
    assert len(capi._CAPI_SIGNATURES) == 25
    assert len(capi._OPTIONAL_VAE_CAPI_SIGNATURES) == 11

    img_ckpt = _build_image_vae_checkpoint(
        tmp_path / "img_nat.safetensors",
        variant="image_2d",
        has_encoder=True,
        pqc_ndim=4,
        qc_ndim=5,
        enc_conv_ndim=5,
    )
    ph3_ckpt = _build_image_vae_checkpoint(
        tmp_path / "ph3_nat.safetensors", variant="ph3_image", dim=128, heads=2, ffn_dim=256, pqc_ndim=5
    )
    sol_ckpt, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "sol_nat.safetensors", arch="sol", num_layers=1, dim=64, heads=1, ffn_dim=128, convrot_groupsize=64
    )

    lib = _ImageAwareMockVaeEngineLib(raw_decode_value=0.375, rgb01_decode_value=0.625)
    loader._bind(lib)
    with monkeypatch.context() as mp:
        mp.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib)
        vae_img = QuantFuncMiniMaxH3VideoVAE.from_pretrained(img_ckpt, device="cuda", dtype="fp16")
        vae_ph3 = QuantFuncMiniMaxH3VideoVAE.from_pretrained(ph3_ckpt, device="cuda", dtype="fp16")
        vae_sol = QuantFuncMiniMaxH3VideoVAE.from_pretrained(sol_ckpt, device="cuda", dtype="fp16")

    try:
        assert len(lib.vae_created) == 0
        assert vae_img.ensure() is True
        assert vae_ph3.ensure() is True
        assert vae_sol.ensure() is True
        assert lib.vae_created[0]["config"]["vae_arch"] == "minimax_h3_image"
        assert lib.vae_created[1]["config"]["vae_arch"] == "minimax_ph3_image"
        assert lib.vae_created[2]["config"]["vae_arch"] == "minimax_h3_sol"
        for rec_created in lib.vae_created:
            assert rec_created["config"]["pinned_memory"] is False
            assert rec_created["config"]["offload_mode"] == "auto"
            assert rec_created["config"]["vram_budget_mb"] == 0

        # 4D decode(), decode_tiled(), decode_normalized_latents_to_pixels() for image_2d & ph3_image
        z_4d = torch.zeros((1, 24, 4, 4), dtype=torch.float16)
        for v in (vae_img, vae_ph3):
            out_dec = v.decode(z_4d).sample
            assert out_dec.shape == (1, 3, 64, 64)
            assert (lib.vae_decode_records[-1]["flags"] & capi.QF_VAE_FLAG_STILL_FRAME_SINGLE) == 0
            assert lib.vae_decode_records[-1]["dims"] == (1, 24, 1, 4, 4)

            out_tiled = v.decode_tiled(z_4d, tile_x=2, tile_y=2, overlap=1).sample
            assert out_tiled.shape == (1, 3, 64, 64)
            rec_t = lib.vae_decode_records[-1]
            assert (rec_t["flags"] & capi.QF_VAE_FLAG_STILL_FRAME_SINGLE) == 0
            assert (rec_t["tile_h"], rec_t["tile_w"], rec_t["tile_overlap"], rec_t["tile_t"]) == (2, 2, 1, 0)

            px_c = v.decode_normalized_latents_to_pixels(z_4d, clamp=True)
            assert px_c.shape == (1, 3, 64, 64) and px_c.dtype == torch.float32
            assert (lib.vae_decode_records[-1]["flags"] & capi.QF_VAE_FLAG_STILL_FRAME_SINGLE) == 0
            assert (lib.vae_decode_records[-1]["flags"] & capi.QF_VAE_FLAG_APPLY_LATENT_DENORM) != 0

            px_raw = v.decode_normalized_latents_to_pixels(z_4d, clamp=False)
            assert px_raw.shape == (1, 3, 64, 64) and px_raw.dtype == torch.float32

            # 5D T=1 preserves 5D output and also avoids STILL_FRAME_SINGLE
            out_5d = v.decode(z_4d.unsqueeze(2)).sample
            assert out_5d.shape == (1, 3, 1, 64, 64)
            assert (lib.vae_decode_records[-1]["flags"] & capi.QF_VAE_FLAG_STILL_FRAME_SINGLE) == 0

            # T > 1 fails closed before hitting C-API
            recs_before = len(lib.vae_decode_records)
            with pytest.raises(ValueError, match="T=1"):
                v.decode(torch.zeros((1, 24, 2, 4, 4), dtype=torch.float16))
            with pytest.raises(ValueError, match="T=1"):
                v.decode_tiled(torch.zeros((1, 24, 2, 4, 4), dtype=torch.float16))
            with pytest.raises(ValueError, match="T=1"):
                v.decode_normalized_latents_to_pixels(torch.zeros((1, 24, 2, 4, 4), dtype=torch.float16))
            assert len(lib.vae_decode_records) == recs_before

        # Lazy encoder on native image_2d
        with monkeypatch.context() as mp:
            _patch_cuda_to_for_cpu_fallback(mp)
            mp.setattr(vae_img, "_check_compute_supported", lambda _caller: None)
            enc_lat = vae_img.encode(torch.zeros((1, 3, 32, 32), dtype=torch.float16)).latent_dist.mode()
            assert enc_lat.shape == (1, 24, 1, 2, 2)
            assert vae_img.quant_conv is not None and tuple(vae_img.quant_conv.weight.shape) == (48, 48, 1, 1, 1)

        # Existing Video VAE (Sol) keeps STILL_FRAME_SINGLE on T=1 and rejects 4D
        assert vae_sol.decode(torch.zeros((1, 24, 1, 2, 2), dtype=torch.float16)).sample.shape == (1, 3, 1, 32, 32)
        assert (lib.vae_decode_records[-1]["flags"] & capi.QF_VAE_FLAG_STILL_FRAME_SINGLE) != 0
        with pytest.raises(ValueError, match="5D"):
            vae_sol.decode(z_4d)
    finally:
        vae_img.close()
        vae_ph3.close()
        vae_sol.close()

    # Old engine returning QF_ERR_UNSUPPORTED for minimax_h3_image / minimax_ph3_image -> auto fallback to PyTorch
    lib_old = _ImageAwareMockVaeEngineLib(unsupported_arches=("minimax_h3_image", "minimax_ph3_image"))
    loader._bind(lib_old)
    with monkeypatch.context() as mp:
        _patch_cuda_to_for_cpu_fallback(mp)
        mp.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib_old)
        fb_img = QuantFuncMiniMaxH3VideoVAE.from_pretrained(img_ckpt, device="cuda", dtype="fp32", backend="auto")
        fb_ph3 = QuantFuncMiniMaxH3VideoVAE.from_pretrained(ph3_ckpt, device="cuda", dtype="fp32", backend="auto")

        assert len(lib_old.vae_created) == 0
        assert fb_img.materialized is False and fb_ph3.materialized is False
        assert fb_img.tokens_chunk_size == 1 and fb_ph3.tokens_chunk_size == 1

        z_4d_f32 = torch.randn((1, 24, 4, 4), dtype=torch.float32)
        assert fb_img.decode(z_4d_f32).sample.shape == (1, 3, 64, 64)
        assert fb_img.backend == "python" and fb_img._native_handle is None and fb_img._native_device is None
        assert fb_img.decode_tiled(z_4d_f32, tile_x=2, tile_y=2, overlap=0).sample.shape == (1, 3, 64, 64)
        assert fb_img.decode_normalized_latents_to_pixels(z_4d_f32).shape == (1, 3, 64, 64)
        assert fb_ph3.decode(z_4d_f32).sample.shape == (1, 3, 64, 64)
        assert fb_ph3.backend == "python" and fb_ph3._native_handle is None and fb_ph3._native_device is None
        assert fb_ph3.decode_normalized_latents_to_pixels(z_4d_f32).shape == (1, 3, 64, 64)

        with pytest.raises(RuntimeError, match="minimax_h3_image"):
            QuantFuncMiniMaxH3VideoVAE.from_pretrained(img_ckpt, device="cuda", dtype="fp32", backend="native", lazy=False)
        with pytest.raises(RuntimeError, match="minimax_ph3_image"):
            QuantFuncMiniMaxH3VideoVAE.from_pretrained(ph3_ckpt, device="cuda", dtype="fp32", backend="native", lazy=False)
        fb_img_nat_lazy = QuantFuncMiniMaxH3VideoVAE.from_pretrained(img_ckpt, device="cuda", dtype="fp32", backend="native")
        with pytest.raises(RuntimeError, match="minimax_h3_image"):
            fb_img_nat_lazy.ensure()

    # Malicious float64 finite latents_mean=[1e40]*24 (FP32 overflow) & latents_std=[1e-46]*24 (FP32 underflow to 0.0)
    # must fail preflight BEFORE qf_vae_create for BOTH lazy=True and lazy=False!
    for idx_stat, bad_meta in enumerate(
        (
            {"latents_mean": [1e40] * 24},
            {"latents_std": [1e-46] * 24},
        )
    ):
        bad_stats_ckpt = _build_image_vae_checkpoint(
            tmp_path / f"img_bad_stats_{idx_stat}.safetensors",
            variant="image_2d",
            pqc_ndim=4,
            metadata_override=bad_meta,
            include_latents_stats_tensors=False,
        )
        for lazy_opt in (True, False):
            lib_leak = _ImageAwareMockVaeEngineLib()
            loader._bind(lib_leak)
            with monkeypatch.context() as mp:
                mp.setattr(minimax_h3_vae, "load_lib", lambda _lib=lib_leak, **_kw: _lib)
                with pytest.raises(ValueError):
                    QuantFuncMiniMaxH3VideoVAE.from_pretrained(
                        bad_stats_ckpt, device="cuda", dtype="fp16", lazy=lazy_opt
                    )
            assert len(lib_leak.vae_created) == 0
            assert len(lib_leak.vae_handles) == 0
            assert len(lib_leak.vae_destroyed) == 0


# ── Pipeline wiring with image_2d & ph3_image VAEs ──────────────────────────


def test_h3_image_pipeline_with_image_2d_and_ph3_vae(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PIL import Image

    xfm_ckpt = _make_h3_image_ckpt(tmp_path / "minimax_h3_image_xfm.safetensors", pdd_steps=6)
    img_vae_ckpt = _build_image_vae_checkpoint(
        tmp_path / "h3_img_vae.safetensors", variant="image_2d", has_encoder=True, pqc_ndim=4, qc_ndim=5, enc_conv_ndim=5
    )
    ph3_vae_ckpt = _build_image_vae_checkpoint(
        tmp_path / "ph3_img_vae.safetensors", variant="ph3_image", dim=128, heads=2, ffn_dim=256, pqc_ndim=5
    )

    for vae_p, expected_arch in ((img_vae_ckpt, "image_2d"), (ph3_vae_ckpt, "ph3_image")):
        lib = FakeQFLib()
        pipe = load_minimax_h3_image_pipeline(
            xfm_ckpt,
            vae_path=vae_p,
            torch_dtype=torch.float32,
            lib=lib,
        )
        try:
            assert isinstance(pipe.vae, QuantFuncMiniMaxH3VideoVAE)
            assert pipe.vae.arch == expected_arch
            out = pipe(
                prompt_embeds=torch.randn((1, 6, 5120), dtype=torch.float32),
                width=64,
                height=64,
                output_type="pil",
            )
            assert out.images[0].size == (64, 64)
            if expected_arch == "image_2d":
                ref_pil = Image.new("RGB", (64, 64), color=(100, 150, 200))
                out_edit = pipe(
                    prompt_embeds=torch.randn((1, 6, 5120), dtype=torch.float32),
                    image=ref_pil,
                    width=64,
                    height=64,
                    output_type="pt",
                )
                assert out_edit.images.shape == (1, 3, 64, 64)
                assert torch.isfinite(out_edit.images).all()
        finally:
            pipe.transformer.close()

    # Reject flux2 VAE via vae_path and ensure created transformer is cleaned up
    flux2_ckpt = tmp_path / "flux2_pipe.safetensors"
    st_save_file({"decoder.up_blocks.0.resnets.0.conv1.weight": torch.zeros(4, 4, 3, 3)}, str(flux2_ckpt))
    lib_fail = FakeQFLib()
    with pytest.raises(ValueError, match="AutoencoderKLFlux2"):
        load_minimax_h3_image_pipeline(xfm_ckpt, vae_path=flux2_ckpt, torch_dtype=torch.float32, lib=lib_fail)
    assert len(lib_fail.destroyed) == len(lib_fail.created_configs)

    # Verify load_minimax_h3_image_pipeline forwards CUDA device to VAE when transformer resolves to CUDA
    seen_vae_kwargs: list[dict[str, Any]] = []
    stub_vae = QuantFuncMiniMaxH3VideoVAE.from_pretrained(img_vae_ckpt, device="cpu")

    class _StubCDLL(ctypes.CDLL):
        def __init__(self) -> None:
            self._handle = 0

    fake_xfm = SimpleNamespace(
        _is_quantfunc_transformer=True,
        _lib=_StubCDLL(),
        _device_id=1,
        device=torch.device("cpu"),
        end_session_if_open=lambda: (False, True),
    )
    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: True)
        mp.setattr(
            minimax_h3_vae.QuantFuncMiniMaxH3VideoVAE,
            "from_pretrained",
            classmethod(lambda cls, path, **kw: seen_vae_kwargs.append(dict(kw)) or stub_vae),
        )
        pipe_cu = h3_img_pipe_mod.load_minimax_h3_image_pipeline(
            xfm_ckpt,
            transformer=fake_xfm,
            vae_path=img_vae_ckpt,
            torch_dtype=torch.bfloat16,
            attach_hooks=False,
            scheduler=None,
        )
        assert pipe_cu.vae is stub_vae
    assert seen_vae_kwargs and seen_vae_kwargs[0]["device"] == torch.device("cuda:1")

    # Failure paths after created_transformer & created_vae must clean up newly created handles
    # for both vae_lazy=True (closed with 0 native creates/destroys) and vae_lazy=False (1 native destroy).
    orig_vae_close = QuantFuncMiniMaxH3VideoVAE.close
    for vae_lazy_opt in (True, False):
        for extra_fail_kw in (
            {"unknown_kw": 1},
            {"offload_mode": "invalid_mode"},
        ):
            lib_pipe_fail = _ImageAwareMockVaeEngineLib()
            loader._bind(lib_pipe_fail)
            closed_vaes: list[QuantFuncMiniMaxH3VideoVAE] = []

            def _spy_close(
                self_vae: QuantFuncMiniMaxH3VideoVAE,
                _closed: list[QuantFuncMiniMaxH3VideoVAE] = closed_vaes,
            ) -> None:
                _closed.append(self_vae)
                orig_vae_close(self_vae)

            with monkeypatch.context() as mp:
                mp.setattr(torch.cuda, "is_available", lambda: True)
                mp.setattr(h3_img_pipe_mod, "resolve_pipeline_execution_device", lambda _xfm: torch.device("cuda:0"))
                mp.setattr(minimax_h3_vae, "load_lib", lambda _lib=lib_pipe_fail, **_kw: _lib)
                mp.setattr(QuantFuncMiniMaxH3VideoVAE, "close", _spy_close)
                with pytest.raises(ValueError):
                    load_minimax_h3_image_pipeline(
                        xfm_ckpt,
                        vae_path=img_vae_ckpt,
                        vae_lazy=vae_lazy_opt,
                        torch_dtype=torch.float16,
                        lib=lib_pipe_fail,
                        **extra_fail_kw,
                    )
            assert len(lib_pipe_fail.created_configs) == 1
            assert len(lib_pipe_fail.destroyed) == 1
            assert len(lib_pipe_fail.vae_handles) == 0
            assert len(closed_vaes) == 1
            assert closed_vaes[0]._native_handle is not None and closed_vaes[0]._native_handle._is_closed()
            if vae_lazy_opt:
                assert len(lib_pipe_fail.vae_created) == 0
                assert len(lib_pipe_fail.vae_destroyed) == 0
            else:
                assert len(lib_pipe_fail.vae_created) == 1
                assert len(lib_pipe_fail.vae_destroyed) == 1

    # resolve_pipeline_execution_device throwing must also destroy newly created transformer
    lib_dev_fail = _ImageAwareMockVaeEngineLib()
    with monkeypatch.context() as mp:
        mp.setattr(
            h3_img_pipe_mod,
            "resolve_pipeline_execution_device",
            lambda _xfm: (_ for _ in ()).throw(RuntimeError("boom exec device")),
        )
        with pytest.raises(RuntimeError, match="boom exec device"):
            load_minimax_h3_image_pipeline(
                xfm_ckpt,
                vae_path=img_vae_ckpt,
                torch_dtype=torch.float32,
                lib=lib_dev_fail,
            )
    assert len(lib_dev_fail.created_configs) == 1 and len(lib_dev_fail.destroyed) == 1
    assert len(lib_dev_fail.vae_handles) == 0

    # Caller-provided transformer must NEVER be closed when post-VAE step fails, while newly created VAE IS closed
    ext_close_calls = 0

    class _ExternalTransformer:
        device = torch.device("cuda:0")

        def close(self) -> None:
            nonlocal ext_close_calls
            ext_close_calls += 1

    for vae_lazy_opt in (True, False):
        lib_ext_xfm = _ImageAwareMockVaeEngineLib()
        loader._bind(lib_ext_xfm)
        closed_ext_vaes: list[QuantFuncMiniMaxH3VideoVAE] = []

        def _spy_ext_close(
            self_vae: QuantFuncMiniMaxH3VideoVAE,
            _closed: list[QuantFuncMiniMaxH3VideoVAE] = closed_ext_vaes,
        ) -> None:
            _closed.append(self_vae)
            orig_vae_close(self_vae)

        with monkeypatch.context() as mp:
            mp.setattr(torch.cuda, "is_available", lambda: True)
            mp.setattr(minimax_h3_vae, "load_lib", lambda _lib=lib_ext_xfm, **_kw: _lib)
            mp.setattr(QuantFuncMiniMaxH3VideoVAE, "close", _spy_ext_close)
            with pytest.raises(ValueError, match="unsupported kwargs"):
                load_minimax_h3_image_pipeline(
                    xfm_ckpt,
                    transformer=_ExternalTransformer(),
                    vae_path=img_vae_ckpt,
                    vae_lazy=vae_lazy_opt,
                    torch_dtype=torch.float16,
                    unknown_kw=1,
                )
        assert ext_close_calls == 0
        assert len(lib_ext_xfm.vae_handles) == 0
        assert len(closed_ext_vaes) == 1
        assert closed_ext_vaes[0]._native_handle is not None and closed_ext_vaes[0]._native_handle._is_closed()
        if vae_lazy_opt:
            assert len(lib_ext_xfm.vae_created) == 0 and len(lib_ext_xfm.vae_destroyed) == 0
        else:
            assert len(lib_ext_xfm.vae_created) == 1 and len(lib_ext_xfm.vae_destroyed) == 1

    # Caller-provided vae must NEVER be closed when post-init fails, while newly created transformer IS closed
    ext_vae_close_calls = 0

    class _ExternalVae:
        def close(self) -> None:
            nonlocal ext_vae_close_calls
            ext_vae_close_calls += 1

    lib_ext_vae = FakeQFLib()
    with pytest.raises(ValueError, match="unsupported kwargs"):
        load_minimax_h3_image_pipeline(
            xfm_ckpt,
            vae=_ExternalVae(),
            torch_dtype=torch.float32,
            lib=lib_ext_vae,
            unknown_kw=1,
        )
    assert ext_vae_close_calls == 0
    assert len(lib_ext_vae.created_configs) == 1 and len(lib_ext_vae.destroyed) == 1


# ── M20: Real mutation verification arms (every rule MUST turn RED!) ─────────


def test_m20_image_vae_mutations_turn_red(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    img_ckpt = _build_image_vae_checkpoint(
        tmp_path / "m20_img.safetensors",
        variant="image_2d",
        has_encoder=True,
        pqc_ndim=4,
        qc_ndim=5,
        enc_conv_ndim=5,
        metadata_override={"vae_clip_length": 17, "vae_token_drop": 3, "source_config": {"vae_ratio_t": 1}},
    )
    ph3_ckpt = _build_image_vae_checkpoint(tmp_path / "m20_ph3.safetensors", variant="ph3_image", pqc_ndim=5)
    vae_img = QuantFuncMiniMaxH3VideoVAE.from_pretrained(img_ckpt, device="cpu")
    vae_ph3 = QuantFuncMiniMaxH3VideoVAE.from_pretrained(ph3_ckpt, device="cpu")
    z_4d = torch.randn(1, 24, 2, 2)

    # M20(a): Dropping token_drop=0 in decode_output_shape yields frames=-2 instead of 1 -> RED!
    assert vae_img.decode_output_shape((1, 24, 1, 64, 64))[2] == 1
    dos_src = textwrap.dedent(inspect.getsource(QuantFuncMiniMaxH3VideoVAE.decode_output_shape))
    mut_dos_src = dos_src.replace(
        "token_drop = 0 if self.vae_ratio_t == 1 else self.token_drop",
        "token_drop = 3",
        1,
    )
    assert mut_dos_src != dos_src
    ns_dos: dict[str, Any] = {}
    exec(mut_dos_src, minimax_h3_vae.__dict__, ns_dos)
    with monkeypatch.context() as mp:
        mp.setattr(QuantFuncMiniMaxH3VideoVAE, "decode_output_shape", ns_dos["decode_output_shape"])
        assert vae_img.decode_output_shape((1, 24, 1, 64, 64))[2] == -2
        with pytest.raises(AssertionError):
            assert vae_img.decode_output_shape((1, 24, 1, 64, 64))[2] == 1

    # M20(b): Removing 17-frame repeat skip in image decode repeats t_len to 17 -> RED!
    dec_v3d_src = textwrap.dedent(inspect.getsource(QuantFuncMiniMaxH3VideoVAE._decode_vit3d))
    mut_v3d_src = dec_v3d_src.replace("if self._is_image_vae:", "if False:", 1)
    assert mut_v3d_src != dec_v3d_src
    ns_v3d: dict[str, Any] = {}
    exec(mut_v3d_src, minimax_h3_vae.__dict__, ns_v3d)
    seen_t: list[int] = []
    orig_fwd = vae_img.decoder.forward_vit3d
    with monkeypatch.context() as mp:
        mp.setattr(vae_img, "tokens_chunk_size", 17)
        mp.setattr(vae_img.decoder, "forward_vit3d", lambda zc, **kw: seen_t.append(int(zc.shape[2])) or orig_fwd(zc, **kw))
        vae_img.decode(z_4d)
        assert seen_t == [1]
        seen_t.clear()
        mp.setattr(QuantFuncMiniMaxH3VideoVAE, "_decode_vit3d", ns_v3d["_decode_vit3d"])
        with pytest.raises(ValueError, match="requires T=1, got T=17"):
            vae_img.decode(z_4d)
        assert seen_t == [17]

    # M20(c): Dropping 4D post_quant_conv unsqueeze(2) fails Conv3d -> RED!
    with monkeypatch.context() as mp:
        mp.setattr(vae_img.post_quant_conv, "weight", nn.Parameter(torch.eye(24).view(24, 24, 1, 1), requires_grad=False))
        with pytest.raises(RuntimeError):
            vae_img.decode(z_4d)

    # M20(d): Setting QF_VAE_FLAG_STILL_FRAME_SINGLE on image_2d native decode -> RED!
    lib = _ImageAwareMockVaeEngineLib()
    loader._bind(lib)
    with monkeypatch.context() as mp:
        mp.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib)
        vae_nat = QuantFuncMiniMaxH3VideoVAE.from_pretrained(img_ckpt, device="cuda", dtype="fp16")
    try:
        nat_src = textwrap.dedent(inspect.getsource(QuantFuncMiniMaxH3VideoVAE._decode_native))
        mut_nat_src = nat_src.replace(
            "if int(z_in.shape[2]) == 1 and not self._is_image_vae:",
            "if int(z_in.shape[2]) == 1:",
            1,
        )
        assert mut_nat_src != nat_src
        ns_nat: dict[str, Any] = {}
        exec(mut_nat_src, minimax_h3_vae.__dict__, ns_nat)
        with monkeypatch.context() as mp:
            mp.setattr(QuantFuncMiniMaxH3VideoVAE, "_decode_native", ns_nat["_decode_native"])
            vae_nat.decode(z_4d.half())
            with pytest.raises(AssertionError):
                assert (lib.vae_decode_records[-1]["flags"] & capi.QF_VAE_FLAG_STILL_FRAME_SINGLE) == 0
    finally:
        vae_nat.close()

    # M20(e): Mutating PH3ImageViT fixed t to 0.0 triggers mismatch -> RED!
    rope_t: list[torch.Tensor] = []
    orig_rope = quant_ops.build_nd_rope_table
    with monkeypatch.context() as mp:
        mp.setattr(minimax_h3_vae, "_PH3_FIXED_T_COORD", 0.0)
        mp.setattr(
            minimax_h3_vae,
            "build_nd_rope_table",
            lambda coords, **kw: rope_t.append(coords[0, :-5, 0].clone()) or orig_rope(coords, **kw),
        )
        vae_ph3.decode(z_4d)
    exp_t = 2.0 * (0.5 / 7.0) - 1.0
    with pytest.raises(AssertionError):
        assert torch.allclose(rope_t[0], torch.full_like(rope_t[0], exp_t), atol=1e-6)


# ── Hygiene check on touched image-VAE files ─────────────────────────────────


def test_zero_forbidden_terms_in_w43_files() -> None:
    forbidden = (
        ("competitor token", re.compile(r"\bt" + "ela" + r"\b", re.IGNORECASE)),
        ("non-4SM token", re.compile(r"\bSM(?:" + "80|90|100|103" + r")\b", re.IGNORECASE)),
        ("cloud GPU brand", re.compile(r"\b(?:" + "|".join(("A" + "100", "H" + "100", "B" + "200")) + r")\b", re.IGNORECASE)),
        ("legacy quant token", re.compile("sv" + "dq", re.IGNORECASE)),
        ("cloud client token", re.compile("QuantFunc" + "CloudClient")),
        ("comfy token", re.compile("comfy" + "ui", re.IGNORECASE)),
    )
    targets = (
        REPO_ROOT / "quantfunc" / "models" / "minimax_h3_vae.py",
        REPO_ROOT / "quantfunc" / "pipelines" / "minimax_h3_image.py",
        Path(__file__).resolve(),
    )
    for path in targets:
        text = path.read_text(encoding="utf-8")
        for label, pat in forbidden:
            assert pat.search(text) is None, f"Forbidden {label} found in {path.relative_to(REPO_ROOT)}"
