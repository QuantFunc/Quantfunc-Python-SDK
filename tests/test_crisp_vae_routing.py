"""Track 11C U18 + progressive.py BF16 .numpy() regression tests for QuantFunc Python SDK."""

from __future__ import annotations

import dataclasses
import json
import struct
import tempfile
import types
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import torch

from quantfunc._enhance.progressive import _as_contiguous_f32_array
from quantfunc.native.errors import UnsupportedError
from quantfunc.models._h3_vae import header_probe as hp
from quantfunc.models._h3_vae.video_vae import QuantFuncMiniMaxH3VideoVAE
from quantfunc.models.vae import detect_fast_vae_checkpoint, load_vae


def _write_header_safetensors(path: Path, entries: dict, metadata: dict | None = None) -> Path:
    dtype_sizes = {"F32": 4, "F16": 2, "BF16": 2, "I8": 1, "U8": 1}
    header: dict = {}
    if metadata is not None:
        header["__metadata__"] = dict(metadata)
    payload_chunks = []
    offset = 0
    real_read_suffixes = (".comfy_quant", ".weight_scale")
    real_read_names = ("latents_mean", "latents_std")
    for k, spec in entries.items():
        dt, shape = spec[0], list(spec[1])
        raw_override = spec[2] if len(spec) > 2 else None
        if raw_override is not None:
            raw = raw_override
            header[k] = {"dtype": dt, "shape": shape, "data_offsets": [offset, offset + len(raw)]}
            payload_chunks.append(raw)
            offset += len(raw)
        else:
            n = 1
            for d in shape:
                n *= int(d)
            nbytes = n * dtype_sizes[dt]
            if k.endswith(real_read_suffixes) or k in real_read_names:
                raw = struct.pack("<" + "f" * n, *([1.0] * n)) if dt == "F32" else (b"\x00" * nbytes)
                header[k] = {"dtype": dt, "shape": shape, "data_offsets": [offset, offset + len(raw)]}
                payload_chunks.append(raw)
                offset += len(raw)
            else:
                header[k] = {"dtype": dt, "shape": shape, "data_offsets": [offset, offset + nbytes]}
                payload_chunks.append(nbytes)
                offset += nbytes
    hbytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(hbytes)))
        fh.write(hbytes)
        base_off = 8 + len(hbytes)
        cur = 0
        for ch in payload_chunks:
            if isinstance(ch, (bytes, bytearray)):
                fh.seek(base_off + cur)
                fh.write(ch)
                cur += len(ch)
            else:
                cur += int(ch)
        fh.truncate(base_off + cur)
    return path


def _build_sol_base_entries(
    *,
    dec_prefix: str = "",
    num_layers: int = 24,
    with_encoder: bool = False,
    int8_convrot: bool = False,
    pqc_shape: tuple[int, ...] | None = None,
) -> dict:
    entries: dict = {
        f"{dec_prefix}x_embedder.weight": ("BF16", (2048, 24)),
        f"{dec_prefix}x_embedder.bias": ("BF16", (2048,)),
        f"{dec_prefix}norm_out.weight": ("F32", (2048,)),
        f"{dec_prefix}norm_out.bias": ("F32", (2048,)),
        f"{dec_prefix}proj_out.weight": ("BF16", (3072, 2048)),
        f"{dec_prefix}proj_out.bias": ("BF16", (3072,)),
    }
    eff_pqc = pqc_shape if pqc_shape is not None else ((24, 24, 1, 1, 1) if with_encoder else (24, 24))
    entries[f"{dec_prefix}post_quant_conv.weight"] = ("BF16", eff_pqc)
    entries[f"{dec_prefix}post_quant_conv.bias"] = ("BF16", (24,))
    cq_bytes = json.dumps({"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}).encode("utf-8")
    for i in range(num_layers):
        bp = f"{dec_prefix}blocks.{i}."
        for v in ("norm1.weight", "norm2.weight", "scale1", "scale2"):
            entries[bp + v] = ("F32", (2048,))
        for rel, eo, ei in (
            ("attn.to_qkv", 6144, 2048),
            ("attn.to_out", 2048, 2048),
            ("ff.w1", 16384, 2048),
            ("ff.w2", 2048, 8192),
        ):
            base = bp + rel
            entries[f"{base}.bias"] = ("BF16", (eo,))
            if int8_convrot:
                entries[f"{base}.weight"] = ("I8", (eo, ei))
                entries[f"{base}.weight_scale"] = ("F32", (eo, 1))
                entries[f"{base}.comfy_quant"] = ("U8", (len(cq_bytes),), cq_bytes)
            else:
                entries[f"{base}.weight"] = ("BF16", (eo, ei))
    if with_encoder:
        entries["encoder.conv_in.weight"] = ("F32", (128, 3, 3, 3, 3))
        for lvl, mult in enumerate((1, 2, 2, 4, 4, 8)):
            out_c = 128 * mult
            for blk in range(2):
                entries[f"encoder.down.{lvl}.block.{blk}.conv1.weight"] = ("F32", (out_c, out_c, 3, 3, 3))
        entries["encoder.conv_out.weight"] = ("F32", (48, 1024, 3, 3, 3))
        entries["quant_conv.weight"] = ("F32", (48, 48, 1, 1, 1))
        entries["quant_conv.bias"] = ("F32", (48,))
        entries["latents_mean"] = ("F32", (24,))
        entries["latents_std"] = ("F32", (24,))
    return entries


# Independent hardcoded CrispVAE head tensor spec (never copied from production hp._CRISP_EXPECTED_TENSORS).
_CRISP_META_NS = "te" + "la" + "."
_INDEPENDENT_CRISP_TENSORS: dict[str, tuple[str, tuple[int, ...]]] = {
    "anchor.k_proj.weight": ("BF16", (256, 2048)),
    "anchor.query": ("F32", (4, 64)),
    "anchor.proj.weight": ("BF16", (512, 6144)),
    "anchor.proj.bias": ("BF16", (512,)),
    "anchor.convs.0.weight": ("BF16", (512, 512, 3, 3)),
    "anchor.convs.0.bias": ("BF16", (512,)),
    "anchor.norms.0.weight": ("F32", (512,)),
    "anchor.norms.0.bias": ("F32", (512,)),
    "anchor.convs.1.weight": ("BF16", (512, 512, 3, 3)),
    "anchor.convs.1.bias": ("BF16", (512,)),
    "anchor.norms.1.weight": ("F32", (512,)),
    "anchor.norms.1.bias": ("F32", (512,)),
    "anchor.convs.2.weight": ("BF16", (512, 512, 3, 3)),
    "anchor.convs.2.bias": ("BF16", (512,)),
    "anchor.norms.2.weight": ("F32", (512,)),
    "anchor.norms.2.bias": ("F32", (512,)),
    "tap_gate.0.weight": ("BF16", (512, 2560)),
    "tap_gate.0.bias": ("BF16", (512,)),
    "tap_up.0.weight": ("BF16", (2048, 512)),
    "tap_up.0.bias": ("BF16", (2048,)),
    "tap_gate.1.weight": ("BF16", (512, 2560)),
    "tap_gate.1.bias": ("BF16", (512,)),
    "tap_up.1.weight": ("BF16", (2048, 512)),
    "tap_up.1.bias": ("BF16", (2048,)),
    "detail.detail_in.weight": ("BF16", (3072, 2048)),
    "detail.detail_in.bias": ("BF16", (3072,)),
    "detail.rgb_q_proj.weight": ("BF16", (48, 3, 1, 1)),
    "detail.rgb_q_proj.bias": ("BF16", (48,)),
    "detail.q_blocks.0.conv.weight": ("BF16", (48, 48, 3, 3)),
    "detail.q_blocks.0.conv.bias": ("BF16", (48,)),
    "detail.q_blocks.0.tconv.mix.weight": ("BF16", (48, 144, 1, 1)),
    "detail.q_blocks.0.tconv.mix.bias": ("BF16", (48,)),
    "detail.q_blocks.0.norm.weight": ("F32", (48,)),
    "detail.q_blocks.0.norm.bias": ("F32", (48,)),
    "detail.q_blocks.1.conv.weight": ("BF16", (48, 48, 3, 3)),
    "detail.q_blocks.1.conv.bias": ("BF16", (48,)),
    "detail.q_blocks.1.tconv.mix.weight": ("BF16", (48, 144, 1, 1)),
    "detail.q_blocks.1.tconv.mix.bias": ("BF16", (48,)),
    "detail.q_blocks.1.norm.weight": ("F32", (48,)),
    "detail.q_blocks.1.norm.bias": ("F32", (48,)),
    "detail.q_blocks.2.conv.weight": ("BF16", (48, 48, 3, 3)),
    "detail.q_blocks.2.conv.bias": ("BF16", (48,)),
    "detail.q_blocks.2.tconv.mix.weight": ("BF16", (48, 144, 1, 1)),
    "detail.q_blocks.2.tconv.mix.bias": ("BF16", (48,)),
    "detail.q_blocks.2.norm.weight": ("F32", (48,)),
    "detail.q_blocks.2.norm.bias": ("F32", (48,)),
    "detail.q_blocks.3.conv.weight": ("BF16", (48, 48, 3, 3)),
    "detail.q_blocks.3.conv.bias": ("BF16", (48,)),
    "detail.q_blocks.3.tconv.mix.weight": ("BF16", (48, 144, 1, 1)),
    "detail.q_blocks.3.tconv.mix.bias": ("BF16", (48,)),
    "detail.q_blocks.3.norm.weight": ("F32", (48,)),
    "detail.q_blocks.3.norm.bias": ("F32", (48,)),
    "detail.up_h.weight": ("BF16", (96, 48, 1, 1)),
    "detail.up_h.bias": ("BF16", (96,)),
    "detail.rgb_h_proj.weight": ("BF16", (24, 3, 1, 1)),
    "detail.rgb_h_proj.bias": ("BF16", (24,)),
    "detail.h_blocks.0.conv.weight": ("BF16", (24, 24, 3, 3)),
    "detail.h_blocks.0.conv.bias": ("BF16", (24,)),
    "detail.h_blocks.0.tconv.mix.weight": ("BF16", (24, 72, 1, 1)),
    "detail.h_blocks.0.tconv.mix.bias": ("BF16", (24,)),
    "detail.h_blocks.0.norm.weight": ("F32", (24,)),
    "detail.h_blocks.0.norm.bias": ("F32", (24,)),
    "detail.h_blocks.1.conv.weight": ("BF16", (24, 24, 3, 3)),
    "detail.h_blocks.1.conv.bias": ("BF16", (24,)),
    "detail.h_blocks.1.tconv.mix.weight": ("BF16", (24, 72, 1, 1)),
    "detail.h_blocks.1.tconv.mix.bias": ("BF16", (24,)),
    "detail.h_blocks.1.norm.weight": ("F32", (24,)),
    "detail.h_blocks.1.norm.bias": ("F32", (24,)),
    "detail.up_f.weight": ("BF16", (64, 24, 1, 1)),
    "detail.up_f.bias": ("BF16", (64,)),
    "detail.rgb_f_proj.weight": ("BF16", (16, 3, 1, 1)),
    "detail.rgb_f_proj.bias": ("BF16", (16,)),
    "detail.f_blocks.0.dw.weight": ("BF16", (16, 1, 3, 3)),
    "detail.f_blocks.0.dw.bias": ("BF16", (16,)),
    "detail.f_blocks.0.tdw.w": ("F32", (3, 16, 1, 1)),
    "detail.f_blocks.0.pw1.weight": ("BF16", (32, 16, 1, 1)),
    "detail.f_blocks.0.pw1.bias": ("BF16", (32,)),
    "detail.f_blocks.0.pw2.weight": ("BF16", (16, 32, 1, 1)),
    "detail.f_blocks.0.pw2.bias": ("BF16", (16,)),
    "detail.out_conv.weight": ("BF16", (3, 16, 3, 3)),
    "detail.out_conv.bias": ("BF16", (3,)),
}


def _build_crisp_entries(
    *,
    dec_prefix: str = "",
    with_encoder: bool = False,
    int8_convrot: bool = False,
    pqc_shape: tuple[int, ...] | None = None,
) -> tuple[dict, dict]:
    entries = _build_sol_base_entries(
        dec_prefix=dec_prefix,
        num_layers=24,
        with_encoder=with_encoder,
        int8_convrot=int8_convrot,
        pqc_shape=pqc_shape,
    )
    for rk, (dt, sh) in _INDEPENDENT_CRISP_TENSORS.items():
        entries[f"{dec_prefix}{rk}"] = (dt, sh)
    meta = {
        f"{_CRISP_META_NS}arch": "h3_perceiver_fast_vae",
        f"{_CRISP_META_NS}num_layers": "24",
        f"{_CRISP_META_NS}tap_at": "20",
        f"{_CRISP_META_NS}q_dil": "1,1,2,4",
        f"{_CRISP_META_NS}f_depth": "1",
        f"{_CRISP_META_NS}use_anchor": "1",
        f"{_CRISP_META_NS}use_detail": "1",
    }
    if with_encoder:
        meta[f"{_CRISP_META_NS}has_encoder"] = "1"
    return entries, meta


def test_u18_four_crisp_variants_routing_and_plain_h3_compat(tmp_path: Path):
    assert hp._ARCH_TO_NATIVE_VAE_ARCH["crisp"] == "minimax_h3_crisp"
    for name, pfx, with_enc, is_i8 in (
        ("bf16", "", False, False),
        ("int8_convrot", "", False, True),
        ("enc_bf16", "", True, False),
        ("enc_int8_convrot", "", True, True),
        ("dec_prefix_bf16", "decoder.", False, False),
    ):
        entries, meta = _build_crisp_entries(dec_prefix=pfx, with_encoder=with_enc, int8_convrot=is_i8)
        p = _write_header_safetensors(tmp_path / f"crisp_{name}.safetensors", entries, meta)
        info = hp.detect_minimax_h3_vae_checkpoint(p)
        assert info.arch == "crisp", name
        assert info.requires_native is True, name
        assert info.has_encoder is with_enc, name
        assert info.quant == ("int8_convrot" if is_i8 else "dense"), name

        finfo = detect_fast_vae_checkpoint(p)
        assert finfo.family == "h3", name
        assert finfo.arch == "minimax_h3_crisp", name
        assert finfo.has_encoder is with_enc, name

    # Backward compatibility: non-Crisp Sol H3 still detects as arch="minimax_h3" in detect_fast_vae_checkpoint
    plain_p = _write_header_safetensors(tmp_path / "plain_sol.safetensors", _build_sol_base_entries(num_layers=4))
    assert hp.detect_minimax_h3_vae_checkpoint(plain_p).arch == "sol"
    assert detect_fast_vae_checkpoint(plain_p).arch == "minimax_h3"


def test_u18_crisp_fail_closed_rejection_matrix(tmp_path: Path):
    bad_cases: list[tuple[str, dict, dict]] = []
    e, m = _build_crisp_entries()
    del e["anchor.query"]
    bad_cases.append(("missing_head_tensor", e, m))

    e, m = _build_crisp_entries()
    e["tap_up.2.weight"] = ("BF16", (2048, 512))
    bad_cases.append(("extra_crisp_key", e, m))

    e, m = _build_crisp_entries()
    e["anchor.proj.comfy_quant"] = ("U8", (2,), b"{}")
    bad_cases.append(("quant_on_head_cq", e, m))

    e, m = _build_crisp_entries()
    e["detail.detail_in.weight_scale"] = ("F32", (3072, 1))
    bad_cases.append(("quant_on_head_scale", e, m))

    e, m = _build_crisp_entries()
    e["anchor.proj.qweight"] = ("I8", (2048, 512))
    bad_cases.append(("quant_on_head_qweight", e, m))

    e, m = _build_crisp_entries()
    e["detail.up_h.weight_scale_2"] = ("F32", (1,))
    bad_cases.append(("quant_on_head_scale2", e, m))

    e, m = _build_crisp_entries()
    e["tap_gate.0.input_scale"] = ("F32", (1,))
    bad_cases.append(("quant_on_head_input_scale", e, m))

    # Non-float Crisp head tensor dtype (keep exact legal shape [512, 6144] so dtype guard is isolated!)
    e, m = _build_crisp_entries()
    e["anchor.proj.weight"] = ("I8", (512, 6144))
    bad_cases.append(("head_non_float_dtype", e, m))

    e, m = _build_crisp_entries(pqc_shape=(24, 24, 1, 1))
    bad_cases.append(("pqc_4d", e, m))

    e, m = _build_crisp_entries(with_encoder=True)
    e["quant_conv.weight"] = ("F32", (48, 48, 1, 1))
    bad_cases.append(("qc_4d", e, m))

    e, m = _build_crisp_entries()
    del e["post_quant_conv.weight"]
    bad_cases.append(("pqc_missing", e, m))

    e, m = _build_crisp_entries()
    del m[f"{_CRISP_META_NS}arch"]
    bad_cases.append(("missing_crisp_arch", e, m))

    # True Mixed Sealed + Crisp headers (no plaintext blocks.*, satisfies _is_sealed_h3_video_vae_header == True):
    # MUST NOT be preempted as sealed_h3 / minimax_h3_sealed; MUST fail closed in both detectors!
    sealed_base_entries = {
        "encoder.conv_in.weight": ("F32", (128, 3, 3, 3, 3)),
        "encoder.down.0.block.0.conv1.weight": ("F32", (128, 128, 3, 3, 3)),
        "encoder.conv_out.weight": ("F32", (48, 1024, 3, 3, 3)),
    }
    sealed_base_meta = {
        "quantfunc_metadata_kv": "sealed_v2_stub_blob",
        "quantfunc_model_id": "minimax_h3_vae_test",
    }
    e_mix_meta = dict(sealed_base_entries)
    m_mix_meta = {**sealed_base_meta, f"{_CRISP_META_NS}arch": "h3_perceiver_fast_vae"}
    hdr_mix_meta = {k: {"dtype": v[0], "shape": list(v[1])} for k, v in e_mix_meta.items()}
    assert hp._is_sealed_h3_video_vae_header(m_mix_meta, hdr_mix_meta) is True
    assert hp._has_crisp_vae_signature(m_mix_meta, hdr_mix_meta) is True
    bad_cases.append(("mixed_sealed_and_crisp_meta", e_mix_meta, m_mix_meta))

    e_mix_ten = {**sealed_base_entries, "anchor.query": ("F32", (4, 64))}
    m_mix_ten = dict(sealed_base_meta)
    hdr_mix_ten = {k: {"dtype": v[0], "shape": list(v[1])} for k, v in e_mix_ten.items()}
    assert hp._is_sealed_h3_video_vae_header(m_mix_ten, hdr_mix_ten) is True
    assert hp._has_crisp_vae_signature(m_mix_ten, hdr_mix_ten) is True
    bad_cases.append(("mixed_sealed_and_crisp_tensor", e_mix_ten, m_mix_ten))

    for tag, k, v in (
        ("bad_arch", f"{_CRISP_META_NS}arch", "wrong_arch"),
        ("bad_tap_at", f"{_CRISP_META_NS}tap_at", "19"),
        ("bad_tap_at_str", f"{_CRISP_META_NS}tap_at", "abc"),
        ("bad_tap_at_zero", f"{_CRISP_META_NS}tap_at", "0"),
        ("bad_tap_at_unicode", f"{_CRISP_META_NS}tap_at", "\u00b2"),
        ("bad_q_dil", f"{_CRISP_META_NS}q_dil", "1,2,4"),
        ("bad_f_depth", f"{_CRISP_META_NS}f_depth", "2"),
        ("bad_use_anchor", f"{_CRISP_META_NS}use_anchor", "0"),
        ("bad_use_detail", f"{_CRISP_META_NS}use_detail", "0"),
        ("bad_num_layers", f"{_CRISP_META_NS}num_layers", "25"),
        ("has_encoder_1_missing", f"{_CRISP_META_NS}has_encoder", "1"),
        ("has_encoder_bad", f"{_CRISP_META_NS}has_encoder", "2"),
    ):
        e, m = _build_crisp_entries()
        m[k] = v
        bad_cases.append((tag, e, m))

    # Valid float dtype with wrong shape on Crisp head tensor
    e_bad_sh, m_bad_sh = _build_crisp_entries()
    e_bad_sh["anchor.proj.weight"] = ("BF16", (512, 4096))
    bad_cases.append(("head_float_wrong_shape", e_bad_sh, m_bad_sh))

    # has_encoder="1" with 5D encoder present but missing quant_conv
    e_no_qc, m_no_qc = _build_crisp_entries(with_encoder=True)
    del e_no_qc["quant_conv.weight"]
    bad_cases.append(("has_encoder_1_missing_qc", e_no_qc, m_no_qc))

    # has_encoder="0" conflicting with ANY encoder.* / quant_conv.* key (even without encoder.conv_in.weight) -> fail closed!
    e_he0_enc, m_he0_enc = _build_crisp_entries(with_encoder=True)
    m_he0_enc[f"{_CRISP_META_NS}has_encoder"] = "0"
    bad_cases.append(("has_encoder_0_with_5d_encoder", e_he0_enc, m_he0_enc))

    for stray_tag, stray_key, stray_spec in (
        ("has_encoder_0_stray_conv_out", "encoder.conv_out.weight", ("F32", (48, 1024, 3, 3, 3))),
        ("has_encoder_0_stray_down", "encoder.down.0.block.0.conv1.weight", ("F32", (128, 128, 3, 3, 3))),
        ("has_encoder_0_stray_qc_bias", "quant_conv.bias", ("F32", (48,))),
    ):
        e_st, m_st = _build_crisp_entries(with_encoder=False)
        e_st[stray_key] = stray_spec
        m_st[f"{_CRISP_META_NS}has_encoder"] = "0"
        bad_cases.append((stray_tag, e_st, m_st))

    # metadata=None + Crisp head tensor -> fail closed!
    e_nometa, _ = _build_crisp_entries()
    bad_cases.append(("metadata_none_with_crisp_head", e_nometa, None))

    # Crisp geometry mismatch (dim=1024 instead of 2048) -> fail closed!
    e_bad_geom: dict = {
        "x_embedder.weight": ("BF16", (1024, 24)),
        "x_embedder.bias": ("BF16", (1024,)),
        "norm_out.weight": ("F32", (1024,)),
        "norm_out.bias": ("F32", (1024,)),
        "proj_out.weight": ("BF16", (3072, 1024)),
        "proj_out.bias": ("BF16", (3072,)),
        "post_quant_conv.weight": ("BF16", (24, 24)),
        "post_quant_conv.bias": ("BF16", (24,)),
    }
    for i in range(24):
        bp = f"blocks.{i}."
        for v in ("norm1.weight", "norm2.weight", "scale1", "scale2"):
            e_bad_geom[bp + v] = ("F32", (1024,))
        for rel, eo, ei in (
            ("attn.to_qkv", 3072, 1024),
            ("attn.to_out", 1024, 1024),
            ("ff.w1", 8192, 1024),
            ("ff.w2", 1024, 4096),
        ):
            e_bad_geom[f"{bp}{rel}.weight"] = ("BF16", (eo, ei))
            e_bad_geom[f"{bp}{rel}.bias"] = ("BF16", (eo,))
    for rk, (dt, sh) in _INDEPENDENT_CRISP_TENSORS.items():
        e_bad_geom[rk] = (dt, sh)
    _, m_bad_geom = _build_crisp_entries()
    bad_cases.append(("crisp_geometry_mismatch", e_bad_geom, m_bad_geom))

    # Non-Sol transformer-block arch (complete required block weights so arch != 'sol' guard is directly hit!)
    e_alt_arch: dict = {
        "x_embedder.weight": ("BF16", (2048, 24)),
        "norm_out.weight": ("F32", (2048,)),
        "proj_out.weight": ("BF16", (3072, 2048)),
        "post_quant_conv.weight": ("BF16", (24, 24, 1, 1, 1)),
        "transformer_blocks.0.norm1.weight": ("F32", (2048,)),
        "transformer_blocks.0.norm2.weight": ("F32", (2048,)),
        "transformer_blocks.0.scale1": ("F32", (2048,)),
        "transformer_blocks.0.scale2": ("F32", (2048,)),
        "transformer_blocks.0.attn.to_qkv.weight": ("BF16", (6144, 2048)),
        "transformer_blocks.0.attn.to_out.weight": ("BF16", (2048, 2048)),
        "transformer_blocks.0.ff.w1.weight": ("BF16", (16384, 2048)),
        "transformer_blocks.0.ff.w2.weight": ("BF16", (2048, 8192)),
    }
    for rk, (dt, sh) in _INDEPENDENT_CRISP_TENSORS.items():
        e_alt_arch[rk] = (dt, sh)
    _, m_alt_arch = _build_crisp_entries()
    m_alt_arch[f"{_CRISP_META_NS}num_layers"] = "1"
    p_alt_arch = _write_header_safetensors(tmp_path / "bad_crisp_non_sol_direct.safetensors", e_alt_arch, m_alt_arch)
    with pytest.raises(ValueError, match="requires Sol"):
        hp.detect_minimax_h3_vae_checkpoint(p_alt_arch)
    with pytest.raises(ValueError, match="requires Sol"):
        detect_fast_vae_checkpoint(p_alt_arch)

    # Mixed LTX (Audio / Video NA / Video Conv3D) + BOTH partial AND complete CrispVAE MUST fail closed!
    full_e, full_m = _build_crisp_entries()
    ltx_mix_specs = (
        (
            "mixed_ltx_audio_crisp",
            {
                "audio_vae.decoder.conv_in.weight": ("BF16", (128, 8, 3, 3)),
                "vocoder.resblocks.0.convs1.0.weight": ("BF16", (64, 64, 3)),
                "anchor.query": ("F32", (4, 64)),
            },
            {f"{_CRISP_META_NS}arch": "h3_perceiver_fast_vae"},
        ),
        (
            "mixed_ltx_video_na_crisp",
            {
                "decoder.conv_in_x_t.weight": ("BF16", (128, 128, 3, 3, 3)),
                "anchor.query": ("F32", (4, 64)),
            },
            {f"{_CRISP_META_NS}arch": "h3_perceiver_fast_vae"},
        ),
        (
            "mixed_ltx_video_conv_crisp",
            {
                "decoder.conv_in.conv.weight": ("BF16", (128, 128, 3, 3, 3)),
                "decoder.up_blocks.0.res_blocks.0.conv1.conv.weight": ("BF16", (128, 128, 3, 3, 3)),
                "anchor.query": ("F32", (4, 64)),
            },
            {f"{_CRISP_META_NS}arch": "h3_perceiver_fast_vae"},
        ),
        (
            "mixed_full_crisp_and_ltx_audio",
            {
                **full_e,
                "audio_vae.decoder.conv_in.weight": ("BF16", (128, 8, 3, 3)),
                "vocoder.resblocks.0.convs1.0.weight": ("BF16", (64, 64, 3)),
            },
            dict(full_m),
        ),
        (
            "mixed_full_crisp_and_ltx_video_na",
            {**full_e, "decoder.conv_in_x_t.weight": ("BF16", (128, 128, 3, 3, 3))},
            dict(full_m),
        ),
        (
            "mixed_full_crisp_and_ltx_video_conv",
            {
                **full_e,
                "decoder.conv_in.conv.weight": ("BF16", (128, 128, 3, 3, 3)),
                "decoder.up_blocks.0.res_blocks.0.conv1.conv.weight": ("BF16", (128, 128, 3, 3, 3)),
            },
            dict(full_m),
        ),
    )
    for tag, ltx_entries, ltx_meta in ltx_mix_specs:
        bad_cases.append((tag, ltx_entries, ltx_meta))

    forbidden_tok = "te" + "la"
    for tag, entries, meta in bad_cases:
        p = _write_header_safetensors(tmp_path / f"bad_{tag}.safetensors", entries, meta)
        with pytest.raises(ValueError, match=".") as ei_h3:
            hp.detect_minimax_h3_vae_checkpoint(p)
        assert forbidden_tok not in str(ei_h3.value).lower(), f"Forbidden token in error for {tag}: {ei_h3.value}"
        with pytest.raises(ValueError, match=".") as ei_fv:
            detect_fast_vae_checkpoint(p)
        assert forbidden_tok not in str(ei_fv.value).lower(), f"Forbidden token in error for {tag}: {ei_fv.value}"

    # Direct _validate_crisp_vae_checkpoint illegal quant_conv.weight shape guard
    _, m_qc = _build_crisp_entries()
    with pytest.raises(ValueError, match="quant_conv"):
        hp._validate_crisp_vae_checkpoint(
            m_qc,
            {"quant_conv.weight": {"dtype": "F32", "shape": [48, 48, 1, 1]}},
            "",
            "sol",
            24,
            2048,
            8192,
            24,
            3,
            16,
            4,
            "post_quant_conv.weight",
            2,
            False,
            5,
            "quant_conv.weight",
        )

    # Positive boundary: omitting optional num_layers metadata key still succeeds cleanly
    e_nonl, m_nonl = _build_crisp_entries(with_encoder=False)
    del m_nonl[f"{_CRISP_META_NS}num_layers"]
    p_nonl = _write_header_safetensors(tmp_path / "ok_omit_num_layers.safetensors", e_nonl, m_nonl)
    assert hp.detect_minimax_h3_vae_checkpoint(p_nonl).arch == "crisp"
    assert detect_fast_vae_checkpoint(p_nonl).arch == "minimax_h3_crisp"

    # Positive boundary: explicit has_encoder="0" on decoder-only CrispVAE succeeds cleanly
    e_he0_ok, m_he0_ok = _build_crisp_entries(with_encoder=False)
    m_he0_ok[f"{_CRISP_META_NS}has_encoder"] = "0"
    p_he0_ok = _write_header_safetensors(tmp_path / "ok_he0_dec_only.safetensors", e_he0_ok, m_he0_ok)
    assert hp.detect_minimax_h3_vae_checkpoint(p_he0_ok).has_encoder is False
    assert detect_fast_vae_checkpoint(p_he0_ok).arch == "minimax_h3_crisp"

    # Direct _parse_strict_pos_ascii_int unit boundary coverage ("0", unicode superscript "²", negative, non-str)
    assert hp._parse_strict_pos_ascii_int("20", "tap_at") == 20
    for bad_int in ("0", "\u00b2", "-1", "", " 20 ", 20, None, True):
        with pytest.raises(ValueError):
            hp._parse_strict_pos_ascii_int(bad_int, "tap_at")

    # Mutation arm: mutating hp._CRISP_EXPECTED_TENSORS must turn our independent positive fixture RED!
    e_pos, m_pos = _build_crisp_entries()
    p_pos = _write_header_safetensors(tmp_path / "mut_independent_pos.safetensors", e_pos, m_pos)
    assert hp.detect_minimax_h3_vae_checkpoint(p_pos).arch == "crisp"
    mut_table = dict(hp._CRISP_EXPECTED_TENSORS)
    mut_table["anchor.proj.weight"] = [512, 9999]
    hp.clear_h3_vae_spec_cache()
    with mock.patch.object(hp, "_CRISP_EXPECTED_TENSORS", mut_table):
        with pytest.raises(ValueError, match="shape"):
            hp.detect_minimax_h3_vae_checkpoint(p_pos)


def test_u18_require_native_chain_and_decode_tiled_and_decoder_only_encode(tmp_path: Path):
    entries, meta = _build_crisp_entries(with_encoder=False)
    p = _write_header_safetensors(tmp_path / "crisp_dec_only.safetensors", entries, meta)
    info = hp.detect_minimax_h3_vae_checkpoint(p)

    # 1) Full chain: load_vae -> from_pretrained -> __init__ rejects explicit require_native=False on Crisp
    with pytest.raises(UnsupportedError):
        load_vae(p, require_native=False, device="cpu")
    with pytest.raises(UnsupportedError):
        QuantFuncMiniMaxH3VideoVAE.from_pretrained(p, require_native=False, device="cpu")
    fake_handle = types.SimpleNamespace(device_id=0, destroy=lambda: None, _require_not_closed=lambda *_: None)
    with pytest.raises(UnsupportedError):
        QuantFuncMiniMaxH3VideoVAE(info, native_handle=fake_handle, require_native=False)

    # 2) backend='python' refused on Crisp; conflicting backend/require_native pairs refused symmetrically (lazy=True & False)
    with pytest.raises(UnsupportedError):
        QuantFuncMiniMaxH3VideoVAE.from_pretrained(p, backend="python", device="cpu")
    with pytest.raises(UnsupportedError):
        QuantFuncMiniMaxH3VideoVAE.from_pretrained(p, backend="python", require_native=True, device="cpu")
    plain_sol = _write_header_safetensors(tmp_path / "plain_sol_rn.safetensors", _build_sol_base_entries(num_layers=2))
    for lazy_flag in (True, False):
        with pytest.raises(UnsupportedError, match="conflicts with backend='native'"):
            QuantFuncMiniMaxH3VideoVAE.from_pretrained(
                plain_sol, backend="native", require_native=False, lazy=lazy_flag, device="cpu"
            )
    # 2b) require_native=True with backend='auto' promotes to native routing (refuses Python fallback on CPU / routes to native handle on CUDA)
    with pytest.raises(UnsupportedError):
        QuantFuncMiniMaxH3VideoVAE.from_pretrained(p, backend="auto", require_native=True, device="cpu")
    from quantfunc.models._h3_vae import audio_vae as _nv
    with mock.patch.object(_nv, "_try_load_native_vae_handle", return_value=fake_handle) as m_nat:
        m_auto_nat = QuantFuncMiniMaxH3VideoVAE.from_pretrained(
            p, backend="auto", require_native=True, device="cuda:0", lazy=False
        )
        assert m_auto_nat.backend == "native"
        assert m_auto_nat._require_native is True
        assert m_nat.call_count == 1
        assert m_nat.call_args.kwargs.get("eff_backend") == "native"
    # 2c) load_vae forwards require_native=True for H3, rejects non-bool require_native, and rejects require_native=False on non-H3 families
    with pytest.raises(ValueError, match="require_native"):
        load_vae(p, require_native="yes", device="cpu")  # type: ignore[arg-type]
    with mock.patch.object(
        QuantFuncMiniMaxH3VideoVAE, "from_pretrained", return_value="h3_sentinel"
    ) as m_h3_fp:
        assert load_vae(p, require_native=True, device="cuda:0") == "h3_sentinel"
        assert m_h3_fp.call_count == 1
        assert m_h3_fp.call_args.kwargs.get("require_native") is True

    ltx_aud_p = _write_header_safetensors(
        tmp_path / "ltx25_audio_rn.safetensors",
        {
            "audio_vae.decoder.conv_in.weight": ("BF16", (128, 8, 3, 3)),
            "vocoder.resblocks.0.convs1.0.weight": ("BF16", (64, 64, 3)),
        },
    )
    with pytest.raises(UnsupportedError, match="require_native=False"):
        load_vae(ltx_aud_p, require_native=False, device="cpu")

    conv2d_p = _write_header_safetensors(
        tmp_path / "conv2d_rn.safetensors",
        {
            "decoder.conv_in.weight": ("BF16", (512, 16, 3, 3)),
            "decoder.up_blocks.0.resnets.0.conv1.weight": ("BF16", (512, 512, 3, 3)),
            "decoder.conv_out.weight": ("BF16", (3, 128, 3, 3)),
        },
    )
    with pytest.raises(UnsupportedError, match="require_native=False"):
        load_vae(conv2d_p, require_native=False, device="cpu")

    # 2d) load_vae / from_pretrained with require_native=False rejects ALL requires_native H3 checkpoints (sealed & unsealed INT4)
    sealed_h3_p = _write_header_safetensors(
        tmp_path / "sealed_h3_rn.safetensors",
        {
            "encoder.conv_in.weight": ("F32", (128, 3, 3, 3, 3)),
            "encoder.down.0.block.0.conv1.weight": ("F32", (128, 128, 3, 3, 3)),
            "encoder.conv_out.weight": ("F32", (48, 1024, 3, 3, 3)),
        },
        metadata={
            "quantfunc_metadata_kv": "sealed_v2_stub_blob",
            "quantfunc_model_id": "minimax_h3_vae_rn_test",
        },
    )
    with pytest.raises(UnsupportedError, match="require_native=False"):
        load_vae(sealed_h3_p, require_native=False, device="cpu")
    with pytest.raises(UnsupportedError, match="require_native=False"):
        QuantFuncMiniMaxH3VideoVAE.from_pretrained(sealed_h3_p, require_native=False, device="cpu")

    unsealed_i4_entries: dict = {
        "decoder.x_embedder.weight": ("F16", (64, 24)),
        "decoder.norm_out.weight": ("F16", (64,)),
        "decoder.proj_out.weight": ("F16", (3072, 64)),
        "decoder.blocks.0.norm1.weight": ("F16", (64,)),
        "decoder.blocks.0.norm2.weight": ("F16", (64,)),
        "decoder.blocks.0.scale1": ("F16", (64,)),
        "decoder.blocks.0.scale2": ("F16", (64,)),
        "decoder.blocks.0.attn.to_qkv.qw_i4_packed": ("U8", (192, 32)),
        "decoder.blocks.0.attn.to_qkv.weight_scale": ("F16", (192, 1)),
        "decoder.blocks.0.attn.to_out.qw_i4_packed": ("U8", (64, 32)),
        "decoder.blocks.0.attn.to_out.weight_scale": ("F16", (64, 1)),
        "decoder.blocks.0.ff.w1.qw_i4_packed": ("U8", (256, 32)),
        "decoder.blocks.0.ff.w1.weight_scale": ("F16", (256, 1)),
        "decoder.blocks.0.ff.w2.qw_i4_packed": ("U8", (64, 64)),
        "decoder.blocks.0.ff.w2.weight_scale": ("F16", (64, 1)),
    }
    unsealed_i4_p = _write_header_safetensors(tmp_path / "unsealed_i4_rn.safetensors", unsealed_i4_entries)
    with pytest.raises(UnsupportedError, match="require_native=False"):
        load_vae(unsealed_i4_p, require_native=False, device="cpu")
    with pytest.raises(UnsupportedError, match="require_native=False"):
        QuantFuncMiniMaxH3VideoVAE.from_pretrained(unsealed_i4_p, require_native=False, device="cpu")

    # 3) Non-bool require_native rejected in BOTH from_pretrained() and __init__()
    with pytest.raises(ValueError):
        QuantFuncMiniMaxH3VideoVAE.from_pretrained(p, require_native="false", device="cpu")  # type: ignore[arg-type]
    for bad_rn in ("false", 1, 0):
        with pytest.raises(ValueError, match="require_native"):
            QuantFuncMiniMaxH3VideoVAE(info, native_handle=fake_handle, require_native=bad_rn)  # type: ignore[arg-type]

    # 4) Existing sealed/4-bit/FP8 constructor with require_native=False + live native_handle stays compatible!
    fp8_info = dataclasses.replace(info, arch="sol", is_fp8=True, has_encoder=True)
    m_fp8 = QuantFuncMiniMaxH3VideoVAE(fp8_info, native_handle=fake_handle, require_native=False)
    assert m_fp8._require_native is True

    # 5) Decoder-only CrispVAE: BOTH encode() and encode_pixels_to_normalized_latents() raise RuntimeError immediately;
    #    decode_tiled() is NOT 36L-capped (for both arch='crisp' AND sealed_arch_hint='minimax_h3_crisp')
    m_crisp = QuantFuncMiniMaxH3VideoVAE(
        info, native_handle=fake_handle, native_device=torch.device("cuda", 0), require_native=None
    )
    assert m_crisp._require_native is True
    with pytest.raises(RuntimeError, match="decoder-only"):
        m_crisp.encode(torch.zeros((1, 3, 1, 16, 16)))
    with pytest.raises(RuntimeError, match="decoder-only"):
        m_crisp.encode_pixels_to_normalized_latents(torch.zeros((1, 3, 1, 16, 16)), sample=False)
    with pytest.raises(RuntimeError, match="decoder-only"):
        m_crisp.encode_pixels_to_normalized_latents(torch.zeros((1, 3, 1, 16, 16)), sample=True)

    seen = {}

    def _fake_decode_native(z_5d, *, tile_h=0, tile_w=0, tile_overlap=0, tile_t=0, **_kw):
        seen.update({"tile_h": tile_h, "tile_w": tile_w, "tile_overlap": tile_overlap, "tile_t": tile_t})
        return torch.zeros((1, 3, 1, 64, 64))

    with (
        mock.patch.object(type(m_crisp), "device", new_callable=mock.PropertyMock, return_value=torch.device("cuda", 0)),
        mock.patch.object(m_crisp, "_check_compute_supported", return_value=None),
        mock.patch.object(m_crisp, "_ensure_native_or_fallback", return_value=True),
        mock.patch.object(m_crisp, "_decode_native", side_effect=_fake_decode_native),
    ):
        m_crisp.decode_tiled(torch.zeros((1, 24, 1, 32, 32)), tile_x=24, tile_y=24, overlap=2)
    assert seen["tile_h"] == 24 and seen["tile_w"] == 24

    # Sealed CrispVAE arch hint keeps requested tile dimensions uncapped
    sealed_crisp_info = dataclasses.replace(
        info, arch="sealed_h3", is_sealed=True, sealed_arch_hint="minimax_h3_crisp"
    )
    m_sealed_crisp = QuantFuncMiniMaxH3VideoVAE(
        sealed_crisp_info, native_handle=fake_handle, native_device=torch.device("cuda", 0), require_native=None
    )
    seen.clear()
    with (
        mock.patch.object(
            type(m_sealed_crisp), "device", new_callable=mock.PropertyMock, return_value=torch.device("cuda", 0)
        ),
        mock.patch.object(m_sealed_crisp, "_check_compute_supported", return_value=None),
        mock.patch.object(m_sealed_crisp, "_ensure_native_or_fallback", return_value=True),
        mock.patch.object(m_sealed_crisp, "_decode_native", side_effect=_fake_decode_native),
    ):
        m_sealed_crisp.decode_tiled(torch.zeros((1, 24, 1, 32, 32)), tile_x=24, tile_y=24, overlap=2)
    assert seen["tile_h"] == 24 and seen["tile_w"] == 24

    # Defensive Python fallback guard on CrispVAE
    m_crisp._native_handle = None
    m_crisp._require_native = False
    m_crisp._checkpoint_info = None
    with pytest.raises(UnsupportedError):
        m_crisp.decode(torch.zeros((1, 24, 1, 4, 4)))
    with pytest.raises(UnsupportedError):
        m_crisp.decode_tiled(torch.zeros((1, 24, 1, 4, 4)))


def test_progressive_bf16_tensor_to_numpy_regression():
    """Regression test for quantfunc/_enhance/progressive.py BF16 .numpy() fix."""
    t_bf16 = torch.tensor([[0.25, -1.5], [3.0, 0.125]], dtype=torch.bfloat16)
    arr = _as_contiguous_f32_array(t_bf16, "frame_bf16", max_numel=16)
    assert isinstance(arr, np.ndarray)
    assert arr.dtype == np.float32
    assert arr.flags["C_CONTIGUOUS"]
    np.testing.assert_allclose(arr, t_bf16.float().numpy(), rtol=0.0, atol=0.0)

    t_fp16 = torch.tensor([1.0, -2.0], dtype=torch.float16)
    arr16 = _as_contiguous_f32_array(t_fp16, "frame_fp16", max_numel=16)
    assert arr16.dtype == np.float32
    np.testing.assert_allclose(arr16, t_fp16.float().numpy(), rtol=0.0, atol=0.0)

    # Non-floating torch tensor must be rejected cleanly with ValueError
    with pytest.raises(ValueError, match="floating-point"):
        _as_contiguous_f32_array(torch.tensor([1, 2], dtype=torch.int64), "bad_int", max_numel=16)
