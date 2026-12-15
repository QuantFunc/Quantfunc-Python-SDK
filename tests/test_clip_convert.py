"""Unit, security, mathematical parity, and mutation tests for quantfunc.tools.clip_convert."""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from quantfunc import cli as qf_cli
from quantfunc.core import checkpoint_convert as cc
from quantfunc.tools import clip_convert


def _write_raw_safetensors(
    path: Path,
    tensors: dict[str, tuple[str, list[int], bytes]],
    metadata: dict[str, str] | None = None,
) -> Path:
    hdr: dict[str, Any] = {}
    if metadata:
        hdr["__metadata__"] = dict(metadata)
    offset = 0
    payloads: list[bytes] = []
    for name, (dt, shape, raw) in tensors.items():
        hdr[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [offset, offset + len(raw)]}
        payloads.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_bytes)) % 8
    if pad:
        hdr_bytes += b" " * pad
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"".join(payloads))
    return path


def _tensor_entry(t: Any, dt: str) -> tuple[str, list[int], bytes]:
    return dt, [int(d) for d in t.shape], cc.tensor_to_bytes(t.contiguous())


def _read_all_tensors(path: Path) -> tuple[dict[str, tuple[cc.TensorInfo, Any]], dict[str, str]]:
    fh, st = cc.open_regular_file_nonblock(str(path))
    try:
        infos, meta, data_start = cc.read_safetensors_header(fh, st.st_size, path=str(path))
        out = {k: (info, cc._read_full_tensor(fh, data_start, info)) for k, info in infos.items()}
        return out, meta
    finally:
        fh.close()


def _make_sylvester_h256(torch_mod: Any) -> Any:
    h2 = torch_mod.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch_mod.float32)
    h = h2
    for _ in range(7):
        h = torch_mod.kron(h, h2)
    return h / 16.0


def test_convert_diamond_scales_and_protections(tmp_path: Path) -> None:
    """U18 + M07/M10/M12: Regular Diamond ConvRot-256, chunk-rows invariance, FP8 scale, and protected prefixes."""
    torch = pytest.importorskip("torch")
    torch.manual_seed(17)

    q_w = (torch.randn((256, 512), dtype=torch.float32) * 0.03).to(torch.bfloat16)
    k_fp8_raw = torch.randn((256, 256), dtype=torch.float32) * 0.5
    fp8_scale = torch.tensor(0.05, dtype=torch.float32)
    k_fp8 = k_fp8_raw.clamp(-400.0, 400.0).to(torch.float8_e4m3fn)
    embed_w = (torch.randn((32, 256), dtype=torch.float32) * 0.02).to(torch.bfloat16)
    lm_w = (torch.randn((32, 256), dtype=torch.float32) * 0.02).to(torch.bfloat16)
    norm_w = torch.randn((256,), dtype=torch.bfloat16)
    layer_scalar = torch.tensor([0.5], dtype=torch.float32)
    rel_bias = torch.randn((32, 64), dtype=torch.float32)
    odd_lin = (torch.randn((64, 300), dtype=torch.float32) * 0.02).to(torch.bfloat16)  # K % 256 != 0
    vis_w = (torch.randn((64, 256), dtype=torch.float32) * 0.02).to(torch.bfloat16)
    proj1_w = (torch.randn((64, 256), dtype=torch.float32) * 0.02).to(torch.bfloat16)
    proj2_w = (torch.randn((64, 256), dtype=torch.float32) * 0.02).to(torch.bfloat16)
    proj3_w = (torch.randn((64, 256), dtype=torch.float32) * 0.02).to(torch.bfloat16)

    # Sharded input with model.safetensors.index.json
    shard_dir = tmp_path / "sharded_in"
    shard_dir.mkdir()
    _write_raw_safetensors(
        shard_dir / "model-00001-of-00002.safetensors",
        {
            "model.embed_tokens.weight": _tensor_entry(embed_w, "BF16"),
            "model.layers.0.self_attn.q_proj.weight": _tensor_entry(q_w, "BF16"),
            "model.layers.0.self_attn.k_proj.weight": _tensor_entry(k_fp8, "F8_E4M3"),
            "model.layers.0.self_attn.k_proj.scale_weight": _tensor_entry(fp8_scale, "F32"),
            "model.layers.0.input_layernorm.weight": _tensor_entry(norm_w, "BF16"),
            "model.layers.0.layer_scalar": _tensor_entry(layer_scalar, "F32"),
            "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight": _tensor_entry(rel_bias, "F32"),
        },
        metadata={"format": "pt"},
    )
    _write_raw_safetensors(
        shard_dir / "model-00002-of-00002.safetensors",
        {
            "lm_head.weight": _tensor_entry(lm_w, "BF16"),
            "model.layers.0.odd_proj.weight": _tensor_entry(odd_lin, "BF16"),
            "visual.blocks.0.attn.qkv.weight": _tensor_entry(vis_w, "BF16"),
            "text_embedding_projection.linear_1.weight": _tensor_entry(proj1_w, "BF16"),
            "audio_projector.weight": _tensor_entry(proj2_w, "BF16"),
            "text_connector.proj.weight": _tensor_entry(proj3_w, "BF16"),
        },
        metadata={"format": "pt"},
    )
    (shard_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 1234},
                "weight_map": {
                    "model.embed_tokens.weight": "model-00001-of-00002.safetensors",
                    "model.layers.0.self_attn.q_proj.weight": "model-00001-of-00002.safetensors",
                    "model.layers.0.self_attn.k_proj.weight": "model-00001-of-00002.safetensors",
                    "model.layers.0.self_attn.k_proj.scale_weight": "model-00001-of-00002.safetensors",
                    "model.layers.0.input_layernorm.weight": "model-00001-of-00002.safetensors",
                    "model.layers.0.layer_scalar": "model-00001-of-00002.safetensors",
                    "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight": "model-00001-of-00002.safetensors",
                    "lm_head.weight": "model-00002-of-00002.safetensors",
                    "model.layers.0.odd_proj.weight": "model-00002-of-00002.safetensors",
                    "visual.blocks.0.attn.qkv.weight": "model-00002-of-00002.safetensors",
                    "text_embedding_projection.linear_1.weight": "model-00002-of-00002.safetensors",
                    "audio_projector.weight": "model-00002-of-00002.safetensors",
                    "text_connector.proj.weight": "model-00002-of-00002.safetensors",
                },
            }
        ),
        encoding="utf-8",
    )

    # Header-only --inspect mode (via quantfunc CLI)
    rc_insp = qf_cli.main(["clip-convert", "--input", str(shard_dir), "--inspect"])
    assert rc_insp == 0

    # 1) int8_convrot conversion with --verify via quantfunc clip-convert CLI
    out_int8 = tmp_path / "out_int8.safetensors"
    rc_int8 = qf_cli.main(
        [
            "clip-convert",
            "--input",
            str(shard_dir),
            "--output",
            str(out_int8),
            "--format",
            "int8_convrot",
            "--device",
            "cpu",
            "--verify",
        ]
    )
    assert rc_int8 == 0
    tensors_i8, meta_i8 = _read_all_tensors(out_int8)
    assert meta_i8 == {"format": "pt"}

    # M07: Regular Diamond ConvRot-256 bit-exact match with checkpoint_convert, distinct from Sylvester
    q_ref_i8, q_ref_sc = cc.quantize_convrot256_chunk(q_w.float(), "cpu")
    assert tensors_i8["model.layers.0.self_attn.q_proj.weight"][0].dtype == "I8"
    assert torch.equal(tensors_i8["model.layers.0.self_attn.q_proj.weight"][1], q_ref_i8)
    assert tensors_i8["model.layers.0.self_attn.q_proj.weight_scale"][0].shape == (256, 1)
    assert torch.equal(tensors_i8["model.layers.0.self_attn.q_proj.weight_scale"][1], q_ref_sc.reshape(-1, 1))
    cq_i8 = json.loads(bytes(tensors_i8["model.layers.0.self_attn.q_proj.comfy_quant"][1].tolist()).decode("utf-8"))
    assert cq_i8 == {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}

    # Verify Regular Diamond != Sylvester (mutation kill check M07)
    sylv = _make_sylvester_h256(torch)
    q_sylv_rot = torch.cat([q_w.float()[:, :256] @ sylv, q_w.float()[:, 256:] @ sylv], dim=-1)
    assert float((cc._apply_convrot_transform_f32(q_w.float(), 256) - q_sylv_rot).abs().max()) > 1e-2

    # FP8 source dequantized and consumed .scale_weight removed
    assert "model.layers.0.self_attn.k_proj.scale_weight" not in tensors_i8
    assert tensors_i8["model.layers.0.self_attn.k_proj.weight"][0].dtype == "I8"

    # M12: Protected tensors remain exact passthrough (0 quantization)
    for prot_name, orig_t in (
        ("model.embed_tokens.weight", embed_w),
        ("lm_head.weight", lm_w),
        ("model.layers.0.input_layernorm.weight", norm_w),
        ("model.layers.0.layer_scalar", layer_scalar),
        ("encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight", rel_bias),
        ("model.layers.0.odd_proj.weight", odd_lin),
        ("visual.blocks.0.attn.qkv.weight", vis_w),
        ("text_embedding_projection.linear_1.weight", proj1_w),
        ("audio_projector.weight", proj2_w),
        ("text_connector.proj.weight", proj3_w),
    ):
        assert prot_name in tensors_i8
        assert torch.equal(tensors_i8[prot_name][1], orig_t)
        assert f"{prot_name.removesuffix('.weight')}.comfy_quant" not in tensors_i8

    # 2) a8w4 conversion: shared codebook & chunk-rows=256 vs chunk-rows=2048 invariance (with --per-tensor-codebook)
    out_a8w4_a = tmp_path / "out_a8w4_256.safetensors"
    out_a8w4_b = tmp_path / "out_a8w4_2048.safetensors"
    assert (
        clip_convert.main(
            [
                "-i",
                str(shard_dir),
                "-o",
                str(out_a8w4_a),
                "-f",
                "a8w4",
                "--chunk-rows",
                "256",
                "--per-tensor-codebook",
                "--device",
                "cpu",
                "--verify",
            ]
        )
        == 0
    )
    assert (
        clip_convert.main(
            [
                "-i",
                str(shard_dir),
                "-o",
                str(out_a8w4_b),
                "-f",
                "a8w4",
                "--chunk-rows",
                "2048",
                "--per-tensor-codebook",
                "--device",
                "cpu",
                "--verify",
            ]
        )
        == 0
    )
    t_a, _ = _read_all_tensors(out_a8w4_a)
    t_b, _ = _read_all_tensors(out_a8w4_b)

    # M10: channel scale strictly 1D, FP8 relative scale zero 0x7F/0xFF NaN bytes, exact nibble layout
    for pfx in ("model.layers.0.self_attn.q_proj", "model.layers.0.self_attn.k_proj"):
        assert t_a[f"{pfx}.weight"][0].dtype == "I8"
        assert t_a[f"{pfx}.weight"][0].shape == (256, 256 if "q_proj" in pfx else 128)
        sc_info, sc_t = t_a[f"{pfx}.weight_s_channel"]
        assert sc_info.dtype == "F32" and sc_info.shape == (256,) and sc_t.ndim == 1
        sr_info, sr_t = t_a[f"{pfx}.weight_s_rel"]
        assert sr_info.dtype == "F8_E4M3"
        sr_u8 = sr_t.view(torch.uint8)
        assert not bool(((sr_u8 == 0x7F) | (sr_u8 == 0xFF)).any())
        cb_info, cb_t = t_a[f"{pfx}.weight_codebook"]
        assert cb_info.dtype == "F32" and cb_info.shape == (16,) and bool(torch.isfinite(cb_t).all())
        cq_a = json.loads(bytes(t_a[f"{pfx}.comfy_quant"][1].tolist()).decode("utf-8"))
        assert cq_a["group_size"] == 16 and cq_a["convrot"] is True and cq_a["convrot_groupsize"] == 256
        # Bit-exact invariance across chunk_rows=256 vs 2048
        assert torch.equal(t_a[f"{pfx}.weight"][1], t_b[f"{pfx}.weight"][1])
        assert torch.equal(t_a[f"{pfx}.weight_s_channel"][1], t_b[f"{pfx}.weight_s_channel"][1])
        assert torch.equal(t_a[f"{pfx}.weight_codebook"][1], t_b[f"{pfx}.weight_codebook"][1])

    # 3) --quant-embed int8_h256 quantizes embed_tokens cleanly
    out_emb = tmp_path / "out_embed_h256.safetensors"
    assert (
        clip_convert.main(
            [
                "-i",
                str(shard_dir),
                "-o",
                str(out_emb),
                "-f",
                "a8w4",
                "--quant-embed",
                "int8_h256",
                "--device",
                "cpu",
                "--verify",
            ]
        )
        == 0
    )
    t_emb, _ = _read_all_tensors(out_emb)
    assert t_emb["model.embed_tokens.weight"][0].dtype == "I8"
    assert t_emb["model.embed_tokens.weight_scale"][0].shape == (32, 1)
    cq_emb = json.loads(bytes(t_emb["model.embed_tokens.comfy_quant"][1].tolist()).decode("utf-8"))
    assert cq_emb == {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}

    # 4) --quant-embed int8_per_row quantizes embed_tokens without ConvRot rotation
    out_emb_row = tmp_path / "out_embed_per_row.safetensors"
    assert (
        clip_convert.main(
            [
                "-i",
                str(shard_dir),
                "-o",
                str(out_emb_row),
                "-f",
                "int8_convrot",
                "--quant-embed",
                "int8_per_row",
                "--device",
                "cpu",
                "--verify",
            ]
        )
        == 0
    )
    t_emb_row, _ = _read_all_tensors(out_emb_row)
    assert t_emb_row["model.embed_tokens.weight"][0].dtype == "I8"
    assert t_emb_row["model.embed_tokens.weight_scale"][0].shape == (32, 1)
    cq_emb_row = json.loads(bytes(t_emb_row["model.embed_tokens.comfy_quant"][1].tolist()).decode("utf-8"))
    assert cq_emb_row == {"format": "int8_tensorwise", "convrot": False}
    emb_deq = t_emb_row["model.embed_tokens.weight"][1].float() * t_emb_row["model.embed_tokens.weight_scale"][1]
    assert float(torch.nn.functional.cosine_similarity(embed_w.float().reshape(-1), emb_deq.reshape(-1), dim=0)) >= 0.999

    # 5) Default shared codebook (omitting --per-tensor-codebook) equals _DEFAULT_A8W4_CODEBOOK
    out_shared = tmp_path / "out_a8w4_shared.safetensors"
    assert (
        clip_convert.main(
            [
                "-i",
                str(shard_dir),
                "-o",
                str(out_shared),
                "-f",
                "a8w4",
                "--device",
                "cpu",
                "--verify",
            ]
        )
        == 0
    )
    t_shared, _ = _read_all_tensors(out_shared)
    exp_cb = torch.tensor(clip_convert._DEFAULT_A8W4_CODEBOOK, dtype=torch.float32)
    for pfx in ("model.layers.0.self_attn.q_proj", "model.layers.0.self_attn.k_proj"):
        assert torch.equal(t_shared[f"{pfx}.weight_codebook"][1], exp_cb)

    # 6) int8_tensorwise source with convrot_groupsize=64 + Gemma-4 protected prefixes
    orig_g64 = (torch.randn((256, 256), dtype=torch.float32) * 0.04)
    rot_g64 = cc.unrotate_chunk(orig_g64, 64, "cpu")
    sc_g64 = (rot_g64.abs().max(dim=-1, keepdim=True).values / 127.0).clamp(min=1e-12)
    q_g64 = (rot_g64 / sc_g64).round().clamp(-127.0, 127.0).to(torch.int8)
    gemma_tensors = {
        "model.layers.0.mlp.gate_proj.weight": _tensor_entry(q_g64, "I8"),
        "model.layers.0.mlp.gate_proj.weight_scale": _tensor_entry(sc_g64.reshape(-1), "F32"),
        "model.layers.0.mlp.gate_proj.comfy_quant": (
            "U8",
            [len(json.dumps({"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 64}))],
            json.dumps({"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 64}).encode("utf-8"),
        ),
        "model.audio_tower.proj.weight": _tensor_entry(vis_w, "BF16"),
        "model.embed_audio.weight": _tensor_entry(embed_w, "BF16"),
        "model.embed_vision.weight": _tensor_entry(embed_w, "BF16"),
        "model.embed_tokens_per_layer.weight": _tensor_entry(embed_w, "BF16"),
    }
    gs64_in = _write_raw_safetensors(tmp_path / "gs64_gemma4.safetensors", gemma_tensors)
    gs64_out = tmp_path / "gs64_gemma4_a8w4.safetensors"
    assert clip_convert.main(["-i", str(gs64_in), "-o", str(gs64_out), "-f", "a8w4", "--device", "cpu", "--verify"]) == 0
    gs64_out_i8 = tmp_path / "gs64_gemma4_int8.safetensors"
    assert clip_convert.main(["-i", str(gs64_in), "-o", str(gs64_out_i8), "-f", "int8_convrot", "--device", "cpu", "--verify"]) == 0
    t_gs64, _ = _read_all_tensors(gs64_out)
    t_gs64_i8, _ = _read_all_tensors(gs64_out_i8)
    assert t_gs64["model.layers.0.mlp.gate_proj.weight"][0].dtype == "I8"
    assert t_gs64_i8["model.layers.0.mlp.gate_proj.weight"][0].dtype == "I8"
    for g_prot, orig_t in (
        ("model.audio_tower.proj.weight", vis_w),
        ("model.embed_audio.weight", embed_w),
        ("model.embed_vision.weight", embed_w),
        ("model.embed_tokens_per_layer.weight", embed_w),
    ):
        assert torch.equal(t_gs64[g_prot][1], orig_t)
        assert f"{g_prot.removesuffix('.weight')}.comfy_quant" not in t_gs64


def test_converter_security_fifo_dupjson_and_nvfp4(tmp_path: Path) -> None:
    """U19 + M11: All 9 security/invalid input classes exit with code 2 and leave 0 .tmp residue."""
    torch = pytest.importorskip("torch")
    w_ok = torch.randn((256, 256), dtype=torch.bfloat16)
    valid_st = _write_raw_safetensors(
        tmp_path / "valid.safetensors",
        {"model.layers.0.self_attn.q_proj.weight": _tensor_entry(w_ok, "BF16")},
    )
    out_p = tmp_path / "out.safetensors"

    def _assert_exit2(argv: list[str]) -> None:
        rc = clip_convert.main(argv)
        assert rc == 2, f"Expected exit code 2 for {argv}, got {rc}"
        assert [p for p in tmp_path.glob("**/*.tmp")] == []

    # 1) --format nvfp4 rejected with exit code 2
    _assert_exit2(["-i", str(valid_st), "-o", str(out_p), "-f", "nvfp4", "--device", "cpu"])

    # 2) O_NONBLOCK + S_ISREG rejects FIFO without hanging
    fifo_p = tmp_path / "evil_fifo.safetensors"
    os.mkfifo(fifo_p)
    _assert_exit2(["-i", str(fifo_p), "-o", str(out_p), "-f", "int8_convrot", "--device", "cpu"])

    # 3) Duplicate JSON keys rejected in safetensors header & index.json
    dup_st = tmp_path / "dup_hdr.safetensors"
    raw_dup_hdr = (
        b'{"a.weight":{"dtype":"BF16","shape":[1,2],"data_offsets":[0,4]},'
        b'"a.weight":{"dtype":"BF16","shape":[1,2],"data_offsets":[0,4]}}'
    )
    dup_st.write_bytes(struct.pack("<Q", len(raw_dup_hdr)) + raw_dup_hdr + b"\x00\x00\x00\x00")
    _assert_exit2(["-i", str(dup_st), "-o", str(out_p), "-f", "int8_convrot", "--device", "cpu"])

    # 4) NaN/Infinity and NUL bytes rejected in JSON
    nan_idx_dir = tmp_path / "nan_idx"
    nan_idx_dir.mkdir()
    _write_raw_safetensors(nan_idx_dir / "s1.safetensors", {"a.weight": _tensor_entry(w_ok, "BF16")})
    (nan_idx_dir / "model.safetensors.index.json").write_text(
        '{"metadata": {"v": NaN}, "weight_map": {"a.weight": "s1.safetensors"}}',
        encoding="utf-8",
    )
    _assert_exit2(["-i", str(nan_idx_dir), "-o", str(out_p), "-f", "int8_convrot", "--device", "cpu"])

    nul_st = tmp_path / "nul_hdr.safetensors"
    nul_hdr = b'{"a.weight":{"dtype":"BF16","shape":[1,2],"data_offsets":[0,4]}\x00}'
    nul_st.write_bytes(struct.pack("<Q", len(nul_hdr)) + nul_hdr + b"\x00\x00\x00\x00")
    _assert_exit2(["-i", str(nul_st), "-o", str(out_p), "-f", "int8_convrot", "--device", "cpu"])

    # 5) index.json traversal ('..', absolute path, depth > 8)
    for bad_rel in ("../outside.safetensors", "/abs/outside.safetensors"):
        trav_dir = tmp_path / f"trav_{hash(bad_rel) & 0xFFFF}"
        trav_dir.mkdir()
        (trav_dir / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"a.weight": bad_rel}}),
            encoding="utf-8",
        )
        _assert_exit2(["-i", str(trav_dir), "-o", str(out_p), "-f", "int8_convrot", "--device", "cpu"])

    deep_dir = tmp_path / "deep_idx"
    deep_dir.mkdir()
    nested: Any = "x"
    for _ in range(10):
        nested = {"n": nested}
    (deep_dir / "model.safetensors.index.json").write_text(
        json.dumps({"extra": nested, "weight_map": {"a.weight": "s1.safetensors"}}),
        encoding="utf-8",
    )
    _assert_exit2(["-i", str(deep_dir), "-o", str(out_p), "-f", "int8_convrot", "--device", "cpu"])

    # 6) Symlink output target (including dangling symlink) rejected
    if hasattr(os, "symlink"):
        sym_out = tmp_path / "sym_out.safetensors"
        sym_out.symlink_to(tmp_path / "nonexistent_target.safetensors")
        _assert_exit2(["-i", str(valid_st), "-o", str(sym_out), "-f", "int8_convrot", "--overwrite", "--device", "cpu"])

    # 7) samefile output rejected (same path + hardlink)
    _assert_exit2(["-i", str(valid_st), "-o", str(valid_st), "-f", "int8_convrot", "--overwrite", "--device", "cpu"])
    hardlink_out = tmp_path / "hardlink.safetensors"
    os.link(valid_st, hardlink_out)
    _assert_exit2(
        ["-i", str(valid_st), "-o", str(hardlink_out), "-f", "int8_convrot", "--overwrite", "--device", "cpu"]
    )

    # 8) Oversized header_len > 128 MiB rejected
    big_hdr = tmp_path / "big_hdr.safetensors"
    big_hdr.write_bytes(struct.pack("<Q", (128 * 1024 * 1024) + 16) + b"{}")
    _assert_exit2(["-i", str(big_hdr), "-o", str(out_p), "-f", "int8_convrot", "--device", "cpu"])

    # 9) Malformed data_offsets (end exceeds file size / numel mismatch)
    bad_off = tmp_path / "bad_off.safetensors"
    bad_off_hdr = b'{"a.weight":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]}}'
    bad_off.write_bytes(struct.pack("<Q", len(bad_off_hdr)) + bad_off_hdr + b"\x00\x00")
    _assert_exit2(["-i", str(bad_off), "-o", str(out_p), "-f", "int8_convrot", "--device", "cpu"])

    # 10) Pre-quantized / packed bypass blocked BEFORE passthrough (K=1280 [N,640] & protected prefixes)
    packed_cases = [
        {
            "model.layers.0.self_attn.o_proj.weight": _tensor_entry(torch.zeros((256, 640), dtype=torch.uint8), "U8"),
            "model.layers.0.self_attn.o_proj.comfy_quant": ("U8", [18], b'{"format":"nvfp4"}'),
        },
        {
            "visual.proj.weight": _tensor_entry(torch.zeros((64, 64), dtype=torch.int8), "I8"),
            "visual.proj.comfy_quant": ("U8", [27], b'{"format":"asym_w4a8_int8"}'),
        },
        {
            "audio_tower.proj.weight": _tensor_entry(torch.zeros((64, 64), dtype=torch.uint8), "U8"),
        },
        {
            "model.layers.0.self_attn.v_proj.weight": _tensor_entry(torch.zeros((256, 256), dtype=torch.int8), "I8"),
        },
        {
            "model.layers.0.self_attn.v_proj.weight_s_rel": _tensor_entry(torch.zeros((256, 16), dtype=torch.uint8), "U8"),
        },
    ]
    for idx_p, case_tensors in enumerate(packed_cases):
        bad_pq = _write_raw_safetensors(tmp_path / f"bad_pq_{idx_p}.safetensors", case_tensors)
        _assert_exit2(["-i", str(bad_pq), "-o", str(out_p), "-f", "int8_convrot", "--device", "cpu"])

    # 11) Unsupported convrot_groupsize (128) & non-bool convrot ("false" string) rejected fail-closed
    bad_gs_in = _write_raw_safetensors(
        tmp_path / "bad_gs.safetensors",
        {
            "model.layers.0.mlp.up_proj.weight": _tensor_entry(torch.zeros((256, 256), dtype=torch.int8), "I8"),
            "model.layers.0.mlp.up_proj.weight_scale": _tensor_entry(torch.ones((256,), dtype=torch.float32), "F32"),
            "model.layers.0.mlp.up_proj.comfy_quant": (
                "U8",
                [len(b'{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":128}')],
                b'{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":128}',
            ),
        },
    )
    _assert_exit2(["-i", str(bad_gs_in), "-o", str(out_p), "-f", "int8_convrot", "--device", "cpu"])

    bad_str_bool = _write_raw_safetensors(
        tmp_path / "bad_convrot_str.safetensors",
        {
            "model.layers.0.mlp.up_proj.weight": _tensor_entry(torch.zeros((256, 256), dtype=torch.int8), "I8"),
            "model.layers.0.mlp.up_proj.weight_scale": _tensor_entry(torch.ones((256,), dtype=torch.float32), "F32"),
            "model.layers.0.mlp.up_proj.comfy_quant": (
                "U8",
                [len(b'{"format":"int8_tensorwise","convrot":"false"}')],
                b'{"format":"int8_tensorwise","convrot":"false"}',
            ),
        },
    )
    _assert_exit2(["-i", str(bad_str_bool), "-o", str(out_p), "-f", "int8_convrot", "--device", "cpu"])

    # 12) Invalid --chunk-rows (<= 0 or non-multiple of 256) rejected with exit code 2
    for bad_chunk in ("0", "-256", "300"):
        _assert_exit2(["-i", str(valid_st), "-o", str(out_p), "-f", "int8_convrot", "--chunk-rows", bad_chunk, "--device", "cpu"])

    # 13) --verify catches tampered output & CLI exits with code 2 cleanly
    verify_ok_p = tmp_path / "verify_ok.safetensors"
    assert clip_convert.main(["-i", str(valid_st), "-o", str(verify_ok_p), "-f", "int8_convrot", "--device", "cpu", "--verify"]) == 0
    t_ver, m_ver = _read_all_tensors(verify_ok_p)
    tampered_tensors = {
        k: (info.dtype, list(info.shape), cc.tensor_to_bytes(val.contiguous()))
        for k, (info, val) in t_ver.items()
    }
    tampered_w = torch.randint(-127, 128, t_ver["model.layers.0.self_attn.q_proj.weight"][1].shape, dtype=torch.int8)
    tampered_tensors["model.layers.0.self_attn.q_proj.weight"] = _tensor_entry(tampered_w, "I8")
    tampered_p = _write_raw_safetensors(tmp_path / "tampered.safetensors", tampered_tensors, metadata=m_ver)
    src_idx = clip_convert._open_source_index(str(valid_st))
    try:
        cq_map = clip_convert._collect_comfy_quant_by_prefix(src_idx)
        clip_convert._validate_source_descriptors(src_idx, cq_map)
        with pytest.raises(cc.DataIntegrityError, match="verify"):
            clip_convert._verify_converted_tmp_file(
                str(tampered_p),
                src_idx,
                [("model.layers.0.self_attn.q_proj", "int8_convrot")],
                cq_map,
                seed=42,
                device=torch.device("cpu"),
            )
    finally:
        for _sh in src_idx.shards:
            _sh.fh.close()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            clip_convert,
            "_verify_converted_tmp_file",
            lambda *_a, **_kw: (_ for _ in ()).throw(cc.DataIntegrityError("simulated verify failure")),
        )
        _assert_exit2(["-i", str(valid_st), "-o", str(tmp_path / "ver_fail.safetensors"), "-f", "int8_convrot", "--device", "cpu", "--verify"])

    # Real subprocess invocation rejects nvfp4 (exit 2) & succeeds for int8_convrot regardless of CWD
    repo_root = Path(__file__).resolve().parent.parent
    sub_env = dict(os.environ)
    sub_env["PYTHONDONTWRITEBYTECODE"] = "1"
    sub_env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{sub_env['PYTHONPATH']}" if sub_env.get("PYTHONPATH") else str(repo_root)
    sub_res = subprocess.run(
        [sys.executable, "-m", "quantfunc.tools.clip_convert", "-i", str(valid_st), "-o", str(out_p), "-f", "nvfp4"],
        cwd=str(repo_root),
        env=sub_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert sub_res.returncode == 2
    sub_ok = subprocess.run(
        [
            sys.executable,
            "-m",
            "quantfunc.tools.clip_convert",
            "-i",
            str(valid_st),
            "-o",
            str(tmp_path / "sub_ok.safetensors"),
            "-f",
            "int8_convrot",
            "--device",
            "cpu",
            "--verify",
        ],
        cwd=str(repo_root),
        env=sub_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert sub_ok.returncode == 0


def test_clip_convert_fp8_scaled_metadata_strip_and_gemma4_protections(tmp_path: Path) -> None:
    """Verify VLM FP8 protected dequant->BF16, root scaled_fp8 drop, BnB/quantization_config reject, and nested substrings."""
    torch = pytest.importorskip("torch")
    torch.manual_seed(31)

    q_fp8 = (torch.randn((256, 256), dtype=torch.float32) * 4.0).clamp(-300.0, 300.0).to(torch.float8_e4m3fn)
    k_fp8 = (torch.randn((256, 256), dtype=torch.float32) * 4.0).clamp(-300.0, 300.0).to(torch.float8_e4m3fn)
    vis_conv_fp8 = (torch.randn((4, 3, 2, 2, 2), dtype=torch.float32) * 4.0).clamp(-300.0, 300.0).to(torch.float8_e4m3fn)
    sc_scalar = torch.tensor(0.25, dtype=torch.float32)
    sc_row = torch.full((256,), 0.2, dtype=torch.float32)
    sc_inp = torch.tensor(0.5, dtype=torch.float32)
    cq_fp8_b = json.dumps({"format": "float8_e4m3fn"}, separators=(",", ":")).encode("utf-8")

    # Protected BF16 tensors across HF nested substrings and Gemma-4 gates/projections
    prot_bf16: dict[str, Any] = {
        "model.language_model.layers.0.per_layer_input_gate.weight": _tensor_entry(
            torch.randn((256, 256), dtype=torch.bfloat16), "BF16"
        ),
        "model.language_model.per_layer_projection.weight": _tensor_entry(
            torch.randn((256, 256), dtype=torch.bfloat16), "BF16"
        ),
        "model.language_model.per_layer_model_projection.weight": _tensor_entry(
            torch.randn((256, 256), dtype=torch.bfloat16), "BF16"
        ),
        "model.audio_decoder.proj.weight": _tensor_entry(torch.randn((256, 256), dtype=torch.bfloat16), "BF16"),
        "model.language_model.layers.1.linear_attn.proj.weight": _tensor_entry(
            torch.randn((256, 256), dtype=torch.bfloat16), "BF16"
        ),
        "prefix.audio_tower.proj.weight": _tensor_entry(torch.randn((256, 256), dtype=torch.bfloat16), "BF16"),
        "prefix.audio_model.proj.weight": _tensor_entry(torch.randn((256, 256), dtype=torch.bfloat16), "BF16"),
        "prefix.mm_projector.proj.weight": _tensor_entry(torch.randn((256, 256), dtype=torch.bfloat16), "BF16"),
        "prefix.vision_model.proj.weight": _tensor_entry(torch.randn((256, 256), dtype=torch.bfloat16), "BF16"),
        "prefix.vision_tower.proj.weight": _tensor_entry(torch.randn((256, 256), dtype=torch.bfloat16), "BF16"),
        "prefix.multi_modal_projector.proj.weight": _tensor_entry(torch.randn((256, 256), dtype=torch.bfloat16), "BF16"),
        "prefix.audio_projector.proj.weight": _tensor_entry(torch.randn((256, 256), dtype=torch.bfloat16), "BF16"),
    }
    raw_entries: dict[str, tuple[str, list[int], bytes]] = {
        "scaled_fp8": _tensor_entry(torch.empty((2,), dtype=torch.float8_e4m3fn), "F8_E4M3"),
        "model.layers.0.self_attn.q_proj.weight": _tensor_entry(q_fp8, "F8_E4M3"),
        "model.layers.0.self_attn.q_proj.scale_weight": _tensor_entry(sc_scalar, "F32"),
        "model.layers.0.self_attn.q_proj.scale_input": _tensor_entry(sc_inp, "F32"),
        "model.layers.0.self_attn.q_proj.comfy_quant": ("U8", [len(cq_fp8_b)], cq_fp8_b),
        "model.layers.0.self_attn.k_proj.weight": _tensor_entry(k_fp8, "F8_E4M3"),
        "model.layers.0.self_attn.k_proj.weight_scale": _tensor_entry(sc_row, "F32"),
        "model.layers.0.self_attn.k_proj.input_scale": _tensor_entry(sc_inp, "F32"),
        "model.layers.0.self_attn.k_proj.comfy_quant": ("U8", [len(cq_fp8_b)], cq_fp8_b),
        # Protected 2D & 5D VLM/audio FP8 weights with scale_weight -> dequantized cleanly back to BF16
        "visual.blocks.0.attn.qkv.weight": _tensor_entry(q_fp8, "F8_E4M3"),
        "visual.blocks.0.attn.qkv.scale_weight": _tensor_entry(sc_scalar, "F32"),
        "visual.blocks.0.attn.qkv.scale_input": _tensor_entry(sc_inp, "F32"),
        "visual.blocks.0.attn.qkv.comfy_quant": ("U8", [len(cq_fp8_b)], cq_fp8_b),
        "visual.patch_embed.proj.weight": _tensor_entry(vis_conv_fp8, "F8_E4M3"),
        "visual.patch_embed.proj.weight_scale": _tensor_entry(sc_scalar, "F32"),
        "audio_model.layers.0.fc.weight": _tensor_entry(k_fp8, "F8_E4M3"),
        "audio_model.layers.0.fc.weight_scale": _tensor_entry(sc_row, "F32"),
        "audio_model.layers.0.fc.scale_input": _tensor_entry(sc_inp, "F32"),
        "audio_model.layers.0.fc.comfy_quant": ("U8", [len(cq_fp8_b)], cq_fp8_b),
        **prot_bf16,
    }
    src_meta = {
        "format": "pt",
        "_quantization_metadata": json.dumps(
            {"format_version": "1.0", "layers": {"model.layers.0.self_attn.q_proj": {"format": "float8_e4m3fn"}}}
        ),
    }
    fp8_in = _write_raw_safetensors(tmp_path / "fp8_scaled_vlm_gemma4.safetensors", raw_entries, metadata=src_meta)

    for target_fmt, exp_cq_fmt in (("int8_convrot", "int8_tensorwise"), ("a8w4", "asym_w4a8_int8")):
        out_fp = tmp_path / f"out_{target_fmt}.safetensors"
        assert (
            clip_convert.main(
                ["-i", str(fp8_in), "-o", str(out_fp), "-f", target_fmt, "--device", "cpu", "--verify"]
            )
            == 0
        )
        ts, out_meta = _read_all_tensors(out_fp)
        assert out_meta == {"format": "pt"}
        assert "_quantization_metadata" not in out_meta and "quantization_config" not in out_meta
        assert "scaled_fp8" not in ts

        for q_pfx in ("model.layers.0.self_attn.q_proj", "model.layers.0.self_attn.k_proj"):
            assert f"{q_pfx}.scale_input" not in ts
            assert f"{q_pfx}.input_scale" not in ts
            assert f"{q_pfx}.scale_weight" not in ts
            if target_fmt == "a8w4":
                assert f"{q_pfx}.weight_scale" not in ts
            cq_out = json.loads(bytes(ts[f"{q_pfx}.comfy_quant"][1].tolist()).decode("utf-8"))
            assert cq_out["format"] == exp_cq_fmt

        # Protected FP8 2D/5D layers are cleanly dequantized to BF16 and their consumed FP8 aux keys dropped
        for p_fp8, ref_t, ref_s in (
            ("visual.blocks.0.attn.qkv", q_fp8, sc_scalar),
            ("visual.patch_embed.proj", vis_conv_fp8, sc_scalar),
            ("audio_model.layers.0.fc", k_fp8, sc_row.unsqueeze(1)),
        ):
            assert ts[f"{p_fp8}.weight"][0].dtype == "BF16"
            assert torch.allclose(
                ts[f"{p_fp8}.weight"][1].float(),
                (ref_t.float() * ref_s.float()).to(torch.bfloat16).float(),
                atol=1e-4,
            )
            for aux in (".scale_weight", ".weight_scale", ".scale_input", ".input_scale", ".comfy_quant", ".scaled_fp8"):
                assert f"{p_fp8}{aux}" not in ts

        # Protected nested substrings & Gemma-4 BF16 weights remain byte-exact without quantization
        src_ts, _ = _read_all_tensors(fp8_in)
        for pn in prot_bf16:
            assert torch.equal(ts[pn][1], src_ts[pn][1])
            pfx_p = pn.removesuffix(".weight")
            assert f"{pfx_p}.comfy_quant" not in ts

    # Fail-closed rejection: non-empty quantization_config & BnB suffixes (.absmax/.quant_map/.nested_*)
    w_ok = torch.randn((256, 256), dtype=torch.bfloat16)
    qcfg_in = _write_raw_safetensors(
        tmp_path / "bad_qcfg.safetensors",
        {"model.layers.0.self_attn.q_proj.weight": _tensor_entry(w_ok, "BF16")},
        metadata={"quantization_config": json.dumps({"quant_method": "bitsandbytes"})},
    )
    assert clip_convert.main(["-i", str(qcfg_in), "-o", str(tmp_path / "no_qcfg.safetensors"), "-f", "int8_convrot", "--device", "cpu"]) == 2

    qcfg_fp8_in = _write_raw_safetensors(
        tmp_path / "bad_qcfg_fp8.safetensors",
        {"model.layers.0.self_attn.q_proj.weight": _tensor_entry(w_ok, "BF16")},
        metadata={"quantization_config": json.dumps({"quant_method": "fp8"})},
    )
    assert clip_convert.main(["-i", str(qcfg_fp8_in), "-o", str(tmp_path / "no_qcfg2.safetensors"), "-f", "int8_convrot", "--device", "cpu"]) == 2

    for idx_b, bnb_suf in enumerate((".absmax", ".quant_map", ".nested_absmax", ".nested_quant_map")):
        bnb_in = _write_raw_safetensors(
            tmp_path / f"bad_bnb_{idx_b}.safetensors",
            {
                "model.layers.0.self_attn.q_proj.weight": _tensor_entry(w_ok, "BF16"),
                f"model.layers.0.self_attn.q_proj.weight{bnb_suf}": _tensor_entry(torch.ones((16,), dtype=torch.float32), "F32"),
            },
        )
        assert clip_convert.main(["-i", str(bnb_in), "-o", str(tmp_path / f"no_bnb_{idx_b}.safetensors"), "-f", "int8_convrot", "--device", "cpu"]) == 2


def test_clip_convert_2d_scale_k32768_broadcast_and_rejects_1d(tmp_path: Path) -> None:
    """Emit strict 2D (N, 1) F32 INT8 weight_scale for K=32768 eager comfy_kitchen broadcast parity."""
    torch = pytest.importorskip("torch")
    torch.manual_seed(29)

    n_out, k_large = 16, 32768
    w_down = (torch.randn((n_out, k_large), dtype=torch.float32) * 0.03).to(torch.bfloat16)
    emb_w = (torch.randn((n_out, 256), dtype=torch.float32) * 0.02).to(torch.bfloat16)
    in_p = _write_raw_safetensors(
        tmp_path / "mistral3_k32768.safetensors",
        {
            "model.layers.0.mlp.down_proj.weight": _tensor_entry(w_down, "BF16"),
            "model.embed_tokens.weight": _tensor_entry(emb_w, "BF16"),
        },
    )
    out_i8 = tmp_path / "mistral3_k32768_int8.safetensors"
    assert (
        clip_convert.main(
            [
                "-i",
                str(in_p),
                "-o",
                str(out_i8),
                "-f",
                "int8_convrot",
                "--quant-embed",
                "int8_per_row",
                "--device",
                "cpu",
                "--verify",
            ]
        )
        == 0
    )

    ts, _ = _read_all_tensors(out_i8)
    for pfx, src_w, use_rot in (
        ("model.layers.0.mlp.down_proj", w_down, True),
        ("model.embed_tokens", emb_w, False),
    ):
        q_info, q_t = ts[f"{pfx}.weight"]
        ws_info, ws_t = ts[f"{pfx}.weight_scale"]
        assert q_info.dtype == "I8" and ws_info.dtype == "F32"
        assert ws_info.shape == (n_out, 1) and ws_t.shape == (n_out, 1)
        assert ws_t.ndim == q_t.ndim == 2 and ws_t.shape[-1] == 1
        # Stock comfy_kitchen eager fallback (K > 16384) requires scale.dim() == q.dim() and scale.shape[-1] == 1
        deq_rot = q_t.float() * ws_t.float()
        assert deq_rot.shape == src_w.shape
        deq = cc.unrotate_chunk(deq_rot, 256, "cpu") if use_rot else deq_rot
        assert float(torch.nn.functional.cosine_similarity(src_w.float().reshape(-1), deq.reshape(-1), dim=0)) >= 0.999

    # Round-trip re-conversion from 2D (N, 1) INT8 checkpoint to a8w4 succeeds cleanly
    out_a8 = tmp_path / "mistral3_k32768_a8w4.safetensors"
    assert clip_convert.main(["-i", str(out_i8), "-o", str(out_a8), "-f", "a8w4", "--device", "cpu", "--verify"]) == 0

    # Negative control: _verify_converted_tmp_file rejects legacy 1D (N,) weight_scale fail-closed
    bad_entries = {
        k: (info.dtype, list(info.shape), cc.tensor_to_bytes(val.contiguous()))
        for k, (info, val) in ts.items()
    }
    bad_entries["model.layers.0.mlp.down_proj.weight_scale"] = _tensor_entry(
        ts["model.layers.0.mlp.down_proj.weight_scale"][1].reshape(-1), "F32"
    )
    bad_1d = _write_raw_safetensors(tmp_path / "bad_1d_scale.safetensors", bad_entries)
    src_idx = clip_convert._open_source_index(str(in_p))
    try:
        cq_map = clip_convert._collect_comfy_quant_by_prefix(src_idx)
        clip_convert._validate_source_descriptors(src_idx, cq_map)
        with pytest.raises(cc.DataIntegrityError, match="2D F32"):
            clip_convert._verify_converted_tmp_file(
                str(bad_1d),
                src_idx,
                [("model.layers.0.mlp.down_proj", "int8_convrot")],
                cq_map,
                seed=42,
                device=torch.device("cpu"),
            )
    finally:
        src_idx.close()
