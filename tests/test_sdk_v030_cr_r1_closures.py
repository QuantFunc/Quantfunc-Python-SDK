"""Dedicated regression, concurrency, and mutation tests closing all 18 Round-1 CR defects (Seat A & Seat B)."""

from __future__ import annotations

import ctypes
import gc
import importlib
import inspect
import json
import os
import struct
import subprocess
import sys
import threading
import unittest.mock as mock
import weakref
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent


def _write_safetensors(path: Path, header: dict[str, Any], payload: bytes = b"") -> Path:
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + payload)
    return path


def _make_sealed_2key_stub(path: Path, *, slab_bytes: int = 128, meta_bytes: int = 64) -> Path:
    header = {
        "__metadata__": {
            "quantfunc_metadata_kv": "1",
            "quantfunc_model_id": "test_sealed_model",
        },
        "__qf_opaque_slab__": {
            "dtype": "U8",
            "shape": [slab_bytes],
            "data_offsets": [0, slab_bytes],
        },
        "__qf_opaque_meta__": {
            "dtype": "U8",
            "shape": [meta_bytes],
            "data_offsets": [slab_bytes, slab_bytes + meta_bytes],
        },
    }
    return _write_safetensors(path, header, b"\x00" * (slab_bytes + meta_bytes))


def _make_dense_spoof_stub(path: Path) -> Path:
    header = {
        "__metadata__": {
            "quantfunc_metadata_kv": "1",
            "quantfunc_model_id": "spoof_model_id",
        },
        "blocks.0.attn.qkv.weight": {
            "dtype": "BF16",
            "shape": [4, 4],
            "data_offsets": [0, 32],
        },
    }
    return _write_safetensors(path, header, b"\x00" * 32)


def _make_fake_probe_lib(payload: dict[str, Any], *, rc: int = 0) -> Any:
    raw = json.dumps(payload).encode("utf-8")

    def _probe(_path: bytes, _hint: bytes | None, out_buf: Any, out_cap: Any, out_len_ptr: Any) -> int:
        out_len_ptr._obj.value = len(raw) + 1
        if rc != 0:
            return rc
        cap_i = int(out_cap.value if hasattr(out_cap, "value") else out_cap)
        if out_buf is None or cap_i < len(raw) + 1:
            return 10  # QF_ERR_BUFFER_TOO_SMALL
        ctypes.memmove(out_buf, raw + b"\x00", len(raw) + 1)
        return 0

    return SimpleNamespace(
        qf_probe_checkpoint_capabilities_json=_probe,
        _qf_probe_caps_bound=True,
    )


# ── 1. DEFECT-SDK-D1-01 & DEFECT-D6-01: Three-tier probe & ALL 7 family validators ──


def test_d1_01_d6_01_probe_sealed_family_and_all_7_family_validators(tmp_path: Path) -> None:
    from quantfunc.core.checkpoint import probe_or_verify_sealed_family_header
    from quantfunc.models.fibo2 import validate_fibo2_checkpoint
    from quantfunc.models.flux2 import validate_flux2_checkpoint
    from quantfunc.models.flux3 import validate_flux3_checkpoint
    from quantfunc.models.ideogram46 import validate_ideogram46_checkpoint
    from quantfunc.models.qwen_image import validate_qwen_image_checkpoint
    from quantfunc.models.wan import validate_wan22_checkpoint
    from quantfunc.models.zimage import validate_zimage_checkpoint

    sealed = _make_sealed_2key_stub(tmp_path / "sealed.safetensors")
    spoof = _make_dense_spoof_stub(tmp_path / "spoof.safetensors")

    # Tier-2 fallback (lib=None) MUST succeed without TypeError: int() ... dict
    res_t2 = probe_or_verify_sealed_family_header(sealed, "flux2", lib=None)
    assert res_t2["tier"] == 2
    assert res_t2["is_sealed"] is True

    # Tier-1 canonical family match: Engine #95 "qwen_image_21" == SDK "qwenimage21"
    lib_q21 = _make_fake_probe_lib(
        {"family": "qwen_image_21", "component_kind": "dit", "supports_weight_bit_mode": ["w4"]}
    )
    res_t1 = probe_or_verify_sealed_family_header(sealed, "qwenimage21", lib=lib_q21)
    assert res_t1["tier"] == 1
    assert res_t1["capabilities"]["family"] == "qwen_image_21"

    # Tier-1 family alias match: "ltx2" accepted when caller passes accepted_family_aliases=("ltx2",)
    lib_ltx = _make_fake_probe_lib({"family": "ltx2", "component_kind": "dit"})
    res_ltx = probe_or_verify_sealed_family_header(
        sealed, "ltx25", lib=lib_ltx, accepted_family_aliases=("ltx2",)
    )
    assert res_ltx["tier"] == 1

    # Tier-1 empty or "unknown" family MUST fail closed!
    for bad_fam in ("", "unknown", "other_family"):
        lib_bad = _make_fake_probe_lib({"family": bad_fam, "component_kind": "dit"})
        with pytest.raises(ValueError, match="does not match expected"):
            probe_or_verify_sealed_family_header(sealed, "flux2", lib=lib_bad)

    # Tier-1 wrong component_kind MUST fail closed!
    lib_vae = _make_fake_probe_lib({"family": "flux2", "component_kind": "vae"})
    with pytest.raises(ValueError, match="component_kind"):
        probe_or_verify_sealed_family_header(sealed, "flux2", lib=lib_vae)

    # Dense spoof with quantfunc_metadata_kv="1" MUST fail closed!
    with pytest.raises(ValueError, match="spoofed"):
        probe_or_verify_sealed_family_header(spoof, "flux2", lib=None)

    # ALL 7 family validators MUST accept valid Layer-1 2-Key stub AND reject dense spoof!
    validators = [
        ("fibo2", validate_fibo2_checkpoint),
        ("flux2", validate_flux2_checkpoint),
        ("flux3", validate_flux3_checkpoint),
        ("ideogram46", validate_ideogram46_checkpoint),
        ("qwen_image", validate_qwen_image_checkpoint),
        ("wan", validate_wan22_checkpoint),
        ("zimage", validate_zimage_checkpoint),
    ]
    for fam, fn in validators:
        fn(str(sealed), lib=None)
        lib_ok = _make_fake_probe_lib({"family": fam, "component_kind": "dit"})
        fn(str(sealed), lib=lib_ok)
        with pytest.raises(ValueError):
            fn(str(spoof), lib=None)


# ── 2. DEFECT-SDK-D1-02: LTX-2.5 live #95 native_lib ordering & fail-closed ──


def test_d1_02_ltx25_live_native_lib_probe_and_no_embedded_connector_fail_closed(
    tmp_path: Path,
) -> None:
    from quantfunc.models.ltx25 import QuantFuncLTX25Transformer3DModel, _discover_connectors_path

    sealed = _make_sealed_2key_stub(tmp_path / "ltx25_main.safetensors")

    # (a) When #95 reports has_embedded_connector=False, MUST NOT fall back to returning sealed self!
    lib_no_conn = _make_fake_probe_lib(
        {"family": "ltx25", "component_kind": "dit", "has_embedded_connector": False}
    )
    with pytest.raises((FileNotFoundError, ValueError, RuntimeError)):
        _discover_connectors_path(str(sealed), None, required=True, lib=lib_no_conn)

    # (b) When #95 reports has_embedded_connector=True, returns self path cleanly!
    lib_has_conn = _make_fake_probe_lib(
        {"family": "ltx25", "component_kind": "dit", "has_embedded_connector": True}
    )
    found = _discover_connectors_path(str(sealed), None, required=True, lib=lib_has_conn)
    assert found is not None and os.path.samefile(found, sealed)

    # (c) Verify QuantFuncBaseTransformer.from_pretrained passes live native_lib BEFORE _build_extra_create_config
    captured: dict[str, Any] = {}

    def _spy_build(cls, weights_path, **call_kw):
        captured["native_lib"] = call_kw.get("kwargs", {}).get("_native_lib")
        raise RuntimeError("stop-after-build-extra-cfg")

    fake_lib = SimpleNamespace(_marker="live_native_lib_from_pretrained")
    with (
        mock.patch("quantfunc.models.base.load_lib", return_value=fake_lib),
        mock.patch.object(
            QuantFuncLTX25Transformer3DModel,
            "_build_extra_create_config",
            classmethod(_spy_build),
        ),
    ):
        with pytest.raises(RuntimeError, match="stop-after-build-extra-cfg"):
            QuantFuncLTX25Transformer3DModel.from_pretrained(str(sealed), device_id=0)
    assert captured.get("native_lib") is fake_lib


# ── 3. DEFECT-SDK-D1-03 & DEFECT-SDK-D3-04: Causal 3D tile_t=1 & O(K) Preallocated Stitcher ──


def test_d1_03_d3_04_vae_decode_tiled_causal_t1_and_preallocated_stitcher() -> None:
    from quantfunc.core.vae_tile_algebra import CausalTemporalStitcher, stitch_temporal_chunks
    from quantfunc.models.vae import QuantFuncVAE

    # (a) CausalTemporalStitcher single preallocated buffer & exact parity with stitch_temporal_chunks
    c0 = torch.linspace(0.0, 1.0, 1 * 3 * 5 * 4 * 4).reshape(1, 3, 5, 4, 4)
    c1 = torch.linspace(1.0, 2.0, 1 * 3 * 5 * 4 * 4).reshape(1, 3, 5, 4, 4)
    c2 = torch.linspace(2.0, 3.0, 1 * 3 * 5 * 4 * 4).reshape(1, 3, 5, 4, 4)
    stitcher = CausalTemporalStitcher(13, dim=2)
    stitcher.append(c0, overlap_prev_out=0)
    ptr0 = stitcher._out.data_ptr()  # type: ignore[union-attr]
    stitcher.append(c1, overlap_prev_out=1)
    assert stitcher._out.data_ptr() == ptr0  # type: ignore[union-attr]
    stitcher.append(c2, overlap_prev_out=1)
    assert stitcher._out.data_ptr() == ptr0  # type: ignore[union-attr]
    out_inc = stitcher.finalize()
    out_ref = stitch_temporal_chunks([(c0, 0), (c1, 1), (c2, 1)], dim=2)
    assert out_inc.shape == (1, 3, 13, 4, 4)
    assert torch.allclose(out_inc, out_ref, atol=1e-6)

    # (b) Live QuantFuncVAE.decode_tiled(tile_t=1, overlap_t=1) on causal 3D VAE (r_t=4, is_causal_t=True)
    from quantfunc.models.vae import FastVAECheckpointInfo

    info = FastVAECheckpointInfo(
        path=Path("/tmp/fake_wan21_vae.safetensors"),
        arch="wan21",
        family="wan",
        key_style="diffusers",
        quant="bf16",
        latent_channels=16,
        in_channels=3,
        out_channels=3,
        spatial_compression_ratio=8,
        temporal_compression_ratio=4,
        patch_size=1,
        temporal_kernel=3,
        latent_dim=5,
        is_video=True,
        has_encoder=False,
        truncates_unaligned_video_frames=False,
        pad_channel_value=None,
        has_bn=False,
        has_quant_conv=False,
        has_post_quant_conv=False,
        checkpoint_dtype="bf16",
    )
    decoded_t_lens: list[int] = []

    decoded_calls: list[dict[str, Any]] = []
    encoded_calls: list[dict[str, Any]] = []

    def _fake_decode_native(z_in: torch.Tensor, **kw: Any) -> torch.Tensor:
        b, _c, t, h, w = z_in.shape
        decoded_t_lens.append(int(t))
        decoded_calls.append({"shape": tuple(z_in.shape), **kw})
        t_out = 1 + (t - 1) * 4
        return torch.ones((b, 3, t_out, h * 8, w * 8), dtype=torch.float32)

    def _fake_encode_native(x_in: torch.Tensor, **kw: Any) -> tuple[torch.Tensor, bool]:
        b, _c, t, h, w = x_in.shape
        encoded_calls.append({"shape": tuple(x_in.shape), **kw})
        t_lat = 1 + max(0, t - 1) // 4
        return_moments = bool(kw.get("return_moments", False))
        ch_out = 32 if return_moments else 16
        return torch.zeros((b, ch_out, t_lat, h // 8, w // 8), dtype=torch.float32), return_moments

    info_enc = FastVAECheckpointInfo(
        path=Path("/tmp/fake_wan21_vae.safetensors"),
        arch="wan21",
        family="wan",
        key_style="diffusers",
        quant="bf16",
        latent_channels=16,
        in_channels=3,
        out_channels=3,
        spatial_compression_ratio=8,
        temporal_compression_ratio=4,
        patch_size=1,
        temporal_kernel=3,
        latent_dim=5,
        is_video=True,
        has_encoder=True,
        truncates_unaligned_video_frames=False,
        pad_channel_value=None,
        has_bn=False,
        has_quant_conv=False,
        has_post_quant_conv=False,
        checkpoint_dtype="bf16",
    )
    vae = QuantFuncVAE(info_enc, native_handle=None, device="cpu", compute_dtype=torch.float32)
    vae._decode_native = _fake_decode_native  # type: ignore[method-assign]
    vae._encode_native = _fake_encode_native  # type: ignore[method-assign]
    vae.enable_tiling(tile_sample_min_height=128, tile_sample_min_width=128)
    vae.enable_slicing()
    assert vae.use_tiling is True
    assert vae.use_slicing is True

    z = torch.zeros((1, 16, 4, 4, 4), dtype=torch.float32)
    out = vae.decode_tiled(z, tile_t=1, overlap_t=1, tile_y=4, tile_x=4, overlap=0, return_dict=False)[0]
    assert out.shape == (1, 3, 13, 32, 32)
    assert all(t >= 2 for t in decoded_t_lens), f"Expected causal clamp tt>=2, got {decoded_t_lens}"

    # (c) Live QuantFuncVAE.decode(z_b2, timestep=...) & encode(x_b2) MUST route through use_slicing + use_tiling!
    decoded_calls.clear()
    z_b2 = torch.zeros((2, 16, 2, 20, 20), dtype=torch.float32)
    out_live_dec = vae.decode(z_b2, timestep=torch.full((2,), 0.05), return_dict=False)[0]
    assert out_live_dec.shape == (2, 3, 5, 160, 160)
    assert len(decoded_calls) == 2, f"use_slicing must split B=2 into 2 calls, got {len(decoded_calls)}"
    assert all(c["shape"][0] == 1 and c.get("tile_h", 0) > 0 and c.get("tile_w", 0) > 0 for c in decoded_calls)
    assert all(abs(float(c.get("decode_timestep", -1.0)) - 0.05) < 1e-6 for c in decoded_calls)

    encoded_calls.clear()
    x_b2 = torch.zeros((2, 3, 5, 160, 160), dtype=torch.float32)
    out_live_enc = vae.encode(x_b2, return_moments=True, return_dict=False)[0]
    assert out_live_enc.parameters.shape == (2, 32, 2, 20, 20)
    assert len(encoded_calls) == 2, f"use_slicing must split encode B=2 into 2 calls, got {len(encoded_calls)}"
    assert all(c["shape"][0] == 1 and c.get("tile_h", 0) > 0 and c.get("tile_w", 0) > 0 for c in encoded_calls)


# ── 4. DEFECT-SDK-D1-04, D3-02, D3-03: 5D BCTHW, ProvenanceRegistry, single-DCT, small-ref exempt, H3-Image & quota ──


def test_d1_04_d3_02_d3_03_ycbcra_provenance_single_dct_exempt_and_quota() -> None:
    from quantfunc.core import cond_select_providers as csp
    from quantfunc.core._cond_select import spatial_anchor as sa
    from quantfunc.core._cond_select import ycbcra_dct as yd
    from quantfunc.core.cond_select import CondKeepEntry, ConditionSelectConfig
    from quantfunc.models.minimax_h3_image import QuantFuncMiniMaxH3ImageTransformer2DModel

    # (a) 5D [B, C, T, H, W] with is_video=None MUST infer video (not image!)
    vid = torch.rand((1, 3, 5, 64, 64), dtype=torch.float32)
    packed = yd.encode_compact_provenance_payload(vid, is_video=None)
    assert packed is not None and packed.orig_t == 5 and packed.luma_u8 is not None

    # (b) ProvenanceRegistry._by_fp must NOT leak entries when _by_id evicts past cap + .clone() lookup hit
    reg = yd.ProvenanceRegistry(max_total_bytes=1024)
    last_lat: torch.Tensor | None = None
    for i in range(10):
        t_lat = torch.full((1, 4, 4, 4), float(i + 1))
        px = np.full((1, 3, 16, 16), i % 250, dtype=np.uint8)
        payload = yd.encode_compact_provenance_payload(px, is_video=False)
        assert payload is not None
        reg.record(t_lat, payload)
        last_lat = t_lat
    assert reg._total_bytes <= 1024
    assert len(reg._by_fp) <= len(reg._by_id)
    assert len(reg._by_fp) == len(reg._fp_refcounts)
    assert last_lat is not None
    cloned_hit = reg.lookup(last_lat.clone())
    assert cloned_hit is not None and cloned_hit.orig_h == 16 and cloned_hit.orig_w == 16

    # (c) Frame-0 CPU single DCT: _compute_intra_macroblock_signals is NOT redundantly re-run on frame 0!
    frames_u8 = np.random.default_rng(0).integers(0, 255, size=(3, 32, 32, 3), dtype=np.uint8)
    luma_pad = np.random.default_rng(1).uniform(0.0, 255.0, size=(3, 32, 32)).astype(np.float32)
    prov = sa.NativeMacroblockProvider()
    cfg = ConditionSelectConfig(enabled=True)
    with mock.patch.object(yd, "_compute_intra_macroblock_signals", wraps=yd._compute_intra_macroblock_signals) as m_intra:
        _msq, res_sum, _skip = prov._compute_signals(
            luma_pad, is_video=True, config=cfg, skip_frame0_intra=True
        )
    assert m_intra.call_count == 0, f"Expected 0 redundant frame-0 intra DCT calls, got {m_intra.call_count}"
    assert res_sum.shape == (3, 2, 2)
    with (
        mock.patch.dict(os.environ, {"QF_COND_SELECT_DEVICE": "cpu"}),
        mock.patch.object(yd, "_compute_intra_macroblock_signals", wraps=yd._compute_intra_macroblock_signals) as m_intra_e2e,
    ):
        entry_vid = prov.compute_entry(
            frames_u8,
            cond_index=0,
            orig_grid=(3, 2, 2),
            config=cfg,
            is_video=True,
        )
    assert entry_vid.orig_tokens == 12
    # Called only for Y/Cb/Cr inside _compute_intra_ycbcra_macroblock_signals_cpu (3 channels), NOT +1 extra redundant Y pass!
    assert m_intra_e2e.call_count == 3, f"Expected 3 channel DCT calls (Y,Cb,Cr) with zero frame-0 Y duplicate, got {m_intra_e2e.call_count}"

    # (d) is_small_ref_exempt wired in auto mode + MiniMax-H3-Image _apply_auto_bind_plan_guards
    h3_img = QuantFuncMiniMaxH3ImageTransformer2DModel.__new__(QuantFuncMiniMaxH3ImageTransformer2DModel)
    small_mask = tuple([True] * 4 + [False] * 12)
    small_entry = CondKeepEntry(cond_index=0, orig_grid=(1, 4, 4), keep_mask=small_mask)
    object.__setattr__(small_entry, "_orig_hw", (64, 64))
    plan_small = SimpleNamespace(
        entries=(small_entry,),
        step_ref_keep_masks=[small_entry],
        text_keep_plan=None,
        audio_entries=(),
        schedule=None,
    )
    guarded_small = h3_img._apply_auto_bind_plan_guards(plan_small, is_auto=True)
    # 16 tokens <= 64 and 64x64 <= 256x256 -> exempted -> drop_frac == 0.0 < 0.10 -> omitted!
    assert guarded_small is None or getattr(guarded_small, "entries", ()) == () or getattr(guarded_small, "step_ref_keep_masks", None) is None

    # Explicit user mode (is_auto=False) does NOT exempt small refs or enforce 0.10 floor!
    plan_explicit = SimpleNamespace(
        entries=(small_entry,),
        step_ref_keep_masks=[small_entry],
        text_keep_plan=None,
        audio_entries=(),
        schedule=None,
    )
    guarded_explicit = h3_img._apply_auto_bind_plan_guards(plan_explicit, is_auto=False)
    assert guarded_explicit is not None and len(getattr(guarded_explicit, "entries", ())) == 1

    # (e) Score-ranked apply_multi_ref_fair_quota prefers higher-scored tokens over lower-scored prefix
    sparse_m = tuple([False] * 19 + [True])  # only 1/20 kept; fair quota top-up must pick highest-scored tail!
    e1 = CondKeepEntry(cond_index=0, orig_grid=(1, 4, 5), keep_mask=sparse_m)
    e2 = CondKeepEntry(cond_index=1, orig_grid=(1, 4, 5), keep_mask=sparse_m)
    scores1 = np.arange(20, dtype=np.float32)  # tail tokens [10..19] have highest scores!
    scores2 = np.arange(20, dtype=np.float32)
    trimmed = sa.apply_multi_ref_fair_quota([e1, e2], min_keep_ratio=0.5, score_arrays=[scores1, scores2])
    kept_idx = [i for i, v in enumerate(trimmed[0].keep_mask) if v]
    assert kept_idx == list(range(10, 20)), f"Expected highest-scored tail tokens [10..19], got {kept_idx}"


# ── 5. DEFECT-SDK-D1-05 & D3-01: Introspection deepcopy, negative dlsym cache, resolve_ref_vlm_prompt ──


def test_d1_05_d3_01_introspection_deepcopy_negative_dlsym_and_vlm_prompt(tmp_path: Path) -> None:
    from quantfunc.native._handle import introspection
    from quantfunc.native.loader import _bind_optional_signature_group
    from quantfunc.pipelines._common import resolve_refine_prompt_context

    # (a) Introspection cache deepcopy: mutating returned nested list MUST NOT pollute cache!
    ckpt = _make_sealed_2key_stub(tmp_path / "deep.safetensors")
    lib = _make_fake_probe_lib(
        {
            "family": "flux2",
            "component_kind": "dit",
            "supports_weight_bit_mode": ["w4", "a4w3"],
            "nested": {"k": [1, 2]},
        }
    )
    introspection._PROBE_CAP_CACHE.clear()
    first = introspection.probe_checkpoint_capabilities(lib, str(ckpt), hint_arch="flux2")
    assert first is not None
    first["supports_weight_bit_mode"].append("CORRUPTED")
    first["nested"]["k"].append(999)
    second = introspection.probe_checkpoint_capabilities(lib, str(ckpt), hint_arch="flux2")
    assert second is not None
    assert second["supports_weight_bit_mode"] == ["w4", "a4w3"]
    assert second["nested"]["k"] == [1, 2]

    # (b) Negative sentinel cache in _bind_optional_signature_group: 0 repeat dlsym misses!
    lookups: list[str] = []

    class _FakeLib:
        def __getattr__(self, name: str) -> Any:
            if name.startswith("qf_"):
                lookups.append(name)
                raise AttributeError(name)
            raise AttributeError(name)

    flib = _FakeLib()
    for _ in range(25):
        ok = _bind_optional_signature_group(
            flib,
            (("qf_nonexistent_sym_cr1", ctypes.c_int, []),),
            "_qf_missing_group_test",
        )
        assert ok is False
    assert len(lookups) == 1, f"Expected single dlsym lookup cached as False, got {len(lookups)}"

    # (c) REAL unmocked resolve_ref_vlm_prompt + resolve_refine_prompt_context + minimax_h3 refine entry (UT-5.5)
    from quantfunc._enhance.vlm_prompt import _DEFAULT_VLM_POS_TEXT, resolve_ref_vlm_prompt
    from quantfunc.pipelines.minimax_h3 import build_minimax_h3_refine_backend

    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("QF_ENHANCE_REF_VLM_ENCODE", None)
        assert resolve_ref_vlm_prompt("refine", "cyberpunk neon rain", "auto") == (
            True,
            "<Picture 1> cyberpunk neon rain",
        )
        assert resolve_ref_vlm_prompt("redraw", "cyberpunk neon rain", "auto") == (
            True,
            "<Picture 1> cyberpunk neon rain",
        )
        assert resolve_ref_vlm_prompt("refine", "", "auto") == (True, f"<Picture 1> {_DEFAULT_VLM_POS_TEXT}")
        assert resolve_ref_vlm_prompt("refine", "cyberpunk neon rain", "off") == (False, "cyberpunk neon rain")

    with mock.patch.dict(os.environ, {"QF_ENHANCE_REF_VLM_ENCODE": "off"}, clear=False):
        assert resolve_ref_vlm_prompt("refine", "cyberpunk neon rain", "auto") == (False, "cyberpunk neon rain")

    seen_prompts: list[str] = []

    class _FakeH3RefinePipe:
        def __init__(self) -> None:
            self.transformer = SimpleNamespace(
                _weights_path="/tmp/minimax_h3_ref2va.safetensors",
                _device_id=0,
                dtype=torch.float32,
                parallel_config=None,
            )
            self.vae = SimpleNamespace(_native_handle=None)

        def encode_prompt(self, prompt: str, **_kw: Any) -> tuple[torch.Tensor]:
            seen_prompts.append(prompt)
            return (torch.zeros((1, 4, 8)),)

    fake_pipe = _FakeH3RefinePipe()
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("QF_ENHANCE_REF_VLM_ENCODE", None)
        ctx_on = resolve_refine_prompt_context(
            fake_pipe, prompt="cyberpunk neon rain", eff_mode="refine", ref_vlm_encode="auto"
        )
        assert ctx_on["use_vlm_ref"] is True
        assert seen_prompts[-1] == "<Picture 1> cyberpunk neon rain"

        build_minimax_h3_refine_backend(fake_pipe, prompt="studio portrait")
        assert seen_prompts[-1] == "<Picture 1> studio portrait"

    with mock.patch.dict(os.environ, {"QF_ENHANCE_REF_VLM_ENCODE": "off"}, clear=False):
        build_minimax_h3_refine_backend(fake_pipe, prompt="studio portrait")
        assert seen_prompts[-1] == "studio portrait"


# ── 6. DEFECT-D4-01 & DEFECT-D4-02: Concurrent UAF/Double-Free torture & nonblocking GC __del__ ──


def test_d4_01_d4_02_concurrent_uaf_torture_and_nonblocking_gc_del() -> None:
    from quantfunc.native import handle
    from quantfunc.native._handle import wire_transport as _w

    _w._drain_deferred_raw_c_destroys(suppress_errors=True)

    # (a) Concurrent UAF & Double-Free torture on NativeVaeHandle.unload_vram + destroy()
    entered = threading.Event()
    release = threading.Event()
    events: list[str] = []

    def _fake_unload(_h: Any, _n: int, out_freed: Any) -> int:
        events.append("unload_enter")
        entered.set()
        release.wait(timeout=5.0)
        out_freed._obj.value = 1024
        events.append("unload_exit")
        return 0

    def _fake_destroy(_h: Any) -> int:
        events.append("destroy")
        return 0

    fake_lib = SimpleNamespace(
        qf_vae_unload_vram=_fake_unload,
        qf_vae_destroy=_fake_destroy,
        qf_vae_resident_vram_bytes=lambda _h, _out: 0,
    )
    vh = handle.NativeVaeHandle.__new__(handle.NativeVaeHandle)
    vh.lib = fake_lib
    vh.vae = ctypes.c_void_p(0x1001)
    vh.device_id = 0
    vh.capacity_bytes = 0
    vh.host_weight_bytes = 0
    vh.model_arch = "flux2"
    vh._destroying = False
    vh._destroy_lock = threading.RLock()
    vh._active_native_calls = 0
    vh._retire_when_idle = False

    t_worker = threading.Thread(target=lambda: vh.unload_vram(1024))
    t_worker.start()
    assert entered.wait(timeout=5.0)

    # Concurrently call destroy() twice while worker is inside C function!
    vh.destroy()
    vh.destroy()
    assert "destroy" not in events, f"UAF: destroy ran while unload_vram active! events={events}"

    release.set()
    t_worker.join(timeout=5.0)
    assert events == ["unload_enter", "unload_exit", "destroy"], f"Unexpected order: {events}"

    # (b) Concurrent UAF torture on FastClipEncoder.unload_vram + destroy()
    from quantfunc.models.clip import FastClipEncoder

    clip_entered = threading.Event()
    clip_release = threading.Event()
    clip_events: list[str] = []

    fake_clip_lib = SimpleNamespace(
        qf_clip_unload_vram=lambda _h, _out: (
            clip_events.append("clip_unload_enter"),
            clip_entered.set(),
            clip_release.wait(timeout=5.0),
            clip_events.append("clip_unload_exit"),
            0,
        )[-1],
        qf_clip_destroy=lambda _h: (clip_events.append("clip_destroy") or 0),
        qf_clip_resident_vram_bytes=lambda _h, _out: 0,
    )
    ch = handle.NativeClipHandle.__new__(handle.NativeClipHandle)
    ch.lib = fake_clip_lib
    ch._raw_ptr = ctypes.c_void_p(0x2002)
    ch.handle = ch._raw_ptr
    ch.device_id = 0
    ch.model_arch = "qwen25vl"
    ch._destroying = False
    ch._lock = threading.RLock()
    ch._destroy_lock = ch._lock
    ch._active_native_calls = 0
    ch._retire_when_idle = False

    enc = FastClipEncoder.__new__(FastClipEncoder)
    enc._clip_handle = ch
    enc._handle = ch._raw_ptr
    enc._lib = fake_clip_lib
    enc._closed = False
    enc._lock = threading.RLock()

    t_clip = threading.Thread(target=lambda: enc.unload_vram(1024))
    t_clip.start()
    assert clip_entered.wait(timeout=5.0)
    ch.destroy()
    assert "clip_destroy" not in clip_events, f"UAF on FastClipEncoder: {clip_events}"
    clip_release.set()
    t_clip.join(timeout=5.0)
    assert clip_events == ["clip_unload_enter", "clip_unload_exit", "clip_destroy"], clip_events

    # (c) Non-blocking GC __del__ across ALL 5 handle types MUST NOT synchronously invoke C destroy!
    sync_calls: list[str] = []
    lib_all = SimpleNamespace(
        qf_clip_destroy=lambda _h: (sync_calls.append("clip") or 0),
        qf_xfm_session_end=lambda _s: (sync_calls.append("xfm_sess") or 0),
        qf_xfm_destroy=lambda _h: (sync_calls.append("xfm") or 0),
        qf_vae_destroy=lambda _h: (sync_calls.append("vae") or 0),
        qf_audio_vae_destroy=lambda _h: (sync_calls.append("audio_vae") or 0),
        qf_upscaler_destroy=lambda _h: (sync_calls.append("upscaler") or 0),
    )

    h_clip = handle.NativeClipHandle.__new__(handle.NativeClipHandle)
    h_clip.lib = lib_all
    h_clip._raw_ptr = ctypes.c_void_p(0x3001)
    h_clip.handle = h_clip._raw_ptr
    h_clip._destroying = False
    h_clip._lock = threading.RLock()
    h_clip._destroy_lock = h_clip._lock
    h_clip._active_native_calls = 0
    h_clip._retire_when_idle = False
    h_clip.destroy_nonblocking()

    h_xfm = handle.QFEngineHandle.__new__(handle.QFEngineHandle)
    h_xfm.lib = lib_all
    h_xfm.xfm = ctypes.c_void_p(0x3002)
    h_xfm.current_session = ctypes.c_void_p(0x3003)
    h_xfm._destroying = False
    h_xfm._destroy_lock = threading.RLock()
    h_xfm._active_native_calls = 0
    h_xfm._retire_when_idle = False
    h_xfm.destroy_nonblocking()

    h_vae = handle.NativeVaeHandle.__new__(handle.NativeVaeHandle)
    h_vae.lib = lib_all
    h_vae.vae = ctypes.c_void_p(0x3004)
    h_vae._destroying = False
    h_vae._destroy_lock = threading.RLock()
    h_vae._active_native_calls = 0
    h_vae._retire_when_idle = False
    h_vae.destroy_nonblocking()

    h_avae = handle.NativeAudioVaeHandle.__new__(handle.NativeAudioVaeHandle)
    h_avae.lib = lib_all
    h_avae.audio_vae = ctypes.c_void_p(0x3005)
    h_avae._destroying = False
    h_avae._destroy_lock = threading.RLock()
    h_avae._active_native_calls = 0
    h_avae._retire_when_idle = False
    h_avae.destroy_nonblocking()

    h_up = handle.NativeUpscalerHandle.__new__(handle.NativeUpscalerHandle)
    h_up.lib = lib_all
    h_up.upscaler = ctypes.c_void_p(0x3006)
    h_up._destroying = False
    h_up._destroy_lock = threading.RLock()
    h_up._active_native_calls = 0
    h_up._retire_when_idle = False
    h_up.destroy_nonblocking()

    assert sync_calls == [], f"destroy_nonblocking() MUST NOT call C destroy synchronously! got {sync_calls}"
    drained = _w._drain_deferred_raw_c_destroys(suppress_errors=True)
    assert drained >= 6
    assert set(sync_calls) == {"clip", "xfm_sess", "xfm", "vae", "audio_vae", "upscaler"}


# ── 7. DEFECT-D4-03: _instance_lock & unload_vram(nonblocking=True) active session guard ──


def test_d4_03_instance_lock_and_unload_vram_nonblocking_race() -> None:
    from quantfunc.models.base import QuantFuncBaseTransformer

    m = QuantFuncBaseTransformer.__new__(QuantFuncBaseTransformer)
    torch.nn.Module.__init__(m)
    m._instance_lock = threading.RLock()
    m._active_session_owner_tid = None
    m._closed = False
    unload_called = False

    class _FakeHandle:
        device_id = 0
        current_session = None

        def unload_vram(self, _n: int) -> int:
            nonlocal unload_called
            unload_called = True
            return 1024

    m._handle = _FakeHandle()  # type: ignore[assignment]
    m._release_scratch = lambda: None  # type: ignore[method-assign]
    m._end_session_if_open = lambda: None  # type: ignore[method-assign]

    # Simulate another thread holding the active session slot
    m._active_session_owner_tid = threading.get_ident() + 12345
    freed = m.unload_vram(1024, nonblocking=True)
    assert freed == 0
    assert unload_called is False

    # Once released, unload_vram succeeds cleanly!
    m._active_session_owner_tid = None
    freed2 = m.unload_vram(1024, nonblocking=True)
    assert freed2 == 1024
    assert unload_called is True


# ── 8. DEFECT-D4-04: Windows Atomic Store mandatory pair_id & dll_hygiene find_spec ──


def test_d4_04_windows_atomic_store_mandatory_pair_id_and_dll_hygiene(tmp_path: Path) -> None:
    from quantfunc.native import dll_hygiene, installer
    from quantfunc.native._installer import atomic_store as _a

    # (a) Missing / None / invalid pair_id MUST fail closed!
    valid_rel_dir = "releases/0.0.30-linux_x86_64-cu12-0123456789ab"
    for bad_doc in (
        {"version": "0.0.30", "rel_dir": valid_rel_dir},
        {"version": "0.0.30", "rel_dir": valid_rel_dir, "pair_id": None},
        {"version": "0.0.30", "rel_dir": valid_rel_dir, "pair_id": ""},
        {"version": "0.0.30", "rel_dir": valid_rel_dir, "pair_id": "not-hex-xyz"},
    ):
        with pytest.raises(ValueError, match="pair_id"):
            _a.validate_active_pointer_doc(tmp_path / "engine_store", bad_doc)

    # (b) commit_staging_release + resolve_active_release_dir + gc_stale_releases + has_ready_so
    store_root = tmp_path / "engine_store"
    staging_old = store_root / "releases" / "staging-old"
    staging_old.mkdir(parents=True)
    (staging_old / "libquantfunc.so").write_bytes(b"old-core")
    old_rel, _old_rel_str = _a.commit_staging_release(
        store_root,
        staging_old,
        version="0.0.29",
        gpu_set="linux_x86_64",
        cuda_major=12,
        pair_id="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    )
    assert old_rel.is_dir()

    staging_new = store_root / "releases" / "staging-new"
    staging_new.mkdir(parents=True)
    (staging_new / "libquantfunc.so").write_bytes(b"new-core")
    new_rel, new_rel_str = _a.commit_staging_release(
        store_root,
        staging_new,
        version="0.0.30",
        gpu_set="linux_x86_64",
        cuda_major=12,
        pair_id="bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
    )
    # Missing embedded pair_id inside host binary MUST fail closed!
    with pytest.raises(ValueError, match="pair_id mismatch"):
        _a.resolve_active_release_dir(store_root)

    with mock.patch.object(_a._b, "elf_pair_id", return_value="bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"):
        resolved_pair = _a.resolve_active_release_dir(store_root)
        assert resolved_pair is not None
        host_p, rel_s = resolved_pair
        assert Path(host_p).parent == new_rel.resolve()
        assert rel_s == new_rel_str

        removed = _a.gc_stale_releases(store_root, grace_sec=0.0, now=1e12)
        assert _old_rel_str in removed
        assert not old_rel.exists()
        assert new_rel.exists()

        # has_ready_so must consult active.json release dir!
        with (
            mock.patch.object(installer, "default_engine_dir", return_value=str(tmp_path)),
            mock.patch.object(installer, "_engine_bin_dir", return_value=str(store_root)),
            mock.patch.object(installer, "_has_local_build_lock", return_value=False),
            mock.patch.dict(os.environ, {}, clear=False),
        ):
            os.environ.pop("QUANTFUNC_LIB_PATH", None)
            os.environ.pop("QUANTFUNC_SO_PATH", None)
            assert installer.has_ready_so(engine_dir=tmp_path) is True

    # (c) dll_hygiene.collect_windows_dll_dirs discovers torch/lib via find_spec without importing torch
    fake_torch_root = tmp_path / "fake_site" / "torch"
    (fake_torch_root / "lib").mkdir(parents=True)
    fake_spec = SimpleNamespace(
        origin=str(fake_torch_root / "__init__.py"),
        submodule_search_locations=[str(fake_torch_root)],
    )
    saved_torch = sys.modules.pop("torch", None)
    try:
        with mock.patch("importlib.util.find_spec", return_value=fake_spec):
            dirs = dll_hygiene.collect_windows_dll_dirs(str(tmp_path / "quantfunc.dll"))
        assert str((fake_torch_root / "lib").resolve()) in dirs
        assert "torch" not in sys.modules
    finally:
        if saved_torch is not None:
            sys.modules["torch"] = saved_torch


# ── 9. DEFECT-D5-01 & DEFECT-D5-02: handle.__all__ (83), importlib.reload() on ALL 6 facades, zero leak ──


def test_d5_01_d5_02_facade_all_83_reload_all_6_and_zero_owner_leak() -> None:
    import quantfunc.cli as qf_cli
    import quantfunc.accelerate.hooks as qf_ahooks
    import quantfunc.accelerate.serving as qf_aserving
    import quantfunc.core.cond_select_providers as qf_csp
    import quantfunc.enhance as qf_enh
    import quantfunc.models.minimax_h3_vae as qf_h3vae
    import quantfunc.native.handle as qf_handle
    import quantfunc.native.installer as qf_inst

    # (a) handle.__all__ must preserve full 83+ export surface!
    assert len(qf_handle.__all__) >= 80
    assert "QFEngineHandle" in qf_handle.__all__
    assert "CREATE_CONFIG_ALLOWLIST" in qf_handle.__all__
    assert "SESSION_OPTIONS_ALLOWLIST" in qf_handle.__all__

    # (b) importlib.reload() MUST succeed on ALL 8 facades with ZERO pollution of default_owner.__dict__!
    facades = [qf_enh, qf_cli, qf_handle, qf_inst, qf_h3vae, qf_csp, qf_ahooks, qf_aserving]
    for mod in facades:
        default_owner = object.__getattribute__(mod, "__dict__").get("__qf_facade_default_owner__")
        assert default_owner is not None
        before_owner_keys = set(default_owner.__dict__.keys())
        reloaded = importlib.reload(mod)
        after_owner_keys = set(default_owner.__dict__.keys())
        assert reloaded is mod
        assert mod.__name__
        assert hasattr(mod, "__qf_facade_owners__")
        polluted = sorted(after_owner_keys - before_owner_keys)
        assert polluted == [], f"importlib.reload({mod.__name__}) polluted default_owner.__dict__: {polluted}"

    # (c) mock.patch(..., create=True) MUST clean up _owners on exit (0 key leak!)
    owners = qf_enh.__qf_facade_owners__
    assert "_cr1_ephemeral_key" not in owners
    with mock.patch.object(qf_enh, "_cr1_ephemeral_key", 123, create=True):
        assert qf_enh._cr1_ephemeral_key == 123
    assert "_cr1_ephemeral_key" not in owners
    assert not hasattr(qf_enh, "_cr1_ephemeral_key")

    # (d) Nested monkeypatch 1->2->1, None->None, "A"->"B" + 100-swap weakref leak check
    orig_fn = qf_enh.detect_face_tracks
    with mock.patch.object(qf_enh, "detect_face_tracks", "A"):
        assert qf_enh.detect_face_tracks == "A"
        with mock.patch.object(qf_enh, "detect_face_tracks", "B"):
            assert qf_enh.detect_face_tracks == "B"
        assert qf_enh.detect_face_tracks == "A"
    assert qf_enh.detect_face_tracks is orig_fn

    with mock.patch.object(qf_enh, "_cr1_none_key", None, create=True):
        assert qf_enh._cr1_none_key is None
        with mock.patch.object(qf_enh, "_cr1_none_key", None):
            assert qf_enh._cr1_none_key is None
    assert "_cr1_none_key" not in owners

    class _SentinelObj:
        pass

    wrefs: list[weakref.ref[Any]] = []
    for _ in range(100):
        obj = _SentinelObj()
        wrefs.append(weakref.ref(obj))
        with mock.patch.object(qf_enh, "detect_face_tracks", obj):
            assert qf_enh.detect_face_tracks is obj
    del obj
    gc.collect()
    assert all(w() is None for w in wrefs), "Strong reference leak across 100 facade mock swaps!"


# ── 10. DEFECT-D5-03: Cold-import MultiStageRunner / protocols subprocess test ──


def test_d5_03_cold_import_protocols_subprocess() -> None:
    script = """
import sys, threading
import quantfunc.sampling.runner as runner
from quantfunc.core.protocols import get_stage_resource_coordinator, get_step_observer

# Verify ZERO L1->L3 upward import of quantfunc.accelerate during cold import of sampling.runner!
assert "quantfunc.accelerate.serving" not in sys.modules
assert "quantfunc.accelerate.hooks" not in sys.modules

barrier = threading.Barrier(2, timeout=3.0)
results = {}

def _worker(tag: str) -> None:
    barrier.wait()
    coord = get_stage_resource_coordinator()
    obs = get_step_observer()
    results[tag] = (type(coord).__name__, type(obs).__name__)
    assert hasattr(coord, "apply_runtime_overrides") and hasattr(coord, "restore_runtime_overrides")
    assert hasattr(obs, "pipe_session") and hasattr(obs, "attach_session_hooks")

t1 = threading.Thread(target=_worker, args=("t1",))
t2 = threading.Thread(target=_worker, args=("t2",))
t1.start(); t2.start()
t1.join(timeout=5.0); t2.join(timeout=5.0)
assert results == {
    "t1": ("_CoreStageResourceCoordinator", "_CoreStepObserver"),
    "t2": ("_CoreStageResourceCoordinator", "_CoreStepObserver"),
}, f"Unexpected cold concurrent results: {results}"
print("COLD_IMPORT_OK", results)
"""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "COLD_IMPORT_OK" in proc.stdout


# ── 11. DEFECT-D5-04: cli.py monkeypatch coherence across _cli/* ──


def test_d5_04_cli_monkeypatch_coherence(capsys: pytest.CaptureFixture[str]) -> None:
    import quantfunc.cli as qf_cli
    from quantfunc.core.config import AuthConfig

    fake_auth = AuthConfig(api_key="qf_test_cr1_coherence", source="env")
    with mock.patch.object(qf_cli, "resolve_auth", return_value=fake_auth):
        rc = qf_cli._cmd_auth_status(SimpleNamespace(keyfile=None, verify=False, json=False))
    assert rc == 0
    out = capsys.readouterr().out
    assert "env" in out.lower() or "configured" in out.lower() or "qf_test" in out


# ── 12. DEFECT-D5-05: L0 capability descriptor & BaseQuantFuncPipeline adoption ──


def test_d5_05_l0_capability_descriptor_and_base_pipeline() -> None:
    from quantfunc.core.session_schema import CondSelectSchemaCaps
    from quantfunc.native.errors import InvalidArgError
    from quantfunc.native.handle import validate_session_options
    from quantfunc.pipelines.base_pipeline import BaseQuantFuncPipeline
    from quantfunc.pipelines.openh3_regenerate import QuantFuncOpenH3RegeneratePipeline
    from quantfunc.pipelines.pssr import QuantFuncPSSRPipeline
    from quantfunc.pipelines.vsr import QuantFuncSeedVR2Pipeline

    assert issubclass(QuantFuncSeedVR2Pipeline, BaseQuantFuncPipeline)
    assert issubclass(QuantFuncPSSRPipeline, BaseQuantFuncPipeline)
    assert issubclass(QuantFuncOpenH3RegeneratePipeline, BaseQuantFuncPipeline)

    # Injecting a custom CondSelectSchemaCaps without audio_keep_mask_layout blocks audio_keep_mask_b64
    caps_no_audio = CondSelectSchemaCaps(supports_av_cond_keep_masks=True)
    with pytest.raises(InvalidArgError, match="audio_keep_mask_b64"):
        validate_session_options(
            {
                "av_conds": [
                    {
                        "kind": "audio",
                        "audio_latent_ptr": "0x1234",
                        "audio_latent_dims": [1, 8, 2, 16],
                        "audio_keep_mask_b64": "AQ==",
                    }
                ]
            },
            model_arch="auto",
            cond_select_caps=caps_no_audio,
        )


# ── 13. DEFECT-D6-02 & D6-03: weight_bit_mode=[] fail-closed, 13/13 pipelines, <0.0.30 stripping, SeedVR2 ──


def test_d6_02_d6_03_weight_bit_mode_empty_fail_closed_13_pipelines_pre030_and_seedvr2(
    tmp_path: Path,
) -> None:
    from quantfunc.models.base import QuantFuncBaseTransformer
    from quantfunc.native.errors import UnsupportedError
    from quantfunc.native.handle import validate_session_options
    from quantfunc.pipelines import (
        fibo2,
        flux2,
        flux3,
        ideogram46,
        krea2,
        ltx25,
        minimax_h3,
        minimax_h3_image,
        moss_image,
        qwen_image,
        qwenimage21,
        wan,
        zimage,
    )
    from quantfunc.pipelines.vsr import QuantFuncSeedVR2Pipeline

    # (a) supports_weight_bit_mode == [] MUST fail closed on "a4w3" / "a4w2", allow "auto" / "w4"
    sealed = _make_sealed_2key_stub(tmp_path / "empty_wbm.safetensors")
    cfg_json = tmp_path / "config.json"
    cfg_json.write_text(json.dumps({"in_channels": 16, "out_channels": 16}), encoding="utf-8")
    lib_empty_wbm = _make_fake_probe_lib(
        {"family": "flux2", "component_kind": "dit", "supports_weight_bit_mode": []}
    )
    with (
        mock.patch("quantfunc.models.base.load_lib", return_value=lib_empty_wbm),
        mock.patch(
            "quantfunc.models.base.probe_checkpoint_capabilities",
            return_value={"family": "flux2", "component_kind": "dit", "supports_weight_bit_mode": []},
        ),
    ):
        for bad_mode in ("a4w3", "a4w2"):
            with pytest.raises((ValueError, UnsupportedError), match="weight_bit_mode"):
                QuantFuncBaseTransformer.from_pretrained(
                    str(sealed),
                    config_path=str(cfg_json),
                    device_id=0,
                    weight_bit_mode=bad_mode,
                )

    # (b) ALL 13 load_*_pipeline functions accept weight_bit_mode, prefix_2x, cuda_graph_mode cleanly
    explicit_loaders = [
        krea2.load_krea2_pipeline,
        ltx25.load_ltx25_pipeline,
        minimax_h3.load_minimax_h3_pipeline,
        minimax_h3_image.load_minimax_h3_image_pipeline,
        qwen_image.load_qwen_image_pipeline,
        qwenimage21.load_qwenimage21_pipeline,
        wan.load_wan_pipeline,
    ]
    for fn in explicit_loaders:
        sig = inspect.signature(fn)
        for p in ("weight_bit_mode", "prefix_2x", "cuda_graph_mode"):
            assert p in sig.parameters, f"{fn.__name__} missing {p}"

    kwarg_table_modules = [fibo2, flux2, flux3, ideogram46, moss_image, zimage]
    for mod in kwarg_table_modules:
        tbl = getattr(mod, "_TRANSFORMER_LOAD_KWARGS")
        for p in ("weight_bit_mode", "prefix_2x", "cuda_graph_mode"):
            assert p in tbl, f"{mod.__name__}._TRANSFORMER_LOAD_KWARGS missing {p}"

    # (c) Pre-v0.0.30 engine: benign defaults stripped cleanly; explicit overrides fail closed!
    res = validate_session_options(
        {"prefix_2x": "auto", "cuda_graph_mode": "auto", "allow_empty_ref_step": False},
        model_arch="flux2",
        engine_version=(0, 0, 29),
    )
    assert res is not None
    parsed = json.loads(res.decode("utf-8"))
    assert "prefix_2x" not in parsed
    assert "cuda_graph_mode" not in parsed
    assert "allow_empty_ref_step" not in parsed

    for bad_payload in (
        {"prefix_2x": "on"},
        {"cuda_graph_mode": "off"},
        {"allow_empty_ref_step": True},
    ):
        with pytest.raises(UnsupportedError):
            validate_session_options(bad_payload, model_arch="flux2", engine_version=(0, 0, 29))

    # (d) QuantFuncSeedVR2Pipeline passes is_final_stream_chunk=False on chunk 0, True on final chunk
    from quantfunc.models import vsr as _mvsr

    preset_meta, preset_cfg, vcfg = _mvsr.load_vsr_preset("seedvr2")
    pipe = QuantFuncSeedVR2Pipeline.__new__(QuantFuncSeedVR2Pipeline)
    pipe.arch = "seedvr2"
    pipe._closed = False
    pipe._runner = None
    pipe._preset_meta = preset_meta
    pipe._preset_cfg = preset_cfg
    pipe.vsr_config = vcfg
    pipe._runtime = SimpleNamespace(
        lib=None,
        apply_color_fix=lambda up, _ref, **_kw: up,
    )
    pipe.transformer = SimpleNamespace(vram_budget_mb=0)

    seen_final_flags: list[bool] = []

    def _spy_tile(*, tile_rgb: torch.Tensor, out_h: int, out_w: int, is_final_stream_chunk: bool = False, **_kw: Any) -> torch.Tensor:
        seen_final_flags.append(bool(is_final_stream_chunk))
        return torch.zeros((int(tile_rgb.shape[0]), out_h, out_w, 3), dtype=torch.float32)

    pipe._run_native_vsr_tile = _spy_tile  # type: ignore[method-assign]
    frames = torch.zeros((6, 64, 64, 3), dtype=torch.float32)
    out_vid = pipe(
        frames,
        target_resolution=64,
        batch_size=3,
        color_correction="none",
        fidelity_blend=0.0,
        tile_size=128,
        tile_overlap=0,
    )
    assert tuple(out_vid.shape) == (6, 64, 64, 3)
    assert seen_final_flags == [False, True], f"Expected [False, True], got {seen_final_flags}"


# ── 14. Round-2 CR Closure Tests (DEFECT-SDK-R2-D4-01..03, D5-03, D1-01/D6-01, D6-02, D1-03) ──


def test_r2_d4_01_multigpu_rank_pinned_barrier_and_all_6_handles_lock_free() -> None:
    """Multi-GPU RankPinnedEngineHandle must run concurrently via Barrier(2), all 6 handles + FastClipEncoder
    must NOT hold _destroy_lock/_lock across blocking C++ calls, and create_rank_pinned_view must have its own locks."""
    from quantfunc.models.clip import FastClipEncoder
    from quantfunc.models.minimax_h3 import QuantFuncMiniMaxH3Transformer3DModel
    from quantfunc.native import capi, handle

    # (a) 2 RankPinnedEngineHandle views running concurrent qf_xfm_step through Barrier(2, timeout=2.0) -> 0 deadlock!
    step_barrier = threading.Barrier(2, timeout=2.0)
    entered_ranks: list[int] = []
    lock_free_observations: dict[str, bool] = {}

    def _probe_lock_free(lock: threading.RLock) -> bool:
        out = [False]

        def _t() -> None:
            got = lock.acquire(blocking=False)
            if got:
                lock.release()
                out[0] = True

        th = threading.Thread(target=_t)
        th.start()
        th.join(timeout=2.0)
        return out[0]

    parent_ref: list[Any] = []

    def _fake_step(sess: Any, _params: Any) -> int:
        entered_ranks.append(int(sess.value if hasattr(sess, "value") else sess))
        lock_free_observations["RankPinnedEngineHandle.parent_lock"] = _probe_lock_free(parent_ref[0]._destroy_lock)
        step_barrier.wait()
        return 0

    fake_lib = SimpleNamespace(
        qf_xfm_step=_fake_step,
        qf_xfm_session_end=lambda _s: 0,
        qf_xfm_destroy=lambda _x: 0,
        qf_last_error=lambda: b"",
    )
    parent = handle.QFEngineHandle.__new__(handle.QFEngineHandle)
    parent.lib = fake_lib
    parent.xfm = ctypes.c_void_p(0x9001)
    parent.current_session = None
    parent.step_count = 0
    parent.device_id = 0
    parent.capacity_bytes = 0
    parent.host_weight_bytes = 0
    parent._model_arch = "minimax_h3"
    parent.applied_lora_sig = ()
    parent.create_cfg = {}
    parent._destroy_lock = threading.RLock()
    parent._lock = parent._destroy_lock
    parent._active_native_calls = 0
    parent._retire_when_idle = False
    parent._destroying = False
    parent._reference_audio_pending = False
    parent._reference_audio_owner = None
    parent._sys = sys
    parent_ref.append(parent)

    r0 = parent.fork_rank_view(0, device_id=0)
    r1 = parent.fork_rank_view(1, device_id=1)
    r0.current_session = ctypes.c_void_p(0xA001)
    r1.current_session = ctypes.c_void_p(0xA002)

    errs: list[BaseException] = []

    def _run_rank(view: Any) -> None:
        try:
            view.step(capi.QFStepParams())
        except BaseException as exc:  # noqa: BLE001
            errs.append(exc)

    t0 = threading.Thread(target=_run_rank, args=(r0,))
    t1 = threading.Thread(target=_run_rank, args=(r1,))
    t0.start()
    t1.start()
    t0.join(timeout=4.0)
    t1.join(timeout=4.0)
    assert errs == [], f"RankPinned concurrent step failed/deadlocked: {errs}"
    assert sorted(entered_ranks) == [0xA001, 0xA002]
    assert lock_free_observations["RankPinnedEngineHandle.parent_lock"] is True

    # (b) Verify lock_free_during_c_call == True on QFEngineHandle, NativeVaeHandle, NativeAudioVaeHandle,
    # NativeUpscalerHandle, NativeClipHandle, and FastClipEncoder!
    # 1. QFEngineHandle.step
    parent.current_session = ctypes.c_void_p(0xB001)
    parent.lib = SimpleNamespace(
        qf_xfm_step=lambda _s, _p: (lock_free_observations.__setitem__("QFEngineHandle", _probe_lock_free(parent._destroy_lock)) or 0),
        qf_last_error=lambda: b"",
    )
    parent.step(capi.QFStepParams())

    # 2. NativeVaeHandle.decode
    vh = handle.NativeVaeHandle.__new__(handle.NativeVaeHandle)
    vh._destroy_lock = threading.RLock()
    vh._active_native_calls = 0
    vh._retire_when_idle = False
    vh._destroying = False
    vh.vae = ctypes.c_void_p(0xB002)
    vh.device_id = 0
    vh.lib = SimpleNamespace(
        qf_vae_decode=lambda _h, _p: (lock_free_observations.__setitem__("NativeVaeHandle", _probe_lock_free(vh._destroy_lock)) or 0),
        qf_last_error=lambda: b"",
    )
    vh.decode(capi.QFVaeDecodeParams())

    # 3. NativeAudioVaeHandle.decode_ex
    avh = handle.NativeAudioVaeHandle.__new__(handle.NativeAudioVaeHandle)
    avh._destroy_lock = threading.RLock()
    avh._active_native_calls = 0
    avh._retire_when_idle = False
    avh._destroying = False
    avh.audio_vae = ctypes.c_void_p(0xB003)
    avh.lib = SimpleNamespace(
        qf_default_audio_vae_decode_ex_params=capi.QFAudioVaeDecodeExParams,
        qf_default_audio_vae_encode_ex_params=capi.QFAudioVaeEncodeExParams,
        qf_audio_vae_decode_ex=lambda _h, _p: (lock_free_observations.__setitem__("NativeAudioVaeHandle", _probe_lock_free(avh._destroy_lock)) or 0),
        qf_audio_vae_encode_ex=lambda _h, _p: 0,
        qf_audio_vae_query_info=lambda _h, _p: 0,
        qf_audio_vae_query_output_shape=lambda _h, _p, _o, _c, _s: 0,
        _qf_has_audio_vae_ex_api=True,
        qf_last_error=lambda: b"",
    )
    avh.decode_ex(capi.QFAudioVaeDecodeExParams())

    # 4. NativeUpscalerHandle.run
    uph = handle.NativeUpscalerHandle.__new__(handle.NativeUpscalerHandle)
    uph._destroy_lock = threading.RLock()
    uph._active_native_calls = 0
    uph._retire_when_idle = False
    uph._destroying = False
    uph.upscaler = ctypes.c_void_p(0xB004)
    uph.lib = SimpleNamespace(
        qf_upscaler_run=lambda _h, _p: (lock_free_observations.__setitem__("NativeUpscalerHandle", _probe_lock_free(uph._destroy_lock)) or 0),
        qf_last_error=lambda: b"",
    )
    uph.run(capi.QFUpscalerRunParams())

    # 5. NativeClipHandle.encode
    ch = handle.NativeClipHandle.__new__(handle.NativeClipHandle)
    ch._lock = threading.RLock()
    ch._destroy_lock = ch._lock
    ch._active_native_calls = 0
    ch._retire_when_idle = False
    ch._destroying = False
    ch._raw_ptr = ctypes.c_void_p(0xB005)
    ch.lib = SimpleNamespace(
        qf_clip_encode=lambda _h, _p: (lock_free_observations.__setitem__("NativeClipHandle", _probe_lock_free(ch._lock)) or 0),
        qf_clip_get_info=lambda _h, _p: (lock_free_observations.__setitem__("FastClipEncoder", _probe_lock_free(ch._lock)) or 0),
        qf_last_error=lambda: b"",
    )
    ch.encode(capi.QFClipEncodeParams())

    # 6. FastClipEncoder.get_info
    enc = FastClipEncoder.__new__(FastClipEncoder)
    enc._clip_handle = ch
    enc._handle = ch._raw_ptr
    enc._lib = ch.lib
    enc._closed = False
    enc._lock = threading.RLock()
    enc.get_info()

    for key in (
        "QFEngineHandle",
        "NativeVaeHandle",
        "NativeAudioVaeHandle",
        "NativeUpscalerHandle",
        "NativeClipHandle",
        "FastClipEncoder",
    ):
        assert lock_free_observations.get(key) is True, f"{key} held lock during blocking C call!"

    # (c) create_rank_pinned_view MUST NOT share parent's _instance_lock or _session_cond
    from quantfunc.core.config import ParallelConfig

    m = QuantFuncMiniMaxH3Transformer3DModel.__new__(QuantFuncMiniMaxH3Transformer3DModel)
    torch.nn.Module.__init__(m)
    m._init_instance_locking()
    m._engine_config = SimpleNamespace(parallel=ParallelConfig(devices=(0, 1)))
    m._device_id = 0
    m._handle = parent
    m._default_steps = 4
    m._audio_cond_noise_aug = 1.0
    m._qf_device_anchor = torch.nn.Parameter(torch.empty(0, dtype=torch.bfloat16), requires_grad=False)
    m._clear_session_bind_caches = lambda: None  # type: ignore[method-assign]
    v0 = m.create_rank_pinned_view(0)
    assert v0._instance_lock is not m._instance_lock
    assert v0._session_cond is not m._session_cond


def test_r2_d4_02_same_thread_oom_reentrancy_and_blocking_unload_waits_active_step() -> None:
    """Same-thread OOM unload_vram(nonblocking=True) mid-_ensure_session_step must no-op (keep scratch intact);
    cross-thread blocking unload_vram(nonblocking=False) must wait until active step releases session slot."""
    from quantfunc.models.base import QuantFuncBaseTransformer

    # (a) Same-thread OOM re-entrancy inside _ensure_session_step
    m = QuantFuncBaseTransformer.__new__(QuantFuncBaseTransformer)
    torch.nn.Module.__init__(m)
    m._init_instance_locking()
    m._closed = False
    m._scratch = {"buf": torch.ones(4)}
    m._session_ctx_keepalive = {"k": torch.ones(4)}
    m._pending_scaled_timestep_for_open = False
    m._session_saw_scaled_timestep = False
    m._scaled_timestep_session_ref = None
    m._supports_condition_select = True
    unload_hits: list[int] = []

    class _FakeHdl:
        current_session = None

        def unload_vram(self, req: int) -> int:
            unload_hits.append(req)
            return 1024

    m._handle = _FakeHdl()  # type: ignore[assignment]
    m._session_is_open = lambda: False  # type: ignore[method-assign]
    m._end_session_if_open = lambda: (False, True)  # type: ignore[method-assign]

    reentrant_rc: list[int] = []

    class _ReentrantTracker:
        def prepare_step(self, **_kw: Any) -> tuple[int, int, int]:
            reentrant_rc.append(m.unload_vram(1024, nonblocking=True))
            return (0, 4, 1)

    m._session_tracker = _ReentrantTracker()  # type: ignore[assignment]
    m._ensure_session_step(
        width=64,
        height=64,
        sigma=1.0,
        max_context_dims=(1, 4, 8),
        cond_dtype=0,
        options={},
        geometry_key=("g",),
    )
    assert reentrant_rc == [0]
    assert unload_hits == []
    assert "buf" in m._scratch and "k" in m._session_ctx_keepalive

    # (b) Cross-thread blocking unload_vram(nonblocking=False) MUST wait for active step to exit!
    m2 = QuantFuncBaseTransformer.__new__(QuantFuncBaseTransformer)
    torch.nn.Module.__init__(m2)
    m2._init_instance_locking()
    m2._closed = False
    m2._scratch = {"buf": torch.ones(4)}
    m2._session_ctx_keepalive = {}
    order: list[str] = []
    step_entered = threading.Event()
    step_release = threading.Event()

    class _FakeHdl2:
        current_session = ctypes.c_void_p(0xCAFE)

        def unload_vram(self, _req: int) -> int:
            order.append("unload_vram")
            return 2048

    m2._handle = _FakeHdl2()  # type: ignore[assignment]
    m2._end_session_if_open = lambda: (order.append("end_session") or (True, True))  # type: ignore[method-assign]

    def _step_thread() -> None:
        assert m2._acquire_session_slot()
        try:
            order.append("step_enter")
            step_entered.set()
            step_release.wait(timeout=5.0)
            order.append("step_exit")
        finally:
            m2._release_session_slot()

    def _unload_thread() -> None:
        m2.unload_vram(2048, nonblocking=False)

    ts = threading.Thread(target=_step_thread)
    ts.start()
    assert step_entered.wait(timeout=5.0)
    tu = threading.Thread(target=_unload_thread)
    tu.start()
    # Give _unload_thread time to block on _session_cond
    threading.Event().wait(0.08)
    assert "unload_vram" not in order and "end_session" not in order
    assert "buf" in m2._scratch
    step_release.set()
    ts.join(timeout=5.0)
    tu.join(timeout=5.0)
    assert order == ["step_enter", "step_exit", "end_session", "unload_vram"], f"Unexpected order: {order}"


def test_r2_d4_03_windows_find_kernel_pe_pair_id_fail_closed(tmp_path: Path) -> None:
    """_find_kernel_in_dir(..., is_pe=True) MUST validate pe_pair_id on primary libquantfunc_kernels.dll."""
    from quantfunc.native._installer import binary_inspect as _b
    from quantfunc.native._installer import download as _d

    def _write_pe_with_qfpid(path: Path, pair_id_hex: str) -> Path:
        e_lfanew = 0x80
        opt_size = 0xF0
        sec_off = e_lfanew + 24 + opt_size
        raw_ptr = 0x400
        buf = bytearray(raw_ptr + 64)
        buf[0:2] = b"MZ"
        struct.pack_into("<I", buf, 0x3C, e_lfanew)
        buf[e_lfanew : e_lfanew + 4] = b"PE\x00\x00"
        struct.pack_into("<HH", buf, e_lfanew + 4, 0x8664, 1)  # Machine=AMD64, NumberOfSections=1
        struct.pack_into("<H", buf, e_lfanew + 20, opt_size)
        buf[sec_off : sec_off + 8] = b".qfpid\x00\x00"
        pid_bytes = pair_id_hex.encode("ascii")
        struct.pack_into("<IIII", buf, sec_off + 8, len(pid_bytes), 0x1000, len(pid_bytes), raw_ptr)
        buf[raw_ptr : raw_ptr + len(pid_bytes)] = pid_bytes
        path.write_bytes(bytes(buf))
        return path

    host = _write_pe_with_qfpid(tmp_path / "quantfunc.dll", "a" * 32)
    kern = _write_pe_with_qfpid(tmp_path / "libquantfunc_kernels.dll", "b" * 32)
    assert _b.pe_pair_id(host) == "a" * 32
    assert _b.pe_pair_id(kern) == "b" * 32

    with pytest.raises(RuntimeError, match="pair_id"):
        _d._find_kernel_in_dir(
            str(tmp_path),
            "libquantfunc_kernels.dll",
            _b._ENGINE_KERNEL_WIN_RE,
            True,
            host_dll=str(host),
        )

    # Matching pair_id succeeds cleanly!
    _write_pe_with_qfpid(kern, "a" * 32)
    found = _d._find_kernel_in_dir(
        str(tmp_path),
        "libquantfunc_kernels.dll",
        _b._ENGINE_KERNEL_WIN_RE,
        True,
        host_dll=str(host),
    )
    assert found is not None and os.path.samefile(found, kern)


def test_r2_d1_01_d6_01_oob_sealed_stub_rejected_all_7_and_wan21_rejected(tmp_path: Path) -> None:
    """All 7/7 family validators MUST reject truncated/OOB Tier-2 sealed stubs, and wan MUST reject 'wan21'."""
    from quantfunc.models.fibo2 import validate_fibo2_checkpoint
    from quantfunc.models.flux2 import validate_flux2_checkpoint
    from quantfunc.models.flux3 import validate_flux3_checkpoint
    from quantfunc.models.ideogram46 import validate_ideogram46_checkpoint
    from quantfunc.models.qwen_image import validate_qwen_image_checkpoint
    from quantfunc.models.wan import validate_wan22_checkpoint
    from quantfunc.models.zimage import validate_zimage_checkpoint

    oob_header = {
        "__metadata__": {
            "quantfunc_metadata_kv": "1",
            "quantfunc_model_id": "oob_sealed_model",
        },
        "__qf_opaque_slab__": {
            "dtype": "U8",
            "shape": [999999999],
            "data_offsets": [0, 999999999],
        },
        "__qf_opaque_meta__": {
            "dtype": "U8",
            "shape": [64],
            "data_offsets": [0, 64],
        },
    }
    oob_stub = _write_safetensors(tmp_path / "oob_stub.safetensors", oob_header, b"\x00" * 64)
    for fn in (
        validate_fibo2_checkpoint,
        validate_flux2_checkpoint,
        validate_flux3_checkpoint,
        validate_ideogram46_checkpoint,
        validate_qwen_image_checkpoint,
        validate_wan22_checkpoint,
        validate_zimage_checkpoint,
    ):
        with pytest.raises(ValueError, match="out of payload bounds"):
            fn(str(oob_stub), lib=None)

    # Wan 2.2 validator MUST reject Tier-1 #95 reporting "wan21"!
    valid_stub = _make_sealed_2key_stub(tmp_path / "valid_wan.safetensors")
    lib_wan21 = _make_fake_probe_lib({"family": "wan21", "component_kind": "dit"})
    with pytest.raises(ValueError, match="does not match expected"):
        validate_wan22_checkpoint(str(valid_stub), lib=lib_wan21)


def test_r2_d5_03_l1_cond_select_schema_wired_on_ensure_session_step_and_sampling_session() -> None:
    """L1 validate_cond_select_session_schema must execute on BOTH _ensure_session_step and sampling_session."""
    from quantfunc.models.base import QuantFuncBaseTransformer
    from quantfunc.native.errors import InvalidArgError

    m = QuantFuncBaseTransformer.__new__(QuantFuncBaseTransformer)
    torch.nn.Module.__init__(m)
    m._init_instance_locking()
    m._supports_condition_select = True
    m._handle = None
    m._session_tracker = None
    m._lib = None
    m._cache_config = None
    m._sol_config = None
    m._attention_backend = "auto"
    m._prefix_2x = None
    m._cuda_graph_mode = None
    m._quality_enhance = False
    m._clear_session_bind_caches = lambda: None  # type: ignore[method-assign]
    m._build_base_session_options = lambda **_kw: {}  # type: ignore[method-assign]

    bad_opts = {"cond_select_schedule": {"mode": "invalid_mode", "dense_tail_steps": 0}}
    with pytest.raises(InvalidArgError, match="cond_select_schedule.mode"):
        m._ensure_session_step(
            width=64,
            height=64,
            sigma=1.0,
            max_context_dims=(1, 4, 8),
            cond_dtype=0,
            options=bad_opts,
            geometry_key=("g",),
        )
    with pytest.raises(InvalidArgError, match="cond_select_schedule.mode"):
        m.sampling_session(width=64, height=64, num_steps=4, cond_dtype=0, options=bad_opts)


def test_r2_d6_02_d1_03_unversioned_lib_strip_neg_allowlist_introspection_and_h3_scheduler(
    tmp_path: Path,
) -> None:
    """Close D6-02 (eff_ver is None + _lib not None), D1-03 negative allowlists, #95/#96 buffer boundaries,
    and load_minimax_h3_pipeline(scheduler='auto')."""
    from quantfunc.native import capi
    from quantfunc.native._handle import introspection
    from quantfunc.native.errors import InvalidArgError, UnsupportedError
    from quantfunc.native.handle import validate_create_config, validate_session_options
    from quantfunc.pipelines.minimax_h3 import load_minimax_h3_pipeline

    # (a) Unversioned _lib (eff_ver is None): strips benign defaults, fails closed on explicit non-defaults!
    class _UnversionedLib:
        pass

    unver_lib = _UnversionedLib()
    for benign in (
        {"prefix_2x": "auto"},
        {"cuda_graph_mode": "auto"},
        {"allow_empty_ref_step": False},
    ):
        raw = validate_session_options(benign, model_arch="flux2", _lib=unver_lib)
        assert raw is not None and json.loads(raw.decode("utf-8")) == {}

    for explicit in (
        {"prefix_2x": "on"},
        {"cuda_graph_mode": "off"},
        {"allow_empty_ref_step": True},
    ):
        with pytest.raises(UnsupportedError):
            validate_session_options(explicit, model_arch="flux2", _lib=unver_lib)

    # (b) Negative arms for weight_bit_mode & allow_empty_ref_step
    with pytest.raises(InvalidArgError, match="weight_bit_mode"):
        validate_create_config({"weight_bit_mode": "w5"})
    with pytest.raises(UnsupportedError, match="weight_bit_mode"):
        validate_create_config({"weight_bit_mode": "a4w2"}, engine_version=(0, 0, 29))
    for bad_empty in ("yes", 1, 0):
        with pytest.raises(InvalidArgError, match="allow_empty_ref_step"):
            validate_session_options({"allow_empty_ref_step": bad_empty}, model_arch="flux2")

    # (c) introspection._call_json_introspection exact 16384 -> 16385 NUL boundary, >1 MiB cap, legacy INVALID_ARG
    # 1. Exact 16384-byte JSON payload needs 16385 bytes with NUL -> triggers retry & succeeds!
    prefix = '{"pad":"'
    suffix = '"}'
    big_json = (prefix + ("x" * (16384 - len(prefix) - len(suffix))) + suffix).encode("utf-8")
    assert len(big_json) == 16384
    caps_seen: list[int] = []

    def _exact_16384(_p: bytes, _h: bytes | None, buf: Any, cap: Any, out_len: Any) -> int:
        c = int(cap.value)
        caps_seen.append(c)
        out_len._obj.value = len(big_json) + 1
        if c < len(big_json) + 1:
            return capi.QF_ERR_BUFFER_TOO_SMALL
        ctypes.memmove(buf, big_json + b"\x00", len(big_json) + 1)
        return capi.QF_OK

    parsed_big = introspection._call_json_introspection(
        SimpleNamespace(qf_last_error=lambda: b""),
        _exact_16384,
        "qf_probe_checkpoint_capabilities_json",
        b"/tmp/a.safetensors",
        None,
    )
    assert caps_seen == [16384, 16385]
    assert len(parsed_big["pad"]) == 16384 - len(prefix) - len(suffix)

    # 2. > 1 MiB safety cap raises RuntimeError
    def _huge_probe(_p: bytes, _h: bytes | None, _buf: Any, _cap: Any, out_len: Any) -> int:
        out_len._obj.value = (1 << 20) + 10
        return capi.QF_ERR_BUFFER_TOO_SMALL

    with pytest.raises(RuntimeError, match="1 MiB safety cap"):
        introspection._call_json_introspection(
            SimpleNamespace(qf_last_error=lambda: b""),
            _huge_probe,
            "qf_probe_checkpoint_capabilities_json",
            b"/tmp/a.safetensors",
            None,
        )

    # 3. Legacy < 0.0.30 QF_ERR_INVALID_ARG fallback with out_len == cap retries with cap + 1
    legacy_caps: list[int] = []

    def _legacy_probe(_p: bytes, _h: bytes | None, buf: Any, cap: Any, out_len: Any) -> int:
        c = int(cap.value)
        legacy_caps.append(c)
        out_len._obj.value = len(big_json)
        if c < len(big_json) + 1:
            return capi.QF_ERR_INVALID_ARG
        ctypes.memmove(buf, big_json + b"\x00", len(big_json) + 1)
        return capi.QF_OK

    parsed_leg = introspection._call_json_introspection(
        SimpleNamespace(qf_last_error=lambda: b""),
        _legacy_probe,
        "qf_probe_checkpoint_capabilities_json",
        b"/tmp/a.safetensors",
        None,
    )
    assert legacy_caps == [16384, 16385]
    assert "pad" in parsed_leg

    # (d) load_minimax_h3_pipeline(scheduler="auto"): flex -> res_multistep, non-flex -> lcm
    seen_sched: list[str] = []

    class _FakeSchedPipe:
        def __init__(self, name: str) -> None:
            self.scheduler = SimpleNamespace(config={"name": name})
            self.transformer = SimpleNamespace(_is_quantfunc_transformer=True)

        @classmethod
        def from_pretrained(cls, _mid: Any, **kw: Any) -> _FakeSchedPipe:
            return cls("orig")

    with (
        mock.patch(
            "quantfunc.pipelines.minimax_h3.QuantFuncMiniMaxH3Transformer3DModel.from_pretrained",
            side_effect=lambda p, **_kw: SimpleNamespace(
                _is_quantfunc_transformer=True,
                _weights_path=str(p),
                _handle=None,
            ),
        ),
        mock.patch(
            "quantfunc.pipelines.minimax_h3.finalize_pipeline_load",
            side_effect=lambda pipe, **kw: (seen_sched.append(str(kw.get("scheduler"))) or pipe),
        ),
        mock.patch(
            "quantfunc.pipelines.minimax_h3.attach_pipeline_face_refine",
            side_effect=lambda pipe, *_a, **_kw: pipe,
        ),
    ):
        load_minimax_h3_pipeline(
            "/tmp/minimax-h3-flex-r128.safetensors",
            pipeline_cls=_FakeSchedPipe,
            scheduler="auto",
            attach_hooks=False,
        )
        load_minimax_h3_pipeline(
            "/tmp/minimax-h3-distilled-r128.safetensors",
            pipeline_cls=_FakeSchedPipe,
            scheduler="auto",
            attach_hooks=False,
        )
    assert seen_sched == ["res_multistep", "lcm"], f"Unexpected auto scheduler routing: {seen_sched}"


# ── Round 3 Closures: D1-01/D4-01, D1-02, D1-03/D4-02, D1-04, D4-03, D6-01 + P2 D4-04, D5-01, D6-02 ──


def test_r3_d1_01_d4_01_fastclip_set_runtime_options_no_leak_and_release_all_lock_free() -> None:
    """FastClipEncoder.set_runtime_options must validate BEFORE _begin_native_call_locked (0 refcount leak
    on ValueError, deterministic destroy on close), and unload_vram(mode='release_all') must be lock-free."""
    from quantfunc.models.clip import FastClipEncoder
    from quantfunc.native import handle

    destroyed_ptrs: list[int] = []
    lock_free_obs: dict[str, bool] = {}

    def _probe_lock_free(lock: threading.RLock) -> bool:
        out = [False]

        def _t() -> None:
            got = lock.acquire(blocking=False)
            if got:
                lock.release()
                out[0] = True

        th = threading.Thread(target=_t)
        th.start()
        th.join(timeout=2.0)
        return out[0]

    ch = handle.NativeClipHandle.__new__(handle.NativeClipHandle)
    ch._lock = threading.RLock()
    ch._destroy_lock = ch._lock
    ch._active_native_calls = 0
    ch._retire_when_idle = False
    ch._destroying = False
    ch._raw_ptr = ctypes.c_void_p(0xC001)
    ch.device_id = 0

    def _fake_res(_h: Any, out_ptr: Any) -> int:
        lock_free_obs["resident_vram_bytes"] = _probe_lock_free(ch._lock)
        out_ptr._obj.value = 4096
        return 0

    def _fake_destroy(ptr: Any) -> int:
        lock_free_obs["destroy"] = _probe_lock_free(ch._lock)
        destroyed_ptrs.append(int(ptr.value if hasattr(ptr, "value") else ptr))
        return 0

    ch.lib = SimpleNamespace(
        qf_clip_set_runtime_options=lambda *_a: 0,
        qf_clip_resident_vram_bytes=_fake_res,
        qf_clip_destroy=_fake_destroy,
        qf_last_error=lambda: b"",
    )

    enc = FastClipEncoder.__new__(FastClipEncoder)
    enc._clip_handle = ch
    enc._handle = ch._raw_ptr
    enc._lib = ch.lib
    enc._closed = False
    enc._lock = ch._lock
    enc._device_id = 0
    enc._attn_mode = 0
    enc._sparse_mode = 0
    enc._graph_mode = 0
    enc._vram_budget_mb = 0
    enc._info = None

    # All 5 invalid-arg arms MUST raise ValueError with ZERO _active_native_calls leak!
    for bad_kw in (
        {"vram_budget_mb": -1},
        {"vram_budget_mb": True},
        {"attention_backend": "definitely_invalid_attn"},
        {"sparse_attn": "definitely_invalid_sparse"},
        {"graph_mode": "definitely_invalid_graph"},
    ):
        with pytest.raises(ValueError):
            enc.set_runtime_options(**bad_kw)  # type: ignore[arg-type]
        assert ch._active_native_calls == 0, f"Refcount leaked after invalid {bad_kw}!"

    # unload_vram(mode="release_all") MUST run resident_vram_bytes + destroy lock-free and free the handle!
    freed = enc.unload_vram(mode="release_all")
    assert freed == 4096
    assert destroyed_ptrs == [0xC001]
    assert lock_free_obs == {"resident_vram_bytes": True, "destroy": True}
    assert ch._active_native_calls == 0
    assert ch._raw_ptr is None


def test_r3_d1_02_sha256_cache_racy_mtime_and_utime_backdate_protection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_sha256_of must NEVER return stale hashes across 20 zero-sleep rapid overwrites
    (small <64 KiB, >=64 KiB shutil.copy2 preserved-mtime, and >=64 KiB os.utime backdate),
    while aged (>=50ms both mtime & ctime) >=64 KiB binaries hit cache and invalidate on ctime bump."""
    import hashlib
    import shutil
    import time

    from quantfunc.native._installer import atomic_store as _a

    _a.clear_sha256_cache()
    # (a) 20 zero-sleep rapid <64 KiB equal-size overwrites -> 0/20 stale
    p = tmp_path / "rapid.so"
    for i in range(20):
        payload = f"MAGIC-{i:04d}-XXXX".encode("ascii")
        assert len(payload) == 15
        p.write_bytes(payload)
        assert _a._sha256_of(str(p)) == hashlib.sha256(payload).hexdigest()

    # (b) 20 zero-sleep >=64 KiB shutil.copy2 preserved-historical-mtime overwrites -> 0/20 stale!
    old_day_ns = time.time_ns() - 86_400_000_000_000
    dst_copy = tmp_path / "copied_engine.so"
    for i in range(20):
        src_i = tmp_path / f"src_copy_{i}.so"
        data_i = b"\x7fELF" + f"{i:04d}".encode("ascii") + b"C" * 70000
        src_i.write_bytes(data_i)
        os.utime(src_i, ns=(old_day_ns, old_day_ns))
        shutil.copy2(src_i, dst_copy)
        got = _a._sha256_of(str(dst_copy))
        exp = hashlib.sha256(data_i).hexdigest()
        assert got == exp, f"shutil.copy2 trial {i}: stale SHA-256 returned ({got} != {exp})"
    assert len(_a._SHA256_CACHE) == 0, "Freshly copied file (ctime < 50ms) must NOT enter cache"

    # (c) 20 zero-sleep >=64 KiB write_bytes + os.utime backdate overwrites -> 0/20 stale!
    dst_ut = tmp_path / "utime_engine.so"
    old_2s_ns = time.time_ns() - 2_000_000_000
    for i in range(20):
        data_i = b"\x7fELF" + f"{i:04d}".encode("ascii") + b"U" * 70000
        dst_ut.write_bytes(data_i)
        os.utime(dst_ut, ns=(old_2s_ns, old_2s_ns))
        got = _a._sha256_of(str(dst_ut))
        exp = hashlib.sha256(data_i).hexdigest()
        assert got == exp, f"utime backdate trial {i}: stale SHA-256 returned ({got} != {exp})"
    assert len(_a._SHA256_CACHE) == 0

    # (d) Real aged binary (mtime AND ctime >= 50ms old) gets 100% cache hit and invalidates when ctime advances!
    real_time_ns = time.time_ns
    big = tmp_path / "aged_engine.so"
    b1 = b"\x7fELF" + b"X" * 70000
    b2 = b"\x7fELF" + b"Y" * 70000
    big.write_bytes(b1)
    os.utime(big, ns=(old_2s_ns, old_2s_ns))
    with monkeypatch.context() as mp:
        mp.setattr(_a.time, "time_ns", lambda: real_time_ns() + 2_000_000_000)
        d1 = _a._sha256_of(str(big))
        assert d1 == hashlib.sha256(b1).hexdigest()
        assert len(_a._SHA256_CACHE) == 1
        # Simulate overwrite + utime backdate after aging (new ctime strictly > cached ctime)
        st_b1 = os.lstat(big)
        big.write_bytes(b2)
        os.utime(big, ns=(old_2s_ns, old_2s_ns))
        real_lstat = os.lstat
        real_fstat = os.fstat

        def _bump_ctime(st: os.stat_result) -> Any:
            return SimpleNamespace(
                st_mode=st.st_mode,
                st_ino=st.st_ino,
                st_dev=st.st_dev,
                st_nlink=st.st_nlink,
                st_uid=st.st_uid,
                st_gid=st.st_gid,
                st_size=st.st_size,
                st_atime_ns=st.st_atime_ns,
                st_mtime_ns=st_b1.st_mtime_ns,
                st_ctime_ns=st_b1.st_ctime_ns + 1_000_000,
                st_file_attributes=getattr(st, "st_file_attributes", 0),
            )

        mp.setattr(os, "lstat", lambda path: _bump_ctime(real_lstat(path)))
        mp.setattr(os, "fstat", lambda fd: _bump_ctime(real_fstat(fd)))
        d2 = _a._sha256_of(str(big))
        assert d2 == hashlib.sha256(b2).hexdigest() and d2 != d1


def test_r3_d1_03_d4_02_select_kernel_and_assert_toolchain_with_marker_pe_pair_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_select_kernel_plugin & assert_toolchain_compatible MUST enforce pe_pair_id even when
    .quantfunc-engine.json marker exists pointing to libquantfunc_kernels.dll."""
    from quantfunc.native._installer import download as _d
    from quantfunc.native._installer import manifest as _m

    def _write_pe(path: Path, pair_id_hex: str, extra_tail: bytes = b"") -> Path:
        e_lfanew = 0x80
        opt_size = 0xF0
        sec_off = e_lfanew + 24 + opt_size
        raw_ptr = 0x400
        pid_bytes = pair_id_hex.encode("ascii")
        buf = bytearray(raw_ptr + max(64, len(pid_bytes)))
        buf[0:2] = b"MZ"
        struct.pack_into("<I", buf, 0x3C, e_lfanew)
        buf[e_lfanew : e_lfanew + 4] = b"PE\x00\x00"
        struct.pack_into("<HH", buf, e_lfanew + 4, 0x8664, 1)
        struct.pack_into("<H", buf, e_lfanew + 20, opt_size)
        buf[sec_off : sec_off + 8] = b".qfpid\x00\x00"
        struct.pack_into("<IIII", buf, sec_off + 8, len(pid_bytes), 0x1000, len(pid_bytes), raw_ptr)
        buf[raw_ptr : raw_ptr + len(pid_bytes)] = pid_bytes
        path.write_bytes(bytes(buf) + extra_tail)
        return path

    host = _write_pe(tmp_path / "quantfunc.dll", "a" * 32)
    kern = _write_pe(tmp_path / "libquantfunc_kernels.dll", "b" * 32, extra_tail=b"\x00cudart64_13.dll\x00")
    marker_data = {"kernel": "libquantfunc_kernels.dll", "version": "0.0.30"}
    monkeypatch.setattr(_d, "_marker_of", lambda _p, **_kw: (str(tmp_path / ".quantfunc-engine.json"), marker_data))
    monkeypatch.setattr(_m, "_torch_cuda_major", lambda: 13)
    monkeypatch.setattr(_m, "_allow_unverified_toolchain", lambda: False)
    monkeypatch.delenv(_m._ENV_KERNEL_PLUGIN_DIR, raising=False)

    with pytest.raises(RuntimeError, match="pair_id"):
        _d._select_kernel_plugin(str(host))
    with pytest.raises(RuntimeError, match="pair_id"):
        _d.assert_toolchain_compatible(str(host))

    # Matching pair_id succeeds cleanly!
    from quantfunc.native._installer import binary_inspect as _b

    _write_pe(kern, "a" * 32, extra_tail=b"\x00cudart64_13.dll\x00")
    monkeypatch.setattr(_b, "_so_cuda_major", lambda _p: 13)
    assert os.path.samefile(_d._select_kernel_plugin(str(host)) or "", kern)
    _d.assert_toolchain_compatible(str(host))


def test_r3_d1_04_minimax_h3_refine_auto_mode_and_invoke_face_refine_ref_vlm_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """build_minimax_h3_refine_backend(refine_mode='auto') preserves '<Picture 1> ', and
    invoke_pipeline_face_refine(FaceRefineConfig(ref_vlm_encode='off')) honors 'off' end-to-end."""
    from quantfunc._enhance.abi import FaceRefineConfig
    from quantfunc.pipelines._common import invoke_pipeline_face_refine
    from quantfunc.pipelines.minimax_h3 import build_minimax_h3_refine_backend

    monkeypatch.delenv("QF_ENHANCE_REF_VLM_ENCODE", raising=False)
    seen_prompts: list[str] = []

    class _FakeH3Pipe:
        transformer = SimpleNamespace(_weights_path="/tmp/minimax_h3_ref2va.safetensors", _device_id=0)
        vae = SimpleNamespace(dtype=torch.bfloat16)

        def encode_prompt(self, prompt: str, **_kw: Any) -> tuple[torch.Tensor, None]:
            seen_prompts.append(str(prompt))
            return torch.zeros((1, 4, 8), dtype=torch.bfloat16), None

    fp = _FakeH3Pipe()
    # 1. Explicit refine_mode="auto" (FaceRefineConfig default) MUST normalize to "refine" -> keep "<Picture 1> "!
    build_minimax_h3_refine_backend(fp, prompt="studio portrait", refine_mode="auto")
    assert seen_prompts == ["<Picture 1> studio portrait"]

    # 2. invoke_pipeline_face_refine with FaceRefineConfig(ref_vlm_encode="off") MUST forward ref_vlm_encode="off"!
    seen_prompts.clear()
    captured_backend: list[Any] = []

    def _capture_apply(out: Any, *, backend_factory: Any = None, **_kw: Any) -> Any:
        assert callable(backend_factory)
        captured_backend.append(backend_factory())
        return out

    with mock.patch("quantfunc.pipelines._common.apply_optional_face_refine", side_effect=_capture_apply):
        invoke_pipeline_face_refine(
            fp,
            {"frames": []},
            face_refine=FaceRefineConfig(steps=2, denoise=0.3, ref_vlm_encode="off"),
            backend_factory=build_minimax_h3_refine_backend,
            prompt="studio portrait",
        )
    assert len(captured_backend) == 1
    assert seen_prompts == ["studio portrait"], f"ref_vlm_encode='off' was ignored: {seen_prompts}"


def test_r3_d4_03_subclass_close_waits_for_active_session_before_clearing_gpu_caches() -> None:
    """minimax_h3.close() & minimax_h3_image.close() must NOT clear GPU condition caches until
    super().close() acquires the session slot after any active step exits."""
    from quantfunc.models.minimax_h3 import QuantFuncMiniMaxH3Transformer3DModel
    from quantfunc.models.minimax_h3_image import QuantFuncMiniMaxH3ImageTransformer2DModel

    for cls, cache_attr in (
        (QuantFuncMiniMaxH3Transformer3DModel, "_av_cond_device_cache"),
        (QuantFuncMiniMaxH3ImageTransformer2DModel, "_image_cond_device_cache"),
    ):
        m = cls.__new__(cls)
        torch.nn.Module.__init__(m)
        m._init_instance_locking()
        m._closed = False
        m._scratch = {"buf": torch.ones(4)}
        m._session_ctx_keepalive = {}
        setattr(m, cache_attr, {("k", "auto"): torch.ones(4)})
        destroyed: list[bool] = []
        m._handle = SimpleNamespace(
            current_session=None,
            destroy=lambda: destroyed.append(True),
        )
        m._end_session_if_open = lambda **_kw: (False, True)  # type: ignore[method-assign]

        entered = threading.Event()
        release = threading.Event()

        def _active_step() -> None:
            assert m._acquire_session_slot()
            try:
                entered.set()
                release.wait(timeout=5.0)
            finally:
                m._release_session_slot()

        t_step = threading.Thread(target=_active_step)
        t_step.start()
        assert entered.wait(timeout=5.0)
        t_close = threading.Thread(target=m.close)
        t_close.start()
        threading.Event().wait(0.08)
        # While step holds session slot, close() MUST be blocked and GPU cond cache MUST stay intact!
        assert t_close.is_alive()
        assert len(getattr(m, cache_attr)) == 1, f"{cls.__name__}.close() wiped {cache_attr} before step exited!"
        release.set()
        t_step.join(timeout=5.0)
        t_close.join(timeout=5.0)
        assert len(getattr(m, cache_attr)) == 0
        assert destroyed == [True]


def test_r3_d6_01_d4_04_d5_01_d6_02_unversioned_create_config_audio_guard_fibo2_moss_and_bad_offsets(
    tmp_path: Path,
) -> None:
    """Close D6-01 (validate_create_config with unversioned _lib), D4-04 (destroy guard before retire),
    D5-01 (fibo2/moss sampling_session eager validation), and D6-02 (bad data_offsets raises ValueError)."""
    from quantfunc.core.checkpoint import probe_or_verify_sealed_family_header
    from quantfunc.models.fibo2 import QuantFuncFibo2Transformer
    from quantfunc.models.moss_image import QuantFuncMOSSImageTransformer2DModel
    from quantfunc.native import handle
    from quantfunc.native.errors import InvalidArgError, UnsupportedError
    from quantfunc.native.handle import validate_create_config

    # 1. D6-01: unversioned _lib fails CLOSED on a4w3/a4w2 and strips auto/w4 symmetrically with session_options
    class _UnversionedLib:
        pass

    unver = _UnversionedLib()
    for bad_mode in ("a4w3", "a4w2"):
        with pytest.raises(UnsupportedError, match="weight_bit_mode"):
            validate_create_config({"weight_bit_mode": bad_mode}, _lib=unver)
    for benign_mode in ("auto", "w4"):
        raw = validate_create_config({"weight_bit_mode": benign_mode}, _lib=unver)
        assert raw is not None and json.loads(raw.decode("utf-8")) == {}

    # 2. D4-04: QFEngineHandle.destroy() while active + reference_audio_pending() refuses via guard BEFORE retiring!
    xfm_destroyed: list[int] = []
    h = handle.QFEngineHandle.__new__(handle.QFEngineHandle)
    h.lib = SimpleNamespace(
        qf_xfm_destroy=lambda ptr: (xfm_destroyed.append(int(ptr.value)) or 0),
        qf_xfm_session_end=lambda _s: 0,
        qf_last_error=lambda: b"",
    )
    h.xfm = ctypes.c_void_p(0xD001)
    h.current_session = None
    h.step_count = 0
    h.device_id = 0
    h._destroy_lock = threading.RLock()
    h._lock = h._destroy_lock
    h._active_native_calls = 1
    h._retire_when_idle = False
    h._destroying = False
    h._reference_audio_pending = True
    h._reference_audio_owner = None
    h._sys = sys
    with pytest.raises(RuntimeError, match="reference-audio"):
        h.destroy()
    assert h._retire_when_idle is False, "Guard refusal must NOT wedge handle into zombie _retire_when_idle=True!"
    h._active_native_calls = 0
    h.reference_audio_copy_completed()
    assert h.xfm is not None
    h.destroy()
    assert xfm_destroyed == [0xD001]

    # 3. D5-01: fibo2 & moss_image sampling_session eagerly validate cond_select_schedule before __enter__!
    bad_opts = {"cond_select_schedule": {"mode": "invalid_mode", "dense_tail_steps": 0}}
    fm = QuantFuncFibo2Transformer.__new__(QuantFuncFibo2Transformer)
    torch.nn.Module.__init__(fm)
    fm._init_instance_locking()
    fm._supports_condition_select = True
    fm._active_ref_latents = None
    fm._context_dim_val = 4096
    fm._handle = None
    fm._session_tracker = None
    fm._build_base_session_options = lambda **_kw: {}  # type: ignore[method-assign]
    fm._effective_rope_options = lambda _x: None  # type: ignore[method-assign]
    with pytest.raises(InvalidArgError, match="cond_select_schedule.mode"):
        fm.sampling_session(width=64, height=64, num_steps=4, cond_dtype=0, options=bad_opts)

    mm = QuantFuncMOSSImageTransformer2DModel.__new__(QuantFuncMOSSImageTransformer2DModel)
    torch.nn.Module.__init__(mm)
    mm._init_instance_locking()
    mm._supports_condition_select = True
    mm._text_dim_val = 4096
    mm._handle = None
    mm._session_tracker = None
    mm._ctx_biases_by_key = {}
    mm._active_ref_latents = None
    mm._build_base_session_options = lambda **_kw: {}  # type: ignore[method-assign]
    mm._effective_rope_options = lambda _x: None  # type: ignore[method-assign]
    mm._effective_ref_latents_method = lambda _x, **_kw: None  # type: ignore[method-assign]
    with pytest.raises(InvalidArgError, match="cond_select_schedule.mode"):
        mm.sampling_session(width=64, height=64, num_steps=4, cond_dtype=0, options=bad_opts)

    # 4. D6-02: Non-integer data_offsets ([None, 10], [{}, 10]) raise ValueError (NEVER TypeError)!
    for label, bad_offs in (("none", [None, 10]), ("dict", [{}, 10])):
        hdr = {
            "__metadata__": {"quantfunc_metadata_kv": "1", "quantfunc_model_id": "bad_offs_model"},
            "__qf_opaque_slab__": {"dtype": "U8", "shape": [10], "data_offsets": bad_offs},
            "__qf_opaque_meta__": {"dtype": "U8", "shape": [10], "data_offsets": [0, 10]},
        }
        p = _write_safetensors(tmp_path / f"bad_offs_{label}.safetensors", hdr, b"\x00" * 64)
        with pytest.raises(ValueError, match="malformed"):
            probe_or_verify_sealed_family_header(
                str(p),
                expected_family="flux2",
                accepted_family_aliases=("flux2",),
                lib=None,
            )


# ── Round 4 Closures: D4-01 (NTFS reparse/junction + asymmetric pair_id) & D2-01 (symlink + stage2_post_decode) ──


def test_r4_d4_01_windows_ntfs_junction_reparse_symlink_and_asymmetric_pair_id_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Close DEFECT-SDK-R4-D4-01 & DEFECT-SDK-R4-D2-01(a,b):
    1. assert_toolchain_compatible rejects symlinked & 0x0400 reparse-point leaf kernel DLL;
    2. _discover_windows_kernel_dlls, _select_kernel_plugin, assert_toolchain_compatible & validate_plugin_dir
       reject unprivileged Windows NTFS junctions (islink=False, st_file_attributes=0x0410) on sm*/ & plugin dir;
    3. Asymmetric .qfpid (host_pid=None, kern_pid='b'*32) is rejected in BOTH binary_inspect & download,
       while symmetric legacy (None, None) remains allowed."""
    from quantfunc.native._installer import binary_inspect as _b
    from quantfunc.native._installer import download as _d
    from quantfunc.native._installer import manifest as _m

    def _write_pe(path: Path, pair_id_hex: str | None) -> Path:
        e_lfanew = 0x80
        opt_size = 0xF0
        sec_off = e_lfanew + 24 + opt_size
        raw_ptr = 0x400
        buf = bytearray(raw_ptr + 64)
        buf[0:2] = b"MZ"
        struct.pack_into("<I", buf, 0x3C, e_lfanew)
        buf[e_lfanew : e_lfanew + 4] = b"PE\x00\x00"
        if pair_id_hex is not None:
            pid_bytes = pair_id_hex.encode("ascii")
            struct.pack_into("<HH", buf, e_lfanew + 4, 0x8664, 1)
            struct.pack_into("<H", buf, e_lfanew + 20, opt_size)
            buf[sec_off : sec_off + 8] = b".qfpid\x00\x00"
            struct.pack_into("<IIII", buf, sec_off + 8, len(pid_bytes), 0x1000, len(pid_bytes), raw_ptr)
            buf[raw_ptr : raw_ptr + len(pid_bytes)] = pid_bytes
        else:
            struct.pack_into("<HH", buf, e_lfanew + 4, 0x8664, 0)
            struct.pack_into("<H", buf, e_lfanew + 20, opt_size)
        path.write_bytes(bytes(buf))
        return path

    monkeypatch.setattr(_m, "_torch_cuda_major", lambda: 13)
    monkeypatch.setattr(_m, "_allow_unverified_toolchain", lambda: False)
    monkeypatch.setattr(_b, "_so_cuda_major", lambda _p: 13)
    monkeypatch.delenv(_m._ENV_KERNEL_PLUGIN_DIR, raising=False)

    # (a) assert_toolchain_compatible direct symlink & 0x0400 reparse-point rejection (download.py:2112-2115)
    d_sym = tmp_path / "sym_case"
    d_sym.mkdir()
    host_sym = _write_pe(d_sym / "quantfunc.dll", "a" * 32)
    real_kern = _write_pe(tmp_path / "outside_kern.dll", "a" * 32)
    sym_kern = d_sym / "libquantfunc_kernels.dll"
    sym_kern.symlink_to(real_kern)
    with monkeypatch.context() as mp:
        mp.setattr(_d, "_select_kernel_plugin", lambda _p, **_kw: str(sym_kern))
        with pytest.raises(RuntimeError, match="symlink or reparse point"):
            _d.assert_toolchain_compatible(str(host_sym))

    # Leaf Windows reparse point (islink=False, st_file_attributes=0x0400)
    d_rp = tmp_path / "reparse_leaf"
    d_rp.mkdir()
    host_rp = _write_pe(d_rp / "quantfunc.dll", "a" * 32)
    kern_rp = _write_pe(d_rp / "libquantfunc_kernels.dll", "a" * 32)
    real_lstat = os.lstat

    def _lstat_with_reparse(target_paths: set[str], attrs: int):
        def _fn(p: Any) -> Any:
            st = real_lstat(p)
            if os.path.abspath(os.fspath(p)) in target_paths:
                return SimpleNamespace(
                    st_mode=st.st_mode,
                    st_ino=st.st_ino,
                    st_dev=st.st_dev,
                    st_size=st.st_size,
                    st_mtime_ns=st.st_mtime_ns,
                    st_ctime_ns=st.st_ctime_ns,
                    st_file_attributes=attrs,
                )
            return st

        return _fn

    with monkeypatch.context() as mp:
        mp.setattr(os, "lstat", _lstat_with_reparse({os.path.abspath(str(kern_rp))}, 0x0400))
        # _discover_windows_kernel_dlls skips reparse-point DLL!
        assert _b._discover_windows_kernel_dlls(d_rp, host_dll=host_rp) == []
        # Even if _select_kernel_plugin returned it, assert_toolchain_compatible rejects leaf reparse point!
        mp.setattr(_d, "_select_kernel_plugin", lambda _p, **_kw: str(kern_rp))
        with pytest.raises(RuntimeError, match="symlink or reparse point"):
            _d.assert_toolchain_compatible(str(host_rp))

    # (b) NTFS directory junction sm89/ (islink=False, st_file_attributes=0x0410) rejected across all 3 layers!
    d_junc = tmp_path / "ntfs_junction_case"
    sm89 = d_junc / "sm89"
    sm89.mkdir(parents=True)
    host_j = _write_pe(d_junc / "quantfunc.dll", "a" * 32)
    _write_pe(sm89 / "libquantfunc_kernels.dll", "a" * 32)
    with monkeypatch.context() as mp:
        mp.setattr(os, "lstat", _lstat_with_reparse({os.path.abspath(str(sm89))}, 0x0410))
        assert _b._discover_windows_kernel_dlls(d_junc, host_dll=host_j, expected_cuda_major=13) == []
        assert _d._select_kernel_plugin(str(host_j)) is None
        with pytest.raises(RuntimeError, match="missing per-SM CUDA kernel plugin"):
            _d.assert_toolchain_compatible(str(host_j))

    # (c) validate_plugin_dir (Windows os.name='nt') rejects NTFS junction on dir, sm89/, and leaf DLL!
    pdir = tmp_path / "win_pdir"
    pdir_sm89 = pdir / "sm89"
    pdir_sm89.mkdir(parents=True)
    pdir_dll = _write_pe(pdir / "libquantfunc_kernels.dll", "a" * 32)
    with monkeypatch.context() as mp:
        mp.setattr(_b.os, "name", "nt")
        # 1. Junction on QF_KERNEL_PLUGIN_DIR itself
        mp.setattr(os, "lstat", _lstat_with_reparse({os.path.abspath(str(pdir))}, 0x0410))
        with pytest.raises(RuntimeError, match="reparse-point QF_KERNEL_PLUGIN_DIR"):
            _b.validate_plugin_dir(pdir)
        # 2. Junction on sm89/ inside QF_KERNEL_PLUGIN_DIR
        mp.setattr(os, "lstat", _lstat_with_reparse({os.path.abspath(str(pdir_sm89))}, 0x0410))
        with pytest.raises(RuntimeError, match="reparse-point plugin subdir"):
            _b.validate_plugin_dir(pdir)
        # 3. Reparse-point DLL inside QF_KERNEL_PLUGIN_DIR
        mp.setattr(os, "lstat", _lstat_with_reparse({os.path.abspath(str(pdir_dll))}, 0x0400))
        with pytest.raises(RuntimeError, match="reparse-point plugin DLL"):
            _b.validate_plugin_dir(pdir)

    # (d) Asymmetric .qfpid (host_pid=None, kern_pid='b'*32) rejected in BOTH binary_inspect & download!
    d_asym = tmp_path / "asym_pair"
    d_asym.mkdir()
    host_nopid = _write_pe(d_asym / "quantfunc.dll", None)
    kern_withpid = _write_pe(d_asym / "libquantfunc_kernels.dll", "b" * 32)
    assert _b.pe_pair_id(host_nopid) is None and _b.pe_pair_id(kern_withpid) == "b" * 32
    with pytest.raises(RuntimeError, match="pair_id"):
        _b._discover_windows_kernel_dlls(d_asym, host_dll=host_nopid, expected_cuda_major=13)
    with pytest.raises(RuntimeError, match="pair_id"):
        _d.assert_toolchain_compatible(str(host_nopid))
    with monkeypatch.context() as mp:
        mp.setattr(_d, "_select_kernel_plugin", lambda _p, **_kw: str(kern_withpid))
        with pytest.raises(RuntimeError, match="pair_id"):
            _d.assert_toolchain_compatible(str(host_nopid))

    # Symmetric legacy (host_pid=None, kern_pid=None) remains allowed!
    _write_pe(kern_withpid, None)
    assert len(_b._discover_windows_kernel_dlls(d_asym, host_dll=host_nopid, expected_cuda_major=13)) == 1
    _d.assert_toolchain_compatible(str(host_nopid))


def test_r4_d2_01_minimax_h3_stage2_post_decode_forwards_ref_vlm_off_and_auto_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Close DEFECT-SDK-R4-D2-01(c): make_minimax_h3_two_stage_stages._stage2_post_decode
    (minimax_h3.py:1493-1494) must forward FaceRefineConfig.ref_vlm_encode & refine_mode."""
    from quantfunc._enhance.abi import FaceRefineConfig
    from quantfunc.pipelines.minimax_h3 import make_minimax_h3_two_stage_stages

    monkeypatch.delenv("QF_ENHANCE_REF_VLM_ENCODE", raising=False)
    seen_prompts: list[str] = []

    class _FakeStage2Pipe:
        transformer = SimpleNamespace(_weights_path="/tmp/minimax_h3_ref2va.safetensors", _device_id=0)
        vae = SimpleNamespace(dtype=torch.bfloat16)

        def encode_prompt(self, prompt: str, **_kw: Any) -> tuple[torch.Tensor, None]:
            seen_prompts.append(str(prompt))
            return torch.zeros((1, 4, 8), dtype=torch.bfloat16), None

        def __call__(self, **_kw: Any) -> dict[str, Any]:
            return {"frames": []}

    fp = _FakeStage2Pipe()
    for cfg, expected_prompt in (
        (FaceRefineConfig(steps=2, denoise=0.3, ref_vlm_encode="off"), "studio portrait"),
        (FaceRefineConfig(steps=2, denoise=0.3, refine_mode="auto", ref_vlm_encode="auto"), "<Picture 1> studio portrait"),
    ):
        seen_prompts.clear()
        stages = make_minimax_h3_two_stage_stages(
            width=256,
            height=256,
            scale_by=2.0,
            variant="ref2va",
            face_refine=cfg,
            cas_strength=0.0,
        )
        s2 = stages[1]
        assert s2.stage_call_adapter is not None and s2.post_decode is not None
        out_s2 = s2.stage_call_adapter(fp, s2, None, {"prompt": "studio portrait"})
        captured: list[Any] = []

        def _invoke_factory(out: Any, *, backend_factory: Any = None, **_kw: Any) -> Any:
            assert callable(backend_factory)
            captured.append(backend_factory())
            return out

        with mock.patch("quantfunc.pipelines.minimax_h3.apply_optional_face_refine", side_effect=_invoke_factory):
            s2.post_decode(out_s2, s2)
        assert len(captured) == 1
        assert seen_prompts == [expected_prompt], f"For cfg={cfg!r}, expected {expected_prompt!r}, got {seen_prompts}"



