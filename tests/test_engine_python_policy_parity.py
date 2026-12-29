"""Gate 2: Engine-Python policy parity, CWE-416 GC safety, VAE causal algebra, YCbCrA & Windows store."""

from __future__ import annotations

import ctypes
import json
import os
import struct
import threading
import time
import weakref
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import torch

from quantfunc import cli as qf_cli
from quantfunc.core import checkpoint as ckpt_mod
from quantfunc.core import cond_select_providers as csp
from quantfunc.core import vae_tile_algebra as vta
from quantfunc.core.cond_select import ConditionKeepPlan, ConditionSelectConfig
from quantfunc.core.overrides import RuntimeOverrides
from quantfunc.models import clip as clip_mod
from quantfunc.models import minimax_h3_image as h3_img_mod
from quantfunc.models import qwenimage21 as q21_mod
from quantfunc.models import vae as vae_mod
from quantfunc.models import vsr as vsr_mod
from quantfunc.native import capi, errors, handle, installer
from quantfunc.native._facade import _BackwardCompatFacadeModule, _FacadeDictView, build_symbol_owner_map, install_facade
from quantfunc.native._handle import wire_transport as wt
from quantfunc.pipelines import http_server


def _write_st(path: Path, header: dict[str, Any], payload: bytes = b"") -> Path:
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hb)) + hb + payload)
    return path


# ── UT-1.1: #95/#96 JSON Introspection + QF_ERR_BUFFER_TOO_SMALL = 10 ────────


def test_ut1_1_introspection_buffer_too_small_retry_and_cache(tmp_path: Path) -> None:
    """Two-pass QF_ERR_BUFFER_TOO_SMALL=10 retry, 30s stat4 cache, and <0.0.30 fallback."""
    assert capi.QF_ERR_CANCELLED == 9
    assert capi.QF_ERR_BUFFER_TOO_SMALL == 10
    assert errors.STATUS_EXCEPTION_MAP[capi.QF_ERR_BUFFER_TOO_SMALL] is errors.BufferTooSmallError

    wpath = tmp_path / "model.safetensors"
    wpath.write_bytes(b"0" * 64)
    large_doc = json.dumps(
        {
            "arch": "ltx25",
            "has_embedded_connector": True,
            "supports_weight_bit_mode": ["w4", "a4w3", "a4w2"],
            "pad": "x" * 2048,
        }
    ).encode("utf-8")
    calls: list[int] = []

    class _MockIntroLib:
        def qf_last_error(self) -> bytes:
            return b"buffer too small"

        def qf_probe_checkpoint_capabilities_json(
            self, _path: bytes, _hint: Any, buf: Any, cap: Any, out_len: Any
        ) -> int:
            cap_i = int(cap.value if hasattr(cap, "value") else cap)
            calls.append(cap_i)
            need = len(large_doc) + 1
            out_len._obj.value = need
            if buf is None or cap_i < need:
                return capi.QF_ERR_BUFFER_TOO_SMALL
            ctypes.memmove(buf, large_doc + b"\x00", need)
            return capi.QF_OK

        def qf_query_model_runtime_policy_json(
            self, arch: bytes, _dev: int, buf: Any, cap: Any, out_len: Any
        ) -> int:
            cap_i = int(cap.value if hasattr(cap, "value") else cap)
            doc = json.dumps(
                {"arch": arch.decode(), "default_refine_steps": 0, "supports_weight_bit_mode": ["w4", "a4w3"]}
            ).encode("utf-8")
            need = len(doc) + 1
            out_len._obj.value = need
            if buf is None or cap_i < need:
                return capi.QF_ERR_BUFFER_TOO_SMALL
            ctypes.memmove(buf, doc + b"\x00", need)
            return capi.QF_OK

    lib = _MockIntroLib()
    handle.clear_introspection_caches()
    # Small initial cap triggers QF_ERR_BUFFER_TOO_SMALL retry
    from quantfunc.native._handle import introspection as intro_mod

    with patch.object(intro_mod, "_INTROSPECTION_INITIAL_CAP", 64):
        caps1 = handle.probe_checkpoint_capabilities(lib, wpath)
        assert caps1 is not None and caps1["has_embedded_connector"] is True
        assert len(calls) == 2 and calls[0] == 64 and calls[1] >= len(large_doc) + 1

        # Second call hits 30s stat4 cache (0 extra native calls)
        caps2 = handle.probe_checkpoint_capabilities(lib, wpath)
        assert caps2 == caps1 and len(calls) == 2

        pol = handle.query_model_runtime_policy(lib, "minimax_h3_image", sm_arch=89)
        assert pol is not None and pol["default_refine_steps"] == 0

    # Legacy lib without #95/#96 returns None gracefully
    assert handle.probe_checkpoint_capabilities(SimpleNamespace(), wpath) is None
    assert handle.query_model_runtime_policy(SimpleNamespace(), "flux2", sm_arch=89) is None


# ── UT-1.2 & UT-1.3: Anti-Spoof is_sealed_quantfunc_stub & LTX-2.5 Connectors ─


def test_ut1_2_anti_spoof_sealed_stub_and_ltx25_connector_discovery(tmp_path: Path) -> None:
    """Dense BF16 spoof with quantfunc_metadata_kv='1' MUST be rejected; real stubs pass."""
    # (a) Dense BF16 spoof (DEFECT-D1-04) -> MUST fail closed with ValueError("unquantized/dense")!
    spoof_meta = {"quantfunc_metadata_kv": "1", "quantfunc_model_id": "12345678-1234-1234-1234-1234567890ab"}
    spoof_tensors = {
        "blocks.0.attn.qkv.weight": {"dtype": "BF16", "shape": [64, 64], "data_offsets": [0, 8192]},
    }
    with pytest.raises(ValueError, match="unquantized/dense"):
        ckpt_mod.is_sealed_quantfunc_stub(spoof_meta, spoof_tensors)

    # (b) Plaintext qf_key_schema / GPTQ .qzeros -> fail closed with ValueError
    with pytest.raises(ValueError):
        ckpt_mod.is_sealed_quantfunc_stub(
            {"quantfunc_metadata_kv": "1", "qf_key_schema": "v1"},
            {"__qf_opaque_slab__": {"dtype": "U8", "shape": [16], "data_offsets": [0, 16]}},
        )
    with pytest.raises(ValueError):
        ckpt_mod.is_sealed_quantfunc_stub(
            {"quantfunc_metadata_kv": "1"},
            {"blocks.0.qzeros": {"dtype": "I32", "shape": [4], "data_offsets": [0, 16]}},
        )

    # (c) Legitimate 2-key U8 opaque slab stub -> accepted!
    valid_stub_tensors = {
        "__qf_opaque_slab__": {"dtype": "U8", "shape": [16], "data_offsets": [0, 16]},
        "__qf_meta_stub__": {"dtype": "U8", "shape": [4], "data_offsets": [16, 20]},
    }
    assert ckpt_mod.is_sealed_quantfunc_stub(spoof_meta, valid_stub_tensors) is True

    # (d) Sealed LTX-2.5 self-contained stub connector discovery
    from quantfunc.models.ltx25 import _discover_connectors_path

    ltx_stub = _write_st(
        tmp_path / "ltx-2.5-22b-distilled-quantfunc-int4.safetensors",
        {"__metadata__": spoof_meta, **valid_stub_tensors},
        b"\x00" * 20,
    )
    assert _discover_connectors_path(ltx_stub) == str(ltx_stub.resolve())


# ── UT-1.4: FastCLIP Default int8, Qwen2.5-VL No False Downgrade, Safe B=1 Truncation ─


def test_ut1_4_fast_clip_int8_policy_and_right_pad_truncation(tmp_path: Path) -> None:
    """Qwen2.5-VL stays 'int8' on all SMs; set_runtime_options downgrades Gemma4/UMT5; B=1 VLM truncation is safe."""
    q25_hdr = _write_st(
        tmp_path / "qwen25_vl.safetensors",
        {"model.layers.0.self_attn.k_proj.bias": {"dtype": "BF16", "shape": [512], "data_offsets": [0, 1024]}},
        b"\x00" * 1024,
    )
    for sm_code in (75, 86, 89, 120):
        fake_lib = SimpleNamespace(
            qf_device_query_caps=lambda _d, ptr, _sm=sm_code: (setattr(ptr._obj, "arch_code", _sm) or capi.QF_OK)
        )
        assert (
            clip_mod._resolve_effective_clip_attn_backend(
                "int8", arch="qwen25_vl", weights_path=str(q25_hdr), lib=fake_lib
            )
            == "int8"
        )

    # QF: prefix defense-in-depth regex
    assert clip_mod._is_unsupported_int8_attn_diag(capi.QF_ERR_UNSUPPORTED, "QF:TE_ATTN_D unsupported head_dim")
    assert clip_mod._is_unsupported_int8_attn_diag(capi.QF_ERR_UNSUPPORTED, "QF:TE_ATTN_BIAS unsupported")
    assert not clip_mod._is_unsupported_int8_attn_diag(capi.QF_ERR_INVALID_ARG, "QF:TE_ATTN_D")

    # B=1 right-pad truncation safety (left-pad & visual token in masked tail -> False)
    allow_lp, s_lp = clip_mod._resolve_right_pad_truncation(
        torch.tensor([[0, 0, 1, 1]], dtype=torch.int32), None, 1, 4, True
    )
    assert (allow_lp, s_lp) == (False, 4)

    allow_vis_tail, s_vt = clip_mod._resolve_right_pad_truncation(
        torch.tensor([[1, 1, 0, 0]], dtype=torch.int32),
        torch.tensor([[0, 0, 1, 0]], dtype=torch.uint8),
        1,
        4,
        True,
    )
    assert (allow_vis_tail, s_vt) == (False, 4)

    allow_vis_ok, s_vok = clip_mod._resolve_right_pad_truncation(
        torch.tensor([[1, 1, 1, 0, 0]], dtype=torch.int32),
        torch.tensor([[0, 1, 1, 0, 0]], dtype=torch.uint8),
        1,
        5,
        True,
    )
    assert (allow_vis_ok, s_vok) == (True, 3)

    # set_runtime_options on Gemma4 MUST downgrade int8 -> auto
    seen_opts: list[tuple[int, int, int, int]] = []

    class _FakeClipLib:
        def qf_clip_set_runtime_options(self, _h: Any, a: int, s: int, g: int, b: int) -> int:
            seen_opts.append((a, s, g, b))
            return capi.QF_OK

        def qf_last_error(self) -> bytes:
            return b""

    enc = object.__new__(clip_mod.FastClipEncoder)
    enc._lib = _FakeClipLib()
    enc._raw_handle = ctypes.c_void_p(0x1234)
    enc._device_id = 0
    enc._attn_mode = capi.QF_CLIP_ATTN_AUTO
    enc._sparse_mode = capi.QF_CLIP_SPARSE_OFF
    enc._graph_mode = 0
    enc._vram_budget_mb = 0
    enc._lock = threading.RLock()
    enc._info = clip_mod.ClipInfo(
        arch="gemma4",
        arch_id=capi.QF_CLIP_ARCH_GEMMA4,
        weight_format="int8_convrot",
        weight_format_id=capi.QF_CLIP_FMT_INT8_CONVROT,
        hidden_size=128,
        num_layers=4,
        num_q_heads=2,
        num_kv_heads=2,
        head_dim=256,
        vocab_size=1024,
        act_dtype_id=capi.QF_DTYPE_BF16,
        has_vision_tower=False,
        supports_current_sm=True,
        estimated_weight_bytes=1024,
    )
    enc.set_runtime_options(attention_backend="int8")
    assert seen_opts[-1][0] == capi.QF_CLIP_ATTN_AUTO


# ── UT-1.5 & UT-1.6: Refine Steps, Allowlists 23/48, prefix_2x, VSR Final Chunk ─


def test_ut1_5_and_1_6_allowlists_refine_wire_http_bool_and_vsr_final_flag() -> None:
    """Allowlists=23/50, forbidden=26, H3-Image default refine=False, HTTP bool guard, VSR FINAL_STREAM_CHUNK>=0.0.30."""
    assert len(handle.CREATE_CONFIG_ALLOWLIST) == 23
    assert "weight_bit_mode" in handle.CREATE_CONFIG_ALLOWLIST
    assert len(handle.FORBIDDEN_CREATE_KEYS) == 26
    assert "step_cache_diff_beta" in handle.FORBIDDEN_CREATE_KEYS
    assert len(handle.SESSION_OPTIONS_ALLOWLIST) == 50
    for k in (
        "refine_steps",
        "prefix_2x",
        "cuda_graph_mode",
        "allow_empty_ref_step",
        "ref_mask_flag",
        "step_cache_diff_beta",
    ):
        assert k in handle.SESSION_OPTIONS_ALLOWLIST
    assert capi.QF_VSR_STEP_FLAG_FINAL_STREAM_CHUNK == (1 << 3)
    assert capi.QF_VSR_STEP_FLAGS_KNOWN_MASK == 0x0F

    # H3-Image _ENGINE_HAS_DEFAULT_REFINE == False
    assert h3_img_mod.QuantFuncMiniMaxH3ImageTransformer2DModel._ENGINE_HAS_DEFAULT_REFINE is False

    # prefix_2x bool normalization: False -> "off" (NEVER bool("off") == True!)
    from quantfunc.core.session_schema import normalize_prefix_2x

    assert normalize_prefix_2x(True) == "on"
    assert normalize_prefix_2x(False) == "off"
    assert normalize_prefix_2x("off") == "off"
    assert normalize_prefix_2x("auto") == "auto"

    # GenerateRequest MUST block Pydantic v2 bool->int coercion on refine_steps
    GenReq = http_server._get_generate_request_cls()
    req_bool = GenReq.model_validate({"refine_steps": True}) if hasattr(GenReq, "model_validate") else GenReq(refine_steps=True)
    assert req_bool.refine_steps is True  # NOT coerced to 1!
    with pytest.raises(ValueError, match="refine_steps"):
        RuntimeOverrides.from_dict({"refine_steps": req_bool.refine_steps})

    # FlashVSR sp.vsr_flags |= QF_VSR_STEP_FLAG_FINAL_STREAM_CHUNK gated on >= 0.0.30
    captured_flags: dict[str, int] = {}
    for ver_str, expected_bit in (("0.0.29", 0), ("0.0.30", capi.QF_VSR_STEP_FLAG_FINAL_STREAM_CHUNK)):
        class _FakeVsrLib:
            _qf_engine_version = tuple(int(x) for x in ver_str.split("."))

            def qf_version(self) -> bytes:
                return ver_str.encode()

            def qf_last_error(self) -> bytes:
                return b""

            def qf_default_step_vsr_params(self) -> capi.QFStepVsrParams:
                return capi.QFStepVsrParams()

            def qf_default_vae_decode_params(self) -> capi.QFVaeDecodeParams:
                return capi.QFVaeDecodeParams()

            def qf_xfm_step_vsr(self, _s: Any, _p: Any) -> int:
                return 0

            def qf_xfm_session_begin(self, *_a: Any) -> int:
                return 0

            def qf_xfm_session_end(self, *_a: Any) -> int:
                return 0

            def qf_default_vae_decode_cond_params(self) -> capi.QFVaeDecodeCondParams:
                return capi.QFVaeDecodeCondParams()

            def qf_vae_decode_cond(self, *_a: Any) -> int:
                return 0

            def qf_default_vsr_color_fix_params(self) -> capi.QFVsrColorFixParams:
                return capi.QFVsrColorFixParams()

            def qf_vsr_color_fix(self, *_a: Any) -> int:
                return 0

            def qf_upscale_plan_tiles(self, *_a: Any) -> int:
                return 0

            def qf_default_upscale_tile_plan_params(self) -> capi.QFUpscaleTilePlanParams:
                return capi.QFUpscaleTilePlanParams()

            def qf_device_query_caps(self, _d: int, p: Any) -> int:
                p._obj.arch_code = 89
                return 0

        class _FakeXfmCtx:
            device_id = 0

            def session_begin(self, *_a: Any, **_kw: Any) -> None:
                pass

            def end_session_if_open(self) -> None:
                pass

            def step_vsr(self, sp: capi.QFStepVsrParams) -> None:
                captured_flags[ver_str] = int(sp.vsr_flags)

        class _FakeVaeCtx:
            _vae_arch = "wan21_tcdecoder"

            def new_decode_params(self) -> capi.QFVaeDecodeParams:
                return capi.QFVaeDecodeParams()

            def query_output_shape(self, _p: Any) -> tuple[tuple[int, int, int, int, int], int]:
                return (1, 3, 5, 64, 64), 1 * 3 * 5 * 64 * 64 * 2

            def decode(self, _p: Any) -> None:
                pass

        vsr_mod.execute_native_vsr_step(
            _FakeVsrLib(),
            xfm_ctx=_FakeXfmCtx(),
            vae_ctx=_FakeVaeCtx(),
            tile_rgb=torch.zeros((5, 32, 32, 3), dtype=torch.bfloat16),
            out_h=64,
            out_w=64,
            sigma=1.0,
            seed=42,
            arch="flashvsr",
            upscale_factor=2,
            is_final_stream_chunk=True,
        )
        assert (captured_flags[ver_str] & capi.QF_VSR_STEP_FLAG_FINAL_STREAM_CHUNK) == expected_bit


# ── UT-3.2: Causal 3D VAE Tile Algebra & QuantFuncVAE.decode(z, timestep) ────


def test_ut3_2_vae_causal_tile_algebra_and_decode_timestep() -> None:
    """Causal decode/encode window invariants + r_s rounding + B>1 uniform timestep validation."""
    # (1) Spatial pixel rounding: 500, 500, 48 on r_s=32 -> (512, 512, 64)
    assert vta.align_encode_pixel_tiles(500, 500, 48, 32) == (512, 512, 64)

    # (2) Causal decode temporal windows: r_t=8, T=13 (97 frames) + tile_t=1 clamp safety
    w_dec = vta.plan_causal_decode_temporal_windows(13, 8, 2, 8, True)
    total_px = sum(1 + (w.end - w.start - 1) * 8 for w in w_dec) - sum(w.overlap_prev_out for w in w_dec[1:])
    assert total_px == 97
    w_t1 = vta.plan_causal_decode_temporal_windows(5, 1, 1, 8, True)
    assert all(w.overlap_prev_out >= 0 for w in w_t1)

    # (3) Causal encode temporal windows: overlap_t=0 & ov_lat == 1 zero-division-free stitch!
    w_enc0 = vta.plan_causal_encode_temporal_windows(97, 33, 0, 8, True)
    assert all((w.end - w.start - 1) % 8 == 0 for w in w_enc0)
    chunks = [(torch.ones((1, 4, 1 + (w.end - w.start - 1) // 8, 2, 2)), w.overlap_prev_out) for w in w_enc0]
    stitched = vta.stitch_temporal_chunks(chunks, dim=2)
    assert stitched.shape[2] == 13

    # (4) QuantFuncVAE decode timestep validation (B=2 uniform passes; heterogeneous & >1.0 fail)
    assert vae_mod._validate_decode_timestep(torch.full((2,), 0.05)) == pytest.approx(0.05)
    with pytest.raises(ValueError, match="heterogeneous"):
        vae_mod._validate_decode_timestep(torch.tensor([0.05, 0.10]))
    with pytest.raises(ValueError, match=r"\[0\.0, 1\.0\]"):
        vae_mod._validate_decode_timestep(1.5)
    with pytest.raises(ValueError):
        vae_mod._validate_decode_timestep(True)


# ── UT-4.1 & UT-4.2: YCbCrA, 0::4 Anchors, 4:2:0 Provenance, Qwen21 Lock ─────


def test_ut4_1_and_4_2_ycbcra_anchors_provenance_and_qwen21_lock() -> None:
    """4-ch YCbCrA, 0::4 anchors (>=6.25%), 4:2:0 provenance (<256 MiB for 121f), Qwen-Image-2.1 lock."""
    assert csp.NATIVE_MB_ALGO_VERSION == 2

    # (a) 4-ch RGBA neutral-gray premultiplied DCT energy distinguishes alpha-only change
    rgb = np.full((32, 32, 3), 200, dtype=np.uint8)
    a1 = np.full((32, 32, 1), 255, dtype=np.uint8)
    a2 = np.zeros((32, 32, 1), dtype=np.uint8)
    a2[:16, :16, :] = 255
    e1, _ = csp._compute_intra_ycbcra_macroblock_signals(np.concatenate([rgb, a1], axis=-1), "u8", 2, 2, 1.0)
    e2, _ = csp._compute_intra_ycbcra_macroblock_signals(np.concatenate([rgb, a2], axis=-1), "u8", 2, 2, 1.0)
    assert not np.allclose(e1, e2)

    # (b) 0::4 spatial anchor >= 6.25% for EVERY H, W in 1..16
    for h in range(1, 17):
        for w in range(1, 17):
            m = csp.build_spatial_anchor_mask(1, h, w)
            assert m.sum() / (h * w) >= 0.0625

    # (c) Pixel-aware small-ref exemption: 512x512 (256 tok) NOT exempt; 128x128 exempt
    assert csp.is_small_ref_exempt(orig_tokens=256, t_tok=1, px_h=512, px_w=512) is False
    assert csp.is_small_ref_exempt(orig_tokens=64, t_tok=1, px_h=512, px_w=512) is True
    assert csp.is_small_ref_exempt(orig_tokens=100, t_tok=1, px_h=128, px_w=128) is True

    # (d) 4:2:0 compact video provenance: 121 x 768 x 1280 fits strictly under 256 MiB!
    est = csp.estimate_compact_provenance_bytes(121, 768, 1280, 3)
    assert est < csp._PROVENANCE_MAX_ENTRY_BYTES

    # (e) Qwen-Image-2.1 unbypassable Exact Prefix Cache lock on BOTH auto & explicit config
    from quantfunc.core.cond_select import CondKeepEntry

    q21 = object.__new__(q21_mod.QuantFuncQwenImage21Transformer2DModel)
    q21._condition_select_config = ConditionSelectConfig(
        enabled=True, schedule_mode="prefix_sparse_tail_full", dense_tail_steps=2
    )
    q21._refs_speedup = True
    q21._active_ref_keep_masks = None
    q21._active_cond_select_plan = None
    q21._active_ref_pixels = None
    q21._thread_local_ref_pixels = threading.local()
    q21._handle = None
    plan = ConditionKeepPlan(
        entries=(CondKeepEntry(cond_index=0, orig_grid=(1, 2, 2), keep_mask=(True, False, True, False)),),
        step_schedule="prefix_sparse_tail_full",
        dense_tail_steps=3,
    )
    with pytest.warns(UserWarning, match="Exact Prefix Cache"):
        _masks, cond_sched = q21._resolve_step_ref_select_options(
            refs=[torch.zeros((1, 4, 2, 2))],
            condition_keep_plan=plan,
        )
    assert cond_sched is None


# ── UT-5.2: CWE-416 UAF Torture, RankPinnedEngineHandle, atexit Drain ────────


def test_ut5_2_cwe416_uaf_torture_and_rank_pinned_gc() -> None:
    """Thread A mid-encode + Thread B destroy_nonblocking + Thread C register_live_handle -> 0 UAF, 1 destroy."""
    destroy_events: list[tuple[str, float]] = []
    encode_entered = threading.Event()
    allow_encode_exit = threading.Event()

    class _TortureClipLib:
        def qf_clip_encode(self, _ptr: Any, _params: Any) -> int:
            encode_entered.set()
            allow_encode_exit.wait(timeout=2.0)
            destroy_events.append(("encode_exit", time.monotonic()))
            return capi.QF_OK

        def qf_clip_destroy(self, ptr: Any) -> int:
            raw_v = ptr.value if hasattr(ptr, "value") else int(ptr)
            destroy_events.append((f"destroy:{raw_v}", time.monotonic()))
            return capi.QF_OK

        def qf_last_error(self) -> bytes:
            return b""

    lib = _TortureClipLib()
    ch = handle.NativeClipHandle(lib, ctypes.c_void_p(0xCAFE), device_id=0)
    wref = weakref.ref(ch)

    t_enc = threading.Thread(target=lambda _h=ch: _h.encode(capi.QFClipEncodeParams()))
    t_enc.start()
    assert encode_entered.wait(timeout=2.0)

    # Thread B calls destroy_nonblocking() while Thread A holds lock inside encode!
    ch.destroy_nonblocking()
    # Thread C calls register_live_handle() mid-encode -> MUST NOT drain/destroy while Thread A runs!
    class _DummyHandle:
        pass

    dummy = _DummyHandle()
    wt.register_live_handle(dummy)
    wt.discard_live_handle(dummy)
    assert not any(ev[0].startswith("destroy:") for ev in destroy_events), f"CWE-416 UAF! {destroy_events}"

    # Release Thread A -> destroy fires EXACTLY ONCE AFTER encode_exit!
    allow_encode_exit.set()
    t_enc.join(timeout=2.0)
    destroys = [ev for ev in destroy_events if ev[0].startswith("destroy:")]
    assert len(destroys) == 1
    assert destroy_events[0][0] == "encode_exit"
    del ch
    import gc

    gc.collect()
    assert wref() is None

    # RankPinnedEngineHandle.__del__ calls session_end ONLY (NEVER qf_xfm_destroy!)
    rp_calls: list[str] = []

    class _FakeParent:
        lib = SimpleNamespace(
            qf_xfm_session_end=lambda _s: (rp_calls.append("session_end") or 0),
            qf_xfm_destroy=lambda _x: (rp_calls.append("xfm_destroy") or 0),
        )
        xfm = ctypes.c_void_p(0x1111)
        device_id = 0
        capacity_bytes = 0
        host_weight_bytes = 0
        _model_arch = "flux2"
        applied_lora_sig: tuple[Any, ...] = ()
        create_cfg: dict[str, Any] = {}
        _destroying = False

    rp = handle.RankPinnedEngineHandle(_FakeParent(), rank=1, device_id=0)
    rp.current_session = ctypes.c_void_p(0x2222)
    rp.__del__()
    # Non-blocking GC __del__: zero synchronous C++ calls inside __del__, deferred until safe drain!
    assert rp_calls == []
    handle._drain_deferred_raw_c_destroys(suppress_errors=True)
    assert rp_calls == ["session_end"]


# ── UT-5.3: Windows Bounded seek() pe_pair_id, CWE-22 active.json, Non-Blocking Lock ─


def test_ut5_3_pe_pair_id_bounded_seek_cwe22_active_json_and_nonblocking_lock(tmp_path: Path) -> None:
    """pe_pair_id reads < 65 KiB on 10 MiB PE DLL; active.json blocks traversal; _install_lock(nonblocking=True) < 50ms."""
    # Construct synthetic 10 MiB PE binary with .qfpid section at offset 9 MiB
    pe_path = tmp_path / "libquantfunc_kernels-12.dll"
    assert installer._WIN_KERNEL_DLL_RE.match("libquantfunc_kernels.dll")
    assert installer._WIN_KERNEL_DLL_RE.match("libquantfunc_kernels-12.dll")
    assert installer._WIN_KERNEL_DLL_RE.match("quantfunc_kernels_cuda_sm120.dll")

    pair_hex = b"0123456789abcdef0123456789abcdef"
    e_lfanew = 0x80
    opt_size = 0xF0
    sec_off = e_lfanew + 4 + 20 + opt_size
    raw_ptr = 9 * 1024 * 1024  # 9 MiB deep!
    hdr = bytearray(4096)
    hdr[0:2] = b"MZ"
    struct.pack_into("<I", hdr, 0x3C, e_lfanew)
    hdr[e_lfanew : e_lfanew + 4] = b"PE\x00\x00"
    struct.pack_into("<HH", hdr, e_lfanew + 4 + 2, 1, 0)  # nsec=1
    struct.pack_into("<H", hdr, e_lfanew + 4 + 16, opt_size)
    hdr[sec_off : sec_off + 8] = b".qfpid\x00\x00"
    struct.pack_into("<IIII", hdr, sec_off + 8, len(pair_hex), 0x1000, len(pair_hex), raw_ptr)

    with open(pe_path, "wb") as f:
        f.write(hdr)
        f.seek(raw_ptr)
        f.write(pair_hex)

    # Track exact bytes read by wrapping builtins.open
    bytes_read = 0
    real_open = open

    class _CountingFile:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def read(self, n: int = -1) -> bytes:
            nonlocal bytes_read
            data = self._inner.read(n)
            bytes_read += len(data)
            return data

        def seek(self, off: int, whence: int = 0) -> int:
            return self._inner.seek(off, whence)

        def __enter__(self) -> _CountingFile:
            return self

        def __exit__(self, *a: Any) -> None:
            self._inner.close()

    with patch("builtins.open", side_effect=lambda *a, **kw: _CountingFile(real_open(*a, **kw))):
        got_pid = installer.pe_pair_id(pe_path)
    assert got_pid == pair_hex.decode()
    assert bytes_read < 65536 + 256, f"pe_pair_id read {bytes_read} bytes (must be < 65 KiB!)"

    # CWE-22 containment on active.json
    with pytest.raises(ValueError):
        installer.validate_active_pointer_doc(tmp_path, {"rel_dir": "../evil", "pair_id": "a" * 32})
    with pytest.raises(ValueError):
        installer.validate_active_pointer_doc(tmp_path, {"rel_dir": "/etc/passwd", "pair_id": "a" * 32})

    # Non-blocking _install_lock returns immediately (< 50 ms) when contended
    lock_file = tmp_path / ".install.lock"
    with installer._install_lock(lock_file):
        t0 = time.monotonic()
        with installer._install_lock(lock_file, nonblocking=True) as acq:
            elapsed = time.monotonic() - t0
            assert acq is False
            assert elapsed < 0.05


# ── UT-5.5: _FacadeDictView & _BackwardCompatFacadeModule Live Monkeypatch ───


def test_ut5_5_facade_dict_view_and_cli_patch_object() -> None:
    """Verify _FacadeDictView pop/setdefault/update/exec and patch.object(qf_cli, '_post_license_json')."""
    import types

    owner_a = types.ModuleType("_test_owner_a")
    owner_a.X = 10
    owner_a.Y = 20
    raw: dict[str, Any] = {}
    view = _FacadeDictView(raw, {"X": owner_a, "Y": owner_a}, default_owner=owner_a)

    assert view["X"] == 10
    view["X"] = 99
    assert owner_a.X == 99
    assert view.setdefault("X", 123) == 99
    assert view.setdefault("Z", 77) == 77 and owner_a.Z == 77
    view.update({"X": 42, "W": 88})
    assert owner_a.X == 42 and owner_a.W == 88
    assert view.pop("Y") == 20 and not hasattr(owner_a, "Y")
    assert view.pop("MISSING", "fb") == "fb"

    # CPython exec() reads live snapshot cleanly
    ns: dict[str, Any] = {}
    view._sync_snapshot_for_c_exec()
    exec("RES = X + W", view, ns)
    assert ns["RES"] == 130

    # Live patch.object on decomposed qf_cli facade routes to _diag_cmds
    from quantfunc._cli import diag_cmds

    with patch.object(qf_cli, "_post_license_json", return_value=(200, {"ok": True})):
        assert diag_cmds._post_license_json("https://example.invalid", {}, None) == (200, {"ok": True})
