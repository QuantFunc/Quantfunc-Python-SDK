"""Comprehensive pure-CPU unit & mutation tests for condition token selection and scoped LoRAs.

Covers:
- P01 (test_codec_and_rescale): RFC 4648 LSB-first bitmask codec, trailing-bit & pad-bit guards,
  Eq. 8 rescale_thresholds, ConditionSelectConfig, ConditionSelectionSchedule, CondKeepEntry,
  ConditionKeepPlan, and project_contiguous_ranges.
- P02 (test_providers): Clean-room NativeMacroblockProvider (solid fallback, foreground retention,
  static SKIP >=95% drop, translating object tracking, boundary resolutions, threshold/priority/hybrid
  modes, deterministic tie-break, VLM 0.25x rule) and CustomMaskProvider positive/negative paths.
- P03 (test_handle_and_lora): L0 handle.py 28-key allowlist, bool-as-int guards, < (0,0,26) version
  gating (condition selection keys + explicit LoRA scope), LoRAEntry.scope, gazer=='codec' mixed stack,
  strict __metadata__['lora_alpha'] parsing, and RuntimeOverrides integration.
- P04 (test_models_and_parallel): MiniMax-H3 (Ref2VA/FL2VA + ref_audio isolation), MiniMax-H3-Image
  (set_image_conditions + VLM vision selection), Qwen-Image-2.1 (multi-ref + batch=2 CFG +
  prefix_sparse_tail_full), MOSS-Image (Isolated KV & Inline + prefix_sparse_tail_full), Krea-2 &
  LTX-2.5 fail-closed rejection, ThreadPoolExecutor parallel overlap with VAE encode, and
  MiniMax-H3 VAE _tiled_encode separable corner-seam regression test.
- P05 & Mutation Arms M-P1 / M-P2: Clean import without optional deps (zero eager numpy/torch),
  disabling SKIP/dead-zone turns P02 RED, and injecting top-level numpy or model-name leaks into
  L1 core selection modules turns static/import gates RED.
"""

from __future__ import annotations

import base64
import gc
import inspect
import json
import logging
import math
import os
import shutil
import struct
import subprocess
import sys
import textwrap
import time
import weakref
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from conftest import FakeQFLib
from test_layering_and_hygiene import REPO_ROOT, check_layering_dag

import quantfunc.core.cond_select_providers as providers_mod
from quantfunc.accelerate.serving import (
    _apply_av_conditions,
    apply_runtime_overrides,
    restore_runtime_overrides,
)
from quantfunc.core.cond_select import (
    MAX_COND_KEEP_TOKENS,
    MAX_STEP_REF_MASK_TOKENS,
    MAX_TEXT_KEEP_TOKENS,
    NATIVE_MB_ALGO_VERSION,
    ConditionKeepPlan,
    ConditionMaskProvider,
    ConditionSelectConfig,
    ConditionSelectionSchedule,
    CondKeepEntry,
    pack_keep_mask_b64,
    project_contiguous_ranges,
    rescale_thresholds,
    unpack_keep_mask_b64,
)
from quantfunc.core.cond_select_providers import (
    CustomMaskProvider,
    NativeMacroblockProvider,
    compute_condition_masks_parallel,
)
from quantfunc.core.lora import (
    VALID_LORA_SCOPES,
    LoRAEntry,
    LoRAManager,
    detect_lora_metadata_scope,
    inspect_lora_metadata,
    normalize_lora_entries,
    parse_metadata_lora_alpha,
)
from quantfunc.core.overrides import UNSET, RuntimeOverrides
from quantfunc.models import (
    QuantFuncKrea2Transformer2DModel,
    QuantFuncLTX25Transformer3DModel,
    QuantFuncMiniMaxH3ImageTransformer2DModel,
    QuantFuncMiniMaxH3Transformer3DModel,
    QuantFuncMOSSImageTransformer2DModel,
    QuantFuncQwenImage21Transformer2DModel,
)
from quantfunc.models import base as base_mod
from quantfunc.models.minimax_h3_vae import QuantFuncMiniMaxH3VideoVAE
from quantfunc.native import handle as handle_mod
from quantfunc.native.capi import QF_DTYPE_BF16
from quantfunc.native.errors import InvalidArgError, UnsupportedError
from quantfunc.native.handle import (
    MIN_ENGINE_VERSION_FOR_COND_SELECT,
    SESSION_OPTIONS_ALLOWLIST,
    T16_COND_SELECT_SESSION_KEYS,
    QFEngineHandle,
    _normalize_lora_payload,
    validate_session_options,
)
from quantfunc.native.loader import (
    parse_engine_version_string,
    resolve_effective_engine_version,
)
from quantfunc.pipelines.minimax_h3 import (
    build_h3_vlm_text_keep_plan,
    encode_h3_conditions_with_select,
)
from quantfunc.pipelines.minimax_h3_image import QuantFuncMiniMaxH3ImagePipeline
from quantfunc.pipelines.serving import _format_safe_lora_entry

_H3_PDD_SIGMAS: list[float] = [1.0, 0.85, 0.6, 0.35, 0.15, 0.05, 0.0]


def _write_safetensors(
    path: Path,
    tensors: dict[str, tuple[list[int], str, bytes]],
    metadata: dict[str, str] | None = None,
) -> Path:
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


def _make_lora_file(
    path: Path,
    *,
    metadata: dict[str, str] | None = None,
    codec_ref_layout: bool = False,
) -> Path:
    raw_a = b"\x00" * (4 * 8 * 2)
    raw_b = b"\x00" * (8 * 4 * 2)
    if codec_ref_layout:
        tensors = {
            "transformer_blocks.0.attn.to_q.lora_A.weight": ([4, 8], "BF16", raw_a),
            "transformer_blocks.0.attn.to_q.lora_B.weight": ([8, 4], "BF16", raw_b),
            "transformer_blocks.0.attn.to_k.lora_A.weight": ([4, 8], "BF16", raw_a),
            "transformer_blocks.0.attn.to_k.lora_B.weight": ([8, 4], "BF16", raw_b),
            "transformer_blocks.0.attn.to_v.lora_A.weight": ([4, 8], "BF16", raw_a),
            "transformer_blocks.0.attn.to_v.lora_B.weight": ([8, 4], "BF16", raw_b),
            "transformer_blocks.0.attn.to_out.0.lora_A.weight": ([4, 8], "BF16", raw_a),
            "transformer_blocks.0.attn.to_out.0.lora_B.weight": ([8, 4], "BF16", raw_b),
            "transformer_blocks.0.ff.net.0.proj.lora_A.weight": ([4, 8], "BF16", raw_a),
            "transformer_blocks.0.ff.net.0.proj.lora_B.weight": ([8, 4], "BF16", raw_b),
            "transformer_blocks.0.ff.net.2.lora_A.weight": ([4, 8], "BF16", raw_a),
            "transformer_blocks.0.ff.net.2.lora_B.weight": ([8, 4], "BF16", raw_b),
            # Final block only has K and V (no Q)
            "transformer_blocks.49.attn.to_k.lora_A.weight": ([4, 8], "BF16", raw_a),
            "transformer_blocks.49.attn.to_k.lora_B.weight": ([8, 4], "BF16", raw_b),
            "transformer_blocks.49.attn.to_v.lora_A.weight": ([4, 8], "BF16", raw_a),
            "transformer_blocks.49.attn.to_v.lora_B.weight": ([8, 4], "BF16", raw_b),
        }
    else:
        tensors = {
            "blocks.0.attn.qkv_proj.lora_A.weight": ([4, 8], "BF16", raw_a),
            "blocks.0.attn.qkv_proj.lora_B.weight": ([8, 4], "BF16", raw_b),
        }
    return _write_safetensors(path, tensors, metadata=metadata)


def _make_textured_quadrant_image(h: int = 128, w: int = 128, *, noise_amp: float = 0.0) -> np.ndarray:
    """Create RGB float32 [H, W, 3] in [0, 255] with a high-contrast checkerboard in top-left quadrant."""
    rng = np.random.default_rng(42)
    img = np.full((h, w, 3), 120.0, dtype=np.float32)
    if noise_amp > 0.0:
        img += rng.uniform(-noise_amp, noise_amp, size=img.shape).astype(np.float32)
    # High-contrast 4x4 checkerboard inside top-left 64x64 quadrant (tokens [0..1, 0..1])
    yy, xx = np.indices((h // 2, w // 2))
    checker = (((yy // 4) + (xx // 4)) % 2).astype(np.float32)
    img[: h // 2, : w // 2, :] = np.where(checker[..., None] > 0.5, 240.0, 20.0)
    return np.clip(img, 0.0, 255.0)


def _make_static_video(
    num_frames: int = 25,
    h: int = 128,
    w: int = 128,
    *,
    noise_amp: float = 1.2,
) -> np.ndarray:
    """Create a static low-texture video with optional faint sensor noise below skip_sad."""
    rng = np.random.default_rng(7)
    base = np.full((h, w, 3), 128.0, dtype=np.float32)
    frames = np.repeat(base[None, ...], num_frames, axis=0)
    if noise_amp > 0.0:
        frames = np.clip(
            frames + rng.uniform(-noise_amp, noise_amp, size=frames.shape).astype(np.float32),
            0.0,
            255.0,
        )
    return frames


def _make_translating_video(num_frames: int = 5, h: int = 128, w: int = 128) -> np.ndarray:
    """Create a video with a high-contrast 32x32 textured patch translating +6px/frame along X."""
    frames = np.full((num_frames, h, w, 3), 100.0, dtype=np.float32)
    py, px = np.indices((32, 32))
    patch = np.where((((py // 4) + (px // 4)) % 2) > 0, 245.0, 15.0).astype(np.float32)
    for t in range(num_frames):
        x0 = 16 + t * 6
        y0 = 48
        frames[t, y0 : y0 + 32, x0 : x0 + 32, :] = patch[..., None]
    return frames


# ── P01: Bitmask Codec, Eq. 8 Rescale, Config, Schedule & Plan ──────────────


def test_codec_and_rescale() -> None:
    assert NATIVE_MB_ALGO_VERSION == 2

    # 1. Exact LSB-first byte packing & non-aligned lengths
    bits8 = [True, False, True, False, False, False, False, True]  # 0b10000101 = 0x85
    b64_8 = pack_keep_mask_b64(bits8)
    assert b64_8 == base64.b64encode(bytes([0x85])).decode("ascii")
    assert unpack_keep_mask_b64(b64_8, 8) == bits8

    bits9 = [True, False, False, False, False, False, False, False, True]  # 0x01, 0x01
    b64_9 = pack_keep_mask_b64(bits9)
    assert b64_9 == base64.b64encode(bytes([0x01, 0x01])).decode("ascii")
    assert unpack_keep_mask_b64(b64_9, 9) == bits9

    for n in (1, 7, 8, 9, 13, 63, 64, 65, 127, 128, 129, 513):
        pattern = [(i % 3 == 0) or (i == n - 1) for i in range(n)]
        packed = pack_keep_mask_b64(pattern)
        assert unpack_keep_mask_b64(packed, n) == pattern
        # All-1 full-keep mask roundtrip
        all_ones = [True] * n
        assert unpack_keep_mask_b64(pack_keep_mask_b64(all_ones), n) == all_ones

    # Accepts 0/1 ints, NumPy arrays, and PyTorch bool tensors
    assert pack_keep_mask_b64([1, 0, 1, 0]) == pack_keep_mask_b64(np.array([[True, False], [True, False]]))
    assert pack_keep_mask_b64([1, 0, 1, 0]) == pack_keep_mask_b64(torch.tensor([True, False, True, False]))

    # 2. Strict malformed base64, pad-bit, trailing-bit, all-zero, and bool-as-int refusals
    with pytest.raises(ValueError, match="all-zero"):
        pack_keep_mask_b64([False, False, False, False])
    with pytest.raises(ValueError, match="non-empty"):
        pack_keep_mask_b64([])
    with pytest.raises(ValueError, match="0 or 1"):
        pack_keep_mask_b64([0, 2, 1])
    with pytest.raises(ValueError, match="all-zero"):
        unpack_keep_mask_b64("AA==", 8)
    with pytest.raises(ValueError, match="length"):
        unpack_keep_mask_b64("A" * 50000, 8)  # O(1) oversized length rejection
    with pytest.raises(ValueError, match="base64"):
        unpack_keep_mask_b64("@@==", 8)
    with pytest.raises(ValueError, match="base64"):
        unpack_keep_mask_b64("A=AA", 8)
    with pytest.raises(ValueError, match="length"):
        unpack_keep_mask_b64("AQ=", 8)
    # Non-zero RFC 4648 base64 padding bits ('AB==' decodes to b'\x00' in stdlib, must be rejected!)
    with pytest.raises(ValueError, match="Non-canonical"):
        unpack_keep_mask_b64("AR==", 8)
    # Non-zero trailing unused bit above orig_count=3 (byte 0x09 has bit 3 set)
    bad_tail = base64.b64encode(bytes([0x09])).decode("ascii")
    with pytest.raises(ValueError, match="trailing bits"):
        unpack_keep_mask_b64(bad_tail, 3)
    # Bool-as-int rejections
    with pytest.raises(ValueError, match="integer"):
        unpack_keep_mask_b64("AQ==", True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="integer"):
        pack_keep_mask_b64([True], max_tokens=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="orig_count"):
        unpack_keep_mask_b64("AQ==", 0)
    with pytest.raises(ValueError, match="orig_count"):
        unpack_keep_mask_b64("AQ==", MAX_COND_KEEP_TOKENS + 1)

    # 3. Eq. 8 rescale_thresholds
    tm, tr = rescale_thresholds(480, 640, 5.0, 1.0)
    assert tm == pytest.approx(5.0) and tr == pytest.approx(1.0)
    tm2, tr2 = rescale_thresholds(960, 1280, 5.0, 1.5, residual_short_side=1024)
    assert tm2 == pytest.approx(10.0) and tr2 == pytest.approx(1.5)
    tm3, tr3 = rescale_thresholds(2048, 2048, 5.0, 1.5, residual_short_side=1024)
    assert tr3 == pytest.approx(1.5 * math.sqrt(1024.0 / 2048.0))
    assert tm3 == pytest.approx(5.0 * math.sqrt((2048.0 * 2048.0) / (480.0 * 640.0)))
    for bad_kw in (
        {"height": True, "width": 640, "tau_m0": 5.0, "tau_r0": 1.0},
        {"height": 0, "width": 640, "tau_m0": 5.0, "tau_r0": 1.0},
        {"height": 480, "width": 640, "tau_m0": float("nan"), "tau_r0": 1.0},
        {"height": 480, "width": 640, "tau_m0": -1.0, "tau_r0": 1.0},
        {"height": 480, "width": 640, "tau_m0": 5.0, "tau_r0": float("inf")},
    ):
        with pytest.raises(ValueError):
            rescale_thresholds(**bad_kw)  # type: ignore[arg-type]

    # 4. project_contiguous_ranges
    mask_12 = [True, True, False, True, True, False, True, False, True, True, False, True]
    assert project_contiguous_ranges([[2, 4], [8, 4]], mask_12) == [[2, 2], [5, 3]]
    with pytest.raises(ValueError, match="exceeds"):
        project_contiguous_ranges([[10, 5]], mask_12)

    # 5. ConditionSelectionSchedule
    s_static = ConditionSelectionSchedule(mode="static")
    assert s_static.is_sparse_step(0, 10) is True and s_static.is_sparse_step(9, 10) is True
    assert s_static.to_wire_dict() == {"mode": "static", "dense_tail_steps": 0}

    s_tail = ConditionSelectionSchedule(mode="prefix_sparse_tail_full", dense_tail_steps=2)
    assert s_tail.is_sparse_step(7, 10) is True
    assert s_tail.is_sparse_step(8, 10) is False
    assert s_tail.is_sparse_step(9, 10) is False
    assert s_tail.is_sparse_step(0, 0) is False  # fail-safe full when total_steps <= 0
    assert s_tail.to_wire_dict() == {"mode": "prefix_sparse_tail_full", "dense_tail_steps": 2}

    s_table = ConditionSelectionSchedule(mode="step_mask_table", step_table=(True, True, True, False, False))
    assert s_table.is_sparse_step(2, 5) is True and s_table.is_sparse_step(3, 5) is False
    assert s_table.to_wire_dict() == {"mode": "prefix_sparse_tail_full", "dense_tail_steps": 2}
    s_non_contig = ConditionSelectionSchedule(mode="step_mask_table", step_table=(True, False, True))
    with pytest.raises(ValueError, match="Non-contiguous"):
        s_non_contig.to_wire_dict()
    with pytest.raises(ValueError):
        ConditionSelectionSchedule(mode="static", dense_tail_steps=True)  # type: ignore[arg-type]

    # 6. ConditionSelectConfig & ConditionKeepPlan roundtrip + cond_plan_hash
    cfg = ConditionSelectConfig(
        enabled=True,
        provider="native_mb",
        mode="priority",
        keep_ratio=0.30,
        schedule_mode="prefix_sparse_tail_full",
        dense_tail_steps=2,
        select_vlm_vision=True,
        min_keep_tokens=2,
        image_deadzone=12.0,
        video_intra_deadzone=10.0,
        skip_sad=2.0,
    )
    assert cfg.effective_drop_ratio == pytest.approx(0.70)
    assert cfg.resolved_schedule == ConditionSelectionSchedule(mode="prefix_sparse_tail_full", dense_tail_steps=2)
    assert ConditionSelectConfig.from_dict(cfg.to_dict()) == cfg

    with pytest.raises(ValueError, match="Conflicting target_drop_ratio"):
        ConditionSelectConfig(enabled=True, target_drop_ratio=0.7, keep_ratio=0.5)
    with pytest.raises(ValueError, match="Unknown"):
        ConditionSelectConfig.from_dict({"unknown_field": 1})

    e0 = CondKeepEntry(cond_index=0, orig_grid=(1, 2, 2), keep_mask=[True, False, True, False])
    e1 = CondKeepEntry(cond_index=0, orig_grid=(1, 2, 2), keep_mask=[False, True, False, True])
    p0 = ConditionKeepPlan(
        provider="native_mb",
        entries=(e0,),
        text_orig_len=6,
        text_keep_indices=(0, 1, 4, 5),
        already_compacted=True,
        schedule=s_tail,
    )
    p1 = ConditionKeepPlan(
        provider="native_mb",
        entries=(e1,),
        text_orig_len=6,
        text_keep_indices=(0, 1, 4, 5),
        already_compacted=True,
        schedule=s_tail,
    )
    assert p0.cond_plan_hash != p1.cond_plan_hash
    assert p0.effective_keep_ratio == pytest.approx(0.5)
    assert p0.already_compacted is True
    wire_sr = p0.to_wire_dict(style="step_refs", num_refs=2)
    assert wire_sr["step_ref_keep_masks"][0] == e0.to_step_ref_wire_dict()
    assert wire_sr["step_ref_keep_masks"][1] is None
    assert wire_sr["text_keep_plan"]["already_compacted"] is True
    assert wire_sr["cond_select_schedule"] == {"mode": "prefix_sparse_tail_full", "dense_tail_steps": 2}
    validate_session_options(wire_sr)

    # style='av_conds' requires av_conds sequence and emits strictly valid session options (no illegal keys)
    with pytest.raises(ValueError, match="av_conds"):
        p0.to_wire_dict(style="av_conds")
    wire_av = p0.to_wire_dict(
        style="av_conds",
        av_conds=[{"kind": "image", "latent_ptr": 0x1000, "dims": [1, 24, 1, 4, 4], "dtype": QF_DTYPE_BF16}],
    )
    assert "av_conds" in wire_av
    assert wire_av["av_conds"][0]["keep_mask_b64"] == e0.keep_mask_b64
    assert wire_av["text_keep_plan"]["already_compacted"] is True
    assert wire_av["cond_select_schedule"] == {"mode": "prefix_sparse_tail_full", "dense_tail_steps": 2}
    validate_session_options(wire_av)
    with pytest.raises(ValueError, match="audio"):
        p0.apply_to_av_conds([{"kind": "audio"}])


# ── P02: NativeMacroblockProvider & CustomMaskProvider ──────────────────────


def test_providers() -> None:
    mb_provider = NativeMacroblockProvider()
    assert isinstance(mb_provider, ConditionMaskProvider)

    # 1. Solid color image -> deterministic min_keep_tokens fallback
    solid = np.full((128, 128, 3), 128.0, dtype=np.float32)
    cfg_t = ConditionSelectConfig(enabled=True, mode="threshold", min_keep_tokens=1)
    ent_solid = mb_provider.compute_entry(solid, cond_index=0, orig_grid=(1, 4, 4), config=cfg_t)
    assert ent_solid.kept_tokens == 1
    assert ent_solid.kept_indices == (0,)

    cfg_min3 = ConditionSelectConfig(enabled=True, mode="threshold", min_keep_tokens=3)
    ent_solid3 = mb_provider.compute_entry(solid, cond_index=0, orig_grid=(1, 4, 4), config=cfg_min3)
    assert ent_solid3.kept_tokens == 3
    assert ent_solid3.kept_indices == (0, 1, 2)

    # 2. High-texture foreground on flat/noisy background -> foreground kept, background dropped
    fg_img = _make_textured_quadrant_image(128, 128, noise_amp=0.8)
    ent_fg = mb_provider.compute_entry(fg_img, cond_index=0, orig_grid=(1, 4, 4), config=cfg_t)
    mask_2d = np.array(ent_fg.keep_mask, dtype=bool).reshape(4, 4)
    assert mask_2d[:2, :2].all(), "High-texture foreground quadrant must be 100% retained"
    assert not mask_2d[2:, 2:].any(), "Low-noise flat background quadrant must be dropped"

    # 3. Static video SKIP >= 95% drop (even with faint noise below skip_sad)
    static_vid = _make_static_video(num_frames=25, h=128, w=128, noise_amp=1.2)
    ent_static = mb_provider.compute_entry(
        static_vid,
        cond_index=0,
        orig_grid=(7, 4, 4),
        config=cfg_t,
        is_video=True,
    )
    drop_ratio = 1.0 - ent_static.keep_ratio
    assert drop_ratio >= 0.95, f"Expected static video drop >= 0.95, got {drop_ratio:.3f}"

    # 4. Translating object tracking in video (coarse + diamond motion estimation)
    moving_vid = _make_translating_video(num_frames=5, h=128, w=128)
    cfg_track = ConditionSelectConfig(enabled=True, mode="threshold", tau_m=1.5, tau_r=1.0)
    ent_move = mb_provider.compute_entry(
        moving_vid,
        cond_index=0,
        orig_grid=(2, 4, 4),
        config=cfg_track,
        is_video=True,
    )
    move_grid = np.array(ent_move.keep_mask, dtype=bool).reshape(2, 4, 4)
    # Moving patch moves through rows y=48..80 (tokens row 1..2) across frames 1..4
    assert move_grid[1, 1:3, :].any(), "Translating foreground must be tracked in P-frame group"
    assert not move_grid[1, 0, :].any(), "Static top row must be dropped in P-frame group"
    assert not move_grid[1, 3, :].any(), "Static bottom row must be dropped in P-frame group"

    # 5. Priority & Hybrid modes + deterministic tie-break + VLM 0.25x rule
    cfg_prio = ConditionSelectConfig(
        enabled=True, mode="priority", target_drop_ratio=0.75, select_vlm_vision=True
    )
    e_p1 = mb_provider.compute_entry(fg_img, cond_index=0, orig_grid=(1, 4, 4), config=cfg_prio)
    e_p2 = mb_provider.compute_entry(fg_img, cond_index=0, orig_grid=(1, 4, 4), config=cfg_prio)
    assert e_p1.keep_mask == e_p2.keep_mask
    assert e_p1.kept_tokens == 4  # (1 - 0.75) * 16 = 4
    assert e_p1.vlm_keep_mask is not None
    assert sum(e_p1.vlm_keep_mask) >= e_p1.kept_tokens

    cfg_hyb = ConditionSelectConfig(enabled=True, mode="hybrid", target_drop_ratio=0.50)
    e_hyb = mb_provider.compute_entry(solid, cond_index=0, orig_grid=(1, 4, 4), config=cfg_hyb)
    # Threshold drops more aggressively on solid image (1 kept <= 8 kept in priority) -> hybrid picks threshold
    assert e_hyb.kept_tokens == 1

    # 6. Boundary resolutions (16x16 1x1 token, non-16-divisible 50x70, PyTorch BF16 [-1,1] tensor)
    tiny_16 = torch.randn(1, 3, 16, 16, dtype=torch.bfloat16).clamp(-1.0, 1.0)
    ent_16 = mb_provider.compute_entry(tiny_16, cond_index=0, orig_grid=(1, 1, 1), config=cfg_t)
    assert ent_16.keep_mask == (True,)

    odd_hw = np.random.default_rng(1).integers(0, 255, size=(50, 70, 3), dtype=np.uint8)
    ent_odd = mb_provider.compute_entry(odd_hw, cond_index=0, orig_grid=(1, 2, 3), config=cfg_t)
    assert len(ent_odd.keep_mask) == 6 and ent_odd.kept_tokens >= 1

    # Negative inputs for NativeMacroblockProvider
    nan_img = np.full((64, 64, 3), np.nan, dtype=np.float32)
    with pytest.raises(ValueError, match="NaN|Inf"):
        mb_provider.compute_entry(nan_img, cond_index=0, orig_grid=(1, 2, 2), config=cfg_t)
    with pytest.raises(ValueError, match="bool"):
        mb_provider.compute_entry(np.ones((64, 64, 3), dtype=bool), cond_index=0, orig_grid=(1, 2, 2), config=cfg_t)

    # 7. CustomMaskProvider positive & negative paths
    cm_provider = CustomMaskProvider()
    cfg_cm = ConditionSelectConfig(enabled=True, provider="custom_mask", mode="threshold")
    b64_4 = pack_keep_mask_b64([True, False, True, False])
    assert cm_provider.compute_entry(b64_4, cond_index=0, orig_grid=(1, 2, 2), config=cfg_cm).keep_mask == (
        True,
        False,
        True,
        False,
    )
    assert cm_provider.compute_entry(
        np.array([[1, 0], [0, 1]], dtype=np.int32), cond_index=0, orig_grid=(1, 2, 2), config=cfg_cm
    ).keep_mask == (True, False, False, True)
    cfg_cm_prio = ConditionSelectConfig(
        enabled=True,
        provider="custom_mask",
        mode="priority",
        target_drop_ratio=0.5,
        custom_masks={0: np.array([0.1, 0.9, 0.2, 0.8], dtype=np.float32)},
    )
    ent_cm_prio = cm_provider.compute_entry(None, cond_index=0, orig_grid=(1, 2, 2), config=cfg_cm_prio)
    assert ent_cm_prio.kept_indices == (1, 3)

    # Reject wrong shape, all-zero, non-finite float, bad int
    with pytest.raises(ValueError, match="shape"):
        cm_provider.compute_entry([True, False, True], cond_index=0, orig_grid=(1, 2, 2), config=cfg_cm)
    with pytest.raises(ValueError, match="all-zero"):
        cm_provider.compute_entry([False, False, False, False], cond_index=0, orig_grid=(1, 2, 2), config=cfg_cm)
    with pytest.raises(ValueError, match="NaN|Inf"):
        cm_provider.compute_entry(
            np.array([1.0, float("inf"), 0.0, 0.5], dtype=np.float32),
            cond_index=0,
            orig_grid=(1, 2, 2),
            config=cfg_cm_prio,
        )
    with pytest.raises(ValueError, match="0 or 1"):
        cm_provider.compute_entry(np.array([0, 2, 1, 0], dtype=np.int32), cond_index=0, orig_grid=(1, 2, 2), config=cfg_cm)


# ── P03: handle.py Allowlist, Version Gate < (0,0,26), LoRA Scope & Overrides ─


def test_handle_and_lora(tmp_path: Path, fake_qf_lib: FakeQFLib) -> None:
    assert len(SESSION_OPTIONS_ALLOWLIST) == 48
    assert T16_COND_SELECT_SESSION_KEYS == frozenset(
        {"text_keep_plan", "step_ref_keep_masks", "cond_select_schedule"}
    )
    assert MIN_ENGINE_VERSION_FOR_COND_SELECT == (0, 0, 26)
    assert VALID_LORA_SCOPES == ("auto", "all", "ref_only", "ref_visual_only", "ref_audio_only")

    valid_b64_4 = pack_keep_mask_b64([True, False, True, False])
    valid_opts = {
        "text_keep_plan": {"orig_len": 4, "keep_mask_b64": valid_b64_4, "already_compacted": True},
        "step_ref_keep_masks": [{"orig_tokens": 4, "keep_mask_b64": valid_b64_4}, None],
        "cond_select_schedule": {"mode": "prefix_sparse_tail_full", "dense_tail_steps": 2},
        "av_conds": [{"kind": "image", "keep_mask_b64": valid_b64_4}],
    }
    assert validate_session_options(valid_opts) is not None

    # Strict schema & bool-as-int rejections in validate_session_options
    bad_options_cases: list[dict[str, Any]] = [
        {"text_keep_plan": {"orig_len": True, "keep_mask_b64": "AQ=="}},
        {"text_keep_plan": {"orig_len": 4, "keep_mask_b64": valid_b64_4, "extra": 1}},
        {"text_keep_plan": {"orig_len": 4, "keep_mask_b64": valid_b64_4, "already_compacted": "yes"}},
        {"text_keep_plan": {"orig_len": MAX_TEXT_KEEP_TOKENS + 1, "keep_mask_b64": valid_b64_4}},
        {"step_ref_keep_masks": []},
        {"step_ref_keep_masks": [{"orig_tokens": True, "keep_mask_b64": "AQ=="}]},
        {"step_ref_keep_masks": [{"orig_tokens": MAX_STEP_REF_MASK_TOKENS + 1, "keep_mask_b64": valid_b64_4}]},
        {"step_ref_keep_masks": [{"orig_tokens": 4, "keep_mask_b64": valid_b64_4, "extra": 1}]},
        {"step_ref_keep_masks": [None] * 17},
        {"cond_select_schedule": {"mode": "invalid"}},
        {"cond_select_schedule": {"mode": "static", "dense_tail_steps": True}},
        {"cond_select_schedule": {"mode": "static", "dense_tail_steps": 1025}},
        {"cond_select_schedule": {"mode": "static", "extra": 0}},
        {"av_conds": [{"kind": "audio", "keep_mask_b64": valid_b64_4}]},
    ]
    for bad in bad_options_cases:
        with pytest.raises(InvalidArgError):
            validate_session_options(bad)

    # _normalize_lora_payload scope validation & backward compat
    assert _normalize_lora_payload([("a.st", 0.5)]) == [{"path": "a.st", "scale": 0.5}]
    assert _normalize_lora_payload([("a.st", 0.5, "auto")]) == [{"path": "a.st", "scale": 0.5}]
    assert _normalize_lora_payload([("a.st", 0.5, "ref_visual_only")]) == [
        {"path": "a.st", "scale": 0.5, "scope": "ref_visual_only"}
    ]
    for bad_scope in ("unknown", True, 1, None):
        with pytest.raises(InvalidArgError):
            _normalize_lora_payload([{"path": "a.st", "scale": 1.0, "scope": bad_scope}])

    # Version gating < (0, 0, 26) vs >= (0, 0, 26)
    fake_qf_lib._qf_engine_version = (0, 0, 25)
    h = QFEngineHandle.create(fake_qf_lib, weights_path="model.safetensors", create_cfg={"model_arch": "minimax_h3"})
    try:
        # Backward compat: disabled / default calls pass on 0.0.25
        h.set_loras([("a.safetensors", 1.0)])
        h.session_begin(64, 64, 4, (1, 16, 5120), QF_DTYPE_BF16, {"attention_backend": "auto"})
        h.session_end()

        # Explicit non-auto LoRA scope rejected fail-closed on 0.0.25
        for sc in ("ref_visual_only", "ref_only", "all"):
            with pytest.raises(UnsupportedError, match="0.0.26"):
                h.set_loras([("a.safetensors", 1.0, sc)])

        # Any condition selection session key rejected fail-closed on 0.0.25
        for cp_opts in (
            {"text_keep_plan": {"orig_len": 4, "keep_mask_b64": valid_b64_4}},
            {"step_ref_keep_masks": [{"orig_tokens": 4, "keep_mask_b64": valid_b64_4}]},
            {"cond_select_schedule": {"mode": "static", "dense_tail_steps": 0}},
            {"av_conds": [{"kind": "image", "keep_mask_b64": valid_b64_4}]},
        ):
            with pytest.raises(UnsupportedError, match="0.0.26"):
                h.session_begin(64, 64, 4, (1, 16, 5120), QF_DTYPE_BF16, cp_opts)

        # Upgrading to 0.0.26 enables all condition selection options and explicit scopes
        fake_qf_lib._qf_engine_version = (0, 0, 26)
        h.set_loras([("a.safetensors", 0.8, "all"), ("b.safetensors", 1.0, "ref_visual_only")])
        assert fake_qf_lib.loras_history[-1] == [
            {"path": "a.safetensors", "scale": 0.8, "scope": "all"},
            {"path": "b.safetensors", "scale": 1.0, "scope": "ref_visual_only"},
        ]
        h.session_begin(
            64,
            64,
            4,
            (1, 16, 5120),
            QF_DTYPE_BF16,
            {
                "text_keep_plan": {"orig_len": 4, "keep_mask_b64": valid_b64_4},
                "cond_select_schedule": {"mode": "prefix_sparse_tail_full", "dense_tail_steps": 1},
            },
        )
        h.session_end()
    finally:
        h.destroy()

    # LoRAManager: gazer=='codec' auto-detection, mixed stack, scope-only rebind, strict lora_alpha
    flex_lora = _make_lora_file(tmp_path / "flex.safetensors", metadata={"lora_alpha": "64"})
    codec_lora = _make_lora_file(
        tmp_path / "codec_ref.safetensors",
        metadata={"gazer": "codec", "lora_alpha": "128"},
        codec_ref_layout=True,
    )
    info = inspect_lora_metadata(codec_lora)
    assert info["scope"] == "ref_visual_only"
    assert info["lora_alpha"] == pytest.approx(128.0)
    assert info["is_codec_ref"] is True
    assert detect_lora_metadata_scope({"qf_lora_token_scope": "ref_only", "gazer": "codec"}) == "ref_only"

    for bad_alpha in ("16.0xyz", "", "inf", "nan", "-8", "0", "1e50"):
        with pytest.raises(ValueError, match="lora_alpha"):
            parse_metadata_lora_alpha({"lora_alpha": bad_alpha})
    bad_alpha_file = _make_lora_file(tmp_path / "bad_alpha.safetensors", metadata={"lora_alpha": "16.0xyz"})

    fake_qf_lib._qf_engine_version = (0, 0, 26)
    h2 = QFEngineHandle.create(fake_qf_lib, weights_path="model.safetensors", create_cfg={"model_arch": "minimax_h3"})
    try:
        mgr = LoRAManager(h2, cache_dir=tmp_path / "lora_cache")
        before_calls = len(fake_qf_lib.loras_history)
        mgr.set_loras([LoRAEntry(str(flex_lora), 0.8), LoRAEntry(str(codec_lora), 1.0)])
        assert len(fake_qf_lib.loras_history) == before_calls + 1
        sent = fake_qf_lib.loras_history[-1]
        assert len(sent) == 2
        assert "scope" not in sent[0]
        assert sent[1]["scope"] == "ref_visual_only"
        assert mgr.resolved_lora_scopes == ("all", "ref_visual_only")

        # Identical stack -> O(1) no-op
        mgr.set_loras([LoRAEntry(str(flex_lora), 0.8), LoRAEntry(str(codec_lora), 1.0)])
        assert len(fake_qf_lib.loras_history) == before_calls + 1

        # Scope-only change triggers rebind
        mgr.set_loras([LoRAEntry(str(flex_lora), 0.8), LoRAEntry(str(codec_lora), 1.0, "all")])
        assert len(fake_qf_lib.loras_history) == before_calls + 2
        assert fake_qf_lib.loras_history[-1][1]["scope"] == "all"

        # Malformed lora_alpha rejected fail-closed
        with pytest.raises(ValueError, match="lora_alpha"):
            mgr.set_loras([LoRAEntry(str(bad_alpha_file), 1.0)])

        # Metadata priority: qf_lora_token_scope overrides gazer=='codec' when entry.scope=='auto'
        override_meta_lora = _make_lora_file(
            tmp_path / "meta_override.safetensors",
            metadata={"qf_lora_token_scope": "ref_only", "gazer": "codec", "lora_alpha": "64"},
            codec_ref_layout=True,
        )
        mgr.set_loras([LoRAEntry(str(override_meta_lora), 1.0)])
        assert fake_qf_lib.loras_history[-1][0]["scope"] == "ref_only"
        assert mgr.resolved_lora_scopes == ("ref_only",)

        # File with ONLY qf_lora_token_scope='ref_visual_only' (no gazer=='codec') emits scope on wire
        scope_only_lora = _make_lora_file(
            tmp_path / "scope_only.safetensors",
            metadata={"qf_lora_token_scope": "ref_visual_only"},
        )
        mgr.set_loras([LoRAEntry(str(scope_only_lora), 1.0)])
        assert fake_qf_lib.loras_history[-1][0]["scope"] == "ref_visual_only"
        assert mgr.resolved_lora_scopes == ("ref_visual_only",)
    finally:
        h2.destroy()

    # Security version gate: qf_lora_token_scope-only file MUST fail-closed on engine < (0, 0, 26)
    fake_qf_lib._qf_engine_version = (0, 0, 25)
    h_old = QFEngineHandle.create(fake_qf_lib, weights_path="model.safetensors", create_cfg={"model_arch": "minimax_h3"})
    try:
        mgr_old = LoRAManager(h_old, cache_dir=tmp_path / "lora_cache_old")
        # Plain LoRA (scope='auto', metadata scope='all') stays 0.0.25-compatible
        mgr_old.set_loras([LoRAEntry(str(flex_lora), 1.0)])
        assert "scope" not in fake_qf_lib.loras_history[-1][0]
        # Scoped LoRA metadata without gazer=='codec' must NOT bypass the 0.0.26 version gate
        with pytest.raises(UnsupportedError, match="0.0.26"):
            mgr_old.set_loras([LoRAEntry(str(scope_only_lora), 1.0)])
    finally:
        h_old.destroy()
    fake_qf_lib._qf_engine_version = (0, 0, 26)

    # LoRAEntry 3-tuple normalization & RuntimeOverrides roundtrip
    entries = normalize_lora_entries([("a.st", 0.5), ("b.st", 1.0, "ref_visual_only"), {"name": "c", "scope": "all"}])
    assert entries == [
        LoRAEntry("a.st", 0.5, "auto"),
        LoRAEntry("b.st", 1.0, "ref_visual_only"),
        LoRAEntry("c", 1.0, "all"),
    ]
    ov = RuntimeOverrides.from_dict(
        {
            "condition_select": {
                "enabled": True,
                "mode": "priority",
                "target_drop_ratio": 0.7,
                "schedule_mode": "prefix_sparse_tail_full",
                "dense_tail_steps": 2,
            },
            "loras": [("flex.st", 0.8), ("codec.st", 1.0, "ref_visual_only")],
        }
    )
    assert isinstance(ov.condition_select, ConditionSelectConfig)
    assert ov.condition_select.enabled is True
    assert RuntimeOverrides.from_dict(ov.to_dict()) == ov
    assert RuntimeOverrides().condition_select is UNSET


# ── P04: 4 Models, Unsupported Models, Parallel Overlap & VAE Corner Seam ───


def test_models_and_parallel(tmp_path: Path, fake_qf_lib: FakeQFLib) -> None:
    fake_qf_lib._qf_engine_version = (0, 0, 26)
    fg_img = _make_textured_quadrant_image(128, 128, noise_amp=0.5)
    codec_lora = _make_lora_file(
        tmp_path / "codec_ref.safetensors",
        metadata={"gazer": "codec", "lora_alpha": "128"},
        codec_ref_layout=True,
    )

    # ── (1) MiniMax-H3 (Ref2VA/FL2VA + ref_audio isolation + enabled=False 0-diff) ──
    h3_cfg = {
        "in_channels": 24,
        "audio_in_channels": 16,
        "audio_channels": 2,
        "patch_size": [1, 2, 2],
        "text_dim": 64,
        "spatial_compression": 16,
        "temporal_compression": 4,
        "default_fps": 16.0,
        "default_video_sigma_shift": 3.0,
        "default_audio_sigma_shift": 2.0,
        "frame_grid": {"base_frames": 5, "frame_stride": 17, "base_latent_t": 2, "latent_t_stride": 5},
    }
    h3_handle = QFEngineHandle.create(fake_qf_lib, weights_path="h3.st", create_cfg={"model_arch": "minimax_h3"})
    h3 = QuantFuncMiniMaxH3Transformer3DModel(handle=h3_handle, config=h3_cfg, lib=fake_qf_lib)
    try:
        ref_img_lat = torch.randn(1, 24, 1, 8, 8)
        ref_aud_lat = torch.randn(1, 16, 2, 4)
        ref_va_lat = torch.randn(1, 24, 2, 8, 8)
        vid_lat = torch.randn(1, 24, 2, 8, 8)
        aud_lat = torch.randn(1, 16, 2, 4)
        txt = torch.randn(1, 8, 64)

        # Baseline (condition selection disabled) -> zero selection keys in options_json
        h3.set_av_conditions(
            refs=[
                {"kind": "image", "latent": ref_img_lat},
                {"kind": "audio", "audio_latent": ref_aud_lat},
            ]
        )
        h3(vid_lat, audio_hidden_states=aud_lat, encoder_hidden_states=txt, timestep=0.5)
        base_opts = fake_qf_lib.sessions[-1]["options"]
        assert "cond_select_schedule" not in base_opts
        assert "text_keep_plan" not in base_opts
        assert all("keep_mask_b64" not in c for c in base_opts["av_conds"])
        h3.reset_request_state()

        # Audio ref selection must be rejected fail-closed
        with pytest.raises(ValueError, match="audio"):
            h3.set_av_conditions(
                refs=[{"kind": "audio", "audio_latent": ref_aud_lat, "keep_mask_b64": pack_keep_mask_b64([True] * 4)}]
            )

        # Enabled condition selection + mixed image, video_audio, and audio refs
        h3.set_condition_select(
            ConditionSelectConfig(
                enabled=True,
                mode="threshold",
                schedule_mode="prefix_sparse_tail_full",
                dense_tail_steps=1,
            )
        )
        h3.load_lora(codec_lora, scale=1.0, scope="auto")
        assert fake_qf_lib.loras_history[-1][0]["scope"] == "ref_visual_only"

        h3.set_av_conditions(
            refs=[
                {"kind": "image", "latent": ref_img_lat, "pixels": fg_img},
                {"kind": "video_audio", "latent": ref_va_lat, "audio_latent": ref_aud_lat, "pixels": _make_translating_video(5, 128, 128)},
                {"kind": "audio", "audio_latent": ref_aud_lat},
            ]
        )
        h3(vid_lat, audio_hidden_states=aud_lat, encoder_hidden_states=txt, timestep=0.5)
        selected_opts = fake_qf_lib.sessions[-1]["options"]
        assert selected_opts["cond_select_schedule"] == {"mode": "prefix_sparse_tail_full", "dense_tail_steps": 1}
        av_wire = selected_opts["av_conds"]
        assert "keep_mask_b64" in av_wire[0] and av_wire[0]["kind"] == "image"
        assert "keep_mask_b64" in av_wire[1] and av_wire[1]["kind"] == "video_audio"
        assert "audio_latent_ptr" in av_wire[1]
        assert av_wire[2]["kind"] == "audio" and "keep_mask_b64" not in av_wire[2]
    finally:
        h3.close()

    # ── (2) MiniMax-H3-Image (set_image_conditions + VLM vision 0.25x rule + RuntimeOverrides) ──
    h3img_cfg = {
        "in_channels": 24,
        "text_dim": 64,
        "patch_size": [1, 2, 2],
        "spatial_compression": 16,
        "pdd_steps": 6,
        "pdd_sigmas": _H3_PDD_SIGMAS,
    }
    h3img_handle = QFEngineHandle.create(
        fake_qf_lib, weights_path="h3img.st", create_cfg={"model_arch": "minimax_h3_image"}
    )
    h3img = QuantFuncMiniMaxH3ImageTransformer2DModel(handle=h3img_handle, config=h3img_cfg, lib=fake_qf_lib)
    try:
        img_lat = torch.randn(1, 24, 1, 8, 8)
        ref1 = torch.randn(1, 24, 1, 8, 8)
        ref2 = torch.randn(1, 24, 1, 8, 8)
        txt = torch.randn(1, 20, 64)
        # 2 text + 8 vision + 2 text + 8 vision tokens (0 marks vision rows)
        tags = [1, 1] + [0] * 8 + [1, 1] + [0] * 8

        # Disabled -> zero selection keys
        h3img.set_image_conditions(refs=[{"kind": "image", "latent": ref1}], text_token_tags=tags)
        h3img(img_lat, encoder_hidden_states=txt, timestep=0.5, sample_sigmas=_H3_PDD_SIGMAS)
        base_img_opts = fake_qf_lib.sessions[-1]["options"]
        assert "text_keep_plan" not in base_img_opts
        assert "cond_select_schedule" not in base_img_opts
        assert "keep_mask_b64" not in base_img_opts["av_conds"][0]
        h3img.reset_request_state()

        # Enabled via apply_runtime_overrides + select_vlm_vision=True (0.25x rule)
        pipe_stub = SimpleNamespace(transformer=h3img)
        saved = apply_runtime_overrides(
            pipe_stub,
            RuntimeOverrides(
                condition_select=ConditionSelectConfig(
                    enabled=True,
                    mode="threshold",
                    select_vlm_vision=True,
                    vlm_image_tau_scale=0.25,
                )
            ),
        )
        assert h3img.condition_select is not None and h3img.condition_select.enabled is True
        h3img.load_lora(codec_lora, scale=1.0, scope="auto")
        assert fake_qf_lib.loras_history[-1][0]["scope"] == "ref_visual_only"

        h3img.set_image_conditions(
            refs=[
                {"kind": "image", "latent": ref1, "pixels": fg_img},
                {"kind": "image", "latent": ref2, "pixels": np.full((128, 128, 3), 120.0, dtype=np.float32)},
            ],
            text_token_tags=tags,
        )
        h3img(img_lat, encoder_hidden_states=txt, timestep=0.5, sample_sigmas=_H3_PDD_SIGMAS)
        p_img_opts = fake_qf_lib.sessions[-1]["options"]
        assert len(p_img_opts["av_conds"]) == 2
        assert "keep_mask_b64" in p_img_opts["av_conds"][0]
        assert "keep_mask_b64" in p_img_opts["av_conds"][1]
        assert "text_keep_plan" in p_img_opts
        tkp_bits = unpack_keep_mask_b64(p_img_opts["text_keep_plan"]["keep_mask_b64"], 20)
        # All non-vision text tokens (indices 0,1,10,11) strictly preserved
        assert tkp_bits[0] and tkp_bits[1] and tkp_bits[10] and tkp_bits[11]
        assert sum(tkp_bits) < 20  # solid second ref compacted VLM vision tokens
        restore_runtime_overrides(saved)
        assert h3img.condition_select is None
    finally:
        h3img.close()

    # ── (3) Qwen-Image-2.1 (multi-ref + batch=2 CFG + prefix_sparse_tail_full) ──
    qi_cfg = {"in_channels": 16, "context_in_dim": 64, "spatial_compression": 16}
    qi_handle = QFEngineHandle.create(fake_qf_lib, weights_path="qi21.st", create_cfg={"model_arch": "qwenimage21"})
    qi = QuantFuncQwenImage21Transformer2DModel(handle=qi_handle, config=qi_cfg, lib=fake_qf_lib)
    try:
        qi.set_condition_select(
            ConditionSelectConfig(
                enabled=True,
                mode="priority",
                target_drop_ratio=0.5,
                schedule_mode="prefix_sparse_tail_full",
                dense_tail_steps=2,
            )
        )
        x_b2 = torch.randn(2, 16, 4, 4)
        ctx_b2 = torch.randn(2, 10, 64)
        ref_a = torch.randn(2, 16, 4, 4)
        ref_b = torch.randn(1, 16, 4, 4)
        with pytest.warns(UserWarning, match="Exact Prefix Cache"):
            qi(
                x_b2,
                encoder_hidden_states=ctx_b2,
                timestep=0.5,
                ref_latents=[ref_a, ref_b],
                ref_pixels=[fg_img, None],
            )
        qi_opts = fake_qf_lib.sessions[-1]["options"]
        # Track 3 v2.2: Qwen-Image-2.1 locks cond_select_schedule=None to preserve Exact Prefix Cache
        assert "cond_select_schedule" not in qi_opts
        assert len(qi_opts["step_ref_keep_masks"]) == 2
        assert qi_opts["step_ref_keep_masks"][0]["orig_tokens"] == 16
        assert qi_opts["step_ref_keep_masks"][1] is None

        # Fail-closed when refs omitted but explicit masks provided
        with pytest.raises(ValueError, match="step_ref_keep_masks"):
            qi(
                x_b2,
                encoder_hidden_states=ctx_b2,
                timestep=0.5,
                ref_keep_masks=[[True] * 16],
            )
    finally:
        qi.close()

    # ── (4) MOSS-Image (Isolated KV & Inline + prefix_sparse_tail_full) ──
    moss_cfg = {"latent_channels": 128, "in_channels": 128, "text_dim": 64, "spatial_compression": 16}
    moss_handle = QFEngineHandle.create(fake_qf_lib, weights_path="moss.st", create_cfg={"model_arch": "moss_image"})
    moss = QuantFuncMOSSImageTransformer2DModel(handle=moss_handle, config=moss_cfg, lib=fake_qf_lib)
    try:
        moss.set_condition_select(
            ConditionSelectConfig(
                enabled=True,
                mode="priority",
                target_drop_ratio=0.5,
                schedule_mode="prefix_sparse_tail_full",
                dense_tail_steps=2,
            )
        )
        x_m = torch.randn(1, 128, 4, 4)
        ctx_m = torch.randn(1, 8, 64)
        r_m = torch.randn(1, 128, 4, 4)
        for method in ("index_timestep_zero_isolated", "index_timestep_zero"):
            moss.reset_request_state()
            moss(
                x_m,
                encoder_hidden_states=ctx_m,
                timestep=0.5,
                ref_latents=[r_m],
                ref_latents_method=method,
                ref_pixels=[fg_img],
            )
            m_opts = fake_qf_lib.sessions[-1]["options"]
            assert m_opts["ref_latents_method"] == method
            assert m_opts["cond_select_schedule"] == {"mode": "prefix_sparse_tail_full", "dense_tail_steps": 2}
            assert m_opts["step_ref_keep_masks"][0]["orig_tokens"] == 16
    finally:
        moss.close()

    # ── (5) Unsupported models (Krea-2 & LTX-2.5) fail-closed ──
    krea_cfg = {
        "in_channels": 64,
        "patch_size": 2,
        "num_text_layers": 2,
        "text_hidden_dim": 32,
        "spatial_compression": 8,
    }
    krea_h = QFEngineHandle.create(fake_qf_lib, weights_path="krea2.st", create_cfg={"model_arch": "krea2"})
    krea = QuantFuncKrea2Transformer2DModel(handle=krea_h, config=krea_cfg, lib=fake_qf_lib)
    try:
        with pytest.raises(UnsupportedError):
            krea.set_condition_select(ConditionSelectConfig(enabled=True))
        with pytest.raises(UnsupportedError):
            krea.set_condition_keep_plan(ConditionKeepPlan())
        # Disabled config is harmless no-op
        krea.set_condition_select(ConditionSelectConfig(enabled=False))
        with pytest.raises(ValueError, match="condition_keep_plan"):
            krea(
                torch.randn(1, 64, 4, 4),
                encoder_hidden_states=torch.randn(1, 8, 64),
                timestep=0.5,
                condition_keep_plan=ConditionKeepPlan(),
            )
    finally:
        krea.close()

    ltx_cfg = {
        "in_channels": 128,
        "audio_in_channels": 128,
        "audio_latent_channels": 8,
        "audio_mel_bins": 16,
        "cross_attention_dim": 64,
        "audio_cross_attention_dim": 64,
        "spatial_compression": 32,
        "temporal_compression": 8,
        "default_fps": 24.0,
    }
    ltx_h = QFEngineHandle.create(fake_qf_lib, weights_path="ltx25.st", create_cfg={"model_arch": "ltx25"})
    ltx = QuantFuncLTX25Transformer3DModel(handle=ltx_h, config=ltx_cfg, lib=fake_qf_lib)
    try:
        # LTX-2.5 v0.0.30 supports condition selection & keep plans, while still refusing text_keep_plan
        assert ltx.set_condition_select(ConditionSelectConfig(enabled=True)) is not None
        ltx.set_condition_keep_plan(ConditionKeepPlan())
        with pytest.raises(ValueError, match="text_keep_plan"):
            ltx(
                torch.randn(1, 128, 1, 4, 4),
                encoder_hidden_states=torch.randn(1, 8, 64),
                timestep=0.5,
                text_keep_plan={"orig_len": 4, "keep_mask_b64": pack_keep_mask_b64([True] * 4)},
            )
    finally:
        ltx.close()

    # ── (6) ThreadPoolExecutor parallel overlap with VAE encode ──
    class _SlowMaskProvider:
        name = "native_mb"

        def compute_entry(
            self,
            pixels: Any,
            *,
            cond_index: int,
            orig_grid: tuple[int, int, int],
            config: ConditionSelectConfig,
            is_video: bool = False,
            temporal_grid: tuple[int, int | None] | None = None,
        ) -> CondKeepEntry:
            _ = (pixels, config, is_video, temporal_grid)
            time.sleep(0.08)
            n = orig_grid[0] * orig_grid[1] * orig_grid[2]
            mask = [i % 2 == 0 for i in range(n)]
            return CondKeepEntry(cond_index=cond_index, orig_grid=orig_grid, keep_mask=mask, vlm_keep_mask=mask)

        def compute_plan(self, items: Any, *, config: ConditionSelectConfig) -> ConditionKeepPlan:
            return compute_condition_masks_parallel(items, config=config, provider=self)

    def _slow_vae_encode() -> torch.Tensor:
        time.sleep(0.08)
        return torch.zeros(1, 24, 1, 8, 8)

    items = [
        {
            "kind": "image",
            "pixels": fg_img,
            "width": 128,
            "height": 128,
            "encode_fn": _slow_vae_encode,
        }
    ]
    t0 = time.monotonic()
    conds_par, plan_par = encode_h3_conditions_with_select(
        None,
        items,
        config=ConditionSelectConfig(enabled=True, max_workers=2, select_vlm_vision=True),
        provider=_SlowMaskProvider(),
    )
    elapsed = time.monotonic() - t0
    assert plan_par is not None and "keep_mask_b64" in conds_par[0]
    assert elapsed < 0.145, f"Expected CPU/VAE overlap wall time < t_vae+t_mb (0.16s), got {elapsed:.3f}s"

    tkp_from_plan = build_h3_vlm_text_keep_plan([1, 0, 0, 0, 0, 1], plan_par)
    assert tkp_from_plan is not None and tkp_from_plan["orig_len"] == 6

    # Disabled config invokes zero selection
    conds_off, plan_off = encode_h3_conditions_with_select(
        None,
        [{"kind": "image", "pixels": fg_img, "width": 128, "height": 128, "encode_fn": lambda: torch.zeros(1, 24, 1, 8, 8)}],
        config=ConditionSelectConfig(enabled=False),
    )
    assert plan_off is None and "keep_mask_b64" not in conds_off[0]


def test_vae_tiled_encode_separable_corner_seam_regression() -> None:
    """Verify _tiled_encode uses separable _stitch_2d_tiles with zero corner discontinuity."""
    # Bypass __init__ weights to isolate _tiled_encode's 2D overlap stitching math deterministically.
    vae = QuantFuncMiniMaxH3VideoVAE.__new__(QuantFuncMiniMaxH3VideoVAE)
    vae.vae_ratio = 16
    vae.tile_size = 64  # 4 latent cells per tile
    vae.tile_overlap_min = 32  # 2 latent cells overlap

    # 96x96 px -> 6x6 latent canvas split into 2x2 tiles of 4x4 with 2x2 corner overlap at [2:4, 2:4].
    # Assign distinct constants A=10, B=0, C=0, D=0 to the 4 tiles so the exact separable bilinear
    # weight w_y * w_x * A is directly measurable in the corner overlap (buggy code had 0.0 for A!).
    tile_constants = [10.0, 0.0, 0.0, 0.0]
    call_idx = 0

    def _fake_encode_moments(tile_x: torch.Tensor) -> torch.Tensor:
        nonlocal call_idx
        val = tile_constants[call_idx]
        call_idx += 1
        lh = tile_x.shape[-2] // vae.vae_ratio
        lw = tile_x.shape[-1] // vae.vae_ratio
        return torch.full((1, 4, 1, lh, lw), val, dtype=torch.float32)

    vae._encode_moments_direct = _fake_encode_moments  # type: ignore[method-assign]
    out = vae._tiled_encode(torch.zeros((1, 3, 1, 96, 96), dtype=torch.float32))
    assert out.shape == (1, 4, 1, 6, 6)

    # _blend_along_dim uses linear ramp positions / extent -> for extent=2: weight_a = [1.0, 0.5], weight_b = [0.0, 0.5].
    # Separable 2D feathering produces w_y * w_x * A in the corner overlap (buggy code lost tile A completely -> 0.0!).
    expected_corner = torch.tensor(
        [
            [1.0 * 1.0 * 10.0, 1.0 * 0.5 * 10.0],
            [0.5 * 1.0 * 10.0, 0.5 * 0.5 * 10.0],
        ],
        dtype=torch.float32,
    )
    actual_corner = out[0, 0, 0, 2:4, 2:4]
    assert torch.allclose(actual_corner, expected_corner, atol=1e-6), (
        f"Corner overlap mismatch (non-separable corner seam regression):\n"
        f"actual=\n{actual_corner}\nexpected=\n{expected_corner}"
    )
    # Zero step jump across the left/top borders entering the corner overlap.
    assert float(abs(out[0, 0, 0, 2, 2] - out[0, 0, 0, 2, 1])) < 1e-6
    assert float(abs(out[0, 0, 0, 2, 2] - out[0, 0, 0, 1, 2])) < 1e-6

    # Also test exact reconstruction of a global linear ramp f(y, x) = 2*y + 3*x across a 3x2 tile grid
    # (128x96 px -> 8x6 latents) for both overlap=32 and overlap=0.
    for ov in (32, 0):
        vae.tile_overlap_min = ov
        yy_full = torch.arange(8, dtype=torch.float32)[:, None]
        xx_full = torch.arange(6, dtype=torch.float32)[None, :]
        expected_ramp = (2.0 * yy_full + 3.0 * xx_full).expand(1, 2, 1, 8, 6).clone()

        def _fake_ramp_encode(tile_x: torch.Tensor) -> torch.Tensor:
            # Encode tile position directly from pixel marker values stored in channels 0 and 1.
            ly = tile_x[0, 0, 0, :: vae.vae_ratio, :: vae.vae_ratio]
            lx = tile_x[0, 1, 0, :: vae.vae_ratio, :: vae.vae_ratio]
            return (2.0 * ly + 3.0 * lx).expand(1, 2, 1, ly.shape[0], ly.shape[1]).clone()

        vae._encode_moments_direct = _fake_ramp_encode  # type: ignore[method-assign]
        px = torch.zeros((1, 3, 1, 128, 96), dtype=torch.float32)
        for ly in range(8):
            px[0, 0, 0, ly * 16 : (ly + 1) * 16, :] = float(ly)
        for lx in range(6):
            px[0, 1, 0, :, lx * 16 : (lx + 1) * 16] = float(lx)
        stitched = vae._tiled_encode(px)
        assert torch.allclose(stitched, expected_ramp, atol=1e-5), f"Linear ramp mismatch for ov={ov}"


# ── P05 & Mutation Arms M-P1 / M-P2 ─────────────────────────────────────────


def test_mutation_m_p1_disable_skip_zeroing_turns_red(monkeypatch: pytest.MonkeyPatch) -> None:
    """M-P1: Disabling SKIP / dead-zone zeroing in NativeMacroblockProvider MUST break static SKIP assertion."""
    mb_provider = NativeMacroblockProvider()
    static_vid = _make_static_video(num_frames=25, h=128, w=128, noise_amp=1.4)
    cfg = ConditionSelectConfig(enabled=True, mode="threshold", tau_r=1.0, skip_sad=2.0, video_intra_deadzone=10.0)

    # Real production rule passes >= 95% drop
    baseline_ent = mb_provider.compute_entry(static_vid, cond_index=0, orig_grid=(7, 4, 4), config=cfg, is_video=True)
    assert (1.0 - baseline_ent.keep_ratio) >= 0.95

    # Mutate: disable SKIP zeroing and dead-zone clearing inside both CPU and GPU inter-frame estimators
    orig_inter = providers_mod._compute_inter_macroblock_signals
    orig_inter_torch = providers_mod._compute_inter_macroblock_signals_torch

    def _mutated_inter_no_skip(
        cur_frame: Any,
        ref_frame: Any,
        *,
        skip_sad: float,
        intra_deadzone: float,
    ) -> tuple[Any, Any, Any]:
        _ = (skip_sad, intra_deadzone)
        return orig_inter(cur_frame, ref_frame, skip_sad=-1.0, intra_deadzone=0.0)

    def _mutated_inter_torch_no_skip(
        cur_batch: Any,
        ref_batch: Any,
        *,
        skip_sad: float,
        intra_deadzone: float,
        dct_c: Any,
    ) -> tuple[Any, Any, Any]:
        _ = (skip_sad, intra_deadzone)
        return orig_inter_torch(cur_batch, ref_batch, skip_sad=-1.0, intra_deadzone=0.0, dct_c=dct_c)

    monkeypatch.setattr(providers_mod, "_compute_inter_macroblock_signals", _mutated_inter_no_skip)
    monkeypatch.setattr(providers_mod, "_compute_inter_macroblock_signals_torch", _mutated_inter_torch_no_skip)
    mutated_ent = mb_provider.compute_entry(static_vid, cond_index=0, orig_grid=(7, 4, 4), config=cfg, is_video=True)
    mutated_drop = 1.0 - mutated_ent.keep_ratio
    assert mutated_drop < 0.95, (
        f"Mutation M-P1 failed to turn RED: expected drop < 0.95 without SKIP zeroing, got {mutated_drop:.3f}"
    )


def test_p05_clean_import_and_mutation_m_p2_layering(tmp_path: Path) -> None:
    """P05 & M-P2: Clean import zero-numpy/torch gate + injecting numpy or model name turns RED."""

    def _run_clean_import(root_dir: Path, snippet: str) -> subprocess.CompletedProcess[str]:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["PYTHONPATH"] = str(root_dir)
        env["QF_EXPECTED_ROOT"] = str(root_dir.resolve())
        return subprocess.run(
            [sys.executable, "-c", snippet],
            cwd=str(root_dir),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    clean_script = """
import os
import sys
from pathlib import Path

for mod in ("numpy", "torch", "diffusers", "transformers", "PIL", "safetensors"):
    sys.modules[mod] = None

import quantfunc
expected_root = Path(os.environ["QF_EXPECTED_ROOT"]).resolve()
actual_file = Path(quantfunc.__file__).resolve()
assert actual_file.is_relative_to(expected_root), f"Imported wrong quantfunc: {actual_file} vs {expected_root}"

from quantfunc.core import cond_select, cond_select_providers
from quantfunc.core.overrides import RuntimeOverrides

cfg = quantfunc.ConditionSelectConfig(enabled=True, mode="priority", target_drop_ratio=0.7)
ov = RuntimeOverrides.from_dict({"condition_select": cfg.to_dict()})
assert ov.condition_select == cfg
assert cond_select.pack_keep_mask_b64([True, False, True]) == "BQ=="
assert cond_select_providers.NativeMacroblockProvider.name == "native_mb"

for mod in ("numpy", "torch", "diffusers", "transformers", "PIL", "safetensors"):
    assert sys.modules.get(mod) is None, f"Eagerly imported blocked module: {mod}"
"""
    # P05 baseline passes on real repo
    proc_ok = _run_clean_import(REPO_ROOT, clean_script)
    assert proc_ok.returncode == 0, f"STDOUT:\n{proc_ok.stdout}\nSTDERR:\n{proc_ok.stderr}"
    assert check_layering_dag(REPO_ROOT) == []

    # Isolated copy for M-P2 mutations
    copy_root = tmp_path / "mp2_copy"
    shutil.copytree(REPO_ROOT / "quantfunc", copy_root / "quantfunc", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    assert check_layering_dag(copy_root) == []

    # M-P2(a): Inject top-level `import numpy` into quantfunc/core/cond_select_providers.py -> clean import MUST turn RED
    prov_copy = copy_root / "quantfunc" / "core" / "cond_select_providers.py"
    orig_prov = prov_copy.read_text(encoding="utf-8")
    prov_copy.write_text("import numpy\n" + orig_prov, encoding="utf-8")
    proc_mut_np = _run_clean_import(copy_root, clean_script)
    assert proc_mut_np.returncode != 0, "M-P2(a) failed: top-level `import numpy` was not caught!"
    prov_copy.write_text(orig_prov, encoding="utf-8")

    # M-P2(b): Inject model name into quantfunc/core/cond_select.py -> check_layering_dag MUST turn RED
    cs_copy = copy_root / "quantfunc" / "core" / "cond_select.py"
    orig_cs = cs_copy.read_text(encoding="utf-8")
    cs_copy.write_text(orig_cs + '\n_BAD_LEAK = "minimax_h3"\n', encoding="utf-8")
    leak_errs = check_layering_dag(copy_root)
    assert any("Model-name leak" in e and "cond_select.py" in e for e in leak_errs), (
        f"M-P2(b) failed: expected model-name leak error, got {leak_errs}"
    )
    cs_copy.write_text(orig_cs, encoding="utf-8")

    # M-P2(c): Inject model name into quantfunc/core/cond_select_providers.py -> check_layering_dag MUST turn RED
    prov_copy.write_text(orig_prov + '\n_BAD_LEAK = "qwenimage"\n', encoding="utf-8")
    leak_errs_p = check_layering_dag(copy_root)
    assert any("Model-name leak" in e and "cond_select_providers.py" in e for e in leak_errs_p), (
        f"M-P2(c) failed: expected model-name leak error, got {leak_errs_p}"
    )
    prov_copy.write_text(orig_prov, encoding="utf-8")

    # Verify handle_mod export symbol sanity
    assert "text_keep_plan" in handle_mod.SESSION_OPTIONS_ALLOWLIST


# ── Extended Regression Suite: Non-5+17n Frames, RGBA, VLM Alignment, Pipeline CFG & Serving ──


def test_non_5_plus_17n_video_frames_and_rgba_inputs(fake_qf_lib: FakeQFLib) -> None:
    """Verify non-5+17n H3 Video VAE frame lengths (17f->2, 25f->7, 49f->12) and 4-channel RGBA inputs."""
    mb_provider = NativeMacroblockProvider()
    cfg = ConditionSelectConfig(enabled=True, mode="threshold", tau_m=5.0, tau_r=1.0)

    # 1. Exact aligned 5+17n lengths stay unchanged under temporal_grid=(4, 17)
    for num_f, t_tok in ((5, 2), (22, 7)):
        groups = providers_mod._build_frame_groups(num_f, t_tok, temporal_grid=(4, 17))
        assert len(groups) == t_tok
        assert sorted(idx for grp in groups for idx in grp) == list(range(num_f))

    # 2. Non-5+17n lengths produced by clip_length=17 + token_drop=3 (17f->2, 25f->7, 49f->12)
    h3_cfg = {
        "in_channels": 24,
        "audio_in_channels": 16,
        "audio_channels": 2,
        "patch_size": [1, 2, 2],
        "text_dim": 64,
        "spatial_compression": 16,
        "temporal_compression": 4,
        "default_fps": 16.0,
        "default_video_sigma_shift": 3.0,
        "default_audio_sigma_shift": 2.0,
        "frame_grid": {"base_frames": 5, "frame_stride": 17, "base_latent_t": 2, "latent_t_stride": 5},
    }
    fake_qf_lib._qf_engine_version = (0, 0, 26)
    h3_handle = QFEngineHandle.create(fake_qf_lib, weights_path="h3.st", create_cfg={"model_arch": "minimax_h3"})
    h3 = QuantFuncMiniMaxH3Transformer3DModel(handle=h3_handle, config=h3_cfg, lib=fake_qf_lib)
    try:
        h3.set_condition_select(cfg)
        vid_lat = torch.randn(1, 24, 2, 8, 8)
        aud_lat = torch.randn(1, 16, 2, 4)
        txt = torch.randn(1, 8, 64)

        for num_f, t_tok in ((17, 2), (25, 7), (49, 12)):
            vid_px = _make_static_video(num_frames=num_f, h=128, w=128, noise_amp=1.0)
            # (a) NativeMacroblockProvider directly with temporal_grid=(4, 17)
            ent = mb_provider.compute_entry(
                vid_px,
                cond_index=0,
                orig_grid=(t_tok, 4, 4),
                config=cfg,
                is_video=True,
                temporal_grid=(4, 17),
            )
            assert ent.orig_tokens == t_tok * 16
            assert ent.kept_tokens >= 1

            # (b) MiniMax-H3 set_av_conditions + forward
            h3.reset_request_state()
            ref_lat = torch.randn(1, 24, t_tok, 8, 8)
            h3.set_av_conditions(refs=[{"kind": "video", "latent": ref_lat, "pixels": vid_px}])
            h3(vid_lat, audio_hidden_states=aud_lat, encoder_hidden_states=txt, timestep=0.5)
            wire_av = fake_qf_lib.sessions[-1]["options"]["av_conds"][0]
            assert "keep_mask_b64" in wire_av
            assert len(unpack_keep_mask_b64(wire_av["keep_mask_b64"], t_tok * 16)) == t_tok * 16

            # (c) encode_h3_conditions_with_select pipeline helper with temporal_grid=(4, 17)
            conds_out, plan_out = encode_h3_conditions_with_select(
                None,
                [
                    {
                        "kind": "video",
                        "pixels": vid_px,
                        "width": 128,
                        "height": 128,
                        "latent_t": t_tok,
                        "latent": ref_lat,
                    }
                ],
                config=cfg,
                temporal_grid=(4, 17),
            )
            assert plan_out is not None
            assert conds_out[0]["keep_mask_b64"] == ent.keep_mask_b64
    finally:
        h3.close()

    # 3. 4-channel RGBA: opaque constant alpha matches RGB bit-for-bit; gradient alpha is consistent across BHWC/BCHW/u8
    rgb_f = _make_textured_quadrant_image(128, 128, noise_amp=0.6) / 255.0  # [128, 128, 3] in [0, 1]
    alpha_opaque = np.ones((128, 128, 1), dtype=np.float32)
    rgba_opaque_bhwc = np.concatenate([rgb_f, alpha_opaque], axis=-1)[None, ...]
    ent_rgb = mb_provider.compute_entry(rgb_f[None, ...], cond_index=0, orig_grid=(1, 4, 4), config=cfg)
    ent_rgba_opaque = mb_provider.compute_entry(rgba_opaque_bhwc, cond_index=0, orig_grid=(1, 4, 4), config=cfg)
    assert ent_rgba_opaque.keep_mask == ent_rgb.keep_mask

    alpha = np.linspace(0.0, 1.0, 128 * 128, dtype=np.float32).reshape(128, 128, 1)
    rgba_bhwc = np.concatenate([rgb_f, alpha], axis=-1)[None, ...]  # ComfyUI [1, 128, 128, 4]
    rgba_bchw = np.transpose(rgba_bhwc, (0, 3, 1, 2))  # [1, 4, 128, 128]
    rgba_u8 = (rgba_bhwc * 255.0).round().astype(np.uint8)

    ent_rgba_bhwc = mb_provider.compute_entry(rgba_bhwc, cond_index=0, orig_grid=(1, 4, 4), config=cfg)
    ent_rgba_bchw = mb_provider.compute_entry(rgba_bchw, cond_index=0, orig_grid=(1, 4, 4), config=cfg)
    ent_rgba_u8 = mb_provider.compute_entry(rgba_u8, cond_index=0, orig_grid=(1, 4, 4), config=cfg)
    assert ent_rgba_bchw.keep_mask == ent_rgba_bhwc.keep_mask
    assert ent_rgba_u8.keep_mask == ent_rgba_bhwc.keep_mask

    vid_rgb = _make_translating_video(5, 128, 128)  # [5, 128, 128, 3]
    vid_rgba = np.concatenate([vid_rgb, np.full((5, 128, 128, 1), 255.0, dtype=np.float32)], axis=-1)
    ent_v_rgb = mb_provider.compute_entry(vid_rgb, cond_index=0, orig_grid=(2, 4, 4), config=cfg, is_video=True)
    ent_v_rgba = mb_provider.compute_entry(vid_rgba, cond_index=0, orig_grid=(2, 4, 4), config=cfg, is_video=True)
    assert ent_v_rgba.keep_mask == ent_v_rgb.keep_mask


def test_mixed_multi_ref_vlm_alignment(fake_qf_lib: FakeQFLib) -> None:
    """Mixed refs (explicit full-keep ref 0 + solid pixels ref 1) must NEVER compact ref 0's VLM span."""
    fake_qf_lib._qf_engine_version = (0, 0, 26)
    solid_px = np.full((128, 128, 3), 120.0, dtype=np.float32)
    # 2 text + 8 vision (ref 0) + 2 text + 8 vision (ref 1) = 20 tokens
    tags = [1, 1] + [0] * 8 + [1, 1] + [0] * 8
    cfg_vlm = ConditionSelectConfig(enabled=True, mode="threshold", select_vlm_vision=True, vlm_image_tau_scale=0.25)

    # 1. MiniMax-H3 set_av_conditions: ref 0 explicit full keep_mask, ref 1 solid pixels
    h3_cfg = {
        "in_channels": 24,
        "audio_in_channels": 16,
        "audio_channels": 2,
        "patch_size": [1, 2, 2],
        "text_dim": 64,
        "spatial_compression": 16,
        "temporal_compression": 4,
        "default_fps": 16.0,
        "default_video_sigma_shift": 3.0,
        "default_audio_sigma_shift": 2.0,
        "frame_grid": {"base_frames": 5, "frame_stride": 17, "base_latent_t": 2, "latent_t_stride": 5},
    }
    h3_h = QFEngineHandle.create(fake_qf_lib, weights_path="h3.st", create_cfg={"model_arch": "minimax_h3"})
    h3 = QuantFuncMiniMaxH3Transformer3DModel(handle=h3_h, config=h3_cfg, lib=fake_qf_lib)
    try:
        h3.set_condition_select(cfg_vlm)
        ref0 = torch.randn(1, 24, 1, 8, 8)
        ref1 = torch.randn(1, 24, 1, 8, 8)
        h3.set_av_conditions(
            refs=[
                {"kind": "image", "latent": ref0, "keep_mask": [True] * 16},
                {"kind": "image", "latent": ref1, "pixels": solid_px},
            ],
            text_token_tags=tags,
        )
        h3(
            torch.randn(1, 24, 2, 8, 8),
            audio_hidden_states=torch.randn(1, 16, 2, 4),
            encoder_hidden_states=torch.randn(1, 20, 64),
            timestep=0.5,
        )
        opts = fake_qf_lib.sessions[-1]["options"]
        assert "text_keep_plan" in opts
        bits = unpack_keep_mask_b64(opts["text_keep_plan"]["keep_mask_b64"], 20)
        assert bits[0:2] == [True, True]
        assert bits[2:10] == [True] * 8, "Ref 0 (explicit full keep_mask) VLM span must stay 100% preserved"
        assert bits[10:12] == [True, True]
        assert sum(bits[12:20]) < 8, "Ref 1 (solid pixels) VLM span should be compacted"
    finally:
        h3.close()

    # 2. MiniMax-H3-Image set_image_conditions: ref 0 explicit full keep_mask, ref 1 solid pixels
    h3img_cfg = {
        "in_channels": 24,
        "text_dim": 64,
        "patch_size": [1, 2, 2],
        "spatial_compression": 16,
        "pdd_steps": 6,
        "pdd_sigmas": _H3_PDD_SIGMAS,
    }
    img_h = QFEngineHandle.create(fake_qf_lib, weights_path="h3img.st", create_cfg={"model_arch": "minimax_h3_image"})
    h3img = QuantFuncMiniMaxH3ImageTransformer2DModel(handle=img_h, config=h3img_cfg, lib=fake_qf_lib)
    try:
        h3img.set_condition_select(cfg_vlm)
        ref0 = torch.randn(1, 24, 1, 8, 8)
        ref1 = torch.randn(1, 24, 1, 8, 8)
        h3img.set_image_conditions(
            refs=[
                {"kind": "image", "latent": ref0, "keep_mask": [True] * 16},
                {"kind": "image", "latent": ref1, "pixels": solid_px},
            ],
            text_token_tags=tags,
        )
        h3img(
            torch.randn(1, 24, 1, 8, 8),
            encoder_hidden_states=torch.randn(1, 20, 64),
            timestep=0.5,
            sample_sigmas=_H3_PDD_SIGMAS,
        )
        opts_img = fake_qf_lib.sessions[-1]["options"]
        assert "text_keep_plan" in opts_img
        bits_img = unpack_keep_mask_b64(opts_img["text_keep_plan"]["keep_mask_b64"], 20)
        assert bits_img[2:10] == [True] * 8, "H3-Image Ref 0 VLM span must stay 100% preserved"
        assert sum(bits_img[12:20]) < 8, "H3-Image Ref 1 VLM span should be compacted"
    finally:
        h3img.close()

    # 3. build_h3_vlm_text_keep_plan aligns entries by cond_index (cond_index=0 omitted, cond_index=1 present)
    sparse_plan = ConditionKeepPlan(
        entries=(
            CondKeepEntry(
                cond_index=1,
                orig_grid=(1, 4, 4),
                keep_mask=[True] + [False] * 15,
                vlm_keep_mask=[True] + [False] * 15,
            ),
        )
    )
    tkp = build_h3_vlm_text_keep_plan(tags, sparse_plan)
    assert tkp is not None
    bits_pipe = unpack_keep_mask_b64(tkp["keep_mask_b64"], 20)
    assert bits_pipe[2:10] == [True] * 8
    assert sum(bits_pipe[12:20]) < 8


def test_h3_image_pipeline_prepare_and_cfg_vlm_guard(
    fake_qf_lib: FakeQFLib, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify H3-Image pipeline _prepare_ref_conditions and do_cfg=True + select_vlm_vision=True safety guard."""
    fake_qf_lib._qf_engine_version = (0, 0, 26)
    h3img_cfg = {
        "in_channels": 24,
        "text_dim": 64,
        "patch_size": [1, 2, 2],
        "spatial_compression": 16,
        "pdd_steps": 2,
        "pdd_sigmas": [1.0, 0.5, 0.0],
    }
    img_h = QFEngineHandle.create(fake_qf_lib, weights_path="h3img.st", create_cfg={"model_arch": "minimax_h3_image"})
    xfm = QuantFuncMiniMaxH3ImageTransformer2DModel(handle=img_h, config=h3img_cfg, lib=fake_qf_lib)
    try:
        xfm.set_condition_select(
            ConditionSelectConfig(
                enabled=True,
                mode="threshold",
                select_vlm_vision=True,
                schedule_mode="prefix_sparse_tail_full",
                dense_tail_steps=1,
            )
        )

        class _StubVae:
            def encode(self, x: torch.Tensor) -> Any:
                h_lat = int(x.shape[-2]) // 16
                w_lat = int(x.shape[-1]) // 16
                return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: torch.zeros(1, 24, 1, h_lat, w_lat)))

        pipe = QuantFuncMiniMaxH3ImagePipeline(transformer=xfm, vae=_StubVae())

        # 1. _prepare_ref_conditions with pre-encoded latent (idx 0) + RGB tensor (idx 1)
        pre_lat = torch.randn(1, 24, 1, 8, 8)
        solid_rgb = torch.full((1, 3, 128, 128), 0.5, dtype=torch.float32)
        prepared_refs = pipe._prepare_ref_conditions(
            [pre_lat, solid_rgb],
            target_width=128,
            target_height=128,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        assert len(prepared_refs) == 2
        assert "keep_mask_b64" not in prepared_refs[0]
        assert "keep_mask_b64" in prepared_refs[1]
        assert pipe._last_ref_keep_plan is not None
        assert pipe._last_ref_keep_plan.entries[0].cond_index == 1

        # Calling with image=None clears stale _last_ref_keep_plan
        assert (
            pipe._prepare_ref_conditions(
                None,
                target_width=128,
                target_height=128,
                device=torch.device("cpu"),
                dtype=torch.float32,
            )
            == []
        )
        assert pipe._last_ref_keep_plan is None

        # 2. do_cfg=True + select_vlm_vision=True + unequal cond/uncond lengths -> skips text_keep_plan with warning
        cond_emb = torch.randn(1, 20, 64)
        uncond_emb = torch.randn(1, 4, 64)
        tags = [1, 1] + [0] * 8 + [1, 1] + [0] * 8
        with caplog.at_level(logging.WARNING, logger="quantfunc.pipelines.minimax_h3_image"):
            out_cfg = pipe(
                prompt_embeds=cond_emb,
                negative_prompt_embeds=uncond_emb,
                text_token_tags=tags,
                image=[pre_lat, solid_rgb],
                width=128,
                height=128,
                num_inference_steps=2,
                guidance_scale=3.0,
                output_type="latent",
            )
        assert out_cfg.images.shape == (1, 24, 1, 8, 8)
        assert any("skipping session-level text_keep_plan" in rec.message for rec in caplog.records)
        cfg_opts = fake_qf_lib.sessions[-1]["options"]
        assert "text_keep_plan" not in cfg_opts
        assert "keep_mask_b64" in cfg_opts["av_conds"][1]
        assert cfg_opts["cond_select_schedule"] == {"mode": "prefix_sparse_tail_full", "dense_tail_steps": 1}

        # 3. do_cfg=False (guidance_scale=1.0) DOES emit aligned text_keep_plan (span 0 full, span 1 compacted)
        out_nocfg = pipe(
            prompt_embeds=cond_emb,
            text_token_tags=tags,
            image=[pre_lat, solid_rgb],
            width=128,
            height=128,
            num_inference_steps=2,
            guidance_scale=1.0,
            output_type="latent",
        )
        assert out_nocfg.images.shape == (1, 24, 1, 8, 8)
        nocfg_opts = fake_qf_lib.sessions[-1]["options"]
        assert "text_keep_plan" in nocfg_opts
        nocfg_bits = unpack_keep_mask_b64(nocfg_opts["text_keep_plan"]["keep_mask_b64"], 20)
        assert nocfg_bits[2:10] == [True] * 8
        assert sum(nocfg_bits[12:20]) < 8
    finally:
        xfm.close()


def test_moss_sampling_session_and_serving_helpers(fake_qf_lib: FakeQFLib) -> None:
    """Cover MOSS sampling_session explicit path, accelerate._apply_av_conditions, and _format_safe_lora_entry."""
    fake_qf_lib._qf_engine_version = (0, 0, 26)

    # 1. MOSS-Image explicit sampling_session with step_ref_keep_masks & cond_select_schedule
    moss_cfg = {"latent_channels": 128, "in_channels": 128, "text_dim": 64, "spatial_compression": 16}
    moss_h = QFEngineHandle.create(fake_qf_lib, weights_path="moss.st", create_cfg={"model_arch": "moss_image"})
    moss = QuantFuncMOSSImageTransformer2DModel(handle=moss_h, config=moss_cfg, lib=fake_qf_lib)
    try:
        moss.set_condition_select(
            ConditionSelectConfig(
                enabled=True,
                mode="priority",
                target_drop_ratio=0.5,
                schedule_mode="prefix_sparse_tail_full",
                dense_tail_steps=2,
            )
        )
        x_m = torch.randn(1, 128, 4, 4)
        ctx_m = torch.randn(1, 8, 64)
        r_m = torch.randn(1, 128, 4, 4)
        moss.set_ref_latents_method("index_timestep_zero_isolated")
        moss.set_ref_latents([r_m])
        moss.set_ref_keep_masks([[i % 2 == 0 for i in range(16)]])
        with moss.sampling_session(
            width=64,
            height=64,
            num_steps=4,
            max_context_dims=(1, 8, 64),
            cond_dtype=torch.float32,
            has_refs=True,
        ):
            moss(x_m, encoder_hidden_states=ctx_m, timestep=0.5)
        moss_opts = fake_qf_lib.sessions[-1]["options"]
        assert moss_opts["cond_select_schedule"] == {"mode": "prefix_sparse_tail_full", "dense_tail_steps": 2}
        assert moss_opts["step_ref_keep_masks"][0]["orig_tokens"] == 16
        assert moss_opts["step_ref_keep_masks"][0]["keep_mask_b64"] == pack_keep_mask_b64(
            [i % 2 == 0 for i in range(16)]
        )
    finally:
        moss.close()

    # 2. accelerate.serving._apply_av_conditions forwards text_keep_plan, condition_keep_plan, condition_select
    captured_av: list[dict[str, Any]] = []
    cleared: list[bool] = []

    class _AvTarget:
        def set_av_conditions(self, **kwargs: Any) -> None:
            captured_av.append(kwargs)

        def clear_av_conditions(self) -> None:
            cleared.append(True)

    target = _AvTarget()
    plan = ConditionKeepPlan(entries=(CondKeepEntry(cond_index=0, orig_grid=(1, 2, 2), keep_mask=[True, False, True, False]),))
    cfg = ConditionSelectConfig(enabled=True, mode="priority", target_drop_ratio=0.5)
    tkp = {"orig_len": 4, "keep_mask_b64": pack_keep_mask_b64([True, True, False, True])}
    _apply_av_conditions(
        [target],
        {
            "refs": [{"kind": "image"}],
            "text_keep_plan": tkp,
            "condition_keep_plan": plan,
            "condition_select": cfg,
        },
    )
    assert len(captured_av) == 1
    assert captured_av[0]["text_keep_plan"] == tkp
    assert captured_av[0]["condition_keep_plan"] is plan
    assert captured_av[0]["condition_select"] is cfg
    _apply_av_conditions([target], None)
    assert cleared == [True]

    # 3. pipelines.serving._format_safe_lora_entry preserves explicit scope and omits default 'auto'
    reg = {"flex": "/srv/loras/flex.safetensors", "codec": "/srv/loras/codec.safetensors"}
    rev = {os.path.realpath(v): k for k, v in reg.items()}
    assert _format_safe_lora_entry(("flex", 0.8), reg, rev) == {"name": "flex", "scale": 0.8}
    assert _format_safe_lora_entry(("codec", 1.0, "ref_visual_only"), reg, rev) == {
        "name": "codec",
        "scale": 1.0,
        "scope": "ref_visual_only",
    }
    assert _format_safe_lora_entry(LoRAEntry("codec", 0.9, "ref_only"), reg, rev) == {
        "name": "codec",
        "scale": 0.9,
        "scope": "ref_only",
    }
    assert _format_safe_lora_entry(LoRAEntry("flex", 0.7, "auto"), reg, rev) == {"name": "flex", "scale": 0.7}
    assert _format_safe_lora_entry({"name": "codec", "scale": 1.0, "scope": "all"}, reg, rev) == {
        "name": "codec",
        "scale": 1.0,
        "scope": "all",
    }


def test_audio_interleaved_vlm_alignment_and_prefilled_plan_handoff(fake_qf_lib: FakeQFLib) -> None:
    """Verify audio-interleaved vis_slot alignment and pre-filled keep_mask_b64 + condition_keep_plan handoff."""
    fake_qf_lib._qf_engine_version = (0, 0, 26)
    rng = np.random.default_rng(1234)
    solid_px = np.full((128, 128, 3), 120.0, dtype=np.float32)
    noisy_px = rng.uniform(0.0, 255.0, size=(128, 128, 3)).astype(np.float32)

    cfg_vlm = ConditionSelectConfig(
        enabled=True,
        mode="threshold",
        select_vlm_vision=True,
        vlm_image_tau_scale=0.25,
        schedule_mode="prefix_sparse_tail_full",
        dense_tail_steps=1,
    )
    aud_lat = torch.randn(1, 16, 2, 4)
    ref_lat_a = torch.randn(1, 24, 1, 8, 8)
    ref_lat_b = torch.randn(1, 24, 1, 8, 8)
    tags_2vis = [1, 1] + [0] * 8 + [1, 1] + [0] * 8
    tags_1vis = [1, 1] + [0] * 8 + [1, 1]

    # ── (1) Audio-interleaved VLM alignment through encode_h3_conditions_with_select -> build_h3_vlm_text_keep_plan ──
    # Case 1a: [audio, solid_image (1/16), noisy_image (16/16)]
    conds_a, plan_a = encode_h3_conditions_with_select(
        None,
        [
            {"kind": "audio", "audio_latent": aud_lat},
            {"kind": "image", "pixels": solid_px, "width": 128, "height": 128, "latent": ref_lat_a},
            {"kind": "image", "pixels": noisy_px, "width": 128, "height": 128, "latent": ref_lat_b},
        ],
        config=cfg_vlm,
    )
    assert plan_a is not None and len(plan_a.entries) == 2
    assert (plan_a.entries[0].cond_index, plan_a.entries[0].vis_slot) == (1, 0)
    assert (plan_a.entries[1].cond_index, plan_a.entries[1].vis_slot) == (2, 1)
    assert plan_a.entries[0].kept_tokens == 1
    assert plan_a.entries[1].kept_tokens == 16
    assert "keep_mask_b64" not in conds_a[0]
    assert conds_a[1]["keep_mask_b64"] == plan_a.entries[0].keep_mask_b64
    assert conds_a[2]["keep_mask_b64"] == plan_a.entries[1].keep_mask_b64

    tkp_a = build_h3_vlm_text_keep_plan(tags_2vis, plan_a)
    assert tkp_a is not None
    bits_a = unpack_keep_mask_b64(tkp_a["keep_mask_b64"], len(tags_2vis))
    assert bits_a[0:2] == [True, True]
    assert sum(bits_a[2:10]) == 1, "span 0 (solid image after audio) must be compacted to 1/8"
    assert bits_a[10:12] == [True, True]
    assert bits_a[12:20] == [True] * 8, "span 1 (noisy image) must stay 100% preserved"

    # Case 1b: [solid_image, audio, noisy_image] & [noisy_image, audio, solid_image]
    _, plan_b = encode_h3_conditions_with_select(
        None,
        [
            {"kind": "image", "pixels": solid_px, "width": 128, "height": 128, "latent": ref_lat_a},
            {"kind": "audio", "audio_latent": aud_lat},
            {"kind": "image", "pixels": noisy_px, "width": 128, "height": 128, "latent": ref_lat_b},
        ],
        config=cfg_vlm,
    )
    assert plan_b is not None
    assert [(e.cond_index, e.vis_slot) for e in plan_b.entries] == [(0, 0), (2, 1)]
    tkp_b = build_h3_vlm_text_keep_plan(tags_2vis, plan_b)
    assert tkp_b is not None
    bits_b = unpack_keep_mask_b64(tkp_b["keep_mask_b64"], len(tags_2vis))
    assert sum(bits_b[2:10]) == 1 and bits_b[12:20] == [True] * 8

    _, plan_c = encode_h3_conditions_with_select(
        None,
        [
            {"kind": "image", "pixels": noisy_px, "width": 128, "height": 128, "latent": ref_lat_a},
            {"kind": "audio", "audio_latent": aud_lat},
            {"kind": "image", "pixels": solid_px, "width": 128, "height": 128, "latent": ref_lat_b},
        ],
        config=cfg_vlm,
    )
    assert plan_c is not None
    tkp_c = build_h3_vlm_text_keep_plan(tags_2vis, plan_c)
    assert tkp_c is not None
    bits_c = unpack_keep_mask_b64(tkp_c["keep_mask_b64"], len(tags_2vis))
    assert bits_c[2:10] == [True] * 8 and sum(bits_c[12:20]) == 1

    # Case 1c: [audio, solid_image] (single vision span) & [audio, pre_encoded_img, solid_image]
    _, plan_1v = encode_h3_conditions_with_select(
        None,
        [
            {"kind": "audio", "audio_latent": aud_lat},
            {"kind": "image", "pixels": solid_px, "width": 128, "height": 128, "latent": ref_lat_a},
        ],
        config=cfg_vlm,
    )
    assert plan_1v is not None and (plan_1v.entries[0].cond_index, plan_1v.entries[0].vis_slot) == (1, 0)
    tkp_1v = build_h3_vlm_text_keep_plan(tags_1vis, plan_1v)
    assert tkp_1v is not None
    bits_1v = unpack_keep_mask_b64(tkp_1v["keep_mask_b64"], len(tags_1vis))
    assert sum(bits_1v[2:10]) == 1

    _, plan_mixed_av = encode_h3_conditions_with_select(
        None,
        [
            {"kind": "audio", "audio_latent": aud_lat},
            {"kind": "image", "latent": ref_lat_a},  # pre-encoded without pixels -> vis_slot 0 untouched
            {"kind": "image", "pixels": solid_px, "width": 128, "height": 128, "latent": ref_lat_b},
        ],
        config=cfg_vlm,
    )
    assert plan_mixed_av is not None and len(plan_mixed_av.entries) == 1
    assert (plan_mixed_av.entries[0].cond_index, plan_mixed_av.entries[0].vis_slot) == (2, 1)
    tkp_mixed = build_h3_vlm_text_keep_plan(tags_2vis, plan_mixed_av)
    assert tkp_mixed is not None
    bits_mixed = unpack_keep_mask_b64(tkp_mixed["keep_mask_b64"], len(tags_2vis))
    assert bits_mixed[2:10] == [True] * 8 and sum(bits_mixed[12:20]) == 1

    # Duplicate vis_slot rejected in ConditionKeepPlan
    with pytest.raises(ValueError, match="Duplicate vis_slot"):
        ConditionKeepPlan(
            entries=(
                CondKeepEntry(cond_index=1, orig_grid=(1, 2, 2), keep_mask=[True] * 4, vis_slot=0),
                CondKeepEntry(cond_index=2, orig_grid=(1, 2, 2), keep_mask=[True] * 4, vis_slot=0),
            )
        )

    # ── (2) Pre-filled keep_mask_b64 + condition_keep_plan handoff preserves vlm_keep_mask ──
    h3_cfg = {
        "in_channels": 24,
        "audio_in_channels": 16,
        "audio_channels": 2,
        "patch_size": [1, 2, 2],
        "text_dim": 64,
        "spatial_compression": 16,
        "temporal_compression": 4,
        "default_fps": 16.0,
        "default_video_sigma_shift": 3.0,
        "default_audio_sigma_shift": 2.0,
        "frame_grid": {"base_frames": 5, "frame_stride": 17, "base_latent_t": 2, "latent_t_stride": 5},
    }
    h3_h = QFEngineHandle.create(fake_qf_lib, weights_path="h3.st", create_cfg={"model_arch": "minimax_h3"})
    h3 = QuantFuncMiniMaxH3Transformer3DModel(handle=h3_h, config=h3_cfg, lib=fake_qf_lib)
    try:
        # Even WITHOUT calling h3.set_condition_select(cfg_vlm), passing refs=conds_a + condition_keep_plan=plan_a
        # must preserve visual keep_mask_b64 AND construct aligned text_keep_plan from plan_a's vlm_keep_mask.
        h3.set_av_conditions(refs=conds_a, condition_keep_plan=plan_a, text_token_tags=tags_2vis)
        h3(
            torch.randn(1, 24, 2, 8, 8),
            audio_hidden_states=torch.randn(1, 16, 2, 4),
            encoder_hidden_states=torch.randn(1, 20, 64),
            timestep=0.5,
        )
        opts_h3 = fake_qf_lib.sessions[-1]["options"]
        assert "keep_mask_b64" not in opts_h3["av_conds"][0]
        assert opts_h3["av_conds"][1]["keep_mask_b64"] == plan_a.entries[0].keep_mask_b64
        assert opts_h3["av_conds"][2]["keep_mask_b64"] == plan_a.entries[1].keep_mask_b64
        assert "text_keep_plan" in opts_h3
        h3_tkp_bits = unpack_keep_mask_b64(opts_h3["text_keep_plan"]["keep_mask_b64"], 20)
        assert sum(h3_tkp_bits[2:10]) == 1
        assert h3_tkp_bits[12:20] == [True] * 8
        assert opts_h3["cond_select_schedule"] == {"mode": "prefix_sparse_tail_full", "dense_tail_steps": 1}

        # Explicit select_vlm_vision=False still suppresses text_keep_plan even with plan_a
        h3.reset_request_state()
        h3.set_av_conditions(
            refs=conds_a,
            condition_keep_plan=plan_a,
            text_token_tags=tags_2vis,
            condition_select=ConditionSelectConfig(enabled=True, select_vlm_vision=False),
        )
        h3(
            torch.randn(1, 24, 2, 8, 8),
            audio_hidden_states=torch.randn(1, 16, 2, 4),
            encoder_hidden_states=torch.randn(1, 20, 64),
            timestep=0.5,
        )
        opts_h3_novlm = fake_qf_lib.sessions[-1]["options"]
        assert "text_keep_plan" not in opts_h3_novlm
        assert opts_h3_novlm["av_conds"][1]["keep_mask_b64"] == plan_a.entries[0].keep_mask_b64
    finally:
        h3.close()

    # MiniMax-H3-Image: pre-filled conds_img + condition_keep_plan=plan_img -> both keep_mask_b64 & text_keep_plan
    conds_img, plan_img = encode_h3_conditions_with_select(
        None,
        [
            {"kind": "image", "pixels": solid_px, "width": 128, "height": 128, "latent": ref_lat_a},
            {"kind": "image", "pixels": noisy_px, "width": 128, "height": 128, "latent": ref_lat_b},
        ],
        config=cfg_vlm,
    )
    assert plan_img is not None
    h3img_cfg = {
        "in_channels": 24,
        "text_dim": 64,
        "patch_size": [1, 2, 2],
        "spatial_compression": 16,
        "pdd_steps": 6,
        "pdd_sigmas": _H3_PDD_SIGMAS,
    }
    img_h = QFEngineHandle.create(fake_qf_lib, weights_path="h3img.st", create_cfg={"model_arch": "minimax_h3_image"})
    h3img = QuantFuncMiniMaxH3ImageTransformer2DModel(handle=img_h, config=h3img_cfg, lib=fake_qf_lib)
    try:
        h3img.set_image_conditions(refs=conds_img, condition_keep_plan=plan_img, text_token_tags=tags_2vis)
        h3img(
            torch.randn(1, 24, 1, 8, 8),
            encoder_hidden_states=torch.randn(1, 20, 64),
            timestep=0.5,
            sample_sigmas=_H3_PDD_SIGMAS,
        )
        opts_img = fake_qf_lib.sessions[-1]["options"]
        assert opts_img["av_conds"][0]["keep_mask_b64"] == plan_img.entries[0].keep_mask_b64
        assert opts_img["av_conds"][1]["keep_mask_b64"] == plan_img.entries[1].keep_mask_b64
        assert "text_keep_plan" in opts_img
        img_tkp_bits = unpack_keep_mask_b64(opts_img["text_keep_plan"]["keep_mask_b64"], 20)
        assert sum(img_tkp_bits[2:10]) == 1
        assert img_tkp_bits[12:20] == [True] * 8

        # Explicit text_keep_plan still takes precedence over plan_img's vlm_keep_mask
        h3img.reset_request_state()
        explicit_tkp = {"orig_len": 20, "keep_mask_b64": pack_keep_mask_b64([True] * 20), "already_compacted": False}
        h3img.set_image_conditions(
            refs=conds_img,
            condition_keep_plan=plan_img,
            text_token_tags=tags_2vis,
            text_keep_plan=explicit_tkp,
        )
        h3img(
            torch.randn(1, 24, 1, 8, 8),
            encoder_hidden_states=torch.randn(1, 20, 64),
            timestep=0.5,
            sample_sigmas=_H3_PDD_SIGMAS,
        )
        assert fake_qf_lib.sessions[-1]["options"]["text_keep_plan"] == explicit_tkp
    finally:
        h3img.close()


def test_strict_fail_closed_version_gate_for_legacy_pc_and_local_so() -> None:
    """Verify strict fail-closed version gating for legacy '1.0.0-pc', QF_NATIVE_SO_PATH (marker=None), and unparseable strings."""
    # 1. parse_engine_version_string unit matrix
    assert parse_engine_version_string(b"1.0.0-pc") == (0, 0, 0)
    assert parse_engine_version_string(" 1.0.0-pc ") == (0, 0, 0)
    assert parse_engine_version_string("0.0.25-pc") == (0, 0, 0)
    assert parse_engine_version_string("1.0.0-PC+cu12") == (0, 0, 0)
    assert parse_engine_version_string(b"0.0.26") == (0, 0, 26)
    assert parse_engine_version_string("0.0.27") == (0, 0, 27)
    assert parse_engine_version_string("1.0.0") == (1, 0, 0)
    assert parse_engine_version_string("v0.0.26") == (0, 0, 26)
    assert parse_engine_version_string("0.0.26+cu13") == (0, 0, 26)
    for bad_ver in (b"dev-unknown", b"1.0.0-fake", "0.0.26-rc1", "", "   ", "0.0", "abc", None, 123):
        assert parse_engine_version_string(bad_ver) is None

    valid_b64_4 = pack_keep_mask_b64([True, False, True, False])
    t16_payloads: tuple[dict[str, Any], ...] = (
        {"cond_select_schedule": {"mode": "static", "dense_tail_steps": 0}},
        {"text_keep_plan": {"orig_len": 4, "keep_mask_b64": valid_b64_4}},
        {"step_ref_keep_masks": [{"orig_tokens": 4, "keep_mask_b64": valid_b64_4}]},
        {"av_conds": [{"kind": "image", "keep_mask_b64": valid_b64_4}]},
    )

    def _make_lib(marker: tuple[int, int, int] | None, qf_ver: Any, *, omit_qf_version: bool = False) -> FakeQFLib:
        lib = FakeQFLib(engine_version=marker)
        if omit_qf_version:
            delattr(lib, "qf_version")
        elif callable(qf_ver):
            lib.qf_version = qf_ver  # type: ignore[assignment]
        else:
            lib.qf_version = lambda: qf_ver  # type: ignore[assignment]
        return lib

    # 2. Real published 0.0.25 loaded via QF_NATIVE_SO_PATH: marker=None + qf_version()==b"1.0.0-pc"
    lib_real_025 = _make_lib(None, b"1.0.0-pc")
    assert resolve_effective_engine_version(lib_real_025) == (0, 0, 0)
    h_025 = QFEngineHandle.create(lib_real_025, weights_path="m.st", create_cfg={"model_arch": "minimax_h3"})
    try:
        # Non-T16 baseline calls (plain LoRA + non-T16 session + Track-2 options) remain backward compatible
        h_025.set_loras([("flex.safetensors", 1.0)])
        h_025.session_begin(64, 64, 4, (1, 16, 5120), QF_DTYPE_BF16, {"attention_backend": "auto"})
        h_025.session_end()
        h_025.session_begin(64, 64, 4, (1, 16, 5120), QF_DTYPE_BF16, {"sample_sigmas": [1.0, 0.0]})
        h_025.session_end()

        # LoRA explicit scope & ALL T16 session options (including silent av_conds.keep_mask_b64) fail-closed
        with pytest.raises(UnsupportedError, match="0.0.26") as exc_lora:
            h_025.set_loras([("codec.safetensors", 1.0, "ref_visual_only")])
        assert "1.0.0-pc" in str(exc_lora.value)

        before_sessions = len(lib_real_025.sessions)
        for opts in t16_payloads:
            with pytest.raises(UnsupportedError, match="0.0.26") as exc_sess:
                h_025.session_begin(64, 64, 4, (1, 16, 5120), QF_DTYPE_BF16, opts)
            assert "1.0.0-pc" in str(exc_sess.value)
        assert len(lib_real_025.sessions) == before_sessions
    finally:
        h_025.destroy()

    # 3. Spoofed / mismatched marker=(0,0,26) with runtime qf_version()==b"1.0.0-pc" -> min() -> STILL rejected
    lib_spoof = _make_lib((0, 0, 26), b"1.0.0-pc")
    assert resolve_effective_engine_version(lib_spoof) == (0, 0, 0)
    h_spoof = QFEngineHandle.create(lib_spoof, weights_path="m.st", create_cfg={"model_arch": "minimax_h3"})
    try:
        with pytest.raises(UnsupportedError, match="0.0.26") as exc_sp_l:
            h_spoof.set_loras([("codec.safetensors", 1.0, "ref_visual_only")])
        assert "1.0.0-pc" in str(exc_sp_l.value)
        with pytest.raises(UnsupportedError, match="0.0.26") as exc_sp_s:
            h_spoof.session_begin(
                64,
                64,
                4,
                (1, 16, 5120),
                QF_DTYPE_BF16,
                {"av_conds": [{"kind": "image", "keep_mask_b64": valid_b64_4}]},
            )
        assert "1.0.0-pc" in str(exc_sp_s.value)
    finally:
        h_spoof.destroy()

    # Mirror mismatch: marker=(0,0,25) with runtime qf_version()==b"0.0.26" -> min() == (0,0,25) -> STILL rejected
    lib_low_marker = _make_lib((0, 0, 25), b"0.0.26")
    assert resolve_effective_engine_version(lib_low_marker) == (0, 0, 25)
    h_lm = QFEngineHandle.create(lib_low_marker, weights_path="m.st", create_cfg={"model_arch": "minimax_h3"})
    try:
        with pytest.raises(UnsupportedError, match="0.0.26"):
            h_lm.set_loras([("codec.safetensors", 1.0, "ref_visual_only")])
    finally:
        h_lm.destroy()

    # 4. marker=None + valid >= 0.0.26 runtime versions pass cleanly (0.0.26, 0.0.27, 1.0.0, v0.0.26, 0.0.26+cu13)
    for ok_raw, expected_ver in (
        (b"0.0.26", (0, 0, 26)),
        (b"0.0.27", (0, 0, 27)),
        (b"1.0.0", (1, 0, 0)),
        (b"v0.0.26", (0, 0, 26)),
        (b"0.0.26+cu13", (0, 0, 26)),
    ):
        lib_ok = _make_lib(None, ok_raw)
        assert resolve_effective_engine_version(lib_ok) == expected_ver
        h_ok = QFEngineHandle.create(lib_ok, weights_path="m.st", create_cfg={"model_arch": "minimax_h3"})
        try:
            h_ok.set_loras([("codec.safetensors", 1.0, "ref_visual_only")])
            h_ok.session_begin(
                64,
                64,
                4,
                (1, 16, 5120),
                QF_DTYPE_BF16,
                {
                    "cond_select_schedule": {"mode": "static", "dense_tail_steps": 0},
                    "av_conds": [{"kind": "image", "keep_mask_b64": valid_b64_4}],
                },
            )
            h_ok.session_end()
        finally:
            h_ok.destroy()

    def _raising_qf_version() -> bytes:
        raise RuntimeError("qf_version probe failed")

    # 5. Missing, raising, empty, or unparseable qf_version() -> strict fail-closed BOTH with marker=None AND marker=(0,0,26)
    bad_runtime_libs: list[FakeQFLib] = [
        _make_lib(None, b"dev-unknown"),
        _make_lib(None, b"1.0.0-fake"),
        _make_lib(None, None, omit_qf_version=True),
        _make_lib((0, 0, 26), None, omit_qf_version=True),
        _make_lib((0, 0, 26), _raising_qf_version),
        _make_lib((0, 0, 26), b""),
        _make_lib((0, 0, 26), b"dev-unknown"),
        _make_lib((0, 0, 26), b"1.0.0-fake"),
    ]
    for bad_lib in bad_runtime_libs:
        assert resolve_effective_engine_version(bad_lib) is None
        h_bad = QFEngineHandle.create(bad_lib, weights_path="m.st", create_cfg={"model_arch": "minimax_h3"})
        try:
            with pytest.raises(UnsupportedError, match="0.0.26"):
                h_bad.set_loras([("codec.safetensors", 1.0, "ref_visual_only")])
            for opts in t16_payloads:
                with pytest.raises(UnsupportedError, match="0.0.26"):
                    h_bad.session_begin(64, 64, 4, (1, 16, 5120), QF_DTYPE_BF16, opts)
        finally:
            h_bad.destroy()
        with pytest.raises(UnsupportedError, match="0.0.26"):
            base_mod._check_min_engine_version(bad_lib, "0.0.26", arch="minimax_h3")

    # 6. models/base.py::_check_min_engine_version hardening (>= 0.0.26 fail-closed; 0.0.25 legacy compat)
    for bad_026_lib in (
        _make_lib(None, b"1.0.0-pc"),
        _make_lib((0, 0, 26), b"1.0.0-pc"),
        _make_lib(None, b"0.0.25"),
    ):
        with pytest.raises(UnsupportedError, match="0.0.26"):
            base_mod._check_min_engine_version(bad_026_lib, "0.0.26", arch="minimax_h3")
    base_mod._check_min_engine_version(_make_lib(None, b"0.0.26"), "0.0.26", arch="minimax_h3")
    base_mod._check_min_engine_version(_make_lib(None, b"1.0.0"), "0.0.26", arch="minimax_h3")

    # Managed 0.0.25 real binary ('1.0.0-pc') still passes 0.0.25 model minimum; managed 0.0.24 still fails
    base_mod._check_min_engine_version(_make_lib((0, 0, 25), b"1.0.0-pc"), "0.0.25", arch="moss_image")
    with pytest.raises(UnsupportedError, match="0.0.25"):
        base_mod._check_min_engine_version(_make_lib((0, 0, 24), b"1.0.0-pc"), "0.0.25", arch="moss_image")
    with pytest.raises(UnsupportedError, match="0.0.25"):
        base_mod._check_min_engine_version(_make_lib(None, b"0.0.24"), "0.0.25", arch="moss_image")


def test_step_ref_select_options_cache_hit_invalidation_and_gc(
    fake_qf_lib: FakeQFLib,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify _resolve_step_ref_select_options caches tensor ref_pixels across steps and invalidates safely."""
    fake_qf_lib._qf_engine_version = (0, 0, 26)
    orig_compute = base_mod.compute_condition_masks_parallel
    call_counter = {"n": 0}

    def _spy_compute(*args: Any, **kwargs: Any) -> ConditionKeepPlan:
        call_counter["n"] += 1
        return orig_compute(*args, **kwargs)

    monkeypatch.setattr(base_mod, "compute_condition_masks_parallel", _spy_compute)

    fg_np = _make_textured_quadrant_image(128, 128, noise_amp=0.6)
    px_t = torch.from_numpy(fg_np.copy())

    # ── 1. Direct _resolve_step_ref_select_options + MOSS-Image 4x forward cache hit + deep-copy isolation ──
    moss_cfg = {"latent_channels": 128, "in_channels": 128, "text_dim": 64, "spatial_compression": 16}
    moss_h = QFEngineHandle.create(fake_qf_lib, weights_path="moss.st", create_cfg={"model_arch": "moss_image"})
    moss = QuantFuncMOSSImageTransformer2DModel(handle=moss_h, config=moss_cfg, lib=fake_qf_lib)
    try:
        cfg_base = ConditionSelectConfig(
            enabled=True,
            mode="priority",
            target_drop_ratio=0.5,
            schedule_mode="prefix_sparse_tail_full",
            dense_tail_steps=2,
        )
        moss.set_condition_select(cfg_base)
        r_m = torch.randn(1, 128, 4, 4)

        # 4 consecutive direct calls with same tensor ref_pixels -> computed exactly once
        results = [
            moss._resolve_step_ref_select_options(refs=[r_m], ref_pixels=[px_t])
            for _ in range(4)
        ]
        assert call_counter["n"] == 1
        assert all(res == results[0] for res in results[1:])
        expected_masks, expected_sched = results[0]
        assert expected_masks is not None and expected_masks[0] is not None and expected_sched is not None

        # Mutating returned dicts/lists MUST NOT corrupt the internal cache
        expected_masks[0]["orig_tokens"] = 999999
        expected_masks[0]["keep_mask_b64"] = "CORRUPT"
        expected_masks.append(None)
        expected_sched["dense_tail_steps"] = 999
        fresh_masks, fresh_sched = moss._resolve_step_ref_select_options(refs=[r_m], ref_pixels=[px_t])
        assert call_counter["n"] == 1
        assert fresh_masks is not None and len(fresh_masks) == 1
        assert fresh_masks[0] is not None and fresh_masks[0]["orig_tokens"] == 16
        assert fresh_sched == {"mode": "prefix_sparse_tail_full", "dense_tail_steps": 2}

        # 4 consecutive MOSS forward() calls with same ref_pixels -> still cache hit (total calls == 1)
        x_m = torch.randn(1, 128, 4, 4)
        ctx_m = torch.randn(1, 8, 64)
        for step_t in (0.9, 0.7, 0.5, 0.3):
            moss(
                x_m,
                encoder_hidden_states=ctx_m,
                timestep=step_t,
                ref_latents=[r_m],
                ref_pixels=[px_t],
            )
        assert call_counter["n"] == 1

        # Mutation 1: in-place pixel modification increments px_t._version -> MUST miss & recompute
        px_t.mul_(0.5)
        moss._resolve_step_ref_select_options(refs=[r_m], ref_pixels=[px_t])
        assert call_counter["n"] == 2

        # Mutation 2: changing ANY ConditionSelectConfig field via set_condition_select -> MUST invalidate & recompute
        moss.set_condition_select(
            ConditionSelectConfig(
                enabled=True,
                mode="priority",
                target_drop_ratio=0.75,
                schedule_mode="prefix_sparse_tail_full",
                dense_tail_steps=2,
            )
        )
        m_75, _ = moss._resolve_step_ref_select_options(refs=[r_m], ref_pixels=[px_t])
        assert call_counter["n"] == 3
        assert m_75 is not None and m_75[0] is not None
        assert sum(unpack_keep_mask_b64(m_75[0]["keep_mask_b64"], 16)) == 4

        # Changing non-ratio config knob (image_deadzone) also invalidates & recomputes
        moss.set_condition_select(
            ConditionSelectConfig(
                enabled=True,
                mode="threshold",
                image_deadzone=4.0,
            )
        )
        moss._resolve_step_ref_select_options(refs=[r_m], ref_pixels=[px_t])
        assert call_counter["n"] == 4
        moss.set_condition_select(
            ConditionSelectConfig(
                enabled=True,
                mode="threshold",
                image_deadzone=24.0,
            )
        )
        moss._resolve_step_ref_select_options(refs=[r_m], ref_pixels=[px_t])
        assert call_counter["n"] == 5

        # Mutation 3: refs spatial grid size change -> MUST miss & recompute
        r_m_6x6 = torch.randn(1, 128, 6, 6)
        m_6x6, _ = moss._resolve_step_ref_select_options(refs=[r_m_6x6], ref_pixels=[px_t])
        assert call_counter["n"] == 6
        assert m_6x6 is not None and m_6x6[0] is not None and m_6x6[0]["orig_tokens"] == 36

        # Mutation 4: mutable np.ndarray ref_pixels MUST bypass cache every single call (zero stale risk)
        np_px = fg_np.copy()
        moss._resolve_step_ref_select_options(refs=[r_m], ref_pixels=[np_px])
        assert call_counter["n"] == 7
        moss._resolve_step_ref_select_options(refs=[r_m], ref_pixels=[np_px])
        assert call_counter["n"] == 8
        assert moss._step_ref_select_cache is None

        # Mutation 5: reset_request_state() clears cache and releases strong tensor ref (weakref check)
        px_ephemeral = torch.from_numpy(fg_np.copy())
        wref_reset = weakref.ref(px_ephemeral)
        moss._resolve_step_ref_select_options(refs=[r_m], ref_pixels=[px_ephemeral])
        assert call_counter["n"] == 9
        del px_ephemeral
        gc.collect()
        assert wref_reset() is not None, "Cache must hold strong ref while active to prevent data_ptr reuse"
        moss.reset_request_state()
        assert moss._step_ref_select_cache is None
        gc.collect()
        assert wref_reset() is None, "reset_request_state() must release cached strong ref to ref_pixels"

        # Mutation 6: set_ref_keep_masks() and set_condition_keep_plan() clear cache
        moss._resolve_step_ref_select_options(refs=[r_m], ref_pixels=[px_t])
        assert moss._step_ref_select_cache is not None
        moss.set_ref_keep_masks(None)
        assert moss._step_ref_select_cache is None
        moss._resolve_step_ref_select_options(refs=[r_m], ref_pixels=[px_t])
        assert moss._step_ref_select_cache is not None
        moss.set_condition_keep_plan(None)
        assert moss._step_ref_select_cache is None

        # Mutation 7: close() clears cache and releases strong tensor ref (weakref check)
        px_for_close = torch.from_numpy(fg_np.copy())
        wref_close = weakref.ref(px_for_close)
        moss._resolve_step_ref_select_options(refs=[r_m], ref_pixels=[px_for_close])
        del px_for_close
        gc.collect()
        assert wref_close() is not None
    finally:
        moss.close()
    assert moss._step_ref_select_cache is None
    gc.collect()
    assert wref_close() is None, "close() must release cached strong ref to ref_pixels"

    # ── 2. Qwen-Image-2.1 4x forward cache hit verification ──
    call_counter["n"] = 0
    qi_cfg = {"in_channels": 16, "context_in_dim": 64, "spatial_compression": 16}
    qi_h = QFEngineHandle.create(fake_qf_lib, weights_path="qi21.st", create_cfg={"model_arch": "qwenimage21"})
    qi = QuantFuncQwenImage21Transformer2DModel(handle=qi_h, config=qi_cfg, lib=fake_qf_lib)
    try:
        qi.set_condition_select(
            ConditionSelectConfig(
                enabled=True,
                mode="priority",
                target_drop_ratio=0.5,
                schedule_mode="prefix_sparse_tail_full",
                dense_tail_steps=1,
            )
        )
        x_q = torch.randn(1, 16, 4, 4)
        ctx_q = torch.randn(1, 8, 64)
        ref_q = torch.randn(1, 16, 4, 4)
        px_q = torch.from_numpy(fg_np.copy())
        for step_t in (0.9, 0.7, 0.5, 0.3):
            qi(
                x_q,
                encoder_hidden_states=ctx_q,
                timestep=step_t,
                ref_latents=[ref_q],
                ref_pixels=[px_q],
            )
        assert call_counter["n"] == 1
        qi_opts = fake_qf_lib.sessions[-1]["options"]
        assert qi_opts["step_ref_keep_masks"][0]["orig_tokens"] == 16
        # Track 3 v2.2: Qwen-Image-2.1 locks cond_select_schedule=None to preserve Exact Prefix Cache
        assert "cond_select_schedule" not in qi_opts

        # ── 3. Special Tensor bypasses (meta, sparse, inference_mode, nested, Tensor subclass) ──
        class _CustomSubTensor(torch.Tensor):
            pass

        with torch.inference_mode():
            px_inf = torch.from_numpy(fg_np.copy())
        assert px_inf.is_inference()

        special_tensors: list[torch.Tensor] = [
            torch.empty((128, 128, 3), device="meta"),
            torch.sparse_coo_tensor(torch.tensor([[0], [0]]), torch.tensor([1.0]), (4, 4)),
            px_inf,
            torch.nested.nested_tensor([torch.zeros((4, 4))]),
            torch.Tensor._make_subclass(_CustomSubTensor, torch.zeros((4, 4, 3))),
        ]
        for spec_t in special_tensors:
            assert base_mod._step_ref_pixel_fingerprints([spec_t]) is None

        # Inference-mode tensor runs cleanly in BOTH QI21 and MOSS forward() with zero crash and cache bypass
        call_counter["n"] = 0
        with torch.inference_mode():
            px_inf_qi = torch.from_numpy(fg_np.copy())
            for step_t in (0.8, 0.4):
                qi(
                    x_q,
                    encoder_hidden_states=ctx_q,
                    timestep=step_t,
                    ref_latents=[ref_q],
                    ref_pixels=[px_inf_qi],
                )
        assert call_counter["n"] == 2
        assert qi._step_ref_select_cache is None

        # ── 4. Mixed [px, None] cache hit & [None] empty-tasks cache clear + weakref release ──
        call_counter["n"] = 0
        ref_q2 = torch.randn(1, 16, 4, 4)
        px_mix = torch.from_numpy(fg_np.copy())
        wref_mix = weakref.ref(px_mix)
        m_mix1, s_mix1 = qi._resolve_step_ref_select_options(refs=[ref_q, ref_q2], ref_pixels=[px_mix, None])
        m_mix2, s_mix2 = qi._resolve_step_ref_select_options(refs=[ref_q, ref_q2], ref_pixels=[px_mix, None])
        assert call_counter["n"] == 1
        assert m_mix1 == m_mix2 and s_mix1 == s_mix2
        assert m_mix1 is not None and m_mix1[0] is not None and m_mix1[1] is None
        del px_mix
        gc.collect()
        assert wref_mix() is not None
        # All-None ref_pixels hits `if not tasks:` -> clears cache and releases strong ref
        assert qi._resolve_step_ref_select_options(refs=[ref_q], ref_pixels=[None]) == (None, None)
        assert qi._step_ref_select_cache is None
        gc.collect()
        assert wref_mix() is None

        # ── 5. model.unload_vram() & model.to("meta") clear cache and release strong refs ──
        px_unload = torch.from_numpy(fg_np.copy())
        wref_unload = weakref.ref(px_unload)
        qi._resolve_step_ref_select_options(refs=[ref_q], ref_pixels=[px_unload])
        del px_unload
        gc.collect()
        assert wref_unload() is not None
        qi.unload_vram()
        assert qi._step_ref_select_cache is None
        gc.collect()
        assert wref_unload() is None

        px_meta_clear = torch.from_numpy(fg_np.copy())
        wref_meta_clear = weakref.ref(px_meta_clear)
        qi._resolve_step_ref_select_options(refs=[ref_q], ref_pixels=[px_meta_clear])
        del px_meta_clear
        gc.collect()
        assert wref_meta_clear() is not None
        qi.to("meta")
        assert qi._step_ref_select_cache is None
        gc.collect()
        assert wref_meta_clear() is None
        qi.to("cpu")

        # ── 6. cfg.custom_masks is not None with ref_pixels forces cache bypass & clears prior cache ──
        call_counter["n"] = 0
        px_prior = torch.from_numpy(fg_np.copy())
        wref_prior = weakref.ref(px_prior)
        qi._resolve_step_ref_select_options(refs=[ref_q], ref_pixels=[px_prior])
        assert qi._step_ref_select_cache is not None
        del px_prior
        gc.collect()
        assert wref_prior() is not None
        # Directly swap internal config to verify _resolve_step_ref_select_options itself clears old cache
        qi._condition_select_config = ConditionSelectConfig(
            enabled=True,
            provider="native_mb",
            custom_masks=[[True, False] * 8],
        )
        qi._resolve_step_ref_select_options(refs=[ref_q], ref_pixels=[px_q])
        assert qi._step_ref_select_cache is None
        gc.collect()
        assert wref_prior() is None
        qi._resolve_step_ref_select_options(refs=[ref_q], ref_pixels=[px_q])
        assert call_counter["n"] == 3  # 1 prior + 2 uncached calls when custom_masks is set

        # ── 7. Non-contiguous permute, slice view, and expand view invalidate on parent base.mul_(0.5) ──
        qi.set_condition_select(
            ConditionSelectConfig(enabled=True, mode="threshold", tau_r=1.0, image_tau_r=1.5)
        )
        # (a) non-contiguous permute [H, W, 3] -> [3, H, W]
        call_counter["n"] = 0
        base_perm = torch.from_numpy(fg_np.copy())
        view_perm = base_perm.permute(2, 0, 1)
        assert not view_perm.is_contiguous()
        qi._resolve_step_ref_select_options(refs=[ref_q], ref_pixels=[view_perm])
        qi._resolve_step_ref_select_options(refs=[ref_q], ref_pixels=[view_perm])
        assert call_counter["n"] == 1
        base_perm.mul_(0.5)
        qi._resolve_step_ref_select_options(refs=[ref_q], ref_pixels=[view_perm])
        assert call_counter["n"] == 2

        # (b) slice view base[0:1] -> [1, H, W, 3]
        call_counter["n"] = 0
        base_slice = torch.from_numpy(np.stack([fg_np, fg_np], axis=0).copy())
        view_slice = base_slice[0:1]
        qi._resolve_step_ref_select_options(refs=[ref_q], ref_pixels=[view_slice])
        qi._resolve_step_ref_select_options(refs=[ref_q], ref_pixels=[view_slice])
        assert call_counter["n"] == 1
        base_slice.mul_(0.5)
        qi._resolve_step_ref_select_options(refs=[ref_q], ref_pixels=[view_slice])
        assert call_counter["n"] == 2

        # (c) expand view [H, W, 1] -> [H, W, 3]
        call_counter["n"] = 0
        base_exp = torch.from_numpy(fg_np[..., :1].copy())
        view_exp = base_exp.expand(128, 128, 3)
        qi._resolve_step_ref_select_options(refs=[ref_q], ref_pixels=[view_exp])
        qi._resolve_step_ref_select_options(refs=[ref_q], ref_pixels=[view_exp])
        assert call_counter["n"] == 1
        base_exp.mul_(0.5)
        qi._resolve_step_ref_select_options(refs=[ref_q], ref_pixels=[view_exp])
        assert call_counter["n"] == 2
    finally:
        qi.close()

    # Verify MOSS-Image forward() also handles inference_mode ref_pixels cleanly with zero crash
    call_counter["n"] = 0
    moss2_h = QFEngineHandle.create(fake_qf_lib, weights_path="moss.st", create_cfg={"model_arch": "moss_image"})
    moss2 = QuantFuncMOSSImageTransformer2DModel(handle=moss2_h, config=moss_cfg, lib=fake_qf_lib)
    try:
        moss2.set_condition_select(ConditionSelectConfig(enabled=True, mode="priority", target_drop_ratio=0.5))
        with torch.inference_mode():
            px_inf_m = torch.from_numpy(fg_np.copy())
            for step_t in (0.8, 0.4):
                moss2(
                    torch.randn(1, 128, 4, 4),
                    encoder_hidden_states=torch.randn(1, 8, 64),
                    timestep=step_t,
                    ref_latents=[torch.randn(1, 128, 4, 4)],
                    ref_pixels=[px_inf_m],
                )
        assert call_counter["n"] == 2
        assert moss2._step_ref_select_cache is None
    finally:
        moss2.close()


# ── P4 (U19-U24): native_mb PyTorch/CPU Parity, VRAM Cap, Bounded Digest LRU & OFF Bypass ──


class _MockCudaTensor:
    """Pure-CPU duck-typed CUDA tensor proxy for verifying CUDA digest & zero-copy paths without GPU."""

    def __init__(self, inner: torch.Tensor, *, copy_log: list[int] | None = None) -> None:
        self._inner = inner
        self._copy_log = copy_log
        self.device = SimpleNamespace(type="cuda", index=0)

    @property
    def shape(self) -> torch.Size:
        return self._inner.shape

    @property
    def ndim(self) -> int:
        return self._inner.ndim

    @property
    def dtype(self) -> torch.dtype:
        return self._inner.dtype

    def numel(self) -> int:
        return int(self._inner.numel())

    def element_size(self) -> int:
        return int(self._inner.element_size())

    def is_contiguous(self) -> bool:
        return bool(self._inner.is_contiguous())

    def detach(self) -> _MockCudaTensor:
        return _MockCudaTensor(self._inner.detach(), copy_log=self._copy_log)

    def permute(self, *dims: int) -> _MockCudaTensor:
        return _MockCudaTensor(self._inner.permute(*dims), copy_log=self._copy_log)

    def unsqueeze(self, dim: int) -> _MockCudaTensor:
        return _MockCudaTensor(self._inner.unsqueeze(dim), copy_log=self._copy_log)

    def __getitem__(self, idx: Any) -> _MockCudaTensor:
        return _MockCudaTensor(self._inner[idx], copy_log=self._copy_log)

    def contiguous(self) -> _MockCudaTensor:
        c = self._inner.contiguous()
        if self._copy_log is not None:
            self._copy_log.append(int(c.numel()) * int(c.element_size()))
        return _MockCudaTensor(c, copy_log=self._copy_log)

    def reshape(self, *shape: int) -> _MockCudaTensor:
        return _MockCudaTensor(self._inner.reshape(*shape), copy_log=self._copy_log)

    def view(self, *args: Any) -> _MockCudaTensor:
        return _MockCudaTensor(self._inner.view(*args), copy_log=self._copy_log)

    def to(self, *args: Any, **kwargs: Any) -> Any:
        target = args[0] if args else kwargs.get("device")
        if str(target) == "cpu":
            return self._inner
        return _MockCudaTensor(self._inner.to(*args, **kwargs), copy_log=self._copy_log)

    def min(self) -> Any:
        return self._inner.min()

    def max(self) -> Any:
        return self._inner.max()

    def numpy(self) -> np.ndarray:
        return self._inner.numpy()


def test_native_mb_torch_cpu_parity_zero_copy_and_edges(monkeypatch: pytest.MonkeyPatch) -> None:
    """U19 & U20: PyTorch vectorized path matches NumPy CPU (<=1e-4, >=99.9% mask) across all edges & zero-copy."""
    providers_mod.clear_native_mb_cache()
    mb = NativeMacroblockProvider()
    rng = np.random.default_rng(2026)

    def _compare_torch_vs_cpu(
        pixels_t: torch.Tensor,
        orig_grid: tuple[int, int, int],
        *,
        is_video: bool,
        cfg: ConditionSelectConfig,
        b_chunk: int = 2,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        t_tok, h_tok, w_tok = orig_grid
        frames_t, orig_h, orig_w = providers_mod._normalize_tensor_thwc(pixels_t, is_video=is_video)
        scale_t = providers_mod._scan_scale_mode_torch(frames_t)
        res_torch = providers_mod._compute_signals_torch(
            frames_t,
            scale_mode=scale_t,
            h_tok=h_tok,
            w_tok=w_tok,
            is_video=is_video,
            config=cfg,
            device=torch.device("cpu"),
            b_chunk=b_chunk,
        )
        assert res_torch is not None
        m_torch, r_torch, s_torch = res_torch

        # Reference CPU NumPy path
        luma_ref, ref_h, ref_w = providers_mod._extract_luma_frames(pixels_t.detach().cpu().numpy(), is_video=is_video)
        assert (ref_h, ref_w) == (orig_h, orig_w)
        luma_pad_ref = providers_mod._pad_luma_for_grid(luma_ref, h_tok, w_tok)
        m_cpu, r_cpu, s_cpu = mb._compute_signals(luma_pad_ref, is_video=is_video, config=cfg)

        groups = providers_mod._build_frame_groups(int(frames_t.shape[0]), t_tok, None)
        tm_t, tr_t = providers_mod._aggregate_macroblocks_to_tokens(
            m_torch, r_torch, s_torch, orig_grid=orig_grid, frame_groups=groups
        )
        tm_c, tr_c = providers_mod._aggregate_macroblocks_to_tokens(
            m_cpu, r_cpu, s_cpu, orig_grid=orig_grid, frame_groups=groups
        )
        assert float(np.max(np.abs(tm_t - tm_c))) <= 1e-4
        assert float(np.max(np.abs(tr_t - tr_c))) <= 1e-4

        tau_m, tau_r = rescale_thresholds(
            orig_h,
            orig_w,
            cfg.tau_m,
            cfg.tau_r if is_video else cfg.image_tau_r,
            residual_short_side=None if is_video else 1024,
        )
        k_t = providers_mod._select_keep_mask_1d(tm_t.reshape(-1), tr_t.reshape(-1), tau_m=tau_m, tau_r=tau_r, config=cfg)
        k_c = providers_mod._select_keep_mask_1d(tm_c.reshape(-1), tr_c.reshape(-1), tau_m=tau_m, tau_r=tau_r, config=cfg)
        agree = float(np.mean(k_t == k_c))
        assert agree >= 0.999, f"keep_mask parity {agree:.4f} < 0.999"
        return m_torch, r_torch, m_cpu, r_cpu

    cfg_default = ConditionSelectConfig(enabled=True, mode="threshold", tau_m=5.0, tau_r=1.0)
    tf32_before = torch.backends.cuda.matmul.allow_tf32

    # 1. T=1 single textured image (128x128)
    img_t = torch.from_numpy(_make_textured_quadrant_image(128, 128, noise_amp=0.5))
    _compare_torch_vs_cpu(img_t, (1, 4, 4), is_video=False, cfg=cfg_default)

    # 2. T=9 translating + noisy video (128x128)
    vid9 = _make_translating_video(9, 128, 128)
    vid9 += rng.uniform(-3.0, 3.0, size=vid9.shape).astype(np.float32)
    vid9 = np.clip(vid9, 0.0, 255.0)
    _compare_torch_vs_cpu(torch.from_numpy(vid9), (3, 4, 4), is_video=True, cfg=cfg_default, b_chunk=3)

    # 3. Non-16-divisible 250x190 video (T=5)
    vid_odd = rng.uniform(0.0, 255.0, size=(5, 250, 190, 3)).astype(np.float32)
    _compare_torch_vs_cpu(torch.from_numpy(vid_odd), (2, 8, 6), is_video=True, cfg=cfg_default, b_chunk=2)

    # 4. Tiny frames where h==1 or pad >= h (1x1, 2x2, 8x8, 2x20) -> replicate fallback parity without crash
    for h_small, w_small in ((1, 1), (2, 2), (8, 8), (2, 20)):
        tiny_vid = torch.from_numpy(rng.uniform(0.0, 255.0, size=(3, h_small, w_small, 3)).astype(np.float32))
        _compare_torch_vs_cpu(tiny_vid, (2, 1, 1), is_video=True, cfg=cfg_default, b_chunk=2)

    # 5. Static SKIP video -> exact all-zero motion/residual parity
    static_t = torch.from_numpy(_make_static_video(9, 128, 128, noise_amp=1.0))
    m_st_t, r_st_t, m_st_c, r_st_c = _compare_torch_vs_cpu(static_t, (3, 4, 4), is_video=True, cfg=cfg_default, b_chunk=2)
    assert float(m_st_t[1:].max()) == 0.0 and float(r_st_t[1:].max()) == 0.0
    assert float(m_st_c[1:].max()) == 0.0 and float(r_st_c[1:].max()) == 0.0

    # 6. Periodic checkerboard equal-SAD tie-breaking (strict `<` vs `mv_bias`)
    yy, xx = np.indices((64, 64))
    checker = np.where((((yy // 4) + (xx // 4)) % 2) > 0, 240.0, 20.0).astype(np.float32)
    checker_vid = np.stack([checker, np.roll(checker, shift=8, axis=1)], axis=0)[..., None]
    checker_rgb = np.repeat(checker_vid, 3, axis=-1)
    m_chk_t, _, m_chk_c, _ = _compare_torch_vs_cpu(
        torch.from_numpy(checker_rgb), (2, 2, 2), is_video=True, cfg=cfg_default, b_chunk=1
    )
    assert np.array_equal(m_chk_t, m_chk_c)

    # 7. Cross-chunk global min/max scaling: chunk 0 in [0.0, 0.5], chunk 1 has 255.0 -> MUST use 0_255 globally!
    cross_vid = np.zeros((6, 64, 64, 3), dtype=np.float32)
    cross_vid[0, :32, :32, :] = 0.0
    cross_vid[1, :32, :32, :] = 0.5  # If scaled locally as [0,1], this would blow up to 127.5!
    cross_vid[2, :32, :32, :] = 0.25
    cross_vid[4, 16:48, 16:48, :] = 255.0
    cross_vid[5, 20:52, 20:52, :] = 200.0
    _compare_torch_vs_cpu(torch.from_numpy(cross_vid), (2, 2, 2), is_video=True, cfg=cfg_default, b_chunk=2)

    # Also test [-1, 1] global min_v triggered only in later chunk
    neg_vid = np.full((6, 64, 64, 3), 0.4, dtype=np.float32)
    neg_vid[1, :32, :32, :] = 0.8
    neg_vid[4, 16:48, 16:48, :] = -0.9
    _compare_torch_vs_cpu(torch.from_numpy(neg_vid), (2, 2, 2), is_video=True, cfg=cfg_default, b_chunk=2)

    # 8. DCT micro-batching multi-iteration parity (force 4096-block micro-batch over 8192 8x8 blocks)
    big_res = torch.from_numpy(rng.uniform(-50.0, 50.0, size=(2, 32, 32, 16, 16)).astype(np.float32))
    dct_c = torch.from_numpy(providers_mod._dct8_matrix())
    with monkeypatch.context() as mp_dct:
        mp_dct.setattr(providers_mod, "_DCT_MICRO_BATCH_BLOCKS", 4096)
        rt_big, st_big = providers_mod._dct_deadzone_energy_torch(big_res, 10.0, dct_c)
    for b_idx in range(2):
        rc_b, sc_b = providers_mod._dct_deadzone_energy(big_res[b_idx].numpy(), 10.0)
        # Per-pixel residual energy matches within <=1e-4 (raw 256-pixel sum matches within <=2 FP32 ULP at ~6600).
        assert float(np.max(np.abs(rt_big[b_idx].numpy() - rc_b))) / 256.0 <= 1e-4
        assert np.array_equal(st_big[b_idx].numpy(), sc_b)

    # Global allow_tf32 must NEVER be mutated
    assert torch.backends.cuda.matmul.allow_tf32 == tf32_before

    # 9. Zero-copy torch.Tensor RGBA & BF16 path: _to_numpy_array MUST be called 0 times!
    orig_to_np = providers_mod._to_numpy_array
    to_np_calls = [0]

    def _spy_to_np(*args: Any, **kwargs: Any) -> Any:
        to_np_calls[0] += 1
        return orig_to_np(*args, **kwargs)

    monkeypatch.setattr(providers_mod, "_to_numpy_array", _spy_to_np)
    rgba_t = torch.cat([img_t, torch.full((128, 128, 1), 127.0)], dim=-1)  # [128, 128, 4]
    bf16_t = (img_t / 255.0).to(dtype=torch.bfloat16)
    ent_rgba = mb.compute_entry(rgba_t, cond_index=0, orig_grid=(1, 4, 4), config=cfg_default)
    ent_bf16 = mb.compute_entry(bf16_t, cond_index=0, orig_grid=(1, 4, 4), config=cfg_default)
    assert to_np_calls[0] == 0, f"torch.Tensor path must never call _to_numpy_array, got {to_np_calls[0]} calls"
    assert ent_rgba.kept_tokens >= 1 and ent_bf16.kept_tokens >= 1

    # ── U20 Mutation Arms (REAL exec() production-source mutations) ──
    # M-U20(a): Scaling chunk 0 locally without global min/max scan breaks cross_vid parity (>10.0 error -> RED)
    frames_cross, _, _ = providers_mod._normalize_tensor_thwc(torch.from_numpy(cross_vid), is_video=True)
    bad_local_scale = providers_mod._scan_scale_mode_torch(frames_cross[:2])
    assert bad_local_scale == "0_1"  # Wrong local scale for chunk 0!
    assert providers_mod._scan_scale_mode_torch(frames_cross) == "0_255"  # True global scale!
    bad_res = providers_mod._compute_signals_torch(
        frames_cross[:2],
        scale_mode=bad_local_scale,
        h_tok=2,
        w_tok=2,
        is_video=True,
        config=cfg_default,
        device=torch.device("cpu"),
        b_chunk=2,
    )
    good_res = providers_mod._compute_signals_torch(
        frames_cross,
        scale_mode="0_255",
        h_tok=2,
        w_tok=2,
        is_video=True,
        config=cfg_default,
        device=torch.device("cpu"),
        b_chunk=2,
    )
    assert bad_res is not None and good_res is not None
    assert float(np.max(np.abs(bad_res[1][1] - good_res[1][1]))) > 10.0

    # M-U20(b): REAL exec() production-source mutation flipping strict `<` -> `<=` in
    # _compute_inter_macroblock_signals_torch on an ASYMMETRIC equal-half-res-cost tie input!
    # At y=16..32, dy=-8 (ref[8:24]) and dy=+8 (ref[24:40]) are disjoint with IDENTICAL 2x2 averages
    # (top-half 200, bottom-half 50 -> exact Stage-1 tie in SAD & mv_bias!), while dy=0 is inverted (huge SAD).
    # At full-res, dy=-8 matches cur's high-frequency pattern (0 residual), whereas dy=+8 is flat per-half (>5000).
    hi_top = torch.tensor([[250.0, 150.0], [150.0, 250.0]], dtype=torch.float32).repeat(4, 8)
    hi_bot = torch.tensor([[100.0, 0.0], [0.0, 100.0]], dtype=torch.float32).repeat(4, 8)
    pat_hi = torch.cat([hi_top, hi_bot], dim=0)
    pat_flat = torch.cat([torch.full((8, 16), 200.0), torch.full((8, 16), 50.0)], dim=0)
    asym_ref = torch.full((1, 64, 64), 125.0, dtype=torch.float32)
    asym_cur = torch.full((1, 64, 64), 125.0, dtype=torch.float32)
    asym_cur[0, 16:32, 16:32] = pat_hi
    asym_ref[0, 8:24, 16:32] = pat_hi
    asym_ref[0, 24:40, 16:32] = pat_flat

    m_prod_as, r_prod_as, _ = providers_mod._compute_inter_macroblock_signals_torch(
        asym_cur, asym_ref, skip_sad=1.0, intra_deadzone=8.0, dct_c=dct_c
    )
    m_cpu_as, r_cpu_as, _ = providers_mod._compute_inter_macroblock_signals(
        asym_cur[0].numpy(), asym_ref[0].numpy(), skip_sad=1.0, intra_deadzone=8.0
    )
    assert float(m_prod_as[0, 1, 1].item()) == float(m_cpu_as[1, 1]) == 64.0
    assert float(r_prod_as[0, 1, 1].item()) == float(r_cpu_as[1, 1]) == 0.0

    inter_src = textwrap.dedent(inspect.getsource(providers_mod._compute_inter_macroblock_signals_torch))
    assert "better = row_min_cost < best_cost" in inter_src
    assert "better_h = min_cost_h < best_cost" in inter_src
    mut_inter_src = (
        inter_src.replace("def _compute_inter_macroblock_signals_torch", "def _mut_inter_le", 1)
        .replace("better = row_min_cost < best_cost", "better = row_min_cost <= best_cost", 1)
        .replace("better_h = min_cost_h < best_cost", "better_h = min_cost_h <= best_cost", 1)
    )
    assert mut_inter_src != inter_src
    mut_ns: dict[str, Any] = {}
    exec(mut_inter_src, providers_mod.__dict__, mut_ns)
    _, r_mut_as, _ = mut_ns["_mut_inter_le"](asym_cur, asym_ref, skip_sad=1.0, intra_deadzone=8.0, dct_c=dct_c)
    assert float(r_mut_as[0, 1, 1].item()) > 5000.0
    with pytest.raises(AssertionError):
        assert float(np.max(np.abs(r_mut_as[0].numpy() - r_cpu_as))) / 256.0 <= 1e-4

    # M-U20(c): REAL exec() production-source mutation bypassing zero-copy tensor normalization in
    # NativeMacroblockProvider._compute_token_scores_np forces _to_numpy_array > 0 -> turns zero-copy RED!
    scores_src = textwrap.dedent(inspect.getsource(NativeMacroblockProvider._compute_token_scores_np))
    assert "if is_tensor:" in scores_src
    mut_scores_src = scores_src.replace(
        "def _compute_token_scores_np", "def _mut_compute_token_scores_np", 1
    ).replace("if is_tensor:", "if False:", 1)
    assert mut_scores_src != scores_src
    exec(mut_scores_src, providers_mod.__dict__, mut_ns)
    providers_mod.clear_native_mb_cache()
    to_np_calls[0] = 0
    mut_ns["_mut_compute_token_scores_np"](
        mb,
        rgba_t,
        orig_grid=(1, 4, 4),
        config=cfg_default,
        is_video=False,
        temporal_grid=None,
    )
    assert to_np_calls[0] > 0
    with pytest.raises(AssertionError):
        assert to_np_calls[0] == 0


def test_native_mb_device_env_vram_cap_4k_oom_and_empty_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """U21: QF_COND_SELECT_DEVICE 3-state, <=128 MiB cap, 4K CPU fallback, mocked OOM & unconditional empty_cache."""
    providers_mod.clear_native_mb_cache()
    mb = NativeMacroblockProvider()
    cfg = ConditionSelectConfig(enabled=True, mode="threshold")
    sample_t = torch.from_numpy(_make_translating_video(5, 128, 128))

    # 1. Mock CUDA environment to test device selection & VRAM budget math strictly on CPU.
    free_vram_box = [24 * (1 << 30)]
    empty_cache_calls = [0]

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev=0: (free_vram_box[0], 24 * (1 << 30)))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: empty_cache_calls.__setitem__(0, empty_cache_calls[0] + 1))

    # QF_COND_SELECT_DEVICE="cpu" forces CPU fallback even with 24 GiB free VRAM
    monkeypatch.setenv("QF_COND_SELECT_DEVICE", "cpu")
    assert providers_mod._select_gpu_execution(248, 1152, 896, sample_t) == (None, 0)

    # QF_COND_SELECT_DEVICE="auto" & "cuda" & invalid (falls back to auto) on 1152x896 with 24 GiB free -> B_chunk=4
    for env_val in ("auto", "cuda", "invalid_value"):
        monkeypatch.setenv("QF_COND_SELECT_DEVICE", env_val)
        dev, b_chunk = providers_mod._select_gpu_execution(248, 1152, 896, sample_t)
        assert dev is not None and dev.type == "cuda"
        assert b_chunk == 4
        assert b_chunk * 6 * (1152 * 896 * 4) <= 128 * 1024 * 1024

    # 4K 3840x2160: 6 * (3840*2160*4) = 189.84 MiB > 128 MiB -> MUST fall back to CPU under BOTH auto & cuda!
    for env_val in ("auto", "cuda"):
        monkeypatch.setenv("QF_COND_SELECT_DEVICE", env_val)
        assert providers_mod._select_gpu_execution(10, 3840, 2160, sample_t) == (None, 0)

    # Low free VRAM (< 256 MiB) -> automatic CPU fallback
    free_vram_box[0] = 200 * 1024 * 1024
    monkeypatch.setenv("QF_COND_SELECT_DEVICE", "auto")
    assert providers_mod._select_gpu_execution(10, 128, 128, sample_t) == (None, 0)

    # Single frame exceeds min(96 MiB, free_vram * 0.25) -> raw_chunk == 0 -> NEVER clamp up to 1!
    free_vram_box[0] = 300 * 1024 * 1024  # 25% = 75 MiB; 2560x1440 => 6 * 14.06 MiB = 84.38 MiB > 75 MiB
    assert providers_mod._select_gpu_execution(10, 2560, 1440, sample_t) == (None, 0)

    # 2. Mocked CUDA OOM auto-halve (b_chunk=4 -> 2 -> 1) + full OOM fallback to CPU + finally empty_cache()
    free_vram_box[0] = 24 * (1 << 30)
    monkeypatch.setenv("QF_COND_SELECT_DEVICE", "auto")
    attempted_batches: list[int] = []

    def _oom_then_succeed(cur_batch: Any, ref_batch: Any, **kwargs: Any) -> tuple[Any, Any, Any]:
        b = int(cur_batch.shape[0])
        attempted_batches.append(b)
        if b > 1:
            raise RuntimeError("CUDA out of memory while testing auto-halve")
        return providers_mod._compute_inter_macroblock_signals_torch(cur_batch, ref_batch, **kwargs)

    # Route _frame_to_padded_luma_torch onto CPU while simulating a cuda device tag on _compute_signals_torch
    orig_frame_luma = providers_mod._frame_to_padded_luma_torch
    orig_dct8 = providers_mod._dct8_matrix

    class _FakeCudaDevice:
        type = "cuda"
        index = 0

    # Test auto-halve inside _compute_signals_torch: patch torch.Tensor.to only for FakeCudaDevice via wrapper
    def _mock_frame_on_cpu(frames_thwc: Any, t_idx: int, scale_mode: str, h_tok: int, w_tok: int, _dev: Any) -> Any:
        return orig_frame_luma(frames_thwc, t_idx, scale_mode, h_tok, w_tok, torch.device("cpu"))

    def _mock_slice_on_cpu(
        frames_thwc: Any,
        start: int,
        end: int,
        scale_mode: str,
        h_tok: int,
        w_tok: int,
        h_pad: int,
        w_pad: int,
        _dev: Any,
    ) -> Any:
        out = torch.empty((end - start, h_pad, w_pad), dtype=torch.float32)
        for off, idx in enumerate(range(start, end)):
            out[off] = orig_frame_luma(frames_thwc, idx, scale_mode, h_tok, w_tok, torch.device("cpu"))
        return out

    # Use a real CPU device for tensor ops while simulating cuda_used=True through a subclassed helper spy
    orig_from_numpy = torch.from_numpy

    def _from_np_ignore_cuda(arr: Any) -> Any:
        t = orig_from_numpy(arr)

        class _ProxyC:
            def to(self, device: Any = None, dtype: Any = None) -> torch.Tensor:
                _ = device
                return t.to(dtype=dtype) if dtype is not None else t

        if arr is orig_dct8():
            return _ProxyC()
        return t

    monkeypatch.setattr(providers_mod, "_frame_to_padded_luma_torch", _mock_frame_on_cpu)
    monkeypatch.setattr(providers_mod, "_frames_slice_to_padded_luma_torch", _mock_slice_on_cpu)
    monkeypatch.setattr(torch, "from_numpy", _from_np_ignore_cuda)

    orig_inter_torch = providers_mod._compute_inter_macroblock_signals_torch
    monkeypatch.setattr(
        providers_mod,
        "_compute_inter_macroblock_signals_torch",
        lambda cb, rb, **kw: (
            attempted_batches.append(int(cb.shape[0])),
            (_ for _ in ()).throw(RuntimeError("CUDA out of memory"))
            if int(cb.shape[0]) > 1
            else orig_inter_torch(cb, rb, **kw),
        )[1],
    )

    frames_v, _, _ = providers_mod._normalize_tensor_thwc(sample_t, is_video=True)
    empty_cache_calls[0] = 0
    res_halved = providers_mod._compute_signals_torch(
        frames_v,
        scale_mode="0_255",
        h_tok=4,
        w_tok=4,
        is_video=True,
        config=cfg,
        device=_FakeCudaDevice(),
        b_chunk=4,
    )
    assert res_halved is not None
    # Verified auto-halving sequence: 4 -> 2 -> 1 -> 1 -> 1 -> 1
    assert attempted_batches[:3] == [4, 2, 1]
    assert empty_cache_calls[0] >= 3  # OOM retries + unconditional finally empty_cache()!

    # Now force OOM even at b_chunk == 1 -> _compute_signals_torch returns None AND finally calls empty_cache(),
    # and NativeMacroblockProvider falls back transparently to optimized CPU!
    monkeypatch.setattr(
        providers_mod,
        "_compute_inter_macroblock_signals_torch",
        lambda cb, rb, **kw: (_ for _ in ()).throw(RuntimeError("CUDA out of memory at b=1")),
    )
    empty_cache_calls[0] = 0
    res_oom = providers_mod._compute_signals_torch(
        frames_v,
        scale_mode="0_255",
        h_tok=4,
        w_tok=4,
        is_video=True,
        config=cfg,
        device=_FakeCudaDevice(),
        b_chunk=2,
    )
    assert res_oom is None
    assert empty_cache_calls[0] >= 2

    # End-to-end provider fallback after GPU OOM returns exact CPU result
    monkeypatch.setattr(providers_mod, "_select_gpu_execution", lambda *a, **kw: (_FakeCudaDevice(), 2))
    cpu_calls = [0]
    orig_cpu_sig = mb._compute_signals

    def _spy_cpu_sig(*args: Any, **kwargs: Any) -> tuple[Any, Any, Any]:
        cpu_calls[0] += 1
        return orig_cpu_sig(*args, **kwargs)

    monkeypatch.setattr(mb, "_compute_signals", _spy_cpu_sig)
    empty_cache_calls[0] = 0
    ent_fallback = mb.compute_entry(sample_t, cond_index=0, orig_grid=(2, 4, 4), config=cfg, is_video=True)
    assert ent_fallback.kept_tokens >= 1
    assert cpu_calls[0] == 1
    assert empty_cache_calls[0] >= 1

    # 3. ExactPeakTracker (TorchDispatchMode): 2560x1440 (b_chunk=1) and 2048x2048 (b_chunk=1)
    # MUST stay strictly <= 128 MiB across FULL Intra (DC/V/H/Planar + DCT) and Inter (71-pt + DCT)
    # with 0 B live residual storage after return!
    from torch.utils._python_dispatch import TorchDispatchMode

    class _ExactPeakTracker(TorchDispatchMode):
        def __init__(self, exclude_ptrs: set[int]) -> None:
            super().__init__()
            self._exclude = exclude_ptrs
            self._live: dict[int, int] = {}
            self.cur_bytes = 0
            self.peak_bytes = 0

        def _track(self, obj: Any) -> None:
            if isinstance(obj, torch.Tensor):
                st = obj.untyped_storage()
                ptr = int(st.data_ptr())
                nbytes = int(st.nbytes())
                if ptr == 0 or nbytes == 0 or ptr in self._exclude or ptr in self._live:
                    return
                self._live[ptr] = nbytes
                self.cur_bytes += nbytes
                if self.cur_bytes > self.peak_bytes:
                    self.peak_bytes = self.cur_bytes

                def _on_free(p_key: int = ptr, nb: int = nbytes) -> None:
                    if p_key in self._live:
                        del self._live[p_key]
                        self.cur_bytes -= nb

                weakref.finalize(st, _on_free)
            elif isinstance(obj, tuple | list):
                for item in obj:
                    self._track(item)

        def __torch_dispatch__(self, func: Any, types: Any, args: tuple[Any, ...] = (), kwargs: Any = None) -> Any:
            res = func(*args, **(kwargs or {}))
            self._track(res)
            return res

    # Restore all prior monkeypatches before exact peak measurement on real production helpers.
    monkeypatch.undo()

    rng_peak = np.random.default_rng(77)
    for peak_h, peak_w, peak_grid in ((1440, 2560, (2, 45, 80)), (2048, 2048, (2, 64, 64))):
        fr0 = rng_peak.integers(0, 256, size=(peak_h, peak_w, 3), dtype=np.uint8)
        fr1 = np.roll(np.roll(fr0, shift=5, axis=0), shift=-7, axis=1)
        vid_peak = torch.from_numpy(np.stack([fr0, fr1], axis=0))
        ft_peak, _, _ = providers_mod._normalize_tensor_thwc(vid_peak, is_video=True)
        tracker = _ExactPeakTracker({int(vid_peak.untyped_storage().data_ptr())})
        with tracker:
            res_peak = providers_mod._compute_signals_torch(
                ft_peak,
                scale_mode="u8",
                h_tok=peak_grid[1],
                w_tok=peak_grid[2],
                is_video=True,
                config=cfg,
                device=torch.device("cpu"),
                b_chunk=1,
            )
        gc.collect()
        assert res_peak is not None
        assert float(res_peak[2][1].mean()) < 0.5  # Confirmed active Inter search (not zero-skip shortcut)
        assert tracker.peak_bytes <= 128 * 1024 * 1024, (
            f"{peak_w}x{peak_h} peak {tracker.peak_bytes / (1024 * 1024):.2f} MiB > 128 MiB"
        )
        assert tracker.cur_bytes == 0, f"{peak_w}x{peak_h} leaked {tracker.cur_bytes} B after return"

    # 4. Non-contiguous CUDA (_MockCudaTensor) MUST trigger empty_cache >= 1 on BOTH CPU fallback AND LRU hit,
    #    and CUDA float64 scan MUST trigger empty_cache >= 1 (including on NaN/Inf error)!
    providers_mod.clear_native_mb_cache()
    empty_cache_calls[0] = 0
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: empty_cache_calls.__setitem__(0, empty_cache_calls[0] + 1))
    monkeypatch.setenv("QF_COND_SELECT_DEVICE", "cpu")
    cpu_calls[0] = 0
    monkeypatch.setattr(mb, "_compute_signals", _spy_cpu_sig)

    rgba_nc_cpu = torch.randint(0, 255, (4, 48, 48, 4), dtype=torch.uint8).to(dtype=torch.float32)[..., :3]
    assert not rgba_nc_cpu.is_contiguous()
    cuda_nc_proxy = _MockCudaTensor(rgba_nc_cpu)

    # First call: CPU fallback on non-contiguous CUDA input -> digest + scan + CPU fallback -> empty_cache >= 1
    ent_nc_1 = mb.compute_entry(cuda_nc_proxy, cond_index=0, orig_grid=(2, 2, 2), config=cfg, is_video=True)
    assert ent_nc_1.kept_tokens >= 1
    assert cpu_calls[0] == 1
    assert empty_cache_calls[0] >= 1

    # Second call: LRU HIT on non-contiguous CUDA input -> 0 recomputes, digest still clears CUDA tmp -> empty_cache >= 1
    empty_cache_calls[0] = 0
    ent_nc_2 = mb.compute_entry(cuda_nc_proxy, cond_index=0, orig_grid=(2, 2, 2), config=cfg, is_video=True)
    assert ent_nc_2.keep_mask == ent_nc_1.keep_mask
    assert cpu_calls[0] == 1
    assert empty_cache_calls[0] >= 1

    # Multi-slice (>64 MiB path) non-contiguous CUDA digest raising mid-way (on slice 2) MUST still call empty_cache!
    class _FailSecondSliceCuda(_MockCudaTensor):
        def __init__(self, inner: torch.Tensor, counter: list[int]) -> None:
            super().__init__(inner)
            self._counter = counter

        def __getitem__(self, idx: Any) -> _FailSecondSliceCuda:
            return _FailSecondSliceCuda(self._inner[idx], self._counter)

        def contiguous(self) -> _MockCudaTensor:
            self._counter[0] += 1
            if self._counter[0] >= 2:
                raise RuntimeError("mid-digest simulated CUDA fault")
            return super().contiguous()

    with monkeypatch.context() as mp_fail:
        mp_fail.setattr(providers_mod, "_DIGEST_DIRECT_MAX_BYTES", 16 * 1024)
        mp_fail.setattr(providers_mod, "_DIGEST_PAR_SLICE_BYTES", 8 * 1024)
        empty_cache_calls[0] = 0
        with pytest.raises(RuntimeError, match="mid-digest"):
            providers_mod._compute_pixels_content_digest(_FailSecondSliceCuda(rgba_nc_cpu, [0]))
        assert empty_cache_calls[0] >= 1

    # CUDA float64 scan -> finite + NaN rejection BOTH call empty_cache >= 1!
    f64_cuda = _MockCudaTensor(torch.full((2, 16, 16, 3), 0.5, dtype=torch.float64))
    empty_cache_calls[0] = 0
    assert providers_mod._scan_scale_mode_torch(f64_cuda) == "0_1"
    assert empty_cache_calls[0] >= 1

    f64_nan = torch.full((2, 16, 16, 3), 0.5, dtype=torch.float64)
    f64_nan[1, 3, 3, 1] = float("nan")
    empty_cache_calls[0] = 0
    with pytest.raises(ValueError, match="NaN or Inf"):
        providers_mod._scan_scale_mode_torch(_MockCudaTensor(f64_nan))
    assert empty_cache_calls[0] >= 1

    # 5. Edge coverage: int_clip dtype branch (torch + numpy) & _validate_orig_grid invalid inputs
    int16_t = torch.full((2, 16, 16, 3), 300, dtype=torch.int16)
    assert providers_mod._scan_scale_mode_torch(int16_t) == "int_clip"
    assert providers_mod._scan_scale_mode_np(int16_t.numpy()) == "int_clip"
    for bad_grid in ("1x2x3", (1, 2), (0, 2, 2), (1, -1, 2), (1, 1000, 1000)):
        with pytest.raises(ValueError, match="orig_grid"):
            providers_mod._validate_orig_grid(bad_grid)


def test_native_mb_bounded_digest_and_lru_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """U22 & U23: Bounded <=32 MiB digest (CPU/CUDA parity, RGBA non-contig, BF16/FP16), LRU hit/miss/evict/GC."""
    providers_mod.clear_native_mb_cache()
    monkeypatch.setenv("QF_COND_SELECT_DEVICE", "cpu")
    mb = NativeMacroblockProvider()
    cfg = ConditionSelectConfig(enabled=True, mode="threshold", tau_m=5.0, tau_r=1.0)

    # 1. LRU hit + clone isolation + config-change miss
    compute_calls = [0]
    orig_sig = mb._compute_signals

    def _spy_sig(*args: Any, **kwargs: Any) -> tuple[Any, Any, Any]:
        compute_calls[0] += 1
        return orig_sig(*args, **kwargs)

    monkeypatch.setattr(mb, "_compute_signals", _spy_sig)

    vid = torch.from_numpy(_make_translating_video(5, 128, 128).copy())
    m1, r1, hw1 = mb.compute_token_scores(vid, (2, 4, 4), config=cfg, is_video=True)
    m2, r2, hw2 = mb.compute_token_scores(vid, (2, 4, 4), config=cfg, is_video=True)
    assert compute_calls[0] == 1
    assert hw1 == hw2 == (128, 128)
    assert torch.equal(m1, m2) and torch.equal(r1, r2)

    # Clone isolation: mutating returned tensors MUST NOT corrupt cached values!
    orig_m1 = m1.clone()
    orig_r1 = r1.clone()
    m1.fill_(999.0)
    r1.fill_(888.0)
    m3, r3, _ = mb.compute_token_scores(vid, (2, 4, 4), config=cfg, is_video=True)
    assert compute_calls[0] == 1
    assert torch.equal(m3, orig_m1) and torch.equal(r3, orig_r1)

    # Signal-config change (skip_sad / video_intra_deadzone / orig_grid) -> cache MISS
    cfg_alt_sad = ConditionSelectConfig(enabled=True, mode="threshold", skip_sad=4.0)
    mb.compute_token_scores(vid, (2, 4, 4), config=cfg_alt_sad, is_video=True)
    assert compute_calls[0] == 2

    mb.compute_token_scores(vid, (2, 2, 2), config=cfg, is_video=True)
    assert compute_calls[0] == 3

    # 2. In-place 1-pixel mutation in middle frame (SAME data_ptr!) -> MUST miss on BOTH <=64 MiB & >64 MiB paths!
    ptr_before = vid.data_ptr()
    vid[2, 64, 64, 0] = float(vid[2, 64, 64, 0].item()) + 1.0
    assert vid.data_ptr() == ptr_before
    mb.compute_token_scores(vid, (2, 4, 4), config=cfg, is_video=True)
    assert compute_calls[0] == 4, "In-place mid-frame 1px mutation must miss direct blake2b LRU"

    # Force >64 MiB parallel zlib.crc32 path by lowering thresholds in monkeypatch
    with monkeypatch.context() as mp:
        mp.setattr(providers_mod, "_DIGEST_DIRECT_MAX_BYTES", 32 * 1024)
        mp.setattr(providers_mod, "_DIGEST_PAR_SLICE_BYTES", 8 * 1024)
        providers_mod.clear_native_mb_cache()
        compute_calls[0] = 0
        mb.compute_token_scores(vid, (2, 4, 4), config=cfg, is_video=True)
        mb.compute_token_scores(vid, (2, 4, 4), config=cfg, is_video=True)
        assert compute_calls[0] == 1
        vid[2, 64, 64, 1] = float(vid[2, 64, 64, 1].item()) + 1.0
        assert vid.data_ptr() == ptr_before
        mb.compute_token_scores(vid, (2, 4, 4), config=cfg, is_video=True)
        assert compute_calls[0] == 2, "In-place mid-frame 1px mutation must miss parallel zlib.crc32 LRU"

    # 3. Non-contiguous RGBA view t[..., :3], bfloat16, float16 + bounded <=32 MiB slice + CPU/CUDA digest parity!
    for dt in (torch.float32, torch.float16, torch.bfloat16, torch.uint8):
        base_rgba = torch.randint(0, 255, (6, 64, 64, 4), dtype=torch.uint8).to(dtype=dt)
        view_rgb = base_rgba[..., :3]
        assert not view_rgb.is_contiguous()
        contig_rgb = view_rgb.contiguous()

        copy_log_direct: list[int] = []
        cuda_proxy = _MockCudaTensor(view_rgb, copy_log=copy_log_direct)

        # Direct <=64 MiB path: CPU non-contig == CPU contig == mocked CUDA non-contig
        d_cpu_nc = providers_mod._compute_pixels_content_digest(view_rgb)
        d_cpu_c = providers_mod._compute_pixels_content_digest(contig_rgb)
        d_cuda_nc = providers_mod._compute_pixels_content_digest(cuda_proxy)
        assert d_cpu_nc == d_cpu_c == d_cuda_nc
        assert copy_log_direct and max(copy_log_direct) <= providers_mod._STREAM_SLICE_MAX_BYTES

        # Parallel >64 MiB crc32 path: CPU parallel == mocked CUDA sequential & slice cap respected!
        with monkeypatch.context() as mp:
            mp.setattr(providers_mod, "_DIGEST_DIRECT_MAX_BYTES", 16 * 1024)
            mp.setattr(providers_mod, "_DIGEST_PAR_SLICE_BYTES", 8 * 1024)
            copy_log_par: list[int] = []
            cuda_proxy_par = _MockCudaTensor(view_rgb, copy_log=copy_log_par)
            dp_cpu = providers_mod._compute_pixels_content_digest(view_rgb)
            dp_cuda = providers_mod._compute_pixels_content_digest(cuda_proxy_par)
            assert dp_cpu == dp_cuda
            assert copy_log_par and max(copy_log_par) <= 8 * 1024

    # 4. 16-entry LRU eviction + weakref GC (zero strong reference to input pixels!)
    providers_mod.clear_native_mb_cache()
    compute_calls[0] = 0
    first_img = torch.full((32, 32, 3), 10.0, dtype=torch.float32)
    last_img: torch.Tensor | None = None
    for idx in range(17):
        px_i = first_img if idx == 0 else torch.full((32, 32, 3), float(10 + idx * 5), dtype=torch.float32)
        last_img = px_i
        mb.compute_entry(px_i, cond_index=0, orig_grid=(1, 1, 1), config=cfg)
    assert len(providers_mod._NATIVE_MB_SCORE_CACHE) == 16
    assert compute_calls[0] == 17

    # Most recent entry (16th) hits; oldest entry (0th) was evicted and misses
    assert last_img is not None
    mb.compute_entry(last_img, cond_index=0, orig_grid=(1, 1, 1), config=cfg)
    assert compute_calls[0] == 17
    mb.compute_entry(first_img, cond_index=0, orig_grid=(1, 1, 1), config=cfg)
    assert compute_calls[0] == 18

    # Weakref check: LRU MUST NOT retain any strong reference to input pixels!
    ephemeral_px = torch.rand((32, 32, 3), dtype=torch.float32)
    wref = weakref.ref(ephemeral_px)
    mb.compute_entry(ephemeral_px, cond_index=0, orig_grid=(1, 1, 1), config=cfg)
    del ephemeral_px
    gc.collect()
    assert wref() is None, "LRU cache must not hold strong reference to input pixels"

    # ── U23 Mutation Arms ──
    # M-U23(a): Viewing non-contiguous RGBA slice directly as 1D uint8 without .contiguous() raises RuntimeError -> RED
    rgba_nc = torch.zeros((4, 32, 32, 4), dtype=torch.float32)[..., :3]
    assert not rgba_nc.is_contiguous()
    with pytest.raises(RuntimeError):
        _ = rgba_nc.view(torch.uint8).view(-1)
    with pytest.raises(RuntimeError):
        _ = rgba_nc.permute(0, 3, 1, 2).view(torch.uint8)

    # M-U23(b): Naive (id, data_ptr) key misses in-place mid-frame mutation (unlike our full-byte digest!)
    mut_vid = torch.zeros((5, 32, 32, 3), dtype=torch.float32)
    naive_before = (id(mut_vid), mut_vid.data_ptr(), tuple(mut_vid.shape))
    digest_before = providers_mod._compute_pixels_content_digest(mut_vid)
    mut_vid[2, 16, 16, 0] = 42.0
    naive_after = (id(mut_vid), mut_vid.data_ptr(), tuple(mut_vid.shape))
    digest_after = providers_mod._compute_pixels_content_digest(mut_vid)
    assert naive_before == naive_after  # Naive key fails to detect mutation!
    assert digest_before != digest_after  # Bounded full-byte digest catches it!


def test_native_mb_disabled_zero_overhead_bypass(monkeypatch: pytest.MonkeyPatch) -> None:
    """U24: enabled=False bypasses native_mb, digest, LRU, GPU, and holds zero strong pixel references."""
    providers_mod.clear_native_mb_cache()
    mb = NativeMacroblockProvider()
    cfg_off = ConditionSelectConfig(enabled=False, select_vlm_vision=True)

    counts = {"digest": 0, "signals_cpu": 0, "signals_torch": 0, "to_np": 0, "cuda_info": 0}
    orig_digest = providers_mod._compute_pixels_content_digest
    orig_cpu = mb._compute_signals
    orig_torch = providers_mod._compute_signals_torch
    orig_to_np = providers_mod._to_numpy_array

    def _spy_digest(*a: Any, **kw: Any) -> str:
        counts["digest"] += 1
        return orig_digest(*a, **kw)

    def _spy_cpu(*a: Any, **kw: Any) -> tuple[Any, Any, Any]:
        counts["signals_cpu"] += 1
        return orig_cpu(*a, **kw)

    def _spy_torch(*a: Any, **kw: Any) -> Any:
        counts["signals_torch"] += 1
        return orig_torch(*a, **kw)

    def _spy_to_np(*a: Any, **kw: Any) -> Any:
        counts["to_np"] += 1
        return orig_to_np(*a, **kw)

    monkeypatch.setattr(providers_mod, "_compute_pixels_content_digest", _spy_digest)
    monkeypatch.setattr(mb, "_compute_signals", _spy_cpu)
    monkeypatch.setattr(providers_mod, "_compute_signals_torch", _spy_torch)
    monkeypatch.setattr(providers_mod, "_to_numpy_array", _spy_to_np)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=0: (counts.__setitem__("cuda_info", counts["cuda_info"] + 1) or (0, 0)))

    big_px = torch.zeros((4, 128, 128, 3), dtype=torch.float32)
    wref = weakref.ref(big_px)

    ent_off = mb.compute_entry(big_px, cond_index=0, orig_grid=(2, 4, 4), config=cfg_off, is_video=True)
    assert ent_off.keep_mask == (True,) * 32
    assert ent_off.vlm_keep_mask == (True,) * 32

    tm_off, tr_off, hw_off = mb.compute_token_scores(big_px, (2, 4, 4), config=cfg_off, is_video=True)
    assert tuple(tm_off.shape) == (2, 4, 4) and tuple(tr_off.shape) == (2, 4, 4) and hw_off == (0, 0)

    items = [{"cond_index": 0, "orig_grid": (2, 4, 4), "pixels": big_px, "is_video": True}]
    plan_off = mb.compute_plan(items, config=cfg_off)
    assert plan_off.provider == "off" and plan_off.entries == ()

    plan_par_off = compute_condition_masks_parallel(items, config=cfg_off)
    assert plan_par_off.provider == "off" and plan_par_off.entries == ()

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=1) as pool:
        futs = providers_mod.submit_condition_masks(pool, items, config=cfg_off, provider=mb)
        assert futs == []

    assert counts == {"digest": 0, "signals_cpu": 0, "signals_torch": 0, "to_np": 0, "cuda_info": 0}
    assert len(providers_mod._NATIVE_MB_SCORE_CACHE) == 0

    del items, big_px
    gc.collect()
    assert wref() is None, "Disabled path must not retain strong reference to input pixels"

    # Mutation arm: enabling config MUST trigger digest + compute + LRU write (turns 0-overhead assertions RED)
    cfg_on = ConditionSelectConfig(enabled=True)
    px_on = torch.zeros((4, 128, 128, 3), dtype=torch.float32)
    mb.compute_entry(px_on, cond_index=0, orig_grid=(2, 4, 4), config=cfg_on, is_video=True)
    assert counts["digest"] == 1
    assert counts["signals_cpu"] == 1
    assert len(providers_mod._NATIVE_MB_SCORE_CACHE) == 1


# ── One-Switch refs_speedup Parity & 0.1.7 Release Suite (U01–U17 + M1–M4, M8) ──


def _make_h3_cfg() -> dict[str, Any]:
    return {
        "in_channels": 24,
        "audio_in_channels": 16,
        "audio_channels": 2,
        "patch_size": [1, 2, 2],
        "text_dim": 64,
        "spatial_compression": 16,
        "temporal_compression": 4,
        "default_fps": 16.0,
        "default_video_sigma_shift": 3.0,
        "default_audio_sigma_shift": 2.0,
        "frame_grid": {"base_frames": 5, "frame_stride": 17, "base_latent_t": 2, "latent_t_stride": 5},
    }


def _make_h3img_cfg() -> dict[str, Any]:
    return {
        "in_channels": 24,
        "text_dim": 64,
        "patch_size": [1, 2, 2],
        "spatial_compression": 16,
        "pdd_steps": 6,
        "pdd_sigmas": _H3_PDD_SIGMAS,
    }


def _make_qi21_cfg() -> dict[str, Any]:
    return {"in_channels": 16, "context_in_dim": 64, "spatial_compression": 16}


def _make_moss_cfg() -> dict[str, Any]:
    return {"latent_channels": 128, "in_channels": 128, "text_dim": 64, "spatial_compression": 16}


def _make_krea_cfg() -> dict[str, Any]:
    return {
        "in_channels": 64,
        "patch_size": 2,
        "num_text_layers": 2,
        "text_hidden_dim": 32,
        "spatial_compression": 8,
    }


def _make_ltx_cfg() -> dict[str, Any]:
    return {
        "in_channels": 128,
        "audio_in_channels": 128,
        "audio_mel_bins": 16,
        "cross_attention_dim": 64,
        "audio_cross_attention_dim": 64,
        "spatial_compression": 32,
        "temporal_compression": 8,
    }


def test_refs_speedup_schedule_and_config_builder() -> None:
    """U01, U02, U03: resolve_refs_speedup_schedule & build_refs_speedup_config full matrix + fail-closed."""
    from quantfunc.core.cond_select import (
        DEFAULT_REFS_SPEEDUP_TAU_M,
        DEFAULT_REFS_SPEEDUP_TAU_R,
        TERMINAL_SIGMA_EPS,
        build_refs_speedup_config,
        resolve_refs_speedup_schedule,
    )

    assert DEFAULT_REFS_SPEEDUP_TAU_M == 5.0
    assert DEFAULT_REFS_SPEEDUP_TAU_R == 1.5
    assert TERMINAL_SIGMA_EPS == 1e-6

    # U01: Non-terminal stages always map to static/0
    for steps in (None, 0, 1, 2, 3, 4, 5, 6, 8, 20):
        s = resolve_refs_speedup_schedule(steps, is_terminal_stage=False)
        assert (s.mode, s.dense_tail_steps) == ("static", 0)
    for high_sigma in (1e-5, 0.25, 0.75):
        for steps in (None, 4, 6, 20):
            s = resolve_refs_speedup_schedule(steps, is_terminal_stage=True, last_sigma=high_sigma)
            assert (s.mode, s.dense_tail_steps) == ("static", 0)

    # U01: Terminal stages (last_sigma in {None, 0.0, 1e-7, 1e-6})
    expected_terminal = {
        None: ("prefix_sparse_tail_full", 2),
        0: ("static", 0),
        1: ("static", 0),
        2: ("prefix_sparse_tail_full", 1),
        3: ("prefix_sparse_tail_full", 1),
        4: ("prefix_sparse_tail_full", 1),
        5: ("prefix_sparse_tail_full", 1),
        6: ("prefix_sparse_tail_full", 2),
        8: ("prefix_sparse_tail_full", 2),
        20: ("prefix_sparse_tail_full", 2),
    }
    for term_sigma in (None, 0.0, 1e-7, 1e-6):
        for steps, expected in expected_terminal.items():
            s = resolve_refs_speedup_schedule(steps, is_terminal_stage=True, last_sigma=term_sigma)
            assert (s.mode, s.dense_tail_steps) == expected, f"steps={steps}, last_sigma={term_sigma}"

    # U02: build_refs_speedup_config image default vs adaptive video
    cfg_img = build_refs_speedup_config()
    assert cfg_img.enabled is True
    assert cfg_img.provider == "native_mb"
    assert cfg_img.mode == "threshold"
    assert cfg_img.tau_m == 5.0
    assert cfg_img.tau_r == 1.5
    assert cfg_img.image_tau_r == 1.5
    assert cfg_img.target_drop_ratio is None
    assert cfg_img.keep_ratio is None
    assert cfg_img.select_vlm_vision is False
    assert (cfg_img.schedule_mode, cfg_img.dense_tail_steps) == ("static", 0)

    cfg_v4 = build_refs_speedup_config(adaptive_schedule=True, num_steps=4)
    assert (cfg_v4.schedule_mode, cfg_v4.dense_tail_steps) == ("prefix_sparse_tail_full", 1)
    assert (cfg_v4.tau_m, cfg_v4.tau_r, cfg_v4.image_tau_r, cfg_v4.select_vlm_vision) == (5.0, 1.5, 1.5, False)
    cfg_v6 = build_refs_speedup_config(adaptive_schedule=True, num_steps=6)
    assert (cfg_v6.schedule_mode, cfg_v6.dense_tail_steps) == ("prefix_sparse_tail_full", 2)
    cfg_vs1 = build_refs_speedup_config(adaptive_schedule=True, num_steps=3, is_terminal_stage=False)
    assert (cfg_vs1.schedule_mode, cfg_vs1.dense_tail_steps) == ("static", 0)

    # U03: Invalid argument rejection (including when adaptive_schedule=False)
    for bad_steps in (-1, True, False, "4", 1.5):
        with pytest.raises(ValueError):
            resolve_refs_speedup_schedule(bad_steps)  # type: ignore[arg-type]
    for bad_term in (1, 0, "true", None):
        with pytest.raises(ValueError):
            resolve_refs_speedup_schedule(4, is_terminal_stage=bad_term)  # type: ignore[arg-type]
    for bad_sig in (-0.1, float("nan"), float("inf"), float("-inf"), True):
        with pytest.raises(ValueError):
            resolve_refs_speedup_schedule(4, last_sigma=bad_sig)  # type: ignore[arg-type]

    for bad_adapt in (1, 0, "true", None):
        with pytest.raises(ValueError):
            build_refs_speedup_config(adaptive_schedule=bad_adapt)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        build_refs_speedup_config(adaptive_schedule=False, num_steps=-1)
    with pytest.raises(ValueError):
        build_refs_speedup_config(adaptive_schedule=False, last_sigma=float("nan"))
    with pytest.raises(ValueError):
        build_refs_speedup_config(adaptive_schedule=False, is_terminal_stage=1)  # type: ignore[arg-type]


def test_refs_speedup_four_models_e2e_and_noop(tmp_path: Path) -> None:
    """U05, U06, U07: 4 models refs_speedup=True E2E, H3-Image sampling_session & VLM, Engine 0.0.25 text-only/off, latent-only."""
    fg_img = _make_textured_quadrant_image(320, 320)
    dummy_ckpt = _write_safetensors(tmp_path / "dummy.safetensors", {"w": ([2], "F32", b"\x00" * 8)})

    # ── U05: Active refs_speedup=True on all 4 models (Engine 0.0.26) ──
    lib26 = FakeQFLib(engine_version=(0, 0, 26))
    h3 = QuantFuncMiniMaxH3Transformer3DModel.from_pretrained(
        dummy_ckpt, config=_make_h3_cfg(), lib=lib26, torch_dtype=torch.float32, refs_speedup=True
    )
    h3img = QuantFuncMiniMaxH3ImageTransformer2DModel.from_pretrained(
        dummy_ckpt, config=_make_h3img_cfg(), lib=lib26, torch_dtype=torch.float32, refs_speedup=True
    )
    qi = QuantFuncQwenImage21Transformer2DModel.from_pretrained(
        dummy_ckpt, config=_make_qi21_cfg(), lib=lib26, torch_dtype=torch.float32, refs_speedup=True
    )
    moss = QuantFuncMOSSImageTransformer2DModel.from_pretrained(
        dummy_ckpt, config=_make_moss_cfg(), lib=lib26, torch_dtype=torch.float32, refs_speedup=True
    )
    try:
        assert h3.refs_speedup and h3img.refs_speedup and qi.refs_speedup and moss.refs_speedup

        # (1) MiniMax-H3 with ref pixels (>256x256 & >64 tokens non-exempt) -> keep_mask_b64 + adaptive fallback prefix/2
        h3.set_av_conditions(refs=[{"kind": "image", "latent": torch.randn(1, 24, 1, 20, 20), "pixels": fg_img}])
        h3(torch.randn(1, 24, 2, 8, 8), audio_hidden_states=torch.randn(1, 16, 2, 4), encoder_hidden_states=torch.randn(1, 8, 64), timestep=0.5)
        h3_opts = lib26.sessions[-1]["options"]
        assert "keep_mask_b64" in h3_opts["av_conds"][0]
        assert h3_opts["cond_select_schedule"] == {"mode": "prefix_sparse_tail_full", "dense_tail_steps": 2}

        # (2) MiniMax-H3-Image with set_image_conditions + explicit sampling_session()
        ref1 = torch.randn(1, 24, 1, 20, 20)
        img_lat = torch.randn(1, 24, 1, 8, 8)
        txt_img = torch.randn(1, 20, 64)
        h3img.set_image_conditions(refs=[{"kind": "image", "latent": ref1, "pixels": fg_img}])
        with h3img.sampling_session(width=128, height=128, num_steps=4, max_context_dims=(1, 20, 64), sigmas=_H3_PDD_SIGMAS):
            sess_opts = lib26.sessions[-1]["options"]
            assert "keep_mask_b64" in sess_opts["av_conds"][0]
            assert sess_opts["cond_select_schedule"] == {"mode": "static", "dense_tail_steps": 0}
            # Forward inside explicit sampling_session passes _bound_cond_sig check
            h3img(img_lat, encoder_hidden_states=txt_img, timestep=0.5, sample_sigmas=_H3_PDD_SIGMAS)

        # (3) MiniMax-H3-Image.forward(..., image_refs=..., text_token_tags=..., condition_select=...) VLM override
        h3img.reset_request_state()
        tags = [1, 1] + [0] * 8 + [1, 1] + [0] * 8
        solid_px = np.full((320, 320, 3), 120.0, dtype=np.float32)
        h3img(
            img_lat,
            encoder_hidden_states=txt_img,
            timestep=0.5,
            sample_sigmas=_H3_PDD_SIGMAS,
            image_refs=[
                {"kind": "image", "latent": ref1, "pixels": fg_img},
                {"kind": "image", "latent": ref1, "pixels": solid_px},
            ],
            text_token_tags=tags,
            condition_select={"enabled": True, "select_vlm_vision": False},
        )
        assert "text_keep_plan" not in lib26.sessions[-1]["options"]
        h3img.end_session_if_open()
        h3img(
            img_lat,
            encoder_hidden_states=txt_img,
            timestep=0.5,
            sample_sigmas=_H3_PDD_SIGMAS,
            image_refs=[
                {"kind": "image", "latent": ref1, "pixels": fg_img},
                {"kind": "image", "latent": ref1, "pixels": solid_px},
            ],
            text_token_tags=tags,
            condition_select={"enabled": True, "select_vlm_vision": True},
        )
        assert "text_keep_plan" in lib26.sessions[-1]["options"]

        # (4) Qwen-Image-2.1 with ref_pixels (both direct & via set_ref_pixels)
        qi(
            torch.randn(1, 16, 4, 4),
            encoder_hidden_states=torch.randn(1, 10, 64),
            timestep=0.5,
            ref_latents=[torch.randn(1, 16, 10, 10)],
            ref_pixels=[fg_img],
        )
        qi_opts = lib26.sessions[-1]["options"]
        assert qi_opts["step_ref_keep_masks"][0]["orig_tokens"] == 100
        # Track 3 v2.2: Qwen-Image-2.1 locks cond_select_schedule=None to preserve Exact Prefix Cache
        assert "cond_select_schedule" not in qi_opts
        qi.reset_request_state()
        qi.set_ref_pixels([fg_img])
        qi(
            torch.randn(1, 16, 4, 4),
            encoder_hidden_states=torch.randn(1, 10, 64),
            timestep=0.5,
            ref_latents=[torch.randn(1, 16, 10, 10)],
        )
        assert lib26.sessions[-1]["options"]["step_ref_keep_masks"][0]["orig_tokens"] == 100

        # (5) MOSS-Image with ref_pixels
        moss(
            torch.randn(1, 128, 4, 4),
            encoder_hidden_states=torch.randn(1, 8, 64),
            timestep=0.5,
            ref_latents=[torch.randn(1, 128, 10, 10)],
            ref_pixels=[fg_img],
        )
        moss_opts = lib26.sessions[-1]["options"]
        assert moss_opts["step_ref_keep_masks"][0]["orig_tokens"] == 100
        assert moss_opts["cond_select_schedule"] == {"mode": "static", "dense_tail_steps": 0}

        # ── U07: Latent-only refs (no pixels) gracefully degrade without masks or errors ──
        for m in (h3, h3img, qi, moss):
            m.reset_request_state()
        h3.set_av_conditions(refs=[{"kind": "image", "latent": torch.randn(1, 24, 1, 8, 8)}])
        h3(torch.randn(1, 24, 2, 8, 8), audio_hidden_states=torch.randn(1, 16, 2, 4), encoder_hidden_states=torch.randn(1, 8, 64), timestep=0.5)
        assert "cond_select_schedule" not in lib26.sessions[-1]["options"]
        assert all("keep_mask_b64" not in c for c in lib26.sessions[-1]["options"]["av_conds"])

        h3img.set_image_conditions(refs=[{"kind": "image", "latent": ref1}])
        h3img(img_lat, encoder_hidden_states=txt_img, timestep=0.5, sample_sigmas=_H3_PDD_SIGMAS)
        assert "cond_select_schedule" not in lib26.sessions[-1]["options"]
        assert all("keep_mask_b64" not in c for c in lib26.sessions[-1]["options"]["av_conds"])

        qi(torch.randn(1, 16, 4, 4), encoder_hidden_states=torch.randn(1, 10, 64), timestep=0.5, ref_latents=[torch.randn(1, 16, 4, 4)])
        assert "step_ref_keep_masks" not in lib26.sessions[-1]["options"]
        assert "cond_select_schedule" not in lib26.sessions[-1]["options"]

        moss(torch.randn(1, 128, 4, 4), encoder_hidden_states=torch.randn(1, 8, 64), timestep=0.5, ref_latents=[torch.randn(1, 128, 4, 4)])
        assert "step_ref_keep_masks" not in lib26.sessions[-1]["options"]
        assert "cond_select_schedule" not in lib26.sessions[-1]["options"]
    finally:
        for m in (h3, h3img, qi, moss):
            m.close()

    # ── U06: Text-only runs & MiniMax-H3-Image toggled off emit ZERO T16 keys on Engine 0.0.25 ──
    lib25 = FakeQFLib(engine_version=(0, 0, 25))
    h3_25 = QuantFuncMiniMaxH3Transformer3DModel.from_pretrained(
        dummy_ckpt, config=_make_h3_cfg(), lib=lib25, torch_dtype=torch.float32, refs_speedup=True
    )
    h3img_25 = QuantFuncMiniMaxH3ImageTransformer2DModel.from_pretrained(
        dummy_ckpt, config=_make_h3img_cfg(), lib=lib25, torch_dtype=torch.float32, refs_speedup=True
    )
    qi_25 = QuantFuncQwenImage21Transformer2DModel.from_pretrained(
        dummy_ckpt, config=_make_qi21_cfg(), lib=lib25, torch_dtype=torch.float32, refs_speedup=True
    )
    moss_25 = QuantFuncMOSSImageTransformer2DModel.from_pretrained(
        dummy_ckpt, config=_make_moss_cfg(), lib=lib25, torch_dtype=torch.float32, refs_speedup=True
    )
    try:
        # Text-only runs on all 4 models succeed on Engine 0.0.25 with 0 T16 keys
        h3_25(torch.randn(1, 24, 2, 8, 8), audio_hidden_states=torch.randn(1, 16, 2, 4), encoder_hidden_states=torch.randn(1, 8, 64), timestep=0.5)
        assert not (set(lib25.sessions[-1]["options"]) & T16_COND_SELECT_SESSION_KEYS)

        h3img_25(torch.randn(1, 24, 1, 8, 8), encoder_hidden_states=torch.randn(1, 10, 64), timestep=0.5, sample_sigmas=_H3_PDD_SIGMAS)
        assert not (set(lib25.sessions[-1]["options"]) & T16_COND_SELECT_SESSION_KEYS)

        qi_25(torch.randn(1, 16, 4, 4), encoder_hidden_states=torch.randn(1, 10, 64), timestep=0.5)
        assert not (set(lib25.sessions[-1]["options"]) & T16_COND_SELECT_SESSION_KEYS)

        moss_25(torch.randn(1, 128, 4, 4), encoder_hidden_states=torch.randn(1, 8, 64), timestep=0.5)
        assert not (set(lib25.sessions[-1]["options"]) & T16_COND_SELECT_SESSION_KEYS)

        # MiniMax-H3-Image: bind under refs_speedup=True, then toggle OFF via set_refs_speedup(False) AND via condition_select(enabled=False)
        ref_lat_25 = torch.randn(1, 24, 1, 8, 8)
        for disable_mode in ("refs_speedup_false", "explicit_cs_false"):
            h3img_25.reset_request_state()
            h3img_25.set_condition_select(None)
            h3img_25.set_refs_speedup(True)
            h3img_25.set_image_conditions(refs=[{"kind": "image", "latent": ref_lat_25, "pixels": fg_img}])
            if disable_mode == "refs_speedup_false":
                h3img_25.set_refs_speedup(False)
            else:
                h3img_25.set_condition_select(ConditionSelectConfig(enabled=False))

            # Explicit sampling_session() + forward() inside -> 0 T16 keys & passes Engine 0.0.25 gate
            with h3img_25.sampling_session(width=128, height=128, num_steps=4, max_context_dims=(1, 10, 64), sigmas=_H3_PDD_SIGMAS):
                s_opts = lib25.sessions[-1]["options"]
                assert not (set(s_opts) & T16_COND_SELECT_SESSION_KEYS)
                assert all("keep_mask_b64" not in c for c in s_opts.get("av_conds", ()))
                h3img_25(torch.randn(1, 24, 1, 8, 8), encoder_hidden_states=torch.randn(1, 10, 64), timestep=0.5, sample_sigmas=_H3_PDD_SIGMAS)

            # Standalone forward() -> 0 T16 keys & passes Engine 0.0.25 gate
            h3img_25(torch.randn(1, 24, 1, 8, 8), encoder_hidden_states=torch.randn(1, 10, 64), timestep=0.5, sample_sigmas=_H3_PDD_SIGMAS)
            f_opts = lib25.sessions[-1]["options"]
            assert not (set(f_opts) & T16_COND_SELECT_SESSION_KEYS)
            assert all("keep_mask_b64" not in c for c in f_opts.get("av_conds", ()))
    finally:
        for m in (h3_25, h3img_25, qi_25, moss_25):
            m.close()


def test_refs_speedup_validation_and_unsupported_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """U08: Non-bool refs_speedup raises ValueError eagerly; Krea2/LTX25 refs_speedup=True raises UnsupportedError with zero handle leaks."""
    dummy_ckpt = _write_safetensors(tmp_path / "dummy.safetensors", {"w": ([2], "F32", b"\x00" * 8)})
    create_calls = 0
    orig_create = QFEngineHandle.create

    def _spy_create(*a: Any, **kw: Any) -> Any:
        nonlocal create_calls
        create_calls += 1
        return orig_create(*a, **kw)

    monkeypatch.setattr(QFEngineHandle, "create", _spy_create)
    lib = FakeQFLib(engine_version=(0, 0, 26))

    # Non-bool refs_speedup rejected eagerly before QFEngineHandle.create
    for bad in (1, 0, "true", None):
        with pytest.raises(ValueError, match="refs_speedup must be bool"):
            QuantFuncMiniMaxH3Transformer3DModel.from_pretrained(
                dummy_ckpt, config=_make_h3_cfg(), lib=lib, refs_speedup=bad  # type: ignore[arg-type]
            )
    assert create_calls == 0

    # Krea2 refs_speedup=True rejected eagerly with UnsupportedError (zero handle leaks)
    with pytest.raises(UnsupportedError, match="refs_speedup"):
        QuantFuncKrea2Transformer2DModel.from_pretrained(
            dummy_ckpt, config=_make_krea_cfg(), lib=lib, refs_speedup=True
        )
    assert create_calls == 0

    # Krea2 refs_speedup=False succeeds, then set_refs_speedup(True) -> UnsupportedError, non-bool -> ValueError
    m_krea = QuantFuncKrea2Transformer2DModel.from_pretrained(
        dummy_ckpt, config=_make_krea_cfg(), lib=lib, torch_dtype=torch.float32, refs_speedup=False
    )
    try:
        assert m_krea.refs_speedup is False
        assert m_krea.set_refs_speedup(False) is False
        with pytest.raises(UnsupportedError, match="refs_speedup"):
            m_krea.set_refs_speedup(True)
        for bad in (1, 0, "true", None):
            with pytest.raises(ValueError, match="refs_speedup must be bool"):
                m_krea.set_refs_speedup(bad)  # type: ignore[arg-type]
    finally:
        m_krea.close()

    # LTX25 v0.0.30 accepts refs_speedup=True & set_refs_speedup(True), and rejects non-bool with ValueError
    m_ltx = QuantFuncLTX25Transformer3DModel.from_pretrained(
        dummy_ckpt, config=_make_ltx_cfg(), lib=lib, torch_dtype=torch.float32, refs_speedup=True
    )
    try:
        assert m_ltx.refs_speedup is True
        assert m_ltx.set_refs_speedup(False) is False
        assert m_ltx.set_refs_speedup(True) is True
        for bad in (1, 0, "true", None):
            with pytest.raises(ValueError, match="refs_speedup must be bool"):
                m_ltx.set_refs_speedup(bad)  # type: ignore[arg-type]
    finally:
        m_ltx.close()


def test_refs_speedup_lifecycle_and_ref_pixels_validation(tmp_path: Path) -> None:
    """U08b: Transient _active_ref_pixels / _refs_speedup_stage_hint cleared on reset/unload/close; persistent _refs_speedup survives reset & .to('cuda:1')."""
    dummy_ckpt = _write_safetensors(tmp_path / "qi.safetensors", {"w": ([2], "F32", b"\x00" * 8)})
    lib = FakeQFLib(engine_version=(0, 0, 26))
    qi = QuantFuncQwenImage21Transformer2DModel.from_pretrained(
        dummy_ckpt, config=_make_qi21_cfg(), lib=lib, torch_dtype=torch.float32, refs_speedup=True
    )
    try:
        px = _make_textured_quadrant_image(64, 64)

        # Invalid set_ref_pixels types -> ValueError
        for bad_px in ("bad", b"bad", bytearray(b"bad"), 123, {"a": px}):
            with pytest.raises(ValueError, match="ref_pixels"):
                qi.set_ref_pixels(bad_px)  # type: ignore[arg-type]

        # set_ref_pixels(None) clears cleanly
        qi.set_ref_pixels([px])
        assert qi._active_ref_pixels is not None and len(qi._active_ref_pixels) == 1
        qi.set_ref_pixels(None)
        assert qi._active_ref_pixels is None

        # reset_request_state clears transient ref_pixels & stage_hint, preserves persistent refs_speedup
        qi.set_ref_pixels([px])
        qi._refs_speedup_stage_hint = (4, True)
        qi.reset_request_state()
        assert qi._active_ref_pixels is None
        assert qi._refs_speedup_stage_hint is None
        assert qi.refs_speedup is True

        # unload_vram clears transient ref_pixels & stage_hint, preserves persistent refs_speedup
        qi.set_ref_pixels([px])
        qi._refs_speedup_stage_hint = (4, False)
        qi.unload_vram()
        assert qi._active_ref_pixels is None
        assert qi._refs_speedup_stage_hint is None
        assert qi.refs_speedup is True

        # Cross-GPU .to("cuda:1") triggers _recreate_handle_on_device and preserves persistent refs_speedup
        assert qi._device_id == 0
        qi.to("cuda:1")
        assert qi._device_id == 1
        assert qi.refs_speedup is True

        # close() clears transient ref_pixels & stage_hint
        qi.set_ref_pixels([px])
        qi._refs_speedup_stage_hint = (2, True)
        qi.close()
        assert qi._active_ref_pixels is None
        assert qi._refs_speedup_stage_hint is None
    finally:
        qi.close()


def test_refs_speedup_strict_precedence_and_restore(tmp_path: Path) -> None:
    """U09: Strict zero-merge precedence across all 5 entry points, restore via set_condition_select(None), and H3 CFG branch forwarding."""
    from quantfunc.pipelines.serving import ServingPipeline

    fg_img = _make_textured_quadrant_image(320, 320)
    dummy_ckpt = _write_safetensors(tmp_path / "dummy.safetensors", {"w": ([2], "F32", b"\x00" * 8)})
    lib = FakeQFLib(engine_version=(0, 0, 26))

    # (a1) from_pretrained with refs_speedup=True + explicit condition_select(enabled=False) -> disabled
    h3_fp_off = QuantFuncMiniMaxH3Transformer3DModel.from_pretrained(
        dummy_ckpt,
        config=_make_h3_cfg(),
        lib=lib,
        torch_dtype=torch.float32,
        refs_speedup=True,
        condition_select=ConditionSelectConfig(enabled=False),
    )
    try:
        assert h3_fp_off.refs_speedup is True
        eff = h3_fp_off.effective_condition_select()
        assert eff is not None and eff.enabled is False
        # (b) set_condition_select(None) immediately restores refs_speedup fallback
        h3_fp_off.set_condition_select(None)
        eff_restored = h3_fp_off.effective_condition_select()
        assert eff_restored is not None and eff_restored.enabled is True
        assert (eff_restored.tau_m, eff_restored.tau_r) == (5.0, 1.5)
    finally:
        h3_fp_off.close()

    # (a2) Custom explicit condition_select overrides refs_speedup across set_condition_select, set_av_conditions, forward, and ServingPipeline
    custom_cs = ConditionSelectConfig(
        enabled=True,
        mode="priority",
        target_drop_ratio=0.5,
        schedule_mode="static",
    )
    h3 = QuantFuncMiniMaxH3Transformer3DModel.from_pretrained(
        dummy_ckpt, config=_make_h3_cfg(), lib=lib, torch_dtype=torch.float32, refs_speedup=True
    )
    h3img = QuantFuncMiniMaxH3ImageTransformer2DModel.from_pretrained(
        dummy_ckpt, config=_make_h3img_cfg(), lib=lib, torch_dtype=torch.float32, refs_speedup=True
    )
    qi = QuantFuncQwenImage21Transformer2DModel.from_pretrained(
        dummy_ckpt, config=_make_qi21_cfg(), lib=lib, torch_dtype=torch.float32, refs_speedup=True
    )
    try:
        ref_h3 = torch.randn(1, 24, 1, 20, 20)
        vid_1 = torch.randn(1, 24, 2, 8, 8)
        aud_1 = torch.randn(1, 16, 2, 4)
        txt_1 = torch.randn(1, 8, 64)

        # Entry 2: set_condition_select
        h3.set_condition_select(ConditionSelectConfig(enabled=False))
        h3.set_av_conditions(refs=[{"kind": "image", "latent": ref_h3, "pixels": fg_img}])
        h3(vid_1, audio_hidden_states=aud_1, encoder_hidden_states=txt_1, timestep=0.5)
        assert "cond_select_schedule" not in lib.sessions[-1]["options"]
        assert all("keep_mask_b64" not in c for c in lib.sessions[-1]["options"]["av_conds"])

        # Entry 3: set_av_conditions(..., condition_select=...)
        h3.reset_request_state()
        h3.set_condition_select(None)
        h3.set_av_conditions(
            refs=[{"kind": "image", "latent": ref_h3, "pixels": fg_img}],
            condition_select=ConditionSelectConfig(enabled=False),
        )
        h3(vid_1, audio_hidden_states=aud_1, encoder_hidden_states=txt_1, timestep=0.5)
        assert "cond_select_schedule" not in lib.sessions[-1]["options"]
        assert all("keep_mask_b64" not in c for c in lib.sessions[-1]["options"]["av_conds"])

        h3.reset_request_state()
        h3.set_av_conditions(
            refs=[{"kind": "image", "latent": ref_h3, "pixels": fg_img}],
            condition_select=custom_cs,
        )
        h3(vid_1, audio_hidden_states=aud_1, encoder_hidden_states=txt_1, timestep=0.5)
        assert lib.sessions[-1]["options"]["cond_select_schedule"] == {"mode": "static", "dense_tail_steps": 0}
        bits_custom = unpack_keep_mask_b64(lib.sessions[-1]["options"]["av_conds"][0]["keep_mask_b64"], 100)
        assert sum(bits_custom) == 50  # target_drop_ratio=0.5 on 100 tokens -> 50 kept

        # (c) ZERO-MERGE (H3): bind under refs_speedup=True, then switch to explicit condition_select(enabled=True) -> auto masks MUST NOT bleed
        h3.reset_request_state()
        h3.set_condition_select(None)
        h3.set_av_conditions(refs=[{"kind": "image", "latent": ref_h3, "pixels": fg_img}])
        assert h3._av_conditions is not None and h3._av_conditions["refs"][0].get("_auto_keep_mask") is True
        h3.set_condition_select(custom_cs)
        h3(vid_1, audio_hidden_states=aud_1, encoder_hidden_states=txt_1, timestep=0.5)
        zm_h3_opts = lib.sessions[-1]["options"]
        assert all("keep_mask_b64" not in c for c in zm_h3_opts["av_conds"])
        assert "cond_select_schedule" not in zm_h3_opts
        # Also test per-call forward(..., condition_select=custom_cs) while transformer.condition_select is None
        h3.set_condition_select(None)
        h3.end_session_if_open()
        h3(vid_1, audio_hidden_states=aud_1, encoder_hidden_states=txt_1, timestep=0.5, condition_select=custom_cs)
        zm_h3_fwd_opts = lib.sessions[-1]["options"]
        assert all("keep_mask_b64" not in c for c in zm_h3_fwd_opts["av_conds"])
        assert "cond_select_schedule" not in zm_h3_fwd_opts

        # (c2) ZERO-MERGE (H3-Image): bind under refs_speedup=True, then switch to explicit condition_select(enabled=True) -> auto masks MUST NOT bleed
        h3img.set_image_conditions(refs=[{"kind": "image", "latent": ref_h3, "pixels": fg_img}])
        assert h3img._active_image_refs[0].get("_auto_keep_mask") is True
        h3img.set_condition_select(custom_cs)
        h3img(torch.randn(1, 24, 1, 8, 8), encoder_hidden_states=torch.randn(1, 10, 64), timestep=0.5, sample_sigmas=_H3_PDD_SIGMAS)
        zm_img_opts = lib.sessions[-1]["options"]
        assert all("keep_mask_b64" not in c for c in zm_img_opts["av_conds"])
        assert "cond_select_schedule" not in zm_img_opts
        # Also via sampling_session()
        with h3img.sampling_session(width=128, height=128, num_steps=4, max_context_dims=(1, 10, 64), sigmas=_H3_PDD_SIGMAS):
            zm_sess_opts = lib.sessions[-1]["options"]
            assert all("keep_mask_b64" not in c for c in zm_sess_opts["av_conds"])
            assert "cond_select_schedule" not in zm_sess_opts
        # Also via per-call forward(..., condition_select=custom_cs)
        h3img.set_condition_select(None)
        h3img(
            torch.randn(1, 24, 1, 8, 8),
            encoder_hidden_states=torch.randn(1, 10, 64),
            timestep=0.5,
            sample_sigmas=_H3_PDD_SIGMAS,
            condition_select=custom_cs,
        )
        assert all("keep_mask_b64" not in c for c in lib.sessions[-1]["options"]["av_conds"])
        assert "cond_select_schedule" not in lib.sessions[-1]["options"]

        # (d) H3 CFG multi-branch av_conditions forwarding through _freeze_av_branch_specs
        h3.reset_request_state()
        h3.set_condition_select(None)
        branch0 = {"refs": [{"kind": "image", "latent": ref_h3, "pixels": fg_img}]}
        branch1 = {"refs": [{"kind": "image", "latent": ref_h3, "pixels": fg_img}]}
        vid_b2 = torch.cat([vid_1, vid_1], dim=0)
        aud_b2 = torch.cat([aud_1, aud_1], dim=0)
        txt_b2 = torch.cat([txt_1, txt_1], dim=0)
        # CFG disabled override -> 0 masks
        h3(vid_b2, audio_hidden_states=aud_b2, encoder_hidden_states=txt_b2, timestep=0.5, av_conditions=[branch0, branch1], condition_select={"enabled": False})
        assert "cond_select_schedule" not in lib.sessions[-1]["options"]
        assert all("keep_mask_b64" not in c for c in lib.sessions[-1]["options"]["av_conds"])
        # CFG custom explicit override -> custom recipe applied consistently across branches
        h3.end_session_if_open()
        h3(vid_b2, audio_hidden_states=aud_b2, encoder_hidden_states=txt_b2, timestep=0.5, av_conditions=[branch0, branch1], condition_select=custom_cs)
        cfg_opts = lib.sessions[-1]["options"]
        assert cfg_opts["cond_select_schedule"] == {"mode": "static", "dense_tail_steps": 0}
        assert sum(unpack_keep_mask_b64(cfg_opts["av_conds"][0]["keep_mask_b64"], 100)) == 50

        # Entry 4 & 5: Qwen forward(..., condition_select=...) & ServingPipeline overrides
        x_q = torch.randn(1, 16, 4, 4)
        c_q = torch.randn(1, 10, 64)
        r_q = torch.randn(1, 16, 10, 10)
        qi(x_q, encoder_hidden_states=c_q, timestep=0.5, ref_latents=[r_q], ref_pixels=[fg_img], condition_select={"enabled": False})
        assert "step_ref_keep_masks" not in lib.sessions[-1]["options"]
        qi.end_session_if_open()
        qi(x_q, encoder_hidden_states=c_q, timestep=0.5, ref_latents=[r_q], ref_pixels=[fg_img], condition_select=custom_cs)
        assert sum(unpack_keep_mask_b64(lib.sessions[-1]["options"]["step_ref_keep_masks"][0]["keep_mask_b64"], 100)) == 50

        class _QiPipe:
            def __init__(self, transformer: Any) -> None:
                self.transformer = transformer

            def __call__(self, **kw: Any) -> Any:
                self.transformer(x_q, encoder_hidden_states=c_q, timestep=0.5, ref_latents=[r_q], ref_pixels=[fg_img])
                return "ok"

        srv = ServingPipeline(_QiPipe(qi), attach_hooks=False)
        try:
            srv.generate(overrides={"condition_select": {"enabled": False}})
            assert "step_ref_keep_masks" not in lib.sessions[-1]["options"]
            # After request exits, condition_select is restored to None and refs_speedup=True resumes
            srv.generate()
            assert "step_ref_keep_masks" in lib.sessions[-1]["options"]
        finally:
            srv.close()
    finally:
        for m in (h3, h3img, qi):
            m.close()


def test_h3_refs_speedup_adaptive_schedule_paths(tmp_path: Path) -> None:
    """U10 & U11: MiniMax-H3 deferred adaptive schedule across all step/stage sources + audio protection."""
    from quantfunc.core.session import SamplingSession, StagedSchedule

    fg_img = _make_textured_quadrant_image(320, 320)
    dummy_ckpt = _write_safetensors(tmp_path / "h3.safetensors", {"w": ([2], "F32", b"\x00" * 8)})
    lib = FakeQFLib(engine_version=(0, 0, 26))
    h3 = QuantFuncMiniMaxH3Transformer3DModel.from_pretrained(
        dummy_ckpt, config=_make_h3_cfg(), lib=lib, torch_dtype=torch.float32, refs_speedup=True
    )
    try:
        ref_img = torch.randn(1, 24, 1, 20, 20)
        vid = torch.randn(1, 24, 2, 8, 8)
        aud = torch.randn(1, 16, 2, 4)
        txt = torch.randn(1, 8, 64)

        # Bind conditions FIRST before pushing any schedule (verifies deferred resolution!)
        h3.set_av_conditions(refs=[{"kind": "image", "latent": ref_img, "pixels": fg_img}])
        assert h3._av_conditions is not None and "cond_select_schedule" not in h3._av_conditions

        def _run_and_get_sched(**fwd_kw: Any) -> dict[str, Any]:
            h3.end_session_if_open()
            h3(vid, audio_hidden_states=aud, encoder_hidden_states=txt, timestep=0.5, **fwd_kw)
            return dict(lib.sessions[-1]["options"]["cond_select_schedule"])

        # 1. StagedSchedule paths
        cases = (
            (StagedSchedule(sigmas=(1.0, 0.0), num_steps=1), {"mode": "static", "dense_tail_steps": 0}),
            (StagedSchedule(sigmas=(1.0, 0.75, 0.5, 0.25, 0.0), num_steps=4), {"mode": "prefix_sparse_tail_full", "dense_tail_steps": 1}),
            (StagedSchedule(sigmas=(1.0, 0.8, 0.6, 0.4, 0.2, 0.1, 0.0), num_steps=6), {"mode": "prefix_sparse_tail_full", "dense_tail_steps": 2}),
            (StagedSchedule(sigmas=tuple(1.0 - i / 20.0 for i in range(21)), num_steps=20), {"mode": "prefix_sparse_tail_full", "dense_tail_steps": 2}),
            # Stage 1 non-terminal (len(sigmas) == num_steps + 1, last_sigma = 0.6 > 1e-6)
            (StagedSchedule(sigmas=(1.0, 0.85, 0.7, 0.6), num_steps=3), {"mode": "static", "dense_tail_steps": 0}),
            # Single-stage 4-step WITHOUT trailing 0.0 (len(sigmas) == num_steps) -> MUST stay terminal prefix/1!
            (StagedSchedule(sigmas=(1.0, 0.75, 0.5, 0.25), num_steps=4), {"mode": "prefix_sparse_tail_full", "dense_tail_steps": 1}),
        )
        for sched, expected in cases:
            h3.set_staged_schedule(sched)
            assert _run_and_get_sched() == expected

        # 2. Schedule-only SamplingSession (width=None -> forward opens session using explicit_sess steps)
        h3.set_staged_schedule(None)
        with SamplingSession(
            handle=h3._handle,
            tracker=h3._session_tracker,
            num_steps=4,
            sigmas=(1.0, 0.75, 0.5, 0.25, 0.0),
        ):
            assert _run_and_get_sched() == {"mode": "prefix_sparse_tail_full", "dense_tail_steps": 1}

        # 3. _sol_sigmas fallback
        h3.set_sol_sigmas([1.0, 0.75, 0.5, 0.25, 0.0])
        assert _run_and_get_sched() == {"mode": "prefix_sparse_tail_full", "dense_tail_steps": 1}
        h3.set_sol_sigmas(None)

        # 4. Non-default default_steps=4
        h3.set_default_steps(4)
        assert _run_and_get_sched() == {"mode": "prefix_sparse_tail_full", "dense_tail_steps": 1}

        # 5. Unknown steps fallback (reset default_steps to DEFAULT_AUTO_SESSION_MAX_STEPS)
        from quantfunc.core.session import DEFAULT_AUTO_SESSION_MAX_STEPS

        h3.set_default_steps(DEFAULT_AUTO_SESSION_MAX_STEPS)
        assert _run_and_get_sched() == {"mode": "prefix_sparse_tail_full", "dense_tail_steps": 2}

        # 6. Per-call forward(..., av_conditions=..., condition_select={"enabled": True, "schedule_mode": "static"}) -> static/0
        per_call_sched = _run_and_get_sched(
            av_conditions={"refs": [{"kind": "image", "latent": ref_img, "pixels": fg_img}]},
            condition_select={"enabled": True, "schedule_mode": "static"},
        )
        assert per_call_sched == {"mode": "static", "dense_tail_steps": 0}

        # U11: Audio & video_audio protection under refs_speedup=True
        h3.reset_request_state()
        ref_aud = torch.randn(1, 16, 2, 4)
        ref_va = torch.randn(1, 24, 2, 20, 20)
        h3.set_av_conditions(
            refs=[
                {"kind": "image", "latent": ref_img, "pixels": fg_img},
                {"kind": "video_audio", "latent": ref_va, "audio_latent": ref_aud, "pixels": _make_translating_video(5, 320, 320)},
                {"kind": "audio", "audio_latent": ref_aud},
            ]
        )
        h3(vid, audio_hidden_states=aud, encoder_hidden_states=txt, timestep=0.5)
        av_wire = lib.sessions[-1]["options"]["av_conds"]
        assert av_wire[0]["kind"] == "image" and "keep_mask_b64" in av_wire[0]
        assert av_wire[1]["kind"] == "video_audio" and "keep_mask_b64" in av_wire[1] and "audio_latent_ptr" in av_wire[1]
        assert av_wire[2]["kind"] == "audio" and "keep_mask_b64" not in av_wire[2]
    finally:
        h3.close()


def test_h3_two_stage_refs_speedup_and_no_clobber(tmp_path: Path) -> None:
    """U12: make_minimax_h3_two_stage_stages adaptive Stage 1/Stage 2 schedules, no-clobber, exception restore, and minimal stub safety."""
    from quantfunc.pipelines.minimax_h3 import make_minimax_h3_two_stage_stages
    from quantfunc.sampling.runner import MultiStageRunner

    fg_img = _make_textured_quadrant_image(320, 320)
    dummy_ckpt = _write_safetensors(tmp_path / "h3.safetensors", {"w": ([2], "F32", b"\x00" * 8)})
    lib = FakeQFLib(engine_version=(0, 0, 26))
    h3 = QuantFuncMiniMaxH3Transformer3DModel.from_pretrained(
        dummy_ckpt, config=_make_h3_cfg(), lib=lib, torch_dtype=torch.float32, refs_speedup=True
    )
    try:
        ref_img = torch.randn(1, 24, 1, 20, 20)
        vid = torch.randn(1, 24, 2, 8, 8)
        aud = torch.randn(1, 16, 2, 4)
        txt = torch.randn(1, 8, 64)

        class _TwoStagePipe:
            def __init__(self, transformer: Any, *, fail_stage1: bool = False) -> None:
                self.transformer = transformer
                self.fail_stage1 = fail_stage1
                self.observed_schedules: list[dict[str, Any] | None] = []
                self.stage_idx = 0

            def __call__(self, **kw: Any) -> Any:
                self.stage_idx += 1
                if self.fail_stage1 and self.stage_idx == 1:
                    raise RuntimeError("boom in stage 1")
                if callable(getattr(self.transformer, "end_session_if_open", None)):
                    self.transformer.end_session_if_open()
                if callable(getattr(self.transformer, "forward", None)):
                    self.transformer(vid, audio_hidden_states=aud, encoder_hidden_states=txt, timestep=0.5)
                    self.observed_schedules.append(lib.sessions[-1]["options"].get("cond_select_schedule"))
                return SimpleNamespace(frames=torch.zeros((1, 24, 2, 8, 8)), audio=torch.zeros((1, 16, 2, 4)))

        # (a) All step/split combos: 1+3, 3+3, 3+5, 6+6, 1+1
        combos = (
            (4, 1, {"mode": "static", "dense_tail_steps": 0}, {"mode": "prefix_sparse_tail_full", "dense_tail_steps": 1}),
            (6, 3, {"mode": "static", "dense_tail_steps": 0}, {"mode": "prefix_sparse_tail_full", "dense_tail_steps": 1}),
            (8, 3, {"mode": "static", "dense_tail_steps": 0}, {"mode": "prefix_sparse_tail_full", "dense_tail_steps": 1}),
            (12, 6, {"mode": "static", "dense_tail_steps": 0}, {"mode": "prefix_sparse_tail_full", "dense_tail_steps": 2}),
            (2, 1, {"mode": "static", "dense_tail_steps": 0}, {"mode": "static", "dense_tail_steps": 0}),
        )
        for total_s, split_s, exp_s1, exp_s2 in combos:
            h3.reset_request_state()
            h3.set_condition_select(None)
            h3.set_av_conditions(refs=[{"kind": "image", "latent": ref_img, "pixels": fg_img}])
            pipe = _TwoStagePipe(h3)
            stages = make_minimax_h3_two_stage_stages(
                width=128,
                height=128,
                num_frames=5,
                total_steps=total_s,
                split_step=split_s,
                output_type="latent",
            )
            MultiStageRunner(stages).run(pipe, prompt="test")
            assert pipe.observed_schedules == [exp_s1, exp_s2], f"combo=({total_s}, {split_s})"
            assert h3._refs_speedup_stage_hint is None

        # (b) Explicit condition_select (enabled=False and enabled=True/static) MUST NOT be clobbered
        for explicit_cs, exp_sched in (
            (ConditionSelectConfig(enabled=False), None),
            (ConditionSelectConfig(enabled=True, schedule_mode="static", dense_tail_steps=0), {"mode": "static", "dense_tail_steps": 0}),
        ):
            h3.reset_request_state()
            h3.set_condition_select(explicit_cs)
            h3.set_av_conditions(refs=[{"kind": "image", "latent": ref_img, "pixels": fg_img}])
            pipe = _TwoStagePipe(h3)
            stages = make_minimax_h3_two_stage_stages(
                width=128, height=128, num_frames=5, total_steps=4, split_step=1, output_type="latent"
            )
            MultiStageRunner(stages).run(pipe, prompt="test")
            assert pipe.observed_schedules == [exp_sched, exp_sched]
            assert h3.condition_select == explicit_cs

        # (c) Stage 1 exception restores _refs_speedup_stage_hint to None
        h3.reset_request_state()
        h3.set_condition_select(None)
        pipe_fail = _TwoStagePipe(h3, fail_stage1=True)
        stages_fail = make_minimax_h3_two_stage_stages(
            width=128, height=128, num_frames=5, total_steps=4, split_step=1, output_type="latent"
        )
        with pytest.raises(RuntimeError, match="boom in stage 1"):
            MultiStageRunner(stages_fail).run(pipe_fail, prompt="test")
        assert h3._refs_speedup_stage_hint is None

        # (d) Minimal stub _MiniXfm without refs_speedup_stage_context runs zero AttributeError
        class _MiniXfm:
            _is_quantfunc_transformer = True
            quality_enhance = False

        pipe_stub = _TwoStagePipe(_MiniXfm())
        stages_stub = make_minimax_h3_two_stage_stages(
            width=128, height=128, num_frames=5, total_steps=4, split_step=1, output_type="latent"
        )
        out = MultiStageRunner(stages_stub).run(pipe_stub, prompt="stub")
        assert out is not None
    finally:
        h3.close()


def test_four_pipeline_loaders_refs_speedup_and_condition_select(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """U13: All 4 pipeline loaders refs_speedup/condition_select wiring, eager validation, pre-supplied transformer preservation, and MOSS Tensor normalization + stub safety."""
    from quantfunc.pipelines.minimax_h3 import load_minimax_h3_pipeline
    from quantfunc.pipelines.minimax_h3_image import load_minimax_h3_image_pipeline
    from quantfunc.pipelines.moss_image import (
        QuantFuncMOSSImagePipeline,
        _normalize_moss_ref_pixels_01,
        load_moss_image_pipeline,
    )
    from quantfunc.pipelines.qwenimage21 import load_qwenimage21_pipeline

    dummy_ckpt = _write_safetensors(tmp_path / "dummy.safetensors", {"w": ([2], "F32", b"\x00" * 8)})
    lib = FakeQFLib(engine_version=(0, 0, 26))

    # (b) Eager non-bool validation before handle/VAE creation on all 4 loaders
    create_calls = 0
    orig_create = QFEngineHandle.create
    monkeypatch.setattr(
        QFEngineHandle,
        "create",
        lambda *a, **kw: (None, orig_create(*a, **kw))[1] if False else (_ for _ in ()).throw(AssertionError("handle created")),
    )
    for loader_fn in (
        load_minimax_h3_pipeline,
        load_minimax_h3_image_pipeline,
        load_qwenimage21_pipeline,
        load_moss_image_pipeline,
    ):
        with pytest.raises(ValueError, match="refs_speedup must be bool"):
            loader_fn(str(dummy_ckpt), refs_speedup=1)  # type: ignore[arg-type]
    assert create_calls == 0
    monkeypatch.setattr(QFEngineHandle, "create", orig_create)

    # (a) Forwarding refs_speedup=True & condition_select=... across all 4 loaders (incl. qwen edit variant)
    class _SpyPipeCls:
        @classmethod
        def from_pretrained(cls, model_id: Any, *, transformer: Any, **kw: Any) -> Any:
            return SimpleNamespace(model_id=model_id, transformer=transformer, kw=kw)

    seen_from_pretrained: list[tuple[str, dict[str, Any]]] = []

    def _make_stub_xfm(name: str, kw: dict[str, Any]) -> Any:
        seen_from_pretrained.append((name, dict(kw)))
        return SimpleNamespace(
            _is_quantfunc_transformer=True,
            refs_speedup=bool(kw.get("refs_speedup", False)),
            condition_select=kw.get("condition_select"),
        )

    custom_cs = ConditionSelectConfig(enabled=True, mode="priority", target_drop_ratio=0.4)
    with monkeypatch.context() as mp:
        mp.setattr(
            QuantFuncMiniMaxH3Transformer3DModel,
            "from_pretrained",
            classmethod(lambda cls, *a, **kw: _make_stub_xfm("h3", kw)),
        )
        mp.setattr(
            QuantFuncMiniMaxH3ImageTransformer2DModel,
            "from_pretrained",
            classmethod(lambda cls, *a, **kw: _make_stub_xfm("h3img", kw)),
        )
        mp.setattr(
            QuantFuncQwenImage21Transformer2DModel,
            "from_pretrained",
            classmethod(lambda cls, *a, **kw: _make_stub_xfm("qi21", kw)),
        )
        mp.setattr(
            QuantFuncMOSSImageTransformer2DModel,
            "from_pretrained",
            classmethod(lambda cls, *a, **kw: _make_stub_xfm("moss", kw)),
        )
        p_h3 = load_minimax_h3_pipeline(
            "dummy", pipeline_cls=_SpyPipeCls, attach_hooks=False, scheduler="keep", refs_speedup=True, condition_select=custom_cs
        )
        p_h3i = load_minimax_h3_image_pipeline(
            "dummy", pipeline_cls=_SpyPipeCls, attach_hooks=False, scheduler="keep", refs_speedup=True, condition_select=custom_cs
        )
        p_qi = load_qwenimage21_pipeline(
            "dummy", variant="edit", pipeline_cls=_SpyPipeCls, attach_hooks=False, scheduler="keep", refs_speedup=True, condition_select=custom_cs
        )
        p_moss = load_moss_image_pipeline(
            "dummy", pipeline_cls=_SpyPipeCls, attach_hooks=False, scheduler="keep", refs_speedup=True, condition_select=custom_cs
        )
        assert [p.transformer.refs_speedup for p in (p_h3, p_h3i, p_qi, p_moss)] == [True, True, True, True]
        assert [p.transformer.condition_select for p in (p_h3, p_h3i, p_qi, p_moss)] == [custom_cs] * 4
        assert [name for name, _ in seen_from_pretrained] == ["h3", "h3img", "qi21", "moss"]

    # (c) Pre-supplied transformer: default args preserve existing settings; explicit args apply
    for loader_fn, cls, cfg, extra_kw in (
        (load_minimax_h3_pipeline, QuantFuncMiniMaxH3Transformer3DModel, _make_h3_cfg(), {"pipeline_cls": _SpyPipeCls}),
        (load_minimax_h3_image_pipeline, QuantFuncMiniMaxH3ImageTransformer2DModel, _make_h3img_cfg(), {"pipeline_cls": _SpyPipeCls}),
        (load_qwenimage21_pipeline, QuantFuncQwenImage21Transformer2DModel, _make_qi21_cfg(), {"variant": "edit", "pipeline_cls": _SpyPipeCls}),
        (load_moss_image_pipeline, QuantFuncMOSSImageTransformer2DModel, _make_moss_cfg(), {"pipeline_cls": _SpyPipeCls}),
    ):
        pre = cls.from_pretrained(dummy_ckpt, config=cfg, lib=lib, torch_dtype=torch.float32, refs_speedup=True, condition_select=custom_cs)
        try:
            # Default refs_speedup=False, condition_select=None MUST NOT clobber existing settings
            loader_fn("dummy", transformer=pre, attach_hooks=False, scheduler="keep", **extra_kw)
            assert pre.refs_speedup is True and pre.condition_select == custom_cs

            # Explicit refs_speedup=True & condition_select apply onto pre-supplied transformer
            pre.set_refs_speedup(False)
            pre.set_condition_select(None)
            loader_fn("dummy", transformer=pre, attach_hooks=False, scheduler="keep", refs_speedup=True, condition_select=custom_cs, **extra_kw)
            assert pre.refs_speedup is True and pre.condition_select == custom_cs
        finally:
            pre.close()

    # (d) QuantFuncMOSSImagePipeline.__call__: Tensor normalization (3D CHW, 3D HWC, 4D [0,1], 4D [-1,1], 4D [0,255]), cache hit, per-call condition_select & minimal stub
    px_3d_chw = torch.rand(3, 64, 64, dtype=torch.float32)
    px_3d_hwc = torch.rand(64, 64, 3, dtype=torch.float32)
    px_4d_01 = torch.rand(1, 3, 64, 64, dtype=torch.float32)
    px_4d_m11 = torch.zeros(1, 3, 64, 64, dtype=torch.float32)
    px_4d_m11[..., :32, :32] = torch.rand(1, 3, 32, 32, dtype=torch.float32) * 2.0 - 1.0
    px_4d_255 = torch.randint(0, 256, (1, 3, 64, 64), dtype=torch.uint8)
    for raw_t in (px_3d_chw, px_3d_hwc, px_4d_01, px_4d_m11, px_4d_255):
        normed = _normalize_moss_ref_pixels_01(raw_t)
        assert tuple(normed.shape) == (1, 3, 64, 64)
        assert normed.dtype == torch.float32
        assert float(normed.min().item()) >= 0.0 and float(normed.max().item()) <= 1.0

    class _FakeMossVae:
        def encode(self, img: torch.Tensor) -> Any:
            h_lat = max(4, int(img.shape[-2]) // 32)
            w_lat = max(4, int(img.shape[-1]) // 32)
            return SimpleNamespace(latents=torch.zeros((1, 128, h_lat, w_lat), dtype=img.dtype, device=img.device))

        def decode(self, z: torch.Tensor) -> Any:
            return SimpleNamespace(sample=torch.zeros((1, 3, 64, 64), dtype=z.dtype, device=z.device))

    px_4d_m11_large = torch.zeros(1, 3, 320, 320, dtype=torch.float32)
    px_4d_m11_large[..., :160, :160] = torch.rand(1, 3, 160, 160, dtype=torch.float32) * 2.0 - 1.0
    moss_xfm = QuantFuncMOSSImageTransformer2DModel.from_pretrained(
        dummy_ckpt, config=_make_moss_cfg(), lib=lib, torch_dtype=torch.float32, refs_speedup=True
    )
    try:
        moss_pipe = QuantFuncMOSSImagePipeline(transformer=moss_xfm, vae=_FakeMossVae())
        # Count compute_condition_masks_parallel invocations across 3-step loop -> MUST be 1 (cache hit!)
        compute_count = 0
        orig_compute = base_mod.compute_condition_masks_parallel

        def _spy_compute(*a: Any, **kw: Any) -> Any:
            nonlocal compute_count
            compute_count += 1
            return orig_compute(*a, **kw)

        monkeypatch.setattr(base_mod, "compute_condition_masks_parallel", _spy_compute)
        moss_pipe(
            prompt_embeds=torch.randn(1, 8, 64),
            width=64,
            height=64,
            num_inference_steps=3,
            guidance_scale=1.0,
            image=px_4d_m11_large,
            output_type="latent",
        )
        assert compute_count == 1
        assert "step_ref_keep_masks" in lib.sessions[-1]["options"]

        # (ii) refs_speedup=False + per-call condition_select={"enabled": True} triggers normalization & mask
        moss_xfm.set_refs_speedup(False)
        compute_count = 0
        moss_pipe(
            prompt_embeds=torch.randn(1, 8, 64),
            width=64,
            height=64,
            num_inference_steps=2,
            guidance_scale=1.0,
            image=px_3d_hwc,
            condition_select={"enabled": True, "mode": "priority", "target_drop_ratio": 0.5},
            output_type="latent",
        )
        assert compute_count == 1
        assert sum(unpack_keep_mask_b64(lib.sessions[-1]["options"]["step_ref_keep_masks"][0]["keep_mask_b64"], 16)) == 8
    finally:
        moss_xfm.close()

    # (iii) Minimal _CudaSpyMossTransformer stub without _resolve_effective_condition_select -> zero errors, zero extra kwargs
    seen_stub_kw: list[dict[str, Any]] = []

    class _CudaSpyMossTransformer:
        _is_quantfunc_transformer = True
        dtype = torch.float32
        latent_channels = 128

        def _spatial_scale(self) -> int:
            return 16

        def reset_request_state(self) -> None:
            pass

        def __call__(self, latents: torch.Tensor, **kw: Any) -> tuple[torch.Tensor]:
            seen_stub_kw.append(dict(kw))
            return (torch.zeros_like(latents),)

    stub_pipe = QuantFuncMOSSImagePipeline(transformer=_CudaSpyMossTransformer(), vae=_FakeMossVae())  # type: ignore[arg-type]
    stub_pipe(
        prompt_embeds=torch.randn(1, 8, 64),
        width=64,
        height=64,
        num_inference_steps=1,
        guidance_scale=1.0,
        image=px_3d_chw,
        output_type="latent",
    )
    assert len(seen_stub_kw) == 1
    for absent_k in ("ref_pixels", "ref_keep_masks", "condition_keep_plan", "condition_select"):
        assert absent_k not in seen_stub_kw[0]


def test_serving_and_http_refs_speedup_overrides_and_isolation(tmp_path: Path) -> None:
    """U14: RuntimeOverrides, request_scope, ServingPipeline, stdlib HTTP & FastAPI TestClient anti-coercion + _FORBIDDEN_EXTRA_KWARGS."""
    from fastapi.testclient import TestClient

    from quantfunc.accelerate.serving import request_scope
    from quantfunc.pipelines.http_server import ServingHTTPController, build_app
    from quantfunc.pipelines.serving import ServingPipeline

    # (a) RuntimeOverrides strict bool validation & serialization
    ov_true = RuntimeOverrides.from_dict({"refs_speedup": True})
    assert ov_true.refs_speedup is True and not ov_true.is_empty()
    assert ov_true.to_dict() == {"refs_speedup": True}
    for bad in (1, 0, "true", None):
        with pytest.raises(ValueError, match="refs_speedup must be bool"):
            RuntimeOverrides.from_dict({"refs_speedup": bad})

    dummy_ckpt = _write_safetensors(tmp_path / "dummy.safetensors", {"w": ([2], "F32", b"\x00" * 8)})
    lib = FakeQFLib(engine_version=(0, 0, 26))
    qi = QuantFuncQwenImage21Transformer2DModel.from_pretrained(
        dummy_ckpt, config=_make_qi21_cfg(), lib=lib, torch_dtype=torch.float32
    )
    krea = QuantFuncKrea2Transformer2DModel.from_pretrained(
        dummy_ckpt, config=_make_krea_cfg(), lib=lib, torch_dtype=torch.float32
    )
    try:
        observed_in_pipe: list[tuple[bool, Any]] = []

        class _RecordingPipe:
            def __init__(self, transformer: Any, *, fail_prompt: str = "") -> None:
                self.transformer = transformer
                self.fail_prompt = fail_prompt

            def __call__(self, prompt: str = "", **kw: Any) -> Any:
                observed_in_pipe.append((bool(self.transformer.refs_speedup), self.transformer.condition_select))
                if self.fail_prompt and prompt == self.fail_prompt:
                    raise RuntimeError("simulated pipe failure")
                return {"prompt": prompt, "refs_speedup": bool(self.transformer.refs_speedup)}

        # (b) ServingPipeline.__init__(refs_speedup=True) & status()["transformers"][0]["refs_speedup"]
        with pytest.raises(ValueError, match="refs_speedup must be bool"):
            ServingPipeline(_RecordingPipe(qi), refs_speedup=1, attach_hooks=False)  # type: ignore[arg-type]

        srv = ServingPipeline(_RecordingPipe(qi, fail_prompt="explode"), refs_speedup=False, attach_hooks=False)
        try:
            assert srv.status()["transformers"][0]["refs_speedup"] is False
            # (c) Single-request refs_speedup=True applies inside request and restores cleanly after normal & error exit
            res = srv.generate("ok", refs_speedup=True)
            assert res["refs_speedup"] is True
            assert qi.refs_speedup is False
            assert srv.status()["transformers"][0]["refs_speedup"] is False

            with pytest.raises(RuntimeError, match="simulated pipe failure"):
                srv.generate("explode", refs_speedup=True)
            assert qi.refs_speedup is False

            # condition_select override restores cleanly
            srv.generate("cs_off", overrides={"refs_speedup": True, "condition_select": {"enabled": False}})
            assert observed_in_pipe[-1][0] is True
            assert observed_in_pipe[-1][1] == ConditionSelectConfig(enabled=False)
            assert qi.refs_speedup is False and qi.condition_select is None

            # (d) Conflicting refs_speedup in generate() and request_scope() -> ValueError
            with pytest.raises(ValueError, match="Conflicting refs_speedup"):
                srv.generate("conflict", refs_speedup=True, overrides={"refs_speedup": False})
            with pytest.raises(ValueError, match="Conflicting refs_speedup"):
                with request_scope(srv.pipe, overrides={"refs_speedup": False}, refs_speedup=True):
                    pass

            # (f) FastAPI TestClient real HTTP assertions (anti-coercion + _FORBIDDEN_EXTRA_KWARGS + conflict)
            app = build_app(srv)
            client = TestClient(app)
            assert client.get("/v1/status").json()["transformers"][0]["refs_speedup"] is False

            r_ok = client.post("/v1/generate", json={"prompt": "fast_ok", "refs_speedup": True})
            assert r_ok.status_code == 200 and r_ok.json()["result"]["refs_speedup"] is True
            assert qi.refs_speedup is False

            # Anti-Pydantic-coercion: int 1 / 0 and string "true" MUST return 400 (NOT coerced to bool!)
            for bad_rs in (1, 0, "true", "false"):
                r_bad = client.post("/v1/generate", json={"prompt": "bad", "refs_speedup": bad_rs})
                assert r_bad.status_code in (400, 422), f"Expected 400/422 for refs_speedup={bad_rs!r}, got {r_bad.status_code}"

            # Top-level vs overrides conflict -> HTTP 400
            r_conf = client.post(
                "/v1/generate",
                json={"prompt": "conf", "refs_speedup": True, "overrides": {"refs_speedup": False}},
            )
            assert r_conf.status_code == 400

            # _FORBIDDEN_EXTRA_KWARGS blocks ref_pixels, ref_keep_masks, condition_keep_plan, refs_speedup, condition_select
            for bad_k in ("ref_pixels", "ref_keep_masks", "condition_keep_plan", "refs_speedup", "condition_select"):
                r_top = client.post("/v1/generate", json={"prompt": "x", "extra_kwargs": {bad_k: []}})
                assert r_top.status_code == 400, f"top-level extra_kwargs[{bad_k!r}] was not blocked"
                r_stg = client.post(
                    "/v1/generate",
                    json={"prompt": "x", "stages": [{"name": "s1", "extra_kwargs": {bad_k: []}}]},
                )
                assert r_stg.status_code == 400, f"stages[0].extra_kwargs[{bad_k!r}] was not blocked"

            # Stdlib controller parity check
            ctrl = ServingHTTPController(srv)
            code_ok, body_ok, _ = ctrl.generate({"prompt": "std_ok", "refs_speedup": True})
            assert code_ok == 200 and body_ok["result"]["refs_speedup"] is True
            code_bad, _, _ = ctrl.generate({"prompt": "std_bad", "refs_speedup": 1})
            assert code_bad == 400
        finally:
            srv.close()

        # (e) Unsupported model (Krea2): HTTP 400 "unsupported" + atomic rollback of prior dials (quality_enhance)
        srv_krea = ServingPipeline(_RecordingPipe(krea), attach_hooks=False)
        try:
            assert krea.quality_enhance is False and krea.refs_speedup is False
            app_krea = build_app(srv_krea)
            client_krea = TestClient(app_krea)
            r_unsup = client_krea.post(
                "/v1/generate",
                json={"prompt": "krea", "quality_enhance": True, "refs_speedup": True},
            )
            assert r_unsup.status_code == 400
            assert r_unsup.json()["error"] == "unsupported"
            # Atomic rollback: quality_enhance MUST be restored to False!
            assert krea.quality_enhance is False
            assert krea.refs_speedup is False
        finally:
            srv_krea.close()
    finally:
        qi.close()
        krea.close()


def test_dct8_matrix_cold_concurrent_no_deadlock() -> None:
    """U17: Cold-cache 8-thread concurrent _dct8_matrix() & torch.from_numpy() completes deadlock-free."""
    import threading

    providers_mod._dct8_matrix.cache_clear()
    num_threads = 8
    barrier = threading.Barrier(num_threads)
    results: list[np.ndarray | None] = [None] * num_threads
    errors: list[BaseException] = []

    def _worker(idx: int) -> None:
        try:
            barrier.wait(timeout=5.0)
            mat = providers_mod._dct8_matrix()
            t_mat = torch.from_numpy(mat).to(dtype=torch.float32)
            assert tuple(t_mat.shape) == (8, 8)
            results[idx] = mat
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(num_threads)]
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=5.0)
        assert not th.is_alive(), "Deadlock detected in cold _dct8_matrix() initialization!"

    assert errors == []
    ref = results[0]
    assert ref is not None and ref.shape == (8, 8) and ref.dtype == np.float32
    for res in results[1:]:
        assert res is not None and np.array_equal(res, ref)


def test_refs_speedup_mutation_arms(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """M1, M2, M3, M4, M8: Verify mutating each core invariant turns the corresponding assertion RED."""
    import dataclasses

    from fastapi.testclient import TestClient

    from quantfunc.core.cond_select import build_refs_speedup_config
    from quantfunc.core.session import StagedSchedule
    from quantfunc.pipelines import http_server as http_mod
    from quantfunc.pipelines.minimax_h3 import make_minimax_h3_two_stage_stages
    from quantfunc.pipelines.serving import ServingPipeline
    from quantfunc.sampling.runner import MultiStageRunner

    fg_img = _make_textured_quadrant_image(320, 320)
    dummy_ckpt = _write_safetensors(tmp_path / "mut.safetensors", {"w": ([2], "F32", b"\x00" * 8)})
    lib = FakeQFLib(engine_version=(0, 0, 26))

    h3 = QuantFuncMiniMaxH3Transformer3DModel.from_pretrained(
        dummy_ckpt, config=_make_h3_cfg(), lib=lib, torch_dtype=torch.float32, refs_speedup=True
    )
    h3img = QuantFuncMiniMaxH3ImageTransformer2DModel.from_pretrained(
        dummy_ckpt, config=_make_h3img_cfg(), lib=lib, torch_dtype=torch.float32, refs_speedup=True
    )
    try:
        ref_img = torch.randn(1, 24, 1, 20, 20)
        vid = torch.randn(1, 24, 2, 8, 8)
        aud = torch.randn(1, 16, 2, 4)
        txt = torch.randn(1, 8, 64)

        # ── M1: Reversing precedence (checking _refs_speedup before _condition_select_config) turns U09 RED ──
        h3.set_condition_select(ConditionSelectConfig(enabled=False))
        assert h3.effective_condition_select() == ConditionSelectConfig(enabled=False)
        with monkeypatch.context() as mp:
            mp.setattr(
                h3,
                "_resolve_effective_condition_select",
                lambda explicit_override=None, **kw: (build_refs_speedup_config(adaptive_schedule=True), True),
            )
            h3.set_av_conditions(refs=[{"kind": "image", "latent": ref_img, "pixels": fg_img}])
            h3(vid, audio_hidden_states=aud, encoder_hidden_states=txt, timestep=0.5)
            with pytest.raises(AssertionError):
                assert "keep_mask_b64" not in lib.sessions[-1]["options"]["av_conds"][0]
        h3.reset_request_state()
        h3.set_condition_select(None)

        # ── M2: Freezing cond_select_schedule eagerly inside set_av_conditions / set_image_conditions turns U06/U10 RED ──
        h3.set_av_conditions(refs=[{"kind": "image", "latent": ref_img, "pixels": fg_img}])
        assert h3._av_conditions is not None
        h3._av_conditions["cond_select_schedule"] = {"mode": "prefix_sparse_tail_full", "dense_tail_steps": 2}
        h3.set_staged_schedule(StagedSchedule(sigmas=(1.0, 0.75, 0.5, 0.25, 0.0), num_steps=4))
        h3.end_session_if_open()
        h3(vid, audio_hidden_states=aud, encoder_hidden_states=txt, timestep=0.5)
        with pytest.raises(AssertionError):
            assert lib.sessions[-1]["options"]["cond_select_schedule"] == {"mode": "prefix_sparse_tail_full", "dense_tail_steps": 1}

        h3img.set_image_conditions(refs=[{"kind": "image", "latent": ref_img, "pixels": fg_img}])
        # Production leaves _active_cond_select_schedule deferred (None) when is_auto=True:
        assert h3img._active_cond_select_schedule is None
        # Mutate M2: eagerly freezing _active_cond_select_schedule inside set_image_conditions to static/0
        # causes a subsequent explicit schedule_mode="prefix_sparse_tail_full" to emit stale static/0!
        h3img._active_cond_select_schedule = {"mode": "static", "dense_tail_steps": 0}
        with h3img.sampling_session(
            width=128,
            height=128,
            num_steps=6,
            sigmas=(1.0, 0.8, 0.6, 0.4, 0.2, 0.0),
            options={
                "text_keep_plan": {
                    "orig_len": 4,
                    "keep_mask_b64": pack_keep_mask_b64([True, True, False, True]),
                }
            },
        ):
            pass
        assert lib.sessions[-1]["options"]["cond_select_schedule"] == {"mode": "static", "dense_tail_steps": 0}
        with pytest.raises(AssertionError):
            assert h3img._active_cond_select_schedule is None
        h3img.reset_request_state()
        h3img.set_refs_speedup(True)

        # ── M3: Unconditionally using sigmas[-1] when len(sigmas) == num_steps turns U10 RED ──
        h3.reset_request_state()
        h3.set_av_conditions(refs=[{"kind": "image", "latent": ref_img, "pixels": fg_img}])
        sched_no_zero = StagedSchedule(sigmas=(1.0, 0.75, 0.5, 0.25), num_steps=4)
        h3.set_staged_schedule(sched_no_zero)
        h3(vid, audio_hidden_states=aud, encoder_hidden_states=txt, timestep=0.5)
        assert lib.sessions[-1]["options"]["cond_select_schedule"] == {"mode": "prefix_sparse_tail_full", "dense_tail_steps": 1}
        with monkeypatch.context() as mp:
            mp.setattr(
                h3,
                "_resolve_refs_speedup_step_context",
                lambda: (sched_no_zero.num_steps, True, float(sched_no_zero.sigmas[-1])),
            )
            h3.end_session_if_open()
            h3(vid, audio_hidden_states=aud, encoder_hidden_states=txt, timestep=0.5)
            with pytest.raises(AssertionError):
                assert lib.sessions[-1]["options"]["cond_select_schedule"] == {"mode": "prefix_sparse_tail_full", "dense_tail_steps": 1}

        # ── M4: Clobbering explicit condition_select inside two-stage turns U12 RED ──
        h3.reset_request_state()
        explicit_off = ConditionSelectConfig(enabled=False)
        h3.set_condition_select(explicit_off)
        seen_stage_cs: list[Any] = []

        class _ClobberPipe:
            def __init__(self) -> None:
                self.transformer = h3

            def __call__(self, **kw: Any) -> Any:
                seen_stage_cs.append(self.transformer.condition_select)
                return SimpleNamespace(frames=torch.zeros((1, 24, 2, 8, 8)), audio=torch.zeros((1, 16, 2, 4)))

        stages_m4 = make_minimax_h3_two_stage_stages(
            width=128, height=128, num_frames=5, total_steps=4, split_step=1, output_type="latent"
        )
        MultiStageRunner(stages_m4).run(_ClobberPipe(), prompt="m4_clean")
        assert seen_stage_cs == [explicit_off, explicit_off]

        # Simulate M4 bug: overriding transformer.condition_select during Stage 1 clobbers explicit_off -> U12 turns RED
        seen_stage_cs.clear()
        stages_m4[0] = dataclasses.replace(
            stages_m4[0], transformer_overrides={"condition_select": build_refs_speedup_config()}
        )
        MultiStageRunner(stages_m4).run(_ClobberPipe(), prompt="m4_mut")
        with pytest.raises(AssertionError):
            assert seen_stage_cs == [explicit_off, explicit_off]

        # ── M8(1): Ignoring fwd_is_auto in include_auto_masks leaks stale _auto_keep_mask into explicit condition_select -> U09 RED ──
        h3.reset_request_state()
        h3.set_condition_select(None)
        h3.set_av_conditions(refs=[{"kind": "image", "latent": ref_img, "pixels": fg_img}])
        h3.set_condition_select(ConditionSelectConfig(enabled=True, mode="priority", target_drop_ratio=0.5))
        # Production serialize with include_auto_masks=False strips auto mask; buggy include_auto_masks=True leaks it!
        buggy_conds, _ = h3._serialize_av_conditions(torch.device("cpu"), include_auto_masks=True)
        with pytest.raises(AssertionError):
            assert all("keep_mask_b64" not in c for c in buggy_conds)

        # ── M8(2): Removing "ref_pixels" from _FORBIDDEN_EXTRA_KWARGS breaks U14 HTTP rejection -> RED ──
        srv = ServingPipeline(_ClobberPipe(), attach_hooks=False)
        try:
            with monkeypatch.context() as mp:
                mp.setattr(http_mod, "_FORBIDDEN_EXTRA_KWARGS", http_mod._FORBIDDEN_EXTRA_KWARGS - {"ref_pixels"})
                client_mut = TestClient(http_mod.build_app(srv))
                r_mut = client_mut.post("/v1/generate", json={"prompt": "x", "extra_kwargs": {"ref_pixels": []}})
                with pytest.raises(AssertionError):
                    assert r_mut.status_code == 400
        finally:
            srv.close()

        # ── M8(3): Typing GenerateRequest.refs_speedup as bool | None lets FastAPI/Pydantic v2 coerce 1 -> True -> U14 RED ──
        from fastapi import FastAPI
        from pydantic import BaseModel

        class _BuggyReq(BaseModel):
            prompt: str = ""
            refs_speedup: bool | None = None

        buggy_app = FastAPI()

        def _buggy_gen(req: Any) -> dict[str, Any]:
            return {"refs_speedup": req.refs_speedup}

        _buggy_gen.__annotations__["req"] = _BuggyReq
        buggy_app.post("/v1/generate")(_buggy_gen)

        r_buggy = TestClient(buggy_app).post("/v1/generate", json={"prompt": "hi", "refs_speedup": 1})
        assert r_buggy.status_code == 200 and r_buggy.json()["refs_speedup"] is True
        with pytest.raises(AssertionError):
            assert r_buggy.status_code in (400, 422)
    finally:
        h3.close()
        h3img.close()


def test_refs_speedup_full_branch_coverage_closure(tmp_path: Path) -> None:
    """Close remaining edge/fallback branches across base, h3, h3_image, moss, pipelines/_common, serving."""
    from PIL import Image

    import quantfunc.models.minimax_h3 as h3_mod
    from quantfunc.accelerate.serving import request_scope
    from quantfunc.core.cond_select import ConditionKeepPlan, ConditionSelectionSchedule, CondKeepEntry
    from quantfunc.models.krea2 import QuantFuncKrea2Transformer2DModel
    from quantfunc.models.qwenimage21 import QuantFuncQwenImage21Transformer2DModel
    from quantfunc.pipelines._common import apply_loader_cond_select_options
    from quantfunc.pipelines.minimax_h3 import make_minimax_h3_two_stage_stages
    from quantfunc.pipelines.minimax_h3_image import QuantFuncMiniMaxH3ImagePipeline
    from quantfunc.pipelines.moss_image import QuantFuncMOSSImagePipeline, _normalize_moss_ref_pixels_01
    from quantfunc.pipelines.serving import ServingPipeline
    from quantfunc.sampling.runner import MultiStageRunner

    fg_img = _make_textured_quadrant_image(128, 128)
    fg_u8 = (
        fg_img
        if fg_img.dtype == np.uint8
        else (np.clip(fg_img, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    )
    fg_pil = Image.fromarray(fg_u8)
    img_path = tmp_path / "ref_img.png"
    fg_pil.save(img_path)
    dummy_ckpt = _write_safetensors(tmp_path / "cov.safetensors", {"w": ([2], "F32", b"\x00" * 8)})
    lib = FakeQFLib(engine_version=(0, 0, 26))

    # ── 1. MOSS _normalize_moss_ref_pixels_01: float [0,255], PIL, Path, bad ndim, bad channels ──
    px_f255 = _normalize_moss_ref_pixels_01(torch.full((1, 3, 16, 16), 127.5, dtype=torch.float32))
    assert tuple(px_f255.shape) == (1, 3, 16, 16) and float(px_f255.mean().item()) == pytest.approx(0.5, abs=1e-3)
    px_pil = _normalize_moss_ref_pixels_01(fg_pil)
    assert tuple(px_pil.shape) == (1, 3, 128, 128)
    px_file = _normalize_moss_ref_pixels_01(img_path)
    assert tuple(px_file.shape) == (1, 3, 128, 128)
    for bad_ndim in (torch.zeros(16, 16), torch.zeros(1, 1, 3, 16, 16)):
        with pytest.raises(ValueError, match="3D or 4D"):
            _normalize_moss_ref_pixels_01(bad_ndim)
    for bad_ch in (torch.zeros(1, 4, 16, 16), torch.zeros(1, 1, 16, 16)):
        with pytest.raises(ValueError, match="3 RGB channels"):
            _normalize_moss_ref_pixels_01(bad_ch)

    # ── 2. QuantFuncMOSSImagePipeline.__call__: ref_keep_masks, condition_keep_plan, minimal stubs ──
    class _MossVaeStub:
        def encode(self, img: torch.Tensor) -> Any:
            return SimpleNamespace(latents=torch.zeros((1, 128, 4, 4), dtype=img.dtype, device=img.device))

        def decode(self, z: torch.Tensor) -> Any:
            return SimpleNamespace(sample=torch.zeros((1, 3, 64, 64), dtype=z.dtype, device=z.device))

    seen_moss_kw: list[dict[str, Any]] = []

    class _StubMossWithEff:
        _is_quantfunc_transformer = True
        dtype = torch.float32
        latent_channels = 128

        def _spatial_scale(self) -> int:
            return 16

        def reset_request_state(self) -> None:
            pass

        def effective_condition_select(self) -> ConditionSelectConfig:
            return ConditionSelectConfig(enabled=True, mode="priority", target_drop_ratio=0.5)

        def __call__(self, latents: torch.Tensor, **kw: Any) -> tuple[torch.Tensor]:
            seen_moss_kw.append(dict(kw))
            return (torch.zeros_like(latents),)

    plan_stub = ConditionKeepPlan(
        entries=(
            CondKeepEntry(
                cond_index=0,
                orig_grid=(1, 4, 4),
                keep_mask=tuple([True] * 8 + [False] * 8),
            ),
        ),
        schedule=ConditionSelectionSchedule(mode="static", dense_tail_steps=0),
    )
    stub_moss_pipe = QuantFuncMOSSImagePipeline(transformer=_StubMossWithEff(), vae=_MossVaeStub())  # type: ignore[arg-type]
    # (a) stub with effective_condition_select() (no _resolve_effective_condition_select)
    stub_moss_pipe(
        prompt_embeds=torch.randn(1, 8, 64),
        width=64,
        height=64,
        num_inference_steps=1,
        guidance_scale=1.0,
        image=fg_pil,
        output_type="latent",
    )
    assert "ref_pixels" in seen_moss_kw[-1]
    # (b) explicit mapping condition_select + ref_keep_masks + condition_keep_plan forwarding
    stub_moss_pipe(
        prompt_embeds=torch.randn(1, 8, 64),
        width=64,
        height=64,
        num_inference_steps=1,
        guidance_scale=1.0,
        image=fg_pil,
        condition_select={"enabled": True, "mode": "priority", "target_drop_ratio": 0.5},
        ref_keep_masks=[[True] * 8 + [False] * 8],
        condition_keep_plan=plan_stub,
        output_type="latent",
    )
    assert "ref_keep_masks" in seen_moss_kw[-1] and "condition_keep_plan" in seen_moss_kw[-1]
    # (c) explicit ConditionSelectConfig object branch (isinstance mapping False)
    stub_moss_pipe(
        prompt_embeds=torch.randn(1, 8, 64),
        width=64,
        height=64,
        num_inference_steps=1,
        guidance_scale=1.0,
        image=fg_pil,
        condition_select=ConditionSelectConfig(enabled=True, mode="priority", target_drop_ratio=0.5),
        output_type="latent",
    )
    assert "ref_pixels" in seen_moss_kw[-1]

    # ── 3. QuantFuncMiniMaxH3ImagePipeline end-to-end with refs_speedup=True on PIL & 4D pixel tensor ──
    h3img = QuantFuncMiniMaxH3ImageTransformer2DModel.from_pretrained(
        dummy_ckpt, config=_make_h3img_cfg(), lib=lib, torch_dtype=torch.float32, refs_speedup=True
    )
    h3 = QuantFuncMiniMaxH3Transformer3DModel.from_pretrained(
        dummy_ckpt, config=_make_h3_cfg(), lib=lib, torch_dtype=torch.float32
    )
    krea = QuantFuncKrea2Transformer2DModel.from_pretrained(
        dummy_ckpt, config={"in_channels": 16, "joint_attention_dim": 64, "patch_size": 2}, lib=lib, torch_dtype=torch.float32
    )
    qwen = QuantFuncQwenImage21Transformer2DModel.from_pretrained(
        dummy_ckpt, config=_make_qi21_cfg(), lib=lib, torch_dtype=torch.float32, refs_speedup=True
    )
    try:
        class _H3ImgVaeStub:
            def encode(self, img: torch.Tensor) -> Any:
                h_l = max(2, int(img.shape[-2]) // 16)
                w_l = max(2, int(img.shape[-1]) // 16)
                return SimpleNamespace(latents=torch.zeros((1, 24, 1, h_l, w_l), dtype=torch.float32))

            def decode(self, z: torch.Tensor) -> Any:
                return SimpleNamespace(sample=torch.zeros((1, 3, 1, 128, 128), dtype=torch.float32))

        class _H3ImgSchedStub:
            def set_timesteps(self, num_inference_steps: int, sigmas: Any = None, device: Any = None) -> None:
                self.timesteps = torch.tensor(list(sigmas[:-1]) if sigmas is not None else [1.0] * num_inference_steps)

            def step(self, model_output: torch.Tensor, timestep: Any, sample: torch.Tensor, **kw: Any) -> Any:
                del timestep, kw
                return SimpleNamespace(prev_sample=sample - 0.1 * model_output)

        h3img_pipe = QuantFuncMiniMaxH3ImagePipeline(
            transformer=h3img, vae=_H3ImgVaeStub(), scheduler=_H3ImgSchedStub()
        )
        # Call with PIL.Image, 4D pixel tensor, and 5D pixel tensor -> exercises _prepare_ref_conditions & __call__ _resolve_h3_image_cond_select
        for ref_input in (
            fg_pil,
            torch.rand(1, 3, 128, 128, dtype=torch.float32),
            torch.rand(1, 3, 1, 128, 128, dtype=torch.float32),
        ):
            h3img_pipe(
                prompt_embeds=torch.randn(1, 8, 64),
                width=128,
                height=128,
                num_inference_steps=6,
                sigmas=[1.0, 0.8, 0.6, 0.4, 0.2, 0.0],
                guidance_scale=1.0,
                image=ref_input,
                output_type="latent",
            )
            opts_pipe = lib.sessions[-1]["options"]
            assert "keep_mask_b64" in opts_pipe["av_conds"][0]
            assert opts_pipe["cond_select_schedule"] == {"mode": "static", "dense_tail_steps": 0}

        # ── 4. ServingPipeline.__init__ multi-transformer rollback + plain stub without set_refs_speedup ──
        h3.set_refs_speedup(False)
        pipe_dual_real = SimpleNamespace(transformer=h3, transformer_2=krea)
        with pytest.raises(UnsupportedError):
            ServingPipeline(pipe_dual_real, refs_speedup=True, attach_hooks=False)
        assert h3.refs_speedup is False  # atomically rolled back!

        plain_xfm = SimpleNamespace(_is_quantfunc_transformer=True)
        pipe_dual_stub = SimpleNamespace(transformer=plain_xfm, transformer_2=krea)
        with pytest.raises(UnsupportedError):
            ServingPipeline(pipe_dual_stub, refs_speedup=True, attach_hooks=False)
        assert plain_xfm.refs_speedup is False  # rolled back via setattr branch!

        # ── 5. accelerate/serving.py: non-bool refs_speedup, matching override, minimal stub fallback ──
        pipe_single = SimpleNamespace(transformer=h3)
        with pytest.raises(ValueError, match="refs_speedup must be bool"):
            with request_scope(pipe_single, refs_speedup=1):  # type: ignore[arg-type]
                pass
        with request_scope(pipe_single, refs_speedup=True, overrides={"refs_speedup": True}):
            assert h3.refs_speedup is True
        assert h3.refs_speedup is False

        stub_no_attr = SimpleNamespace(_is_quantfunc_transformer=True)
        pipe_stub_scope = SimpleNamespace(transformer=stub_no_attr)
        with request_scope(pipe_stub_scope, refs_speedup=True):
            assert stub_no_attr.refs_speedup is True
        assert stub_no_attr.refs_speedup is False

        # ── 6. pipelines/_common.py: apply_loader_cond_select_options direct attribute fallback ──
        bare_xfm = SimpleNamespace()
        apply_loader_cond_select_options(
            bare_xfm, refs_speedup=True, condition_select=ConditionSelectConfig(enabled=False)
        )
        assert bare_xfm.refs_speedup is True
        assert bare_xfm.condition_select == ConditionSelectConfig(enabled=False)

        # ── 7. models/base.py remaining branches ──
        h3.refs_speedup = True
        assert h3.refs_speedup is True
        with pytest.raises(TypeError, match="condition_select must be"):
            h3._coerce_condition_select_arg(123)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="is_terminal_stage must be bool"):
            with h3.refs_speedup_stage_context(4, is_terminal_stage=1):  # type: ignore[arg-type]
                pass
        with pytest.raises(ValueError, match="num_steps must be"):
            with h3.refs_speedup_stage_context(-1):
                pass
        # Explicit session step-context branches: len(sigmas) == num_steps (else None) & num_steps=None with sigmas
        h3._session_tracker._explicit_session = SimpleNamespace(num_steps=4, sigmas=(1.0, 0.75, 0.5, 0.25))
        assert h3._resolve_refs_speedup_step_context() == (4, True, None)
        h3._session_tracker._explicit_session = SimpleNamespace(num_steps=None, sigmas=(1.0, 0.75, 0.5, 0.25, 0.0))
        assert h3._resolve_refs_speedup_step_context() == (4, True, 0.0)
        h3._session_tracker._explicit_session = None

        with pytest.raises(UnsupportedError):
            krea._resolve_effective_condition_select(ConditionSelectConfig(enabled=True))
        with pytest.raises(UnsupportedError):
            krea.set_ref_pixels([fg_img])
        with pytest.raises(ValueError, match="ref_pixels length"):
            qwen(
                torch.randn(1, 16, 4, 4),
                encoder_hidden_states=torch.randn(1, 8, 64),
                timestep=0.5,
                ref_latents=[torch.randn(1, 16, 4, 4), torch.randn(1, 16, 4, 4)],
                ref_pixels=[fg_img],
            )

        # ── 8. models/minimax_h3.py & minimax_h3_image.py fallback schedule branches ──
        assert h3_mod._spec_auto_mask_flags(None) == ((), (), ())
        ref_lat = torch.randn(1, 24, 1, 8, 8)
        manual_b64 = pack_keep_mask_b64([True] * 8 + [False] * 8)
        # H3: bind explicit keep_mask_b64 while refs_speedup=True (defers schedule to None), then disable refs_speedup -> static/0 fallback
        h3.reset_request_state()
        h3.set_refs_speedup(True)
        h3.set_av_conditions(refs=[{"kind": "image", "latent": ref_lat, "keep_mask_b64": manual_b64}])
        h3.set_refs_speedup(False)
        h3(torch.randn(1, 24, 2, 8, 8), audio_hidden_states=torch.randn(1, 16, 2, 4), encoder_hidden_states=torch.randn(1, 8, 64), timestep=0.5)
        assert lib.sessions[-1]["options"]["cond_select_schedule"] == {"mode": "static", "dense_tail_steps": 0}

        # H3-Image: text_keep_plan while refs_speedup=True (lines 544-545), then disable refs_speedup -> sampling_session (745-746) & forward (973-974)
        h3img.reset_request_state()
        h3img.set_refs_speedup(True)
        tkp_manual = {"orig_len": 4, "keep_mask_b64": pack_keep_mask_b64([True, True, False, True])}
        h3img.set_image_conditions(refs=[{"kind": "image", "latent": ref_lat}], text_keep_plan=tkp_manual)
        assert h3img._active_cond_select_schedule is None
        h3img.set_refs_speedup(False)
        sig6 = (1.0, 0.8, 0.6, 0.4, 0.2, 0.0)
        with h3img.sampling_session(width=128, height=128, num_steps=6, sigmas=sig6):
            pass
        assert lib.sessions[-1]["options"]["cond_select_schedule"] == {"mode": "static", "dense_tail_steps": 0}
        h3img.end_session_if_open()
        h3img(torch.randn(1, 24, 1, 8, 8), encoder_hidden_states=torch.randn(1, 4, 64), timestep=0.8, sample_sigmas=sig6)
        assert lib.sessions[-1]["options"]["cond_select_schedule"] == {"mode": "static", "dense_tail_steps": 0}

        # ── 9. pipelines/minimax_h3.py: stage2_conditioning_builder custom dict return (776-778) ──
        builder_called: list[bool] = []

        def _custom_s2_builder(pipe: Any, stage: Any, bundle: Any, kw: dict[str, Any]) -> dict[str, Any]:
            del pipe, stage, bundle
            builder_called.append(True)
            out = dict(kw)
            out["custom_marker"] = "ok"
            return out

        class _Pipe2S:
            def __init__(self) -> None:
                self.transformer = h3

            def __call__(self, **kw: Any) -> Any:
                return SimpleNamespace(frames=torch.zeros((1, 24, 2, 8, 8)), audio=torch.zeros((1, 16, 2, 4)))

        stages_cb = make_minimax_h3_two_stage_stages(
            width=128,
            height=128,
            num_frames=5,
            total_steps=4,
            split_step=1,
            output_type="latent",
            stage2_conditioning_builder=_custom_s2_builder,
        )
        MultiStageRunner(stages_cb).run(_Pipe2S(), prompt="cb")
        assert builder_called == [True]
    finally:
        h3img.close()
        h3.close()
        krea.close()
        qwen.close()


def test_real_source_level_mutations_m1_to_m4_and_m6(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Real source-text mutations compiled from production files proving M1, M2, M3, M4, M6 fail real assertions."""
    import ast
    import inspect
    import textwrap

    import quantfunc.core.lora as lora_mod
    import quantfunc.models.base as base_mod
    import quantfunc.models.minimax_h3 as h3_mod
    import quantfunc.models.minimax_h3_image as h3i_mod
    import quantfunc.pipelines.minimax_h3 as h3_pipe_mod
    from quantfunc.core.session import StagedSchedule
    from quantfunc.sampling.runner import MultiStageRunner

    def _compile_mutated_fn(fn: Any, old_snippet: str, new_snippet: str) -> Any:
        src = textwrap.dedent(inspect.getsource(fn))
        assert old_snippet in src, f"Mutation target not found in real source of {fn.__qualname__}: {old_snippet!r}"
        mut_src = src.replace(old_snippet, new_snippet, 1)
        assert mut_src != src
        # Validate syntax via AST before compiling in real module globals
        ast.parse(mut_src)
        ns = dict(fn.__globals__)
        exec(compile(mut_src, f"<mutated:{fn.__qualname__}>", "exec"), ns)
        return ns[fn.__name__]

    fg_img = _make_textured_quadrant_image(320, 320)
    dummy_ckpt = _write_safetensors(tmp_path / "minimax-h3-fl2va-r128.safetensors", {"w": ([2], "F32", b"\x00" * 8)})
    lib = FakeQFLib(engine_version=(0, 0, 26))

    h3 = QuantFuncMiniMaxH3Transformer3DModel.from_pretrained(
        dummy_ckpt, config=_make_h3_cfg(), lib=lib, torch_dtype=torch.float32, refs_speedup=True
    )
    h3img = QuantFuncMiniMaxH3ImageTransformer2DModel.from_pretrained(
        dummy_ckpt, config=_make_h3img_cfg(), lib=lib, torch_dtype=torch.float32, refs_speedup=True
    )
    try:
        ref_img = torch.randn(1, 24, 1, 20, 20)
        vid = torch.randn(1, 24, 2, 8, 8)
        aud = torch.randn(1, 16, 2, 4)
        txt = torch.randn(1, 8, 64)

        # ── Real Source Mutation M1: swap _refs_speedup ahead of _condition_select_config in base.py ──
        mut_m1 = _compile_mutated_fn(
            base_mod.QuantFuncBaseTransformer._resolve_effective_condition_select,
            "    if self._condition_select_config is not None:\n"
            "        return self._condition_select_config, False\n"
            "    if self._refs_speedup and self._supports_condition_select:",
            "    if self._refs_speedup and self._supports_condition_select:\n"
            "        return build_refs_speedup_config(adaptive_schedule=self._refs_speedup_adaptive_schedule), True\n"
            "    if self._condition_select_config is not None:\n"
            "        return self._condition_select_config, False\n"
            "    if False:",
        )
        h3.set_condition_select(ConditionSelectConfig(enabled=False))
        assert h3.effective_condition_select() == ConditionSelectConfig(enabled=False)
        with monkeypatch.context() as mp:
            mp.setattr(base_mod.QuantFuncBaseTransformer, "_resolve_effective_condition_select", mut_m1)
            with pytest.raises(AssertionError):
                assert h3.effective_condition_select() == ConditionSelectConfig(enabled=False)
        h3.set_condition_select(None)

        # ── Real Source Mutation M2 (H3): eagerly freeze schedule inside minimax_h3._validate_av_condition_spec ──
        mut_m2_h3 = _compile_mutated_fn(
            h3_mod.QuantFuncMiniMaxH3Transformer3DModel._validate_av_condition_spec,
            "        elif is_auto:\n            eff_schedule = None",
            "        elif is_auto:\n            eff_schedule = eff_cfg.resolved_schedule.to_wire_dict()",
        )
        with monkeypatch.context() as mp:
            mp.setattr(h3_mod.QuantFuncMiniMaxH3Transformer3DModel, "_validate_av_condition_spec", mut_m2_h3)
            h3.reset_request_state()
            h3.set_av_conditions(refs=[{"kind": "image", "latent": ref_img, "pixels": fg_img}])
            h3.set_staged_schedule(StagedSchedule(sigmas=(1.0, 0.75, 0.5, 0.25, 0.0), num_steps=4))
            h3(vid, audio_hidden_states=aud, encoder_hidden_states=txt, timestep=0.5)
            with pytest.raises(AssertionError):
                assert lib.sessions[-1]["options"]["cond_select_schedule"] == {
                    "mode": "prefix_sparse_tail_full",
                    "dense_tail_steps": 1,
                }

        # ── Real Source Mutation M2 (H3-Image): eagerly freeze schedule inside minimax_h3_image._validate_image_refs ──
        mut_m2_h3i = _compile_mutated_fn(
            h3i_mod.QuantFuncMiniMaxH3ImageTransformer2DModel._validate_image_refs,
            "        elif is_auto:\n            eff_sched = None",
            "        elif is_auto:\n            eff_sched = eff_cfg.resolved_schedule.to_wire_dict()",
        )
        with monkeypatch.context() as mp:
            mp.setattr(h3i_mod.QuantFuncMiniMaxH3ImageTransformer2DModel, "_validate_image_refs", mut_m2_h3i)
            h3img.reset_request_state()
            h3img.set_image_conditions(refs=[{"kind": "image", "latent": ref_img, "pixels": fg_img}])
            with pytest.raises(AssertionError):
                assert h3img._active_cond_select_schedule is None

        # ── Real Source Mutation M3: break len(sigmas) == n_steps + 1 check in base._resolve_refs_speedup_step_context ──
        mut_m3 = _compile_mutated_fn(
            base_mod.QuantFuncBaseTransformer._resolve_refs_speedup_step_context,
            "if (sigmas is not None and len(sigmas) == n_steps + 1)",
            "if (sigmas is not None and len(sigmas) > 0)",
        )
        with monkeypatch.context() as mp:
            mp.setattr(base_mod.QuantFuncBaseTransformer, "_resolve_refs_speedup_step_context", mut_m3)
            h3.reset_request_state()
            h3.set_av_conditions(refs=[{"kind": "image", "latent": ref_img, "pixels": fg_img}])
            h3.set_staged_schedule(StagedSchedule(sigmas=(1.0, 0.75, 0.5, 0.25), num_steps=4))
            h3(vid, audio_hidden_states=aud, encoder_hidden_states=txt, timestep=0.5)
            with pytest.raises(AssertionError):
                assert lib.sessions[-1]["options"]["cond_select_schedule"] == {
                    "mode": "prefix_sparse_tail_full",
                    "dense_tail_steps": 1,
                }

        # ── Real Source Mutation M4: clobber explicit condition_select inside pipelines/minimax_h3._stage_refs_speedup_scope ──
        mut_m4 = _compile_mutated_fn(
            h3_pipe_mod._stage_refs_speedup_scope,
            "if callable(ctx_fn):\n        return ctx_fn(num_steps, is_terminal_stage=is_terminal_stage)",
            "if callable(ctx_fn):\n"
            "        xfm.set_condition_select({'enabled': True, 'mode': 'threshold'})\n"
            "        return ctx_fn(num_steps, is_terminal_stage=is_terminal_stage)",
        )
        h3.reset_request_state()
        explicit_off = ConditionSelectConfig(enabled=False)
        h3.set_condition_select(explicit_off)

        class _PipeM4:
            def __init__(self) -> None:
                self.transformer = h3

            def __call__(self, **kw: Any) -> Any:
                return SimpleNamespace(frames=torch.zeros((1, 24, 2, 8, 8)), audio=torch.zeros((1, 16, 2, 4)))

        with monkeypatch.context() as mp:
            mp.setattr(h3_pipe_mod, "_stage_refs_speedup_scope", mut_m4)
            stages_m4 = h3_pipe_mod.make_minimax_h3_two_stage_stages(
                width=128, height=128, num_frames=5, total_steps=4, split_step=1, output_type="latent"
            )
            MultiStageRunner(stages_m4).run(_PipeM4(), prompt="m4_real")
            with pytest.raises(AssertionError):
                assert h3.condition_select == explicit_off

        # ── Real Source Mutation M6: disable filename precedence (bname_match != bname_excluded) in core/lora.py ──
        mut_m6 = _compile_mutated_fn(
            lora_mod.preflight_lora_compatibility,
            "if bname_match != bname_excluded:",
            "if False:",
        )
        lora_ref2v = _write_safetensors(
            tmp_path / "minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors",
            {"transformer_blocks.0.attn1.to_q.lora_A.weight": ([4, 4], "F32", b"\x00" * 64)},
            metadata={"base_model": "MiniMaxAI/MiniMax-H3-fl2va"},
        )
        fl2va_policy = h3._lora_manager._compatibility_policy
        assert fl2va_policy is not None
        assert len(lora_mod.preflight_lora_compatibility(lora_ref2v, policy=fl2va_policy)) == 1
        with monkeypatch.context() as mp:
            mp.setattr(lora_mod, "preflight_lora_compatibility", mut_m6)
            mut_warns = lora_mod.preflight_lora_compatibility(lora_ref2v, policy=fl2va_policy)
            with pytest.raises(AssertionError):
                assert len(mut_warns) == 1
    finally:
        h3.close()
        h3img.close()


def test_ref_patch_size_2_grid_mapping_and_cache_key(tmp_path: Path, fake_qf_lib: FakeQFLib) -> None:
    """v0.0.27 regression: ref_patch_size=2 for zimage/ideogram46/qwen_image maps (H,W)->(1,H//2,W//2) & isolates cache keys."""
    from quantfunc.models.zimage import QuantFuncZImageTransformer2DModel

    # Write minimal valid Z-Image checkpoint header
    z_hdr = json.dumps(
        {
            "cap_pad_token": {"dtype": "F32", "shape": [1, 3840], "data_offsets": [0, 0]},
            "x_pad_token": {"dtype": "F32", "shape": [1, 3840], "data_offsets": [0, 0]},
            "cap_embedder.1.weight": {"dtype": "F32", "shape": [3840, 2560], "data_offsets": [0, 0]},
            "t_embedder.mlp.0.weight": {"dtype": "F32", "shape": [1024, 256], "data_offsets": [0, 0]},
            "noise_refiner.0.attention.qkv.weight": {"dtype": "I8", "shape": [11520, 3840], "data_offsets": [0, 0]},
            "context_refiner.0.attention.qkv.weight": {"dtype": "I8", "shape": [11520, 3840], "data_offsets": [0, 0]},
            "layers.0.attention.qkv.weight": {"dtype": "I8", "shape": [11520, 3840], "data_offsets": [0, 0]},
        },
        separators=(",", ":"),
    ).encode("utf-8")
    ckpt = tmp_path / "zimage-patch2.safetensors"
    with open(ckpt, "wb") as fh:
        fh.write(struct.pack("<Q", len(z_hdr)))
        fh.write(z_hdr)

    zm = QuantFuncZImageTransformer2DModel.from_pretrained(ckpt, lib=fake_qf_lib, torch_dtype=torch.float32)
    try:
        assert zm._supports_condition_select is True
        zm.set_refs_speedup(True)
        ref_lat = torch.randn(1, 16, 20, 20, dtype=torch.float32)
        ref_pix = torch.zeros(1, 3, 320, 320, dtype=torch.float32)
        ref_pix[..., :160, :160] = torch.rand(1, 3, 160, 160, dtype=torch.float32)
        zm.set_ref_pixels([ref_pix])

        # patch_size=2 maps latent (20, 20) -> (1, 10, 10) -> 100 patch tokens (>64 non-exempt)
        opts_p2 = zm._resolve_step_ref_select_options(
            refs=[ref_lat],
            condition_select=None,
            ref_patch_size=2,
        )
        assert opts_p2 is not None
        masks_p2, _sched_p2 = opts_p2
        assert masks_p2 is not None and masks_p2[0] is not None and masks_p2[0]["orig_tokens"] == 100

        # patch_size=1 maps latent (20, 20) -> (1, 20, 20) -> 400 tokens (distinct cache key, no cross-contamination)
        opts_p1 = zm._resolve_step_ref_select_options(
            refs=[ref_lat],
            condition_select=None,
            ref_patch_size=1,
        )
        assert opts_p1 is not None
        masks_p1, _sched_p1 = opts_p1
        assert masks_p1 is not None and masks_p1[0] is not None and masks_p1[0]["orig_tokens"] == 400
    finally:
        zm.close()


# ── v0.0.27 Track D9: Reference-Audio Condition Selection & Scoped LoRA Tests ──


def _make_speech_like_audio(
    *,
    sample_rate: int = 32000,
    duration_s: float = 4.0,
    channels: int = 2,
    antiphase: bool = False,
    hard_panned_right: bool = False,
    leading_silence_s: float = 0.4,
    trailing_silence_s: float = 0.4,
) -> torch.Tensor:
    """Synthesize a deterministic waveform with silence prefix/suffix and speech-like FM bursts."""
    total_samples = max(1, int(round(sample_rate * duration_s)))
    t = torch.arange(total_samples, dtype=torch.float32) / float(sample_rate)
    sig = torch.zeros((total_samples,), dtype=torch.float32)
    s0 = int(round(sample_rate * leading_silence_s))
    s1 = max(s0, total_samples - int(round(sample_rate * trailing_silence_s)))
    if s1 > s0:
        t_act = t[s0:s1] - float(leading_silence_s)
        # Modulated multi-harmonic bursts to produce clear spectral flux & onsets.
        env = 0.5 * (1.0 + torch.sin(2.0 * math.pi * 3.5 * t_act))
        f_inst = 220.0 + 660.0 * (0.5 * (1.0 + torch.cos(2.0 * math.pi * 2.0 * t_act)))
        phase = 2.0 * math.pi * torch.cumsum(f_inst, dim=0) / float(sample_rate)
        sig[s0:s1] = 0.45 * env * (torch.sin(phase) + 0.5 * torch.sin(2.3 * phase) + 0.25 * torch.sin(4.1 * phase))

    if channels == 1:
        return sig.unsqueeze(0)
    if antiphase:
        return torch.stack([sig, -sig], dim=0)
    if hard_panned_right:
        return torch.stack([torch.zeros_like(sig), sig], dim=0)
    return sig.unsqueeze(0).repeat(channels, 1)


def _compile_mutated_helper(fn: Any, old_snippet: str, new_snippet: str) -> Any:
    """Compile a single-line source mutation of a real production helper for mutation testing."""
    src = textwrap.dedent(inspect.getsource(fn))
    assert old_snippet in src, f"Mutation anchor not found in {fn.__qualname__}: {old_snippet!r}"
    mut_src = src.replace(old_snippet, new_snippet, 1)
    ns: dict[str, Any] = dict(fn.__globals__)
    exec(compile(mut_src, f"<mutated:{fn.__qualname__}>", "exec"), ns)
    return ns[fn.__name__]


def test_audio_select_config_and_plan_contract() -> None:
    """U11 (Config & Plan): AudioSelectConfig, ConditionSelectConfig.audio=None compat, AudioCondKeepEntry, ConditionKeepPlan."""
    from quantfunc.core.cond_select import (
        DEFAULT_AUDIO_MAX_DROP_RATIO,
        MAX_AUDIO_DROP_RATIO,
        NATIVE_AUDIO_ALGO_VERSION,
        AudioCondKeepEntry,
        AudioSelectConfig,
        build_refs_speedup_config,
    )

    assert NATIVE_AUDIO_ALGO_VERSION == 1
    assert DEFAULT_AUDIO_MAX_DROP_RATIO == pytest.approx(0.35)
    assert MAX_AUDIO_DROP_RATIO == pytest.approx(0.60)

    # Default ConditionSelectConfig has audio=None (audio pruning disabled) and omits 'audio' from to_dict().
    cfg_default = ConditionSelectConfig()
    assert cfg_default.audio is None
    assert "audio" not in cfg_default.to_dict()
    assert ConditionSelectConfig.from_dict(cfg_default.to_dict()) == cfg_default

    cfg_cm_vis_only = ConditionSelectConfig(enabled=True, provider="custom_mask")
    assert cfg_cm_vis_only.audio is None
    assert "audio" not in cfg_cm_vis_only.to_dict()

    # AudioSelectConfig defaults & strict roundtrip
    aud_default = AudioSelectConfig()
    assert aud_default.enabled is True
    assert aud_default.mode == "threshold"
    assert aud_default.tau_r == pytest.approx(0.65)
    assert aud_default.max_drop_ratio == pytest.approx(0.35)
    assert aud_default.target_drop_ratio is None
    assert aud_default.silence_db_floor == pytest.approx(-55.0)
    assert aud_default.silence_db_margin == pytest.approx(35.0)
    assert aud_default.boundary_pad == 2
    assert aud_default.anchor_stride == 8
    assert aud_default.min_keep_frames == 16
    assert aud_default.custom_masks is None
    assert AudioSelectConfig.from_dict(aud_default.to_dict()) == aud_default

    aud_custom = AudioSelectConfig(
        enabled=True,
        mode="hybrid",
        tau_r=0.8,
        max_drop_ratio=0.40,
        target_drop_ratio=0.30,
        silence_db_floor=-50.0,
        silence_db_margin=30.0,
        boundary_pad=3,
        anchor_stride=6,
        min_keep_frames=12,
    )
    assert AudioSelectConfig.from_dict(aud_custom.to_dict()) == aud_custom

    cfg_with_aud = ConditionSelectConfig(enabled=True, audio=aud_custom)
    d_with_aud = cfg_with_aud.to_dict()
    assert "audio" in d_with_aud
    assert ConditionSelectConfig.from_dict(d_with_aud) == cfg_with_aud
    assert ConditionSelectConfig(enabled=True, audio=aud_custom.to_dict()).audio == aud_custom

    # build_refs_speedup_config() enables audio pruning by default with conservative AudioSelectConfig()
    cfg_rs = build_refs_speedup_config()
    assert isinstance(cfg_rs.audio, AudioSelectConfig)
    assert cfg_rs.audio.enabled is True
    assert cfg_rs.audio.max_drop_ratio == pytest.approx(0.35)
    assert ConditionSelectConfig.from_dict(cfg_rs.to_dict()) == cfg_rs

    cfg_rs_adapt = build_refs_speedup_config(adaptive_schedule=True, num_steps=8)
    assert isinstance(cfg_rs_adapt.audio, AudioSelectConfig) and cfg_rs_adapt.audio.enabled is True

    # Negative validation on AudioSelectConfig & ConditionSelectConfig.audio
    with pytest.raises(ValueError, match="Unknown AudioSelectConfig"):
        AudioSelectConfig.from_dict({"unknown_key": 1})
    with pytest.raises(ValueError, match="mapping"):
        AudioSelectConfig.from_dict(["not", "a", "dict"])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="AudioSelectConfig"):
        ConditionSelectConfig(audio=123)  # type: ignore[arg-type]

    for bad_kw in (
        {"enabled": 1},
        {"mode": "bad"},
        {"tau_r": -0.1},
        {"tau_r": float("nan")},
        {"max_drop_ratio": -0.01},
        {"max_drop_ratio": 0.61},
        {"max_drop_ratio": 0.70},
        {"max_drop_ratio": True},
        {"target_drop_ratio": -0.1},
        {"target_drop_ratio": 1.0},
        {"silence_db_floor": float("inf")},
        {"silence_db_margin": 0.0},
        {"silence_db_margin": -5.0},
        {"boundary_pad": -1},
        {"boundary_pad": True},
        {"anchor_stride": 0},
        {"anchor_stride": False},
        {"min_keep_frames": 0},
        {"min_keep_frames": True},
    ):
        with pytest.raises(ValueError):
            AudioSelectConfig(**bad_kw)  # type: ignore[arg-type]

    # AudioCondKeepEntry & ConditionKeepPlan integration
    ae0 = AudioCondKeepEntry(cond_index=0, orig_frames=4, keep_mask=[True, False, True, True], audio_slot=0)
    assert ae0.orig_frames == 4 and ae0.orig_tokens == 4
    assert ae0.kept_frames == 3 and ae0.kept_tokens == 3
    assert ae0.keep_ratio == pytest.approx(0.75)
    assert ae0.kept_indices == (0, 2, 3)
    assert ae0.audio_keep_mask_b64 == pack_keep_mask_b64([True, False, True, True])
    assert ae0.keep_mask_b64 == ae0.audio_keep_mask_b64

    for bad_ae in (
        {"cond_index": -1, "orig_frames": 2, "keep_mask": [True, False]},
        {"cond_index": 0, "orig_frames": 0, "keep_mask": [True]},
        {"cond_index": 0, "orig_frames": True, "keep_mask": [True]},
        {"cond_index": 0, "orig_frames": 4, "keep_mask": [True, False]},
        {"cond_index": 0, "orig_frames": 4, "keep_mask": [False, False, False, False]},
    ):
        with pytest.raises(ValueError):
            AudioCondKeepEntry(**bad_ae)  # type: ignore[arg-type]

    ve0 = CondKeepEntry(cond_index=0, orig_grid=(1, 2, 2), keep_mask=[True, False, True, False])
    plan_vis = ConditionKeepPlan(entries=(ve0,))
    plan_va = ConditionKeepPlan(entries=(ve0,), audio_entries=(ae0,))
    ae0_alt = AudioCondKeepEntry(cond_index=0, orig_frames=4, keep_mask=[True, True, False, True], audio_slot=0)
    plan_va_alt = ConditionKeepPlan(entries=(ve0,), audio_entries=(ae0_alt,))
    assert plan_va.total_audio_frames == 4 and plan_va.kept_audio_frames == 3
    assert plan_va.effective_audio_keep_ratio == pytest.approx(0.75)
    assert plan_vis.cond_plan_hash != plan_va.cond_plan_hash
    assert plan_va.cond_plan_hash != plan_va_alt.cond_plan_hash

    # Duplicate cond_index or audio_slot in audio_entries rejected
    with pytest.raises(ValueError, match="Duplicate cond_index"):
        ConditionKeepPlan(audio_entries=(ae0, AudioCondKeepEntry(cond_index=0, orig_frames=4, keep_mask=[True] * 4)))
    with pytest.raises(ValueError, match="Duplicate audio_slot"):
        ConditionKeepPlan(
            audio_entries=(ae0, AudioCondKeepEntry(cond_index=1, orig_frames=4, keep_mask=[True] * 4, audio_slot=0))
        )

    # apply_to_av_conds & to_wire_dict on video_audio and audio-only
    wire_va = plan_va.to_wire_dict(
        style="av_conds",
        av_conds=[{"kind": "video_audio", "latent_ptr": "0x1000", "audio_latent_ptr": "0x2000"}],
    )
    assert wire_va["av_conds"][0]["keep_mask_b64"] == ve0.keep_mask_b64
    assert wire_va["av_conds"][0]["audio_keep_mask_b64"] == ae0.audio_keep_mask_b64
    assert "cond_select_schedule" in wire_va

    plan_aud_only = ConditionKeepPlan(audio_entries=(ae0,))
    wire_aud_only = plan_aud_only.to_wire_dict(style="av_conds", av_conds=[{"kind": "audio", "audio_latent_ptr": "0x2000"}])
    assert wire_aud_only["av_conds"][0]["audio_keep_mask_b64"] == ae0.audio_keep_mask_b64
    assert "cond_select_schedule" in wire_aud_only

    # Rejects attaching audio_keep_mask_b64 onto non-audio entry or step_refs without av_conds
    with pytest.raises(ValueError, match="audio_keep_mask_b64"):
        plan_aud_only.apply_to_av_conds([{"kind": "image"}])
    with pytest.raises(ValueError, match="out of bounds"):
        plan_aud_only.apply_to_av_conds([])
    with pytest.raises(ValueError, match="av_conds"):
        plan_aud_only.to_wire_dict(style="step_refs")


def test_native_audio_codec_provider_physics_streaming_and_mutations(monkeypatch: pytest.MonkeyPatch) -> None:
    """U9 + M4 + M5 + M10: NativeAudioCodecProvider physics, sr=192k/<1000, <=64MiB streaming, zero NaN, LRU & mutations."""
    from quantfunc.core.cond_select import AudioSelectConfig
    from quantfunc.core.cond_select_providers import (
        NativeAudioCodecProvider,
        clear_native_audio_cache,
    )

    clear_native_audio_cache()
    prov = NativeAudioCodecProvider()
    cfg = ConditionSelectConfig(enabled=True, audio=AudioSelectConfig())

    # 1. Adaptive N_fft & 24-band filterbank zero empty bands across 1k..192k Hz
    expected_nfft = {1000: 256, 16000: 1024, 32000: 2048, 48000: 2048, 96000: 4096, 192000: 8192}
    for sr, exp_n in expected_nfft.items():
        n_fft = providers_mod._compute_audio_n_fft(float(sr))
        assert n_fft == exp_n
        fb = providers_mod._build_audio_log_filterbank_np(float(sr), n_fft)
        assert fb.shape == (24, n_fft // 2 + 1)
        assert (fb.sum(axis=1) > 0.0).all(), f"Empty filter band at sr={sr}"

    # 2. Sample rates 16k / 32k / 48k / 192k align accurately to Ta & respect conservative max_drop_ratio=0.35
    for sr in (16000, 32000, 48000, 192000):
        wf = _make_speech_like_audio(sample_rate=sr, duration_s=2.0, channels=2)
        ent = prov.compute_entry(wf, cond_index=0, orig_frames=80, sample_rate=sr, config=cfg)
        assert ent.orig_frames == 80
        assert ent.keep_ratio >= 1.0 - 0.35 - 1e-9
        assert ent.keep_mask[0] is True and ent.keep_mask[-1] is True

    # 3. Speech onset retention, silence dropping, boundary pad, anchors, and all 3 modes
    wf_speech = _make_speech_like_audio(
        sample_rate=32000,
        duration_s=4.0,
        channels=2,
        leading_silence_s=1.2,
        trailing_silence_s=1.2,
    )
    for mode in ("threshold", "priority", "hybrid"):
        aud_cfg = AudioSelectConfig(mode=mode, max_drop_ratio=0.35, target_drop_ratio=0.35 if mode != "threshold" else None)
        ent_m = prov.compute_entry(wf_speech, cond_index=0, orig_frames=100, sample_rate=32000, config=aud_cfg)
        assert ent_m.keep_ratio >= 1.0 - 0.35 - 1e-9
        assert ent_m.keep_mask[0] is True and ent_m.keep_mask[99] is True
        # Active middle speech frames [35..65] retain more densely than deep silence prefix [5..25]
        mid_kept = sum(ent_m.keep_mask[35:65])
        sil_kept = sum(ent_m.keep_mask[5:25])
        assert mid_kept > sil_kept

    # Priority mode caps target_drop_ratio at max_drop_ratio
    aud_cap = AudioSelectConfig(mode="priority", max_drop_ratio=0.35, target_drop_ratio=0.80)
    ent_cap = prov.compute_entry(wf_speech, cond_index=0, orig_frames=100, sample_rate=32000, config=aud_cap)
    assert ent_cap.kept_frames >= 65

    # 4. Short clip Ta < 20 returns all True; full silence & first-frame silence produce strictly finite scores (zero NaN)
    for short_ta in (1, 8, 19):
        ent_short = prov.compute_entry(wf_speech, cond_index=0, orig_frames=short_ta, sample_rate=32000, config=cfg)
        assert ent_short.keep_mask == (True,) * short_ta

    wf_silent = torch.zeros((2, 32000 * 2), dtype=torch.float32)
    r_s, o_s, e_s = prov.compute_frame_scores(wf_silent, 32000, 60)
    assert float(r_s[0].item()) == 0.0 and float(o_s[0].item()) == 0.0
    _, _, score_silent = providers_mod._compute_audio_selection_signals(
        r_s.numpy(), o_s.numpy(), e_s.numpy(), aud_cfg=AudioSelectConfig()
    )
    assert bool(torch.isfinite(score_silent).all().item())
    ent_sil = prov.compute_entry(wf_silent, cond_index=0, orig_frames=60, sample_rate=32000, config=cfg)
    assert ent_sil.keep_ratio >= 0.65 - 1e-9

    # First-frame silence with loud speech later
    r_fs, o_fs, e_fs = prov.compute_frame_scores(wf_speech, 32000, 100)
    assert float(r_fs[0].item()) == 0.0 and float(o_fs[0].item()) == 0.0
    _, _, score_fs = providers_mod._compute_audio_selection_signals(
        r_fs.numpy(), o_fs.numpy(), e_fs.numpy(), aud_cfg=AudioSelectConfig()
    )
    assert bool(torch.isfinite(score_fs).all().item())

    # 5. Anti-phase stereo & hard-panned mono preserve identical scores/masks to mono active channel
    wf_mono = _make_speech_like_audio(
        sample_rate=32000, duration_s=3.0, channels=1, leading_silence_s=0.6, trailing_silence_s=0.6
    )
    wf_anti = _make_speech_like_audio(
        sample_rate=32000, duration_s=3.0, channels=2, antiphase=True, leading_silence_s=0.6, trailing_silence_s=0.6
    )
    wf_hard_r = _make_speech_like_audio(
        sample_rate=32000, duration_s=3.0, channels=2, hard_panned_right=True, leading_silence_s=0.6, trailing_silence_s=0.6
    )
    r_m, o_m, e_m = prov.compute_frame_scores(wf_mono, 32000, 80)
    assert float(e_m.max().item()) > -20.0, "Active speech test signal must be non-silent"
    r_a, o_a, e_a = prov.compute_frame_scores(wf_anti, 32000, 80)
    r_hr, o_hr, e_hr = prov.compute_frame_scores(wf_hard_r, 32000, 80)
    assert torch.allclose(r_m, r_a, atol=1e-5) and torch.allclose(e_m, e_a, atol=1e-5)
    assert torch.allclose(r_m, r_hr, atol=1e-5) and torch.allclose(e_m, e_hr, atol=1e-5)
    ent_m_ref = prov.compute_entry(wf_mono, cond_index=0, orig_frames=80, sample_rate=32000, config=cfg)
    ent_anti = prov.compute_entry(wf_anti, cond_index=0, orig_frames=80, sample_rate=32000, config=cfg)
    ent_hard_r = prov.compute_entry(wf_hard_r, cond_index=0, orig_frames=80, sample_rate=32000, config=cfg)
    assert ent_anti.keep_mask == ent_m_ref.keep_mask
    assert ent_hard_r.keep_mask == ent_m_ref.keep_mask

    # Input layouts 1D [L], 2D [C, L], 3D [1, C, L], float16, and NumPy array match cleanly
    ent_1d = prov.compute_entry(wf_mono[0], cond_index=0, orig_frames=80, sample_rate=32000, config=cfg)
    ent_3d = prov.compute_entry(wf_mono.unsqueeze(0), cond_index=0, orig_frames=80, sample_rate=32000, config=cfg)
    ent_np = prov.compute_entry(wf_mono.numpy(), cond_index=0, orig_frames=80, sample_rate=32000, config=cfg)
    assert ent_1d.keep_mask == ent_m_ref.keep_mask
    assert ent_3d.keep_mask == ent_m_ref.keep_mask
    assert ent_np.keep_mask == ent_m_ref.keep_mask

    # 6. Streaming <= 64 MiB chunked scratch enforcement (C=16, sr=48000, Ta=300 forces >= 3 chunks)
    rfft_batches: list[int] = []
    orig_rfft = torch.fft.rfft

    def _spy_rfft(inp: torch.Tensor, *a: Any, **kw: Any) -> torch.Tensor:
        rfft_batches.append(int(inp.shape[0]))
        c_in = int(inp.shape[1])
        n_in = int(inp.shape[2])
        assert int(inp.shape[0]) * c_in * n_in * 16 <= 64 * 1024 * 1024
        return orig_rfft(inp, *a, **kw)

    wf_16ch = _make_speech_like_audio(
        sample_rate=48000, duration_s=1.0, channels=16, leading_silence_s=0.2, trailing_silence_s=0.2
    )
    clear_native_audio_cache()
    with monkeypatch.context() as mp:
        mp.setattr(torch.fft, "rfft", _spy_rfft)
        ent_16ch = prov.compute_entry(wf_16ch, cond_index=0, orig_frames=300, sample_rate=48000, config=cfg)
    assert len(rfft_batches) >= 3 and sum(rfft_batches) == 300
    assert ent_16ch.orig_frames == 300 and ent_16ch.keep_ratio >= 0.65 - 1e-9

    # 7. LRU cache hit & disabled zero-overhead bypass
    call_cnt = 0
    orig_scores_fn = providers_mod._compute_audio_scores_torch

    def _spy_scores(*a: Any, **kw: Any) -> Any:
        nonlocal call_cnt
        call_cnt += 1
        return orig_scores_fn(*a, **kw)

    clear_native_audio_cache()
    with monkeypatch.context() as mp:
        mp.setattr(providers_mod, "_compute_audio_scores_torch", _spy_scores)
        # Disabled / audio=None bypasses scoring completely
        assert prov.compute_entry(
            wf_mono, cond_index=0, orig_frames=80, sample_rate=32000, config=ConditionSelectConfig(enabled=True, audio=None)
        ).keep_mask == (True,) * 80
        assert call_cnt == 0
        # First active call misses cache; second identical call hits LRU cache
        e_hit1 = prov.compute_entry(wf_mono, cond_index=0, orig_frames=80, sample_rate=32000, config=cfg)
        e_hit2 = prov.compute_entry(wf_mono, cond_index=0, orig_frames=80, sample_rate=32000, config=cfg)
        assert call_cnt == 1 and e_hit1.keep_mask == e_hit2.keep_mask

    # 8. Negative rejections (including on Ta < 20!)
    for bad_sr in (0, -16000, 125, 999, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="sample_rate"):
            prov.compute_entry(wf_mono, cond_index=0, orig_frames=10, sample_rate=bad_sr, config=cfg)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="channels"):
        prov.compute_entry(torch.zeros((17, 4000)), cond_index=0, orig_frames=10, sample_rate=16000, config=cfg)
    with pytest.raises(ValueError, match="orig_frames"):
        prov.compute_entry(wf_mono, cond_index=0, orig_frames=MAX_COND_KEEP_TOKENS + 1, sample_rate=16000, config=cfg)
    for bad_wf in (
        torch.tensor(1.0),
        torch.zeros((1, 1, 2, 100)),
        torch.zeros((2, 2, 100)),
        torch.zeros((2, 100), dtype=torch.bool),
    ):
        with pytest.raises(ValueError):
            prov.compute_entry(bad_wf, cond_index=0, orig_frames=10, sample_rate=16000, config=cfg)
    wf_nan = wf_mono.clone()
    wf_nan[0, -1] = float("nan")
    with pytest.raises(ValueError, match="NaN|Inf"):
        prov.compute_entry(wf_nan, cond_index=0, orig_frames=10, sample_rate=32000, config=cfg)
    wf_inf = wf_mono.clone()
    wf_inf[0, 5] = float("-inf")
    with pytest.raises(ValueError, match="NaN|Inf"):
        prov.compute_entry(wf_inf, cond_index=0, orig_frames=40, sample_rate=32000, config=cfg)

    # 9. Mutation M4: removing k_min floor turns kept_ratio >= 1.0 - max_drop_ratio RED
    mut_m4 = _compile_mutated_helper(
        providers_mod._select_audio_keep_mask_1d,
        "k_min = min(ta, max(int(aud_cfg.min_keep_frames), int(math.ceil((1.0 - d_max) * ta))))",
        "k_min = 1",
    )
    with monkeypatch.context() as mp:
        mp.setattr(providers_mod, "_select_audio_keep_mask_1d", mut_m4)
        ent_m4 = prov.compute_entry(wf_silent, cond_index=0, orig_frames=100, sample_rate=32000, config=cfg)
        with pytest.raises(AssertionError):
            assert ent_m4.keep_ratio >= 1.0 - 0.35 - 1e-9

    # 10. Mutation M5: replacing channel max with channel mean turns anti-phase stereo assertion RED
    mut_m5 = _compile_mutated_helper(
        providers_mod._compute_audio_scores_torch,
        "rms_all[pos:t1] = rms_c.max(dim=1).values",
        "rms_all[pos:t1] = frames_buf.mean(dim=1).square().mean(dim=-1).add(_AUDIO_RMS_SQ_EPS).sqrt()",
    )
    clear_native_audio_cache()
    with monkeypatch.context() as mp:
        mp.setattr(providers_mod, "_compute_audio_scores_torch", mut_m5)
        _, _, e_anti_mut = prov.compute_frame_scores(wf_anti, 32000, 80)
        with pytest.raises(AssertionError):
            assert torch.allclose(e_m, e_anti_mut, atol=1e-5)

    # 11. Mutation M10: setting R_a[0] = +inf and multiplying by (~silent).float() produces NaN on first-frame silence
    mut_m10 = _compile_mutated_helper(
        providers_mod._compute_audio_selection_signals,
        "score = torch.where(\n        ~silent,\n        r_a + _AUDIO_SCORE_ONSET_WEIGHT * o_a + _AUDIO_SCORE_ENERGY_WEIGHT * e_norm,\n        zero_t,\n    )",
        "r_a = r_a.clone()\n    r_a[0] = float('inf')\n    score = (~silent).to(dtype=torch.float32) * (r_a + _AUDIO_SCORE_ONSET_WEIGHT * o_a + _AUDIO_SCORE_ENERGY_WEIGHT * e_norm)",
    )
    _, _, score_mut = mut_m10(r_fs.numpy(), o_fs.numpy(), e_fs.numpy(), aud_cfg=AudioSelectConfig())
    assert not bool(torch.isfinite(score_mut).all().item())
    with pytest.raises(AssertionError):
        assert bool(torch.isfinite(score_mut).all().item())


def test_custom_audio_mask_provider_contract() -> None:
    """U10: CustomAudioMaskProvider valid/invalid shapes & conservative default 0.35 (never 0.70)."""
    from quantfunc.core.cond_select import AudioSelectConfig
    from quantfunc.core.cond_select_providers import CustomAudioMaskProvider

    prov = CustomAudioMaskProvider()
    ta = 20
    bits = [i % 2 == 0 for i in range(ta)]
    b64 = pack_keep_mask_b64(bits)

    # Valid shapes: b64, [Ta], [1, Ta], [Ta, 1], [1, 1, Ta]
    assert prov.compute_entry(b64, cond_index=0, orig_frames=ta).keep_mask == tuple(bits)
    assert prov.compute_entry(bits, cond_index=0, orig_frames=ta).keep_mask == tuple(bits)
    assert prov.compute_entry(np.array(bits, dtype=np.bool_).reshape(1, ta), cond_index=0, orig_frames=ta).keep_mask == tuple(bits)
    assert prov.compute_entry(np.array(bits, dtype=np.int32).reshape(ta, 1), cond_index=0, orig_frames=ta).keep_mask == tuple(bits)
    assert prov.compute_entry(torch.tensor(bits).reshape(1, 1, ta), cond_index=0, orig_frames=ta).keep_mask == tuple(bits)

    # Float priority ranking uses audio.max_drop_ratio=0.35 (keeps 13/20), NEVER visual 0.70 (6/20)
    scores = np.linspace(0.0, 1.0, ta, dtype=np.float32)
    cfg_prio = ConditionSelectConfig(
        enabled=True,
        provider="custom_mask",
        mode="priority",
        audio=AudioSelectConfig(mode="priority"),
    )
    ent_prio = prov.compute_entry(scores, cond_index=0, orig_frames=ta, config=cfg_prio)
    assert ent_prio.kept_frames == 13
    assert ent_prio.kept_indices == tuple(range(7, 20))

    # target_drop_ratio > max_drop_ratio is capped at max_drop_ratio
    ent_cap = prov.compute_entry(
        scores, cond_index=0, orig_frames=ta, config=AudioSelectConfig(mode="priority", max_drop_ratio=0.35, target_drop_ratio=0.70)
    )
    assert ent_cap.kept_frames == 13

    # target_drop_ratio < max_drop_ratio is respected
    ent_less = prov.compute_entry(
        scores, cond_index=0, orig_frames=ta, config=AudioSelectConfig(mode="priority", max_drop_ratio=0.35, target_drop_ratio=0.20)
    )
    assert ent_less.kept_frames == 16

    # Threshold mode on float scores keeps strictly positive entries
    ent_thr = prov.compute_entry(
        np.array([0.0, 0.2, -1.0, 0.5] + [0.0] * (ta - 4), dtype=np.float32),
        cond_index=0,
        orig_frames=ta,
        config=AudioSelectConfig(mode="threshold"),
    )
    assert ent_thr.kept_indices == (1, 3)

    # Lookup via config.audio.custom_masks (mapping & sequence)
    cfg_map = ConditionSelectConfig(
        enabled=True,
        provider="custom_mask",
        audio=AudioSelectConfig(custom_masks={2: bits}),
    )
    assert prov.compute_entry(None, cond_index=2, orig_frames=ta, config=cfg_map).keep_mask == tuple(bits)
    cfg_seq = ConditionSelectConfig(
        enabled=True,
        provider="custom_mask",
        audio=AudioSelectConfig(custom_masks=[bits]),
    )
    assert prov.compute_entry(None, cond_index=5, orig_frames=ta, audio_slot=0, config=cfg_seq).keep_mask == tuple(bits)

    # Invalid shapes & values rejected with ValueError
    for bad_mask in (
        bits[:-1],
        bits + [True],
        np.array(True),
        torch.tensor(1.0),
        np.ones((1, 1, 1, ta), dtype=np.bool_),
        np.ones((2, ta), dtype=np.bool_),
        np.ones((ta, 2), dtype=np.bool_),
        np.ones((1, 2, ta), dtype=np.bool_),
        [False] * ta,
        [0] * ta,
        np.zeros((ta,), dtype=np.float32),
        [0, 2] + [1] * (ta - 2),
        np.array([float("nan")] + [1.0] * (ta - 1), dtype=np.float32),
        np.array([float("inf")] + [1.0] * (ta - 1), dtype=np.float32),
    ):
        with pytest.raises(ValueError):
            prov.compute_entry(bad_mask, cond_index=0, orig_frames=ta, config=AudioSelectConfig(mode="threshold"))


def test_audio_cond_select_handle_lora_and_v027_gates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """U11 (Handle/LoRA) + M6: ref_audio_only, audio_keep_mask_b64 arch/kind/4D/O(1) bounds, <0.0.27 gates & M6 mutations."""
    valid_b64_4 = pack_keep_mask_b64([True, False, True, True])
    valid_aud_cond = {
        "kind": "audio",
        "audio_latent_ptr": "0x1000",
        "audio_latent_dims": [1, 16, 2, 4],
        "audio_keep_mask_b64": valid_b64_4,
    }
    valid_va_cond = {
        "kind": "video_audio",
        "latent_ptr": "0x1000",
        "latent_dims": [1, 24, 1, 4, 4],
        "keep_mask_b64": valid_b64_4,
        "audio_latent_ptr": "0x2000",
        "audio_latent_dims": [1, 16, 2, 4],
        "audio_keep_mask_b64": valid_b64_4,
    }

    # 1. LoRA metadata & payload allow ref_audio_only
    assert "ref_audio_only" in VALID_LORA_SCOPES
    assert "ref_audio_only" in handle_mod.VALID_LORA_SCOPES
    assert detect_lora_metadata_scope({"qf_lora_token_scope": "ref_audio_only"}) == "ref_audio_only"
    assert _normalize_lora_payload([("aud.st", 0.75, "ref_audio_only")]) == [
        {"path": "aud.st", "scale": 0.75, "scope": "ref_audio_only"}
    ]

    # 2. validate_session_options accepts valid audio_keep_mask_b64 on minimax_h3 / auto / None
    for ok_arch in (None, "auto", "minimax_h3"):
        assert validate_session_options({"av_conds": [valid_aud_cond]}, model_arch=ok_arch) is not None
        assert validate_session_options({"av_conds": [valid_va_cond]}, model_arch=ok_arch) is not None

    # 3. Non-minimax_h3 arches (including minimax_h3_image) reject audio_keep_mask_b64
    for bad_arch in ("minimax_h3_image", "moss_image", "qwenimage21", "flux2", "wan", "krea2"):
        with pytest.raises(InvalidArgError, match="minimax_h3"):
            validate_session_options({"av_conds": [valid_aud_cond]}, model_arch=bad_arch)

    # 4. Invalid kind, missing ptr, 3D dims, Ta overflow, wrong b64 length, O(1) oversize b64, all-zero
    bad_audio_opts: list[dict[str, Any]] = [
        {"av_conds": [{**valid_aud_cond, "kind": "image"}]},
        {"av_conds": [{**valid_aud_cond, "kind": "video"}]},
        {"av_conds": [{k: v for k, v in valid_aud_cond.items() if k != "audio_latent_ptr"}]},
        {"av_conds": [{**valid_aud_cond, "audio_latent_ptr": "0x0"}]},
        {"av_conds": [{**valid_aud_cond, "audio_latent_dims": [1, 8, 16]}]},
        {"av_conds": [{**valid_aud_cond, "audio_latent_dims": [1, 16, 2, MAX_COND_KEEP_TOKENS // 2 + 1]}]},
        {"av_conds": [{**valid_aud_cond, "audio_keep_mask_b64": pack_keep_mask_b64([True] * 12)}]},
        {"av_conds": [{**valid_aud_cond, "audio_keep_mask_b64": "AA=="}]},
        {"av_conds": [{**valid_aud_cond, "audio_keep_mask_b64": "A" * 500000}]},
        {"av_conds": [{**valid_aud_cond, "keep_mask_b64": valid_b64_4}]},
    ]
    for bad in bad_audio_opts:
        with pytest.raises(InvalidArgError):
            validate_session_options(bad, model_arch="minimax_h3")

    # 5. < 0.0.27 fail-closed gates (audio_keep_mask_b64 & ref_audio_only) vs 0.0.26 visual pass
    lib26 = FakeQFLib(engine_version=(0, 0, 26))
    h26 = QFEngineHandle.create(lib26, weights_path="h3.st", create_cfg={"model_arch": "minimax_h3"})
    try:
        # Pure visual selection & ref_visual_only PASS on 0.0.26
        h26.set_loras([("vis.safetensors", 1.0, "ref_visual_only")])
        h26.session_begin(
            64, 64, 4, (1, 16, 5120), QF_DTYPE_BF16,
            {"av_conds": [{"kind": "image", "keep_mask_b64": valid_b64_4}]},
        )
        h26.session_end()

        # audio_keep_mask_b64 & ref_audio_only FAIL-CLOSED on 0.0.26
        with pytest.raises(UnsupportedError, match="0.0.27"):
            h26.session_begin(64, 64, 4, (1, 16, 5120), QF_DTYPE_BF16, {"av_conds": [valid_aud_cond]})
        with pytest.raises(UnsupportedError, match="0.0.27"):
            h26.set_loras([("aud.safetensors", 1.0, "ref_audio_only")])
        with pytest.raises(UnsupportedError, match="0.0.27"):
            validate_session_options({"av_conds": [valid_aud_cond]}, model_arch="minimax_h3", engine_version=(0, 0, 26))

        # Mutation M6a: removing audio_keep_mask_b64 from _collect_v027_session_features turns 0.0.26 gate RED
        mut_m6a = _compile_mutated_helper(
            handle_mod._collect_v027_session_features,
            'if isinstance(av_conds, list) and any(\n        isinstance(entry, Mapping) and "audio_keep_mask_b64" in entry for entry in av_conds\n    ):',
            "if False:",
        )
        with monkeypatch.context() as mp:
            mp.setattr(handle_mod, "_collect_v027_session_features", mut_m6a)
            # Under the broken gate, 0.0.26 fails to reject audio_keep_mask_b64 (proving the gate is live).
            assert (
                validate_session_options(
                    {"av_conds": [valid_aud_cond]}, model_arch="minimax_h3", engine_version=(0, 0, 26)
                )
                is not None
            )

        # Mutation M6b: clearing V027_LORA_SCOPES turns 0.0.26 ref_audio_only gate RED
        with monkeypatch.context() as mp:
            mp.setattr(handle_mod, "V027_LORA_SCOPES", frozenset())
            h26.set_loras([("aud.safetensors", 1.0, "ref_audio_only")])
    finally:
        h26.destroy()

    # 6. 0.0.27 accepts audio_keep_mask_b64 & ref_audio_only on minimax_h3; rejects ref_audio_only on minimax_h3_image
    lib27 = FakeQFLib(engine_version=(0, 0, 27))
    h27 = QFEngineHandle.create(lib27, weights_path="h3.st", create_cfg={"model_arch": "minimax_h3"})
    h27_img = QFEngineHandle.create(lib27, weights_path="h3i.st", create_cfg={"model_arch": "minimax_h3_image"})
    try:
        aud_lora = _make_lora_file(tmp_path / "aud_ref.safetensors", metadata={"qf_lora_token_scope": "ref_audio_only"})
        mgr = LoRAManager(h27)
        mgr.set_loras([LoRAEntry(path=str(aud_lora), scale=0.9, scope="auto")])
        assert lib27.loras_history[-1][0]["scope"] == "ref_audio_only"
        assert mgr.resolved_lora_scopes == ("ref_audio_only",)

        h27.session_begin(64, 64, 4, (1, 16, 5120), QF_DTYPE_BF16, {"av_conds": [valid_va_cond]})
        assert lib27.sessions[-1]["options"]["av_conds"][0]["audio_keep_mask_b64"] == valid_b64_4
        h27.session_end()

        with pytest.raises(InvalidArgError, match="minimax_h3"):
            h27_img.set_loras([(str(aud_lora), 1.0, "ref_audio_only")])
    finally:
        h27.destroy()
        h27_img.destroy()


def test_minimax_h3_audio_cond_select_propagation_and_downgrade(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """U11 (Models & Pipelines): set_av_conditions alignment, 7 propagation funcs, <0.0.27 graceful downgrade, video_audio parallel."""
    import quantfunc.models.minimax_h3 as h3_mod
    from quantfunc.core.cond_select import AudioCondKeepEntry, AudioSelectConfig

    h3_cfg = {
        "in_channels": 24,
        "audio_in_channels": 16,
        "audio_channels": 2,
        "text_dim": 64,
        "patch_size": [1, 2, 2],
        "spatial_compression": 16,
        "temporal_compression": 4,
        "default_fps": 16.0,
        "default_video_sigma_shift": 3.0,
        "default_audio_sigma_shift": 2.0,
        "frame_grid": {"base_frames": 5, "frame_stride": 17, "base_latent_t": 2, "latent_t_stride": 5},
    }
    fg_img = _make_textured_quadrant_image(320, 320)
    wf_speech = _make_speech_like_audio(sample_rate=32000, duration_s=3.0, channels=2)
    dummy_ckpt = _write_safetensors(tmp_path / "h3_aud.safetensors", {"w": ([2], "F32", b"\x00" * 8)})

    vid = torch.randn(1, 24, 2, 8, 8)
    aud = torch.randn(1, 16, 2, 4)
    txt = torch.randn(1, 8, 64)
    ref_img = torch.randn(1, 24, 1, 20, 20)
    ref_va_lat = torch.randn(1, 24, 2, 20, 20)
    ref_aud_40 = torch.randn(1, 16, 2, 40)
    ref_aud_3d = torch.randn(1, 80, 16)
    mask_a = [i % 2 == 0 for i in range(40)]
    mask_b = [i % 3 != 0 for i in range(40)]
    b64_a = pack_keep_mask_b64(mask_a)
    b64_b = pack_keep_mask_b64(mask_b)

    # ── 1. Engine 0.0.27: alignment, 7 propagation/signature checks, audio=None vs AudioSelectConfig ──
    lib27 = FakeQFLib(engine_version=(0, 0, 27))
    lib27.qf_set_host_oom_reclaim_cb = lambda *a: 0  # enable audio_ref_step_gating capability
    h3 = QuantFuncMiniMaxH3Transformer3DModel.from_pretrained(
        dummy_ckpt, config=h3_cfg, lib=lib27, torch_dtype=torch.float32
    )
    try:
        # (a) Sequence alignment len == len(refs) with None on non-audio slot
        h3.set_av_conditions(
            refs=[
                {"kind": "image", "latent": ref_img},
                {"kind": "audio", "audio_latent": ref_aud_40},
                {"kind": "video_audio", "latent": ref_va_lat, "audio_latent": ref_aud_40},
            ],
            audio_keep_masks=[None, mask_a, mask_b],
        )
        h3(vid, audio_hidden_states=aud, encoder_hidden_states=txt, timestep=0.5)
        opts_seq_full = lib27.sessions[-1]["options"]
        assert "audio_keep_mask_b64" not in opts_seq_full["av_conds"][0]
        assert opts_seq_full["av_conds"][1]["audio_keep_mask_b64"] == b64_a
        assert opts_seq_full["av_conds"][2]["audio_keep_mask_b64"] == b64_b
        assert "cond_select_schedule" in opts_seq_full

        # (b) Sequence alignment len == count(has_audio) maps 1:1 in audio-block order
        h3.set_av_conditions(
            refs=[
                {"kind": "image", "latent": ref_img},
                {"kind": "audio", "audio_latent": ref_aud_40},
                {"kind": "video_audio", "latent": ref_va_lat, "audio_latent": ref_aud_40},
            ],
            audio_keep_masks=[b64_b, b64_a],
        )
        h3(vid, audio_hidden_states=aud, encoder_hidden_states=txt, timestep=0.5)
        opts_seq_aud = lib27.sessions[-1]["options"]
        assert opts_seq_aud["av_conds"][1]["audio_keep_mask_b64"] == b64_b
        assert opts_seq_aud["av_conds"][2]["audio_keep_mask_b64"] == b64_a

        # (c) Mapping alignment (ref_idx and cond_index when keyframes present)
        h3.set_av_conditions(
            keyframes=[{"latent": ref_img, "frame_index": 0}],
            refs=[
                {"kind": "image", "latent": ref_img},
                {"kind": "audio", "audio_latent": ref_aud_40},
            ],
            audio_keep_masks={2: b64_a},
        )
        h3(vid, audio_hidden_states=aud, encoder_hidden_states=txt, timestep=0.5)
        assert lib27.sessions[-1]["options"]["av_conds"][2]["audio_keep_mask_b64"] == b64_a

        # (d) Fail-closed rejections: ambiguous sequence length, non-audio slot, 3D audio_latent, conflict
        with pytest.raises(ValueError, match="length"):
            h3.set_av_conditions(
                refs=[
                    {"kind": "image", "latent": ref_img},
                    {"kind": "image", "latent": ref_img},
                    {"kind": "audio", "audio_latent": ref_aud_40},
                ],
                audio_keep_masks=[mask_a, mask_b],
            )
        with pytest.raises(ValueError, match="non-audio"):
            h3.set_av_conditions(
                refs=[{"kind": "image", "latent": ref_img}, {"kind": "audio", "audio_latent": ref_aud_40}],
                audio_keep_masks=[mask_a, mask_b],
            )
        with pytest.raises(ValueError, match="non-audio"):
            h3.set_av_conditions(
                refs=[{"kind": "image", "latent": ref_img}, {"kind": "audio", "audio_latent": ref_aud_40}],
                audio_keep_masks={0: mask_a},
            )
        with pytest.raises(ValueError, match="4D audio_latent"):
            h3.set_av_conditions(
                refs=[{"kind": "audio", "audio_latent": ref_aud_3d, "audio_keep_mask_b64": b64_a}]
            )
        with pytest.raises(ValueError, match="conflicting"):
            h3.set_av_conditions(
                refs=[{"kind": "audio", "audio_latent": ref_aud_40, "audio_keep_mask_b64": b64_a}],
                audio_keep_masks=[b64_b],
            )

        # (e) All 7 propagation / signature checks
        spec_a = h3._validate_av_condition_spec(
            refs=[{"kind": "video_audio", "latent": ref_va_lat, "audio_latent": ref_aud_40, "audio_keep_mask_b64": b64_a}]
        )
        spec_b = h3._validate_av_condition_spec(
            refs=[{"kind": "video_audio", "latent": ref_va_lat, "audio_latent": ref_aud_40, "audio_keep_mask_b64": b64_b}]
        )
        assert spec_a is not None and spec_b is not None
        vis_a, full_a, has_a = h3_mod._av_condition_sigs(spec_a)
        vis_b, full_b, has_b = h3_mod._av_condition_sigs(spec_b)
        assert has_a is True and has_b is True
        assert vis_a == vis_b, "vis_refs must strictly exclude audio_keep_mask_b64"
        assert full_a != full_b, "full_refs must distinguish audio_keep_mask_b64"
        assert h3_mod._spec_source_cache_key(spec_a) != h3_mod._spec_source_cache_key(spec_b)

        # CFG audio split: pos has video_audio + audio_keep_mask_b64, neg has video only -> vis_sig matches, succeeds!
        h3.set_av_condition_branches(
            [
                {"refs": [{"kind": "video_audio", "latent": ref_va_lat, "audio_latent": ref_aud_40, "audio_keep_mask_b64": b64_a}]},
                {"refs": [{"kind": "video", "latent": ref_va_lat}]},
            ]
        )
        h3(
            torch.cat([vid, vid], dim=0),
            audio_hidden_states=torch.cat([aud, aud], dim=0),
            encoder_hidden_states=torch.cat([txt, txt], dim=0),
            timestep=0.5,
        )
        assert lib27.sessions[-1]["options"]["av_conds"][0]["audio_keep_mask_b64"] == b64_a

        # Mismatched audio_keep_mask_b64 across two audio-bearing branches raises ValueError
        with pytest.raises(ValueError, match="mismatched audio"):
            h3.set_av_condition_branches(
                [
                    {"refs": [{"kind": "audio", "audio_latent": ref_aud_40, "audio_keep_mask_b64": b64_a}]},
                    {"refs": [{"kind": "audio", "audio_latent": ref_aud_40, "audio_keep_mask_b64": b64_b}]},
                ]
            )

        # Switching audio_keep_mask_b64 triggers fresh session via cond_sig
        sess_before = len(lib27.sessions)
        h3.set_av_conditions(refs=[{"kind": "audio", "audio_latent": ref_aud_40, "audio_keep_mask_b64": b64_a}])
        h3(vid, audio_hidden_states=aud, encoder_hidden_states=txt, timestep=0.5)
        h3.set_av_conditions(refs=[{"kind": "audio", "audio_latent": ref_aud_40, "audio_keep_mask_b64": b64_b}])
        h3(vid, audio_hidden_states=aud, encoder_hidden_states=txt, timestep=0.5)
        assert len(lib27.sessions) == sess_before + 2
        assert lib27.sessions[-2]["options"]["av_conds"][0]["audio_keep_mask_b64"] == b64_a
        assert lib27.sessions[-1]["options"]["av_conds"][0]["audio_keep_mask_b64"] == b64_b

        # (f) ConditionSelectConfig(enabled=True, audio=None) does NOT prune audio; audio=AudioSelectConfig() DOES
        h3.reset_request_state()
        h3.set_condition_select(ConditionSelectConfig(enabled=True, audio=None))
        h3.set_av_conditions(
            refs=[{"kind": "audio", "audio_latent": ref_aud_40, "audio_waveform": wf_speech, "sample_rate": 32000}]
        )
        h3(vid, audio_hidden_states=aud, encoder_hidden_states=txt, timestep=0.5)
        assert "audio_keep_mask_b64" not in lib27.sessions[-1]["options"]["av_conds"][0]

        h3.reset_request_state()
        h3.set_condition_select(ConditionSelectConfig(enabled=True, audio=AudioSelectConfig()))
        h3.set_av_conditions(
            refs=[{"kind": "audio", "audio_latent": ref_aud_40, "audio_waveform": wf_speech, "sample_rate": 32000}]
        )
        h3(vid, audio_hidden_states=aud, encoder_hidden_states=txt, timestep=0.5)
        assert "audio_keep_mask_b64" in lib27.sessions[-1]["options"]["av_conds"][0]
        assert "cond_select_schedule" in lib27.sessions[-1]["options"]

        # (g) refs_speedup=True on 0.0.27 computes _auto_audio_keep_mask and toggling OFF strips it cleanly
        h3.reset_request_state()
        h3.set_condition_select(None)
        h3.set_refs_speedup(True)
        h3.set_av_conditions(
            refs=[{"kind": "audio", "audio_latent": ref_aud_40, "audio_waveform": wf_speech, "sample_rate": 32000}]
        )
        assert h3._av_conditions is not None and h3._av_conditions["refs"][0].get("_auto_audio_keep_mask") is True
        assert h3_mod._spec_auto_mask_flags(h3._av_conditions) == ((), (), (True,))
        h3(vid, audio_hidden_states=aud, encoder_hidden_states=txt, timestep=0.5)
        assert "audio_keep_mask_b64" in lib27.sessions[-1]["options"]["av_conds"][0]
        h3.set_refs_speedup(False)
        h3(vid, audio_hidden_states=aud, encoder_hidden_states=txt, timestep=0.5)
        assert "audio_keep_mask_b64" not in lib27.sessions[-1]["options"]["av_conds"][0]
    finally:
        h3.close()

    # ── 2. Engine 0.0.26: refs_speedup=True gracefully skips audio with single warning while keeping visual speedup ──
    lib26 = FakeQFLib(engine_version=(0, 0, 26))
    h3_26 = QuantFuncMiniMaxH3Transformer3DModel.from_pretrained(
        dummy_ckpt, config=h3_cfg, lib=lib26, torch_dtype=torch.float32, refs_speedup=True
    )
    try:
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="quantfunc.models.minimax_h3"):
            h3_26.set_av_conditions(
                refs=[
                    {"kind": "image", "latent": ref_img, "pixels": fg_img},
                    {
                        "kind": "video_audio",
                        "latent": ref_va_lat,
                        "audio_latent": ref_aud_40,
                        "pixels": _make_translating_video(5, 128, 128),
                        "audio_waveform": wf_speech,
                        "sample_rate": 32000,
                    },
                ]
            )
            h3_26(vid, audio_hidden_states=aud, encoder_hidden_states=txt, timestep=0.5)
            # Second call does not duplicate warning
            h3_26.set_av_conditions(
                refs=[{"kind": "audio", "audio_latent": ref_aud_40, "audio_waveform": wf_speech, "sample_rate": 32000}]
            )
            h3_26(vid, audio_hidden_states=aud, encoder_hidden_states=txt, timestep=0.5)
        downgrade_warns = [r for r in caplog.records if "v0.0.27" in r.getMessage()]
        assert len(downgrade_warns) == 1
        opts_vis_ok = lib26.sessions[-2]["options"]
        assert "keep_mask_b64" in opts_vis_ok["av_conds"][0]
        assert "keep_mask_b64" in opts_vis_ok["av_conds"][1]
        assert "audio_keep_mask_b64" not in opts_vis_ok["av_conds"][1]

        # Contrast: explicit audio_keep_masks on 0.0.26 STILL fails closed with UnsupportedError!
        h3_26.set_av_conditions(
            refs=[{"kind": "audio", "audio_latent": ref_aud_40}],
            audio_keep_masks=[b64_a],
        )
        with pytest.raises(UnsupportedError, match="0.0.27"):
            h3_26(vid, audio_hidden_states=aud, encoder_hidden_states=txt, timestep=0.5)
    finally:
        h3_26.close()

    # ── 3. pipelines/minimax_h3.py: encode_h3_conditions_with_select dual-modality video_audio parallel backfill ──
    class _SlowAudProvider:
        name = "native_audio"

        def compute_entry(
            self,
            waveform: Any,
            *,
            cond_index: int,
            orig_frames: int,
            sample_rate: float,
            config: Any,
            audio_slot: int | None = None,
        ) -> AudioCondKeepEntry:
            _ = (waveform, sample_rate, config)
            time.sleep(0.06)
            return AudioCondKeepEntry(
                cond_index=cond_index,
                orig_frames=orig_frames,
                keep_mask=[i % 2 == 0 for i in range(orig_frames)],
                audio_slot=audio_slot,
            )

    class _SlowVisProvider:
        name = "native_mb"

        def compute_entry(
            self,
            pixels: Any,
            *,
            cond_index: int,
            orig_grid: tuple[int, int, int],
            config: ConditionSelectConfig,
            is_video: bool = False,
            temporal_grid: tuple[int, int | None] | None = None,
        ) -> CondKeepEntry:
            _ = (pixels, config, is_video, temporal_grid)
            time.sleep(0.06)
            n = orig_grid[0] * orig_grid[1] * orig_grid[2]
            return CondKeepEntry(cond_index=cond_index, orig_grid=orig_grid, keep_mask=[i % 2 == 0 for i in range(n)])

        def compute_plan(self, items: Any, *, config: ConditionSelectConfig) -> ConditionKeepPlan:
            return compute_condition_masks_parallel(items, config=config, provider=self)

    cfg_both = ConditionSelectConfig(enabled=True, audio=AudioSelectConfig())
    va_items = [
        {"kind": "image", "pixels": fg_img, "width": 128, "height": 128, "latent": ref_img},
        {
            "kind": "video_audio",
            "pixels": _make_translating_video(5, 128, 128),
            "width": 128,
            "height": 128,
            "latent_t": 2,
            "latent": ref_va_lat,
            "audio_latent": ref_aud_40,
            "audio_waveform": wf_speech,
            "sample_rate": 32000,
        },
        {
            "kind": "audio",
            "audio_latent": ref_aud_40,
            "audio_waveform": wf_speech,
            "sample_rate": 32000,
        },
    ]
    conds_out, plan_out = encode_h3_conditions_with_select(
        None,
        va_items,
        config=cfg_both,
        provider=_SlowVisProvider(),
        audio_provider=_SlowAudProvider(),
    )
    assert plan_out is not None
    assert len(plan_out.entries) == 2 and len(plan_out.audio_entries) == 2
    # video_audio at cond_index=1 has BOTH visual and audio entries mapped to the SAME cond_index=1!
    assert plan_out.entries[1].cond_index == 1 and plan_out.audio_entries[0].cond_index == 1
    assert plan_out.audio_entries[0].audio_slot == 0 and plan_out.audio_entries[1].audio_slot == 1
    assert "keep_mask_b64" in conds_out[0] and "audio_keep_mask_b64" not in conds_out[0]
    assert "keep_mask_b64" in conds_out[1] and "audio_keep_mask_b64" in conds_out[1]
    assert conds_out[1]["keep_mask_b64"] == plan_out.entries[1].keep_mask_b64
    assert conds_out[1]["audio_keep_mask_b64"] == plan_out.audio_entries[0].audio_keep_mask_b64
    assert "keep_mask_b64" not in conds_out[2] and "audio_keep_mask_b64" in conds_out[2]

    # When config.audio is None, encode_h3_conditions_with_select leaves audio untouched
    conds_no_aud, plan_no_aud = encode_h3_conditions_with_select(
        None,
        va_items,
        config=ConditionSelectConfig(enabled=True, audio=None),
    )
    assert plan_no_aud is not None and plan_no_aud.audio_entries == ()
    assert "keep_mask_b64" in conds_no_aud[1] and "audio_keep_mask_b64" not in conds_no_aud[1]
    assert "audio_keep_mask_b64" not in conds_no_aud[2]


# ── v0.0.30 refs_speedup v2.2/v2.3 Full SDK Tests (S1..S11 + Deltas 1..4) ────


def test_diffusers_edit_and_layered_pipelines_refs_speedup_end_to_end(tmp_path: Path) -> None:
    """S1: QwenImage21 Edit & QwenImage Edit/Layered Diffusers pipelines forward real step_ref_keep_masks."""
    from PIL import Image

    from quantfunc.models.qwen_image import QuantFuncQwenImageTransformer2DModel
    from quantfunc.pipelines.qwen_image import load_qwen_image_pipeline
    from quantfunc.pipelines.qwenimage21 import load_qwenimage21_pipeline
    from quantfunc.pipelines.serving import ServingPipeline

    ckpt = _write_safetensors(
        tmp_path / "qi_edit_s1.safetensors",
        {
            "w": ([2], "F32", b"\x00" * 8),
            "img_in.weight": ([16, 16], "F32", b"\x00" * (16 * 16 * 4)),
            "txt_norm.weight": ([64], "F32", b"\x00" * (64 * 4)),
            "txt_in.weight": ([64, 64], "F32", b"\x00" * (64 * 64 * 4)),
            "transformer_blocks.0.weight": ([16, 16], "F32", b"\x00" * (16 * 16 * 4)),
        },
    )
    lib = FakeQFLib(engine_version=(0, 0, 30))

    arr_u8 = _make_textured_quadrant_image(320, 320).astype(np.uint8)
    pil_im = Image.fromarray(arr_u8, mode="RGB")
    img_path = tmp_path / "ref_s1.png"
    pil_im.save(img_path)
    t_m11 = torch.from_numpy(arr_u8.astype(np.float32) / 127.5 - 1.0).permute(2, 0, 1)  # 3D CHW [-1,1]
    rgba_t = torch.cat([torch.from_numpy(arr_u8).permute(2, 0, 1), torch.full((1, 320, 320), 255, dtype=torch.uint8)], dim=0)
    gray_t = torch.from_numpy(arr_u8[:, :, :1]).permute(2, 0, 1)  # 1ch grayscale

    class _FakeEditPipe:
        def __init__(self, transformer: Any) -> None:
            self.transformer = transformer
            self.scheduler = None

        @classmethod
        def from_pretrained(cls, _mid: str, *, transformer: Any, **_kw: Any) -> _FakeEditPipe:
            return cls(transformer)

        def __call__(
            self,
            image: Any = None,
            prompt: str = "",
            images: Any = None,
        ) -> SimpleNamespace:
            raw_in = image if image is not None else images
            if raw_in is None:
                n_refs = 0
            elif isinstance(raw_in, list) and len(raw_in) == 1 and isinstance(raw_in[0], list):
                n_refs = len(raw_in[0])
            elif isinstance(raw_in, list):
                n_refs = len(raw_in)
            else:
                n_refs = 1
            refs = [torch.randn(1, 16, 10, 10) for _ in range(n_refs)]
            if isinstance(self.transformer, QuantFuncQwenImage21Transformer2DModel):
                self.transformer(
                    torch.randn(1, 16, 8, 8),
                    encoder_hidden_states=torch.randn(1, 8, 64),
                    timestep=torch.tensor([0.5]),
                    ref_latents=refs if refs else None,
                )
            else:
                self.transformer(
                    torch.randn(1, 16, 1, 8, 8),
                    encoder_hidden_states=torch.randn(1, 8, 64),
                    timestep=torch.tensor([0.5]),
                    ref_latents=[r.unsqueeze(2) for r in refs] if refs else None,
                )
            self.transformer.end_session_if_open()
            return SimpleNamespace(images=[pil_im], prompt=prompt)

    class _FakeKwargsEditPipe(_FakeEditPipe):
        def __call__(self, *args: Any, **kwargs: Any) -> SimpleNamespace:
            return super().__call__(
                image=kwargs.get("image", args[0] if args else None),
                prompt=kwargs.get("prompt", ""),
                images=kwargs.get("images"),
            )

    orig_sig = inspect.signature(_FakeEditPipe(None))

    # (1) QwenImage21 Edit: positional, mixed media list, images=, nested [[im1, im2]], **kwargs pipe, ServingPipeline
    xfm21 = QuantFuncQwenImage21Transformer2DModel.from_pretrained(
        ckpt, config=_make_qi21_cfg(), lib=lib, torch_dtype=torch.float32, refs_speedup=True
    )
    try:
        pipe21 = load_qwenimage21_pipeline(
            "dummy/qi21-edit",
            variant="edit",
            transformer=xfm21,
            refs_speedup=True,
            attach_hooks=False,
            scheduler=None,
            pipeline_cls=_FakeEditPipe,
        )
        assert isinstance(pipe21, _FakeEditPipe)
        assert inspect.signature(pipe21) == orig_sig

        # Positional call pipe(img, prompt)
        pipe21(pil_im, "edit positional")
        opts1 = lib.sessions[-1]["options"]
        assert "step_ref_keep_masks" in opts1 and len(opts1["step_ref_keep_masks"]) == 1
        bits1 = unpack_keep_mask_b64(opts1["step_ref_keep_masks"][0]["keep_mask_b64"], 100)
        assert sum(bits1) < 100
        assert xfm21._active_ref_pixels is None

        # Multi-type image=[pil, path, np, t_m11, rgba, gray]
        pipe21(image=[pil_im, img_path, arr_u8, t_m11, rgba_t, gray_t], prompt="multi")
        opts_multi = lib.sessions[-1]["options"]
        assert len(opts_multi["step_ref_keep_masks"]) == 6
        assert all(sum(unpack_keep_mask_b64(m["keep_mask_b64"], 100)) < 100 for m in opts_multi["step_ref_keep_masks"])

        # images= kwarg & nested [[im1, im2]]
        pipe21(images=[[pil_im, arr_u8]], prompt="nested")
        opts_nest = lib.sessions[-1]["options"]
        assert len(opts_nest["step_ref_keep_masks"]) == 2

        # **kwargs forwarding pipeline
        pipe21_kw = load_qwenimage21_pipeline(
            "dummy/qi21-edit",
            variant="edit",
            transformer=xfm21,
            refs_speedup=True,
            attach_hooks=False,
            scheduler=None,
            pipeline_cls=_FakeKwargsEditPipe,
        )
        pipe21_kw(image=pil_im, prompt="via kwargs")
        assert "step_ref_keep_masks" in lib.sessions[-1]["options"]

        # ServingPipeline(pipe).generate(...) delegates to pipe.__call__
        srv = ServingPipeline(pipe21)
        srv.generate(image=pil_im, prompt="via serving")
        assert "step_ref_keep_masks" in lib.sessions[-1]["options"]
        assert xfm21._active_ref_pixels is None
    finally:
        xfm21.close()

    # (2) QwenImage Edit & Layered variants
    qi_cfg = {"in_channels": 16, "latent_channels": 16, "joint_attention_dim": 64, "spatial_compression": 8, "patch_size": 1}
    for variant in ("edit", "layered"):
        xfm_qi = QuantFuncQwenImageTransformer2DModel.from_pretrained(
            ckpt, config=qi_cfg, lib=lib, torch_dtype=torch.float32, refs_speedup=True
        )
        try:
            pipe_qi = load_qwen_image_pipeline(
                "dummy/qi",
                variant=variant,
                transformer=xfm_qi,
                refs_speedup=True,
                attach_hooks=False,
                scheduler=None,
                pipeline_cls=_FakeEditPipe,
            )
            assert isinstance(pipe_qi, _FakeEditPipe)
            pipe_qi(image=pil_im, prompt=f"qi {variant}")
            opts_qi = lib.sessions[-1]["options"]
            assert "step_ref_keep_masks" in opts_qi and len(opts_qi["step_ref_keep_masks"]) == 1
            bits_qi = unpack_keep_mask_b64(opts_qi["step_ref_keep_masks"][0]["keep_mask_b64"], 100)
            assert sum(bits_qi) < 100
            assert xfm_qi._active_ref_pixels is None
        finally:
            xfm_qi.close()


def test_diffusers_edit_wrapper_guards_none_precedence_and_cleanup(tmp_path: Path) -> None:
    """S2: Edit wrapper guards: refs_speedup=False, image=None/[], non-**kwargs ref_pixels pop, presets, errors, .forward trap."""
    from quantfunc.pipelines._common import attach_diffusers_edit_ref_pixels_wrapper

    ckpt = _write_safetensors(tmp_path / "qi_s2.safetensors", {"w": ([2], "F32", b"\x00" * 8)})
    lib = FakeQFLib(engine_version=(0, 0, 30))
    arr_u8 = _make_textured_quadrant_image(64, 64)
    arr_custom = _make_textured_quadrant_image(64, 64, noise_amp=0.1)

    xfm = QuantFuncQwenImage21Transformer2DModel.from_pretrained(
        ckpt, config=_make_qi21_cfg(), lib=lib, torch_dtype=torch.float32, refs_speedup=False
    )
    seen_tl_pixels: list[Any] = []
    set_ref_calls: list[Any] = []
    orig_set_ref = xfm.set_ref_pixels

    def _spy_set_ref(px: Any) -> None:
        set_ref_calls.append(px)
        orig_set_ref(px)

    xfm.set_ref_pixels = _spy_set_ref  # type: ignore[method-assign]

    class _NoKwargsPipe:
        # Has a .forward(ref_pixels=...) attribute to prove wrapper inspects __call__, NOT .forward!
        def forward(self, ref_pixels: Any = None) -> None:
            _ = ref_pixels

        def __init__(self, transformer: Any, fail: bool = False) -> None:
            self.transformer = transformer
            self.fail = fail

        def __call__(self, image: Any = None, prompt: str = "") -> str:
            tl = getattr(self.transformer._thread_local_ref_pixels, "pixels", base_mod._SCOPE_UNSET)
            seen_tl_pixels.append(tl)
            if self.fail:
                raise RuntimeError("boom inside pipe")
            return prompt

    class _DeclaresRefPixelsPipe:
        def __init__(self, transformer: Any) -> None:
            self.transformer = transformer
            self.received: list[Any] = []

        def __call__(self, image: Any = None, ref_pixels: Any = None) -> None:
            tl = getattr(self.transformer._thread_local_ref_pixels, "pixels", base_mod._SCOPE_UNSET)
            self.received.append((image, ref_pixels, tl))

    try:
        pipe = attach_diffusers_edit_ref_pixels_wrapper(_NoKwargsPipe(xfm), label="NoKwPipe")

        # (a) refs_speedup=False -> zero extraction
        pipe(image=arr_u8, prompt="off")
        assert seen_tl_pixels[-1] is base_mod._SCOPE_UNSET

        # (b) runtime set_refs_speedup(True) takes effect immediately
        xfm.set_refs_speedup(True)
        pipe(image=arr_u8, prompt="on")
        assert isinstance(seen_tl_pixels[-1], list) and len(seen_tl_pixels[-1]) == 1

        # (c) image=None / image=[] NEVER call set_ref_pixels([]) or inject []
        set_ref_calls.clear()
        pipe(image=None, prompt="none")
        assert seen_tl_pixels[-1] is base_mod._SCOPE_UNSET
        pipe(image=[], prompt="empty")
        assert seen_tl_pixels[-1] is base_mod._SCOPE_UNSET
        assert len(set_ref_calls) == 0

        # (d) Non-**kwargs pipe with explicit ref_pixels=custom & ref_pixels=None: zero TypeError, overrides _active_ref_pixels, restores in finally!
        preset_t = torch.zeros((1, 3, 64, 64))
        xfm.set_ref_pixels([preset_t])
        custom_t = torch.ones((1, 3, 64, 64))
        pipe(image=arr_u8, prompt="explicit_custom", ref_pixels=[custom_t])
        assert isinstance(seen_tl_pixels[-1], list) and seen_tl_pixels[-1][0] is custom_t
        assert xfm._active_ref_pixels == [preset_t]

        # Explicit ref_pixels=None shadows _active_ref_pixels during call, restores afterwards!
        pipe(image=arr_u8, prompt="explicit_none", ref_pixels=None)
        assert seen_tl_pixels[-1] is None
        assert xfm._active_ref_pixels == [preset_t]
        assert getattr(xfm._thread_local_ref_pixels, "pixels", base_mod._SCOPE_UNSET) is base_mod._SCOPE_UNSET

        # (d2) Pipeline declaring ref_pixels in __call__ signature: passing ref_pixels=None skips Step 5 auto-extract!
        decl_pipe = attach_diffusers_edit_ref_pixels_wrapper(_DeclaresRefPixelsPipe(xfm), label="DeclPipe")
        xfm.set_ref_pixels(None)
        decl_pipe(image=arr_u8, ref_pixels=None)
        assert decl_pipe.received[-1][1] is None and decl_pipe.received[-1][2] is base_mod._SCOPE_UNSET

        # (e) Preset _active_ref_pixels / _active_ref_keep_masks / _active_condition_keep_plan not overwritten
        xfm.set_ref_pixels([preset_t])
        pipe(image=arr_custom, prompt="preset_px")
        assert seen_tl_pixels[-1] is base_mod._SCOPE_UNSET
        xfm.set_ref_pixels(None)

        xfm.set_ref_keep_masks([pack_keep_mask_b64([True] * 64)])
        pipe(image=arr_custom, prompt="preset_mask")
        assert seen_tl_pixels[-1] is base_mod._SCOPE_UNSET
        xfm.set_ref_keep_masks(None)

        xfm.set_condition_keep_plan(ConditionKeepPlan())
        pipe(image=arr_custom, prompt="preset_plan")
        assert seen_tl_pixels[-1] is base_mod._SCOPE_UNSET
        xfm.set_condition_keep_plan(None)

        # (f) Non-finite pixels raise ValueError
        bad_nan = torch.full((1, 3, 64, 64), float("nan"))
        with pytest.raises(ValueError, match="non-finite"):
            pipe(image=bad_nan, prompt="nan")
        assert getattr(xfm._thread_local_ref_pixels, "pixels", base_mod._SCOPE_UNSET) is base_mod._SCOPE_UNSET

        # (g) Internal exception restores thread-local & _active_ref_pixels in finally
        fail_pipe = attach_diffusers_edit_ref_pixels_wrapper(_NoKwargsPipe(xfm, fail=True), label="FailPipe")
        with pytest.raises(RuntimeError, match="boom inside pipe"):
            fail_pipe(image=arr_u8, prompt="boom")
        assert getattr(xfm._thread_local_ref_pixels, "pixels", base_mod._SCOPE_UNSET) is base_mod._SCOPE_UNSET
        assert xfm._active_ref_pixels is None

        # (h) Non-callable SimpleNamespace stub returned untouched
        ns_stub = SimpleNamespace(transformer=xfm)
        assert attach_diffusers_edit_ref_pixels_wrapper(ns_stub) is ns_stub
    finally:
        xfm.close()


def test_diffusers_edit_wrapper_gc_thread_isolation_and_multi_instance(tmp_path: Path) -> None:
    """S3 + S4 (M-S1 a..e): Weakref GC cycle break, concurrent thread isolation, multi-instance, & mutations."""
    import threading

    from quantfunc.pipelines._common import attach_diffusers_edit_ref_pixels_wrapper

    ckpt = _write_safetensors(tmp_path / "qi_s3.safetensors", {"w": ([2], "F32", b"\x00" * 8)})
    lib = FakeQFLib(engine_version=(0, 0, 30))

    # (a) GC cycle break: dynamically created pipeline class is collected when pipe goes out of scope!
    def _wrap_and_drop() -> weakref.ReferenceType[type[Any]]:
        class _EphemeralPipe:
            def __init__(self, transformer: Any) -> None:
                self.transformer = transformer

            def __call__(self, image: Any = None) -> Any:
                return image

        p = attach_diffusers_edit_ref_pixels_wrapper(_EphemeralPipe(SimpleNamespace()))
        ref_cls = weakref.ref(_EphemeralPipe)
        del p
        return ref_cls

    cls_ref = _wrap_and_drop()
    gc.collect()
    assert cls_ref() is None

    # (b) Two threads concurrently invoking the SAME pipeline with different images see isolated pixels!
    xfm = QuantFuncQwenImage21Transformer2DModel.from_pretrained(
        ckpt, config=_make_qi21_cfg(), lib=lib, torch_dtype=torch.float32, refs_speedup=True
    )
    try:
        barrier = threading.Barrier(2)
        thread_obs: dict[str, float] = {}

        class _ConcurrentPipe:
            def __init__(self, transformer: Any) -> None:
                self.transformer = transformer

            def __call__(self, image: Any = None, tag: str = "") -> None:
                barrier.wait(timeout=5.0)
                tl = getattr(self.transformer._thread_local_ref_pixels, "pixels", None)
                assert tl is not None and len(tl) == 1
                thread_obs[tag] = float(tl[0].mean().item())
                barrier.wait(timeout=5.0)

        cpipe = attach_diffusers_edit_ref_pixels_wrapper(_ConcurrentPipe(xfm), label="ConcPipe")
        img_lo = torch.full((1, 3, 32, 32), 0.1)
        img_hi = torch.full((1, 3, 32, 32), 0.9)
        t1 = threading.Thread(target=lambda: cpipe(image=img_lo, tag="lo"))
        t2 = threading.Thread(target=lambda: cpipe(image=img_hi, tag="hi"))
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
        assert abs(thread_obs["lo"] - 0.1) < 1e-4
        assert abs(thread_obs["hi"] - 0.9) < 1e-4

        # (c) Two instances of the same class stay independent
        xfm2 = QuantFuncQwenImage21Transformer2DModel.from_pretrained(
            ckpt, config=_make_qi21_cfg(), lib=lib, torch_dtype=torch.float32, refs_speedup=False
        )
        try:
            class _DualPipe:
                def __init__(self, transformer: Any) -> None:
                    self.transformer = transformer
                    self.last_tl: Any = None

                def __call__(self, image: Any = None) -> None:
                    self.last_tl = getattr(self.transformer._thread_local_ref_pixels, "pixels", base_mod._SCOPE_UNSET)

            p_on = attach_diffusers_edit_ref_pixels_wrapper(_DualPipe(xfm), label="P1")
            p_off = attach_diffusers_edit_ref_pixels_wrapper(_DualPipe(xfm2), label="P2")
            p_on(image=img_lo)
            p_off(image=img_hi)
            assert isinstance(p_on.last_tl, list) and p_off.last_tl is base_mod._SCOPE_UNSET
        finally:
            xfm2.close()

        # (S4 Mutations M-S1 a..e) — genuine executable compiled mutants on production modules
        from quantfunc.models.qwen_image import QuantFuncQwenImageTransformer2DModel
        from quantfunc.pipelines import _common as common_mod
        from quantfunc.pipelines import qwen_image as qwen_image_mod
        from quantfunc.pipelines import qwenimage21 as qwenimage21_mod

        tex_img = _make_textured_quadrant_image(320, 320)

        # M-S1(a): Mutate load_qwenimage21_pipeline (qwenimage21.py:185-190) AND
        # load_qwen_image_pipeline (qwen_image.py:809-814) to drop attach_diffusers_edit_ref_pixels_wrapper -> RED
        class _RawEdit21:
            def __init__(self, transformer: Any) -> None:
                self.transformer = transformer
                self.scheduler = None

            @classmethod
            def from_pretrained(cls, _m: str, *, transformer: Any, **_kw: Any) -> _RawEdit21:
                return cls(transformer)

            def __call__(self, image: Any = None) -> None:
                _ = image
                self.transformer(
                    torch.randn(1, 16, 8, 8),
                    encoder_hidden_states=torch.randn(1, 8, 64),
                    timestep=torch.tensor([0.5]),
                    ref_latents=[torch.randn(1, 16, 10, 10)],
                )
                self.transformer.end_session_if_open()

        class _RawEditQi:
            def __init__(self, transformer: Any) -> None:
                self.transformer = transformer
                self.scheduler = None

            @classmethod
            def from_pretrained(cls, _m: str, *, transformer: Any, **_kw: Any) -> _RawEditQi:
                return cls(transformer)

            def __call__(self, image: Any = None) -> None:
                _ = image
                self.transformer(
                    torch.randn(1, 16, 1, 8, 8),
                    encoder_hidden_states=torch.randn(1, 8, 64),
                    timestep=torch.tensor([0.5]),
                    ref_latents=[torch.randn(1, 16, 1, 10, 10)],
                )
                self.transformer.end_session_if_open()

        ok_pipe_21 = qwenimage21_mod.load_qwenimage21_pipeline(
            "dummy/qi21",
            variant="edit",
            transformer=xfm,
            refs_speedup=True,
            attach_hooks=False,
            scheduler=None,
            pipeline_cls=_RawEdit21,
        )
        ok_pipe_21(image=tex_img)
        assert "step_ref_keep_masks" in lib.sessions[-1]["options"]

        mut_load_21 = _compile_mutated_helper(
            qwenimage21_mod.load_qwenimage21_pipeline,
            'pipe = attach_diffusers_edit_ref_pixels_wrapper(\n'
            '            pipe,\n'
            '            label="QwenImage21EditPipeline",\n'
            '        )',
            "pass",
        )
        mut_pipe_21 = mut_load_21(
            "dummy/qi21",
            variant="edit",
            transformer=xfm,
            refs_speedup=True,
            attach_hooks=False,
            scheduler=None,
            pipeline_cls=_RawEdit21,
        )
        mut_pipe_21(image=tex_img)
        with pytest.raises(AssertionError):
            assert "step_ref_keep_masks" in lib.sessions[-1]["options"]

        ckpt_qi = _write_safetensors(
            tmp_path / "qi_s3_mut_a.safetensors",
            {
                "w": ([2], "F32", b"\x00" * 8),
                "img_in.weight": ([16, 16], "F32", b"\x00" * (16 * 16 * 4)),
                "txt_norm.weight": ([64], "F32", b"\x00" * (64 * 4)),
                "txt_in.weight": ([64, 64], "F32", b"\x00" * (64 * 64 * 4)),
                "transformer_blocks.0.weight": ([16, 16], "F32", b"\x00" * (16 * 16 * 4)),
            },
        )
        qi_cfg = {"in_channels": 16, "latent_channels": 16, "joint_attention_dim": 64, "spatial_compression": 8, "patch_size": 1}
        mut_load_qi = _compile_mutated_helper(
            qwen_image_mod.load_qwen_image_pipeline,
            'pipe = attach_diffusers_edit_ref_pixels_wrapper(\n'
            '            pipe,\n'
            '            label="QwenImageEditPipeline",\n'
            '        )',
            "pass",
        )
        for qi_var in ("edit", "layered"):
            xfm_qi = QuantFuncQwenImageTransformer2DModel.from_pretrained(
                ckpt_qi, config=qi_cfg, lib=lib, torch_dtype=torch.float32, refs_speedup=True
            )
            try:
                ok_pipe_qi = qwen_image_mod.load_qwen_image_pipeline(
                    "dummy/qi",
                    variant=qi_var,
                    transformer=xfm_qi,
                    refs_speedup=True,
                    attach_hooks=False,
                    scheduler=None,
                    pipeline_cls=_RawEditQi,
                )
                ok_pipe_qi(image=tex_img)
                assert "step_ref_keep_masks" in lib.sessions[-1]["options"]

                mut_pipe_qi = mut_load_qi(
                    "dummy/qi",
                    variant=qi_var,
                    transformer=xfm_qi,
                    refs_speedup=True,
                    attach_hooks=False,
                    scheduler=None,
                    pipeline_cls=_RawEditQi,
                )
                mut_pipe_qi(image=tex_img)
                with pytest.raises(AssertionError):
                    assert "step_ref_keep_masks" in lib.sessions[-1]["options"]
            finally:
                xfm_qi.close()

        # M-S1(b): Dropping finally restore leaks thread-local pixels on exception -> RED
        mut_scoped = _compile_mutated_helper(
            base_mod.QuantFuncBaseTransformer._scoped_ref_pixels.__wrapped__,  # type: ignore[attr-defined]
            'delattr(self._thread_local_ref_pixels, "pixels")',
            "pass",
        )
        # Confirm normal _scoped_ref_pixels cleans up while mutated leaks
        try:
            with mut_scoped(xfm, [img_lo]):
                raise RuntimeError("mut_b")
        except RuntimeError:
            pass
        assert getattr(xfm._thread_local_ref_pixels, "pixels", base_mod._SCOPE_UNSET) is not base_mod._SCOPE_UNSET
        delattr(xfm._thread_local_ref_pixels, "pixels")

        # M-S1(c): Mutate _common.py WeakKeyDictionary -> plain {} on real attach_diffusers_edit_ref_pixels_wrapper -> RED
        for cache_attr, allow_v5d in (
            ("_EDIT_REF_WRAPPER_CLASSES", False),
            ("_VIDEO_REF_WRAPPER_CLASSES", True),
        ):
            orig_cache = getattr(common_mod, cache_attr)
            plain_cache: dict[type[Any], Any] = {}
            setattr(common_mod, cache_attr, plain_cache)
            try:
                def _wrap_in_plain_cache(v5d: bool = allow_v5d) -> weakref.ReferenceType[type[Any]]:
                    class _LeakyPipe:
                        def __init__(self, transformer: Any) -> None:
                            self.transformer = transformer

                        def __call__(self, image: Any = None) -> Any:
                            return image

                    wrapped = common_mod.attach_diffusers_edit_ref_pixels_wrapper(
                        _LeakyPipe(SimpleNamespace()), allow_video_5d=v5d
                    )
                    ref_orig = weakref.ref(_LeakyPipe)
                    del wrapped
                    return ref_orig

                leak_ref = _wrap_in_plain_cache()
                gc.collect()
                with pytest.raises(AssertionError):
                    assert leak_ref() is None
            finally:
                plain_cache.clear()
                setattr(common_mod, cache_attr, orig_cache)

        # Also prove storing strong subcls value in WeakKeyDictionary prevents subclass GC -> RED
        mut_strong_val = _compile_mutated_helper(
            common_mod.attach_diffusers_edit_ref_pixels_wrapper,
            "cache[orig_cls] = weakref.ref(subcls)",
            "cache[orig_cls] = subcls",
        )
        orig_edit_cache = common_mod._EDIT_REF_WRAPPER_CLASSES
        tmp_weak_cache: weakref.WeakKeyDictionary[type[Any], Any] = weakref.WeakKeyDictionary()
        common_mod._EDIT_REF_WRAPPER_CLASSES = tmp_weak_cache  # type: ignore[assignment]
        try:
            def _wrap_strong_subcls() -> tuple[weakref.ReferenceType[type[Any]], weakref.ReferenceType[type[Any]]]:
                class _StrongValPipe:
                    def __init__(self, transformer: Any) -> None:
                        self.transformer = transformer

                    def __call__(self, image: Any = None) -> Any:
                        return image

                wrapped = mut_strong_val(_StrongValPipe(SimpleNamespace()))
                ref_base = weakref.ref(_StrongValPipe)
                ref_sub = weakref.ref(type(wrapped))
                del wrapped
                return ref_base, ref_sub

            b_ref, s_ref = _wrap_strong_subcls()
            gc.collect()
            with pytest.raises(AssertionError):
                assert b_ref() is None and s_ref() is None
        finally:
            tmp_weak_cache.clear()
            common_mod._EDIT_REF_WRAPPER_CLASSES = orig_edit_cache

        # M-S1(d): Mutate _common.py:2259 `if not extracted:` guard -> image=[] / image=None calls set_ref_pixels([]) -> RED
        class _FallbackSetRefXfm:
            def __init__(self) -> None:
                self._active_ref_pixels: Any = None
                self.set_calls: list[Any] = []

            def effective_condition_select(self) -> ConditionSelectConfig:
                return ConditionSelectConfig(enabled=True)

            def set_ref_pixels(self, px: Any) -> None:
                self.set_calls.append(px)
                self._active_ref_pixels = None if px is None else list(px)

        class _SpyPipeD:
            def __init__(self, transformer: Any) -> None:
                self.transformer = transformer
                self.seen_tl: Any = None

            def __call__(self, image: Any = None) -> None:
                _ = image
                tl_holder = getattr(self.transformer, "_thread_local_ref_pixels", None)
                self.seen_tl = (
                    getattr(tl_holder, "pixels", base_mod._SCOPE_UNSET)
                    if tl_holder is not None
                    else self.transformer._active_ref_pixels
                )

        fb_xfm_d = _FallbackSetRefXfm()
        pipe_d_fb = common_mod.attach_diffusers_edit_ref_pixels_wrapper(_SpyPipeD(fb_xfm_d), label="MutD_FB")
        pipe_d_real = common_mod.attach_diffusers_edit_ref_pixels_wrapper(_SpyPipeD(xfm), label="MutD_Real")
        # Unmutated baseline: image=[] never calls set_ref_pixels and never injects []
        pipe_d_fb(image=[])
        pipe_d_real(image=[])
        assert fb_xfm_d.set_calls == []
        assert pipe_d_real.seen_tl is base_mod._SCOPE_UNSET

        mut_invoke_d = _compile_mutated_helper(
            common_mod._invoke_with_edit_ref_pixels,
            "if not extracted:\n        return orig_call(pipe_self, *args, **call_kwargs)",
            "pass",
        )
        orig_invoke = common_mod._invoke_with_edit_ref_pixels
        common_mod._invoke_with_edit_ref_pixels = mut_invoke_d
        try:
            pipe_d_fb(image=[])
            with pytest.raises(AssertionError):
                assert len(fb_xfm_d.set_calls) == 0
            assert fb_xfm_d.set_calls[0] == []
            pipe_d_real(image=[])
            with pytest.raises(AssertionError):
                assert pipe_d_real.seen_tl is base_mod._SCOPE_UNSET
            assert pipe_d_real.seen_tl == []
        finally:
            common_mod._invoke_with_edit_ref_pixels = orig_invoke

        # Also mutate raw_media is None + if not extracted guards -> image=None calls set_ref_pixels([]) -> RED
        src_invoke_d = textwrap.dedent(inspect.getsource(common_mod._invoke_with_edit_ref_pixels))
        mut_src_d_none = src_invoke_d.replace(
            "if raw_media is None:\n        return orig_call(pipe_self, *args, **call_kwargs)",
            "pass",
            1,
        ).replace(
            "if not extracted:\n        return orig_call(pipe_self, *args, **call_kwargs)",
            "pass",
            1,
        )
        assert mut_src_d_none != src_invoke_d
        ns_d_none: dict[str, Any] = dict(common_mod._invoke_with_edit_ref_pixels.__globals__)
        exec(compile(mut_src_d_none, "<mutated:_invoke_with_edit_ref_pixels_none>", "exec"), ns_d_none)
        mut_invoke_d_none = ns_d_none["_invoke_with_edit_ref_pixels"]
        fb_xfm_d.set_calls.clear()
        common_mod._invoke_with_edit_ref_pixels = mut_invoke_d_none
        try:
            pipe_d_fb(image=None)
            with pytest.raises(AssertionError):
                assert len(fb_xfm_d.set_calls) == 0
            assert fb_xfm_d.set_calls[0] == []
        finally:
            common_mod._invoke_with_edit_ref_pixels = orig_invoke

        # M-S1(e): Mutate _common.py:2200-2207 pop("ref_pixels") AFTER sig.bind_partial -> strict pipe raises TypeError -> RED
        class _StrictPipeE:
            def __init__(self, transformer: Any) -> None:
                self.transformer = transformer
                self.seen_tl: Any = None

            def __call__(self, prompt: str, image: Any = None) -> str:
                _ = image
                self.seen_tl = getattr(self.transformer._thread_local_ref_pixels, "pixels", base_mod._SCOPE_UNSET)
                return prompt

        strict_pipe_e = common_mod.attach_diffusers_edit_ref_pixels_wrapper(_StrictPipeE(xfm), label="StrictE")
        assert strict_pipe_e("hello", image=img_lo, ref_pixels=[img_lo]) == "hello"
        assert isinstance(strict_pipe_e.seen_tl, list) and strict_pipe_e.seen_tl[0] is img_lo

        mut_invoke_e = _compile_mutated_helper(
            common_mod._invoke_with_edit_ref_pixels,
            '    if not declares_ref_pixels and "ref_pixels" in call_kwargs:\n'
            '        explicit_ref_pixels = call_kwargs.pop("ref_pixels")\n'
            "\n"
            "    try:\n"
            "        bound = sig.bind_partial(pipe_self, *args, **call_kwargs)",
            "    try:\n"
            "        bound = sig.bind_partial(pipe_self, *args, **call_kwargs)\n"
            '        if not declares_ref_pixels and "ref_pixels" in call_kwargs:\n'
            '            explicit_ref_pixels = call_kwargs.pop("ref_pixels")',
        )
        common_mod._invoke_with_edit_ref_pixels = mut_invoke_e
        try:
            with pytest.raises(TypeError, match="ref_pixels"):
                strict_pipe_e("hello", image=img_lo, ref_pixels=[img_lo])
        finally:
            common_mod._invoke_with_edit_ref_pixels = orig_invoke
    finally:
        xfm.close()


def test_ltx25_sdk_refs_speedup_ref_audio_and_frozen_video(tmp_path: Path) -> None:
    """S5 + Delta #4: Real compute_audio_condition_masks_parallel, B1/B2 CFG-parallel, 5D video temporal_grid=(8,None), batch=2 2*ppf slice, geom_key, reset."""
    from quantfunc.core.config import ParallelConfig
    from quantfunc.pipelines.ltx25 import load_ltx25_pipeline

    ckpt = _write_safetensors(tmp_path / "ltx25_s5.safetensors", {"w": ([2], "F32", b"\x00" * 8)})
    lib = FakeQFLib(engine_version=(0, 0, 30))
    ltx_cfg = _make_ltx_cfg()
    ltx_cfg["audio_latent_channels"] = 8
    ltx_cfg["default_fps"] = 24.0

    # Real speech-like waveform with long silence -> REAL compute_audio_condition_masks_parallel (NO mocking!)
    wf_16k = _make_speech_like_audio(
        sample_rate=16000,
        duration_s=4.0,
        channels=1,
        leading_silence_s=1.2,
        trailing_silence_s=1.2,
    )
    ref_aud_tokens = torch.randn(1, 50, 128)
    vid_5d = torch.from_numpy(_make_static_video(9, 192, 192)).permute(0, 3, 1, 2).unsqueeze(0).float() / 255.0  # [1, 9, 3, 192, 192]

    # (1) Single-batch B1: RefAudio + 5D multi-frame frozen prefix video (strict_frozen_frames=2 -> is_video=True, temporal_grid=(8,None))
    m = QuantFuncLTX25Transformer3DModel.from_pretrained(
        ckpt, config=ltx_cfg, lib=lib, torch_dtype=torch.float32, refs_speedup=True
    )
    try:
        m.set_reference_audio(ref_aud_tokens, waveform=wf_16k, sample_rate=16000)
        # 4 latent frames: frames 0,1 strictly frozen (0.0), frames 2,3 generated (1.0)
        t_frozen2 = torch.tensor([[0.0, 0.0, 0.5, 0.5]])
        hs = torch.randn(1, 128, 4, 6, 6)
        ahs = torch.randn(1, 10, 128)
        ctx = torch.randn(1, 8, 64)
        actx = torch.randn(1, 8, 64)

        m(
            hs,
            audio_hidden_states=ahs,
            encoder_hidden_states=ctx,
            audio_encoder_hidden_states=actx,
            timestep=t_frozen2,
            ref_pixels=[vid_5d[0]],  # [9, 3, 192, 192]
        )
        opts_b1 = lib.sessions[-1]["options"]
        assert "av_conds" in opts_b1 and "audio_keep_mask_b64" in opts_b1["av_conds"][0]
        aud_bits = unpack_keep_mask_b64(opts_b1["av_conds"][0]["audio_keep_mask_b64"], 50)
        assert 1 <= sum(aud_bits) < 50
        assert "step_ref_keep_masks" in opts_b1 and len(opts_b1["step_ref_keep_masks"]) == 1
        assert opts_b1["step_ref_keep_masks"][0]["orig_tokens"] == 2 * 6 * 6
        vid_bits = unpack_keep_mask_b64(opts_b1["step_ref_keep_masks"][0]["keep_mask_b64"], 72)
        assert 1 <= sum(vid_bits) < 72
        assert "cond_select_schedule" in opts_b1

        # Verify base.py cache_key isolates is_video / temporal_grid
        r_meta = torch.empty((1, 1, 2, 6, 6), device="meta")
        m1, _ = m._resolve_step_ref_select_options(
            refs=[r_meta], ref_pixels=[vid_5d[0]], is_video=True, temporal_grid=(8, None)
        )
        k1 = m._step_ref_select_cache[0] if m._step_ref_select_cache is not None else None
        assert k1 is not None and k1[-2:] == (True, (8, None))
        m._resolve_step_ref_select_options(
            refs=[r_meta], ref_pixels=[vid_5d[0]], is_video=True, temporal_grid=(4, 17)
        )
        k2 = m._step_ref_select_cache[0] if m._step_ref_select_cache is not None else None
        assert k2 != k1 and k2[-2:] == (True, (4, 17))
        assert m1 is not None

        # Changing audio_keep_mask changes geom_key and cleanly reopens session
        begins_before = len(lib.sessions)
        alt_aud_mask = [i % 2 == 0 for i in range(50)]
        m(
            hs,
            audio_hidden_states=ahs,
            encoder_hidden_states=ctx,
            audio_encoder_hidden_states=actx,
            timestep=t_frozen2,
            audio_keep_mask=alt_aud_mask,
            ref_pixels=[vid_5d[0]],
        )
        assert len(lib.sessions) > begins_before
        opts_alt = lib.sessions[-1]["options"]
        assert opts_alt["av_conds"][0]["audio_keep_mask_b64"] == pack_keep_mask_b64(alt_aud_mask)

        # reset_request_state() clears transient audio waveform / sample_rate / keep_mask
        m.reset_request_state()
        assert m._ref_audio_waveform is None
        assert m._ref_audio_sample_rate is None
        assert m._ref_audio_keep_mask is None
    finally:
        m.close()

    # (2) Delta #4: batch == 2 with len(frame_t_scales) == 2 * ppf (all-frozen slice per item, NEVER 2*ppf!)
    m_b2 = QuantFuncLTX25Transformer3DModel.from_pretrained(
        ckpt, config=ltx_cfg, lib=lib, torch_dtype=torch.float32, refs_speedup=True
    )
    try:
        hs2 = torch.randn(2, 128, 3, 4, 4)
        ctx2 = torch.randn(2, 8, 64)
        actx2 = torch.randn(2, 8, 64)
        # Simulate 2 * ppf all-frozen scales [0,0,0, 0,0,0] via _extract_video_sigma_and_frame_scales
        orig_ext = m_b2._extract_video_sigma_and_frame_scales
        m_b2._extract_video_sigma_and_frame_scales = lambda *_a, **_kw: ([0.5, 0.5], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0])  # type: ignore[method-assign]
        try:
            m_b2(
                hs2,
                encoder_hidden_states=ctx2,
                audio_encoder_hidden_states=actx2,
                timestep=0.5,
                ref_keep_masks=[pack_keep_mask_b64([True] * (3 * 4 * 4))],
            )
            opts_2ppf = lib.sessions[-1]["options"]
            assert opts_2ppf["step_ref_keep_masks"][0]["orig_tokens"] == 3 * 4 * 4
            assert len(opts_2ppf["frame_t_scales"]) == 3
        finally:
            m_b2._extract_video_sigma_and_frame_scales = orig_ext  # type: ignore[method-assign]
    finally:
        m_b2.close()

    # (3) B2 CFG-parallel injection (both audio_keep_mask_b64 and step_ref_keep_masks)
    par_cfg = ParallelConfig(devices=(0, 1), strategy="cfg_parallel")
    m_par = QuantFuncLTX25Transformer3DModel.from_pretrained(
        ckpt,
        config=ltx_cfg,
        lib=lib,
        torch_dtype=torch.float32,
        refs_speedup=True,
        parallel=par_cfg,
    )
    try:
        m_par.set_reference_audio(ref_aud_tokens, waveform=wf_16k, sample_rate=16000)
        t_b2 = torch.tensor([[0.0, 0.5, 0.5], [0.0, 0.5, 0.5]])
        m_par(
            torch.randn(2, 128, 3, 10, 10),
            audio_hidden_states=torch.randn(2, 10, 128),
            encoder_hidden_states=torch.randn(2, 8, 64),
            audio_encoder_hidden_states=torch.randn(2, 8, 64),
            timestep=t_b2,
            ref_pixels=[_make_textured_quadrant_image(320, 320)],
        )
        opts_par = lib.sessions[-1]["options"]
        assert "av_conds" in opts_par and "audio_keep_mask_b64" in opts_par["av_conds"][0]
        assert "step_ref_keep_masks" in opts_par and opts_par["step_ref_keep_masks"][0]["orig_tokens"] == 1 * 10 * 10
        assert "cond_select_schedule" in opts_par
    finally:
        m_par.close()

    # (4) load_ltx25_pipeline(refs_speedup=True) attaches allow_video_5d=True wrapper for video=
    class _FakeLtxPipe:
        def __init__(self, transformer: Any) -> None:
            self.transformer = transformer
            self.scheduler = None

        @classmethod
        def from_pretrained(cls, _m: str, *, transformer: Any, **_kw: Any) -> _FakeLtxPipe:
            return cls(transformer)

        def __call__(self, video: Any = None, prompt: str = "") -> SimpleNamespace:
            self.transformer(
                torch.randn(1, 128, 3, 6, 6),
                encoder_hidden_states=torch.randn(1, 8, 64),
                audio_encoder_hidden_states=torch.randn(1, 8, 64),
                timestep=torch.tensor([[0.0, 0.0, 0.5]]),
            )
            self.transformer.end_session_if_open()
            return SimpleNamespace(frames=[], prompt=prompt)

    xfm_ltx_p = QuantFuncLTX25Transformer3DModel.from_pretrained(
        ckpt, config=ltx_cfg, lib=lib, torch_dtype=torch.float32, refs_speedup=False
    )
    try:
        ltx_pipe = load_ltx25_pipeline(
            "dummy/ltx25",
            transformer=xfm_ltx_p,
            refs_speedup=True,
            attach_hooks=False,
            deterministic_scheduler=False,
            scheduler=None,
            pipeline_cls=_FakeLtxPipe,
        )
        assert xfm_ltx_p.refs_speedup is True
        ltx_pipe(video=vid_5d, prompt="v2v")
        opts_v2v = lib.sessions[-1]["options"]
        assert "step_ref_keep_masks" in opts_v2v and opts_v2v["step_ref_keep_masks"][0]["orig_tokens"] == 2 * 6 * 6
    finally:
        xfm_ltx_p.close()


def test_ltx25_sdk_refs_speedup_negative_guards_and_v030_gates(tmp_path: Path) -> None:
    """S6 + Delta #2: T2V/soft-strength 0-op vs explicit mask error, v0.0.30 gates on ltx25 & auto, raw JSON guards."""
    from quantfunc.pipelines.ltx25 import load_ltx25_pipeline

    ckpt = _write_safetensors(tmp_path / "ltx25_s6.safetensors", {"w": ([2], "F32", b"\x00" * 8)})
    lib30 = FakeQFLib(engine_version=(0, 0, 30))
    ltx_cfg = _make_ltx_cfg()
    ltx_cfg["audio_latent_channels"] = 8
    ltx_cfg["default_fps"] = 24.0

    # Non-bool refs_speedup rejected in load_ltx25_pipeline
    with pytest.raises(ValueError, match="refs_speedup must be bool"):
        load_ltx25_pipeline("dummy/ltx", refs_speedup=1)  # type: ignore[arg-type]

    m = QuantFuncLTX25Transformer3DModel.from_pretrained(
        ckpt, config=ltx_cfg, lib=lib30, torch_dtype=torch.float32, refs_speedup=True
    )
    try:
        hs = torch.randn(1, 128, 2, 4, 4)
        ctx = torch.randn(1, 8, 64)
        actx = torch.randn(1, 8, 64)
        px = _make_textured_quadrant_image(64, 64)

        # T2V (frame_t_scales=None) + ref_pixels -> strict 0-op (no step_ref_keep_masks)
        m(hs, encoder_hidden_states=ctx, audio_encoder_hidden_states=actx, timestep=0.5, ref_pixels=[px])
        opts_t2v = lib30.sessions[-1]["options"]
        assert "step_ref_keep_masks" not in opts_t2v and "cond_select_schedule" not in opts_t2v
        m.end_session_if_open()

        # Soft strength ([0.2, 1.0]) + ref_pixels -> strict 0-op; explicit ref_keep_masks -> ValueError!
        t_soft = torch.tensor([[0.2, 1.0]])
        m(hs, encoder_hidden_states=ctx, audio_encoder_hidden_states=actx, timestep=t_soft, ref_pixels=[px])
        opts_soft = lib30.sessions[-1]["options"]
        assert "step_ref_keep_masks" not in opts_soft
        m.end_session_if_open()

        with pytest.raises(ValueError, match="leading frozen frames"):
            m(
                hs,
                encoder_hidden_states=ctx,
                audio_encoder_hidden_states=actx,
                timestep=t_soft,
                ref_keep_masks=[pack_keep_mask_b64([True] * 16)],
            )

        # Missing sample_rate for waveform -> ValueError
        with pytest.raises(ValueError, match="sample_rate"):
            m.set_reference_audio(torch.randn(1, 10, 128), waveform=torch.zeros(1, 1600))
        with pytest.raises(ValueError, match="ref_audio_sample_rate"):
            m(
                hs,
                encoder_hidden_states=ctx,
                audio_encoder_hidden_states=actx,
                timestep=0.5,
                ref_audio_waveform=torch.zeros(1, 1600),
            )

        # text_keep_plan still rejected
        with pytest.raises(ValueError, match="text_keep_plan"):
            m(
                hs,
                encoder_hidden_states=ctx,
                audio_encoder_hidden_states=actx,
                timestep=0.5,
                text_keep_plan={"orig_len": 4, "keep_mask_b64": pack_keep_mask_b64([True] * 4)},
            )
    finally:
        m.close()

    # Engine 0.0.29 fails closed at BOTH _enforce_session_lib_version_gates (:1507) AND engine_version (:1575)
    lib29 = FakeQFLib(engine_version=(0, 0, 29))
    b64_25 = pack_keep_mask_b64([i % 2 == 0 for i in range(25)])
    b64_16 = pack_keep_mask_b64([i % 2 == 0 for i in range(16)])

    ltx_v030_payloads = [
        ("ltx25", {"step_ref_keep_masks": [{"orig_tokens": 16, "keep_mask_b64": b64_16}]}),
        ("ltx25", {"cond_select_schedule": {"mode": "static", "dense_tail_steps": 0}}),
        (
            "ltx25",
            {
                "av_conds": [
                    {
                        "kind": "audio",
                        "audio_latent_ptr": "0x1000",
                        "audio_latent_dims": [1, 25, 128],
                        "audio_keep_mask_b64": b64_25,
                    }
                ]
            },
        ),
        (
            "auto",
            {
                "av_conds": [
                    {
                        "kind": "audio",
                        "audio_latent_ptr": "0x1000",
                        "audio_latent_dims": [1, 25, 128],
                        "audio_keep_mask_b64": b64_25,
                    }
                ]
            },
        ),
        (
            "auto",
            {
                "av_conds": [
                    {
                        "kind": "audio",
                        "audio_latent_ptr": "0x1000",
                        "audio_latent_dims": [1, 8, 25, 16],
                        "audio_keep_mask_b64": b64_25,
                    }
                ]
            },
        ),
    ]
    for arch, payload in ltx_v030_payloads:
        with pytest.raises(UnsupportedError, match="0\\.0\\.30"):
            validate_session_options(payload, model_arch=arch, _lib=lib29)
        with pytest.raises(UnsupportedError, match="0\\.0\\.30"):
            validate_session_options(payload, model_arch=arch, engine_version=(0, 0, 29))

    # Delta #2: Malformed raw JSON passed before _validate_cond_select_session_options must NOT raise TypeError/IndexError
    assert handle_mod._collect_v030_session_features({"av_conds": ["not-a-dict"]}, model_arch="auto") == []
    assert validate_session_options({"av_conds": ["not-a-dict"]}, model_arch="auto", _lib=lib29) is not None
    malformed_raw_payloads = [
        {"av_conds": [{"kind": "audio", "audio_latent_ptr": "0x1000", "audio_latent_dims": [True, 25, 128], "audio_keep_mask_b64": b64_25}]},
        {"av_conds": [{"kind": "audio", "audio_latent_ptr": "0x1000", "audio_latent_dims": "bad", "audio_keep_mask_b64": b64_25}]},
        {"av_conds": [{"kind": "audio", "audio_latent_ptr": "0x1000", "audio_latent_dims": [1], "audio_keep_mask_b64": b64_25}]},
    ]
    for bad_raw in malformed_raw_payloads:
        assert handle_mod._collect_v030_session_features(bad_raw, model_arch="auto") == []
        with pytest.raises(InvalidArgError):
            validate_session_options(bad_raw, model_arch="auto", _lib=lib29)


def test_handle_audio_keep_mask_arch_and_auto_disambiguation() -> None:
    """S7 + S8 (M-S2) + Delta #1: handle.py audio_keep_mask_b64 3D/4D, MAX_LTX25_AUDIO_ROWS=65536, auto disambiguation, & mutations."""
    b64_10 = pack_keep_mask_b64([i % 2 == 0 for i in range(10)])
    b64_2 = pack_keep_mask_b64([True, False])
    b64_65536 = base64.b64encode(b"\xff" * (65536 // 8)).decode("ascii")
    b64_65537 = base64.b64encode(b"\xff" * (65536 // 8) + b"\x01").decode("ascii")

    def _mk_av(dims: list[int], b64: str, kind: str = "audio") -> dict[str, Any]:
        return {
            "av_conds": [
                {
                    "kind": kind,
                    "audio_latent_ptr": "0x2000",
                    "audio_latent_dims": dims,
                    "audio_keep_mask_b64": b64,
                }
            ]
        }

    assert handle_mod.MAX_LTX25_AUDIO_ROWS == 65536

    # Positive: ltx25 3D [1,R,128], 4D [1,8,R,16], exact 65536 boundary
    assert validate_session_options(_mk_av([1, 10, 128], b64_10), model_arch="ltx25", engine_version=(0, 0, 30)) is not None
    assert validate_session_options(_mk_av([1, 8, 10, 16], b64_10), model_arch="ltx25", engine_version=(0, 0, 30)) is not None
    assert validate_session_options(_mk_av([1, 8, 2, 16], b64_2), model_arch="ltx25", engine_version=(0, 0, 30)) is not None
    assert validate_session_options(_mk_av([1, 65536, 128], b64_65536), model_arch="ltx25", engine_version=(0, 0, 30)) is not None
    assert validate_session_options(_mk_av([1, 8, 65536, 16], b64_65536), model_arch="ltx25", engine_version=(0, 0, 30)) is not None

    # Delta #1 Negative: 65537 overflow rejected on BOTH 3D & 4D for ltx25 and auto!
    for arch in ("ltx25", "auto"):
        for dims_ov in ([1, 65537, 128], [1, 8, 65537, 16]):
            with pytest.raises(InvalidArgError, match="exceeds maximum 65536"):
                validate_session_options(_mk_av(dims_ov, b64_65537), model_arch=arch, engine_version=(0, 0, 30))

    # Negative: ltx25 rejects video_audio & wrong shapes
    with pytest.raises(InvalidArgError, match="kind='audio'"):
        validate_session_options(_mk_av([1, 10, 128], b64_10, kind="video_audio"), model_arch="ltx25", engine_version=(0, 0, 30))
    with pytest.raises(InvalidArgError):
        validate_session_options(_mk_av([1, 8, 10, 32], b64_10), model_arch="ltx25", engine_version=(0, 0, 30))

    # minimax_h3 accepts 4D, rejects 3D
    assert validate_session_options(_mk_av([1, 32, 2, 10], b64_10, kind="video_audio"), model_arch="minimax_h3", engine_version=(0, 0, 30)) is not None
    with pytest.raises(InvalidArgError, match="4D"):
        validate_session_options(_mk_av([1, 10, 128], b64_10), model_arch="minimax_h3", engine_version=(0, 0, 30))

    # arch_norm in ("", "auto") disambiguation
    for auto_arch in ("", "auto"):
        assert validate_session_options(_mk_av([1, 10, 128], b64_10), model_arch=auto_arch, engine_version=(0, 0, 30)) is not None
        assert validate_session_options(_mk_av([1, 8, 10, 16], b64_10), model_arch=auto_arch, engine_version=(0, 0, 30)) is not None
        assert validate_session_options(_mk_av([1, 32, 2, 10], b64_10, kind="video_audio"), model_arch=auto_arch, engine_version=(0, 0, 30)) is not None
        assert validate_session_options(_mk_av([1, 8, 2, 10], b64_10, kind="video_audio"), model_arch=auto_arch, engine_version=(0, 0, 30)) is not None
        with pytest.raises(InvalidArgError, match="kind='audio'"):
            validate_session_options(_mk_av([1, 8, 10, 16], b64_10, kind="video_audio"), model_arch=auto_arch, engine_version=(0, 0, 30))
        with pytest.raises(InvalidArgError, match="ambiguous"):
            validate_session_options(_mk_av([1, 8, 2, 16], b64_2), model_arch=auto_arch, engine_version=(0, 0, 30))

    # Unsupported architectures report ('minimax_h3', 'ltx25')
    for bad_arch in ("krea2", "wan", "minimax_h3_image", "moss_image"):
        with pytest.raises(InvalidArgError, match="ltx25"):
            validate_session_options(_mk_av([1, 32, 2, 10], b64_10), model_arch=bad_arch, engine_version=(0, 0, 30))

    # S8 Mutations M-S2(a..c)
    # (a) Taking adims[2] instead of adims[1] for LTX 3D breaks length check -> RED
    mut_a = _compile_mutated_helper(
        handle_mod._validate_cond_select_session_options,
        "if len(adims) == 3 and adims[0] == 1 and adims[2] == 128:\n                        audio_t = adims[1]",
        "if len(adims) == 3 and adims[0] == 1 and adims[2] == 128:\n                        audio_t = adims[2]",
    )
    with pytest.raises(InvalidArgError):
        mut_a(_mk_av([1, 10, 128], b64_10), model_arch="ltx25")

    # (b) Dropping model_arch=arch_norm forwarding in _enforce_session_lib_version_gates AND
    # validate_session_options call sites (handle.py:1612 & :1680) misses v0.0.30 gate -> RED
    ltx_sched_payload = {"cond_select_schedule": {"mode": "static", "dense_tail_steps": 0}}
    mut_b = _compile_mutated_helper(
        handle_mod._enforce_session_lib_version_gates,
        "_collect_v030_session_features(parsed, model_arch=model_arch)",
        "_collect_v030_session_features(parsed)",
    )
    lib29 = FakeQFLib(engine_version=(0, 0, 29))
    mut_b(ltx_sched_payload, lib29, model_arch="ltx25")
    with pytest.raises(UnsupportedError, match="0\\.0\\.30"):
        handle_mod._enforce_session_lib_version_gates(ltx_sched_payload, lib29, model_arch="ltx25")

    mut_b_lib = _compile_mutated_helper(
        handle_mod.validate_session_options,
        "_enforce_session_lib_version_gates(parsed, _lib, model_arch=arch_norm)",
        "_enforce_session_lib_version_gates(parsed, _lib)",
    )
    with pytest.raises(UnsupportedError, match="0\\.0\\.30"):
        validate_session_options(ltx_sched_payload, model_arch="ltx25", _lib=lib29)
    assert mut_b_lib(ltx_sched_payload, model_arch="ltx25", _lib=lib29) is not None

    mut_b_ver = _compile_mutated_helper(
        handle_mod.validate_session_options,
        "used_v030 = _collect_v030_session_features(parsed, model_arch=arch_norm)",
        "used_v030 = _collect_v030_session_features(parsed)",
    )
    with pytest.raises(UnsupportedError, match="0\\.0\\.30"):
        validate_session_options(ltx_sched_payload, model_arch="ltx25", engine_version=(0, 0, 29))
    assert mut_b_ver(ltx_sched_payload, model_arch="ltx25", engine_version=(0, 0, 29)) is not None

    # (c) Dropping ambiguous [1,8,2,16] guard lets ambiguous shape pass -> RED
    mut_c = _compile_mutated_helper(
        handle_mod._validate_cond_select_session_options,
        "if is_ltx_4d and is_h3_4d:",
        "if False:",
    )
    mut_c(_mk_av([1, 8, 2, 16], b64_2), model_arch="auto")


def test_qwen_image_pipeline_image_ref_images_isolation_and_warning(tmp_path: Path) -> None:
    """S9: QuantFuncQwenImagePipeline image= auto encode/ref_pixels, ref_latents priority, ref_images isolation, 1-shot warning."""
    import warnings as _warnings

    from PIL import Image

    from quantfunc.models.qwen_image import QuantFuncQwenImageTransformer2DModel
    from quantfunc.pipelines.qwen_image import QuantFuncQwenImagePipeline

    ckpt = _write_safetensors(
        tmp_path / "qi_s9.safetensors",
        {
            "w": ([2], "F32", b"\x00" * 8),
            "img_in.weight": ([16, 16], "F32", b"\x00" * (16 * 16 * 4)),
            "txt_norm.weight": ([64], "F32", b"\x00" * (64 * 4)),
            "txt_in.weight": ([64, 64], "F32", b"\x00" * (64 * 64 * 4)),
            "transformer_blocks.0.weight": ([16, 16], "F32", b"\x00" * (16 * 16 * 4)),
        },
    )
    lib = FakeQFLib(engine_version=(0, 0, 30))
    qi_cfg = {"in_channels": 16, "latent_channels": 16, "joint_attention_dim": 64, "spatial_compression": 8, "patch_size": 1}

    encode_calls = 0

    class _FakeWanVae:
        def encode(self, x: torch.Tensor) -> SimpleNamespace:
            nonlocal encode_calls
            encode_calls += 1
            return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: torch.randn(1, 16, 1, 10, 10)))

        def decode(self, z: torch.Tensor) -> SimpleNamespace:
            return SimpleNamespace(sample=torch.zeros(1, 3, 1, 64, 64))

    xfm = QuantFuncQwenImageTransformer2DModel.from_pretrained(
        ckpt, config=qi_cfg, lib=lib, torch_dtype=torch.float32, refs_speedup=True
    )
    try:
        pipe = QuantFuncQwenImagePipeline(transformer=xfm, vae=_FakeWanVae())
        assert pipe._warned_missing_ref_pixels is False

        im1 = Image.fromarray(_make_textured_quadrant_image(320, 320).astype(np.uint8), mode="RGB")
        im2 = Image.fromarray(_make_textured_quadrant_image(320, 320).astype(np.uint8), mode="RGB")
        pe = torch.randn(1, 8, 64)

        # (1) image= single & multi auto-encode + auto ref_pixels -> step_ref_keep_masks
        pipe(prompt_embeds=pe, image=im1, width=64, height=64, num_inference_steps=1, output_type="latent")
        assert encode_calls == 1
        opts1 = lib.sessions[-1]["options"]
        assert "step_ref_keep_masks" in opts1 and len(opts1["step_ref_keep_masks"]) == 1

        pipe(prompt_embeds=pe, image=[im1, im2], width=64, height=64, num_inference_steps=1, output_type="latent")
        assert encode_calls == 3
        opts2 = lib.sessions[-1]["options"]
        assert len(opts2["step_ref_keep_masks"]) == 2

        # (2) ref_latents= takes priority over image= encoding, while image= STILL provides ref_pixels!
        enc_before = encode_calls
        pre_lat = torch.randn(1, 16, 1, 10, 10)
        pipe(
            prompt_embeds=pe,
            image=im1,
            ref_latents=[pre_lat],
            width=64,
            height=64,
            num_inference_steps=1,
            output_type="latent",
        )
        assert encode_calls == enc_before
        assert "step_ref_keep_masks" in lib.sessions[-1]["options"]

        # (3) ref_images= (face refine) is strictly isolated from image= (never triggers edit VAE encode)
        enc_before = encode_calls
        pipe(
            prompt_embeds=pe,
            ref_images=[im1],
            width=64,
            height=64,
            num_inference_steps=1,
            output_type="latent",
        )
        assert encode_calls == enc_before
        assert "step_ref_keep_masks" not in lib.sessions[-1]["options"]

        # (4) Bare ref_latents= + refs_speedup=True emits EXACTLY ONE UserWarning across 2 calls
        with _warnings.catch_warnings(record=True) as wrec:
            _warnings.simplefilter("always")
            pipe(prompt_embeds=pe, ref_latents=[pre_lat], width=64, height=64, num_inference_steps=1, output_type="latent")
            pipe(prompt_embeds=pe, ref_latents=[pre_lat], width=64, height=64, num_inference_steps=1, output_type="latent")
        user_warns = [w for w in wrec if issubclass(w.category, UserWarning) and "bare ref_latents" in str(w.message)]
        assert len(user_warns) == 1

        # (5) vae=None + image= fails closed with RuntimeError
        pipe_novae = QuantFuncQwenImagePipeline(transformer=xfm, vae=None)
        with pytest.raises(RuntimeError, match="loaded VAE"):
            pipe_novae(prompt_embeds=pe, image=im1, width=64, height=64, num_inference_steps=1, output_type="latent")

        # (6) Invalid condition_select type fails fast BEFORE VAE encode (zero wasted encode calls)
        enc_before_bad = encode_calls
        with pytest.raises(TypeError, match="condition_select"):
            pipe(
                prompt_embeds=pe,
                image=im1,
                condition_select=123,  # type: ignore[arg-type]
                width=64,
                height=64,
                num_inference_steps=1,
                output_type="latent",
            )
        assert encode_calls == enc_before_bad
    finally:
        xfm.close()


def test_minimax_h3_image_pipeline_per_call_condition_select(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """S10 + S11 (M-S3) + Delta #3: Per-call condition_select synced across set_image_conditions & forward, CFG guards, & TypeError."""
    from PIL import Image

    from quantfunc.pipelines import minimax_h3_image as h3i_pipe_mod

    ckpt = _write_safetensors(tmp_path / "h3i_s10.safetensors", {"w": ([2], "F32", b"\x00" * 8)})
    lib = FakeQFLib(engine_version=(0, 0, 30))

    class _StubH3Vae:
        pixel_norm_type = "imagenet"
        latents_mean = [0.0] * 24
        latents_std = [1.0] * 24

        def encode(self, x: torch.Tensor) -> SimpleNamespace:
            b, _c, t, h, w = x.shape
            return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: torch.randn(b, 24, t, h // 16, w // 16)))

    pil_im = Image.fromarray(_make_textured_quadrant_image(128, 128).astype(np.uint8), mode="RGB")
    pe = torch.randn(1, 10, 64)
    npe = torch.randn(1, 10, 64)
    tags = [0, 0, 1, 1, 1, 1, 1, 1, 0, 0]

    # (1) refs_speedup=False + per-call condition_select={"enabled": True} -> BOTH set_image_conditions & forward emit keep_mask_b64!
    xfm_off = QuantFuncMiniMaxH3ImageTransformer2DModel.from_pretrained(
        ckpt, config=_make_h3img_cfg(), lib=lib, torch_dtype=torch.float32, refs_speedup=False
    )
    fwd_seen_cs: list[Any] = []
    orig_fwd_off = xfm_off.forward

    def _spy_fwd_off(*a: Any, **kw: Any) -> Any:
        fwd_seen_cs.append(kw.get("condition_select"))
        return orig_fwd_off(*a, **kw)

    xfm_off.forward = _spy_fwd_off  # type: ignore[method-assign]
    try:
        pipe_off = QuantFuncMiniMaxH3ImagePipeline(transformer=xfm_off, vae=_StubH3Vae())
        # Invalid type at top of __call__ even with image=None, text_token_tags=None -> immediate TypeError!
        with pytest.raises(TypeError, match="condition_select"):
            pipe_off(
                prompt_embeds=pe,
                image=None,
                text_token_tags=None,
                condition_select=123,  # type: ignore[arg-type]
                width=128,
                height=128,
                num_inference_steps=2,
                output_type="latent",
            )

        pipe_off(
            prompt_embeds=pe,
            image=pil_im,
            width=128,
            height=128,
            num_inference_steps=2,
            guidance_scale=1.0,
            condition_select={"enabled": True, "select_vlm_vision": False},
            output_type="latent",
        )
        assert fwd_seen_cs and all(isinstance(c, ConditionSelectConfig) and c.enabled for c in fwd_seen_cs)
        opts_on = lib.sessions[-1]["options"]
        assert "av_conds" in opts_on and "keep_mask_b64" in opts_on["av_conds"][0]
    finally:
        xfm_off.close()

    # (2) refs_speedup=True + per-call enabled=False -> clears keep_mask_b64; CFG + select_vlm_vision=True + None/False cases (Delta #3)
    xfm_on = QuantFuncMiniMaxH3ImageTransformer2DModel.from_pretrained(
        ckpt, config=_make_h3img_cfg(), lib=lib, torch_dtype=torch.float32, refs_speedup=True
    )
    fwd_seen_on: list[Any] = []
    orig_fwd_on = xfm_on.forward

    def _spy_fwd_on(*a: Any, **kw: Any) -> Any:
        fwd_seen_on.append(kw.get("condition_select"))
        return orig_fwd_on(*a, **kw)

    xfm_on.forward = _spy_fwd_on  # type: ignore[method-assign]
    try:
        pipe_on = QuantFuncMiniMaxH3ImagePipeline(transformer=xfm_on, vae=_StubH3Vae())

        # Per-call enabled=False overrides refs_speedup=True
        pipe_on(
            prompt_embeds=pe,
            image=pil_im,
            width=128,
            height=128,
            num_inference_steps=2,
            guidance_scale=1.0,
            condition_select={"enabled": False},
            output_type="latent",
        )
        assert fwd_seen_on and all(isinstance(c, ConditionSelectConfig) and not c.enabled for c in fwd_seen_on)
        opts_disabled = lib.sessions[-1]["options"]
        assert "keep_mask_b64" not in opts_disabled["av_conds"][0]

        # CFG + select_vlm_vision=True + condition_select=None -> zero dataclasses.replace(None) crash, warning, visual keep_mask_b64 kept!
        xfm_on.set_condition_select(ConditionSelectConfig(enabled=True, select_vlm_vision=True))
        fwd_seen_on.clear()
        with caplog.at_level(logging.WARNING, logger="quantfunc.pipelines.minimax_h3_image"):
            caplog.clear()
            pipe_on(
                prompt_embeds=pe,
                negative_prompt_embeds=npe,
                image=pil_im,
                text_token_tags=tags,
                width=128,
                height=128,
                num_inference_steps=2,
                guidance_scale=2.0,
                condition_select=None,
                output_type="latent",
            )
        assert any("skipping session-level text_keep_plan" in r.message for r in caplog.records)
        assert len(fwd_seen_on) == 4  # 2 steps * (v_cond + v_uncond)
        assert all(isinstance(c, ConditionSelectConfig) and c.enabled and not c.select_vlm_vision for c in fwd_seen_on)
        opts_cfg = lib.sessions[-1]["options"]
        assert "keep_mask_b64" in opts_cfg["av_conds"][0] and "text_keep_plan" not in opts_cfg

        # Delta #3a: (refs_speedup=True, do_cfg=True, select_vlm_vision=True on xfm, condition_select={"enabled": False})
        # MUST NOT be overwritten back to enabled=True and MUST NOT emit warning!
        fwd_seen_on.clear()
        with caplog.at_level(logging.WARNING, logger="quantfunc.pipelines.minimax_h3_image"):
            caplog.clear()
            pipe_on(
                prompt_embeds=pe,
                negative_prompt_embeds=npe,
                image=pil_im,
                text_token_tags=tags,
                width=128,
                height=128,
                num_inference_steps=2,
                guidance_scale=2.0,
                condition_select={"enabled": False},
                output_type="latent",
            )
        assert not any("skipping session-level text_keep_plan" in r.message for r in caplog.records)
        assert all(isinstance(c, ConditionSelectConfig) and not c.enabled for c in fwd_seen_on)
        assert "keep_mask_b64" not in lib.sessions[-1]["options"]["av_conds"][0]

        # Delta #3b: (do_cfg=True, condition_select={"enabled": False, "select_vlm_vision": True}) -> ZERO spurious warning!
        fwd_seen_on.clear()
        with caplog.at_level(logging.WARNING, logger="quantfunc.pipelines.minimax_h3_image"):
            caplog.clear()
            pipe_on(
                prompt_embeds=pe,
                negative_prompt_embeds=npe,
                image=pil_im,
                text_token_tags=tags,
                width=128,
                height=128,
                num_inference_steps=2,
                guidance_scale=2.0,
                condition_select={"enabled": False, "select_vlm_vision": True},
                output_type="latent",
            )
        assert not any("skipping session-level text_keep_plan" in r.message for r in caplog.records)
        assert all(isinstance(c, ConditionSelectConfig) and not c.enabled for c in fwd_seen_on)

        # S11 Mutation M-S3: Dropping condition_select=cs_override from transformer forward calls breaks per-call override -> RED!
        mut_call = _compile_mutated_helper(
            h3i_pipe_mod.QuantFuncMiniMaxH3ImagePipeline.__call__,
            'xfm_step_kw["condition_select"] = cs_override',
            "pass",
        )
        fwd_seen_on.clear()
        mut_call(
            pipe_on,
            prompt_embeds=pe,
            image=pil_im,
            width=128,
            height=128,
            num_inference_steps=2,
            guidance_scale=1.0,
            condition_select={"enabled": False},
            output_type="latent",
        )
        with pytest.raises(AssertionError):
            assert all(isinstance(c, ConditionSelectConfig) and not c.enabled for c in fwd_seen_on)
    finally:
        xfm_on.close()


def test_normalize_video_ref_5d_01_bcthw_btchw_bthwc_disambiguation() -> None:
    """R1 Regression: _normalize_video_ref_5d_01 handles BCTHW (T in 1/3/4/9), BTCHW (T in 1/9), & BTHWC (T in 1/4/9)."""
    from quantfunc.pipelines._common import _normalize_video_ref_5d_01

    h, w = 16, 20

    # (1) [1, 3, 1, H, W]: 1-frame RGB BCTHW (NOT 3-frame grayscale!)
    bcthw_1f = torch.zeros(1, 3, 1, h, w)
    for c, v in enumerate((0.1, 0.5, 0.9)):
        bcthw_1f[0, c, 0] = v
    out_1f = _normalize_video_ref_5d_01(bcthw_1f, label="bcthw_1f")
    assert tuple(out_1f.shape) == (1, 3, h, w)
    for c, v in enumerate((0.1, 0.5, 0.9)):
        assert torch.allclose(out_1f[0, c], torch.full((h, w), v), atol=1e-6)

    # (2) [1, 3, 3, H, W]: 3-frame RGB BCTHW — verify channel values are NOT transposed into time!
    bcthw_3f = torch.zeros(1, 3, 3, h, w)
    for c in range(3):
        for t in range(3):
            bcthw_3f[0, c, t] = (c * 3 + t + 1) / 12.0
    out_3f = _normalize_video_ref_5d_01(bcthw_3f, label="bcthw_3f")
    assert tuple(out_3f.shape) == (3, 3, h, w)
    for t in range(3):
        for c in range(3):
            expected = (c * 3 + t + 1) / 12.0
            assert torch.allclose(out_3f[t, c], torch.full((h, w), expected), atol=1e-6)

    # (3) [1, 3, 4, H, W] and [1, 3, 9, H, W]: multi-frame RGB BCTHW
    for nf in (4, 9):
        bcthw_nf = torch.zeros(1, 3, nf, h, w)
        for c in range(3):
            for t in range(nf):
                bcthw_nf[0, c, t] = (c * nf + t + 1) / float(3 * nf + 2)
        out_nf = _normalize_video_ref_5d_01(bcthw_nf, label=f"bcthw_{nf}f")
        assert tuple(out_nf.shape) == (nf, 3, h, w)
        for t in range(nf):
            for c in range(3):
                assert torch.allclose(out_nf[t, c], bcthw_nf[0, c, t], atol=1e-6)

    # (4) [1, 1, 3, H, W] and [1, 1, 4, H, W]: 1-frame RGB/RGBA BTCHW (NOT 3/4-frame grayscale!)
    btchw_1f = torch.zeros(1, 1, 3, h, w)
    for c, v in enumerate((0.2, 0.4, 0.8)):
        btchw_1f[0, 0, c] = v
    out_btchw_1f = _normalize_video_ref_5d_01(btchw_1f, label="btchw_1f")
    assert tuple(out_btchw_1f.shape) == (1, 3, h, w)
    for c, v in enumerate((0.2, 0.4, 0.8)):
        assert torch.allclose(out_btchw_1f[0, c], torch.full((h, w), v), atol=1e-6)

    btchw_1f_rgba = torch.cat([btchw_1f, torch.ones(1, 1, 1, h, w)], dim=2)
    out_btchw_1f_rgba = _normalize_video_ref_5d_01(btchw_1f_rgba, label="btchw_1f_rgba")
    assert tuple(out_btchw_1f_rgba.shape) == (1, 3, h, w)
    assert torch.allclose(out_btchw_1f_rgba, out_btchw_1f, atol=1e-6)

    # (5) [1, 1, 1, H, W]: 1-frame grayscale repeats to (1, 3, H, W)
    gray_1f = torch.full((1, 1, 1, h, w), 0.35)
    out_gray = _normalize_video_ref_5d_01(gray_1f, label="gray_1f")
    assert tuple(out_gray.shape) == (1, 3, h, w)
    assert torch.allclose(out_gray, torch.full((1, 3, h, w), 0.35), atol=1e-6)

    # (6) [1, 9, 3, H, W]: 9-frame RGB BTCHW
    btchw_9f = torch.zeros(1, 9, 3, h, w)
    for t in range(9):
        for c in range(3):
            btchw_9f[0, t, c] = (t * 3 + c + 1) / 30.0
    out_btchw_9f = _normalize_video_ref_5d_01(btchw_9f, label="btchw_9f")
    assert tuple(out_btchw_9f.shape) == (9, 3, h, w)
    assert torch.allclose(out_btchw_9f, btchw_9f[0], atol=1e-6)

    # (7) [1, 4, H, W, 3] (and T=1, 9): channel-last BTHWC
    for nf in (1, 4, 9):
        bthwc = torch.zeros(1, nf, h, w, 3)
        for t in range(nf):
            for c in range(3):
                bthwc[0, t, :, :, c] = (t * 3 + c + 1) / float(nf * 3 + 2)
        out_bthwc = _normalize_video_ref_5d_01(bthwc, label=f"bthwc_{nf}f")
        assert tuple(out_bthwc.shape) == (nf, 3, h, w)
        for t in range(nf):
            for c in range(3):
                assert torch.allclose(out_bthwc[t, c], bthwc[0, t, :, :, c], atol=1e-6)

    # (8) Reject unsupported shape & batch != 1
    with pytest.raises(ValueError, match="unsupported 5D"):
        _normalize_video_ref_5d_01(torch.zeros(1, 2, 2, 2, 2), label="bad_5d")
    with pytest.raises(ValueError, match="batch=1"):
        _normalize_video_ref_5d_01(torch.zeros(2, 3, 4, h, w), label="bad_b2")


def test_ltx25_inline_ref_audio_rebind_clears_stale_metadata(tmp_path: Path) -> None:
    """R1 Regression: inline ref_audio=a2 clears stale waveform/sample_rate/keep_mask from set_reference_audio(a1)."""
    ckpt = _write_safetensors(tmp_path / "ltx25_rebind.safetensors", {"w": ([2], "F32", b"\x00" * 8)})
    lib = FakeQFLib(engine_version=(0, 0, 30))
    ltx_cfg = _make_ltx_cfg()
    ltx_cfg["audio_latent_channels"] = 8
    ltx_cfg["default_fps"] = 24.0

    wf1 = _make_speech_like_audio(sample_rate=16000, duration_s=2.0, leading_silence_s=0.5, trailing_silence_s=0.5)
    a1 = torch.randn(1, 50, 128)
    a2_diff_len = torch.randn(1, 30, 128)
    a2_same_len = torch.randn(1, 50, 128)
    mask1 = [i % 2 == 0 for i in range(50)]

    hs = torch.randn(1, 128, 2, 4, 4)
    ahs = torch.randn(1, 10, 128)
    ctx = torch.randn(1, 8, 64)
    actx = torch.randn(1, 8, 64)

    m = QuantFuncLTX25Transformer3DModel.from_pretrained(
        ckpt, config=ltx_cfg, lib=lib, torch_dtype=torch.float32, refs_speedup=True
    )
    try:
        # (1) Same-object inline pass (a1 is prev_raw, unmodified) preserves attached waveform/SR/keep_mask
        m.set_reference_audio(a1, waveform=wf1, sample_rate=16000, audio_keep_mask=mask1)
        m(
            hs,
            audio_hidden_states=ahs,
            encoder_hidden_states=ctx,
            audio_encoder_hidden_states=actx,
            timestep=0.5,
            ref_audio=a1,
        )
        assert m._ref_audio_waveform is wf1
        assert m._ref_audio_sample_rate == pytest.approx(16000.0)
        assert m._ref_audio_keep_mask == mask1
        assert lib.sessions[-1]["options"]["av_conds"][0]["audio_keep_mask_b64"] == pack_keep_mask_b64(mask1)
        m.end_session_if_open()

        # (2) New inline ref_audio (different tensor & different length) clears stale mask/waveform/SR
        m(
            hs,
            audio_hidden_states=ahs,
            encoder_hidden_states=ctx,
            audio_encoder_hidden_states=actx,
            timestep=0.5,
            ref_audio=a2_diff_len,
        )
        assert m._ref_audio_waveform is None
        assert m._ref_audio_sample_rate is None
        assert m._ref_audio_keep_mask is None
        assert "audio_keep_mask_b64" not in lib.sessions[-1]["options"]["av_conds"][0]
        m.end_session_if_open()

        # (3) New inline ref_audio of SAME length (50) MUST NOT silently inherit a1's mask1/waveform/SR!
        m.set_reference_audio(a1, waveform=wf1, sample_rate=16000, audio_keep_mask=mask1)
        m(
            hs,
            audio_hidden_states=ahs,
            encoder_hidden_states=ctx,
            audio_encoder_hidden_states=actx,
            timestep=0.5,
            ref_audio=a2_same_len,
        )
        assert m._ref_audio_waveform is None
        assert m._ref_audio_sample_rate is None
        assert m._ref_audio_keep_mask is None
        assert "audio_keep_mask_b64" not in lib.sessions[-1]["options"]["av_conds"][0]
        m.end_session_if_open()

        # (4) In-place mutation of a1 between sessions also invalidates stale metadata
        m.set_reference_audio(a1, waveform=wf1, sample_rate=16000, audio_keep_mask=mask1)
        a1.add_(1.0)
        m(
            hs,
            audio_hidden_states=ahs,
            encoder_hidden_states=ctx,
            audio_encoder_hidden_states=actx,
            timestep=0.5,
            ref_audio=a1,
        )
        assert m._ref_audio_waveform is None
        assert m._ref_audio_sample_rate is None
        assert m._ref_audio_keep_mask is None
        assert "audio_keep_mask_b64" not in lib.sessions[-1]["options"]["av_conds"][0]
        m.end_session_if_open()

        # (5) Rebinding ref_audio=a2 with ref_audio_waveform=wf1 but NO ref_audio_sample_rate MUST fail closed
        #     atomically without mutating prior a1 state or wiping its attached metadata.
        m.set_reference_audio(a1, waveform=wf1, sample_rate=16000, audio_keep_mask=mask1)
        with pytest.raises(ValueError, match="ref_audio_sample_rate"):
            m(
                hs,
                audio_hidden_states=ahs,
                encoder_hidden_states=ctx,
                audio_encoder_hidden_states=actx,
                timestep=0.5,
                ref_audio=a2_same_len,
                ref_audio_waveform=wf1,
            )
        assert m._ref_audio_state is not None and m._ref_audio_state[0] is a1
        assert m._ref_audio_waveform is wf1
        assert m._ref_audio_sample_rate == 16000.0
        assert m._ref_audio_keep_mask is mask1
    finally:
        m.close()




