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
    assert NATIVE_MB_ALGO_VERSION == 1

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
    assert len(SESSION_OPTIONS_ALLOWLIST) == 28
    assert T16_COND_SELECT_SESSION_KEYS == frozenset(
        {"text_keep_plan", "step_ref_keep_masks", "cond_select_schedule"}
    )
    assert MIN_ENGINE_VERSION_FOR_COND_SELECT == (0, 0, 26)
    assert VALID_LORA_SCOPES == ("auto", "all", "ref_only", "ref_visual_only")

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
        qi(
            x_b2,
            encoder_hidden_states=ctx_b2,
            timestep=0.5,
            ref_latents=[ref_a, ref_b],
            ref_pixels=[fg_img, None],
        )
        qi_opts = fake_qf_lib.sessions[-1]["options"]
        assert qi_opts["cond_select_schedule"] == {"mode": "prefix_sparse_tail_full", "dense_tail_steps": 2}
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
        "audio_num_mel_bins": 16,
        "caption_channels": 64,
        "audio_caption_channels": 64,
        "spatial_compression": 32,
        "temporal_compression": 8,
    }
    ltx_h = QFEngineHandle.create(fake_qf_lib, weights_path="ltx25.st", create_cfg={"model_arch": "ltx25"})
    ltx = QuantFuncLTX25Transformer3DModel(handle=ltx_h, config=ltx_cfg, lib=fake_qf_lib)
    try:
        with pytest.raises(UnsupportedError):
            ltx.set_condition_select(ConditionSelectConfig(enabled=True))
        with pytest.raises(UnsupportedError):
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

    # 3. 4-channel RGBA image & video inputs match 3-channel RGB bit-for-bit (ignoring alpha)
    rgb_f = _make_textured_quadrant_image(128, 128, noise_amp=0.6) / 255.0  # [128, 128, 3] in [0, 1]
    alpha = np.linspace(0.0, 1.0, 128 * 128, dtype=np.float32).reshape(128, 128, 1)
    rgba_bhwc = np.concatenate([rgb_f, alpha], axis=-1)[None, ...]  # ComfyUI [1, 128, 128, 4]
    rgba_bchw = np.transpose(rgba_bhwc, (0, 3, 1, 2))  # [1, 4, 128, 128]
    rgba_u8 = (rgba_bhwc * 255.0).round().astype(np.uint8)

    ent_rgb = mb_provider.compute_entry(rgb_f[None, ...], cond_index=0, orig_grid=(1, 4, 4), config=cfg)
    ent_rgba_bhwc = mb_provider.compute_entry(rgba_bhwc, cond_index=0, orig_grid=(1, 4, 4), config=cfg)
    ent_rgba_bchw = mb_provider.compute_entry(rgba_bchw, cond_index=0, orig_grid=(1, 4, 4), config=cfg)
    ent_rgba_u8 = mb_provider.compute_entry(rgba_u8, cond_index=0, orig_grid=(1, 4, 4), config=cfg)
    assert ent_rgba_bhwc.keep_mask == ent_rgb.keep_mask
    assert ent_rgba_bchw.keep_mask == ent_rgb.keep_mask
    assert ent_rgba_u8.keep_mask == ent_rgb.keep_mask

    vid_rgb = _make_translating_video(5, 128, 128)  # [5, 128, 128, 3]
    vid_rgba = np.concatenate([vid_rgb, np.full((5, 128, 128, 1), 127.0, dtype=np.float32)], axis=-1)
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
        assert qi_opts["cond_select_schedule"] == {"mode": "prefix_sparse_tail_full", "dense_tail_steps": 1}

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

