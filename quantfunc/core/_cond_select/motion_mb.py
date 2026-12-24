"""L1 16x16 macroblock coarse-to-fine motion estimation (CPU & bounded GPU)."""

from __future__ import annotations

import hashlib
import math
import os
import sys
import threading
import zlib
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from functools import lru_cache
from typing import Any

from ..cond_select import (
    DEFAULT_AUDIO_MAX_DROP_RATIO,
    MAX_COND_KEEP_TOKENS,
    NATIVE_AUDIO_ALGO_VERSION,
    NATIVE_MB_ALGO_VERSION,
    AudioCondKeepEntry,
    AudioSelectConfig,
    ConditionKeepPlan,
    ConditionMaskProvider,
    ConditionSelectConfig,
    CondKeepEntry,
    rescale_thresholds,
    unpack_keep_mask_b64,
)


from . import ycbcra_dct as _y


_COARSE_OFFSETS_HALF: tuple[int, ...] = (-6, -4, -2, 0, 2, 4, 6)


_HALF_REFINE_OFFSETS: tuple[tuple[int, int], ...] = (
    (0, 0),
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
    (-1, -1),
    (-1, 1),
    (1, -1),
    (1, 1),
)


_HALF_REFINE_NONZERO: tuple[tuple[int, int], ...] = tuple(
    (oy, ox) for oy, ox in _HALF_REFINE_OFFSETS if oy != 0 or ox != 0
)


_DIAMOND_LARGE: tuple[tuple[int, int], ...] = (
    (0, 0),
    (-2, 0),
    (2, 0),
    (0, -2),
    (0, 2),
    (-1, -1),
    (-1, 1),
    (1, -1),
    (1, 1),
)


_DIAMOND_SMALL: tuple[tuple[int, int], ...] = (
    (0, 0),
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
)


def _extract_shifted_blocks(
    ref_padded: Any,
    pad: int,
    dy: Any,
    dx: Any,
    mb_h: int,
    mb_w: int,
    block_size: int,
    *,
    ref_flat: Any = None,
    base_y_grid: Any = None,
    base_x_grid: Any = None,
    offs_flat: Any = None,
) -> Any:
    """Gather ``[mb_h, mb_w, block_size, block_size]`` shifted reference blocks via flat 1D ``np.take``."""
    np = _y._import_numpy()
    w_p = int(ref_padded.shape[1])
    if ref_flat is None:
        ref_flat = np.ascontiguousarray(ref_padded).reshape(-1)
    if base_y_grid is None:
        base_y_grid = (np.arange(mb_h, dtype=np.intp) * block_size + pad)[:, None]
    if base_x_grid is None:
        base_x_grid = (np.arange(mb_w, dtype=np.intp) * block_size + pad)[None, :]
    if offs_flat is None:
        offs = np.arange(block_size, dtype=np.intp)
        offs_flat = (offs[:, None] * w_p + offs[None, :]).reshape(1, 1, block_size * block_size)
    top_left = (base_y_grid + dy) * w_p + (base_x_grid + dx)
    flat_idx = top_left[:, :, None] + offs_flat
    return np.take(ref_flat, flat_idx).reshape(mb_h, mb_w, block_size, block_size)


def _compute_inter_macroblock_signals(
    cur_frame: Any,
    ref_frame: Any,
    *,
    skip_sad: float,
    intra_deadzone: float,
) -> tuple[Any, Any, Any]:
    """Compute P-frame 16x16 zero-MV SKIP, 2x coarse + +-2px diamond motion search, and residual energy."""
    np = _y._import_numpy()
    h, w = int(cur_frame.shape[0]), int(cur_frame.shape[1])
    mb_h = h // _y._MB_SIZE
    mb_w = w // _y._MB_SIZE

    cur_blocks = cur_frame.reshape(mb_h, _y._MB_SIZE, mb_w, _y._MB_SIZE).transpose(0, 2, 1, 3)
    ref_blocks0 = ref_frame.reshape(mb_h, _y._MB_SIZE, mb_w, _y._MB_SIZE).transpose(0, 2, 1, 3)

    # Zero-MV SKIP check (forces motion and residual strictly to 0 for static macroblocks).
    diff0 = np.abs(cur_blocks - ref_blocks0)
    sad0 = diff0.sum(axis=(-2, -1), dtype=np.float64).astype(np.float32)
    mad0 = sad0 / np.float32(_y._MB_PIXELS)
    zero_skip = mad0 <= float(skip_sad)

    if bool(zero_skip.all()):
        zeros_f = np.zeros((mb_h, mb_w), dtype=np.float32)
        ones_u8 = np.ones((mb_h, mb_w), dtype=np.uint8)
        return zeros_f, zeros_f.copy(), ones_u8

    # Stage 1 & 2: 2x average-pooled coarse block matching (8x8 blocks at half resolution).
    half_h = h // 2
    half_w = w // 2
    half_bs = _y._MB_SIZE // 2
    cur_half = cur_frame.reshape(half_h, 2, half_w, 2).mean(axis=(1, 3))
    ref_half = ref_frame.reshape(half_h, 2, half_w, 2).mean(axis=(1, 3))
    cur_half_blocks = cur_half.reshape(mb_h, half_bs, mb_w, half_bs).transpose(0, 2, 1, 3)

    pad_half = max(abs(o) for o in _COARSE_OFFSETS_HALF) + 2
    ref_half_pad = np.ascontiguousarray(
        np.pad(ref_half, ((pad_half, pad_half), (pad_half, pad_half)), mode="edge")
    )
    half_w_p = int(ref_half_pad.shape[1])
    ref_half_flat = ref_half_pad.reshape(-1)
    base_y_h = (np.arange(mb_h, dtype=np.intp) * half_bs + pad_half)[:, None]
    base_x_h = (np.arange(mb_w, dtype=np.intp) * half_bs + pad_half)[None, :]
    offs_h = np.arange(half_bs, dtype=np.intp)
    offs_half_flat = (offs_h[:, None] * half_w_p + offs_h[None, :]).reshape(1, 1, half_bs * half_bs)

    best_cost = np.full((mb_h, mb_w), np.float32(1e30), dtype=np.float32)
    best_dy_h = np.zeros((mb_h, mb_w), dtype=np.int32)
    best_dx_h = np.zeros((mb_h, mb_w), dtype=np.int32)

    for sy in _COARSE_OFFSETS_HALF:
        for sx in _COARSE_OFFSETS_HALF:
            cand = ref_half_pad[
                pad_half + sy : pad_half + sy + half_h,
                pad_half + sx : pad_half + sx + half_w,
            ].reshape(mb_h, half_bs, mb_w, half_bs).transpose(0, 2, 1, 3)
            # Tiny deterministic preference for smaller MV magnitude on exact ties.
            mv_bias = np.float32(1e-3 * (sy * sy + sx * sx))
            cost = np.abs(cur_half_blocks - cand).sum(axis=(-2, -1)) + mv_bias
            better = cost < best_cost
            best_cost = np.where(better, cost, best_cost)
            best_dy_h = np.where(better, sy, best_dy_h)
            best_dx_h = np.where(better, sx, best_dx_h)

    # Half-res +-1 refinement around coarse winner.
    base_dy_h = best_dy_h.copy()
    base_dx_h = best_dx_h.copy()
    for oy, ox in _HALF_REFINE_OFFSETS:
        if oy == 0 and ox == 0:
            continue
        dy_c = base_dy_h + oy
        dx_c = base_dx_h + ox
        cand = _extract_shifted_blocks(
            ref_half_pad,
            pad_half,
            dy_c,
            dx_c,
            mb_h,
            mb_w,
            half_bs,
            ref_flat=ref_half_flat,
            base_y_grid=base_y_h,
            base_x_grid=base_x_h,
            offs_flat=offs_half_flat,
        )
        mv_bias = (dy_c * dy_c + dx_c * dx_c).astype(np.float32) * np.float32(1e-3)
        cost = np.abs(cur_half_blocks - cand).sum(axis=(-2, -1)) + mv_bias
        better = cost < best_cost
        best_cost = np.where(better, cost, best_cost)
        best_dy_h = np.where(better, dy_c, best_dy_h)
        best_dx_h = np.where(better, dx_c, best_dx_h)

    # Stage 3: Full-resolution +-2px diamond refinement.
    pad_full = (pad_half + 1) * 2 + 4
    ref_full_pad = np.ascontiguousarray(
        np.pad(ref_frame, ((pad_full, pad_full), (pad_full, pad_full)), mode="edge")
    )
    full_w_p = int(ref_full_pad.shape[1])
    ref_full_flat = ref_full_pad.reshape(-1)
    base_y_f = (np.arange(mb_h, dtype=np.intp) * _y._MB_SIZE + pad_full)[:, None]
    base_x_f = (np.arange(mb_w, dtype=np.intp) * _y._MB_SIZE + pad_full)[None, :]
    offs_f = np.arange(_y._MB_SIZE, dtype=np.intp)
    offs_full_flat = (offs_f[:, None] * full_w_p + offs_f[None, :]).reshape(1, 1, _y._MB_SIZE * _y._MB_SIZE)

    best_dy = best_dy_h * 2
    best_dx = best_dx_h * 2
    best_full_cost = np.full((mb_h, mb_w), np.float32(1e30), dtype=np.float32)

    for diamond in (_DIAMOND_LARGE, _DIAMOND_SMALL):
        seed_dy = best_dy.copy()
        seed_dx = best_dx.copy()
        for oy, ox in diamond:
            dy_c = seed_dy + oy
            dx_c = seed_dx + ox
            cand = _extract_shifted_blocks(
                ref_full_pad,
                pad_full,
                dy_c,
                dx_c,
                mb_h,
                mb_w,
                _y._MB_SIZE,
                ref_flat=ref_full_flat,
                base_y_grid=base_y_f,
                base_x_grid=base_x_f,
                offs_flat=offs_full_flat,
            )
            mv_bias = (dy_c * dy_c + dx_c * dx_c).astype(np.float32) * np.float32(1e-3)
            cost = np.abs(cur_blocks - cand).sum(axis=(-2, -1)) + mv_bias
            better = cost < best_full_cost
            best_full_cost = np.where(better, cost, best_full_cost)
            best_dy = np.where(better, dy_c, best_dy)
            best_dx = np.where(better, dx_c, best_dx)

    # Guarantee zero-MV wins whenever it is at least as good as the best searched candidate.
    zero_better = sad0 <= best_full_cost
    best_dy = np.where(zero_better | zero_skip, 0, best_dy)
    best_dx = np.where(zero_better | zero_skip, 0, best_dx)

    best_ref = _extract_shifted_blocks(
        ref_full_pad,
        pad_full,
        best_dy,
        best_dx,
        mb_h,
        mb_w,
        _y._MB_SIZE,
        ref_flat=ref_full_flat,
        base_y_grid=base_y_f,
        base_x_grid=base_x_f,
        offs_flat=offs_full_flat,
    )
    res_inter = cur_blocks - best_ref
    res_sum, dct_skip = _y._dct_deadzone_energy(res_inter, intra_deadzone)

    motion_sq = best_dy.astype(np.float32) ** 2 + best_dx.astype(np.float32) ** 2
    # A P-frame macroblock is skipped iff zero-MV SKIP triggered or both MV and coded residual are zero.
    skip = (zero_skip | ((motion_sq == 0.0) & (dct_skip != 0))).astype(np.uint8)
    motion_sq = np.where(skip == 0, motion_sq, np.float32(0.0))
    res_sum = np.where(skip == 0, res_sum, np.float32(0.0))
    return motion_sq, res_sum, skip


def _resolve_device_mode() -> str:
    raw = os.environ.get(_y._ENV_COND_SELECT_DEVICE, "auto").strip().lower()
    return raw if raw in _y._VALID_DEVICE_MODES else "auto"


def _select_gpu_execution(
    t_len: int,
    h_pad: int,
    w_pad: int,
    frames_thwc: Any,
) -> tuple[Any, int]:
    """Return ``(torch.device('cuda', idx), b_chunk)`` if GPU fits strict <=128 MiB cap, else ``(None, 0)``."""
    mode = _resolve_device_mode()
    if mode == "cpu":
        return None, 0
    torch = _y._try_import_torch()
    if torch is None:
        return None, 0
    try:
        if not torch.cuda.is_available():
            return None, 0
        dev = getattr(frames_thwc, "device", None)
        if dev is not None and getattr(dev, "type", None) == "cuda" and getattr(dev, "index", None) is not None:
            dev_idx = int(dev.index)
        else:
            dev_idx = int(torch.cuda.current_device())
        free_vram, _total_vram = torch.cuda.mem_get_info(dev_idx)
    except Exception:  # noqa: BLE001
        return None, 0

    free_vram_i = int(free_vram)
    if free_vram_i < _y._GPU_MIN_FREE_VRAM_BYTES:
        return None, 0
    frame_bytes = int(h_pad) * int(w_pad) * 4
    per_frame_working = _y._GPU_FRAME_BYTES_MULTIPLIER * frame_bytes
    vram_budget = min(_y._GPU_BUDGET_BASE_BYTES, int(free_vram_i * _y._GPU_FREE_VRAM_FRACTION))
    if per_frame_working > _y._GPU_PEAK_VRAM_CAP_BYTES or per_frame_working > vram_budget:
        return None, 0
    raw_chunk = vram_budget // max(1, per_frame_working)
    if raw_chunk < 1:
        return None, 0
    b_chunk = min(int(raw_chunk), max(1, int(t_len) - 1))
    return torch.device("cuda", dev_idx), b_chunk


def _diamond_refine_patch_torch(
    ref_full_pad_flat: Any,
    full_w_p: int,
    cur_blocks: Any,
    seed_dy: Any,
    seed_dx: Any,
    best_full_cost: Any,
    best_dy: Any,
    best_dx: Any,
    *,
    diamond: tuple[tuple[int, int], ...],
    base_y_f: Any,
    base_x_f: Any,
    scratch_budget_bytes: int = _y._DIAMOND_TILE_SCRATCH_BYTES,
    out_best_ref: Any = None,
) -> tuple[Any, Any, Any]:
    """Patch-gathered, equalized mb_h-tiled diamond refinement preserving strict-`<` order.

    When ``out_best_ref`` is provided (Small Diamond pass), the winning shifted 16x16 block is
    assembled directly from each tile's gathered patch in-place, eliminating the final full gather.
    """
    torch = _y._try_import_torch()
    assert torch is not None
    b_len = int(cur_blocks.shape[0])
    mb_h = int(cur_blocks.shape[1])
    mb_w = int(cur_blocks.shape[2])
    device = cur_blocks.device

    k_len = len(diamond)
    radius = max(max(abs(oy), abs(ox)) for oy, ox in diamond)
    patch_s = _y._MB_SIZE + 2 * radius
    patch_px = patch_s * patch_s

    gather_bytes_per_mb = 12 * patch_px
    stack_bytes_per_mb = 4 * patch_px + 4 * _y._MB_SIZE * _y._MB_SIZE * k_len
    row_bytes = max(1, b_len * mb_w * max(gather_bytes_per_mb, stack_bytes_per_mb))
    eff_budget = max(16 * 1024 * 1024, int(scratch_budget_bytes))
    max_tile = max(1, eff_budget // row_bytes)
    n_tiles = (mb_h + max_tile - 1) // max_tile
    mb_tile = (mb_h + n_tiles - 1) // n_tiles

    # If a degenerate 1-row wide strip still exceeds eff_budget, split diamond offsets into sub-batches.
    one_tile_patch_bytes = b_len * mb_tile * mb_w * 4 * patch_px
    one_cand_bytes = max(1, b_len * mb_tile * mb_w * 4 * _y._MB_SIZE * _y._MB_SIZE)
    k_step = max(1, min(k_len, max(1, (eff_budget - one_tile_patch_bytes) // one_cand_bytes)))

    p_range = torch.arange(patch_s, device=device, dtype=torch.int64)
    offs_patch_flat = (p_range[:, None] * full_w_p + p_range[None, :]).reshape(1, 1, 1, patch_px)
    oy_t = torch.tensor([o[0] for o in diamond], device=device, dtype=torch.int64)
    ox_t = torch.tensor([o[1] for o in diamond], device=device, dtype=torch.int64)

    for r0 in range(0, mb_h, mb_tile):
        r1 = min(mb_h, r0 + mb_tile)
        th = r1 - r0
        s_dy = seed_dy[:, r0:r1, :]
        s_dx = seed_dx[:, r0:r1, :]
        top_left = (base_y_f[:, r0:r1, :] + s_dy - radius) * full_w_p + (base_x_f + s_dx - radius)
        flat_idx = (top_left.unsqueeze(-1) + offs_patch_flat).reshape(b_len, th * mb_w * patch_px)
        del top_left
        patch = torch.gather(ref_full_pad_flat, 1, flat_idx).reshape(b_len, th, mb_w, patch_s, patch_s)
        del flat_idx

        cur_tile_u0 = cur_blocks[:, r0:r1, :].unsqueeze(0)
        for k0 in range(0, k_len, k_step):
            k1 = min(k_len, k0 + k_step)
            sub_k = k1 - k0
            sub_offs = diamond[k0:k1]
            cands = torch.stack(
                [
                    patch[..., radius + oy : radius + oy + _y._MB_SIZE, radius + ox : radius + ox + _y._MB_SIZE]
                    for oy, ox in sub_offs
                ],
                dim=0,
            )
            cands.sub_(cur_tile_u0).abs_()
            sad = cands.reshape(sub_k, b_len, th, mb_w, _y._MB_SIZE * _y._MB_SIZE).sum(dim=-1)
            del cands

            sub_oy = oy_t[k0:k1]
            sub_ox = ox_t[k0:k1]
            dy_c = s_dy.unsqueeze(0) + sub_oy.view(sub_k, 1, 1, 1)
            dx_c = s_dx.unsqueeze(0) + sub_ox.view(sub_k, 1, 1, 1)
            mv_bias = (dy_c * dy_c + dx_c * dx_c).to(dtype=torch.float32).mul_(1e-3)
            del dy_c, dx_c
            cost = sad.add_(mv_bias)
            del mv_bias
            tile_min_cost, tile_min_idx = cost.min(dim=0)
            del cost, sad

            cur_best = best_full_cost[:, r0:r1, :]
            better = tile_min_cost < cur_best
            best_full_cost[:, r0:r1, :] = torch.where(better, tile_min_cost, cur_best)
            best_dy[:, r0:r1, :] = torch.where(better, s_dy + sub_oy[tile_min_idx], best_dy[:, r0:r1, :])
            best_dx[:, r0:r1, :] = torch.where(better, s_dx + sub_ox[tile_min_idx], best_dx[:, r0:r1, :])
            del tile_min_cost, tile_min_idx, better

        if out_best_ref is not None:
            rel_y = best_dy[:, r0:r1, :] - s_dy
            rel_x = best_dx[:, r0:r1, :] - s_dx
            tile_ref = out_best_ref[:, r0:r1, :]
            tile_ref.copy_(patch[..., radius : radius + _y._MB_SIZE, radius : radius + _y._MB_SIZE])
            for oy, ox in diamond:
                if oy == 0 and ox == 0:
                    continue
                sel = (rel_y == oy) & (rel_x == ox)
                torch.where(
                    sel.unsqueeze(-1).unsqueeze(-1),
                    patch[..., radius + oy : radius + oy + _y._MB_SIZE, radius + ox : radius + ox + _y._MB_SIZE],
                    tile_ref,
                    out=tile_ref,
                )
            del rel_y, rel_x

        del patch, cur_tile_u0

    return best_full_cost, best_dy, best_dx


def _compute_inter_macroblock_signals_torch(
    cur_batch: Any,
    ref_batch: Any,
    *,
    skip_sad: float,
    intra_deadzone: float,
    dct_c: Any,
) -> tuple[Any, Any, Any]:
    """Batched PyTorch P-frame zero-MV SKIP + 71-point motion search + 8x8 DCT residual energy."""
    torch = _y._try_import_torch()
    assert torch is not None
    import torch.nn.functional as F  # noqa: PLC0415

    b_len, h, w = (int(cur_batch.shape[0]), int(cur_batch.shape[1]), int(cur_batch.shape[2]))
    mb_h = h // _y._MB_SIZE
    mb_w = w // _y._MB_SIZE
    device = cur_batch.device

    cur_blocks = cur_batch.reshape(b_len, mb_h, _y._MB_SIZE, mb_w, _y._MB_SIZE).permute(0, 1, 3, 2, 4)
    ref_blocks0 = ref_batch.reshape(b_len, mb_h, _y._MB_SIZE, mb_w, _y._MB_SIZE).permute(0, 1, 3, 2, 4)

    diff0 = cur_blocks - ref_blocks0
    diff0.abs_()
    sad0 = diff0.reshape(b_len, mb_h, mb_w, _y._MB_SIZE * _y._MB_SIZE).sum(dim=-1, dtype=torch.float64).to(
        dtype=torch.float32
    )
    del diff0, ref_blocks0
    mad0 = sad0 / float(_y._MB_PIXELS)
    zero_skip = mad0 <= float(skip_sad)

    if bool(zero_skip.all().item()):
        zeros_f = torch.zeros((b_len, mb_h, mb_w), dtype=torch.float32, device=device)
        ones_u8 = torch.ones((b_len, mb_h, mb_w), dtype=torch.uint8, device=device)
        return zeros_f, zeros_f.clone(), ones_u8

    # Stage 1: 2x avg_pool2d coarse 49-point search folded into 7 zero-copy unfold row batches.
    half_h = h // 2
    half_w = w // 2
    half_bs = _y._MB_SIZE // 2
    cur_half = F.avg_pool2d(cur_batch.unsqueeze(1), kernel_size=2, stride=2).squeeze(1)
    cur_half_blocks = cur_half.reshape(b_len, mb_h, half_bs, mb_w, half_bs).permute(0, 1, 3, 2, 4).contiguous()
    del cur_half
    ref_half = F.avg_pool2d(ref_batch.unsqueeze(1), kernel_size=2, stride=2).squeeze(1)

    pad_half = max(abs(o) for o in _COARSE_OFFSETS_HALF) + 2
    ref_half_pad = (
        F.pad(ref_half.unsqueeze(1), (pad_half, pad_half, pad_half, pad_half), mode="replicate")
        .squeeze(1)
        .contiguous()
    )
    del ref_half
    half_w_p = int(ref_half_pad.shape[2])

    best_cost = torch.full((b_len, mb_h, mb_w), 1e30, dtype=torch.float32, device=device)
    best_dy_h = torch.zeros((b_len, mb_h, mb_w), dtype=torch.int64, device=device)
    best_dx_h = torch.zeros((b_len, mb_h, mb_w), dtype=torch.int64, device=device)

    n_sx = len(_COARSE_OFFSETS_HALF)
    sx_min = _COARSE_OFFSETS_HALF[0]
    sx_max = _COARSE_OFFSETS_HALF[-1]
    sx_step = _COARSE_OFFSETS_HALF[1] - _COARSE_OFFSETS_HALF[0]
    coarse_t = torch.tensor(_COARSE_OFFSETS_HALF, device=device, dtype=torch.int64)
    coarse_mv_bias = torch.tensor(
        [[float(1e-3 * (sy * sy + sx * sx)) for sx in _COARSE_OFFSETS_HALF] for sy in _COARSE_OFFSETS_HALF],
        device=device,
        dtype=torch.float32,
    )

    for sy_i, sy in enumerate(_COARSE_OFFSETS_HALF):
        y0 = pad_half + sy
        y1 = y0 + half_h
        row_cands = (
            ref_half_pad[:, y0:y1, pad_half + sx_min : pad_half + sx_max + half_w]
            .unfold(2, half_w, sx_step)
            .unflatten(1, (mb_h, half_bs))
            .unflatten(4, (mb_w, half_bs))
            .permute(3, 0, 1, 4, 2, 5)
        )
        diff_row = row_cands - cur_half_blocks.unsqueeze(0)
        del row_cands
        diff_row.abs_()
        sad_row = diff_row.reshape(n_sx, b_len, mb_h, mb_w, half_bs * half_bs).sum(dim=-1)
        del diff_row
        cost_row = sad_row.add_(coarse_mv_bias[sy_i].view(n_sx, 1, 1, 1))
        row_min_cost, row_min_idx = cost_row.min(dim=0)
        del cost_row, sad_row
        better = row_min_cost < best_cost
        best_cost = torch.where(better, row_min_cost, best_cost)
        best_dy_h = torch.where(better, coarse_t[sy_i], best_dy_h)
        best_dx_h = torch.where(better, coarse_t[row_min_idx], best_dx_h)
        del row_min_cost, row_min_idx, better

    # Stage 2: Half-resolution 8-neighbor refinement in 1 10x10 patch gather + batched SAD pass.
    ref_half_pad_flat = ref_half_pad.reshape(b_len, -1)
    base_y_h = (torch.arange(mb_h, device=device, dtype=torch.int64) * half_bs + pad_half).view(1, mb_h, 1)
    base_x_h = (torch.arange(mb_w, device=device, dtype=torch.int64) * half_bs + pad_half).view(1, 1, mb_w)
    half_patch_s = half_bs + 2
    half_patch_px = half_patch_s * half_patch_s
    p_h = torch.arange(half_patch_s, device=device, dtype=torch.int64)
    offs_half_patch = (p_h[:, None] * half_w_p + p_h[None, :]).reshape(1, 1, 1, half_patch_px)

    base_dy_h = best_dy_h.clone()
    base_dx_h = best_dx_h.clone()
    top_left_h = (base_y_h + base_dy_h - 1) * half_w_p + (base_x_h + base_dx_h - 1)
    flat_idx_h = (top_left_h.unsqueeze(-1) + offs_half_patch).reshape(b_len, mb_h * mb_w * half_patch_px)
    del top_left_h
    patch10 = torch.gather(ref_half_pad_flat, 1, flat_idx_h).reshape(b_len, mb_h, mb_w, half_patch_s, half_patch_s)
    del flat_idx_h, ref_half_pad_flat, ref_half_pad

    n_href = len(_HALF_REFINE_NONZERO)
    cands_h = torch.stack(
        [patch10[..., 1 + oy : 1 + oy + half_bs, 1 + ox : 1 + ox + half_bs] for oy, ox in _HALF_REFINE_NONZERO],
        dim=0,
    )
    del patch10
    cands_h.sub_(cur_half_blocks.unsqueeze(0)).abs_()
    del cur_half_blocks
    sad_h = cands_h.reshape(n_href, b_len, mb_h, mb_w, half_bs * half_bs).sum(dim=-1)
    del cands_h

    oy_h_t = torch.tensor([o[0] for o in _HALF_REFINE_NONZERO], device=device, dtype=torch.int64)
    ox_h_t = torch.tensor([o[1] for o in _HALF_REFINE_NONZERO], device=device, dtype=torch.int64)
    dy_h_c = base_dy_h.unsqueeze(0) + oy_h_t.view(n_href, 1, 1, 1)
    dx_h_c = base_dx_h.unsqueeze(0) + ox_h_t.view(n_href, 1, 1, 1)
    mv_bias_h = (dy_h_c * dy_h_c + dx_h_c * dx_h_c).to(dtype=torch.float32).mul_(1e-3)
    del dy_h_c, dx_h_c
    cost_h = sad_h.add_(mv_bias_h)
    del mv_bias_h
    min_cost_h, min_idx_h = cost_h.min(dim=0)
    del cost_h, sad_h
    better_h = min_cost_h < best_cost
    best_dy_h = torch.where(better_h, base_dy_h + oy_h_t[min_idx_h], best_dy_h)
    best_dx_h = torch.where(better_h, base_dx_h + ox_h_t[min_idx_h], best_dx_h)
    del base_dy_h, base_dx_h, best_cost, min_cost_h, min_idx_h, better_h

    # Stage 3: Full-resolution 9+5 diamond refinement via bounded patch-gather tiles.
    pad_full = (pad_half + 1) * 2 + 4
    ref_full_pad = (
        F.pad(ref_batch.unsqueeze(1), (pad_full, pad_full, pad_full, pad_full), mode="replicate")
        .squeeze(1)
        .contiguous()
    )
    full_w_p = int(ref_full_pad.shape[2])
    ref_full_pad_flat = ref_full_pad.reshape(b_len, -1)
    del ref_full_pad

    base_y_f = (torch.arange(mb_h, device=device, dtype=torch.int64) * _y._MB_SIZE + pad_full).view(1, mb_h, 1)
    base_x_f = (torch.arange(mb_w, device=device, dtype=torch.int64) * _y._MB_SIZE + pad_full).view(1, 1, mb_w)

    best_dy = best_dy_h * 2
    best_dx = best_dx_h * 2
    del best_dy_h, best_dx_h
    best_full_cost = torch.full((b_len, mb_h, mb_w), 1e30, dtype=torch.float32, device=device)

    # Stage 3a: Large diamond (radius 2, 20x20 patch tiles).
    seed_dy = best_dy.clone()
    seed_dx = best_dx.clone()
    best_full_cost, best_dy, best_dx = _diamond_refine_patch_torch(
        ref_full_pad_flat,
        full_w_p,
        cur_blocks,
        seed_dy,
        seed_dx,
        best_full_cost,
        best_dy,
        best_dx,
        diamond=_DIAMOND_LARGE,
        base_y_f=base_y_f,
        base_x_f=base_x_f,
    )
    del seed_dy, seed_dx

    # Stage 3b: Small diamond (radius 1, 18x18 patch tiles) + direct in-tile best_ref assembly (no final gather!).
    best_ref = torch.empty((b_len, mb_h, mb_w, _y._MB_SIZE, _y._MB_SIZE), dtype=torch.float32, device=device)
    best_ref_bytes = b_len * mb_h * mb_w * _y._MB_SIZE * _y._MB_SIZE * 4
    seed_dy = best_dy.clone()
    seed_dx = best_dx.clone()
    best_full_cost, best_dy, best_dx = _diamond_refine_patch_torch(
        ref_full_pad_flat,
        full_w_p,
        cur_blocks,
        seed_dy,
        seed_dx,
        best_full_cost,
        best_dy,
        best_dx,
        diamond=_DIAMOND_SMALL,
        base_y_f=base_y_f,
        base_x_f=base_x_f,
        scratch_budget_bytes=max(16 * 1024 * 1024, _y._DIAMOND_TILE_SCRATCH_BYTES - best_ref_bytes),
        out_best_ref=best_ref,
    )
    del seed_dy, seed_dx, ref_full_pad_flat, base_y_f, base_x_f

    zero_i = torch.zeros((), dtype=torch.int64, device=device)
    zero_f = dct_c.new_zeros(())
    zero_mask = (sad0 <= best_full_cost) | zero_skip
    best_dy = torch.where(zero_mask, zero_i, best_dy)
    best_dx = torch.where(zero_mask, zero_i, best_dx)
    ref_blocks0 = ref_batch.reshape(b_len, mb_h, _y._MB_SIZE, mb_w, _y._MB_SIZE).permute(0, 1, 3, 2, 4)
    torch.where(zero_mask.unsqueeze(-1).unsqueeze(-1), ref_blocks0, best_ref, out=best_ref)
    del best_full_cost, zero_mask, ref_blocks0

    # In-place (-best_ref) + cur_blocks is bit-identical to cur_blocks - best_ref and saves 1 full chunk.
    best_ref.neg_().add_(cur_blocks)
    res_sum, dct_skip = _y._dct_deadzone_energy_torch(best_ref, intra_deadzone, dct_c)
    del best_ref

    motion_sq = best_dy.to(dtype=torch.float32).pow(2) + best_dx.to(dtype=torch.float32).pow(2)
    skip = (zero_skip | ((motion_sq == 0.0) & (dct_skip != 0))).to(dtype=torch.uint8)
    motion_sq = torch.where(skip == 0, motion_sq, zero_f)
    res_sum = torch.where(skip == 0, res_sum, zero_f)
    return motion_sq, res_sum, skip


def _compute_signals_torch(
    frames_thwc: Any,
    *,
    scale_mode: str,
    h_tok: int,
    w_tok: int,
    is_video: bool,
    config: ConditionSelectConfig,
    device: Any,
    b_chunk: int,
    include_ycbcra_frame0: bool = False,
) -> tuple[Any, Any, Any] | None:
    """Chunked streaming PyTorch signal estimator with OOM auto-halve/CPU fallback and empty_cache."""
    torch = _y._try_import_torch()
    assert torch is not None
    np = _y._import_numpy()

    t_len = int(frames_thwc.shape[0])
    orig_h = int(frames_thwc.shape[1])
    orig_w = int(frames_thwc.shape[2])
    h_pad, w_pad, _, _ = _y._compute_padded_hw(orig_h, orig_w, h_tok, w_tok)
    mb_h = h_pad // _y._MB_SIZE
    mb_w = w_pad // _y._MB_SIZE

    motion_sq_cpu = np.zeros((t_len, mb_h, mb_w), dtype=np.float32)
    res_sum_cpu = np.zeros((t_len, mb_h, mb_w), dtype=np.float32)
    skip_cpu = np.zeros((t_len, mb_h, mb_w), dtype=np.uint8)

    cuda_used = getattr(device, "type", "cpu") == "cuda"
    dct_c: Any = None
    prev_luma_pad: Any = None
    r0: Any = None
    s0: Any = None
    all_luma: Any = None
    cur_batch: Any = None
    ref_batch: Any = None
    mt: Any = None
    rt: Any = None
    st: Any = None
    next_prev: Any = None

    try:
        with torch.inference_mode():
            dct_c = torch.from_numpy(_y._dct8_matrix()).to(device=device, dtype=torch.float32)
            intra_dz = float(config.video_intra_deadzone if is_video else config.image_deadzone)
            if include_ycbcra_frame0 and int(frames_thwc.shape[-1]) in (3, 4):
                prev_luma_pad, r0, s0 = _y._compute_intra_ycbcra_macroblock_signals_torch(
                    frames_thwc,
                    0,
                    scale_mode,
                    h_tok,
                    w_tok,
                    intra_dz,
                    dct_c,
                    device,
                )
            else:
                prev_luma_pad = _y._frame_to_padded_luma_torch(frames_thwc, 0, scale_mode, h_tok, w_tok, device)
                r0, s0 = _y._compute_intra_macroblock_signals_torch(prev_luma_pad, intra_dz, dct_c)
            res_sum_cpu[0] = r0.to("cpu").numpy()
            skip_cpu[0] = s0.to("cpu").numpy()
            r0 = s0 = None

            if is_video and t_len > 1:
                pos = 1
                cur_b_limit = max(1, int(b_chunk))
                skip_sad_val = float(config.skip_sad)
                video_dz_val = float(config.video_intra_deadzone)
                while pos < t_len:
                    cur_b = min(cur_b_limit, t_len - pos)
                    all_luma = cur_batch = ref_batch = mt = rt = st = next_prev = None
                    oom_hit = False
                    try:
                        cur_batch = _y._frames_slice_to_padded_luma_torch(
                            frames_thwc,
                            pos,
                            pos + cur_b,
                            scale_mode,
                            h_tok,
                            w_tok,
                            h_pad,
                            w_pad,
                            device,
                        )
                        if cur_b == 1:
                            ref_batch = prev_luma_pad.unsqueeze(0)
                        else:
                            # Share one [cur_b + 1, H, W] buffer across cur_batch & ref_batch views,
                            # releasing the standalone cur_batch copy before inter search.
                            all_luma = torch.cat([prev_luma_pad.unsqueeze(0), cur_batch], dim=0)
                            cur_batch = all_luma[1:]
                            ref_batch = all_luma[:-1]
                        mt, rt, st = _compute_inter_macroblock_signals_torch(
                            cur_batch,
                            ref_batch,
                            skip_sad=skip_sad_val,
                            intra_deadzone=video_dz_val,
                            dct_c=dct_c,
                        )
                        motion_sq_cpu[pos : pos + cur_b] = mt.to("cpu").numpy()
                        res_sum_cpu[pos : pos + cur_b] = rt.to("cpu").numpy()
                        skip_cpu[pos : pos + cur_b] = st.to("cpu").numpy()
                        next_prev = cur_batch[-1].clone()
                        all_luma = cur_batch = ref_batch = mt = rt = st = None
                        prev_luma_pad = next_prev
                        next_prev = None
                        pos += cur_b
                    except RuntimeError as exc:
                        if not _y._is_cuda_oom_error(exc):
                            raise
                        oom_hit = True
                    if oom_hit:
                        all_luma = cur_batch = ref_batch = mt = rt = st = next_prev = None
                        if cuda_used:
                            torch.cuda.empty_cache()
                        if cur_b_limit > 1:
                            cur_b_limit = max(1, cur_b_limit // 2)
                            continue
                        return None
    except RuntimeError as exc:
        if _y._is_cuda_oom_error(exc):
            return None
        raise
    finally:
        dct_c = prev_luma_pad = r0 = s0 = all_luma = cur_batch = ref_batch = mt = rt = st = next_prev = None
        _y._release_cuda_cache_if_needed(cuda_used)

    return motion_sq_cpu, res_sum_cpu, skip_cpu


def _build_frame_groups(
    num_frames: int,
    t_tok: int,
    temporal_grid: tuple[int, int | None] | None,
) -> list[list[int]]:
    """Map pixel frame indices ``0..num_frames-1`` into ``t_tok`` temporal token groups."""
    if t_tok <= 0 or num_frames <= 0:
        raise ValueError(f"num_frames ({num_frames}) and t_tok ({t_tok}) must be positive")
    if temporal_grid is not None:
        stride, clip_len = temporal_grid
        if isinstance(stride, bool) or not isinstance(stride, int) or stride <= 0:
            raise ValueError(f"temporal_grid stride must be positive int, got {stride!r}")
        if clip_len is not None and (isinstance(clip_len, bool) or not isinstance(clip_len, int) or clip_len <= 0):
            raise ValueError(f"temporal_grid clip_len must be positive int or None, got {clip_len!r}")
        groups: list[list[int]] = []
        pos = 0
        while pos < num_frames:
            clip_end = min(num_frames, pos + clip_len) if clip_len is not None else num_frames
            groups.append([pos])
            cur = pos + 1
            while cur < clip_end:
                nxt = min(clip_end, cur + stride)
                groups.append(list(range(cur, nxt)))
                cur = nxt
            pos = clip_end
        if len(groups) == t_tok:
            return groups
        # When VAE clip padding/token-drop yields a different latent temporal count
        # (e.g. 17f->2, 25f->7, 49f->12), fall through to deterministic proportional mapping.

    if t_tok == 1:
        return [list(range(num_frames))]
    if num_frames == t_tok:
        return [[t] for t in range(num_frames)]
    if num_frames == 1 + 4 * (t_tok - 1):
        out = [[0]]
        for k in range(t_tok - 1):
            start = 1 + 4 * k
            out.append(list(range(start, start + 4)))
        return out
    # General proportional partitioning ensuring every group is non-empty.
    if num_frames < t_tok:
        return [[min(num_frames - 1, (i * num_frames) // t_tok)] for i in range(t_tok)]
    out_gen: list[list[int]] = []
    for i in range(t_tok):
        s = (i * num_frames) // t_tok
        e = ((i + 1) * num_frames) // t_tok
        out_gen.append(list(range(s, max(s + 1, e))))
    return out_gen

