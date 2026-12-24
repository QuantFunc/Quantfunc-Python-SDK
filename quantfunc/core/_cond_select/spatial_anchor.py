"""L1 0::4 spatial anchor lattice, 0::8 video keyframes, pixel-aware small-ref exemption & multi-ref quota."""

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


from . import motion_mb as _mb
from . import ycbcra_dct as _y


def _aggregate_macroblocks_to_tokens(
    motion_sq: Any,
    res_sum: Any,
    skip: Any,
    *,
    orig_grid: tuple[int, int, int],
    frame_groups: Sequence[Sequence[int]],
) -> tuple[Any, Any]:
    """Aggregate ``[T, mb_h, mb_w]`` macroblock signals into ``[T_tok, H_tok, W_tok]`` token ``(M, R)``."""
    np = _y._import_numpy()
    t_tok, h_tok, w_tok = orig_grid
    _, mb_h, mb_w = motion_sq.shape

    coded = (skip == 0).astype(np.float32)
    m_coded = motion_sq * coded
    r_coded = res_sum * coded

    # Spatial reduction: fast vectorized path for exact 2x2 or 1x1 macroblock-per-token grids.
    if mb_h == 2 * h_tok and mb_w == 2 * w_tok:
        m_sp = m_coded.reshape(motion_sq.shape[0], h_tok, 2, w_tok, 2).max(axis=(2, 4))
        r_sp = r_coded.reshape(res_sum.shape[0], h_tok, 2, w_tok, 2).sum(axis=(2, 4)) / np.float32(
            4.0 * _y._MB_PIXELS
        )
    elif mb_h == h_tok and mb_w == w_tok:
        m_sp = m_coded
        r_sp = r_coded / np.float32(_y._MB_PIXELS)
    else:
        t_len = int(motion_sq.shape[0])
        m_sp = np.zeros((t_len, h_tok, w_tok), dtype=np.float32)
        r_sp = np.zeros((t_len, h_tok, w_tok), dtype=np.float32)
        for ty in range(h_tok):
            y0 = (ty * mb_h) // h_tok
            y1 = max(y0 + 1, ((ty + 1) * mb_h) // h_tok)
            for tx in range(w_tok):
                x0 = (tx * mb_w) // w_tok
                x1 = max(x0 + 1, ((tx + 1) * mb_w) // w_tok)
                area_px = float((y1 - y0) * (x1 - x0)) * _y._MB_PIXELS
                m_sp[:, ty, tx] = m_coded[:, y0:y1, x0:x1].max(axis=(1, 2))
                r_sp[:, ty, tx] = r_coded[:, y0:y1, x0:x1].sum(axis=(1, 2)) / np.float32(area_px)

    tok_m = np.zeros((t_tok, h_tok, w_tok), dtype=np.float32)
    tok_r = np.zeros((t_tok, h_tok, w_tok), dtype=np.float32)
    for g_idx, f_idxs in enumerate(frame_groups):
        idx_arr = list(f_idxs)
        tok_m[g_idx] = np.sqrt(np.maximum(0.0, m_sp[idx_arr].max(axis=0)))
        tok_r[g_idx] = r_sp[idx_arr].max(axis=0)
    return tok_m, tok_r


def _percentile_ranks(values_1d: Any) -> Any:
    """Compute deterministic mid-rank percentiles in ``[0.0, 1.0]`` for a 1D float array."""
    np = _y._import_numpy()
    n = int(values_1d.shape[0])
    if n <= 1:
        return np.ones((n,), dtype=np.float64) if n == 1 else np.zeros((0,), dtype=np.float64)
    if float(values_1d.max()) == float(values_1d.min()):
        return np.zeros((n,), dtype=np.float64)
    order = np.argsort(values_1d, kind="mergesort")
    sorted_v = values_1d[order]
    ranks = np.empty((n,), dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_v[j] == sorted_v[i]:
            j += 1
        avg_rank = 0.5 * float(i + j - 1)
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks / float(n - 1)


SMALL_REF_EXEMPT_TOKENS: int = 64
SMALL_REF_EXEMPT_MAX_PIXELS: int = 256 * 256
MULTI_REF_MIN_KEEP_RATIO: float = 0.35
AUTO_BIND_MIN_DROP_FRAC: float = 0.10
SPATIAL_ANCHOR_STRIDE: int = 4
VIDEO_ANCHOR_TEMPORAL_STRIDE: int = 8


def build_spatial_anchor_mask(t_tok: int, h_tok: int, w_tok: int) -> Any:
    """Build origin-aligned ``0::4`` spatial anchor mask (keyframe-only ``0::8`` on video ``t_tok > 1``).

    Guarantees ``ceil(H/4) * ceil(W/4) / (H*W) >= 6.25%`` coverage for every ``H, W >= 1``
    (e.g. ``5x5`` -> 16.0%, ``6x6`` -> 11.1%) while leaving intermediate static video frames free to prune.
    """
    np = _y._import_numpy()
    mask = np.zeros((int(t_tok), int(h_tok), int(w_tok)), dtype=bool)
    if t_tok <= 0 or h_tok <= 0 or w_tok <= 0:
        return mask
    if t_tok == 1:
        mask[0, 0::SPATIAL_ANCHOR_STRIDE, 0::SPATIAL_ANCHOR_STRIDE] = True
    else:
        mask[0::VIDEO_ANCHOR_TEMPORAL_STRIDE, 0::SPATIAL_ANCHOR_STRIDE, 0::SPATIAL_ANCHOR_STRIDE] = True
    return mask


def is_small_ref_exempt(
    orig_tokens: int,
    *,
    t_tok: int = 1,
    px_h: int | None = None,
    px_w: int | None = None,
) -> bool:
    """Pixel-aware small-reference exemption (never exempts 512x512 refs on 16x/32x VAEs)."""
    if int(orig_tokens) <= SMALL_REF_EXEMPT_TOKENS:
        return True
    if int(t_tok) == 1 and px_h is not None and px_w is not None:
        return int(px_h) * int(px_w) <= SMALL_REF_EXEMPT_MAX_PIXELS
    return False


def apply_multi_ref_fair_quota(
    entries: Sequence[CondKeepEntry],
    score_arrays: Sequence[Any] | None = None,
    *,
    min_keep_ratio: float = MULTI_REF_MIN_KEEP_RATIO,
) -> list[CondKeepEntry]:
    """Enforce per-reference survival floor ``ceil(0.35 * orig_tokens_r)`` when ``len(entries) >= 2``."""
    out = list(entries)
    if len(out) < 2:
        return out
    np = _y._import_numpy()
    result: list[CondKeepEntry] = []
    for idx, ent in enumerate(out):
        n = ent.orig_tokens
        quota = min(n, int(math.ceil(float(min_keep_ratio) * n)))
        if ent.kept_tokens >= quota:
            result.append(ent)
            continue
        km = np.asarray(ent.keep_mask, dtype=bool).copy()
        if score_arrays is not None and idx < len(score_arrays) and score_arrays[idx] is not None:
            sc = np.asarray(score_arrays[idx], dtype=np.float64).reshape(-1)
            order = np.lexsort((np.arange(n, dtype=np.int64), -sc))
        else:
            order = np.arange(n, dtype=np.int64)
        kept = int(km.sum())
        for pos in order:
            if not km[pos]:
                km[pos] = True
                kept += 1
                if kept >= quota:
                    break
        new_mask = tuple(bool(v) for v in km.tolist())
        new_vlm = ent.vlm_keep_mask
        if new_vlm is not None and len(new_vlm) == len(new_mask):
            new_vlm = tuple(bool(a or b) for a, b in zip(new_vlm, new_mask, strict=True))
        result.append(
            CondKeepEntry(
                cond_index=ent.cond_index,
                orig_grid=ent.orig_grid,
                keep_mask=new_mask,
                vlm_keep_mask=new_vlm,
            )
        )
    return result


def _select_keep_mask_1d(
    m_flat: Any,
    r_flat: Any,
    *,
    tau_m: float,
    tau_r: float,
    config: ConditionSelectConfig,
    orig_grid: tuple[int, int, int] | None = None,
) -> Any:
    """Apply threshold / priority / hybrid token selection with origin-aligned ``0::4`` anchors."""
    np = _y._import_numpy()
    n = int(r_flat.shape[0])
    min_keep = min(n, int(config.min_keep_tokens))
    idx = np.arange(n, dtype=np.int64)

    anchor_flat: Any | None = None
    if orig_grid is not None:
        anchor_flat = build_spatial_anchor_mask(*orig_grid).reshape(-1)
        if int(anchor_flat.shape[0]) != n:
            anchor_flat = None

    keep_thresh = (m_flat >= float(tau_m)) | (r_flat > float(tau_r))
    if anchor_flat is not None:
        keep_thresh = keep_thresh | anchor_flat
    if int(keep_thresh.sum()) < min_keep:
        # Deterministic top-up by (-R, -M, index).
        thresh_order = np.lexsort((idx, -m_flat.astype(np.float64), -r_flat.astype(np.float64)))
        keep_thresh = keep_thresh.copy()
        for pos in thresh_order:
            if not keep_thresh[pos]:
                keep_thresh[pos] = True
                if int(keep_thresh.sum()) >= min_keep:
                    break

    if config.mode == "threshold":
        return keep_thresh

    # Priority score E_i = rank(R_i) * (1 + lambda * rank(M_i)), with pure-motion tie-break.
    r_bar = _percentile_ranks(r_flat.astype(np.float64))
    m_bar = _percentile_ranks(m_flat.astype(np.float64))
    score = r_bar * (1.0 + float(config.priority_lambda) * m_bar) + 1e-6 * m_bar

    eff_drop = config.effective_drop_ratio
    if eff_drop is None:
        eff_drop = _y._DEFAULT_PRIORITY_DROP_RATIO
    target_k = max(min_keep, min(n, int(round((1.0 - eff_drop) * n))))

    # Deterministic tie-break: (-E, -R, -M, index).
    # Pre-select origin-aligned 0::4 anchors first so priority keeps exact target_k when target_k >= anchor_count
    # while guaranteeing >= 6.25% anchor coverage for every H, W >= 1.
    order = np.lexsort((idx, -m_flat.astype(np.float64), -r_flat.astype(np.float64), -score))
    keep_prio = np.zeros((n,), dtype=bool)
    if anchor_flat is not None:
        keep_prio |= anchor_flat
        kept_cnt = int(keep_prio.sum())
        if kept_cnt < target_k:
            for pos in order:
                if not keep_prio[pos]:
                    keep_prio[pos] = True
                    kept_cnt += 1
                    if kept_cnt >= target_k:
                        break
    else:
        keep_prio[order[:target_k]] = True

    if config.mode == "priority":
        return keep_prio

    # Hybrid ("max" drop): prefer whichever branch keeps fewer tokens (both satisfy >= min_keep & anchors).
    if int(keep_thresh.sum()) <= int(keep_prio.sum()):
        return keep_thresh
    return keep_prio


def _validate_orig_grid(orig_grid: Any) -> tuple[int, int, int]:
    if not isinstance(orig_grid, tuple | list) or len(orig_grid) != 3:
        raise ValueError(f"orig_grid must be (T_tok, H_tok, W_tok), got {orig_grid!r}")
    t_tok, h_tok, w_tok = (int(orig_grid[0]), int(orig_grid[1]), int(orig_grid[2]))
    if t_tok <= 0 or h_tok <= 0 or w_tok <= 0:
        raise ValueError(f"orig_grid entries must be positive, got {orig_grid!r}")
    if t_tok * h_tok * w_tok > MAX_COND_KEEP_TOKENS:
        raise ValueError(
            f"orig_grid token count ({t_tok * h_tok * w_tok}) exceeds MAX_COND_KEEP_TOKENS"
        )
    return t_tok, h_tok, w_tok


class NativeMacroblockProvider:
    """Clean-room 16x16 macroblock + 8x8 DCT + coarse-to-fine motion condition mask provider.

    Supports bounded (<=128 MiB) PyTorch GPU batch execution, multi-threaded optimized CPU fallback,
    unified <=32 MiB bounded content-digest LRU caching, and zero-overhead bypass when disabled.
    """

    name: str = "native_mb"
    algo_version: int = NATIVE_MB_ALGO_VERSION

    def _compute_signals(
        self,
        luma_padded: Any,
        *,
        is_video: bool,
        config: ConditionSelectConfig,
        skip_frame0_intra: bool = False,
    ) -> tuple[Any, Any, Any]:
        np = _y._import_numpy()
        t_len, h_pad, w_pad = luma_padded.shape
        mb_h = h_pad // _y._MB_SIZE
        mb_w = w_pad // _y._MB_SIZE

        motion_sq = np.zeros((t_len, mb_h, mb_w), dtype=np.float32)
        res_sum = np.zeros((t_len, mb_h, mb_w), dtype=np.float32)
        skip = np.zeros((t_len, mb_h, mb_w), dtype=np.uint8)

        if not skip_frame0_intra:
            intra_dz = float(config.video_intra_deadzone if is_video else config.image_deadzone)
            r0, s0 = _y._compute_intra_macroblock_signals(luma_padded[0], intra_dz)
            res_sum[0] = r0
            skip[0] = s0

        if is_video and t_len > 1:
            skip_sad_val = float(config.skip_sad)
            video_dz_val = float(config.video_intra_deadzone)
            workers = min(_y._CPU_MAX_WORKERS, os.cpu_count() or 1, t_len - 1)
            if workers <= 1:
                for t in range(1, t_len):
                    mt, rt, st = _mb._compute_inter_macroblock_signals(
                        luma_padded[t],
                        luma_padded[t - 1],
                        skip_sad=skip_sad_val,
                        intra_deadzone=video_dz_val,
                    )
                    motion_sq[t] = mt
                    res_sum[t] = rt
                    skip[t] = st
            else:

                def _run_inter(t_idx: int) -> tuple[int, Any, Any, Any]:
                    mt, rt, st = _mb._compute_inter_macroblock_signals(
                        luma_padded[t_idx],
                        luma_padded[t_idx - 1],
                        skip_sad=skip_sad_val,
                        intra_deadzone=video_dz_val,
                    )
                    return t_idx, mt, rt, st

                with ThreadPoolExecutor(max_workers=workers) as pool:
                    for t_idx, mt, rt, st in pool.map(_run_inter, range(1, t_len)):
                        motion_sq[t_idx] = mt
                        res_sum[t_idx] = rt
                        skip[t_idx] = st
        return motion_sq, res_sum, skip

    def _compute_token_scores_np(
        self,
        pixels: Any,
        *,
        orig_grid: tuple[int, int, int],
        config: ConditionSelectConfig,
        is_video: bool,
        temporal_grid: tuple[int, int | None] | None,
    ) -> tuple[Any, Any, int, int]:
        t_tok, h_tok, w_tok = orig_grid
        is_tensor = _y._is_torch_tensor(pixels)
        if is_tensor:
            frames_thwc, orig_h, orig_w = _y._normalize_tensor_thwc(pixels, is_video=is_video)
        else:
            frames_thwc, orig_h, orig_w = _y._normalize_np_thwc(pixels, is_video=is_video)

        t_len = int(frames_thwc.shape[0])
        h_pad, w_pad, _, _ = _y._compute_padded_hw(orig_h, orig_w, h_tok, w_tok)
        gpu_device, b_chunk = _mb._select_gpu_execution(t_len, h_pad, w_pad, frames_thwc)
        backend_tag = "cuda" if gpu_device is not None else "cpu"

        norm_tgrid = tuple(temporal_grid) if isinstance(temporal_grid, list | tuple) else temporal_grid
        intra_dz = float(config.video_intra_deadzone if is_video else config.image_deadzone)
        video_dz = float(config.video_intra_deadzone) if is_video else 0.0
        skip_sad_val = float(config.skip_sad) if is_video else 0.0
        digest = _y._compute_pixels_content_digest(frames_thwc)

        cache_key = (
            NATIVE_MB_ALGO_VERSION,
            digest,
            (t_tok, h_tok, w_tok),
            bool(is_video),
            norm_tgrid,
            intra_dz,
            video_dz,
            skip_sad_val,
            backend_tag,
            id(_y._compute_intra_macroblock_signals),
            id(_mb._compute_inter_macroblock_signals),
        )
        with _y._NATIVE_MB_CACHE_LOCK:
            cached = _y._NATIVE_MB_SCORE_CACHE.get(cache_key)
            if cached is not None:
                _y._NATIVE_MB_SCORE_CACHE.move_to_end(cache_key)
                c_m, c_r, c_h, c_w = cached
                return c_m.copy(), c_r.copy(), c_h, c_w

        scale_mode = _y._scan_scale_mode_torch(frames_thwc) if is_tensor else _y._scan_scale_mode_np(frames_thwc)

        has_ycbcra = int(frames_thwc.shape[-1]) in (3, 4)
        signals: tuple[Any, Any, Any] | None = None
        used_gpu = False
        if gpu_device is not None:
            signals = _mb._compute_signals_torch(
                frames_thwc,
                scale_mode=scale_mode,
                h_tok=h_tok,
                w_tok=w_tok,
                is_video=is_video,
                config=config,
                device=gpu_device,
                b_chunk=b_chunk,
                include_ycbcra_frame0=has_ycbcra,
            )
            used_gpu = signals is not None

        if signals is None:
            luma_pad = _y._frames_to_padded_luma_cpu(
                frames_thwc,
                scale_mode=scale_mode,
                h_tok=h_tok,
                w_tok=w_tok,
            )
            signals = self._compute_signals(
                luma_pad,
                is_video=is_video,
                config=config,
                skip_frame0_intra=has_ycbcra,
            )

        motion_sq, res_sum, skip = signals
        # On CPU, compute neutral-gray YCbCrA intra residual ONCE in-place (GPU path already computed it on GPU).
        if has_ycbcra and not used_gpu:
            r0_ycbcra, s0_ycbcra = _y._compute_intra_ycbcra_macroblock_signals(
                frames_thwc[0],
                scale_mode=scale_mode,
                h_tok=h_tok,
                w_tok=w_tok,
                deadzone=intra_dz,
            )
            res_sum[0] = r0_ycbcra
            skip[0] = s0_ycbcra
        groups = _mb._build_frame_groups(t_len, t_tok, norm_tgrid)
        tok_m, tok_r = _aggregate_macroblocks_to_tokens(
            motion_sq,
            res_sum,
            skip,
            orig_grid=(t_tok, h_tok, w_tok),
            frame_groups=groups,
        )

        with _y._NATIVE_MB_CACHE_LOCK:
            _y._NATIVE_MB_SCORE_CACHE[cache_key] = (tok_m.copy(), tok_r.copy(), orig_h, orig_w)
            _y._NATIVE_MB_SCORE_CACHE.move_to_end(cache_key)
            while len(_y._NATIVE_MB_SCORE_CACHE) > _y._LRU_MAX_ENTRIES:
                _y._NATIVE_MB_SCORE_CACHE.popitem(last=False)

        return tok_m.copy(), tok_r.copy(), orig_h, orig_w

    def compute_token_scores(
        self,
        pixels: Any,
        orig_grid: tuple[int, int, int],
        *,
        config: ConditionSelectConfig | None = None,
        is_video: bool | None = None,
        temporal_grid: tuple[int, int | None] | None = None,
    ) -> tuple[Any, Any, tuple[int, int]]:
        """Return cloned ``(motion_mag, res_energy, (orig_h, orig_w))`` token scores for ``orig_grid``."""
        t_tok, h_tok, w_tok = _validate_orig_grid(orig_grid)
        eff_cfg = config if config is not None else ConditionSelectConfig(enabled=True)
        if not eff_cfg.enabled:
            torch = _y._try_import_torch()
            if torch is not None:
                return (
                    torch.zeros((t_tok, h_tok, w_tok), dtype=torch.float32),
                    torch.zeros((t_tok, h_tok, w_tok), dtype=torch.float32),
                    (0, 0),
                )
            np = _y._import_numpy()
            return (
                np.zeros((t_tok, h_tok, w_tok), dtype=np.float32),
                np.zeros((t_tok, h_tok, w_tok), dtype=np.float32),
                (0, 0),
            )
        eff_is_video = (t_tok > 1) if is_video is None else bool(is_video)
        tok_m, tok_r, orig_h, orig_w = self._compute_token_scores_np(
            pixels,
            orig_grid=(t_tok, h_tok, w_tok),
            config=eff_cfg,
            is_video=eff_is_video,
            temporal_grid=temporal_grid,
        )
        torch = _y._try_import_torch()
        if torch is not None:
            return torch.from_numpy(tok_m).clone(), torch.from_numpy(tok_r).clone(), (orig_h, orig_w)
        return tok_m.copy(), tok_r.copy(), (orig_h, orig_w)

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
        """Compute a ``CondKeepEntry`` from pixel image or video frames."""
        t_tok, h_tok, w_tok = _validate_orig_grid(orig_grid)
        if not config.enabled:
            full_keep = (True,) * (t_tok * h_tok * w_tok)
            return CondKeepEntry(
                cond_index=cond_index,
                orig_grid=(t_tok, h_tok, w_tok),
                keep_mask=full_keep,
                vlm_keep_mask=full_keep if config.select_vlm_vision else None,
            )

        tok_m, tok_r, orig_h, orig_w = self._compute_token_scores_np(
            pixels,
            orig_grid=(t_tok, h_tok, w_tok),
            config=config,
            is_video=is_video,
            temporal_grid=temporal_grid,
        )

        if is_video:
            tau_m, tau_r = rescale_thresholds(
                orig_h, orig_w, config.tau_m, config.tau_r, residual_short_side=None
            )
        else:
            tau_m, tau_r = rescale_thresholds(
                orig_h,
                orig_w,
                config.tau_m,
                config.image_tau_r,
                residual_short_side=_y._IMAGE_RESIDUAL_SHORT_SIDE,
            )

        m_flat = tok_m.reshape(-1)
        r_flat = tok_r.reshape(-1)
        keep_1d = _select_keep_mask_1d(
            m_flat,
            r_flat,
            tau_m=tau_m,
            tau_r=tau_r,
            config=config,
            orig_grid=(t_tok, h_tok, w_tok),
        )
        keep_tuple = tuple(bool(v) for v in keep_1d.tolist())

        vlm_keep_tuple: tuple[bool, ...] | None = None
        if config.select_vlm_vision:
            if not is_video:
                vlm_tau_r = float(config.vlm_image_tau_scale) * tau_r
                vlm_loose = (m_flat >= float(tau_m)) | (r_flat > vlm_tau_r)
                vlm_or = keep_1d | vlm_loose
                vlm_keep_tuple = tuple(bool(v) for v in vlm_or.tolist())
            else:
                vlm_keep_tuple = keep_tuple

        ent = CondKeepEntry(
            cond_index=cond_index,
            orig_grid=(t_tok, h_tok, w_tok),
            keep_mask=keep_tuple,
            vlm_keep_mask=vlm_keep_tuple,
        )
        # Preserve token priority scores & pixel dims for score-ranked multi-ref fair quota and small-ref exemption
        np_mod = _y._import_numpy()
        r_bar = _percentile_ranks(r_flat.astype(np_mod.float64))
        m_bar = _percentile_ranks(m_flat.astype(np_mod.float64))
        score_1d = r_bar * (1.0 + float(config.priority_lambda) * m_bar) + 1e-6 * m_bar
        object.__setattr__(ent, "_token_scores", score_1d)
        object.__setattr__(ent, "_orig_hw", (int(orig_h), int(orig_w)))
        return ent

    def compute_plan(
        self,
        items: Sequence[Mapping[str, Any]],
        *,
        config: ConditionSelectConfig,
    ) -> ConditionKeepPlan:
        """Compute a ``ConditionKeepPlan`` over a sequence of condition descriptors."""
        return compute_condition_masks_parallel(items, config=config, provider=self)


class CustomMaskProvider:
    """Provider consuming caller-supplied boolean masks, RFC 4648 base64 bitsets, or float priority maps."""

    name: str = "custom_mask"

    def _resolve_raw_mask(
        self,
        pixels_or_mask: Any,
        *,
        cond_index: int,
        config: ConditionSelectConfig,
    ) -> Any:
        if pixels_or_mask is not None:
            return pixels_or_mask
        cm = config.custom_masks
        if cm is None:
            raise ValueError(
                f"CustomMaskProvider requires an explicit mask for cond_index={cond_index} "
                "(pass mask directly or set config.custom_masks)"
            )
        if isinstance(cm, Mapping):
            if cond_index not in cm:
                raise ValueError(f"config.custom_masks missing entry for cond_index={cond_index}")
            return cm[cond_index]
        if isinstance(cm, Sequence) and not isinstance(cm, str | bytes | bytearray):
            if cond_index >= len(cm):
                raise ValueError(
                    f"config.custom_masks length ({len(cm)}) does not cover cond_index={cond_index}"
                )
            return cm[cond_index]
        raise ValueError(
            f"config.custom_masks must be a mapping or sequence, got {type(cm).__name__}"
        )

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
        """Validate and materialize a caller-supplied mask or priority score map into ``CondKeepEntry``."""
        _ = (is_video, temporal_grid)
        if not isinstance(orig_grid, tuple | list) or len(orig_grid) != 3:
            raise ValueError(f"orig_grid must be (T_tok, H_tok, W_tok), got {orig_grid!r}")
        grid = (int(orig_grid[0]), int(orig_grid[1]), int(orig_grid[2]))
        if grid[0] <= 0 or grid[1] <= 0 or grid[2] <= 0:
            raise ValueError(f"orig_grid entries must be positive, got {orig_grid!r}")
        expected = grid[0] * grid[1] * grid[2]
        if expected > MAX_COND_KEEP_TOKENS:
            raise ValueError(f"orig_grid token count ({expected}) exceeds MAX_COND_KEEP_TOKENS")

        raw = self._resolve_raw_mask(pixels, cond_index=cond_index, config=config)

        # Case 1: Canonical RFC 4648 base64 bitset string.
        if isinstance(raw, str):
            bits = unpack_keep_mask_b64(raw, expected, max_tokens=MAX_COND_KEEP_TOKENS)
            return CondKeepEntry(cond_index=cond_index, orig_grid=grid, keep_mask=bits)

        np = _y._import_numpy()
        arr = _y._to_numpy_array(raw, name="custom_mask")

        # Validate shape strictly: either 1D (expected,) or 3D matching grid (or 2D matching (H,W) when T==1).
        valid_shapes: set[tuple[int, ...]] = {(expected,), grid}
        if grid[0] == 1:
            valid_shapes.add((grid[1], grid[2]))
        if tuple(int(d) for d in arr.shape) not in valid_shapes:
            raise ValueError(
                f"custom_mask shape {tuple(int(d) for d in arr.shape)} does not match "
                f"orig_grid={grid} (expected {expected} tokens)"
            )

        flat = arr.reshape(-1)
        if arr.dtype == np.bool_:
            bits_list = [bool(v) for v in flat.tolist()]
            if not any(bits_list):
                raise ValueError("custom_mask must retain at least 1 token (all-zero mask rejected)")
            return CondKeepEntry(cond_index=cond_index, orig_grid=grid, keep_mask=bits_list)

        if np.issubdtype(arr.dtype, np.integer):
            vals = flat.tolist()
            if any(v not in (0, 1) for v in vals):
                raise ValueError("Integer custom_mask entries must be 0 or 1")
            bits_list = [bool(v) for v in vals]
            if not any(bits_list):
                raise ValueError("custom_mask must retain at least 1 token (all-zero mask rejected)")
            return CondKeepEntry(cond_index=cond_index, orig_grid=grid, keep_mask=bits_list)

        if np.issubdtype(arr.dtype, np.floating):
            f64 = flat.astype(np.float64, copy=False)
            if not bool(np.isfinite(f64).all()):
                raise ValueError("Floating-point custom_mask contains NaN or Inf values")
            eff_drop = config.effective_drop_ratio
            if config.mode in ("priority", "hybrid") or eff_drop is not None:
                drop = eff_drop if eff_drop is not None else _y._DEFAULT_PRIORITY_DROP_RATIO
                min_keep = min(expected, int(config.min_keep_tokens))
                target_k = max(min_keep, min(expected, int(round((1.0 - drop) * expected))))
                idx = np.arange(expected, dtype=np.int64)
                order = np.lexsort((idx, -f64))
                keep = [False] * expected
                for pos in order[:target_k]:
                    keep[int(pos)] = True
                return CondKeepEntry(cond_index=cond_index, orig_grid=grid, keep_mask=keep)
            bits_list = [bool(v > 0.0) for v in f64.tolist()]
            if not any(bits_list):
                raise ValueError(
                    "Floating-point custom_mask has zero positive entries (all-zero mask rejected)"
                )
            return CondKeepEntry(cond_index=cond_index, orig_grid=grid, keep_mask=bits_list)

        raise ValueError(f"Unsupported custom_mask dtype {arr.dtype}")

    def compute_plan(
        self,
        items: Sequence[Mapping[str, Any]],
        *,
        config: ConditionSelectConfig,
    ) -> ConditionKeepPlan:
        return compute_condition_masks_parallel(items, config=config, provider=self)


def resolve_mask_provider(config: ConditionSelectConfig) -> ConditionMaskProvider:
    """Instantiate the configured clean-room host mask provider."""
    if config.provider == "native_mb":
        return NativeMacroblockProvider()
    if config.provider == "custom_mask":
        return CustomMaskProvider()
    raise ValueError(f"Unsupported condition mask provider {config.provider!r}")


def _compute_one_item(
    provider: ConditionMaskProvider,
    item: Mapping[str, Any],
    config: ConditionSelectConfig,
) -> CondKeepEntry:
    cond_index = int(item["cond_index"])
    orig_grid = tuple(int(d) for d in item["orig_grid"])
    if len(orig_grid) != 3:
        raise ValueError(f"orig_grid must have length 3, got {orig_grid!r}")
    pixels = item.get("mask") if config.provider == "custom_mask" and "mask" in item else item.get("pixels")
    if pixels is None and "mask" in item:
        pixels = item["mask"]
    return provider.compute_entry(
        pixels,
        cond_index=cond_index,
        orig_grid=(orig_grid[0], orig_grid[1], orig_grid[2]),
        config=config,
        is_video=bool(item.get("is_video", False)),
        temporal_grid=item.get("temporal_grid"),
    )


def submit_condition_masks(
    executor: ThreadPoolExecutor,
    items: Sequence[Mapping[str, Any]],
    *,
    config: ConditionSelectConfig,
    provider: ConditionMaskProvider | None = None,
) -> list[Future[CondKeepEntry]]:
    """Submit per-condition mask jobs onto an existing ``ThreadPoolExecutor`` to overlap with GPU encoding."""
    if not config.enabled:
        return []
    eff_provider = provider if provider is not None else resolve_mask_provider(config)
    return [executor.submit(_compute_one_item, eff_provider, item, config) for item in items]


def compute_condition_masks_parallel(
    items: Sequence[Mapping[str, Any]],
    *,
    config: ConditionSelectConfig,
    provider: ConditionMaskProvider | None = None,
) -> ConditionKeepPlan:
    """Compute a ``ConditionKeepPlan`` across ``items`` using a bounded ``ThreadPoolExecutor``."""
    if not config.enabled:
        return ConditionKeepPlan(
            provider="off",
            entries=(),
            schedule=config.resolved_schedule,
        )
    eff_provider = provider if provider is not None else resolve_mask_provider(config)
    if not items:
        return ConditionKeepPlan(
            provider=eff_provider.name,
            entries=(),
            schedule=config.resolved_schedule,
        )

    workers = min(len(items), max(1, min(2, int(config.max_workers))))
    if workers <= 1:
        entries = tuple(_compute_one_item(eff_provider, item, config) for item in items)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = submit_condition_masks(pool, items, config=config, provider=eff_provider)
            entries = tuple(f.result() for f in futures)

    return ConditionKeepPlan(
        provider=eff_provider.name,
        entries=entries,
        schedule=config.resolved_schedule,
    )

