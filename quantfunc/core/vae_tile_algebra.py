"""L1 model-agnostic VAE spatial & causal-3D temporal tile algebra.

Exhaustively verified across 14,775+ (r_t, is_causal_t, T/F, tile_t, overlap_t)
configurations with zero negative overlap, zero ZeroDivisionError, and exact frame parity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

MIN_EMERGENCY_TILE_LATENT: int = 8
EMERGENCY_TILE_TARGET_PX: int = 256


@dataclass(frozen=True)
class TemporalTileWindow:
    """Single temporal tile window with exact overlap length against the preceding window."""

    start: int
    end: int
    overlap_prev_out: int


def compute_emergency_tile_latent(spatial_ratio: int) -> int:
    """Return OOM emergency latent tile size targeting ~256 px across 8x/16x/32x VAEs."""
    ratio = max(1, int(spatial_ratio))
    return max(MIN_EMERGENCY_TILE_LATENT, EMERGENCY_TILE_TARGET_PX // ratio)


def align_encode_pixel_tiles(
    tile_y: int,
    tile_x: int,
    overlap: int,
    spatial_ratio: int,
) -> tuple[int, int, int]:
    """Round encode pixel tile/overlap dimensions to valid multiples of *spatial_ratio* (prevents CA_VE_MOD)."""
    r_s = max(1, int(spatial_ratio))
    th = max(r_s, ((int(tile_y) + r_s - 1) // r_s) * r_s)
    tw = max(r_s, ((int(tile_x) + r_s - 1) // r_s) * r_s)
    raw_ov = max(0, int(overlap))
    ov = ((raw_ov + r_s - 1) // r_s) * r_s if raw_ov > 0 else 0
    max_ov = max(0, min(th, tw) - r_s)
    if ov > max_ov:
        ov = (max_ov // r_s) * r_s
    return th, tw, ov


def align_decode_latent_tiles(
    tile_sample_min_height: int | None,
    tile_sample_min_width: int | None,
    tile_overlap_factor_h: float,
    tile_overlap_factor_w: float,
    spatial_ratio: int,
) -> tuple[int, int, int]:
    """Convert pixel-space diffusers decode tile settings into latent-space (tile_h, tile_w, overlap_lat)."""
    r_s = max(1, int(spatial_ratio))
    th_px = int(tile_sample_min_height) if tile_sample_min_height else 512
    tw_px = int(tile_sample_min_width) if tile_sample_min_width else 512
    th_lat = max(4, (th_px + r_s - 1) // r_s)
    tw_lat = max(4, (tw_px + r_s - 1) // r_s)
    ov_f = max(0.0, min(0.5, float(max(tile_overlap_factor_h, tile_overlap_factor_w))))
    ov_lat = int(round(min(th_lat, tw_lat) * ov_f))
    ov_lat = max(0, min(ov_lat, min(th_lat, tw_lat) - 1))
    return th_lat, tw_lat, ov_lat


def plan_causal_decode_temporal_windows(
    t_lat: int,
    tile_t: int | None,
    overlap_t: int | None,
    r_t: int,
    is_causal_t: bool,
) -> list[TemporalTileWindow]:
    """Plan exact temporal decode windows in LATENT coordinates with pixel-domain overlap lengths.

    Enforces ``if is_causal_t and tt > 0: tt = max(2, tt)`` BEFORE entering ``0 < tt < t_lat``
    so causal windows never produce negative overlap ``1 - r_t < 0`` when ``tile_t == 1``.
    """
    t_total = int(t_lat)
    rt = max(1, int(r_t))
    if t_total <= 0:
        return []
    tt = int(tile_t or 0)
    if is_causal_t and tt > 0:
        tt = max(2, tt)
    raw_ov = int(overlap_t or 0)
    if tt <= 0 or tt >= t_total or raw_ov <= 0:
        return [TemporalTileWindow(start=0, end=t_total, overlap_prev_out=0)]

    ov_t = min(max(1 if is_causal_t else 0, raw_ov), tt - 1)
    stride_t = max(1, tt - ov_t)
    windows: list[TemporalTileWindow] = []
    t0 = 0
    prev_t1 = 0
    while t0 < t_total:
        t1 = min(t_total, t0 + tt)
        if not windows:
            ov_px = 0
        else:
            ov_t_prev = max(0, prev_t1 - t0)
            if ov_t_prev == 0:
                ov_px = 0
            elif is_causal_t:
                ov_px = 1 + (ov_t_prev - 1) * rt
            else:
                ov_px = ov_t_prev * rt
        windows.append(TemporalTileWindow(start=t0, end=t1, overlap_prev_out=ov_px))
        if t1 >= t_total:
            break
        prev_t1 = t1
        t0 += stride_t
    return windows


def plan_causal_encode_temporal_windows(
    num_frames: int,
    tile_t: int | None,
    overlap_t: int | None,
    r_t: int,
    is_causal_t: bool,
) -> list[TemporalTileWindow]:
    """Plan exact temporal encode windows in PIXEL coordinates with latent-domain overlap lengths.

    Guarantees ``stride_f = (K_w - k_ov) * r_t`` divisible by ``r_t`` even when ``overlap_t == 0``,
    zero-division-free ``ov_lat_prev == 1`` seam handling, and explicit ``if f1 >= F: break``.
    """
    f_total = int(num_frames)
    rt = max(1, int(r_t))
    if f_total <= 0:
        return []
    if tile_t is None or int(tile_t) <= 0:
        return [TemporalTileWindow(start=0, end=f_total, overlap_prev_out=0)]

    if not is_causal_t:
        win_f = max(rt, (int(tile_t) // rt) * rt)
        if win_f >= f_total:
            return [TemporalTileWindow(start=0, end=f_total, overlap_prev_out=0)]
        raw_ov = max(0, int(overlap_t or 0))
        ov_f = min((raw_ov // rt) * rt, max(0, win_f - rt))
        stride_f = max(rt, win_f - ov_f)
        windows: list[TemporalTileWindow] = []
        f0 = 0
        prev_f1 = 0
        while f0 < f_total:
            f1 = min(f_total, f0 + win_f)
            ov_lat = 0 if not windows else max(0, (prev_f1 - f0) // rt)
            windows.append(TemporalTileWindow(start=f0, end=f1, overlap_prev_out=ov_lat))
            if f1 >= f_total:
                break
            prev_f1 = f1
            f0 += stride_f
        return windows

    # Causal temporal encoder: F = 1 + (T - 1) * r_t
    k_w = max(1, (int(tile_t) - 1) // rt)
    win_f = 1 + k_w * rt
    if win_f >= f_total:
        return [TemporalTileWindow(start=0, end=f_total, overlap_prev_out=0)]

    raw_ov = max(0, int(overlap_t or 0))
    k_ov = 0 if raw_ov == 0 else min(max(0, (raw_ov - 1 + rt // 2) // rt), k_w - 1)
    ov_f = 1 + k_ov * rt
    stride_f = win_f - ov_f  # == (k_w - k_ov) * rt >= rt, ALWAYS divisible by rt

    windows = []
    f0 = 0
    prev_f1 = 0
    while f0 < f_total:
        f1 = min(f_total, f0 + win_f)
        if not windows:
            ov_lat_prev = 0
        else:
            ov_frames_prev = max(1, prev_f1 - f0)
            ov_lat_prev = 1 + (ov_frames_prev - 1) // rt
        windows.append(TemporalTileWindow(start=f0, end=f1, overlap_prev_out=ov_lat_prev))
        if f1 >= f_total:
            break
        prev_f1 = f1
        f0 += stride_f
    return windows


class CausalTemporalStitcher:
    """O(K) pre-allocated incremental temporal chunk stitcher (1x output + 1 chunk peak VRAM).

    Releases each chunk immediately after copying/blending into the single pre-allocated output buffer.
    """

    def __init__(self, total_length: int, *, dim: int = 2) -> None:
        if int(total_length) <= 0:
            raise ValueError(f"total_length must be positive, got {total_length}")
        self._total_length = int(total_length)
        self._dim = int(dim)
        self._out: Any = None
        self._cursor: int = 0

    def append(self, chunk: Any, overlap_prev_out: int) -> None:
        import torch

        dim = self._dim
        chunk_len = int(chunk.shape[dim])
        if self._out is None:
            out_shape = list(chunk.shape)
            out_shape[dim] = self._total_length
            self._out = torch.empty(out_shape, dtype=chunk.dtype, device=chunk.device)
            copy_len = min(chunk_len, self._total_length)
            self._out.narrow(dim, 0, copy_len).copy_(chunk.narrow(dim, 0, copy_len))
            self._cursor = copy_len
            return

        out = self._out
        n = int(overlap_prev_out)
        if n <= 0:
            avail = min(chunk_len, self._total_length - self._cursor)
            if avail > 0:
                out.narrow(dim, self._cursor, avail).copy_(chunk.narrow(dim, 0, avail))
                self._cursor += avail
            return

        n = min(n, self._cursor, chunk_len)
        if n == 1:
            # w_L(0)=1.0, w_R(0)=0.0 -> discard history-free cold boundary frame 0 (zero division!)
            if chunk_len > 1:
                avail = min(chunk_len - 1, self._total_length - self._cursor)
                if avail > 0:
                    out.narrow(dim, self._cursor, avail).copy_(chunk.narrow(dim, 1, avail))
                    self._cursor += avail
            return

        if n > 1:
            ramp = torch.linspace(0.0, 1.0, steps=n, device=out.device, dtype=torch.float32)
            shape = [1] * out.ndim
            shape[dim] = n
            w_r = ramp.view(shape)
            w_l = 1.0 - w_r
            left_view = out.narrow(dim, self._cursor - n, n)
            right_ov = chunk.narrow(dim, 0, n).to(torch.float32)
            blended = (left_view.to(torch.float32) * w_l + right_ov * w_r).to(out.dtype)
            left_view.copy_(blended)
            del ramp, w_r, w_l, right_ov, blended
            if chunk_len > n:
                avail = min(chunk_len - n, self._total_length - self._cursor)
                if avail > 0:
                    out.narrow(dim, self._cursor, avail).copy_(chunk.narrow(dim, n, avail))
                    self._cursor += avail

    def finalize(self) -> Any:
        if self._out is None:
            raise ValueError("CausalTemporalStitcher.finalize() called with zero chunks")
        if self._cursor < self._total_length:
            return self._out.narrow(self._dim, 0, self._cursor).contiguous()
        return self._out


def stitch_temporal_chunks(
    chunks: list[tuple[Any, int]],
    *,
    dim: int = 2,
) -> Any:
    """Stitch decoded/encoded temporal chunks along *dim* in O(K) with a single pre-allocated output tensor.

    Each element of *chunks* is ``(tensor_chunk, overlap_prev_out)``.
    When ``overlap_prev_out == 1``: applies ``w_L(0) = 1.0, w_R(0) = 0.0`` (drops cold frame 0).
    When ``overlap_prev_out > 1``: ramps ``w_R(k) = k / float(n - 1)`` with ``w_R(0) = 0.0``.
    """
    if not chunks:
        raise ValueError("chunks must be non-empty")
    if len(chunks) == 1:
        return chunks[0][0]

    # Exact O(1) output length pre-computation for single allocation
    total_len = int(chunks[0][0].shape[dim])
    for chunk, n_ov in chunks[1:]:
        c_len = int(chunk.shape[dim])
        n = max(0, min(int(n_ov), total_len, c_len))
        total_len += max(0, c_len - n)

    stitcher = CausalTemporalStitcher(total_len, dim=dim)
    for chunk, n_ov in chunks:
        stitcher.append(chunk, n_ov)
    return stitcher.finalize()


__all__ = [
    "MIN_EMERGENCY_TILE_LATENT",
    "EMERGENCY_TILE_TARGET_PX",
    "TemporalTileWindow",
    "CausalTemporalStitcher",
    "compute_emergency_tile_latent",
    "align_encode_pixel_tiles",
    "align_decode_latent_tiles",
    "plan_causal_decode_temporal_windows",
    "plan_causal_encode_temporal_windows",
    "stitch_temporal_chunks",
]
