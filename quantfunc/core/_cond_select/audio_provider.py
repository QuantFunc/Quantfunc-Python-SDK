"""L1 native audio codec condition token selection provider."""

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
from . import spatial_anchor as _sa
from . import ycbcra_dct as _y


_AUDIO_MIN_SAMPLE_RATE: float = 1000.0


_AUDIO_MAX_CHANNELS: int = 16


_AUDIO_SHORT_CLIP_FRAMES: int = 20


_AUDIO_N_BANDS: int = 24


_AUDIO_BAND_F_MIN_HZ: float = 60.0


_AUDIO_BAND_F_MAX_HZ: float = 12000.0


_AUDIO_BAND_NYQUIST_FRAC: float = 0.48


_AUDIO_FFT_MIN: int = 256


_AUDIO_FFT_MAX: int = 16384


_AUDIO_WINDOW_SECONDS: float = 0.040


_AUDIO_STREAM_SCRATCH_BYTES: int = 64 * 1024 * 1024


_AUDIO_SPAN_COPY_MAX_BYTES: int = 16 * 1024 * 1024


_AUDIO_FINITE_SLICE_BYTES: int = 16 * 1024 * 1024


_AUDIO_BYTES_PER_FRAME_FACTOR: int = 16


_AUDIO_LOG_EPS: float = 1e-10


_AUDIO_RMS_SQ_EPS: float = 1e-12


_AUDIO_DB_RMS_EPS: float = 1e-7


_AUDIO_ONSET_TAU_RATIO: float = 1.25


_AUDIO_SCORE_ONSET_WEIGHT: float = 1.5


_AUDIO_SCORE_ENERGY_WEIGHT: float = 0.25


_AUDIO_SCORE_PAD_BONUS: float = 0.1


_NATIVE_AUDIO_CACHE_LOCK = threading.Lock()


_NATIVE_AUDIO_SCORE_CACHE: OrderedDict[tuple[Any, ...], tuple[Any, Any, Any]] = OrderedDict()


def clear_native_audio_cache() -> None:
    """Clear the process-local bounded LRU cache for ``NativeAudioCodecProvider`` frame scores."""
    with _NATIVE_AUDIO_CACHE_LOCK:
        _NATIVE_AUDIO_SCORE_CACHE.clear()


from quantfunc.core.memory import register_vram_cache_cleaner as _register_vram_cache_cleaner

_register_vram_cache_cleaner(
    "cond_select_native_audio",
    lambda mode, dev_id: clear_native_audio_cache() if (mode == "release_all" and dev_id is None) else None,
)


def _validate_audio_sample_rate(sample_rate: Any) -> float:
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int | float):
        raise ValueError(f"sample_rate must be a finite number >= {_AUDIO_MIN_SAMPLE_RATE}, got {sample_rate!r}")
    sr = float(sample_rate)
    if not math.isfinite(sr) or sr < _AUDIO_MIN_SAMPLE_RATE:
        raise ValueError(f"sample_rate must be finite and >= {_AUDIO_MIN_SAMPLE_RATE} Hz, got {sample_rate!r}")
    return sr


def _validate_audio_orig_frames(orig_frames: Any) -> int:
    if isinstance(orig_frames, bool) or not isinstance(orig_frames, int):
        raise ValueError(f"orig_frames must be an integer, got {orig_frames!r}")
    if orig_frames < 1 or orig_frames > MAX_COND_KEEP_TOKENS:
        raise ValueError(
            f"orig_frames ({orig_frames}) must be in [1, {MAX_COND_KEEP_TOKENS}]"
        )
    return int(orig_frames)


def _compute_audio_n_fft(sample_rate: float) -> int:
    """Compute adaptive ~40ms power-of-two FFT window size clamped to ``[256, 16384]``."""
    raw_n = max(_AUDIO_FFT_MIN, int(round(_AUDIO_WINDOW_SECONDS * float(sample_rate))))
    pow2 = 1 << (raw_n - 1).bit_length()
    return max(_AUDIO_FFT_MIN, min(_AUDIO_FFT_MAX, pow2))


@lru_cache(maxsize=16)
def _build_audio_log_filterbank_np(sample_rate: float, n_fft: int) -> Any:
    """Build 24 log-spaced triangular filters over ``[60 Hz, min(12000 Hz, 0.48 * sr)]`` with nearest-bin fallback."""
    np = _y._import_numpy()
    n_bins = n_fft // 2 + 1
    df = float(sample_rate) / float(n_fft)
    f_min = _AUDIO_BAND_F_MIN_HZ
    f_max = min(_AUDIO_BAND_F_MAX_HZ, _AUDIO_BAND_NYQUIST_FRAC * float(sample_rate))
    edges = f_min * np.power(f_max / f_min, np.linspace(0.0, 1.0, _AUDIO_N_BANDS + 2, dtype=np.float64))
    freqs = np.arange(n_bins, dtype=np.float64) * df
    fb = np.zeros((_AUDIO_N_BANDS, n_bins), dtype=np.float32)
    for b in range(_AUDIO_N_BANDS):
        f_lo = float(edges[b])
        f_mid = float(edges[b + 1])
        f_hi = float(edges[b + 2])
        row = np.zeros((n_bins,), dtype=np.float64)
        if f_mid > f_lo:
            up = (freqs > f_lo) & (freqs <= f_mid)
            row[up] = (freqs[up] - f_lo) / (f_mid - f_lo)
        if f_hi > f_mid:
            dn = (freqs > f_mid) & (freqs < f_hi)
            row[dn] = (f_hi - freqs[dn]) / (f_hi - f_mid)
        if float(row.sum()) <= 0.0:
            nearest_k = max(0, min(n_bins - 1, int(round(f_mid / df))))
            row[nearest_k] = 1.0
        fb[b] = row.astype(np.float32)
    return fb


def _normalize_audio_waveform_cl(waveform: Any) -> tuple[Any, bool]:
    """Zero-copy normalize a 1D..3D audio waveform into ``[C, L]`` with ``1 <= C <= 16`` and ``L >= 1``."""
    if _y._is_torch_tensor(waveform):
        raw = waveform.detach() if callable(getattr(waveform, "detach", None)) else waveform
        nd = int(raw.ndim)
        if nd == 0 or int(raw.numel()) == 0:
            raise ValueError(f"audio waveform must be non-empty, got shape {tuple(int(d) for d in raw.shape)}")
        dtype_str = str(getattr(raw, "dtype", ""))
        if dtype_str.endswith(".bool") or dtype_str == "bool":
            raise ValueError("audio waveform must be numeric, not bool")
        if getattr(raw.dtype, "is_complex", False):
            raise ValueError(f"Unsupported audio waveform dtype {raw.dtype}")
        if nd == 1:
            wf = raw.unsqueeze(0)
        elif nd == 2:
            wf = raw
        elif nd == 3:
            if int(raw.shape[0]) != 1:
                raise ValueError(f"3D audio waveform expects batch=1, got shape {tuple(int(d) for d in raw.shape)}")
            wf = raw[0]
        else:
            raise ValueError(f"audio waveform must be 1D..3D, got {nd}D")
        c_dim, l_dim = int(wf.shape[0]), int(wf.shape[1])
        if c_dim < 1 or c_dim > _AUDIO_MAX_CHANNELS:
            raise ValueError(
                f"audio waveform channels ({c_dim}) must be in [1, {_AUDIO_MAX_CHANNELS}]"
            )
        if l_dim < 1:
            raise ValueError(f"audio waveform sample length must be >= 1, got {l_dim}")
        return wf, True

    np = _y._import_numpy()
    arr = _y._to_numpy_array(waveform, name="waveform")
    if arr.dtype == np.bool_:
        raise ValueError("audio waveform must be numeric, not bool")
    if not (np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)):
        raise ValueError(f"Unsupported audio waveform dtype {arr.dtype}")
    if arr.ndim == 1:
        wf = arr[None, :]
    elif arr.ndim == 2:
        wf = arr
    elif arr.ndim == 3:
        if int(arr.shape[0]) != 1:
            raise ValueError(f"3D audio waveform expects batch=1, got shape {tuple(int(d) for d in arr.shape)}")
        wf = arr[0]
    else:
        raise ValueError(f"audio waveform must be 1D..3D, got {arr.ndim}D")
    c_dim, l_dim = int(wf.shape[0]), int(wf.shape[1])
    if c_dim < 1 or c_dim > _AUDIO_MAX_CHANNELS:
        raise ValueError(f"audio waveform channels ({c_dim}) must be in [1, {_AUDIO_MAX_CHANNELS}]")
    if l_dim < 1:
        raise ValueError(f"audio waveform sample length must be >= 1, got {l_dim}")
    return wf, False


def _scan_audio_finite(wf_cl: Any, *, is_tensor: bool) -> None:
    """Bounded streaming (<= 16 MiB) finiteness scan across the full ``[C, L]`` audio waveform."""
    c_dim, l_dim = int(wf_cl.shape[0]), int(wf_cl.shape[1])
    if is_tensor:
        torch = _y._try_import_torch()
        assert torch is not None
        if not getattr(wf_cl.dtype, "is_floating_point", False):
            return
        itemsize = max(1, int(wf_cl.element_size()))
        step = max(1, _AUDIO_FINITE_SLICE_BYTES // max(1, c_dim * itemsize))
        with torch.inference_mode():
            for s0 in range(0, l_dim, step):
                sl = wf_cl[:, s0 : min(l_dim, s0 + step)]
                if not bool(torch.isfinite(sl).all().item()):
                    raise ValueError("audio waveform contains NaN or Inf values")
        return

    np = _y._import_numpy()
    if not np.issubdtype(wf_cl.dtype, np.floating):
        return
    itemsize = max(1, int(wf_cl.dtype.itemsize))
    step = max(1, _AUDIO_FINITE_SLICE_BYTES // max(1, c_dim * itemsize))
    for s0 in range(0, l_dim, step):
        sl = wf_cl[:, s0 : min(l_dim, s0 + step)]
        if not bool(np.isfinite(sl).all()):
            raise ValueError("audio waveform contains NaN or Inf values")


def _compute_audio_content_digest(wf_cl: Any, sample_rate: float) -> str:
    """Compute a unified bounded (<= 32 MiB) content digest for ``[C, L]`` audio identical across CPU & CUDA."""
    shape = (int(wf_cl.shape[0]), int(wf_cl.shape[1]))
    dtype_name = _y._canonical_dtype_name(wf_cl.dtype)
    itemsize = (
        int(wf_cl.element_size())
        if callable(getattr(wf_cl, "element_size", None))
        else int(wf_cl.dtype.itemsize)
    )
    total_bytes = shape[0] * shape[1] * itemsize
    sr_repr = f"{float(sample_rate):.6f}"
    header = f"av{NATIVE_AUDIO_ALGO_VERSION}|{shape}|{dtype_name}|{total_bytes}|{sr_repr}|".encode("ascii")

    c_dim, l_dim = shape
    cuda_tmp_flag: list[bool] = [False]
    h = hashlib.blake2b(digest_size=16)
    h.update(header)
    step = max(1, _y._STREAM_SLICE_MAX_BYTES // max(1, c_dim * itemsize))
    try:
        for s0 in range(0, l_dim, step):
            sl = wf_cl[:, s0 : min(l_dim, s0 + step)]
            u8_arr = _y._slice_to_u8_cpu_array(sl, cuda_tmp_flag)
            h.update(memoryview(u8_arr))
        return h.hexdigest()
    finally:
        _y._release_cuda_cache_if_needed(cuda_tmp_flag[0])


def _select_audio_execution_device(wf_cl: Any, estimated_chunk_bytes: int) -> Any:
    """Choose CUDA or CPU device for audio STFT while respecting ``QF_COND_SELECT_DEVICE`` and VRAM headroom."""
    torch = _y._try_import_torch()
    assert torch is not None
    mode = _mb._resolve_device_mode()
    if mode == "cpu":
        return torch.device("cpu")
    try:
        if not torch.cuda.is_available():
            return torch.device("cpu")
        dev = getattr(wf_cl, "device", None)
        if dev is not None and getattr(dev, "type", None) == "cuda" and getattr(dev, "index", None) is not None:
            dev_idx = int(dev.index)
        else:
            dev_idx = int(torch.cuda.current_device())
        free_vram, _total_vram = torch.cuda.mem_get_info(dev_idx)
    except Exception:  # noqa: BLE001
        return torch.device("cpu")
    if int(free_vram) < _y._GPU_MIN_FREE_VRAM_BYTES or estimated_chunk_bytes > _AUDIO_STREAM_SCRATCH_BYTES:
        return torch.device("cpu")
    return torch.device("cuda", dev_idx)


def _audio_slice_to_f32_device(sl: Any, *, is_tensor: bool, device: Any) -> Any:
    torch = _y._try_import_torch()
    assert torch is not None
    if is_tensor:
        return sl.to(device=device, dtype=torch.float32)
    np = _y._import_numpy()
    return torch.from_numpy(np.ascontiguousarray(sl, dtype=np.float32)).to(device=device)


def _compute_audio_scores_torch(
    wf_cl: Any,
    *,
    is_tensor: bool,
    sample_rate: float,
    orig_frames: int,
    device: Any,
) -> tuple[Any, Any, Any] | None:
    """Streaming chunked (<= 64 MiB scratch) pure-PyTorch ``rfft`` audio frame score estimator.

    Returns CPU float32 NumPy arrays ``(R_a, O_a, E_db)`` each of shape ``[orig_frames]``,
    or ``None`` if CUDA OOM occurred so caller can cleanly retry on CPU.
    """
    torch = _y._try_import_torch()
    if torch is None:
        raise RuntimeError("NativeAudioCodecProvider requires PyTorch for torch.fft.rfft")

    c_dim, l_dim = int(wf_cl.shape[0]), int(wf_cl.shape[1])
    n_fft = _compute_audio_n_fft(sample_rate)
    half = n_fft // 2
    bytes_per_frame = max(1, c_dim * n_fft * _AUDIO_BYTES_PER_FRAME_FACTOR)
    chunk_frames = max(1, min(orig_frames, _AUDIO_STREAM_SCRATCH_BYTES // bytes_per_frame))

    cuda_used = getattr(device, "type", "cpu") == "cuda"
    hann: Any = None
    w_fb_t: Any = None
    log_bands: Any = None
    rms_all: Any = None
    frames_buf: Any = None
    wf_sub: Any = None
    spec: Any = None
    power: Any = None
    power_max: Any = None
    band_e: Any = None

    try:
        with torch.inference_mode():
            hann = torch.hann_window(n_fft, periodic=True, dtype=torch.float32, device=device)
            w_fb_t = (
                torch.from_numpy(_build_audio_log_filterbank_np(sample_rate, n_fft))
                .to(device=device, dtype=torch.float64)
                .T.contiguous()
            )
            log_bands = torch.empty((orig_frames, _AUDIO_N_BANDS), dtype=torch.float32, device=device)
            rms_all = torch.empty((orig_frames,), dtype=torch.float32, device=device)

            pos = 0
            cur_limit = chunk_frames
            while pos < orig_frames:
                t1 = min(orig_frames, pos + cur_limit)
                cur_b = t1 - pos
                oom_hit = False
                try:
                    frames_buf = torch.zeros((cur_b, c_dim, n_fft), dtype=torch.float32, device=device)
                    c_first = ((2 * pos + 1) * l_dim) // (2 * orig_frames)
                    c_last = ((2 * (t1 - 1) + 1) * l_dim) // (2 * orig_frames)
                    span_start = max(0, c_first - half)
                    span_end = min(l_dim, c_last - half + n_fft)
                    span_len = max(0, span_end - span_start)
                    use_span_copy = span_len > 0 and (c_dim * span_len * 4) <= _AUDIO_SPAN_COPY_MAX_BYTES

                    if use_span_copy:
                        wf_sub = _audio_slice_to_f32_device(
                            wf_cl[:, span_start:span_end], is_tensor=is_tensor, device=device
                        )
                        for idx_in_chunk, t_idx in enumerate(range(pos, t1)):
                            c_t = ((2 * t_idx + 1) * l_dim) // (2 * orig_frames)
                            s_t = c_t - half
                            e_t = s_t + n_fft
                            vs = max(0, s_t)
                            ve = min(l_dim, e_t)
                            if ve > vs:
                                dst0 = vs - s_t
                                frames_buf[idx_in_chunk, :, dst0 : dst0 + (ve - vs)] = wf_sub[
                                    :, vs - span_start : ve - span_start
                                ]
                        wf_sub = None
                    else:
                        for idx_in_chunk, t_idx in enumerate(range(pos, t1)):
                            c_t = ((2 * t_idx + 1) * l_dim) // (2 * orig_frames)
                            s_t = c_t - half
                            e_t = s_t + n_fft
                            vs = max(0, s_t)
                            ve = min(l_dim, e_t)
                            if ve > vs:
                                dst0 = vs - s_t
                                frames_buf[idx_in_chunk, :, dst0 : dst0 + (ve - vs)] = _audio_slice_to_f32_device(
                                    wf_cl[:, vs:ve], is_tensor=is_tensor, device=device
                                )

                    rms_c = frames_buf.square().mean(dim=-1).add_(_AUDIO_RMS_SQ_EPS).sqrt()
                    rms_all[pos:t1] = rms_c.max(dim=1).values
                    del rms_c

                    frames_buf.mul_(hann)
                    # Compute rfft & power in float64 to guarantee <=1e-6 CPU/CUDA parity on near-floor bins.
                    spec = torch.fft.rfft(frames_buf.to(dtype=torch.float64), n=n_fft, dim=-1)
                    frames_buf = None
                    power = spec.real.square().add_(spec.imag.square())
                    spec = None
                    power_max = power.max(dim=1).values
                    power = None
                    band_e = torch.matmul(power_max, w_fb_t).to(dtype=torch.float32)
                    power_max = None
                    log_bands[pos:t1] = band_e.add_(_AUDIO_LOG_EPS).log()
                    band_e = None
                    pos = t1
                except RuntimeError as exc:
                    if not _y._is_cuda_oom_error(exc):
                        raise
                    oom_hit = True
                if oom_hit:
                    frames_buf = wf_sub = spec = power = power_max = band_e = None
                    if cuda_used:
                        torch.cuda.empty_cache()
                    if cur_limit > 1:
                        cur_limit = max(1, cur_limit // 2)
                        continue
                    return None

            e_db = 20.0 * torch.log10(rms_all.add(_AUDIO_DB_RMS_EPS))
            r_a = torch.zeros((orig_frames,), dtype=torch.float32, device=device)
            o_a = torch.zeros((orig_frames,), dtype=torch.float32, device=device)
            if orig_frames > 1:
                diff = log_bands[1:] - log_bands[:-1]
                r_a[1:] = diff.abs().mean(dim=-1)
                o_a[1:] = diff.clamp_min(0.0).mean(dim=-1)
            return (
                r_a.to("cpu").numpy().copy(),
                o_a.to("cpu").numpy().copy(),
                e_db.to("cpu").numpy().copy(),
            )
    except RuntimeError as exc:
        if _y._is_cuda_oom_error(exc):
            return None
        raise
    finally:
        hann = w_fb_t = log_bands = rms_all = frames_buf = wf_sub = spec = power = power_max = band_e = None
        _y._release_cuda_cache_if_needed(cuda_used)


def _compute_audio_selection_signals(
    r_a_np: Any,
    o_a_np: Any,
    e_db_np: Any,
    *,
    aud_cfg: AudioSelectConfig,
) -> tuple[Any, Any, Any]:
    """Compute ``(keep_thresh_t, anchor_t, score_t)`` CPU tensors with guaranteed finite NaN-free scores."""
    torch = _y._try_import_torch()
    if torch is None:
        raise RuntimeError("NativeAudioCodecProvider requires PyTorch")
    import torch.nn.functional as F  # noqa: PLC0415

    np = _y._import_numpy()
    ta = int(r_a_np.shape[0])
    r_a = torch.from_numpy(np.ascontiguousarray(r_a_np, dtype=np.float32))
    o_a = torch.from_numpy(np.ascontiguousarray(o_a_np, dtype=np.float32))
    e_db = torch.from_numpy(np.ascontiguousarray(e_db_np, dtype=np.float32))

    p95_db = torch.quantile(e_db, 0.95)
    e_rel = e_db - p95_db
    m_db = float(aud_cfg.silence_db_margin)
    silent = (e_db < float(aud_cfg.silence_db_floor)) | (e_rel < -m_db)

    anchor = torch.zeros((ta,), dtype=torch.bool)
    anchor[0] = True
    anchor[ta - 1] = True
    anchor[int(torch.argmax(e_db).item())] = True
    stride_mask = torch.zeros((ta,), dtype=torch.bool)
    stride_mask[:: int(aud_cfg.anchor_stride)] = True
    anchor |= (~silent) & stride_mask

    tau_ar = float(aud_cfg.tau_r)
    core = (~silent) & ((r_a > tau_ar) | (o_a > _AUDIO_ONSET_TAU_RATIO * tau_ar) | anchor)

    transitions = torch.zeros((ta,), dtype=torch.bool)
    if ta > 1:
        edge = silent[1:] != silent[:-1]
        transitions[1:] |= edge
        transitions[:-1] |= edge

    seed = core | transitions
    pad_r = int(aud_cfg.boundary_pad)
    if pad_r > 0:
        pad_mask = (
            F.max_pool1d(
                seed.to(dtype=torch.float32).view(1, 1, ta),
                kernel_size=2 * pad_r + 1,
                stride=1,
                padding=pad_r,
            ).view(ta)
            > 0.5
        )
    else:
        pad_mask = seed

    keep_thresh = pad_mask | anchor
    e_norm = ((e_rel + m_db) / m_db).clamp(0.0, 1.0)
    zero_t = torch.zeros_like(r_a)
    score = torch.where(
        ~silent,
        r_a + _AUDIO_SCORE_ONSET_WEIGHT * o_a + _AUDIO_SCORE_ENERGY_WEIGHT * e_norm,
        zero_t,
    ) + torch.where(pad_mask, torch.full_like(r_a, _AUDIO_SCORE_PAD_BONUS), zero_t)
    return keep_thresh, anchor, score


def _select_audio_keep_mask_1d(
    r_a_np: Any,
    o_a_np: Any,
    e_db_np: Any,
    *,
    aud_cfg: AudioSelectConfig,
) -> tuple[bool, ...]:
    """Apply conservative threshold/priority/hybrid selection over audio frame signals."""
    np = _y._import_numpy()
    ta = int(r_a_np.shape[0])
    if ta < _AUDIO_SHORT_CLIP_FRAMES:
        return (True,) * ta

    keep_thresh_t, anchor_t, score_t = _compute_audio_selection_signals(
        r_a_np, o_a_np, e_db_np, aud_cfg=aud_cfg
    )

    d_max = float(aud_cfg.max_drop_ratio)
    k_min = min(ta, max(int(aud_cfg.min_keep_frames), int(math.ceil((1.0 - d_max) * ta))))

    score_f64 = score_t.numpy().astype(np.float64, copy=False)
    idx = np.arange(ta, dtype=np.int64)
    order = np.lexsort((idx, -score_f64))

    keep_t = keep_thresh_t.numpy().copy()
    cur_kept = int(keep_t.sum())
    if cur_kept < k_min:
        for pos in order:
            if not keep_t[pos]:
                keep_t[pos] = True
                cur_kept += 1
                if cur_kept >= k_min:
                    break

    if aud_cfg.mode == "threshold":
        return tuple(bool(v) for v in keep_t.tolist())

    eff_drop = d_max if aud_cfg.target_drop_ratio is None else min(d_max, float(aud_cfg.target_drop_ratio))
    target_k = max(k_min, min(ta, int(math.ceil((1.0 - eff_drop) * ta))))
    keep_p = anchor_t.numpy().copy()
    p_kept = int(keep_p.sum())
    if p_kept < target_k:
        for pos in order:
            if not keep_p[pos]:
                keep_p[pos] = True
                p_kept += 1
                if p_kept >= target_k:
                    break

    if aud_cfg.mode == "priority":
        return tuple(bool(v) for v in keep_p.tolist())

    if int(keep_t.sum()) <= int(keep_p.sum()):
        return tuple(bool(v) for v in keep_t.tolist())
    return tuple(bool(v) for v in keep_p.tolist())


def _resolve_audio_select_config(
    config: ConditionSelectConfig | AudioSelectConfig | None,
    *,
    default_enabled: bool = False,
) -> tuple[bool, AudioSelectConfig]:
    if config is None:
        return default_enabled, AudioSelectConfig(enabled=default_enabled)
    if isinstance(config, AudioSelectConfig):
        return bool(config.enabled), config
    if isinstance(config, ConditionSelectConfig):
        if not config.enabled or config.audio is None:
            return False, AudioSelectConfig(enabled=False)
        assert isinstance(config.audio, AudioSelectConfig)
        return bool(config.audio.enabled), config.audio
    raise TypeError(
        f"config must be ConditionSelectConfig, AudioSelectConfig, or None, got {type(config).__name__}"
    )


class NativeAudioCodecProvider:
    """Streaming pure-PyTorch ``rfft`` reference-audio condition mask provider (<= 64 MiB scratch).

    Uses 24 log-spaced triangular bands over ``[60 Hz, min(12000 Hz, 0.48 * sr)]``,
    channel-max stereo preservation, adaptive ~40ms FFT window, silence/onset/flux
    scoring with guaranteed finite NaN-free ranking, 200ms anchors, +-50ms guard
    padding, and conservative default ``max_drop_ratio=0.35``.
    """

    name: str = "native_audio"
    algo_version: int = NATIVE_AUDIO_ALGO_VERSION

    def _compute_frame_scores_np(
        self,
        waveform: Any,
        *,
        sample_rate: float,
        orig_frames: int,
    ) -> tuple[Any, Any, Any]:
        sr = _validate_audio_sample_rate(sample_rate)
        ta = _validate_audio_orig_frames(orig_frames)
        wf_cl, is_tensor = _normalize_audio_waveform_cl(waveform)
        _scan_audio_finite(wf_cl, is_tensor=is_tensor)

        c_dim = int(wf_cl.shape[0])
        n_fft = _compute_audio_n_fft(sr)
        bytes_per_frame = max(1, c_dim * n_fft * _AUDIO_BYTES_PER_FRAME_FACTOR)
        chunk_frames = max(1, min(ta, _AUDIO_STREAM_SCRATCH_BYTES // bytes_per_frame))
        est_chunk_bytes = chunk_frames * bytes_per_frame
        exec_dev = _select_audio_execution_device(wf_cl, est_chunk_bytes)
        backend_tag = "cuda" if getattr(exec_dev, "type", "cpu") == "cuda" else "cpu"

        digest = _compute_audio_content_digest(wf_cl, sr)
        cache_key = (
            NATIVE_AUDIO_ALGO_VERSION,
            digest,
            ta,
            float(sr),
            backend_tag,
            id(_compute_audio_scores_torch),
        )
        with _NATIVE_AUDIO_CACHE_LOCK:
            cached = _NATIVE_AUDIO_SCORE_CACHE.get(cache_key)
            if cached is not None:
                _NATIVE_AUDIO_SCORE_CACHE.move_to_end(cache_key)
                c_r, c_o, c_e = cached
                return c_r.copy(), c_o.copy(), c_e.copy()

        scores = _compute_audio_scores_torch(
            wf_cl,
            is_tensor=is_tensor,
            sample_rate=sr,
            orig_frames=ta,
            device=exec_dev,
        )
        if scores is None:
            torch = _y._try_import_torch()
            assert torch is not None
            scores = _compute_audio_scores_torch(
                wf_cl,
                is_tensor=is_tensor,
                sample_rate=sr,
                orig_frames=ta,
                device=torch.device("cpu"),
            )
            assert scores is not None

        r_a, o_a, e_db = scores
        with _NATIVE_AUDIO_CACHE_LOCK:
            _NATIVE_AUDIO_SCORE_CACHE[cache_key] = (r_a.copy(), o_a.copy(), e_db.copy())
            _NATIVE_AUDIO_SCORE_CACHE.move_to_end(cache_key)
            while len(_NATIVE_AUDIO_SCORE_CACHE) > _y._LRU_MAX_ENTRIES:
                _NATIVE_AUDIO_SCORE_CACHE.popitem(last=False)
        return r_a.copy(), o_a.copy(), e_db.copy()

    def compute_frame_scores(
        self,
        waveform: Any,
        sample_rate: float,
        orig_frames: int,
        *,
        config: ConditionSelectConfig | AudioSelectConfig | None = None,
    ) -> tuple[Any, Any, Any]:
        """Return cloned ``(R_a, O_a, E_db)`` per-frame audio scores of shape ``[orig_frames]``."""
        ta = _validate_audio_orig_frames(orig_frames)
        active, _ = _resolve_audio_select_config(config, default_enabled=True)
        if not active:
            torch = _y._try_import_torch()
            if torch is not None:
                return (
                    torch.zeros((ta,), dtype=torch.float32),
                    torch.zeros((ta,), dtype=torch.float32),
                    torch.zeros((ta,), dtype=torch.float32),
                )
            np = _y._import_numpy()
            return (
                np.zeros((ta,), dtype=np.float32),
                np.zeros((ta,), dtype=np.float32),
                np.zeros((ta,), dtype=np.float32),
            )
        r_a, o_a, e_db = self._compute_frame_scores_np(
            waveform,
            sample_rate=sample_rate,
            orig_frames=ta,
        )
        torch = _y._try_import_torch()
        if torch is not None:
            return (
                torch.from_numpy(r_a).clone(),
                torch.from_numpy(o_a).clone(),
                torch.from_numpy(e_db).clone(),
            )
        return r_a.copy(), o_a.copy(), e_db.copy()

    def compute_entry(
        self,
        waveform: Any,
        *,
        cond_index: int,
        orig_frames: int,
        sample_rate: float,
        config: ConditionSelectConfig | AudioSelectConfig,
        audio_slot: int | None = None,
    ) -> AudioCondKeepEntry:
        """Compute an ``AudioCondKeepEntry`` from raw audio waveform and sample rate."""
        ta = _validate_audio_orig_frames(orig_frames)
        active, aud_cfg = _resolve_audio_select_config(config, default_enabled=False)
        if not active:
            return AudioCondKeepEntry(
                cond_index=cond_index,
                orig_frames=ta,
                keep_mask=(True,) * ta,
                audio_slot=audio_slot,
            )

        r_a, o_a, e_db = self._compute_frame_scores_np(
            waveform,
            sample_rate=sample_rate,
            orig_frames=ta,
        )
        keep_tuple = _select_audio_keep_mask_1d(r_a, o_a, e_db, aud_cfg=aud_cfg)
        return AudioCondKeepEntry(
            cond_index=cond_index,
            orig_frames=ta,
            keep_mask=keep_tuple,
            audio_slot=audio_slot,
        )


class CustomAudioMaskProvider:
    """Provider consuming caller-supplied 1D audio boolean masks, RFC 4648 base64 bitsets, or float priority maps."""

    name: str = "custom_mask"

    def _resolve_raw_mask(
        self,
        mask: Any,
        *,
        cond_index: int,
        audio_slot: int | None,
        aud_cfg: AudioSelectConfig,
    ) -> Any:
        if mask is not None:
            return mask
        cm = aud_cfg.custom_masks
        if cm is None:
            raise ValueError(
                f"CustomAudioMaskProvider requires an explicit audio mask for cond_index={cond_index} "
                "(pass mask directly or set config.audio.custom_masks)"
            )
        if isinstance(cm, Mapping):
            if cond_index in cm:
                return cm[cond_index]
            if audio_slot is not None and audio_slot in cm:
                return cm[audio_slot]
            raise ValueError(f"audio.custom_masks missing entry for cond_index={cond_index}")
        if isinstance(cm, Sequence) and not isinstance(cm, str | bytes | bytearray):
            slot = audio_slot if audio_slot is not None else cond_index
            if slot < 0 or slot >= len(cm):
                raise ValueError(
                    f"audio.custom_masks length ({len(cm)}) does not cover slot={slot}"
                )
            return cm[slot]
        raise ValueError(
            f"audio.custom_masks must be a mapping or sequence, got {type(cm).__name__}"
        )

    def compute_entry(
        self,
        mask: Any,
        *,
        cond_index: int,
        orig_frames: int,
        config: ConditionSelectConfig | AudioSelectConfig | None = None,
        sample_rate: float | None = None,
        audio_slot: int | None = None,
    ) -> AudioCondKeepEntry:
        """Validate and materialize a caller-supplied 1D audio mask or priority map into ``AudioCondKeepEntry``."""
        _ = sample_rate
        ta = _validate_audio_orig_frames(orig_frames)
        if isinstance(config, AudioSelectConfig):
            aud_cfg = config
        elif isinstance(config, ConditionSelectConfig):
            aud_cfg = config.audio if isinstance(config.audio, AudioSelectConfig) else AudioSelectConfig()
        elif config is None:
            aud_cfg = AudioSelectConfig()
        else:
            raise TypeError(
                f"config must be ConditionSelectConfig, AudioSelectConfig, or None, got {type(config).__name__}"
            )

        raw = self._resolve_raw_mask(mask, cond_index=cond_index, audio_slot=audio_slot, aud_cfg=aud_cfg)

        if isinstance(raw, str):
            bits = unpack_keep_mask_b64(raw, ta, max_tokens=MAX_COND_KEEP_TOKENS)
            return AudioCondKeepEntry(
                cond_index=cond_index,
                orig_frames=ta,
                keep_mask=bits,
                audio_slot=audio_slot,
            )

        np = _y._import_numpy()
        arr = _y._to_numpy_array(raw, name="custom_audio_mask")
        valid_shapes: set[tuple[int, ...]] = {(ta,), (1, ta), (ta, 1), (1, 1, ta)}
        arr_shape = tuple(int(d) for d in arr.shape)
        if arr_shape not in valid_shapes:
            raise ValueError(
                f"custom_audio_mask shape {arr_shape} is invalid for orig_frames={ta} "
                f"(expected one of {(ta,)}, {(1, ta)}, {(ta, 1)}, {(1, 1, ta)})"
            )

        flat = arr.reshape(-1)
        if arr.dtype == np.bool_:
            bits_list = [bool(v) for v in flat.tolist()]
            if not any(bits_list):
                raise ValueError("custom_audio_mask must retain at least 1 frame (all-zero mask rejected)")
            return AudioCondKeepEntry(
                cond_index=cond_index,
                orig_frames=ta,
                keep_mask=bits_list,
                audio_slot=audio_slot,
            )

        if np.issubdtype(arr.dtype, np.integer):
            vals = flat.tolist()
            if any(v not in (0, 1) for v in vals):
                raise ValueError("Integer custom_audio_mask entries must be 0 or 1")
            bits_list = [bool(v) for v in vals]
            if not any(bits_list):
                raise ValueError("custom_audio_mask must retain at least 1 frame (all-zero mask rejected)")
            return AudioCondKeepEntry(
                cond_index=cond_index,
                orig_frames=ta,
                keep_mask=bits_list,
                audio_slot=audio_slot,
            )

        if np.issubdtype(arr.dtype, np.floating):
            f64 = flat.astype(np.float64, copy=False)
            if not bool(np.isfinite(f64).all()):
                raise ValueError("Floating-point custom_audio_mask contains NaN or Inf values")
            d_max = float(aud_cfg.max_drop_ratio)
            eff_drop = (
                None
                if aud_cfg.target_drop_ratio is None
                else min(d_max, float(aud_cfg.target_drop_ratio))
            )
            if aud_cfg.mode in ("priority", "hybrid") or eff_drop is not None:
                drop = eff_drop if eff_drop is not None else d_max
                if not math.isfinite(drop):
                    drop = DEFAULT_AUDIO_MAX_DROP_RATIO
                target_k = max(1, min(ta, int(math.ceil((1.0 - drop) * ta))))
                idx = np.arange(ta, dtype=np.int64)
                order = np.lexsort((idx, -f64))
                keep = [False] * ta
                for pos in order[:target_k]:
                    keep[int(pos)] = True
                return AudioCondKeepEntry(
                    cond_index=cond_index,
                    orig_frames=ta,
                    keep_mask=keep,
                    audio_slot=audio_slot,
                )
            bits_list = [bool(v > 0.0) for v in f64.tolist()]
            if not any(bits_list):
                raise ValueError(
                    "Floating-point custom_audio_mask has zero positive entries (all-zero mask rejected)"
                )
            return AudioCondKeepEntry(
                cond_index=cond_index,
                orig_frames=ta,
                keep_mask=bits_list,
                audio_slot=audio_slot,
            )

        raise ValueError(f"Unsupported custom_audio_mask dtype {arr.dtype}")


def resolve_audio_mask_provider(
    config: ConditionSelectConfig,
) -> NativeAudioCodecProvider | CustomAudioMaskProvider:
    """Instantiate the configured host audio condition mask provider."""
    if config.provider == "native_mb":
        return NativeAudioCodecProvider()
    if config.provider == "custom_mask":
        return CustomAudioMaskProvider()
    raise ValueError(f"Unsupported condition mask provider {config.provider!r}")


def _compute_one_audio_item(
    provider: Any,
    item: Mapping[str, Any],
    config: ConditionSelectConfig,
) -> AudioCondKeepEntry:
    cond_index = int(item["cond_index"])
    orig_frames = _validate_audio_orig_frames(item["orig_frames"])
    audio_slot = item.get("audio_slot")
    if isinstance(provider, CustomAudioMaskProvider) or (
        config.provider == "custom_mask" and "mask" in item
    ):
        raw_mask = item.get("mask", item.get("audio_keep_mask"))
        return provider.compute_entry(
            raw_mask,
            cond_index=cond_index,
            orig_frames=orig_frames,
            config=config,
            audio_slot=audio_slot,
        )
    waveform = item.get("waveform")
    if waveform is None:
        waveform = item.get("audio_waveform")
    if waveform is None and isinstance(item.get("audio"), Mapping):
        waveform = item["audio"].get("waveform")
    sample_rate = item.get("sample_rate")
    if sample_rate is None:
        sample_rate = item.get("audio_sample_rate")
    if sample_rate is None and isinstance(item.get("audio"), Mapping):
        sample_rate = item["audio"].get("sample_rate")
    if waveform is None or sample_rate is None:
        raise ValueError(
            f"Audio condition item cond_index={cond_index} requires 'waveform' and 'sample_rate'"
        )
    return provider.compute_entry(
        waveform,
        cond_index=cond_index,
        orig_frames=orig_frames,
        sample_rate=sample_rate,
        config=config,
        audio_slot=audio_slot,
    )


def submit_audio_condition_masks(
    executor: ThreadPoolExecutor,
    items: Sequence[Mapping[str, Any]],
    *,
    config: ConditionSelectConfig,
    provider: Any | None = None,
) -> list[Future[AudioCondKeepEntry]]:
    """Submit per-condition audio mask jobs onto an existing ``ThreadPoolExecutor``."""
    active, _ = _resolve_audio_select_config(config, default_enabled=False)
    if not active or not items:
        return []
    eff_provider = provider if provider is not None else resolve_audio_mask_provider(config)
    return [executor.submit(_compute_one_audio_item, eff_provider, item, config) for item in items]


def compute_audio_condition_masks_parallel(
    items: Sequence[Mapping[str, Any]],
    *,
    config: ConditionSelectConfig,
    provider: Any | None = None,
) -> tuple[AudioCondKeepEntry, ...]:
    """Compute ``AudioCondKeepEntry`` tuples across ``items`` using a bounded ``ThreadPoolExecutor``."""
    active, _ = _resolve_audio_select_config(config, default_enabled=False)
    if not active or not items:
        return ()
    eff_provider = provider if provider is not None else resolve_audio_mask_provider(config)
    workers = min(len(items), max(1, min(2, int(config.max_workers))))
    if workers <= 1:
        return tuple(_compute_one_audio_item(eff_provider, item, config) for item in items)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = submit_audio_condition_masks(pool, items, config=config, provider=eff_provider)
        return tuple(f.result() for f in futures)

