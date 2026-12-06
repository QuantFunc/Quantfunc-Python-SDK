"""Model-agnostic post-decode image/video filters (AMD FidelityFX 5-tap CAS)."""

from __future__ import annotations

import ctypes
import math
import os
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F

CAS_STRENGTH_MIN: float = 0.0
CAS_STRENGTH_MAX: float = 1.0
CAS_STRENGTH_DEFAULT: float = 0.12
CAS_CHUNK_FRAMES: int = 2
_CAS_PEAK: float = -0.125
_CAS_EPS: float = 1e-6
_CAS_LUMA_R: float = 0.2126
_CAS_LUMA_G: float = 0.7152
_CAS_LUMA_B: float = 0.0722
_CAS_CORING_LO: float = 0.02
_CAS_CORING_HI: float = 0.08
_CAS_ENV_STRENGTH: str = "QUANTFUNC_H3_CAS_STRENGTH"


def resolve_cas_strength(
    cas_strength: float | None = None,
    *,
    neural_upscaled: bool = False,
) -> float:
    """Resolve post-decode CAS strength from QUANTFUNC_H3_CAS_STRENGTH, caller value, or neural-upscale state."""
    raw = os.environ.get(_CAS_ENV_STRENGTH)
    if raw is not None:
        try:
            env_val = float(raw)
        except (ValueError, OverflowError) as exc:
            raise ValueError(
                f"resolve_cas_strength: {_CAS_ENV_STRENGTH} must be a finite real number in "
                f"[{CAS_STRENGTH_MIN}, {CAS_STRENGTH_MAX}], got {raw!r}."
            ) from exc
        return _validate_cas_strength(env_val)
    if cas_strength is not None:
        return _validate_cas_strength(cas_strength)
    if neural_upscaled:
        return 0.0
    return CAS_STRENGTH_DEFAULT


def _validate_cas_strength(strength: Any) -> float:
    if isinstance(strength, bool) or not isinstance(strength, int | float):
        raise ValueError(
            f"apply_image_cas: strength must be a real number in "
            f"[{CAS_STRENGTH_MIN}, {CAS_STRENGTH_MAX}], got {strength!r}."
        )
    try:
        val = float(strength)
    except OverflowError as exc:
        raise ValueError(f"apply_image_cas: strength out of float range: {strength!r}.") from exc
    if not math.isfinite(val) or val < CAS_STRENGTH_MIN or val > CAS_STRENGTH_MAX:
        raise ValueError(
            f"apply_image_cas: strength must be finite and in "
            f"[{CAS_STRENGTH_MIN}, {CAS_STRENGTH_MAX}], got {strength!r}."
        )
    return val


def _validate_chunk_frames(chunk_frames: Any) -> int:
    if isinstance(chunk_frames, bool) or not isinstance(chunk_frames, int) or chunk_frames < 1:
        raise ValueError(
            f"apply_image_cas: chunk_frames must be a positive int, got {chunk_frames!r}."
        )
    return int(chunk_frames)


def _resolve_compute_device(tensor: torch.Tensor, device: str | torch.device | None) -> torch.device:
    if device is not None:
        return torch.device(device)
    if tensor.device.type != "cpu":
        return tensor.device
    if torch.cuda.is_available():
        return torch.device("cuda")
    return tensor.device


def _is_oom_error(exc: BaseException) -> bool:
    for attr in ("OutOfMemoryError",):
        torch_oom = getattr(torch, attr, None)
        if torch_oom is not None and isinstance(exc, torch_oom):
            return True
    cuda_mod = getattr(torch, "cuda", None)
    if cuda_mod is not None:
        cuda_oom = getattr(cuda_mod, "OutOfMemoryError", None)
        if cuda_oom is not None and isinstance(exc, cuda_oom):
            return True
    return "out of memory" in str(exc).lower()


def _try_empty_cuda_cache() -> None:
    cuda_mod = getattr(torch, "cuda", None)
    empty_fn = getattr(cuda_mod, "empty_cache", None) if cuda_mod is not None else None
    if callable(empty_fn):
        try:
            empty_fn()
        except Exception:
            pass


def _cas_chunk(
    chunk: torch.Tensor,
    s: float,
    compute_dev: torch.device,
    orig_device: torch.device,
    orig_dtype: torch.dtype,
) -> torch.Tensor:
    """Validate finiteness and run Rec.709 luma-only 5-tap cross FidelityFX CAS with smoothstep coring."""
    x = chunk.to(device=compute_dev, dtype=torch.float32, copy=True)
    if not bool(torch.isfinite(x).all()):
        raise ValueError("apply_image_cas: frames tensor contains NaN or Inf values.")
    x.clamp_(0.0, 1.0)
    y = (
        x[..., 0] * _CAS_LUMA_R
        + x[..., 1] * _CAS_LUMA_G
        + x[..., 2] * _CAS_LUMA_B
    ).unsqueeze(1)
    p = F.pad(y, (1, 1, 1, 1), mode="replicate")
    del y
    c = p[:, :, 1:-1, 1:-1]
    u = p[:, :, :-2, 1:-1]
    d = p[:, :, 2:, 1:-1]
    left = p[:, :, 1:-1, :-2]
    r = p[:, :, 1:-1, 2:]
    mn = torch.minimum(u, d)
    torch.minimum(mn, left, out=mn)
    torch.minimum(mn, r, out=mn)
    torch.minimum(mn, c, out=mn)
    mx = torch.maximum(u, d)
    torch.maximum(mx, left, out=mx)
    torch.maximum(mx, r, out=mx)
    torch.maximum(mx, c, out=mx)
    contrast = mx - mn
    coring_t = contrast.sub_(_CAS_CORING_LO).div_(_CAS_CORING_HI - _CAS_CORING_LO).clamp_(0.0, 1.0)
    gate = coring_t * coring_t * (3.0 - 2.0 * coring_t)
    del contrast, coring_t
    torch.minimum(mn, 1.0 - mx, out=mn)
    mx.clamp_min_(_CAS_EPS)
    mn.div_(mx)
    del mx
    w = mn.clamp_(0.0, 1.0).sqrt_().mul_(_CAS_PEAK)
    del mn
    cas_y = (u + d).add_(left).add_(r).mul_(w).add_(c)
    cas_y.div_(w.mul_(4.0).add_(1.0))
    del w
    delta_y = cas_y.sub_(c).mul_(gate).mul_(s).permute(0, 2, 3, 1)
    del p, c, u, d, left, r, gate, cas_y
    x.add_(delta_y).clamp_(0.0, 1.0)
    del delta_y
    res = x.to(device=orig_device, dtype=orig_dtype)
    del x
    return res


def _apply_cas_nhwc_tensor(
    nhwc: torch.Tensor,
    s: float,
    *,
    chunk_frames: int,
    device: str | torch.device | None,
) -> torch.Tensor:
    n = int(nhwc.shape[0])
    if n == 0:
        return nhwc

    if s == 0.0:
        with torch.no_grad():
            for start in range(0, n, chunk_frames):
                end = min(n, start + chunk_frames)
                if not bool(torch.isfinite(nhwc[start:end]).all()):
                    raise ValueError("apply_image_cas: frames tensor contains NaN or Inf values.")
        return nhwc

    orig_device = nhwc.device
    orig_dtype = nhwc.dtype
    compute_dev = _resolve_compute_device(nhwc, device)
    cpu_dev = torch.device("cpu")
    out = torch.empty_like(nhwc)
    with torch.no_grad():
        for start in range(0, n, chunk_frames):
            end = min(n, start + chunk_frames)
            chunk = nhwc[start:end]
            oom_fallback = False
            try:
                chunk_out = _cas_chunk(chunk, s, compute_dev, orig_device, orig_dtype)
            except Exception as exc:
                if compute_dev.type == "cpu" or not _is_oom_error(exc):
                    raise
                oom_fallback = True
            if oom_fallback:
                _try_empty_cuda_cache()
                compute_dev = cpu_dev
                chunk_out = _cas_chunk(chunk, s, compute_dev, orig_device, orig_dtype)
            out[start:end] = chunk_out
            del chunk_out
    return out


def _apply_cas_tensor(
    frames: torch.Tensor,
    s: float,
    *,
    chunk_frames: int,
    device: str | torch.device | None,
) -> torch.Tensor:
    if not frames.is_floating_point():
        raise ValueError(
            f"apply_image_cas: frames tensor must be floating-point, got dtype {frames.dtype}."
        )

    if frames.ndim == 4:
        n, d1, d2, d3 = frames.shape
        if d3 == 3:
            layout = "nhwc"
            h, w = int(d1), int(d2)
            nhwc = frames
        elif d1 == 3:
            layout = "nchw"
            h, w = int(d2), int(d3)
            nhwc = frames.permute(0, 2, 3, 1)
        else:
            raise ValueError(
                f"apply_image_cas: 4D tensor must have 3 RGB channels in dim -1 or dim 1, "
                f"got shape {tuple(frames.shape)}."
            )
        if h <= 0 or w <= 0:
            raise ValueError(
                f"apply_image_cas: image height and width must be positive, got shape {tuple(frames.shape)}."
            )
        if n == 0:
            return frames
        out_nhwc = _apply_cas_nhwc_tensor(nhwc, s, chunk_frames=chunk_frames, device=device)
        if s == 0.0:
            return frames
        if layout == "nhwc":
            return out_nhwc
        return out_nhwc.permute(0, 3, 1, 2).contiguous()

    if frames.ndim == 5:
        b, d1, d2, d3, d4 = frames.shape
        if d4 == 3:
            layout = "bthwc"
            t_dim, h, w = int(d1), int(d2), int(d3)
            nhwc = frames.reshape(b * t_dim, h, w, 3)
        elif d2 == 3:
            layout = "btchw"
            t_dim, h, w = int(d1), int(d3), int(d4)
            nhwc = frames.permute(0, 1, 3, 4, 2).reshape(b * t_dim, h, w, 3)
        elif d1 == 3:
            layout = "bcthw"
            t_dim, h, w = int(d2), int(d3), int(d4)
            nhwc = frames.permute(0, 2, 3, 4, 1).reshape(b * t_dim, h, w, 3)
        else:
            raise ValueError(
                f"apply_image_cas: 5D tensor must have 3 RGB channels in dim -1, dim 2, or dim 1, "
                f"got shape {tuple(frames.shape)}."
            )
        if h <= 0 or w <= 0:
            raise ValueError(
                f"apply_image_cas: image height and width must be positive, got shape {tuple(frames.shape)}."
            )
        if b == 0 or t_dim == 0:
            return frames
        out_nhwc = _apply_cas_nhwc_tensor(nhwc, s, chunk_frames=chunk_frames, device=device)
        if s == 0.0:
            return frames
        out_5d = out_nhwc.reshape(b, t_dim, h, w, 3)
        if layout == "bthwc":
            return out_5d
        if layout == "btchw":
            return out_5d.permute(0, 1, 4, 2, 3).contiguous()
        return out_5d.permute(0, 4, 1, 2, 3).contiguous()

    raise ValueError(
        f"apply_image_cas: expected 4D or 5D tensor, got {frames.ndim}D shape {tuple(frames.shape)}."
    )


def _pil_to_hwc_float(image: Any) -> tuple[torch.Tensor, tuple[int, int]]:
    rgb = image.convert("RGB")
    w_img, h_img = rgb.size
    if w_img <= 0 or h_img <= 0:
        raise ValueError(f"apply_image_cas: PIL image dimensions must be positive, got {(w_img, h_img)}.")
    raw = rgb.tobytes()
    t = torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(h_img, w_img, 3)
    return t.to(dtype=torch.float32).div_(255.0), (w_img, h_img)


def _hwc_float_to_pil(frame: torch.Tensor, image_cls: Any) -> Any:
    h_img, w_img, _ = frame.shape
    u8 = frame.mul(255.0).round().clamp(0.0, 255.0).to(dtype=torch.uint8, device="cpu").contiguous()
    raw = ctypes.string_at(u8.data_ptr(), u8.numel()) if u8.numel() > 0 else b""
    return image_cls.frombytes("RGB", (int(w_img), int(h_img)), raw)


def _apply_cas_pil_sequence(
    items: Sequence[Any],
    s: float,
    *,
    chunk_frames: int,
    device: str | torch.device | None,
) -> list[Any]:
    if len(items) == 0:
        return []

    first = items[0]
    if isinstance(first, Sequence) and not isinstance(first, str | bytes | bytearray):
        return [
            _apply_cas_pil_sequence(sub, s, chunk_frames=chunk_frames, device=device)
            for sub in items
        ]

    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError(
            "Pillow is required to apply CAS to PIL.Image sequences. Install with `pip install pillow`."
        ) from exc

    for idx, item in enumerate(items):
        if not isinstance(item, Image.Image):
            raise ValueError(
                f"apply_image_cas: expected PIL.Image.Image at index {idx}, got {type(item).__name__}."
            )

    if s == 0.0:
        return list(items)

    tensors: list[torch.Tensor] = []
    sizes: list[tuple[int, int]] = []
    for item in items:
        t, sz = _pil_to_hwc_float(item)
        tensors.append(t)
        sizes.append(sz)

    if len(set(sizes)) == 1:
        batch = torch.stack(tensors, dim=0)
        sharpened = _apply_cas_nhwc_tensor(batch, s, chunk_frames=chunk_frames, device=device)
        return [_hwc_float_to_pil(sharpened[i], Image) for i in range(len(items))]

    out_images: list[Any] = []
    for t in tensors:
        single = _apply_cas_nhwc_tensor(
            t.unsqueeze(0), s, chunk_frames=1, device=device
        )[0]
        out_images.append(_hwc_float_to_pil(single, Image))
    return out_images


def apply_image_cas(
    frames: Any,
    *,
    strength: float = CAS_STRENGTH_DEFAULT,
    chunk_frames: int = CAS_CHUNK_FRAMES,
    device: str | torch.device | None = None,
) -> Any:
    """Apply chunked Rec.709 luma-only 5-tap cross FidelityFX CAS with smoothstep contrast coring.

    Computes Rec.709 luminance ``Y = 0.2126*R + 0.7152*G + 0.0722*B``, applies
    replicate-padded cross CAS in luminance with smoothstep coring over
    ``[0.02, 0.08]``, and adds ``gate * strength * (cas_y - Y)`` equally across RGB.
    Preserves the input container and tensor layout across:
    - 4D tensors ``[N, H, W, 3]`` and ``[N, 3, H, W]``
    - 5D tensors ``[B, T, H, W, 3]``, ``[B, T, 3, H, W]``, and ``[B, 3, T, H, W]``
    - ``Sequence[PIL.Image.Image]`` and nested ``Sequence[Sequence[PIL.Image.Image]]``

    Validates channel count and finiteness even when ``strength == 0.0``.
    Automatically falls back from CUDA to CPU on out-of-memory errors.
    """
    s = _validate_cas_strength(strength)
    eff_chunk = _validate_chunk_frames(chunk_frames)

    if isinstance(frames, torch.Tensor):
        return _apply_cas_tensor(frames, s, chunk_frames=eff_chunk, device=device)

    if isinstance(frames, Sequence) and not isinstance(frames, str | bytes | bytearray):
        return _apply_cas_pil_sequence(frames, s, chunk_frames=eff_chunk, device=device)

    raise ValueError(
        f"apply_image_cas: expected a 4D/5D torch.Tensor or sequence of PIL.Image, "
        f"got {type(frames).__name__}."
    )


__all__ = [
    "CAS_CHUNK_FRAMES",
    "CAS_STRENGTH_DEFAULT",
    "CAS_STRENGTH_MAX",
    "CAS_STRENGTH_MIN",
    "apply_image_cas",
    "resolve_cas_strength",
]
