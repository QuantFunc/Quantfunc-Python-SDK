"""Single-source latent normalization and fail-closed statistic validation helpers."""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping, Sequence
from typing import Any

import torch


def _read_vae_direct_attr(vae: Any, key: str) -> Any:
    """Read an attribute/buffer directly without firing config-forwarding deprecation warnings."""
    inst_dict = getattr(vae, "__dict__", None)
    if isinstance(inst_dict, Mapping):
        if key in inst_dict:
            return inst_dict[key]
        for store_name in ("_buffers", "_parameters"):
            store = inst_dict.get(store_name)
            if isinstance(store, Mapping) and key in store:
                return store[key]
    if hasattr(type(vae), key):
        return getattr(vae, key, None)
    return None


def _read_vae_stat_pair(vae: Any, key_a: str, key_b: str) -> tuple[Any, Any]:
    """Read a coupled stat pair atomically from ``vae.config`` or fall back to ``vae`` attrs."""
    cfg = getattr(vae, "config", None)
    if cfg is not None:
        if isinstance(cfg, Mapping):
            ca = cfg.get(key_a)
            cb = cfg.get(key_b)
        else:
            ca = getattr(cfg, key_a, None)
            cb = getattr(cfg, key_b, None)
        if ca is not None or cb is not None:
            return ca, cb
    return _read_vae_direct_attr(vae, key_a), _read_vae_direct_attr(vae, key_b)


def _coerce_finite_float(
    raw: Any,
    *,
    name: str,
    label: str,
    nonzero: bool = False,
    check_fp32: bool = True,
) -> float:
    """Validate a scalar statistic in FP64 and (optionally) FP32 domains."""
    if isinstance(raw, bool):
        raise ValueError(f"{label}: {name} must be a real finite non-bool number, got {raw!r}.")
    if isinstance(raw, torch.Tensor):
        if raw.ndim != 0 or raw.dtype == torch.bool or raw.is_complex():
            raise ValueError(
                f"{label}: {name} tensor must be a 0D real non-bool tensor, "
                f"got shape={tuple(raw.shape)}, dtype={raw.dtype}."
            )
        scalar: Any = raw.detach().cpu().item()
    elif isinstance(raw, numbers.Real):
        scalar = raw
    else:
        raise ValueError(f"{label}: {name} must be a real finite non-bool number, got {raw!r}.")

    try:
        val = float(scalar)
    except OverflowError as exc:
        raise ValueError(f"{label}: {name} overflows float64, got {raw!r}.") from exc
    if not math.isfinite(val):
        raise ValueError(f"{label}: {name} must be finite, got {raw!r}.")
    if nonzero and val == 0.0:
        raise ValueError(f"{label}: {name} must be non-zero, got {raw!r}.")

    if check_fp32:
        t32 = torch.tensor(val, dtype=torch.float32, device="cpu")
        if not bool(torch.isfinite(t32).item()):
            raise ValueError(f"{label}: {name} overflows float32, got {raw!r}.")
        if nonzero:
            if float(t32.item()) == 0.0:
                raise ValueError(f"{label}: {name} underflows to zero in float32, got {raw!r}.")
            if not bool(torch.isfinite(torch.reciprocal(t32)).item()):
                raise ValueError(f"{label}: {name} reciprocal overflows float32, got {raw!r}.")
    return val


def _coerce_stat_vector(
    raw: Any,
    channels: int,
    *,
    name: str,
    label: str,
    require_positive: bool,
) -> list[float]:
    """Validate a per-channel statistic vector (1D or canonical single-channel broadcast)."""
    if isinstance(raw, torch.Tensor):
        if raw.dtype == torch.bool or raw.is_complex():
            raise ValueError(f"{label}: {name} tensor must be real and non-bool, got dtype={raw.dtype}.")
        if raw.ndim == 1:
            ch_dim = int(raw.shape[0])
        elif raw.ndim in (4, 5) and int(raw.shape[0]) == 1 and all(int(d) == 1 for d in raw.shape[2:]):
            ch_dim = int(raw.shape[1])
        else:
            raise ValueError(
                f"{label}: {name} tensor must be 1D (C,) or broadcast (1, C, 1, 1[, 1]), "
                f"got shape={tuple(raw.shape)}."
            )
        if ch_dim != channels:
            raise ValueError(f"{label}: {name} length {ch_dim} != channels {channels}.")
        flat64 = raw.detach().cpu().reshape(-1).to(dtype=torch.float64)
        flat32 = flat64.to(dtype=torch.float32)
        if not bool(torch.isfinite(flat64).all().item()) or not bool(torch.isfinite(flat32).all().item()):
            raise ValueError(f"{label}: {name} elements must be finite in float64 and float32.")
        if require_positive and (
            not bool((flat64 > 0.0).all().item())
            or not bool((flat32 > 0.0).all().item())
            or not bool(torch.isfinite(torch.reciprocal(flat32)).all().item())
        ):
            raise ValueError(
                f"{label}: {name} elements must be > 0 with finite reciprocal in float32."
            )
        return [float(v) for v in flat64.tolist()]

    if isinstance(raw, Sequence) and not isinstance(raw, str | bytes | bytearray):
        if len(raw) != channels:
            raise ValueError(f"{label}: {name} length {len(raw)} != channels {channels}.")
        vals: list[float] = []
        for elem in raw:
            val = _coerce_finite_float(elem, name=name, label=label, nonzero=False, check_fp32=False)
            if require_positive and val <= 0.0:
                raise ValueError(f"{label}: {name} elements must be > 0, got {elem!r}.")
            vals.append(val)
        t32 = torch.tensor(vals, dtype=torch.float32, device="cpu")
        if not bool(torch.isfinite(t32).all().item()):
            raise ValueError(f"{label}: {name} elements must be finite in float32.")
        if require_positive and (
            not bool((t32 > 0.0).all().item())
            or not bool(torch.isfinite(torch.reciprocal(t32)).all().item())
        ):
            raise ValueError(
                f"{label}: {name} elements must be > 0 with finite reciprocal in float32."
            )
        return vals

    raise ValueError(
        f"{label}: {name} must be a Sequence or torch.Tensor of length {channels}, "
        f"got {type(raw).__name__}."
    )


def validate_vae_channel_stats(
    raw_mean: Any,
    raw_std: Any,
    channels: int,
    *,
    label: str = "VAE",
) -> tuple[list[float], list[float]] | None:
    """Validate paired ``latents_mean`` / ``latents_std`` stats against ``channels``."""
    if isinstance(channels, bool) or not isinstance(channels, int) or channels <= 0:
        raise ValueError(f"{label}: channels must be a positive non-bool int, got {channels!r}.")
    if raw_mean is None and raw_std is None:
        return None
    if raw_mean is None or raw_std is None:
        raise ValueError(f"{label}: latents_mean and latents_std must both be set or both be None.")
    mean_vals = _coerce_stat_vector(
        raw_mean, channels, name="latents_mean", label=label, require_positive=False
    )
    std_vals = _coerce_stat_vector(
        raw_std, channels, name="latents_std", label=label, require_positive=True
    )
    return mean_vals, std_vals


def validate_vae_scalar_stats(
    raw_sf: Any,
    raw_sh: Any,
    *,
    label: str = "VAE",
) -> tuple[float, float]:
    """Validate ``scaling_factor`` (default ``1.0``, non-zero) and ``shift_factor`` (default ``0.0``)."""
    sf = (
        1.0
        if raw_sf is None
        else _coerce_finite_float(raw_sf, name="scaling_factor", label=label, nonzero=True)
    )
    sh = (
        0.0
        if raw_sh is None
        else _coerce_finite_float(raw_sh, name="shift_factor", label=label, nonzero=False)
    )
    return sf, sh


def _apply_vae_latent_transform(vae: Any, tensor: torch.Tensor, *, inverse: bool) -> torch.Tensor:
    op = "unscale_vae_latents" if inverse else "scale_vae_latents"
    if not isinstance(tensor, torch.Tensor):
        raise ValueError(f"{op}: latent must be a torch.Tensor, got {type(tensor).__name__}.")
    if not tensor.is_floating_point():
        raise ValueError(f"{op}: latent must be floating-point, got dtype={tensor.dtype}.")
    if tensor.ndim not in (4, 5):
        raise ValueError(f"{op}: expects 4D or 5D latent tensor, got shape={tuple(tensor.shape)}.")
    channels = int(tensor.shape[1])
    if channels <= 0:
        raise ValueError(f"{op}: latent channel dimension must be > 0, got shape={tuple(tensor.shape)}.")

    raw_mean, raw_std = _read_vae_stat_pair(vae, "latents_mean", "latents_std")
    stats = validate_vae_channel_stats(raw_mean, raw_std, channels, label="VAE")
    raw_sf, raw_sh = _read_vae_stat_pair(vae, "scaling_factor", "shift_factor")
    sf, sh = validate_vae_scalar_stats(raw_sf, raw_sh, label="VAE")

    if stats is not None:
        mean_vals, std_vals = stats
        view = (1, channels) + (1,) * (tensor.ndim - 2)
        mean_t = torch.tensor(mean_vals, dtype=torch.float32, device=tensor.device).view(view)
        std_t = torch.tensor(std_vals, dtype=torch.float32, device=tensor.device).view(view)
        t32 = tensor.float()
        out32 = (t32 * std_t + mean_t) if inverse else ((t32 - mean_t) / std_t)
        return out32.to(dtype=tensor.dtype)
    if sf == 1.0 and sh == 0.0:
        return tensor
    t32 = tensor.float()
    out32 = (t32 / sf + sh) if inverse else ((t32 - sh) * sf)
    return out32.to(dtype=tensor.dtype)


def scale_vae_latents(vae: Any, z: torch.Tensor) -> torch.Tensor:
    """Normalize VAE latents into diffusion space (``latents_mean``/``latents_std`` first, else scalar)."""
    return _apply_vae_latent_transform(vae, z, inverse=False)


def unscale_vae_latents(vae: Any, z_scaled: torch.Tensor) -> torch.Tensor:
    """Invert latent normalization before decode (``latents_mean``/``latents_std`` first, else scalar)."""
    return _apply_vae_latent_transform(vae, z_scaled, inverse=True)


__all__ = [
    "scale_vae_latents",
    "unscale_vae_latents",
    "validate_vae_channel_stats",
    "validate_vae_scalar_stats",
]
