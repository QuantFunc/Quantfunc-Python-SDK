"""Generic latent upscaler protocol and spatial interpolation implementations."""

from __future__ import annotations

import math
from typing import Any, Protocol, runtime_checkable

import torch
import torch.nn.functional as F

from quantfunc.sampling.bundle import LatentBundle

_VALID_INTERP_MODES = (
    "nearest",
    "nearest-exact",
    "bilinear",
    "bicubic",
    "area",
    "trilinear",
    "bislerp",
)
_ALIGN_CORNERS_MODES = ("bilinear", "bicubic", "trilinear")
_SLERP_DOT_EPS: float = 1e-5
_SLERP_SIN_EPS: float = 1e-7
_SLERP_NORM_EPS: float = 1e-12


def _slerp(b1: torch.Tensor, b2: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """Spherical linear interpolation of flat ``[N, C]`` batches with ratio ``r`` ``[N, 1]``."""
    c = b1.shape[-1]
    b1_norms = torch.norm(b1, dim=-1, keepdim=True)
    b2_norms = torch.norm(b2, dim=-1, keepdim=True)

    b1_normalized = torch.where(
        b1_norms > 0.0, b1 / b1_norms.clamp_min(_SLERP_NORM_EPS), torch.zeros_like(b1)
    )
    b2_normalized = torch.where(
        b2_norms > 0.0, b2 / b2_norms.clamp_min(_SLERP_NORM_EPS), torch.zeros_like(b2)
    )

    dot = (b1_normalized * b2_normalized).sum(1)
    omega = torch.acos(dot.clamp(-1.0, 1.0))
    so = torch.sin(omega)
    safe_so = torch.where(so.abs() > _SLERP_SIN_EPS, so, torch.ones_like(so))

    r_flat = r.squeeze(1)
    res = (
        (torch.sin((1.0 - r_flat) * omega) / safe_so).unsqueeze(1) * b1_normalized
        + (torch.sin(r_flat * omega) / safe_so).unsqueeze(1) * b2_normalized
    )
    res = res * (b1_norms * (1.0 - r) + b2_norms * r).expand(-1, c)

    same_mask = dot > (1.0 - _SLERP_DOT_EPS)
    opp_mask = dot < (_SLERP_DOT_EPS - 1.0)
    res[same_mask] = b1[same_mask]
    if bool(opp_mask.any()):
        res[opp_mask] = (b1 * (1.0 - r) + b2 * r)[opp_mask]
    return res


def _generate_bilinear_data(
    length_old: int,
    length_new: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    coords_1 = torch.arange(length_old, dtype=torch.float32, device=device).reshape((1, 1, 1, -1))
    coords_1 = F.interpolate(coords_1, size=(1, length_new), mode="bilinear", align_corners=False)
    ratios = coords_1 - coords_1.floor()
    coords_1 = coords_1.to(torch.int64)

    coords_2 = torch.arange(length_old, dtype=torch.float32, device=device).reshape((1, 1, 1, -1)) + 1
    coords_2[:, :, :, -1] -= 1
    coords_2 = F.interpolate(coords_2, size=(1, length_new), mode="bilinear", align_corners=False)
    coords_2 = coords_2.to(torch.int64)
    return ratios, coords_1, coords_2


def _bislerp_2d(samples: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """Separable 2D spherical linear interpolation for 4D ``[B,C,H,W]`` or 5D ``[B,C,F,H,W]`` latents."""
    if not isinstance(samples, torch.Tensor) or samples.ndim not in (4, 5):
        raise ValueError(
            f"_bislerp_2d requires a 4D [B,C,H,W] or 5D [B,C,F,H,W] tensor, got {type(samples).__name__}."
        )
    if (
        isinstance(width, bool)
        or isinstance(height, bool)
        or not isinstance(width, int)
        or not isinstance(height, int)
        or width <= 0
        or height <= 0
    ):
        raise ValueError(f"width and height must be positive ints, got {(width, height)!r}.")

    orig_dtype = samples.dtype
    is_5d = samples.ndim == 5
    if is_5d:
        bsz, channels, frames, h_in, w_in = samples.shape
        work = samples.permute(0, 2, 1, 3, 4).reshape(bsz * frames, channels, h_in, w_in).float()
    else:
        work = samples.float()

    n, c, h, w = work.shape
    h_new, w_new = int(height), int(width)

    # Width axis SLERP
    ratios, coords_1, coords_2 = _generate_bilinear_data(w, w_new, work.device)
    coords_1 = coords_1.expand((n, c, h, -1))
    coords_2 = coords_2.expand((n, c, h, -1))
    ratios = ratios.expand((n, 1, h, -1))

    pass_1 = work.gather(-1, coords_1).movedim(1, -1).reshape((-1, c))
    pass_2 = work.gather(-1, coords_2).movedim(1, -1).reshape((-1, c))
    ratios_flat = ratios.movedim(1, -1).reshape((-1, 1))

    result = _slerp(pass_1, pass_2, ratios_flat)
    result = result.reshape(n, h, w_new, c).movedim(-1, 1)

    # Height axis SLERP
    ratios, coords_1, coords_2 = _generate_bilinear_data(h, h_new, work.device)
    coords_1 = coords_1.reshape((1, 1, -1, 1)).expand((n, c, -1, w_new))
    coords_2 = coords_2.reshape((1, 1, -1, 1)).expand((n, c, -1, w_new))
    ratios = ratios.reshape((1, 1, -1, 1)).expand((n, 1, -1, w_new))

    pass_1 = result.gather(-2, coords_1).movedim(1, -1).reshape((-1, c))
    pass_2 = result.gather(-2, coords_2).movedim(1, -1).reshape((-1, c))
    ratios_flat = ratios.movedim(1, -1).reshape((-1, 1))

    result = _slerp(pass_1, pass_2, ratios_flat)
    result = result.reshape(n, h_new, w_new, c).movedim(-1, 1)

    if is_5d:
        result = result.reshape(bsz, frames, channels, h_new, w_new).permute(0, 2, 1, 3, 4)
    return result.to(dtype=orig_dtype)


@runtime_checkable
class LatentUpscaler(Protocol):
    """Protocol implemented by spatial or learned latent upscalers."""

    def __call__(
        self,
        bundle: LatentBundle,
        *,
        target_height: int | None = None,
        target_width: int | None = None,
        **kwargs: Any,
    ) -> LatentBundle:
        ...


def _snap_to_multiple(value: float, multiple: int) -> int:
    if multiple <= 1:
        return max(1, int(round(value)))
    return max(multiple, int(round(value / multiple)) * multiple)


class InterpolateLatentUpscaler:
    """Spatial interpolation upscaler supporting 4D image and 5D video latents."""

    def __init__(
        self,
        scale_by: float = 1.5,
        *,
        mode: str = "bilinear",
        canvas_multiple: int = 32,
        spatial_compression: int | None = None,
        antialias: bool = False,
    ) -> None:
        if isinstance(scale_by, bool) or not isinstance(scale_by, int | float):
            raise ValueError(f"scale_by must be a positive finite float, got {scale_by!r}.")
        scale_f = float(scale_by)
        if not math.isfinite(scale_f) or scale_f <= 0.0:
            raise ValueError(f"scale_by must be finite and > 0, got {scale_by!r}.")
        if mode not in _VALID_INTERP_MODES:
            raise ValueError(
                f"Unsupported interpolation mode {mode!r}; expected one of {_VALID_INTERP_MODES}."
            )
        if isinstance(canvas_multiple, bool) or not isinstance(canvas_multiple, int) or canvas_multiple < 1:
            raise ValueError(f"canvas_multiple must be an integer >= 1, got {canvas_multiple!r}.")
        if spatial_compression is not None:
            if (
                isinstance(spatial_compression, bool)
                or not isinstance(spatial_compression, int)
                or spatial_compression < 1
            ):
                raise ValueError(
                    f"spatial_compression must be an integer >= 1, got {spatial_compression!r}."
                )

        self.scale_by = scale_f
        self.mode = mode
        self.canvas_multiple = canvas_multiple
        self.spatial_compression = spatial_compression
        self.antialias = bool(antialias)

    def _resolve_spatial_compression(
        self,
        in_h: int,
        in_w: int,
        meta: dict[str, Any],
    ) -> int | None:
        compression = self.spatial_compression if self.spatial_compression is not None else meta.get("spatial_compression")
        if compression is None:
            prev_h = meta.get("prev_height")
            prev_w = meta.get("prev_width")
            if (
                isinstance(prev_h, int)
                and not isinstance(prev_h, bool)
                and isinstance(prev_w, int)
                and not isinstance(prev_w, bool)
                and prev_h > 0
                and prev_w > 0
                and in_h > 0
                and in_w > 0
                and prev_h % in_h == 0
                and prev_w % in_w == 0
                and (prev_h // in_h) == (prev_w // in_w)
            ):
                compression = prev_h // in_h

        if isinstance(compression, int) and not isinstance(compression, bool) and compression >= 1:
            return compression
        return None

    def _compute_target_hw(
        self,
        in_h: int,
        in_w: int,
        meta: dict[str, Any],
        *,
        target_height: int | None = None,
        target_width: int | None = None,
    ) -> tuple[int, int]:
        if (target_height is None) != (target_width is None):
            raise ValueError(
                "target_height and target_width must both be provided or both be None."
            )

        compression = self._resolve_spatial_compression(in_h, in_w, meta)

        if target_height is not None and target_width is not None:
            for axis, val in (("target_height", target_height), ("target_width", target_width)):
                if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                    raise ValueError(f"{axis} must be a positive integer, got {val!r}.")
            if compression is not None:
                if target_height % compression != 0 or target_width % compression != 0:
                    raise ValueError(
                        f"target_height={target_height} and target_width={target_width} must be "
                        f"divisible by spatial_compression={compression}."
                    )
                return target_height // compression, target_width // compression
            return int(target_height), int(target_width)

        if compression is not None:
            lat_mult = max(1, math.lcm(self.canvas_multiple, compression) // compression)
        else:
            lat_mult = self.canvas_multiple

        out_h = _snap_to_multiple(in_h * self.scale_by, lat_mult)
        out_w = _snap_to_multiple(in_w * self.scale_by, lat_mult)
        return out_h, out_w

    def __call__(
        self,
        bundle: LatentBundle,
        *,
        target_height: int | None = None,
        target_width: int | None = None,
        **kwargs: Any,
    ) -> LatentBundle:
        del kwargs
        tensor = bundle.video_or_image
        if not isinstance(tensor, torch.Tensor) or tensor.ndim not in (4, 5):
            raise ValueError(
                "InterpolateLatentUpscaler requires a 4D [B,C,H,W] or 5D [B,C,F,H,W] tensor."
            )

        orig_dtype = tensor.dtype
        work = tensor.to(dtype=torch.float32) if orig_dtype in (torch.bfloat16, torch.float16) else tensor

        if work.ndim == 4:
            in_h, in_w = int(work.shape[-2]), int(work.shape[-1])
            out_h, out_w = self._compute_target_hw(
                in_h,
                in_w,
                bundle.meta,
                target_height=target_height,
                target_width=target_width,
            )
            if self.mode == "bislerp":
                upscaled = _bislerp_2d(work, out_w, out_h)
            else:
                interp_kwargs: dict[str, Any] = {"size": (out_h, out_w), "mode": self.mode}
                if self.mode in _ALIGN_CORNERS_MODES:
                    interp_kwargs["align_corners"] = False
                if self.antialias and self.mode in ("bilinear", "bicubic"):
                    interp_kwargs["antialias"] = True
                upscaled = F.interpolate(work, **interp_kwargs)
        else:
            bsz, channels, frames, in_h, in_w = work.shape
            out_h, out_w = self._compute_target_hw(
                int(in_h),
                int(in_w),
                bundle.meta,
                target_height=target_height,
                target_width=target_width,
            )
            if self.mode == "bislerp":
                upscaled = _bislerp_2d(work, out_w, out_h)
            elif self.mode == "trilinear":
                upscaled = F.interpolate(
                    work,
                    size=(int(frames), out_h, out_w),
                    mode="trilinear",
                    align_corners=False,
                )
            else:
                flat = work.permute(0, 2, 1, 3, 4).reshape(bsz * frames, channels, in_h, in_w)
                interp_kwargs = {"size": (out_h, out_w), "mode": self.mode}
                if self.mode in _ALIGN_CORNERS_MODES:
                    interp_kwargs["align_corners"] = False
                if self.antialias and self.mode in ("bilinear", "bicubic"):
                    interp_kwargs["antialias"] = True
                flat_up = F.interpolate(flat, **interp_kwargs)
                upscaled = flat_up.reshape(bsz, frames, channels, out_h, out_w).permute(0, 2, 1, 3, 4)

        upscaled = upscaled.to(dtype=orig_dtype)
        new_meta = dict(bundle.meta)
        new_meta["reference_latent"] = tensor
        return LatentBundle(video_or_image=upscaled, audio=bundle.audio, meta=new_meta)


class _VideoOnlyUpscaler:
    """Wrapper ensuring an inner upscaler modifies only the visual latent stream."""

    def __init__(self, inner: LatentUpscaler) -> None:
        if not callable(inner):
            raise TypeError(f"inner upscaler must be callable, got {type(inner).__name__}.")
        self._inner = inner

    def __call__(
        self,
        bundle: LatentBundle,
        *,
        target_height: int | None = None,
        target_width: int | None = None,
        **kwargs: Any,
    ) -> LatentBundle:
        visual_only = LatentBundle(
            video_or_image=bundle.video_or_image,
            audio=None,
            meta=dict(bundle.meta),
        )
        upscaled = self._inner(
            visual_only,
            target_height=target_height,
            target_width=target_width,
            **kwargs,
        )
        return LatentBundle(
            video_or_image=upscaled.video_or_image,
            audio=bundle.audio,
            meta=dict(upscaled.meta),
        )


def video_only_upscaler(inner: LatentUpscaler) -> LatentUpscaler:
    """Wrap ``inner`` so that ``bundle.audio`` is preserved byte-for-byte."""
    return _VideoOnlyUpscaler(inner)
