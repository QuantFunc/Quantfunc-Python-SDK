"""L2 Open-H3-Regenerate native sharp-branch, ROI, and upscaler runtime bridge."""

from __future__ import annotations

import ctypes
import os
from collections.abc import Mapping
from typing import Any

import torch

from quantfunc.core.config import AuthConfig, sync_native_auth_config
from quantfunc.native import handle as _handle
from quantfunc.native import loader as _loader
from quantfunc.native.capi import (
    QF_DTYPE_BF16,
    QF_DTYPE_FP16,
    QF_DTYPE_FP32,
    QF_UPSCALER_FLAG_INPUT_IS_HOST,
    QF_UPSCALER_FLAG_OUTPUT_IS_HOST,
    QFStepRoi,
)

MIN_OPENH3_REGEN_ENGINE_VERSION: tuple[int, int, int] = _handle.MIN_ENGINE_VERSION_FOR_V028_FEATURES
_CUDA_STREAM_LEGACY: int = 1


def bind_openh3_regen_capi(lib: Any) -> bool:
    """Bind ABI v17 #64..#73 symbols via L0 loader."""
    return _loader.bind_optional_openh3_regen(lib)


def assert_openh3_regen_engine_version(lib: Any) -> None:
    """Fail-closed unless effective engine version >= 0.0.28 and binds #64..#73 symbols."""
    eff_ver = _loader.resolve_effective_engine_version(lib)
    if eff_ver is None or eff_ver < MIN_OPENH3_REGEN_ENGINE_VERSION:
        ver_desc = _loader.describe_engine_version(lib, eff_ver)
        min_str = ".".join(str(x) for x in MIN_OPENH3_REGEN_ENGINE_VERSION)
        raise RuntimeError(f"Open-H3-Regenerate requires QuantFunc Engine >= {min_str}, found {ver_desc}.")
    if not bind_openh3_regen_capi(lib):
        raise RuntimeError("QuantFunc Engine library is missing Open-H3-Regenerate ABI v17 symbols (#64..#73).")


def make_step_roi(
    *,
    full_ph: int,
    full_pw: int,
    target_patch_y0: int = 0,
    target_patch_x0: int = 0,
    ref_patch_y0: int = -1,
    ref_patch_x0: int = -1,
    ref_patch_h: int = 0,
    ref_patch_w: int = 0,
) -> QFStepRoi:
    """Construct an initialized ``QFStepRoi`` covering target/reference patch coordinates."""
    return QFStepRoi(
        struct_size=ctypes.sizeof(QFStepRoi),
        target_patch_y0=int(target_patch_y0),
        target_patch_x0=int(target_patch_x0),
        target_full_ph=int(full_ph),
        target_full_pw=int(full_pw),
        ref_patch_y0=int(ref_patch_y0),
        ref_patch_x0=int(ref_patch_x0),
        ref_patch_h=int(ref_patch_h),
        ref_patch_w=int(ref_patch_w),
    )


class QuantFuncOpenH3SharpRuntime:
    """L2 native engine runtime adapter encapsulating Open-H3-Regenerate C-API calls (#64..#73)."""

    def __init__(
        self,
        *,
        transformer: Any = None,
        explicit_lib: Any = None,
        dev_id: int = 0,
        skip_autoload: bool = False,
    ) -> None:
        eff_lib = (
            explicit_lib
            if explicit_lib is not None
            else (
                getattr(getattr(transformer, "_handle", None), "lib", None)
                or getattr(transformer, "_lib", None)
            )
        )
        self._lib_load_error: Exception | None = getattr(transformer, "_lib_load_error", None)
        if eff_lib is None and not skip_autoload:
            eff_lib, self._lib_load_error = _loader.try_load_lib(device_id=int(dev_id))
        self.lib = eff_lib

    def ensure_lib(self, *, transformer: Any = None, dev_id: int = 0) -> Any:
        if self.lib is None and transformer is not None:
            self.lib = (
                getattr(getattr(transformer, "_handle", None), "lib", None)
                or getattr(transformer, "_lib", None)
            )
        if self.lib is None:
            self.lib, load_exc = _loader.try_load_lib(device_id=int(dev_id))
            err = load_exc or self._lib_load_error
            if self.lib is None:
                detail = f" ({err})" if err is not None else ""
                raise RuntimeError(
                    f"QuantFunc Engine (>= 0.0.28) native handle is required for Open-H3-Regenerate{detail}"
                ) from err
        assert_openh3_regen_engine_version(self.lib)
        return self.lib

    def requires_device_ptrs(self) -> bool:
        return isinstance(self.lib, ctypes.CDLL) or bool(getattr(self.lib, "_qf_requires_device_ptrs", False))

    def set_step_roi(self, transformer: Any, xfm_ptr: Any, roi: QFStepRoi | None) -> None:
        handle = getattr(transformer, "_handle", None) if transformer is not None else None
        if (
            handle is not None
            and callable(getattr(handle, "set_step_roi", None))
            and (roi is not None or getattr(handle, "xfm", None) is not None)
            and callable(getattr(getattr(handle, "lib", None), "qf_xfm_set_step_roi", None))
        ):
            handle.set_step_roi(roi)
        elif self.lib is not None and xfm_ptr is not None:
            fn = getattr(self.lib, "qf_xfm_set_step_roi", None)
            if callable(fn):
                rc = fn(xfm_ptr, ctypes.byref(roi) if roi is not None else None)
                if rc != 0:
                    raise RuntimeError(
                        f"qf_xfm_set_step_roi failed with status {rc}{_loader.last_error_detail(self.lib)}"
                    )

    def set_sharp_branches(
        self,
        transformer: Any,
        xfm_ptr: Any,
        *,
        sharp_model_path: str | None,
        sharp_curve_path: str | None,
        sharp_strength: float,
    ) -> None:
        handle = getattr(transformer, "_handle", None) if transformer is not None else None
        if handle is not None and callable(getattr(handle, "set_sharp_branches", None)):
            handle.set_sharp_branches(
                sharp_model_path,
                sharp_curve_path,
                float(sharp_strength),
            )
            return
        if xfm_ptr is not None and self.lib is not None:
            rc_sharp = int(
                self.lib.qf_xfm_set_sharp_branches(
                    xfm_ptr,
                    os.fsencode(sharp_model_path) if sharp_model_path else None,
                    os.fsencode(sharp_curve_path) if sharp_curve_path else None,
                    ctypes.c_float(float(sharp_strength)),
                )
            )
            if rc_sharp != 0:
                raise RuntimeError(
                    f"qf_xfm_set_sharp_branches failed with status {rc_sharp}"
                    f"{_loader.last_error_detail(self.lib)}"
                )

    def run_native_upscaler(
        self,
        latents: torch.Tensor,
        *,
        weights_path: str,
        device_id: int,
        stage_dev: torch.device,
        lat_h: int,
        lat_w: int,
        sharpness: int,
        tile_mode: str,
        latent_tile_size: int,
        latent_tile_overlap: int,
        up_par: Mapping[str, Any] | None = None,
        license_path: str | None = None,
        auth: AuthConfig | None = None,
        vae: Any = None,
        latents_mean: Any = None,
        latents_std: Any = None,
    ) -> torch.Tensor:
        if tile_mode not in ("auto", "tiled", "full"):
            raise ValueError(f"Unsupported tile_mode {tile_mode!r}; expected ('auto', 'tiled', 'full')")
        if tile_mode != "full":
            if (
                isinstance(latent_tile_size, bool)
                or not isinstance(latent_tile_size, int)
                or latent_tile_size <= 0
            ):
                raise ValueError(
                    f"latent_tile_size must be a positive integer for tile_mode={tile_mode!r}, got {latent_tile_size!r}"
                )
            if (
                isinstance(latent_tile_overlap, bool)
                or not isinstance(latent_tile_overlap, int)
                or latent_tile_overlap < 0
                or latent_tile_overlap >= latent_tile_size
            ):
                raise ValueError(
                    f"latent_tile_overlap ({latent_tile_overlap!r}) must be in [0, {latent_tile_size}) "
                    f"for tile_mode={tile_mode!r}"
                )
        from types import SimpleNamespace  # noqa: PLC0415

        from quantfunc.core._vae_latent_norm import (  # noqa: PLC0415
            scale_vae_latents,
            unscale_vae_latents,
        )
        from quantfunc.models.upscalers.h3_latent_upscaler import (  # noqa: PLC0415
            resolve_h3_upscaler_norm_stats_cpu,
        )

        if not torch.is_tensor(latents) or not latents.is_floating_point():
            raise ValueError(
                f"OpenH3Upscaler: input video latent must be a floating-point tensor, "
                f"got {getattr(latents, 'dtype', type(latents).__name__)}."
            )
        b, c, t, in_h, in_w = (int(v) for v in latents.shape)
        if not bool(torch.isfinite(latents).all()):
            raise ValueError("OpenH3Upscaler: input video latent contains NaN or Inf values.")
        tgt_h, tgt_w = int(lat_h), int(lat_w)
        if in_h <= 0 or in_w <= 0 or tgt_h <= 0 or tgt_w <= 0:
            raise ValueError(
                f"OpenH3Upscaler: spatial dims must be > 0, got ({in_h}, {in_w}) -> ({tgt_h}, {tgt_w})"
            )
        # LatentResizer3D scale_embed MLP is unbounded past ~3x; cascade <=3x hops (max 4 hops).
        max_single_hop_scale = 3.0
        max_cascade_hops = 4
        hop_targets: list[tuple[int, int]] = []
        cur_h, cur_w = in_h, in_w
        while max(tgt_h / float(cur_h), tgt_w / float(cur_w)) > max_single_hop_scale:
            if len(hop_targets) >= max_cascade_hops - 1:
                raise ValueError(
                    f"OpenH3Upscaler: upscale factor ({in_h}x{in_w} -> {tgt_h}x{tgt_w}) "
                    f"exceeds safe {max_cascade_hops}-hop <= {max_single_hop_scale:.1f}x cascade limit."
                )
            next_h = min(tgt_h, max(cur_h + 1, cur_h * 2))
            next_w = min(tgt_w, max(cur_w + 1, cur_w * 2))
            hop_targets.append((next_h, next_w))
            cur_h, cur_w = next_h, next_w
        hop_targets.append((tgt_h, tgt_w))
        mean_cpu, std_cpu = resolve_h3_upscaler_norm_stats_cpu(
            c,
            latents_mean=latents_mean,
            latents_std=latents_std,
            vae=vae,
            label="OpenH3Upscaler",
        )
        resolved_stats_obj = SimpleNamespace(
            latents_mean=mean_cpu.view(-1),
            latents_std=std_cpu.view(-1),
        )
        up_cfg: dict[str, Any] = {"offload_mode": "auto"}
        if up_par is not None:
            up_cfg["parallel"] = dict(up_par)
        if license_path is not None:
            up_cfg["license_path"] = license_path
        sync_native_auth_config(self.lib, auth, device_id=int(device_id))
        up_handle = _handle.NativeUpscalerHandle.create(
            self.lib,
            weights_path=weights_path,
            device_id=int(device_id),
            config_json=up_cfg,
        )
        try:
            lat_src = latents if latents.device == stage_dev else latents.to(device=stage_dev)
            dt_map = {torch.float32: QF_DTYPE_FP32, torch.float16: QF_DTYPE_FP16, torch.bfloat16: QF_DTYPE_BF16}
            out_dt = lat_src.dtype if lat_src.dtype in dt_map else torch.float32
            lat_typed = lat_src if lat_src.dtype == out_dt else lat_src.to(dtype=out_dt)
            lat_in_c = scale_vae_latents(resolved_stats_obj, lat_typed).contiguous()
            if not bool(torch.isfinite(lat_in_c).all()):
                raise RuntimeError("OpenH3 native upscaler scaled input latents contain NaN/Inf")
            qf_dt = dt_map[out_dt]

            hop_in = lat_in_c
            cur_in_h, cur_in_w = in_h, in_w
            up_lat = hop_in
            for hop_h, hop_w in hop_targets:
                up_lat = torch.empty((b, c, t, hop_h, hop_w), dtype=out_dt, device=stage_dev)
                rp = up_handle.new_run_params()
                rp.latent_in = int(hop_in.data_ptr())
                rp.latent_in_bytes = int(hop_in.numel() * hop_in.element_size())
                rp.latent_out = int(up_lat.data_ptr())
                rp.latent_out_capacity = int(up_lat.numel() * up_lat.element_size())
                rp.in_dims = (ctypes.c_int32 * 5)(b, c, t, cur_in_h, cur_in_w)
                rp.target_latent_t = t
                rp.target_latent_h = hop_h
                rp.target_latent_w = hop_w
                rp.scale_override = 0.0
                rp.in_dtype = int(qf_dt)
                rp.out_dtype = int(qf_dt)
                rp.sharpness = int(sharpness)
                rp.tile_h = int(latent_tile_size) if tile_mode != "full" else 0
                rp.tile_w = int(latent_tile_size) if tile_mode != "full" else 0
                rp.tile_overlap = int(latent_tile_overlap) if tile_mode != "full" else 0
                rp.chunk_t = 0
                flags = 0
                if not hop_in.is_cuda:
                    flags |= QF_UPSCALER_FLAG_INPUT_IS_HOST
                if not up_lat.is_cuda:
                    flags |= QF_UPSCALER_FLAG_OUTPUT_IS_HOST
                rp.flags = int(flags)
                if hop_in.is_cuda and torch.cuda.is_available():
                    raw_stream = int(torch.cuda.current_stream(hop_in.device).cuda_stream)
                    rp.producer_stream = raw_stream if raw_stream != 0 else _CUDA_STREAM_LEGACY
                else:
                    rp.producer_stream = 0
                rp.options_json = None
                up_handle.run(rp)
                if not bool(torch.isfinite(up_lat).all()):
                    raise RuntimeError("Native Open-H3 upscaler produced non-finite values.")
                hop_in = up_lat.contiguous()
                cur_in_h, cur_in_w = hop_h, hop_w
            unscaled = unscale_vae_latents(resolved_stats_obj, up_lat).contiguous()
            if not bool(torch.isfinite(unscaled).all()):
                raise RuntimeError("Native Open-H3 upscaler produced non-finite values.")
            return unscaled
        finally:
            up_handle.destroy()


class _OpenH3NativeRuntimeCompatMixin:
    """L2 compatibility mixin forwarding legacy ``_lib`` inspection to ``_runtime``."""

    _runtime: QuantFuncOpenH3SharpRuntime

    @property
    def _lib(self) -> Any:
        return self._runtime.lib

    @_lib.setter
    def _lib(self, value: Any) -> None:
        self._runtime.lib = value


__all__ = [
    "MIN_OPENH3_REGEN_ENGINE_VERSION",
    "QuantFuncOpenH3SharpRuntime",
    "_OpenH3NativeRuntimeCompatMixin",
    "assert_openh3_regen_engine_version",
    "bind_openh3_regen_capi",
    "make_step_roi",
]
