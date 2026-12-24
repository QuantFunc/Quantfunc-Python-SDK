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


def make_step_roi(*, full_ph: int, full_pw: int) -> QFStepRoi:
    """Construct an initialized ``QFStepRoi`` covering full-frame patch coordinates."""
    return QFStepRoi(
        struct_size=ctypes.sizeof(QFStepRoi),
        target_patch_y0=0,
        target_patch_x0=0,
        target_full_ph=int(full_ph),
        target_full_pw=int(full_pw),
        ref_patch_y0=-1,
        ref_patch_x0=-1,
        ref_patch_h=0,
        ref_patch_w=0,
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
        sharp_model_path: str,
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
                    os.fsencode(sharp_model_path),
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
    ) -> torch.Tensor:
        b, c, t, in_h, in_w = (int(v) for v in latents.shape)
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
            lat_in_c = (
                latents if latents.device == stage_dev else latents.to(device=stage_dev)
            ).contiguous()
            dt_map = {torch.float32: QF_DTYPE_FP32, torch.float16: QF_DTYPE_FP16, torch.bfloat16: QF_DTYPE_BF16}
            if lat_in_c.dtype not in dt_map:
                lat_in_c = lat_in_c.float()
            qf_dt = dt_map[lat_in_c.dtype]
            up_lat = torch.empty((b, c, t, int(lat_h), int(lat_w)), dtype=lat_in_c.dtype, device=stage_dev)
            rp = up_handle.new_run_params()
            rp.latent_in = int(lat_in_c.data_ptr())
            rp.latent_in_bytes = int(lat_in_c.numel() * lat_in_c.element_size())
            rp.latent_out = int(up_lat.data_ptr())
            rp.latent_out_capacity = int(up_lat.numel() * up_lat.element_size())
            rp.in_dims = (ctypes.c_int32 * 5)(b, c, t, in_h, in_w)
            rp.target_latent_t = t
            rp.target_latent_h = int(lat_h)
            rp.target_latent_w = int(lat_w)
            rp.scale_override = 0.0
            rp.in_dtype = int(qf_dt)
            rp.out_dtype = int(qf_dt)
            rp.sharpness = int(sharpness)
            rp.tile_h = int(latent_tile_size) if tile_mode != "auto" else 0
            rp.tile_w = int(latent_tile_size) if tile_mode != "auto" else 0
            rp.tile_overlap = int(latent_tile_overlap) if tile_mode != "auto" else 0
            rp.chunk_t = 0
            flags = 0
            if not lat_in_c.is_cuda:
                flags |= QF_UPSCALER_FLAG_INPUT_IS_HOST
            if not up_lat.is_cuda:
                flags |= QF_UPSCALER_FLAG_OUTPUT_IS_HOST
            rp.flags = int(flags)
            if lat_in_c.is_cuda and torch.cuda.is_available():
                raw_stream = int(torch.cuda.current_stream(lat_in_c.device).cuda_stream)
                rp.producer_stream = raw_stream if raw_stream != 0 else _CUDA_STREAM_LEGACY
            else:
                rp.producer_stream = 0
            rp.options_json = None
            up_handle.run(rp)
            return up_lat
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
