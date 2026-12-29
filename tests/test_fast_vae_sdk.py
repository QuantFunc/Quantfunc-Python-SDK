"""Pure-CPU unit, boundary, layering, OpSec, and mutation tests for Track D7 Python SDK VAE:
  - quantfunc/models/vae.py (`QuantFuncVAE`, `QuantFuncFastVAE`, `load_vae`, `NativeFastVaeHandle`,
    `LazyNativeFastVaeHandle`, `QFVaeEncodeParams`, `has_native_vae_encode_api`, 4-SM BF16 guard,
    `decode_batch`, provenance hooks, zero double-scaling).

Uses a local `fake_v027_lib` fixture with zero modifications to `tests/conftest.py` or other tracked files.
"""

from __future__ import annotations

import ctypes
import json
import math
import struct
import sys
import types
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
import torch
from conftest import FakeQFLib, _deref, _FakeSym

from quantfunc.models import vae as vae_mod
from quantfunc.models.vae import (
    MIN_ENGINE_VERSION_FAST_VAE,
    QF_VAE_COLOR_RGB_NEG1_1,
    QF_VAE_ENC_FLAG_APPLY_LATENT_NORM,
    QF_VAE_ENC_FLAG_RETURN_MOMENTS,
    AutoencoderKLOutput,
    DecoderOutput,
    LazyNativeFastVaeHandle,
    NativeFastVaeHandle,
    QFVaeEncodeParams,
    QuantFuncFastVAE,
    QuantFuncVAE,
    assert_engine_supports_fast_vae,
    clear_vae_provenance_hooks,
    detect_fast_vae_checkpoint,
    device_supports_native_bf16,
    has_native_vae_encode_api,
    load_vae,
    register_vae_provenance_hook,
    resolve_fast_vae_compute_dtype,
    unregister_vae_provenance_hook,
)
from quantfunc.native import capi
from quantfunc.native.errors import UnsupportedError
from quantfunc.native.loader import has_native_vae_api

REPO_ROOT = Path(__file__).resolve().parent.parent

_DTYPE_BYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}


def _write_safetensors(
    path: Path,
    tensors: dict[str, tuple[str, list[int]]],
    metadata: dict[str, str] | None = None,
    raw_payloads: dict[str, bytes] | None = None,
) -> Path:
    raw_payloads = raw_payloads or {}
    header: dict[str, Any] = {}
    if metadata is not None:
        header["__metadata__"] = metadata
    blob = bytearray()
    for name, (dt, shape) in tensors.items():
        if name in raw_payloads:
            data = raw_payloads[name]
        else:
            numel = 1
            for d in shape:
                numel *= d
            data = b"\x00" * (numel * _DTYPE_BYTES[dt])
        start = len(blob)
        blob.extend(data)
        header[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [start, len(blob)]}
    raw_hdr = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw_hdr)) + raw_hdr + bytes(blob))
    return path


def _flux2_tensors(
    *, with_quant: bool = False, bad_quant_fmt: str | None = None, convrot: bool = False
) -> tuple[dict[str, tuple[str, list[int]]], dict[str, bytes]]:
    t: dict[str, tuple[str, list[int]]] = {
        "bn.running_mean": ("F32", [128]),
        "bn.running_var": ("F32", [128]),
        "post_quant_conv.weight": ("F32", [32, 32, 1, 1]),
        "quant_conv.weight": ("F32", [64, 64, 1, 1]),
        "decoder.conv_in.weight": ("F32", [8, 32, 3, 3]),
        "decoder.conv_out.weight": ("F32", [3, 4, 3, 3]),
        "decoder.up_blocks.0.resnets.0.norm1.weight": ("F32", [8]),
        "decoder.up_blocks.0.resnets.0.conv1.weight": ("F32", [8, 8, 3, 3]),
        "decoder.up_blocks.0.upsamplers.0.conv.weight": ("F32", [8, 8, 3, 3]),
        "decoder.up_blocks.1.upsamplers.0.conv.weight": ("F32", [8, 8, 3, 3]),
        "decoder.up_blocks.2.upsamplers.0.conv.weight": ("F32", [4, 8, 3, 3]),
        "encoder.conv_in.weight": ("F32", [4, 3, 3, 3]),
    }
    raw: dict[str, bytes] = {}
    if with_quant or bad_quant_fmt is not None:
        fmt = bad_quant_fmt if bad_quant_fmt is not None else "int8_tensorwise"
        cq = json.dumps({"format": fmt, "convrot": convrot}).encode("utf-8")
        t["decoder.up_blocks.0.resnets.0.conv1.weight"] = ("I8", [8, 8, 3, 3])
        t["decoder.up_blocks.0.resnets.0.conv1.weight_scale"] = ("F32", [8])
        t["decoder.up_blocks.0.resnets.0.conv1.comfy_quant"] = ("U8", [len(cq)])
        raw["decoder.up_blocks.0.resnets.0.conv1.comfy_quant"] = cq
    return t, raw


def _flux1_tensors() -> dict[str, tuple[str, list[int]]]:
    return {
        "decoder.conv_in.weight": ("F32", [8, 16, 3, 3]),
        "decoder.conv_out.weight": ("F32", [3, 4, 3, 3]),
        "decoder.up.0.block.0.conv1.weight": ("F32", [4, 4, 3, 3]),
        "decoder.up.1.upsample.conv.weight": ("F32", [4, 8, 3, 3]),
        "decoder.up.2.upsample.conv.weight": ("F32", [8, 8, 3, 3]),
        "decoder.up.3.upsample.conv.weight": ("F32", [8, 8, 3, 3]),
        "encoder.conv_in.weight": ("F32", [4, 3, 3, 3]),
    }


def _wan21_tensors(*, diffusers: bool = False, out_ch: int = 3) -> dict[str, tuple[str, list[int]]]:
    if diffusers:
        return {
            "quant_conv.weight": ("BF16", [32, 32, 1, 1, 1]),
            "post_quant_conv.weight": ("BF16", [16, 16, 1, 1, 1]),
            "decoder.conv_in.weight": ("BF16", [8, 16, 3, 3, 3]),
            "decoder.conv_out.weight": ("BF16", [out_ch, 4, 3, 3, 3]),
            "decoder.up_blocks.0.resnets.0.norm1.gamma": ("BF16", [8, 1, 1, 1]),
            "decoder.up_blocks.0.upsamplers.0.resample.1.weight": ("BF16", [4, 8, 3, 3]),
            "decoder.up_blocks.0.upsamplers.0.time_conv.weight": ("BF16", [8, 8, 3, 1, 1]),
            "decoder.up_blocks.1.upsamplers.0.resample.1.weight": ("BF16", [4, 4, 3, 3]),
            "decoder.up_blocks.1.upsamplers.0.time_conv.weight": ("BF16", [8, 4, 3, 1, 1]),
            "decoder.up_blocks.2.upsamplers.0.resample.1.weight": ("BF16", [4, 4, 3, 3]),
            "encoder.conv_in.weight": ("BF16", [4, out_ch, 3, 3, 3]),
        }
    return {
        "conv1.weight": ("BF16", [32, 32, 1, 1, 1]),
        "conv2.weight": ("BF16", [16, 16, 1, 1, 1]),
        "decoder.conv1.weight": ("BF16", [8, 16, 3, 3, 3]),
        "decoder.middle.0.residual.0.gamma": ("BF16", [8, 1, 1, 1]),
        "decoder.upsamples.3.resample.1.weight": ("BF16", [4, 8, 3, 3]),
        "decoder.upsamples.3.time_conv.weight": ("BF16", [8, 8, 3, 1, 1]),
        "decoder.upsamples.7.resample.1.weight": ("BF16", [4, 4, 3, 3]),
        "decoder.upsamples.7.time_conv.weight": ("BF16", [8, 4, 3, 1, 1]),
        "decoder.upsamples.11.resample.1.weight": ("BF16", [4, 4, 3, 3]),
        "decoder.head.2.weight": ("BF16", [out_ch, 4, 3, 3, 3]),
        "encoder.conv1.weight": ("BF16", [4, out_ch, 3, 3, 3]),
    }


def _wan22_ti2v_tensors() -> dict[str, tuple[str, list[int]]]:
    return {
        "conv1.weight": ("F16", [96, 96, 1, 1, 1]),
        "conv2.weight": ("F16", [48, 48, 1, 1, 1]),
        "decoder.conv1.weight": ("F16", [16, 48, 3, 3, 3]),
        "decoder.middle.0.residual.0.gamma": ("F16", [16, 1, 1, 1]),
        "decoder.upsamples.0.upsamples.0.residual.2.weight": ("F16", [16, 16, 3, 3, 3]),
        "decoder.upsamples.0.upsamples.3.resample.1.weight": ("F16", [8, 16, 3, 3]),
        "decoder.upsamples.0.upsamples.3.time_conv.weight": ("F16", [16, 16, 3, 1, 1]),
        "decoder.upsamples.1.upsamples.3.resample.1.weight": ("F16", [8, 8, 3, 3]),
        "decoder.upsamples.1.upsamples.3.time_conv.weight": ("F16", [16, 8, 3, 1, 1]),
        "decoder.upsamples.2.upsamples.3.resample.1.weight": ("F16", [4, 8, 3, 3]),
        "decoder.head.2.weight": ("F16", [12, 4, 3, 3, 3]),
        "encoder.conv1.weight": ("F16", [4, 12, 3, 3, 3]),
    }


def _qwen_image21_tensors() -> dict[str, tuple[str, list[int]]]:
    t: dict[str, tuple[str, list[int]]] = {
        "conv1.weight": ("BF16", [128, 128, 1, 1, 1]),
        "conv2.weight": ("BF16", [64, 64, 1, 1, 1]),
        "decoder.conv1.weight": ("BF16", [16, 64, 1, 3, 3]),
        "decoder.middle.0.residual.0.gamma": ("BF16", [16, 1, 1, 1]),
        "decoder.upsamples.0.upsamples.0.residual.2.weight": ("BF16", [16, 16, 1, 3, 3]),
        "decoder.head.2.weight": ("BF16", [4, 4, 1, 3, 3]),
        "encoder.conv1.weight": ("BF16", [4, 4, 1, 3, 3]),
    }
    for st in range(4):
        t[f"decoder.upsamples.{st}.upsamples.2.resample.1.weight"] = ("BF16", [4, 4, 3, 3])
    t["decoder.upsamples.4.upsamples.0.residual.2.weight"] = ("BF16", [4, 4, 1, 3, 3])
    return t


class FakeV027VaeLib(FakeQFLib):
    """Local strict v0.0.27 53-symbol mock C-API library (zero edits to conftest.py)."""

    def __init__(
        self,
        *,
        version: bytes = b"0.0.27",
        arch_code: int = 89,
        include_vae: bool = True,
        include_vae_encode: bool = True,
        omit_encode_symbol: str | None = None,
        create_rc: int = capi.QF_OK,
        decode_rc: int = capi.QF_OK,
        decode_batch_rc: int = capi.QF_OK,
        encode_rc: int = capi.QF_OK,
        has_encoder_val: int = 1,
        resident_bytes: int = 256 << 20,
    ) -> None:
        super().__init__(include_vae_encode=False)
        self._version_bytes = version
        self.arch_code = int(arch_code)
        self.create_rc = int(create_rc)
        self.decode_rc = int(decode_rc)
        self.decode_batch_rc = int(decode_batch_rc)
        self.encode_rc = int(encode_rc)
        self.has_encoder_val = int(has_encoder_val)
        self.initial_resident_bytes = int(resident_bytes)
        self._next_vae_id = 0x80001
        self.vae_handles: dict[int, dict[str, Any]] = {}
        self.created_records: list[dict[str, Any]] = []
        self.query_records: list[dict[str, Any]] = []
        self.decode_records: list[dict[str, Any]] = []
        self.batch_records: list[dict[str, Any]] = []
        self.encode_records: list[dict[str, Any]] = []
        self.unload_records: list[tuple[int, int]] = []
        self.destroyed_handles: list[int] = []

        self.qf_version = _FakeSym(lambda: self._version_bytes)
        self.qf_device_query_caps = _FakeSym(self._impl_query_caps)

        if include_vae:
            for name, _, _ in capi._OPTIONAL_VAE_CAPI_SIGNATURES:
                setattr(self, name, _FakeSym(self._make_vae_impl(name)))

        if include_vae_encode:
            for name, _, _ in capi._OPTIONAL_VAE_ENCODE_CAPI_SIGNATURES:
                if name == omit_encode_symbol:
                    continue
                setattr(self, name, _FakeSym(self._make_enc_impl(name)))

    def _impl_query_caps(self, dev_id: int, caps_ptr: Any) -> int:
        caps = _deref(caps_ptr)
        caps.device_id = int(dev_id)
        caps.arch_code = self.arch_code
        return capi.QF_OK

    def _make_vae_impl(self, name: str) -> Any:
        if name == "qf_default_vae_create_params":
            return lambda: capi.QFVaeCreateParams(struct_size=ctypes.sizeof(capi.QFVaeCreateParams))
        if name == "qf_default_vae_decode_params":
            return lambda: capi.QFVaeDecodeParams(struct_size=ctypes.sizeof(capi.QFVaeDecodeParams))
        if name == "qf_default_vae_decode_batch_params":
            def _def_bp() -> capi.QFVaeDecodeBatchParams:
                p = capi.QFVaeDecodeBatchParams(struct_size=ctypes.sizeof(capi.QFVaeDecodeBatchParams))
                p.base.struct_size = ctypes.sizeof(capi.QFVaeDecodeParams)
                return p
            return _def_bp
        if name == "qf_vae_estimate_vram":
            return self._impl_estimate
        if name == "qf_vae_create":
            return self._impl_create
        if name == "qf_vae_destroy":
            return self._impl_destroy
        if name == "qf_vae_query_output_shape":
            return self._impl_query_out
        if name == "qf_vae_decode":
            return self._impl_decode
        if name == "qf_vae_decode_batch":
            return self._impl_decode_batch
        if name == "qf_vae_unload_vram":
            return self._impl_unload
        if name == "qf_vae_resident_vram_bytes":
            return self._impl_resident
        raise AssertionError(f"Unexpected VAE symbol: {name}")

    def _make_enc_impl(self, name: str) -> Any:
        if name == "qf_default_vae_encode_params":
            return lambda: QFVaeEncodeParams(struct_size=ctypes.sizeof(QFVaeEncodeParams))
        if name == "qf_vae_has_encoder":
            return self._impl_has_encoder
        if name == "qf_vae_query_encode_output_shape":
            return self._impl_query_enc_out
        if name == "qf_vae_encode":
            return self._impl_encode
        raise AssertionError(f"Unexpected encode symbol: {name}")

    def _impl_estimate(self, _p: Any, est_ptr: Any) -> int:
        est = _deref(est_ptr)
        est.resident_weight_bytes = self.initial_resident_bytes
        est.min_offload_bytes = self.initial_resident_bytes >> 2
        est.working_set_floor_bytes = 64 << 20
        est.recommended_offload_mode = 0
        return capi.QF_OK

    def _impl_create(self, p_ptr: Any, out_ptr: Any) -> int:
        p = _deref(p_ptr)
        cfg = json.loads(p.config_json.decode("utf-8")) if p.config_json else {}
        wpath = p.weights_path.decode("utf-8") if p.weights_path else ""
        self.created_records.append({"weights_path": wpath, "device_id": int(p.device_id), "cfg": cfg})
        if self.create_rc != capi.QF_OK:
            return self.create_rc
        info = detect_fast_vae_checkpoint(wpath)
        hid = self._next_vae_id
        self._next_vae_id += 1
        self.vae_handles[hid] = {"info": info, "device_id": int(p.device_id), "resident": self.initial_resident_bytes}
        _deref(out_ptr).value = hid
        return capi.QF_OK

    def _impl_destroy(self, handle: Any) -> None:
        hid = int(getattr(handle, "value", handle))
        self.destroyed_handles.append(hid)
        self.vae_handles.pop(hid, None)

    def _impl_resident(self, handle: Any, out_ptr: Any) -> int:
        hid = int(getattr(handle, "value", handle))
        st = self.vae_handles.get(hid)
        _deref(out_ptr).value = 0 if st is None else int(st["resident"])
        return capi.QF_OK

    def _impl_unload(self, handle: Any, req_bytes: int, freed_ptr: Any) -> int:
        hid = int(getattr(handle, "value", handle))
        self.unload_records.append((hid, int(req_bytes)))
        st = self.vae_handles.get(hid)
        if st is None:
            _deref(freed_ptr).value = 0
            return capi.QF_OK
        freed = min(int(st["resident"]), int(req_bytes))
        st["resident"] -= freed
        _deref(freed_ptr).value = freed
        return capi.QF_OK

    def _impl_query_out(self, handle: Any, p_ptr: Any, out_dims: Any, out_bytes_ptr: Any) -> int:
        hid = int(getattr(handle, "value", handle))
        p = _deref(p_ptr)
        if int(p.color_space) == QF_VAE_COLOR_RGB_NEG1_1:
            return capi.QF_ERR_INVALID_ARG
        info = self.vae_handles[hid]["info"]
        raw_opts = bytes(p.options_json) if p.options_json else None
        parsed_opts = json.loads(raw_opts.decode("utf-8")) if raw_opts else None
        self.query_records.append(
            {
                "handle": hid,
                "dims": tuple(int(p.dims[i]) for i in range(5)),
                "flags": int(p.flags),
                "options_json": parsed_opts,
            }
        )
        if info.family == "ltx25_video_na" and isinstance(parsed_opts, dict) and "decode_timestep" in parsed_opts:
            return capi.QF_ERR_INVALID_ARG
        b, _c, t, h, w = (int(p.dims[i]) for i in range(5))
        r_s = info.spatial_compression_ratio
        r_t = info.temporal_compression_ratio
        f_out = 1 if r_t == 1 else max(1, (t - 1) * r_t + 1)
        dims = (b, info.out_channels, f_out, h * r_s, w * r_s)
        for i, d in enumerate(dims):
            out_dims[i] = d
        eb = {0: 4, 1: 2, 2: 2, 9: 1}.get(int(p.out_dtype), 4)
        _deref(out_bytes_ptr).value = dims[0] * dims[1] * dims[2] * dims[3] * dims[4] * eb
        return capi.QF_OK

    def _impl_decode(self, handle: Any, p_ptr: Any) -> int:
        hid = int(getattr(handle, "value", handle))
        p = _deref(p_ptr)
        if int(p.color_space) == QF_VAE_COLOR_RGB_NEG1_1:
            return capi.QF_ERR_INVALID_ARG
        info = self.vae_handles[hid]["info"]
        raw_opts = bytes(p.options_json) if p.options_json else None
        parsed_opts = json.loads(raw_opts.decode("utf-8")) if raw_opts else None
        if info.family == "ltx25_video_na" and isinstance(parsed_opts, dict) and "decode_timestep" in parsed_opts:
            return capi.QF_ERR_INVALID_ARG
        self.decode_records.append(
            {
                "handle": hid,
                "dims": tuple(int(p.dims[i]) for i in range(5)),
                "color_space": int(p.color_space),
                "flags": int(p.flags),
                "tile_h": int(p.tile_h),
                "tile_w": int(p.tile_w),
                "tile_overlap": int(p.tile_overlap),
                "tile_t": int(p.tile_t),
                "options_json": parsed_opts,
            }
        )
        return self.decode_rc

    def _impl_decode_batch(self, handle: Any, bp_ptr: Any) -> int:
        hid = int(getattr(handle, "value", handle))
        bp = _deref(bp_ptr)
        if int(bp.base.color_space) == QF_VAE_COLOR_RGB_NEG1_1:
            return capi.QF_ERR_INVALID_ARG
        self.batch_records.append(
            {
                "handle": hid,
                "num_items": int(bp.num_items),
                "base_dims": tuple(int(bp.base.dims[i]) for i in range(5)),
                "color_space": int(bp.base.color_space),
                "flags": int(bp.base.flags),
            }
        )
        return self.decode_batch_rc

    def _impl_has_encoder(self, _handle: Any, out_ptr: Any) -> int:
        _deref(out_ptr).value = self.has_encoder_val
        return capi.QF_OK

    def _impl_query_enc_out(self, handle: Any, p_ptr: Any, out_dims: Any, out_bytes_ptr: Any) -> int:
        hid = int(getattr(handle, "value", handle))
        p = _deref(p_ptr)
        info = self.vae_handles[hid]["info"]
        b, _c, f_in, h_in, w_in = (int(p.dims[i]) for i in range(5))
        r_s = info.spatial_compression_ratio
        r_t = info.temporal_compression_ratio
        t_lat = 1 if r_t == 1 else (1 + max(0, f_in - 1) // r_t)
        out_c = 2 * info.latent_channels if (int(p.flags) & QF_VAE_ENC_FLAG_RETURN_MOMENTS) else info.latent_channels
        dims = (b, out_c, t_lat, h_in // r_s, w_in // r_s)
        for i, d in enumerate(dims):
            out_dims[i] = d
        eb = {0: 4, 1: 2, 2: 2}.get(int(p.out_dtype), 4)
        _deref(out_bytes_ptr).value = dims[0] * dims[1] * dims[2] * dims[3] * dims[4] * eb
        return capi.QF_OK

    def _impl_encode(self, handle: Any, p_ptr: Any) -> int:
        hid = int(getattr(handle, "value", handle))
        p = _deref(p_ptr)
        self.encode_records.append(
            {
                "handle": hid,
                "dims": tuple(int(p.dims[i]) for i in range(5)),
                "color_space": int(p.color_space),
                "flags": int(p.flags),
                "tile_h": int(p.tile_h),
                "tile_w": int(p.tile_w),
                "tile_overlap": int(p.tile_overlap),
            }
        )
        return self.encode_rc


@pytest.fixture
def fake_v027_lib() -> FakeV027VaeLib:
    return FakeV027VaeLib(version=b"0.0.27", arch_code=89)


@pytest.fixture(autouse=True)
def _reset_provenance_hooks():
    clear_vae_provenance_hooks()
    yield
    clear_vae_provenance_hooks()


# -- L0 encode bindings & >= 0.0.27 version gate ------------------------------


def test_capi_encode_bindings_and_version_gate(fake_v027_lib: FakeV027VaeLib) -> None:
    assert has_native_vae_api(fake_v027_lib) is True
    assert has_native_vae_encode_api(fake_v027_lib) is True
    assert MIN_ENGINE_VERSION_FAST_VAE == (0, 0, 27)
    assert_engine_supports_fast_vae(fake_v027_lib)

    # Struct matches C-API verbatim
    assert [f[0] for f in QFVaeEncodeParams._fields_] == [
        "struct_size",
        "pixels_in",
        "latent_out",
        "latent_out_capacity",
        "dims",
        "pixels_dtype",
        "out_dtype",
        "in_layout",
        "color_space",
        "flags",
        "tile_h",
        "tile_w",
        "tile_overlap",
        "producer_stream",
        "options_json",
    ]

    # Legacy 37-sym lib (no encode symbols) keeps has_native_vae_api()==True
    lib_37 = FakeV027VaeLib(version=b"0.0.26", include_vae_encode=False)
    assert has_native_vae_api(lib_37) is True
    assert has_native_vae_encode_api(lib_37) is False

    # Partial missing encode symbol returns False
    lib_40 = FakeV027VaeLib(version=b"0.0.27", omit_encode_symbol="qf_vae_query_encode_output_shape")
    assert has_native_vae_encode_api(lib_40) is False

    # Version gate rejects < 0.0.27, legacy -pc, and malformed
    for bad_ver in (b"0.0.26", b"0.0.25", b"0.0.27-pc", b"not-a-version", b""):
        bad_lib = FakeV027VaeLib(version=bad_ver)
        with pytest.raises(UnsupportedError):
            assert_engine_supports_fast_vae(bad_lib)


# -- Checkpoint detection, Tier 1 int8_tensorwise, and rejection matrix -------


def test_detect_all_families_quant_and_rejections(tmp_path: Path) -> None:
    t_f2, r_f2 = _flux2_tensors()
    s_f2 = detect_fast_vae_checkpoint(_write_safetensors(tmp_path / "f2.safetensors", t_f2, raw_payloads=r_f2))
    assert (s_f2.family, s_f2.arch, s_f2.latent_channels, s_f2.spatial_compression_ratio, s_f2.has_bn) == (
        "autoencoder_kl_2d",
        "flux2_kl2d",
        128,
        16,
        True,
    )

    # Valid Tier 1 int8_tensorwise (convrot=false)
    t_f2q, r_f2q = _flux2_tensors(with_quant=True)
    s_f2q = detect_fast_vae_checkpoint(_write_safetensors(tmp_path / "f2q.safetensors", t_f2q, raw_payloads=r_f2q))
    assert s_f2q.quant == "int8_tensorwise"

    # Reject deprecated format name and convrot=True on Conv-ResNet
    t_badf, r_badf = _flux2_tensors(bad_quant_fmt="int8_per_channel_conv")
    with pytest.raises(ValueError, match="unsupported quantization format"):
        detect_fast_vae_checkpoint(_write_safetensors(tmp_path / "badfmt.safetensors", t_badf, raw_payloads=r_badf))

    t_badcr, r_badcr = _flux2_tensors(with_quant=True, convrot=True)
    with pytest.raises(ValueError, match="convrot must be false"):
        detect_fast_vae_checkpoint(_write_safetensors(tmp_path / "badcr.safetensors", t_badcr, raw_payloads=r_badcr))

    # FLUX.1, Wan 2.1, Diffusers Wan 4ch RGBA, Wan 2.2 TI2V 48ch, Qwen-Image 2.1 64ch RGBA
    s_f1 = detect_fast_vae_checkpoint(_write_safetensors(tmp_path / "f1.safetensors", _flux1_tensors()))
    assert (s_f1.arch, s_f1.latent_channels, s_f1.spatial_compression_ratio) == ("flux1_kl2d", 16, 8)

    s_w21 = detect_fast_vae_checkpoint(_write_safetensors(tmp_path / "w21.safetensors", _wan21_tensors()))
    assert (s_w21.arch, s_w21.latent_channels, s_w21.temporal_compression_ratio, s_w21.truncates_unaligned_video_frames) == (
        "wan21_causal3d",
        16,
        4,
        True,
    )

    s_ql = detect_fast_vae_checkpoint(
        _write_safetensors(tmp_path / "ql.safetensors", _wan21_tensors(diffusers=True, out_ch=4))
    )
    assert (s_ql.arch, s_ql.key_style, s_ql.out_channels, s_ql.pad_channel_value) == (
        "wan21_causal3d",
        "diffusers_wan",
        4,
        1.0,
    )

    s_w22 = detect_fast_vae_checkpoint(_write_safetensors(tmp_path / "w22.safetensors", _wan22_ti2v_tensors()))
    assert (s_w22.arch, s_w22.latent_channels, s_w22.patch_size, s_w22.spatial_compression_ratio) == (
        "wan22_ti2v_causal3d",
        48,
        2,
        16,
    )

    s_q21 = detect_fast_vae_checkpoint(_write_safetensors(tmp_path / "q21.safetensors", _qwen_image21_tensors()))
    assert (
        s_q21.arch,
        s_q21.latent_channels,
        s_q21.out_channels,
        s_q21.spatial_compression_ratio,
        s_q21.temporal_compression_ratio,
        s_q21.pad_channel_value,
        s_q21.truncates_unaligned_video_frames,
    ) == ("qwen_image21_causal3d", 64, 4, 16, 1, 1.0, False)

    s_ltx = detect_fast_vae_checkpoint(
        _write_safetensors(
            tmp_path / "ltx_vid.safetensors",
            {"decoder.conv_in_x_t.weight": ("BF16", [8, 4])},
        )
    )
    assert (s_ltx.family, s_ltx.arch) == ("ltx25_video_na", "ltx25_video_na")

    # Rejection matrix
    for name, tensors, code in (
        ("fp8.safetensors", {"decoder.conv1.weight": ("F8_E4M3", [8, 16, 3, 3, 3])}, "VF_REJ_FP8"),
        ("aud.safetensors", {"pre_block.attn.zero_k_bias": ("F32", [8])}, "VF_REJ_AUD"),
        ("cog.safetensors", {"decoder.conv_in.conv.weight": ("F16", [512, 16, 3, 3, 3])}, "VF_REJ_COG"),
        ("seedvr2.safetensors", {"decoder.up_blocks.2.upsamplers.0.upscale_conv.weight": ("F32", [4, 4, 3, 3])}, "VF_REJ_SEEDVR2"),
        ("svd.safetensors", {"decoder.mid.block_1.mix_factor": ("F32", [1])}, "VF_REJ_SVD"),
        ("hv64.safetensors", {"decoder.conv_in.weight": ("BF16", [8, 64, 3, 3])}, "VF_REJ_HUNYUAN"),
        ("mage.safetensors", {"student.dconv_encoder.0.weight": ("F32", [4, 4])}, "VF_REJ_MAGE"),
        ("tae.safetensors", {"decoder.22.bias": ("F16", [12]), "decoder.1.weight": ("F16", [8, 16, 3, 3])}, "VF_REJ_TAE"),
    ):
        with pytest.raises(UnsupportedError, match=code):
            detect_fast_vae_checkpoint(_write_safetensors(tmp_path / name, tensors))


# -- 4-SM Turing BF16 guard ---------------------------------------------------


def test_sm75_bf16_guard() -> None:
    lib75 = FakeV027VaeLib(arch_code=75)
    lib86 = FakeV027VaeLib(arch_code=86)
    lib89 = FakeV027VaeLib(arch_code=89)
    lib120 = FakeV027VaeLib(arch_code=120)

    assert device_supports_native_bf16("cuda:0", lib=lib75) is False
    assert device_supports_native_bf16("cuda:0", lib=lib86) is True
    assert device_supports_native_bf16("cuda:0", lib=lib89) is True
    assert device_supports_native_bf16("cuda:0", lib=lib120) is True

    assert resolve_fast_vae_compute_dtype("auto", "cuda:0", lib=lib75) == torch.float16
    assert resolve_fast_vae_compute_dtype(torch.bfloat16, "cuda:0", lib=lib75) == torch.float16
    assert resolve_fast_vae_compute_dtype("auto", "cuda:0", lib=lib89, checkpoint_dtype="BF16") == torch.bfloat16
    assert resolve_fast_vae_compute_dtype("auto", "cuda:0", lib=lib89, checkpoint_dtype="F16") == torch.float16
    with pytest.raises(ValueError, match="not supported on CPU"):
        resolve_fast_vae_compute_dtype("fp16", "cpu")


# -- U19 + M18: Decode, DecodeTiled, decode_batch, Encode, RGBA, Zero Double-Scale --


def test_decode_encode_batch_rgba_and_m18_no_double_scale(
    tmp_path: Path, fake_v027_lib: FakeV027VaeLib, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert QuantFuncFastVAE is QuantFuncVAE
    monkeypatch.setattr(vae_mod, "load_lib", lambda **_kw: fake_v027_lib)

    t_f2, r_f2 = _flux2_tensors(with_quant=True)
    p_f2 = _write_safetensors(tmp_path / "f2_sdk.safetensors", t_f2, raw_payloads=r_f2)
    p_q21 = _write_safetensors(tmp_path / "q21_sdk.safetensors", _qwen_image21_tensors())
    p_w21 = _write_safetensors(tmp_path / "w21_sdk.safetensors", _wan21_tensors())

    # 1. FLUX.2 INT8: decode, decode_tiled, decode_batch, encode, encode_tiled, config & scaling boundary
    vae = load_vae(
        p_f2,
        device="cuda:0",
        dtype="bf16",
        scaling_factor=0.3611,
        shift_factor=0.1159,
    )
    assert isinstance(vae, QuantFuncVAE)
    assert vae.quant == "int8_tensorwise"
    assert vae.config["batch_norm_eps"] == pytest.approx(1e-4)
    assert vae.materialized is False

    # Cold estimate does not materialize handle
    cold = vae.estimate_vram()
    assert cold.bytes == fake_v027_lib.initial_resident_bytes
    assert vae.materialized is False

    # Decode in default neg1_1 uses QF_VAE_COLOR_RAW (NEVER RGB_NEG1_1) and NEVER sets APPLY_LATENT_DENORM
    z_in = torch.randn((1, 128, 2, 2), dtype=torch.bfloat16)
    dec_out = vae.decode(z_in)
    assert isinstance(dec_out, DecoderOutput)
    assert tuple(dec_out.sample.shape) == (1, 3, 32, 32)
    assert vae.materialized is True
    assert fake_v027_lib.decode_records[-1]["color_space"] == capi.QF_VAE_COLOR_RAW
    assert (fake_v027_lib.decode_records[-1]["flags"] & capi.QF_VAE_FLAG_APPLY_LATENT_DENORM) == 0

    # Decode in 0_1 & u8
    dec_01 = vae.decode(z_in, output_range="0_1", return_dict=False)
    assert isinstance(dec_01, tuple) and dec_01[0].dtype == torch.float32
    assert fake_v027_lib.decode_records[-1]["color_space"] == capi.QF_VAE_COLOR_RGB_01
    dec_u8 = vae.decode(z_in, output_range="u8").sample
    assert dec_u8.dtype == torch.uint8
    assert fake_v027_lib.decode_records[-1]["color_space"] == capi.QF_VAE_COLOR_RGB_U8

    # Decode tiled
    dec_t = vae.decode_tiled(z_in, tile_x=1, tile_y=1, overlap=0).sample
    assert tuple(dec_t.shape) == (1, 3, 32, 32)
    assert (fake_v027_lib.decode_records[-1]["tile_h"], fake_v027_lib.decode_records[-1]["tile_w"]) == (1, 1)

    # decode_batch (4 items -> single qf_vae_decode_batch call)
    batch_latents = [torch.randn((1, 128, 2, 2), dtype=torch.bfloat16) for _ in range(4)]
    batch_outs = vae.decode_batch(batch_latents)
    assert len(batch_outs) == 4
    assert all(tuple(o.sample.shape) == (1, 3, 32, 32) for o in batch_outs)
    assert fake_v027_lib.batch_records[-1]["num_items"] == 4
    assert (fake_v027_lib.batch_records[-1]["flags"] & capi.QF_VAE_FLAG_APPLY_LATENT_DENORM) == 0

    # decode_batch rejects empty or mismatched shapes
    with pytest.raises(ValueError, match="non-empty"):
        vae.decode_batch([])
    with pytest.raises(ValueError, match="shape"):
        vae.decode_batch([torch.zeros((1, 128, 2, 2)), torch.zeros((1, 128, 3, 2))])

    # Explicit external scale_latents / unscale_latents round-trip without affecting decode/encode
    z_raw = torch.randn((1, 128, 2, 2), dtype=torch.float32)
    assert torch.allclose(vae.unscale_latents(vae.scale_latents(z_raw)), z_raw, atol=1e-5)

    # Encode (mode and return_moments=True) never sets APPLY_LATENT_NORM
    px = torch.randn((1, 3, 32, 32), dtype=torch.bfloat16)
    enc_out = vae.encode(px)
    assert isinstance(enc_out, AutoencoderKLOutput)
    assert tuple(enc_out.latent_dist.mode().shape) == (1, 128, 2, 2)
    assert fake_v027_lib.encode_records[-1]["color_space"] == QF_VAE_COLOR_RGB_NEG1_1
    assert (fake_v027_lib.encode_records[-1]["flags"] & QF_VAE_ENC_FLAG_APPLY_LATENT_NORM) == 0

    enc_mom = vae.encode(px, return_moments=True)
    assert tuple(enc_mom.latent_dist.parameters.shape) == (1, 256, 2, 2)
    assert (fake_v027_lib.encode_records[-1]["flags"] & QF_VAE_ENC_FLAG_RETURN_MOMENTS) != 0

    # Encode tiled + negative controls (unaligned spatial dims, bad tile, bad channels)
    enc_t = vae.encode_tiled(px, tile_x=16, tile_y=16, overlap=0)
    assert tuple(enc_t.latent_dist.mode().shape) == (1, 128, 2, 2)
    with pytest.raises(ValueError, match="multiples of 16"):
        vae.encode(torch.zeros((1, 3, 24, 32)))
    with pytest.raises(ValueError, match="channel count"):
        vae.encode(torch.zeros((1, 4, 32, 32)))
    # Track 3 v2.2: encode_tiled auto-aligns unaligned tile_x=24 up to ceil multiple of r_s=16 (32)
    enc_aligned = vae.encode_tiled(px, tile_x=24, tile_y=16)
    assert tuple(enc_aligned.latent_dist.mode().shape) == (1, 128, 2, 2)

    # 2. Qwen-Image 2.1 4ch RGBA accepts both 4ch RGBA and 3ch RGB (pad_channel_value=1.0)
    vae_q21 = load_vae(p_q21, device="cuda:0")
    assert tuple(vae_q21.encode(torch.zeros((1, 4, 32, 32))).latent_dist.mode().shape) == (1, 64, 2, 2)
    assert tuple(vae_q21.encode(torch.zeros((1, 3, 32, 32))).latent_dist.mode().shape) == (1, 64, 2, 2)

    # 3. Wan 2.1 5D video + provenance hooks (instance + global + error isolation)
    vae_w21 = load_vae(p_w21, device="cuda:0")
    assert vae_w21.truncates_unaligned_video_frames is True
    inst_events: list[tuple[bool, bool]] = []
    glob_events: list[tuple[bool, bool]] = []
    vae_w21.register_provenance_hook(
        lambda v, _x, _z, *, tiled: inst_events.append((v.truncates_unaligned_video_frames, tiled))
    )
    vae_w21.register_provenance_hook(lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom")))
    register_vae_provenance_hook(
        lambda v, _x, _z, *, tiled: glob_events.append((v.truncates_unaligned_video_frames, tiled))
    )
    try:
        px_vid = torch.zeros((1, 3, 5, 16, 16), dtype=torch.bfloat16)
        lat_vid = vae_w21.encode(px_vid).latent_dist.mode()
        assert tuple(lat_vid.shape) == (1, 16, 2, 2, 2)
        vae_w21.encode_tiled(px_vid, tile_x=8, tile_y=8, overlap=0)
        assert inst_events == [(True, False), (True, True)]
        assert glob_events == [(True, False), (True, True)]
    finally:
        assert unregister_vae_provenance_hook(glob_events.append) is False  # non-registered returns False
        clear_vae_provenance_hooks()

    # 4. VRAM offload, cross-GPU migration, close, and post-close fail-closed
    assert vae.resident_vram_bytes() == fake_v027_lib.initial_resident_bytes
    vae.to("cpu")
    assert vae.resident_vram_bytes() == 0
    vae.to("cuda:1")
    assert vae.device == torch.device("cuda:1")
    assert fake_v027_lib.created_records[-1]["device_id"] == 1
    vae.close()
    with pytest.raises(RuntimeError, match="closed"):
        vae.decode(z_in)
    vae_q21.close()
    vae_w21.close()

    # M18 mutation arm: setting QF_VAE_FLAG_APPLY_LATENT_DENORM on decode MUST be caught
    vae_src = (REPO_ROOT / "quantfunc" / "models" / "vae.py").read_text(encoding="utf-8")
    target = "        # CRITICAL (M18): NEVER set QF_VAE_FLAG_APPLY_LATENT_DENORM on universal VAEs!\n        flags = 0"
    assert target in vae_src
    mut_src = vae_src.replace(
        target,
        "        flags = 1",
        1,
    )
    mut_mod = types.ModuleType("quantfunc.models.vae_m18_mut")
    sys.modules[mut_mod.__name__] = mut_mod
    try:
        exec(compile(mut_src, "vae_m18_mut.py", "exec"), mut_mod.__dict__)
    finally:
        sys.modules.pop(mut_mod.__name__, None)
    mut_mod.load_lib = lambda **_kw: fake_v027_lib
    mut_vae = mut_mod.load_vae(p_f2, device="cuda:0")
    mut_vae.decode(z_in)
    assert (fake_v027_lib.decode_records[-1]["flags"] & capi.QF_VAE_FLAG_APPLY_LATENT_DENORM) != 0
    mut_vae.close()


# -- load_vae H3 delegation & <0.0.27 engine rejection ------------------------


def test_load_vae_h3_delegation_and_old_engine_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p_h3 = _write_safetensors(tmp_path / "h3_stub.safetensors", {"decoder.blocks.0.attn.to_qkv.weight": ("F16", [12, 4])})
    sentinel_h3 = object()
    with mock.patch.object(
        vae_mod.QuantFuncMiniMaxH3VideoVAE, "from_pretrained", return_value=sentinel_h3
    ) as mock_h3:
        got = load_vae(p_h3, device="cpu")
        assert got is sentinel_h3
        assert mock_h3.call_count == 1

    t_f2, r_f2 = _flux2_tensors()
    p_f2 = _write_safetensors(tmp_path / "f2_old.safetensors", t_f2, raw_payloads=r_f2)
    old_lib = FakeV027VaeLib(version=b"0.0.26")
    monkeypatch.setattr(vae_mod, "load_lib", lambda **_kw: old_lib)
    with pytest.raises(UnsupportedError, match="0.0.27"):
        load_vae(p_f2, device="cuda:0")

    # Direct handle RAII check
    lib_ok = FakeV027VaeLib(version=b"0.0.27")
    lazy_h = LazyNativeFastVaeHandle(lib_ok, weights_path=p_f2, device_id=0, config_dict={"vae_arch": "flux2_kl2d"})
    assert not lazy_h.materialized
    real_h = lazy_h.ensure()
    assert isinstance(real_h, NativeFastVaeHandle)
    assert lazy_h.materialized
    assert lazy_h.has_encoder() is True
    assert lazy_h.unload_vram() == lib_ok.initial_resident_bytes
    lazy_h.destroy()
    assert len(lib_ok.destroyed_handles) == 1


# -- Layering, zero hardcoded geometry, and OpSec hygiene self-check ----------


def test_vae_sdk_layering_geometry_and_opsec_hygiene() -> None:
    import test_layering_and_hygiene as lh  # noqa: PLC0415

    assert lh.check_layering_dag(REPO_ROOT) == []
    assert lh.check_no_hardcoded_model_geometry(REPO_ROOT) == []

    # Directly audit exclusive VAE & latent-norm files against Tier 1 and Tier 3 scanners
    for rel in ("quantfunc/core/_vae_latent_norm.py", "quantfunc/models/vae.py", "tests/test_fast_vae_sdk.py"):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert lh._T1_PERSONAL_PATH_RE.search(text) is None, f"personal path in {rel}"
        assert lh._T1_PRIVATE_SRC_EXT_RE.search(text) is None, f"private src ext in {rel}"
        assert lh._T1_DRAFT_RE.search(text) is None, f"draft placeholder in {rel}"
        assert lh._T1_PRIVATE_GH_RE.search(text) is None, f"private gh url in {rel}"
        t1_hits = lh._scan_five_channels(
            text,
            ident_hashes=lh._T1_IDENTS,
            substr_by_len={},
            ngram_hashes=lh._T1_NGRAMS,
            cjk_hashes=lh._T1_CJK,
            allow_underscore=frozenset(),
            mask_public_safetensors=False,
            policy=lh._HygieneScanPolicy(check_non_cpp=False, check_cas_default_doc=False),
        )
        assert t1_hits == [], f"Tier 1 hits in {rel}: {t1_hits}"


def test_quantfunc_vae_diffusers_wan_qwen_compat_and_dir_loading(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify real QuantFuncVAE exposes all Diffusers WanPipeline/QwenImagePipeline attributes & loads Diffusers VAE dirs."""
    lib_ok = FakeV027VaeLib(version=b"0.0.27")
    monkeypatch.setattr(vae_mod, "load_lib", lambda **_kw: lib_ok)

    # 1. Wan 2.1 / Qwen-Image 16-ch single safetensors: default official stats + temperal_downsample + Diffusers methods
    p_w21 = _write_safetensors(tmp_path / "wan21.safetensors", _wan21_tensors())
    vae_w21 = load_vae(p_w21, device="cuda:0")
    try:
        assert isinstance(vae_w21, QuantFuncVAE)
        assert vae_w21.config.scale_factor_spatial == 8
        assert vae_w21.config.scale_factor_temporal == 4
        assert vae_w21.config.z_dim == 16
        assert vae_w21.z_dim == 16
        assert vae_w21.temperal_downsample == [False, True, True]
        assert vae_w21.temperal_upsample == [True, True, False]
        # Exact Diffusers QwenImagePipeline formula: 2 ** len(vae.temperal_downsample) == 8
        assert (2 ** len(vae_w21.temperal_downsample)) == 8
        assert (2 ** sum(vae_w21.temperal_downsample)) == 4
        # Exact Diffusers WanPipeline/QwenImagePipeline stats tensorization
        lm_t = torch.tensor(vae_w21.config.latents_mean).view(1, vae_w21.config.z_dim, 1, 1, 1)
        ls_t = torch.tensor(vae_w21.config.latents_std).view(1, vae_w21.config.z_dim, 1, 1, 1)
        assert tuple(lm_t.shape) == (1, 16, 1, 1, 1)
        assert tuple(ls_t.shape) == (1, 16, 1, 1, 1)
        assert lm_t[0, 0, 0, 0, 0].item() == pytest.approx(-0.7571, abs=1e-4)
        assert ls_t[0, 0, 0, 0, 0].item() == pytest.approx(2.8184, abs=1e-4)
        # Slicing & tiling toggles
        assert vae_w21.use_slicing is False and vae_w21.use_tiling is False
        vae_w21.enable_slicing()
        assert vae_w21.use_slicing is True
        vae_w21.disable_slicing()
        assert vae_w21.use_slicing is False
        vae_w21.enable_tiling(tile_sample_min_height=256, tile_sample_min_width=256)
        assert vae_w21.use_tiling is True
        assert vae_w21.tile_sample_min_height == 256 and vae_w21.tile_sample_min_width == 256
        vae_w21.disable_tiling()
        assert vae_w21.use_tiling is False
    finally:
        vae_w21.close()

    # 2. Wan 2.2 TI2V 48-ch: default 48-ch stats + scale_factor_spatial/temporal
    p_w22 = _write_safetensors(tmp_path / "wan22.safetensors", _wan22_ti2v_tensors())
    vae_w22 = load_vae(p_w22, device="cuda:0")
    try:
        assert vae_w22.config.z_dim == 48
        assert vae_w22.config.scale_factor_spatial == 16
        assert vae_w22.config.scale_factor_temporal == 4
        assert len(vae_w22.config.latents_mean) == 48
        assert len(vae_w22.config.latents_std) == 48
        assert vae_w22.config.latents_mean[0] == pytest.approx(-0.2289, abs=1e-4)
        assert (2 ** sum(vae_w22.temperal_downsample)) == 4
    finally:
        vae_w22.close()

    # 3. 2D Flux2 VAE exposes z_dim, scale_factor_spatial=16, scale_factor_temporal=1, temperal_downsample=[]
    t_f2, r_f2 = _flux2_tensors()
    p_f2 = _write_safetensors(tmp_path / "flux2_2d.safetensors", t_f2, raw_payloads=r_f2)
    vae_f2 = load_vae(p_f2, device="cuda:0")
    try:
        assert vae_f2.config.z_dim == 128
        assert vae_f2.config.scale_factor_spatial == 16
        assert vae_f2.config.scale_factor_temporal == 1
        assert vae_f2.temperal_downsample == []
    finally:
        vae_f2.close()

    # 4. Diffusers VAE directory (config.json + diffusion_pytorch_model.safetensors) loaded via load_vae()
    diffusers_vae_dir = tmp_path / "diffusers_wan_vae"
    diffusers_vae_dir.mkdir()
    _write_safetensors(diffusers_vae_dir / "diffusion_pytorch_model.safetensors", _wan21_tensors())
    custom_mean = [0.25 * i for i in range(16)]
    custom_std = [1.5] * 16
    (diffusers_vae_dir / "config.json").write_text(
        json.dumps(
            {
                "z_dim": 16,
                "latents_mean": custom_mean,
                "latents_std": custom_std,
                "scaling_factor": 0.5,
                "shift_factor": 0.1,
                "temperal_downsample": [False, True, True],
            }
        ),
        encoding="utf-8",
    )
    vae_dir = load_vae(diffusers_vae_dir, device="cuda:0")
    try:
        assert isinstance(vae_dir, QuantFuncVAE)
        assert vae_dir.config.latents_mean == custom_mean
        assert vae_dir.config.latents_std == custom_std
        assert vae_dir.config.scaling_factor == pytest.approx(0.5)
        assert vae_dir.config.shift_factor == pytest.approx(0.1)
        assert vae_dir.temperal_downsample == [False, True, True]
    finally:
        vae_dir.close()

    # 5. Nested model repo dir containing vae/ subdir also resolves cleanly via load_vae(repo_dir)
    repo_dir = tmp_path / "wan_model_repo"
    (repo_dir / "vae").mkdir(parents=True)
    _write_safetensors(repo_dir / "vae" / "diffusion_pytorch_model.safetensors", _wan21_tensors())
    (repo_dir / "vae" / "config.json").write_text(
        json.dumps({"latents_mean": custom_mean, "latents_std": custom_std}),
        encoding="utf-8",
    )
    vae_repo = load_vae(repo_dir, device="cuda:0")
    try:
        assert vae_repo.config.latents_mean == custom_mean
        assert vae_repo.config.latents_std == custom_std
    finally:
        vae_repo.close()

    # 6. Single-file 64-ch Qwen-Image-2.1 VAE auto-populates exact canonical stats + step-wise math parity
    import hashlib  # noqa: PLC0415

    p_q21 = _write_safetensors(tmp_path / "qwen_image_2.1_vae.safetensors", _qwen_image21_tensors())
    vae_q21 = load_vae(p_q21, device="cuda:0")
    try:
        assert isinstance(vae_q21, QuantFuncVAE)
        assert vae_q21.arch == "qwen_image21_causal3d"
        assert vae_q21.config.z_dim == 64
        assert vae_q21.config.scale_factor_spatial == 16
        assert vae_q21.config.scale_factor_temporal == 1
        assert vae_q21.timestep_conditioning is False
        assert len(vae_q21.config.latents_mean) == 64
        assert len(vae_q21.config.latents_std) == 64
        assert vae_q21.config.latents_mean == list(vae_mod._QWEN_IMAGE21_LATENTS_MEAN)
        assert vae_q21.config.latents_std == list(vae_mod._QWEN_IMAGE21_LATENTS_STD)
        assert vae_q21.config.latents_mean[0] == pytest.approx(0.5126, abs=0.0)
        assert vae_q21.config.latents_mean[52] == pytest.approx(-5.0179, abs=0.0)
        assert vae_q21.config.latents_mean[-1] == pytest.approx(0.0304, abs=0.0)
        assert vae_q21.config.latents_std[0] == pytest.approx(3.2001, abs=0.0)
        assert vae_q21.config.latents_std[52] == pytest.approx(5.5614, abs=0.0)
        assert vae_q21.config.latents_std[-1] == pytest.approx(3.8161, abs=0.0)
        assert all(math.isfinite(v) and v > 0.0 for v in vae_q21.config.latents_std)
        assert (
            hashlib.sha256(
                json.dumps(list(vae_mod._QWEN_IMAGE21_LATENTS_MEAN), separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            == "ee8567ea5246e90a666097453ed6d5b721378eaba317ec00cdacc68b2d425c8a"
        )
        assert (
            hashlib.sha256(
                json.dumps(list(vae_mod._QWEN_IMAGE21_LATENTS_STD), separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            == "b0d747a2d664f7edb13f8bc222477fb593c45b046214131089c10a457bc4b23e"
        )
        # Step-wise exact FP32->dtype parity for 4D & 5D across FP32/FP64/FP16/BF16
        gen = torch.Generator().manual_seed(2026)
        base_4d = torch.randn((2, 64, 4, 4), generator=gen, dtype=torch.float32)
        base_5d = torch.randn((1, 64, 2, 4, 4), generator=gen, dtype=torch.float32)
        for z_src in (base_4d, base_5d):
            view = (1, 64) + (1,) * (z_src.ndim - 2)
            m32 = torch.tensor(vae_q21.config.latents_mean, dtype=torch.float32).view(view)
            s32 = torch.tensor(vae_q21.config.latents_std, dtype=torch.float32).view(view)
            for dt in (torch.float32, torch.float64, torch.float16, torch.bfloat16):
                z_dt = z_src.to(dtype=dt)
                sc_got = vae_q21.scale_latents(z_dt)
                sc_ref = ((z_dt.float() - m32) / s32).to(dtype=dt)
                assert sc_got.dtype == dt and sc_got.device == z_dt.device
                assert not torch.allclose(sc_got.float(), z_dt.float())
                assert torch.equal(sc_got, sc_ref)
                un_got = vae_q21.unscale_latents(sc_got)
                un_ref = (sc_got.float() * s32 + m32).to(dtype=dt)
                assert un_got.dtype == dt and un_got.device == z_dt.device
                assert torch.equal(un_got, un_ref)
            rt_f32 = vae_q21.unscale_latents(vae_q21.scale_latents(z_src))
            assert float((rt_f32 - z_src).abs().max().item()) < 1e-5
    finally:
        vae_q21.close()

    # 7. Dir config.json custom 64-ch stats override canonical defaults; explicit kwargs override config.json
    q21_dir = tmp_path / "q21_vae_dir"
    q21_dir.mkdir()
    _write_safetensors(q21_dir / "diffusion_pytorch_model.safetensors", _qwen_image21_tensors())
    dir_m64 = [round(-1.0 + 0.05 * i, 4) for i in range(64)]
    dir_s64 = [round(2.0 + 0.02 * i, 4) for i in range(64)]
    (q21_dir / "config.json").write_text(
        json.dumps(
            {
                "latents_mean": dir_m64,
                "latents_std": dir_s64,
                "scaling_factor": 0.42,
                "shift_factor": 0.08,
                "temperal_downsample": [False, True],
            }
        ),
        encoding="utf-8",
    )
    kw_m64 = [0.1] * 64
    kw_s64 = [2.5] * 64
    vae_q21_dir = load_vae(q21_dir, device="cuda:0")
    vae_q21_kw = load_vae(
        q21_dir,
        device="cuda:0",
        latents_mean=kw_m64,
        latents_std=kw_s64,
        scaling_factor=0.75,
        shift_factor=-0.25,
    )
    vae_q21_none_load = load_vae(
        q21_dir,
        device="cuda:0",
        latents_mean=None,
        latents_std=None,
        scaling_factor=None,
        shift_factor=None,
    )
    vae_q21_none_fp = QuantFuncVAE.from_pretrained(
        q21_dir,
        device="cuda:0",
        latents_mean=None,
        latents_std=None,
        scaling_factor=None,
        shift_factor=None,
    )
    try:
        assert vae_q21_dir.config.latents_mean == dir_m64
        assert vae_q21_dir.config.latents_std == dir_s64
        assert vae_q21_kw.config.latents_mean == kw_m64
        assert vae_q21_kw.config.latents_std == kw_s64
        assert vae_q21_kw.config.scaling_factor == pytest.approx(0.75)
        assert vae_q21_kw.config.shift_factor == pytest.approx(-0.25)
        # Explicit-None merge parity between load_vae(dir) and QuantFuncVAE.from_pretrained(dir)
        assert vae_q21_none_load.config.latents_mean == dir_m64 == vae_q21_none_fp.config.latents_mean
        assert vae_q21_none_load.config.latents_std == dir_s64 == vae_q21_none_fp.config.latents_std
        assert vae_q21_none_load.config.scaling_factor == pytest.approx(0.42)
        assert vae_q21_none_fp.config.scaling_factor == pytest.approx(0.42)
        assert vae_q21_none_load.config.shift_factor == pytest.approx(0.08)
        assert vae_q21_none_fp.config.shift_factor == pytest.approx(0.08)
    finally:
        vae_q21_dir.close()
        vae_q21_kw.close()
        vae_q21_none_load.close()
        vae_q21_none_fp.close()

    # load_vae keeps temperal_downsample=None untouched in forwarded kwargs (unlike the 4 norm keys)
    forwarded_box: dict[str, Any] = {}
    orig_fp = QuantFuncVAE.from_pretrained

    def _spy_fp(cls: Any, path: Any, **kw: Any) -> Any:
        forwarded_box["kw"] = dict(kw)
        return "sentinel"

    monkeypatch.setattr(QuantFuncVAE, "from_pretrained", classmethod(_spy_fp))
    assert (
        load_vae(
            q21_dir,
            device="cuda:0",
            latents_mean=None,
            latents_std=None,
            scaling_factor=None,
            shift_factor=None,
            temperal_downsample=None,
        )
        == "sentinel"
    )
    assert forwarded_box["kw"]["latents_mean"] == dir_m64
    assert forwarded_box["kw"]["latents_std"] == dir_s64
    assert forwarded_box["kw"]["scaling_factor"] == 0.42
    assert forwarded_box["kw"]["shift_factor"] == 0.08
    assert "temperal_downsample" in forwarded_box["kw"] and forwarded_box["kw"]["temperal_downsample"] is None
    monkeypatch.setattr(QuantFuncVAE, "from_pretrained", orig_fp)


def test_ltx25_three_vae_single_sided_norm_audio_vae_and_rank_pin(
    tmp_path: Path, fake_v027_lib: FakeV027VaeLib, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify LTX-2.5 3-VAE dispatch (video_na, video_conv, audio), single-sided denorm/norm, and parallel_rank_pin."""
    from quantfunc.models.vae import QuantFuncAudioVAE

    monkeypatch.setattr(vae_mod, "load_lib", lambda **_kw: fake_v027_lib)

    # 1. ltx25_video_na & ltx25_video_conv detection
    p_ltx_na = _write_safetensors(
        tmp_path / "ltx_na.safetensors",
        {
            "decoder.conv_in_x_t.weight": ("BF16", [128, 128, 3, 3, 3]),
            "encoder.conv_in.weight": ("BF16", [128, 3, 3, 3, 3]),
            "per_channel_statistics.mean-of-means": ("F32", [128]),
        },
    )
    info_na = detect_fast_vae_checkpoint(p_ltx_na)
    assert info_na.family == "ltx25_video_na" and info_na.has_encoder is True

    p_ltx_conv = _write_safetensors(
        tmp_path / "ltx_conv.safetensors",
        {
            "decoder.conv_in.conv.weight": ("BF16", [1024, 128, 3, 3, 3]),
            "decoder.up_blocks.0.res_blocks.0.conv1.conv.weight": ("BF16", [1024, 1024, 3, 3, 3]),
            "encoder.conv_in.conv.weight": ("BF16", [128, 3, 3, 3, 3]),
        },
    )
    info_conv = detect_fast_vae_checkpoint(p_ltx_conv)
    assert info_conv.family == "ltx25_video_conv" and info_conv.latent_channels == 128

    # Partial audio VAE without vocoder MUST fail closed with VF_REJ_AUD
    p_aud_bad = _write_safetensors(
        tmp_path / "ltx_aud_incomplete.safetensors",
        {"audio_vae.decoder.conv_in.conv.weight": ("F32", [512, 8, 3, 3])},
    )
    with pytest.raises(UnsupportedError, match="VF_REJ_AUD"):
        detect_fast_vae_checkpoint(p_aud_bad)

    # Full LTX-2.5 audio + vocoder -> ltx25_audio -> fails closed on 0.0.27 / missing EX C-API, works on 0.0.28
    p_ltx_aud = _write_safetensors(
        tmp_path / "ltx_aud.safetensors",
        {
            "audio_vae.decoder.conv_in.conv.weight": ("F32", [512, 8, 3, 3]),
            "audio_vae.encoder.conv_in.conv.weight": ("F32", [512, 2, 3, 3]),
            "vocoder.vocoder.resblocks.0.convs1.0.weight": ("F32", [16, 16, 3]),
            "audio_vae.per_channel_statistics.mean-of-means": ("F32", [8]),
        },
    )
    info_aud = detect_fast_vae_checkpoint(p_ltx_aud)
    assert info_aud.family == "ltx25_audio" and info_aud.has_encoder is True
    with pytest.raises(UnsupportedError, match="0.0.28"):
        load_vae(p_ltx_aud, device="cuda:0")

    fake_v027_lib._version_bytes = b"0.0.28"
    with pytest.raises(UnsupportedError, match="qf_audio_vae_"):
        load_vae(p_ltx_aud, device="cuda:0")

    aud_calls: dict[str, int] = {"decode_ex": 0, "encode_ex": 0, "destroy": 0}

    def _aud_create(_p: Any, out_h: Any) -> int:
        _deref(out_h).value = 0x9001
        return capi.QF_OK

    def _aud_query_info(_h: Any, info_p: Any) -> int:
        inf = _deref(info_p)
        inf.input_sample_rate = 16000
        inf.output_sample_rate = 24000
        inf.latent_channels = 8
        inf.latent_freq_bins = 16
        inf.mel_hop_length = 160
        inf.latent_downsample_factor = 4
        return capi.QF_OK

    def _aud_query_out(_h: Any, _p: Any, ch_p: Any, ns_p: Any, ob_p: Any) -> int:
        _deref(ch_p).value = 2
        _deref(ns_p).value = 1920
        _deref(ob_p).value = 2 * 1920 * 4
        return capi.QF_OK

    def _aud_decode_ex(_h: Any, _p: Any) -> int:
        aud_calls["decode_ex"] += 1
        return capi.QF_OK

    def _aud_encode_ex(_h: Any, p_ptr: Any) -> int:
        p = _deref(p_ptr)
        sr_in = int(p.input_sample_rate)
        n_raw = int(p.num_samples)
        if sr_in == 16000 or sr_in <= 0:
            n_16k = n_raw
        else:
            g = math.gcd(sr_in, 16000)
            f_len = struct.unpack(
                "<f",
                struct.pack("<f", float((16000 // g) * n_raw) / float(sr_in // g)),
            )[0]
            n_16k = max(1, int(math.ceil(f_len)))
        mel_frames = (n_16k // 160) + 1
        req_t = max(1, (mel_frames + 3) // 4)
        elem_sz = 4 if int(p.out_dtype) == capi.QF_DTYPE_FP32 else 2
        req_bytes = int(p.batch) * 8 * req_t * 16 * elem_sz
        assert int(p.latent_out_capacity) >= req_bytes, (
            f"LTX_AE_CAP: latent_out_capacity {p.latent_out_capacity} < required {req_bytes} (n_samp={n_raw}, t_lat={req_t})"
        )
        aud_calls["encode_ex"] += 1
        return capi.QF_OK

    def _aud_destroy(_h: Any) -> None:
        aud_calls["destroy"] += 1

    def _aud_ok(*_a: Any, **_kw: Any) -> int:
        return capi.QF_OK

    aud_impls: dict[str, Any] = {
        "qf_default_audio_vae_create_params": lambda: capi.QFAudioVaeCreateParams(
            struct_size=ctypes.sizeof(capi.QFAudioVaeCreateParams)
        ),
        "qf_default_audio_vae_decode_ex_params": lambda: capi.QFAudioVaeDecodeExParams(
            struct_size=ctypes.sizeof(capi.QFAudioVaeDecodeExParams)
        ),
        "qf_default_audio_vae_encode_ex_params": lambda: capi.QFAudioVaeEncodeExParams(
            struct_size=ctypes.sizeof(capi.QFAudioVaeEncodeExParams)
        ),
        "qf_audio_vae_create": _aud_create,
        "qf_audio_vae_query_info": _aud_query_info,
        "qf_audio_vae_query_output_shape": _aud_query_out,
        "qf_audio_vae_decode_ex": _aud_decode_ex,
        "qf_audio_vae_encode_ex": _aud_encode_ex,
        "qf_audio_vae_destroy": _aud_destroy,
    }
    for sym_name, _, _ in (
        capi._OPTIONAL_AUDIO_VAE_CAPI_SIGNATURES + capi._OPTIONAL_AUDIO_VAE_EX_CAPI_SIGNATURES
    ):
        setattr(fake_v027_lib, sym_name, _FakeSym(aud_impls.get(sym_name, _aud_ok)))

    aud_vae = load_vae(p_ltx_aud, device="cuda:0")
    try:
        assert isinstance(aud_vae, QuantFuncAudioVAE)
        assert info_aud.is_video is False and aud_vae._qf_is_native_audio_vae is True
        assert aud_vae.output_sample_rate == 24000
        dec_aud = aud_vae.decode(torch.zeros((1, 8, 2, 16), dtype=torch.bfloat16))
        assert tuple(dec_aud[0].shape) == (1, 2, 1920)
        enc_aud = aud_vae.encode(torch.zeros((1, 2, 1600), dtype=torch.float32))
        assert tuple(enc_aud[0].shape) == (1, 8, 3, 16)
        # Centered STFT (+1) boundary regression cases (n_samp=51200 -> 81, n_samp=640 -> 2, etc.)
        for n_samp, expected_t in ((160, 1), (640, 2), (51100, 80), (51200, 81)):
            enc_b = aud_vae.encode(torch.zeros((1, 2, n_samp), dtype=torch.float32))
            assert tuple(enc_b[0].shape) == (1, 8, expected_t, 16)
        enc_48k = aud_vae.encode(torch.zeros((1, 2, 153600), dtype=torch.float32), sample_rate=48000)
        assert tuple(enc_48k[0].shape) == (1, 8, 81, 16)
        # CR #2 DEFECT-2: exact C++ gcd + FP32 ceil parity on 48kHz (1918 -> 640 -> t_lat=2) & 44.1kHz (1762 -> 640 -> t_lat=2)
        enc_48k_ceil = aud_vae.encode(torch.zeros((1, 2, 1918), dtype=torch.float32), sample_rate=48000)
        assert tuple(enc_48k_ceil[0].shape) == (1, 8, 2, 16)
        enc_44k_ceil = aud_vae.encode(torch.zeros((1, 2, 1762), dtype=torch.float32), sample_rate=44100)
        assert tuple(enc_44k_ceil[0].shape) == (1, 8, 2, 16)
        assert aud_calls["decode_ex"] == 1 and aud_calls["encode_ex"] == 8
    finally:
        aud_vae.close()
    assert aud_calls["destroy"] == 1

    # 2. LTX-2.5 video capability parity (na vs conv), single-sided denorm/norm, slicing pre-validation & version gate
    # Both ltx25_video_na and ltx25_video_conv reject Engine 0.0.27
    fake_v027_lib._version_bytes = b"0.0.27"
    for p_bad_ver in (p_ltx_na, p_ltx_conv):
        with pytest.raises(UnsupportedError, match="0.0.28"):
            load_vae(p_bad_ver, device="cuda:0")
    fake_v027_lib._version_bytes = b"0.0.28"

    fake_v027_lib.created_records.clear()
    fake_v027_lib.query_records.clear()
    fake_v027_lib.decode_records.clear()
    fake_v027_lib.batch_records.clear()
    fake_v027_lib.encode_records.clear()
    vae_na = load_vae(p_ltx_na, device="cuda:0", parallel={"devices": [0, 1], "strategy": "cfg_parallel"})
    vae_conv = load_vae(p_ltx_conv, device="cuda:0", parallel={"devices": [0, 1], "strategy": "cfg_parallel"})
    try:
        assert vae_na.timestep_conditioning is False and vae_na.config.timestep_conditioning is False
        assert vae_conv.timestep_conditioning is True and vae_conv.config.timestep_conditioning is True

        z_ltx = torch.zeros((1, 128, 1, 2, 2), dtype=torch.bfloat16)
        z_ltx_b2 = torch.zeros((2, 128, 1, 2, 2), dtype=torch.bfloat16)
        px_ltx = torch.zeros((1, 3, 1, 32, 32), dtype=torch.bfloat16)

        # Strict mock rejects decode_timestep on ltx25_video_na; SDK must strip it cleanly
        vae_na.decode(z_ltx, timestep=0.05)
        assert fake_v027_lib.decode_records[-1]["options_json"] is None
        assert (fake_v027_lib.decode_records[-1]["flags"] & capi.QF_VAE_FLAG_APPLY_LATENT_DENORM) != 0

        vae_na.decode(z_ltx, timestep=0.05, parallel_rank_pin=1)
        assert fake_v027_lib.decode_records[-1]["options_json"] == {"parallel_rank_pin": 1}

        vae_na.decode(z_ltx, apply_latent_denorm=False)
        assert (fake_v027_lib.decode_records[-1]["flags"] & capi.QF_VAE_FLAG_APPLY_LATENT_DENORM) == 0

        vae_na.decode_batch([z_ltx, z_ltx])
        assert (fake_v027_lib.batch_records[-1]["flags"] & capi.QF_VAE_FLAG_APPLY_LATENT_DENORM) != 0

        vae_na.encode(px_ltx)
        assert (fake_v027_lib.encode_records[-1]["flags"] & capi.QF_VAE_ENC_FLAG_APPLY_LATENT_NORM) != 0

        # ltx25_video_conv emits decode_timestep (including 0.0 / 1.0 boundaries) and omits when None
        vae_conv.decode(z_ltx, timestep=0.05)
        assert fake_v027_lib.decode_records[-1]["options_json"] == {"decode_timestep": 0.05}
        assert (fake_v027_lib.decode_records[-1]["flags"] & capi.QF_VAE_FLAG_APPLY_LATENT_DENORM) != 0

        vae_conv.decode(z_ltx, timestep=0.05, parallel_rank_pin=1)
        assert fake_v027_lib.decode_records[-1]["options_json"] == {
            "parallel_rank_pin": 1,
            "decode_timestep": 0.05,
        }
        vae_conv.decode(z_ltx, timestep=0.0)
        assert fake_v027_lib.decode_records[-1]["options_json"] == {"decode_timestep": 0.0}
        vae_conv.decode(z_ltx, timestep=1.0)
        assert fake_v027_lib.decode_records[-1]["options_json"] == {"decode_timestep": 1.0}
        vae_conv.decode(z_ltx, timestep=None)
        assert fake_v027_lib.decode_records[-1]["options_json"] is None

        vae_conv.decode_tiled(z_ltx, tile_x=2, tile_y=2, timestep=0.05)
        assert fake_v027_lib.decode_records[-1]["options_json"] == {"decode_timestep": 0.05}

        vae_conv.decode_batch([z_ltx, z_ltx])
        assert (fake_v027_lib.batch_records[-1]["flags"] & capi.QF_VAE_FLAG_APPLY_LATENT_DENORM) != 0

        vae_conv.encode(px_ltx)
        assert (fake_v027_lib.encode_records[-1]["flags"] & capi.QF_VAE_ENC_FLAG_APPLY_LATENT_NORM) != 0

        # Non-sliced decode & direct decode_tiled reject heterogeneous timestep tensor
        for vae_obj in (vae_na, vae_conv):
            with pytest.raises(ValueError, match="heterogeneous"):
                vae_obj.decode(z_ltx_b2, timestep=torch.tensor([0.05, 0.10]))
            with pytest.raises(ValueError, match="heterogeneous"):
                vae_obj.decode_tiled(z_ltx_b2, tile_x=2, tile_y=2, timestep=torch.tensor([0.05, 0.10]))
            for bad_ts in (True, False, "0.0", 10**400, -0.1, 1.5, float("nan"), float("inf"), float("-inf")):
                with pytest.raises(ValueError):
                    vae_obj.decode(z_ltx, timestep=bad_ts)

        # Sliced decode preserves valid per-sample [0.05, 0.10] with & without tiling on both variants
        for use_tile in (False, True):
            vae_conv.enable_slicing()
            vae_na.enable_slicing()
            if use_tile:
                vae_conv.enable_tiling(tile_sample_min_height=64, tile_sample_min_width=64)
                vae_na.enable_tiling(tile_sample_min_height=64, tile_sample_min_width=64)
            else:
                vae_conv.disable_tiling()
                vae_na.disable_tiling()
            fake_v027_lib.decode_records.clear()
            vae_conv.decode(z_ltx_b2, timestep=torch.tensor([0.05, 0.10]))
            assert [r["options_json"] for r in fake_v027_lib.decode_records] == [
                {"decode_timestep": pytest.approx(0.05)},
                {"decode_timestep": pytest.approx(0.10)},
            ]
            fake_v027_lib.decode_records.clear()
            vae_na.decode(z_ltx_b2, timestep=torch.tensor([0.05, 0.10]))
            assert [r["options_json"] for r in fake_v027_lib.decode_records] == [None, None]
    finally:
        vae_na.close()
        vae_conv.close()

    # Fresh lazy handles: sliced decode [0.05, NaN] / [0.05, 1.5] / len mismatch MUST fail with ZERO native calls
    for bad_vec, batch_n in (
        (torch.tensor([0.05, float("nan")]), 2),
        (torch.tensor([0.05, 1.5]), 2),
        (torch.tensor([0.05, 0.10]), 3),
    ):
        z_bad = torch.zeros((batch_n, 128, 1, 2, 2), dtype=torch.bfloat16)
        for p_v in (p_ltx_na, p_ltx_conv):
            fake_v027_lib.created_records.clear()
            fake_v027_lib.query_records.clear()
            fake_v027_lib.decode_records.clear()
            v_lazy = load_vae(p_v, device="cuda:0", lazy=True)
            v_lazy.enable_slicing()
            try:
                with pytest.raises(ValueError):
                    v_lazy.decode(z_bad, timestep=bad_vec)
                assert fake_v027_lib.created_records == []
                assert fake_v027_lib.query_records == []
                assert fake_v027_lib.decode_records == []
            finally:
                v_lazy.close()


def test_detect_and_load_vae_h3_sealed_and_4bit_forwarding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Sealed & unsealed 4-bit H3 Video VAE detection, false-positive guard, and load_vae() auth forwarding."""
    from quantfunc.models import minimax_h3_vae as h3_vae_mod

    p_sealed = _write_safetensors(
        tmp_path / "h3_sealed_vae.safetensors",
        tensors={
            "encoder.conv_in.weight": ("BF16", [4, 3, 3, 3, 3]),
            "encoder.conv_out.weight": ("BF16", [48, 4, 3, 3, 3]),
            "encoder.down.0.block.0.conv1.weight": ("BF16", [4, 4, 3, 3, 3]),
            "qf_sealed_blob_0": ("U8", [16]),
        },
        metadata={
            "format": "pt",
            "quantfunc_metadata_kv": "1",
            "quantfunc_model_id": "h3_video_vae_36l_sealed",
        },
    )
    info_sealed = detect_fast_vae_checkpoint(p_sealed)
    assert info_sealed.arch == "minimax_h3_sealed"
    assert info_sealed.quant == "quantfunc_sealed"
    assert info_sealed.latent_channels == 24
    assert info_sealed.is_video is True

    # Negative: sealed non-H3 video VAE with decoder.up_blocks must NOT misclassify as minimax_h3_sealed
    p_non_h3_sealed = _write_safetensors(
        tmp_path / "other_sealed_vae.safetensors",
        tensors={
            "encoder.conv_in.weight": ("BF16", [4, 3, 3, 3, 3]),
            "encoder.conv_out.weight": ("BF16", [32, 4, 3, 3, 3]),
            "decoder.up_blocks.0.resnets.0.conv1.weight": ("BF16", [4, 4, 3, 3, 3]),
            "qf_sealed_blob_0": ("U8", [16]),
        },
        metadata={
            "format": "pt",
            "quantfunc_metadata_kv": "1",
            "quantfunc_model_id": "other_video_vae_sealed",
        },
    )
    with pytest.raises(UnsupportedError):
        detect_fast_vae_checkpoint(p_non_h3_sealed)

    # Unsealed 4-bit H3 VAE with packed anchors + FP8 auxiliary scale suffixes routes as minimax_h3
    p_unsealed_i4 = _write_safetensors(
        tmp_path / "h3_unsealed_i4.safetensors",
        tensors={
            "decoder.blocks.0.attn.to_qkv.qw_i4_packed": ("U8", [24, 4]),
            "decoder.blocks.0.attn.to_qkv.weight_s_rel": ("F8_E4M3", [24]),
            "decoder.blocks.0.attn.to_out.w_scale": ("F8_E4M3", [8]),
            "decoder.conv_in.weight": ("BF16", [8, 24, 3, 3, 3]),
            "encoder.conv_out.weight": ("BF16", [48, 8, 3, 3, 3]),
        },
        metadata={"format": "pt"},
    )
    info_i4 = detect_fast_vae_checkpoint(p_unsealed_i4)
    assert info_i4.arch == "minimax_h3"

    # Positive: H3 checkpoint with an F8_E4M3 .weight tensor routes as minimax_h3 (O1 parity)
    p_h3_fp8_weight = _write_safetensors(
        tmp_path / "h3_fp8_weight.safetensors",
        tensors={
            "decoder.blocks.0.attn.to_qkv.weight": ("F8_E4M3", [24, 8]),
            "decoder.blocks.0.attn.to_qkv.weight_scale": ("F16", [24]),
            "decoder.conv_in.weight": ("BF16", [8, 24, 3, 3, 3]),
        },
        metadata={"format": "pt"},
    )
    info_h3_fp8 = detect_fast_vae_checkpoint(p_h3_fp8_weight)
    assert info_h3_fp8.arch == "minimax_h3"

    # Negative: H3 checkpoint with F8_E5M2 .weight OR non-H3 checkpoint with FP8 scale -> VF_REJ_FP8
    p_h3_fp8_e5m2 = _write_safetensors(
        tmp_path / "h3_fp8_e5m2.safetensors",
        tensors={
            "decoder.blocks.0.attn.to_qkv.weight": ("F8_E5M2", [24, 8]),
            "decoder.conv_in.weight": ("BF16", [8, 24, 3, 3, 3]),
        },
        metadata={"format": "pt"},
    )
    with pytest.raises(UnsupportedError, match="VF_REJ_FP8"):
        detect_fast_vae_checkpoint(p_h3_fp8_e5m2)

    p_non_h3_fp8_srel = _write_safetensors(
        tmp_path / "non_h3_fp8_srel.safetensors",
        tensors={
            "decoder.conv1.weight": ("BF16", [8, 16, 3, 3, 3]),
            "decoder.conv1.weight_s_rel": ("F8_E4M3", [8]),
        },
        metadata={"format": "pt"},
    )
    with pytest.raises(UnsupportedError, match="VF_REJ_FP8"):
        detect_fast_vae_checkpoint(p_non_h3_fp8_srel)

    # load_vae() must forward cache_dir, api_key, server_url, and license_path to QuantFuncMiniMaxH3VideoVAE
    captured_kwargs: dict[str, Any] = {}
    sentinel = object()

    def _fake_h3_from_pretrained(cls: Any, ckpt: Any, **kw: Any) -> Any:
        captured_kwargs["ckpt"] = ckpt
        captured_kwargs.update(kw)
        return sentinel

    monkeypatch.setattr(
        h3_vae_mod.QuantFuncMiniMaxH3VideoVAE,
        "from_pretrained",
        classmethod(_fake_h3_from_pretrained),
    )
    lic_path = tmp_path / "license.lic"
    dummy_api_key = "qf_" + ("a1b2c3d4e5f60789" * 4)
    got = load_vae(
        p_sealed,
        device="cuda:0",
        cache_dir=tmp_path / "cache",
        api_key=dummy_api_key,
        server_url="https://auth.example.test",
        license_path=lic_path,
    )
    assert got is sentinel
    assert Path(captured_kwargs["ckpt"]) == p_sealed
    assert captured_kwargs["cache_dir"] == tmp_path / "cache"
    assert captured_kwargs["api_key"] == dummy_api_key
    assert captured_kwargs["server_url"] == "https://auth.example.test"
    assert captured_kwargs["license_path"] == lic_path


def test_quantfunc_vae_latents_stats_validation_and_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exhaustive L2 family isolation, timestep_conditioning guards, pre-create fail-fast, and invalid stat checks."""
    import dataclasses  # noqa: PLC0415

    lib_ok = FakeV027VaeLib(version=b"0.0.28")
    load_lib_calls = 0

    def _spy_load_lib(**_kw: Any) -> Any:
        nonlocal load_lib_calls
        load_lib_calls += 1
        return lib_ok

    monkeypatch.setattr(vae_mod, "load_lib", _spy_load_lib)

    # 1. Family isolation: 32-ch / non-Qwen 64-ch wan_causal_3d, 2D Flux1/Flux2/SDXL leave stats None
    p_w21 = _write_safetensors(tmp_path / "w21.safetensors", _wan21_tensors())
    p_q21 = _write_safetensors(tmp_path / "q21.safetensors", _qwen_image21_tensors())
    p_f1 = _write_safetensors(tmp_path / "f1.safetensors", _flux1_tensors())
    t_f2, r_f2 = _flux2_tensors()
    p_f2 = _write_safetensors(tmp_path / "f2.safetensors", t_f2, raw_payloads=r_f2)
    p_ltx_na = _write_safetensors(
        tmp_path / "ltx_na_g.safetensors",
        {
            "decoder.conv_in_x_t.weight": ("BF16", [128, 128, 3, 3, 3]),
            "encoder.conv_in.weight": ("BF16", [128, 3, 3, 3, 3]),
        },
    )
    p_ltx_conv = _write_safetensors(
        tmp_path / "ltx_conv_g.safetensors",
        {
            "decoder.conv_in.conv.weight": ("BF16", [1024, 128, 3, 3, 3]),
            "decoder.up_blocks.0.res_blocks.0.conv1.conv.weight": ("BF16", [1024, 1024, 3, 3, 3]),
            "encoder.conv_in.conv.weight": ("BF16", [128, 3, 3, 3, 3]),
        },
    )
    info_w21 = detect_fast_vae_checkpoint(p_w21)
    info_na = detect_fast_vae_checkpoint(p_ltx_na)
    info_conv = detect_fast_vae_checkpoint(p_ltx_conv)

    def _dummy_handle(p: Path) -> LazyNativeFastVaeHandle:
        return LazyNativeFastVaeHandle(lib_ok, weights_path=p, device_id=0, config_dict={})

    for fake_info in (
        dataclasses.replace(info_w21, latent_channels=32),
        dataclasses.replace(info_w21, arch="wan21_causal3d", latent_channels=64),
        dataclasses.replace(detect_fast_vae_checkpoint(p_f1), arch="sdxl_kl2d", latent_channels=4),
    ):
        v = QuantFuncVAE(fake_info, native_handle=_dummy_handle(p_w21), compute_dtype=torch.float32, device=torch.device("cpu"))
        assert v.config.latents_mean is None and v.config.latents_std is None
        assert v.timestep_conditioning is False and v.config.timestep_conditioning is False

    for p_2d in (p_f1, p_f2):
        v2d = load_vae(p_2d, device="cuda:0")
        try:
            assert v2d.config.latents_mean is None and v2d.config.latents_std is None
            assert v2d.timestep_conditioning is False
        finally:
            v2d.close()

    # 2. QuantFuncVAE.__init__ rejects invalid info.latent_channels (True / 16.0)
    for bad_ch in (True, 16.0, 0, -1):
        with pytest.raises(ValueError, match="channels"):
            QuantFuncVAE(
                dataclasses.replace(info_w21, latent_channels=bad_ch),  # type: ignore[arg-type]
                native_handle=_dummy_handle(p_w21),
                compute_dtype=torch.float32,
                device=torch.device("cpu"),
            )

    # 3. Explicit timestep_conditioning guards in __init__ and from_pretrained
    for bad_tc in ("false", 1, 0):
        with pytest.raises(ValueError, match="timestep_conditioning"):
            QuantFuncVAE(
                info_conv,
                native_handle=_dummy_handle(p_ltx_conv),
                compute_dtype=torch.float32,
                device=torch.device("cpu"),
                timestep_conditioning=bad_tc,  # type: ignore[arg-type]
            )
    with pytest.raises(ValueError, match="timestep_conditioning"):
        QuantFuncVAE(
            info_na,
            native_handle=_dummy_handle(p_ltx_na),
            compute_dtype=torch.float32,
            device=torch.device("cpu"),
            timestep_conditioning=True,
        )
    with pytest.raises(ValueError, match="timestep_conditioning"):
        QuantFuncVAE(
            info_w21,
            native_handle=_dummy_handle(p_w21),
            compute_dtype=torch.float32,
            device=torch.device("cpu"),
            timestep_conditioning=True,
        )
    v_conv_false = QuantFuncVAE.from_pretrained(p_ltx_conv, device="cuda:0", timestep_conditioning=False)
    try:
        assert v_conv_false.timestep_conditioning is False and v_conv_false.config.timestep_conditioning is False
        lib_ok.decode_records.clear()
        v_conv_false.decode(torch.zeros((1, 128, 1, 2, 2), dtype=torch.bfloat16), timestep=0.05)
        assert lib_ok.decode_records[-1]["options_json"] == {"decode_timestep": 0.05}
    finally:
        v_conv_false.close()

    # 4. Pre-create fail-fast (lazy=False): ZERO load_lib calls AND ZERO native create calls on bad config.json
    bad_cfgs: list[dict[str, Any]] = [
        {"scaling_factor": True},
        {"scaling_factor": False},
        {"shift_factor": True},
        {"shift_factor": False},
        {"scaling_factor": 0.0},
        {"scaling_factor": 1e-50},
        {"scaling_factor": 1e40},
        {"latents_mean": [0.0] * 64},
        {"latents_std": [1.0] * 64},
    ]
    for idx, cfg_body in enumerate(bad_cfgs):
        bad_dir = tmp_path / f"bad_vae_{idx}"
        bad_dir.mkdir()
        _write_safetensors(bad_dir / "diffusion_pytorch_model.safetensors", _qwen_image21_tensors())
        (bad_dir / "config.json").write_text(json.dumps(cfg_body), encoding="utf-8")
        for loader in (load_vae, QuantFuncVAE.from_pretrained):
            load_lib_calls = 0
            lib_ok.created_records.clear()
            with pytest.raises(ValueError):
                loader(bad_dir, device="cuda:0", lazy=False)
            assert load_lib_calls == 0, f"load_lib called for {cfg_body} via {loader}"
            assert lib_ok.created_records == [], f"native handle created for {cfg_body} via {loader}"

    load_lib_calls = 0
    lib_ok.created_records.clear()
    with pytest.raises(ValueError, match="timestep_conditioning"):
        QuantFuncVAE.from_pretrained(p_ltx_na, device="cuda:0", lazy=False, timestep_conditioning=True)
    assert load_lib_calls == 0 and lib_ok.created_records == []

    # 5. QuantFuncVAE.__init__ rejects malformed stats & scale_latents/unscale_latents reject all 12 invalid z classes
    bad_stat_kwargs: list[dict[str, Any]] = [
        {"latents_mean": [0.0] * 16, "latents_std": None},
        {"latents_mean": None, "latents_std": [1.0] * 16},
        {"latents_mean": [True] * 16, "latents_std": [1.0] * 16},
        {"latents_mean": [10**400] + [0.0] * 15, "latents_std": [1.0] * 16},
        {"latents_mean": [1e40] + [0.0] * 15, "latents_std": [1.0] * 16},
        {"latents_mean": [0.0] * 16, "latents_std": [1e-46] + [1.0] * 15},
        {"latents_mean": [0.0] * 16, "latents_std": [float("nan")] + [1.0] * 15},
        {"latents_mean": [0.0] * 16, "latents_std": [0.0] * 16},
        {"latents_mean": [0.0] * 15, "latents_std": [1.0] * 15},
        {"latents_mean": [], "latents_std": []},
        {"latents_mean": "1" * 16, "latents_std": [1.0] * 16},
        {"latents_mean": b"1" * 16, "latents_std": [1.0] * 16},
        {"latents_mean": bytearray(b"1" * 16), "latents_std": [1.0] * 16},
        {"latents_mean": {0: 1.0}, "latents_std": [1.0] * 16},
        {"latents_mean": [[0.0] * 8, [0.0] * 8], "latents_std": [1.0] * 16},
        {"latents_mean": torch.zeros((2, 8)), "latents_std": torch.ones(16)},
        {"latents_mean": torch.zeros((1, 16, 2, 1)), "latents_std": torch.ones(16)},
        {"latents_mean": torch.ones(16, dtype=torch.bool), "latents_std": torch.ones(16)},
        {"latents_mean": torch.zeros(16, dtype=torch.complex64), "latents_std": torch.ones(16)},
        {"scaling_factor": "0.5"},
        {"shift_factor": [0.0]},
        {"scaling_factor": 1 + 2j},
        {"scaling_factor": 10**400},
        {"scaling_factor": 1e40},
        {"scaling_factor": 1e-46},
        {"scaling_factor": 1e-40},
        {"scaling_factor": -1e-40},
        {"latents_mean": [0.0] * 16, "latents_std": [1e-40] + [1.0] * 15},
        {"latents_mean": [0.0] * 16, "latents_std": torch.tensor([1e-40] + [1.0] * 15, dtype=torch.float64)},
        {"scaling_factor": float("inf")},
        {"shift_factor": float("nan")},
    ]
    for bad_kw in bad_stat_kwargs:
        with pytest.raises(ValueError):
            QuantFuncVAE(
                info_w21,
                native_handle=_dummy_handle(p_w21),
                compute_dtype=torch.float32,
                device=torch.device("cpu"),
                **bad_kw,
            )

    vae_q21_ok = load_vae(p_q21, device="cuda:0")
    try:
        invalid_z: list[Any] = [
            None,
            torch.tensor(1.0),
            torch.zeros(64),
            torch.zeros((1, 64)),
            torch.zeros((1, 64, 2)),
            torch.zeros((1, 64, 1, 1, 2, 2)),
            torch.zeros((1, 0, 2, 2)),
            torch.zeros((1, 64, 2, 2), dtype=torch.bool),
            torch.zeros((1, 64, 2, 2), dtype=torch.int32),
            torch.zeros((1, 64, 2, 2), dtype=torch.int64),
            torch.zeros((1, 64, 2, 2), dtype=torch.uint8),
            torch.zeros((1, 64, 2, 2), dtype=torch.complex64),
        ]
        for z_bad in invalid_z:
            with pytest.raises(ValueError):
                vae_q21_ok.scale_latents(z_bad)
            with pytest.raises(ValueError):
                vae_q21_ok.unscale_latents(z_bad)
    finally:
        vae_q21_ok.close()


