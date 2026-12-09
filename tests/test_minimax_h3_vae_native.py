"""Unit, ABI, routing, lifecycle, negative-control, and mutation tests for native Video VAE SDK support.

All tests run cleanly on pure CPU using a strict 25/26/36/37-symbol mock C-API engine library.
"""

from __future__ import annotations

import atexit
import ctypes
import gc
import inspect
import json
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from conftest import FakeQFLib, _decode_cstr, _deref, _FakeSym, _ptr_int
from test_minimax_h3_vae import _build_synthetic_vae_checkpoint

from quantfunc.models import minimax_h3_vae
from quantfunc.models.minimax_h3_vae import (
    DEFAULT_LATENTS_MEAN,
    DEFAULT_LATENTS_STD,
    IMAGENET_MEAN,
    IMAGENET_STD,
    DecoderOutput,
    QuantFuncMiniMaxH3VideoVAE,
    _make_vae_create_params,
    _resolve_vae_producer_stream,
    resolve_vae_backend,
)
from quantfunc.native import capi, errors, loader

REPO_ROOT = Path(__file__).resolve().parent.parent


def _patch_cuda_to_for_cpu_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Redirect nn.Module.to('cuda') -> 'cpu' when testing Python fallback on GPU-less hosts."""
    if torch.cuda.is_available():
        return
    orig_to = torch.nn.Module.to

    def _safe_to(self_mod: torch.nn.Module, *args: Any, **kwargs: Any) -> Any:
        new_args = tuple(
            torch.device("cpu")
            if (isinstance(a, torch.device) and a.type == "cuda")
            or (isinstance(a, str) and a.startswith("cuda"))
            else a
            for a in args
        )
        new_kw = dict(kwargs)
        dev_kw = new_kw.get("device")
        if (isinstance(dev_kw, torch.device) and dev_kw.type == "cuda") or (
            isinstance(dev_kw, str) and dev_kw.startswith("cuda")
        ):
            new_kw["device"] = torch.device("cpu")
        return orig_to(self_mod, *new_args, **new_kw)

    monkeypatch.setattr(torch.nn.Module, "to", _safe_to)


class _FakeCudaTensor(torch.Tensor):
    """Pure-CPU tensor subclass simulating is_cuda=True/device='cuda:N' without GPU hardware."""

    @property
    def is_cuda(self) -> bool:
        return True

    @property
    def device(self) -> torch.device:
        return torch.device("cuda", int(getattr(self, "_fake_dev_idx", 0)))

    def to(self, *args: Any, **kwargs: Any) -> _FakeCudaTensor:
        dev = kwargs.get("device")
        dt = kwargs.get("dtype")
        for a in args:
            if isinstance(a, torch.device):
                dev = a
            elif isinstance(a, torch.dtype):
                dt = a
        base = super().to(dtype=dt) if dt is not None and dt != self.dtype else self
        cur_idx = int(getattr(self, "_fake_dev_idx", 0))
        new_idx = cur_idx
        if dev is not None and dev.type == "cuda":
            new_idx = int(dev.index or 0)
            if new_idx != cur_idx:
                base = base.clone()
        out = base.as_subclass(_FakeCudaTensor)
        out._fake_dev_idx = new_idx
        return out

    def contiguous(self, *args: Any, **kwargs: Any) -> _FakeCudaTensor:
        base = super().contiguous(*args, **kwargs)
        out = base.as_subclass(_FakeCudaTensor)
        out._fake_dev_idx = int(getattr(self, "_fake_dev_idx", 0))
        return out


class MockVaeEngineLib(FakeQFLib):
    """Strict mock supporting 25-sym, 26-sym (+OOM cb), 36-sym (missing 1 VAE sym), and 37-sym modes."""

    def __init__(
        self,
        *,
        include_oom_cb: bool = True,
        include_vae: bool = True,
        omit_vae_symbol: str | None = None,
        oom_cb_rc: int = capi.QF_OK,
        oom_cb_raise: BaseException | None = None,
        vae_create_rc: int = capi.QF_OK,
        vae_create_null_handle: bool = False,
        vae_query_rc: int = capi.QF_OK,
        vae_query_extra_bytes: int = 0,
        vae_decode_rc: int = capi.QF_OK,
        vae_batch_rc: int = capi.QF_OK,
        vae_unload_rc: int = capi.QF_OK,
        vae_resident_rc: int = capi.QF_OK,
        vae_estimate_rc: int = capi.QF_OK,
        unsupported_groupsizes: tuple[int, ...] = (),
        raw_decode_value: float = 0.25,
        rgb01_decode_value: float = 0.75,
        vae_initial_resident_bytes: int = 256 * (1 << 20),
        vae_estimate_resident_bytes: int = 512 * (1 << 20),
        vae_estimate_min_offload_bytes: int = 128 * (1 << 20),
        vae_estimate_floor_bytes: int = 64 * (1 << 20),
    ) -> None:
        super().__init__()
        self.oom_cb_rc = oom_cb_rc
        self.oom_cb_raise = oom_cb_raise
        self.oom_callbacks: list[tuple[Any, Any]] = []

        self.vae_create_rc = vae_create_rc
        self.vae_create_null_handle = bool(vae_create_null_handle)
        self.vae_query_rc = vae_query_rc
        self.vae_query_extra_bytes = int(vae_query_extra_bytes)
        self.vae_decode_rc = vae_decode_rc
        self.vae_batch_rc = vae_batch_rc
        self.vae_unload_rc = vae_unload_rc
        self.vae_resident_rc = vae_resident_rc
        self.vae_estimate_rc = vae_estimate_rc
        self.unsupported_groupsizes = set(unsupported_groupsizes)
        self.raw_decode_value = float(raw_decode_value)
        self.rgb01_decode_value = float(rgb01_decode_value)
        self.vae_initial_resident_bytes = int(vae_initial_resident_bytes)
        self.vae_estimate_resident_bytes = int(vae_estimate_resident_bytes)
        self.vae_estimate_min_offload_bytes = int(vae_estimate_min_offload_bytes)
        self.vae_estimate_floor_bytes = int(vae_estimate_floor_bytes)

        self._next_vae_id = 0x50000
        self.vae_handles: dict[int, dict[str, Any]] = {}
        self.vae_created: list[dict[str, Any]] = []
        self.vae_query_records: list[dict[str, Any]] = []
        self.vae_decode_records: list[dict[str, Any]] = []
        self.vae_batch_records: list[dict[str, Any]] = []
        self.vae_unload_requests: list[int] = []
        self.vae_destroyed: list[int] = []
        self._keep_tensor_refs: list[torch.Tensor] = []

        if include_oom_cb:
            self.qf_set_host_oom_reclaim_cb = _FakeSym(self._impl_set_oom_cb)

        if include_vae:
            for sym_name, _, _ in capi._OPTIONAL_VAE_CAPI_SIGNATURES:
                if sym_name == omit_vae_symbol:
                    continue
                setattr(self, sym_name, _FakeSym(self._make_vae_impl(sym_name)))

    def _impl_set_oom_cb(self, cb: Any, user_data: Any) -> int:
        if self.oom_cb_raise is not None:
            raise self.oom_cb_raise
        self.oom_callbacks.append((cb, user_data))
        return self.oom_cb_rc

    def _make_vae_impl(self, name: str) -> Any:
        if name == "qf_default_vae_create_params":
            return lambda: capi.QFVaeCreateParams(struct_size=ctypes.sizeof(capi.QFVaeCreateParams))
        if name == "qf_default_vae_decode_params":
            return lambda: capi.QFVaeDecodeParams(struct_size=ctypes.sizeof(capi.QFVaeDecodeParams))
        if name == "qf_default_vae_decode_batch_params":
            def _default_batch() -> capi.QFVaeDecodeBatchParams:
                p = capi.QFVaeDecodeBatchParams(struct_size=ctypes.sizeof(capi.QFVaeDecodeBatchParams))
                p.base.struct_size = ctypes.sizeof(capi.QFVaeDecodeParams)
                return p
            return _default_batch
        if name == "qf_vae_estimate_vram":
            return self._impl_vae_estimate_vram
        if name == "qf_vae_create":
            return self._impl_vae_create
        if name == "qf_vae_destroy":
            return self._impl_vae_destroy
        if name == "qf_vae_query_output_shape":
            return self._impl_vae_query_output_shape
        if name == "qf_vae_decode":
            return self._impl_vae_decode
        if name == "qf_vae_decode_batch":
            return self._impl_vae_decode_batch
        if name == "qf_vae_unload_vram":
            return self._impl_vae_unload_vram
        if name == "qf_vae_resident_vram_bytes":
            return self._impl_vae_resident_vram_bytes
        raise AssertionError(f"Unexpected VAE C-API symbol: {name}")

    def _inspect_checkpoint_groupsize(self, weights_path: str) -> int | None:
        if not weights_path or not self.unsupported_groupsizes or not os.path.isfile(weights_path):
            return None
        from safetensors import safe_open

        with safe_open(weights_path, framework="pt", device="cpu") as sf:
            meta = sf.metadata() or {}
            qmeta_raw = meta.get("_quantization_metadata")
            if qmeta_raw:
                qmeta = json.loads(qmeta_raw)
                for layer_desc in (qmeta.get("layers") or {}).values():
                    if "convrot_groupsize" in layer_desc:
                        return int(layer_desc["convrot_groupsize"])
            for key in sf.keys():
                if key.endswith(".comfy_quant"):
                    raw_cq = bytes(sf.get_tensor(key).tolist()).decode("utf-8")
                    cq = json.loads(raw_cq)
                    if "convrot_groupsize" in cq:
                        return int(cq["convrot_groupsize"])
        return None

    def _impl_vae_estimate_vram(self, params_ptr: Any, out_ptr: Any) -> int:
        params = _deref(params_ptr)
        out = _deref(out_ptr)
        if (
            params is None
            or int(params.struct_size) != ctypes.sizeof(capi.QFVaeCreateParams)
            or out is None
            or int(out.struct_size) != ctypes.sizeof(capi.QFVramEstimate)
        ):
            return self._fail(capi.QF_ERR_INVALID_ARG, "qf_vae_estimate_vram: invalid struct_size")
        if self.vae_estimate_rc != capi.QF_OK:
            return self._fail(self.vae_estimate_rc, f"injected estimate failure rc={self.vae_estimate_rc}")
        out.resident_weight_bytes = self.vae_estimate_resident_bytes
        out.min_offload_bytes = self.vae_estimate_min_offload_bytes
        out.working_set_floor_bytes = self.vae_estimate_floor_bytes
        out.recommended_offload_mode = 0
        out.reserved = 0
        return self._ok()

    def _impl_vae_create(self, params_ptr: Any, out_ptr: Any) -> int:
        params = _deref(params_ptr)
        out_h = _deref(out_ptr)
        if (
            params is None
            or out_h is None
            or int(params.struct_size) != ctypes.sizeof(capi.QFVaeCreateParams)
        ):
            return self._fail(capi.QF_ERR_INVALID_ARG, "qf_vae_create: invalid params")
        wpath = _decode_cstr(params.weights_path)
        raw_cfg = _decode_cstr(params.config_json)
        cfg = json.loads(raw_cfg) if raw_cfg else {}
        self.vae_created.append(
            {
                "weights_path": wpath,
                "device_id": int(params.device_id),
                "config": cfg,
            }
        )
        gs = self._inspect_checkpoint_groupsize(wpath)
        if gs is not None and gs in self.unsupported_groupsizes:
            return self._fail(capi.QF_ERR_UNSUPPORTED, f"unsupported convrot_groupsize={gs}")
        if self.vae_create_rc != capi.QF_OK:
            return self._fail(self.vae_create_rc, f"injected create failure rc={self.vae_create_rc}")
        if self.vae_create_null_handle:
            out_h.value = None
            return self._ok()

        self._next_vae_id += 1
        hid = self._next_vae_id
        self.vae_handles[hid] = {
            "resident_bytes": self.vae_initial_resident_bytes,
            "weights_path": wpath,
            "device_id": int(params.device_id),
        }
        out_h.value = hid
        return self._ok()

    def _impl_vae_destroy(self, handle: Any) -> None:
        hid = _ptr_int(handle)
        if hid in self.vae_handles:
            del self.vae_handles[hid]
            self.vae_destroyed.append(hid)

    @staticmethod
    def _compute_out_shape(dims: Any) -> tuple[int, int, int, int, int]:
        b, _c, t, h, w = (int(d) for d in dims)
        tb = 5
        frames = 1 if t == 1 else (4 * t - 3 * ((t + tb - 1) // tb))
        return (b, 3, frames, h * 16, w * 16)

    @staticmethod
    def _torch_dtype_for_qf(qf_dt: int) -> torch.dtype:
        mapping = {
            capi.QF_DTYPE_FP32: torch.float32,
            capi.QF_DTYPE_FP16: torch.float16,
            capi.QF_DTYPE_BF16: torch.bfloat16,
            capi.QF_DTYPE_UINT8: torch.uint8,
        }
        if qf_dt not in mapping:
            raise AssertionError(f"Unexpected qf_dtype_t: {qf_dt}")
        return mapping[qf_dt]

    def _impl_vae_query_output_shape(
        self, handle: Any, params_ptr: Any, out_dims_ptr: Any, out_bytes_ptr: Any
    ) -> int:
        hid = _ptr_int(handle)
        params = _deref(params_ptr)
        if hid not in self.vae_handles or params is None:
            return self._fail(capi.QF_ERR_INVALID_ARG, "qf_vae_query_output_shape: invalid handle/params")
        self.vae_query_records.append(
            {
                "dims": tuple(int(d) for d in params.dims),
                "out_dtype": int(params.out_dtype),
                "color_space": int(params.color_space),
                "flags": int(params.flags),
            }
        )
        if self.vae_query_rc != capi.QF_OK:
            return self._fail(self.vae_query_rc, f"injected query failure rc={self.vae_query_rc}")
        out_shape = self._compute_out_shape(params.dims)
        arr = ctypes.cast(out_dims_ptr, ctypes.POINTER(ctypes.c_int32))
        for i, d in enumerate(out_shape):
            arr[i] = d
        dt = self._torch_dtype_for_qf(int(params.out_dtype))
        elem_sz = torch.empty((), dtype=dt).element_size()
        numel = 1
        for d in out_shape:
            numel *= d
        _deref(out_bytes_ptr).value = numel * elem_sz + self.vae_query_extra_bytes
        return self._ok()

    def _impl_vae_decode(self, handle: Any, params_ptr: Any) -> int:
        hid = _ptr_int(handle)
        params = _deref(params_ptr)
        if hid not in self.vae_handles or params is None:
            return self._fail(capi.QF_ERR_INVALID_ARG, "qf_vae_decode: invalid handle/params")
        rec = {
            "struct_size": int(params.struct_size),
            "latent_in": _ptr_int(params.latent_in),
            "pixels_out": _ptr_int(params.pixels_out),
            "pixels_out_capacity": int(params.pixels_out_capacity),
            "dims": tuple(int(d) for d in params.dims),
            "latent_dtype": int(params.latent_dtype),
            "out_dtype": int(params.out_dtype),
            "out_layout": int(params.out_layout),
            "color_space": int(params.color_space),
            "temporal_mode": int(params.temporal_mode),
            "flags": int(params.flags),
            "t_global_offset": int(params.t_global_offset),
            "tile_h": int(params.tile_h),
            "tile_w": int(params.tile_w),
            "tile_overlap": int(params.tile_overlap),
            "tile_t": int(params.tile_t),
            "producer_stream": int(params.producer_stream),
        }
        self.vae_decode_records.append(rec)
        if self.vae_decode_rc != capi.QF_OK:
            return self._fail(self.vae_decode_rc, f"injected decode failure rc={self.vae_decode_rc}")

        if self.vae_handles[hid]["resident_bytes"] == 0:
            self.vae_handles[hid]["resident_bytes"] = self.vae_initial_resident_bytes

        out_shape = self._compute_out_shape(params.dims)
        dt = self._torch_dtype_for_qf(int(params.out_dtype))
        val = (
            self.rgb01_decode_value
            if int(params.color_space) == capi.QF_VAE_COLOR_RGB_01
            else self.raw_decode_value
        )
        fill_t = torch.full(out_shape, val, dtype=dt).contiguous()
        nbytes = int(fill_t.numel()) * int(fill_t.element_size())
        assert int(params.pixels_out_capacity) >= nbytes
        assert rec["pixels_out"] != 0
        if (int(params.flags) & capi.QF_VAE_FLAG_OUTPUT_IS_HOST) != 0:
            ctypes.memmove(rec["pixels_out"], int(fill_t.data_ptr()), nbytes)
            self._keep_tensor_refs.append(fill_t)
        return self._ok()

    def _impl_vae_decode_batch(self, handle: Any, params_ptr: Any) -> int:
        hid = _ptr_int(handle)
        params = _deref(params_ptr)
        if hid not in self.vae_handles or params is None:
            return self._fail(capi.QF_ERR_INVALID_ARG, "qf_vae_decode_batch: invalid handle/params")
        self.vae_batch_records.append(
            {
                "struct_size": int(params.struct_size),
                "num_items": int(params.num_items),
                "base_dims": tuple(int(d) for d in params.base.dims),
            }
        )
        if self.vae_batch_rc != capi.QF_OK:
            return self._fail(self.vae_batch_rc, f"injected batch failure rc={self.vae_batch_rc}")
        return self._ok()

    def _impl_vae_unload_vram(self, handle: Any, bytes_requested: int, out_freed_ptr: Any) -> int:
        req = int(bytes_requested)
        self.vae_unload_requests.append(req)
        if self.vae_unload_rc != capi.QF_OK:
            return self._fail(self.vae_unload_rc, f"injected unload failure rc={self.vae_unload_rc}")
        hid = _ptr_int(handle)
        if hid not in self.vae_handles:
            return self._fail(capi.QF_ERR_INVALID_ARG, "qf_vae_unload_vram: invalid handle")
        cur = self.vae_handles[hid]["resident_bytes"]
        freed = min(cur, req)
        self.vae_handles[hid]["resident_bytes"] = cur - freed
        _deref(out_freed_ptr).value = freed
        return self._ok()

    def _impl_vae_resident_vram_bytes(self, handle: Any, out_ptr: Any) -> int:
        if self.vae_resident_rc != capi.QF_OK:
            return self._fail(self.vae_resident_rc, f"injected resident failure rc={self.vae_resident_rc}")
        hid = _ptr_int(handle)
        if hid not in self.vae_handles:
            return self._fail(capi.QF_ERR_INVALID_ARG, "qf_vae_resident_vram_bytes: invalid handle")
        _deref(out_ptr).value = self.vae_handles[hid]["resident_bytes"]
        return self._ok()


# ── 1. ABI freeze, L0 zero-torch, structs & constants ───────────────────────


def test_capi_25_frozen_vae_structs_constants_and_l0_zero_torch() -> None:
    # Frozen 25-symbol signature table stays untouched
    assert len(capi._CAPI_SIGNATURES) == 25
    base_names = [n for n, _, _ in capi._CAPI_SIGNATURES]
    assert len(set(base_names)) == 25
    assert not any(n.startswith("qf_vae_") or n.startswith("qf_default_vae_") for n in base_names)

    # Optional 11-symbol VAE signature table
    assert len(capi._OPTIONAL_VAE_CAPI_SIGNATURES) == 11
    vae_names = [n for n, _, _ in capi._OPTIONAL_VAE_CAPI_SIGNATURES]
    assert len(set(vae_names)) == 11
    assert set(vae_names).isdisjoint(set(base_names))

    # Enum & flag constants (QF_DTYPE_UINT8 == 9 avoids internal DType::UINT16 == 8 collision)
    assert capi.QF_DTYPE_UINT8 == 9
    assert capi.QF_DTYPE_UINT8 not in {
        capi.QF_DTYPE_FP32,
        capi.QF_DTYPE_FP16,
        capi.QF_DTYPE_BF16,
        capi.QF_DTYPE_INT8,
        capi.QF_DTYPE_INT32,
        capi.QF_DTYPE_FP8_E4M3,
        capi.QF_DTYPE_INT4_PACKED,
        capi.QF_DTYPE_E2M1_PACKED,
        8,
    }
    assert capi.QF_VAE_LAYOUT_BCTHW == 0
    assert capi.QF_VAE_LAYOUT_BTHWC == 1
    assert capi.QF_VAE_COLOR_RAW == 0
    assert capi.QF_VAE_COLOR_RGB_01 == 1
    assert capi.QF_VAE_COLOR_RGB_U8 == 2
    assert capi.QF_VAE_TEMPORAL_AUTO == 0
    assert capi.QF_VAE_TEMPORAL_SOL_ALIGNED == 1
    assert capi.QF_VAE_TEMPORAL_CAUSAL_CONTINUOUS == 2
    assert capi.QF_VAE_FLAG_APPLY_LATENT_DENORM == 1 << 0
    assert capi.QF_VAE_FLAG_LATENT_IS_HOST == 1 << 1
    assert capi.QF_VAE_FLAG_OUTPUT_IS_HOST == 1 << 2
    assert capi.QF_VAE_FLAG_STILL_FRAME_SINGLE == 1 << 3
    assert capi.QF_VAE_FLAG_FIRST_FRAME_DWD == 1 << 4
    assert capi.QF_VAE_FLAGS_KNOWN_MASK == 0x1F

    # Exact C11 LP64 struct sizes & field offsets (redundant lowercase aliases removed)
    for removed_alias in ("QfVaeDesc", "QfVaeDecodeParams", "QfVaeDecodeBatchParams"):
        assert not hasattr(capi, removed_alias)
        assert removed_alias not in capi.__all__

    assert ctypes.sizeof(capi.QFVaeCreateParams) == 32
    assert capi.QFVaeCreateParams.struct_size.offset == 0
    assert capi.QFVaeCreateParams.weights_path.offset == 8
    assert capi.QFVaeCreateParams.device_id.offset == 16
    assert capi.QFVaeCreateParams.config_json.offset == 24

    assert ctypes.sizeof(capi.QFVaeDecodeParams) == 112
    assert capi.QFVaeDecodeParams.struct_size.offset == 0
    assert capi.QFVaeDecodeParams.latent_in.offset == 8
    assert capi.QFVaeDecodeParams.pixels_out.offset == 16
    assert capi.QFVaeDecodeParams.pixels_out_capacity.offset == 24
    assert capi.QFVaeDecodeParams.dims.offset == 32
    assert capi.QFVaeDecodeParams.latent_dtype.offset == 52
    assert capi.QFVaeDecodeParams.out_dtype.offset == 56
    assert capi.QFVaeDecodeParams.out_layout.offset == 60
    assert capi.QFVaeDecodeParams.color_space.offset == 64
    assert capi.QFVaeDecodeParams.temporal_mode.offset == 68
    assert capi.QFVaeDecodeParams.flags.offset == 72
    assert capi.QFVaeDecodeParams.t_global_offset.offset == 76
    assert capi.QFVaeDecodeParams.tile_h.offset == 80
    assert capi.QFVaeDecodeParams.tile_w.offset == 84
    assert capi.QFVaeDecodeParams.tile_overlap.offset == 88
    assert capi.QFVaeDecodeParams.tile_t.offset == 92
    assert capi.QFVaeDecodeParams.producer_stream.offset == 96
    assert capi.QFVaeDecodeParams.options_json.offset == 104

    assert ctypes.sizeof(capi.QFVaeDecodeBatchParams) == 152
    assert capi.QFVaeDecodeBatchParams.struct_size.offset == 0
    assert capi.QFVaeDecodeBatchParams.base.offset == 8
    assert capi.QFVaeDecodeBatchParams.num_items.offset == 120
    assert capi.QFVaeDecodeBatchParams.latents_in.offset == 128
    assert capi.QFVaeDecodeBatchParams.pixels_out.offset == 136
    assert capi.QFVaeDecodeBatchParams.out_capacities.offset == 144

    # L0 zero-torch isolation check in fresh subprocess
    probe = (
        "import sys; sys.modules['torch'] = None; "
        "import quantfunc.native.capi as c; import quantfunc.native.loader as l; "
        "assert c.QF_DTYPE_UINT8 == 9; assert c.QF_VAE_TEMPORAL_AUTO == 0; "
        "assert l.has_native_vae_api(None) is False; "
        "assert sys.modules.get('torch') is None"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


# ── 2. Optional 11-symbol probe + OOM callback + 25/26/36/37 compat ──────────


def test_loader_optional_vae_binding_and_idempotent_oom_cb(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(loader, "_HOST_OOM_CB_REF", None)
    monkeypatch.setattr(loader, "_HOST_OOM_CB_FN", None)
    monkeypatch.setattr(loader, "_HOST_OOM_CB_ATEXIT_REGISTERED", False)
    monkeypatch.setattr(loader, "_LIB", None)

    assert loader.has_native_vae_api(None) is False

    # 25-symbol legacy library
    lib25 = MockVaeEngineLib(include_oom_cb=False, include_vae=False)
    loader._bind(lib25)
    assert lib25._qf_has_vae_api is False
    assert loader.has_native_vae_api(lib25) is False
    assert loader._HOST_OOM_CB_REF is None

    # 26-symbol library (OOM cb without VAE API)
    atexit_regs: list[Any] = []
    monkeypatch.setattr(atexit, "register", lambda fn: atexit_regs.append(fn))
    lib26 = MockVaeEngineLib(include_oom_cb=True, include_vae=False)
    loader._bind(lib26)
    assert lib26._qf_has_vae_api is False
    assert loader.has_native_vae_api(lib26) is False
    assert len(lib26.oom_callbacks) == 1
    first_ref = loader._HOST_OOM_CB_REF
    assert first_ref is not None
    assert len(atexit_regs) == 1

    # 36-symbol library missing any 1 of the 11 VAE symbols disables native VAE
    for missing_sym, _, _ in capi._OPTIONAL_VAE_CAPI_SIGNATURES:
        lib36 = MockVaeEngineLib(include_oom_cb=True, include_vae=True, omit_vae_symbol=missing_sym)
        loader._bind(lib36)
        assert lib36._qf_has_vae_api is False
        assert loader.has_native_vae_api(lib36) is False

    # 37-symbol full library binds all 11 symbols + preserves idempotent OOM cb ref
    lib37 = MockVaeEngineLib(include_oom_cb=True, include_vae=True)
    loader._bind(lib37)
    assert lib37._qf_has_vae_api is True
    assert loader.has_native_vae_api(lib37) is True
    assert loader._HOST_OOM_CB_REF is first_ref
    assert len(atexit_regs) == 1
    for sym_name, restype, argtypes in capi._OPTIONAL_VAE_CAPI_SIGNATURES:
        fn = getattr(lib37, sym_name)
        assert fn.restype == restype
        assert fn.argtypes == argtypes

    # has_native_vae_api(None) reads loader._LIB when set
    monkeypatch.setattr(loader, "_LIB", lib37)
    assert loader.has_native_vae_api(None) is True

    # Uncached fallback probe when _qf_has_vae_api attribute is absent
    unbound_full = SimpleNamespace(
        **{sym_name: (lambda *_a, **_kw: 0) for sym_name, _, _ in capi._OPTIONAL_VAE_CAPI_SIGNATURES}
    )
    assert not hasattr(unbound_full, "_qf_has_vae_api")
    assert loader.has_native_vae_api(unbound_full) is True
    unbound_missing = SimpleNamespace(**vars(unbound_full))
    delattr(unbound_missing, "qf_vae_decode")
    assert loader.has_native_vae_api(unbound_missing) is False
    unbound_noncallable = SimpleNamespace(**vars(unbound_full))
    unbound_noncallable.qf_vae_decode = 123
    assert loader.has_native_vae_api(unbound_noncallable) is False

    loader._unregister_host_oom_reclaim_cb()
    assert loader._HOST_OOM_CB_REF is None


# ── 3. Backend resolution, QF_VAE_BACKEND precedence, routing & fallback ────


def test_backend_resolution_priority_and_invalid_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("QF_VAE_BACKEND", raising=False)
    assert resolve_vae_backend() == "auto"
    assert resolve_vae_backend("auto") == "auto"
    assert resolve_vae_backend("NATIVE") == "native"
    assert resolve_vae_backend("  python ") == "python"

    # Empty env does not override caller argument
    monkeypatch.setenv("QF_VAE_BACKEND", "   ")
    assert resolve_vae_backend("native") == "native"

    # Non-empty QF_VAE_BACKEND overrides caller argument
    monkeypatch.setenv("QF_VAE_BACKEND", "python")
    assert resolve_vae_backend("native") == "python"
    monkeypatch.setenv("QF_VAE_BACKEND", "native")
    assert resolve_vae_backend("python") == "native"

    # Invalid backend arg or invalid QF_VAE_BACKEND fails closed
    monkeypatch.delenv("QF_VAE_BACKEND", raising=False)
    for bad in ("", "  ", "triton", "cuda", 123):
        with pytest.raises(ValueError, match="Unsupported VAE backend"):
            resolve_vae_backend(bad)  # type: ignore[arg-type]

    monkeypatch.setenv("QF_VAE_BACKEND", "bogus_env")
    with pytest.raises(ValueError, match="QF_VAE_BACKEND"):
        resolve_vae_backend("auto")

    # Explicit backend="python" bypasses native even when 37-sym .so & CUDA are available
    monkeypatch.delenv("QF_VAE_BACKEND", raising=False)
    ckpt, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "sol_py.safetensors", arch="sol", num_layers=1, dim=64, heads=1, ffn_dim=128, convrot_groupsize=64
    )
    lib37 = MockVaeEngineLib(include_oom_cb=True, include_vae=True)
    loader._bind(lib37)
    monkeypatch.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib37)
    with monkeypatch.context() as mp:
        _patch_cuda_to_for_cpu_fallback(mp)
        vae_py = QuantFuncMiniMaxH3VideoVAE.from_pretrained(ckpt, device="cuda", backend="python")
    assert vae_py.backend == "python"
    assert vae_py._qf_is_native_vae is False
    assert vae_py.decoder is not None
    assert len(lib37.vae_created) == 0


def test_routing_and_fallbacks_auto_vs_native_and_groupsize_u18(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("QF_VAE_BACKEND", raising=False)
    sol_256, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "sol_256.safetensors", arch="sol", num_layers=1, dim=256, heads=4, ffn_dim=512, convrot_groupsize=256
    )
    vit_256, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "vit_256.safetensors",
        arch="vit3d",
        num_layers=1,
        dim=256,
        heads=4,
        ffn_dim=512,
        convrot_groupsize=256,
        has_encoder=False,
    )
    sol_gs64, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "sol_gs64.safetensors", arch="sol", num_layers=1, dim=64, heads=1, ffn_dim=128, convrot_groupsize=64
    )

    # (a) 37-sym .so + CUDA -> lightweight & standard video VAEs both route to native with strict allowlist config
    lib37 = MockVaeEngineLib(include_oom_cb=True, include_vae=True)
    loader._bind(lib37)
    monkeypatch.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib37)

    vae_sol = QuantFuncMiniMaxH3VideoVAE.from_pretrained(
        sol_256, device="cuda", dtype="fp16", vram_budget_bytes=4096 * (1 << 20), backend="auto"
    )
    vae_vit = QuantFuncMiniMaxH3VideoVAE.from_pretrained(
        vit_256, device="cuda", dtype="bf16", backend="auto"
    )
    vae_auto_dt = QuantFuncMiniMaxH3VideoVAE.from_pretrained(sol_256, device="cuda", dtype="auto", backend="auto")
    vae_fp32_dt = QuantFuncMiniMaxH3VideoVAE.from_pretrained(sol_256, device="cuda", dtype="fp32", backend="auto")
    vae_none_dt = QuantFuncMiniMaxH3VideoVAE.from_pretrained(sol_256, device="cuda", dtype=None, backend="auto")
    try:
        # S01: default lazy=True defers qf_vae_create until ensure()/decode()
        assert len(lib37.vae_created) == 0
        for v_lazy in (vae_sol, vae_vit, vae_auto_dt, vae_fp32_dt, vae_none_dt):
            assert v_lazy.backend == "native" and v_lazy._qf_is_native_vae is True
            assert v_lazy.materialized is False
            assert v_lazy.resident_vram_bytes() == 0
            assert v_lazy.unload_vram() == 0
            assert v_lazy.decoder is None
            assert v_lazy.ensure() is True
            assert v_lazy.materialized is True

        assert len(lib37.vae_created) == 5
        assert vae_sol.config.arch == "sol" and vae_vit.config.arch == "vit3d"

        cfg0 = lib37.vae_created[0]["config"]
        cfg1 = lib37.vae_created[1]["config"]
        assert cfg0["vae_arch"] == "minimax_h3_sol"
        assert cfg1["vae_arch"] == "minimax_h3_native"
        assert cfg0["compute_dtype"] == "fp16"
        assert cfg1["compute_dtype"] == "bf16"
        assert lib37.vae_created[2]["config"]["compute_dtype"] == "auto"
        assert lib37.vae_created[3]["config"]["compute_dtype"] == "auto"
        assert vae_fp32_dt.dtype == torch.float32
        assert lib37.vae_created[4]["config"]["compute_dtype"] == "auto"
        assert vae_none_dt.dtype == torch.float16
        assert cfg0["temporal_mode"] == "sol_aligned"
        assert cfg0["pinned_memory"] is False
        assert cfg0["offload_mode"] == "auto"
        assert cfg0["vram_budget_mb"] == 4096
        assert cfg1["pinned_memory"] is False
        assert cfg1["offload_mode"] == "auto"
        assert cfg1["vram_budget_mb"] == 0
        assert cfg0["latents_mean"] == list(DEFAULT_LATENTS_MEAN)
        assert cfg0["latents_std"] == list(DEFAULT_LATENTS_STD)
        assert cfg0["pixel_mean"] == list(IMAGENET_MEAN)
        assert cfg0["pixel_std"] == list(IMAGENET_STD)
        assert "cache_dir" not in cfg0
    finally:
        vae_sol.close()
        vae_vit.close()
        vae_auto_dt.close()
        vae_fp32_dt.close()
        vae_none_dt.close()

    # (b) CPU device: "auto" falls back cleanly to Python; "native" fails closed
    vae_cpu = QuantFuncMiniMaxH3VideoVAE.from_pretrained(sol_gs64, device="cpu", backend="auto")
    assert vae_cpu.backend == "python"
    with pytest.raises(RuntimeError, match="CUDA"):
        QuantFuncMiniMaxH3VideoVAE.from_pretrained(sol_gs64, device="cpu", backend="native")
    with monkeypatch.context() as mp:
        mp.setenv("QF_VAE_BACKEND", "native")
        with pytest.raises(RuntimeError, match="CUDA"):
            QuantFuncMiniMaxH3VideoVAE.from_pretrained(sol_gs64, device="cpu")

    # (c) attention_mode="sdpa": "auto" falls back; "native" fails closed
    with monkeypatch.context() as mp:
        _patch_cuda_to_for_cpu_fallback(mp)
        vae_sdpa = QuantFuncMiniMaxH3VideoVAE.from_pretrained(
            sol_gs64, device="cuda", attention_mode="sdpa", backend="auto"
        )
    assert vae_sdpa.backend == "python"
    with pytest.raises(RuntimeError, match="sdpa"):
        QuantFuncMiniMaxH3VideoVAE.from_pretrained(sol_gs64, device="cuda", attention_mode="sdpa", backend="native")

    # (d) 25-symbol and 26-symbol legacy .so: "auto" falls back cleanly; "native" fails closed
    for inc_oom in (False, True):
        old_lib = MockVaeEngineLib(include_oom_cb=inc_oom, include_vae=False)
        loader._bind(old_lib)
        with monkeypatch.context() as mp:
            _patch_cuda_to_for_cpu_fallback(mp)
            mp.setattr(minimax_h3_vae, "load_lib", lambda _lib=old_lib, **_kw: _lib)
            vae_fb = QuantFuncMiniMaxH3VideoVAE.from_pretrained(sol_gs64, device="cuda", backend="auto")
            assert vae_fb.backend == "python"
            assert vae_fb._qf_is_native_vae is False
            with pytest.raises(RuntimeError, match="qf_vae_\\*"):
                QuantFuncMiniMaxH3VideoVAE.from_pretrained(sol_gs64, device="cuda", backend="native")

    # (e) Missing .so (has_ready_so=False, real load_lib, _LIB=None): "auto" falls back; "native" fails closed
    with monkeypatch.context() as mp:
        _patch_cuda_to_for_cpu_fallback(mp)
        mp.setattr(minimax_h3_vae, "load_lib", minimax_h3_vae._DEFAULT_LOAD_LIB)
        mp.setattr(loader, "load_lib", minimax_h3_vae._DEFAULT_LOAD_LIB)
        mp.setattr(loader, "_LIB", None)
        mp.setattr(minimax_h3_vae, "has_ready_so", lambda **_kw: False)
        vae_no_so = QuantFuncMiniMaxH3VideoVAE.from_pretrained(sol_gs64, device="cuda", backend="auto")
        assert vae_no_so.backend == "python"
        with pytest.raises(RuntimeError, match="engine library"):
            QuantFuncMiniMaxH3VideoVAE.from_pretrained(sol_gs64, device="cuda", backend="native")

    # (f) load_lib exception: "auto" falls back; "native" fails closed
    def _boom_load(**_kw: Any) -> Any:
        raise RuntimeError("missing so on disk")

    with monkeypatch.context() as mp:
        _patch_cuda_to_for_cpu_fallback(mp)
        mp.setattr(minimax_h3_vae, "load_lib", _boom_load)
        vae_err_so = QuantFuncMiniMaxH3VideoVAE.from_pretrained(sol_gs64, device="cuda", backend="auto")
        assert vae_err_so.backend == "python"
        with pytest.raises(RuntimeError, match="missing so on disk"):
            QuantFuncMiniMaxH3VideoVAE.from_pretrained(sol_gs64, device="cuda", backend="native")

    # (g) U18: QF_ERR_UNSUPPORTED from qf_vae_create (non-256 convrot_groupsize=64)
    lib_u18 = MockVaeEngineLib(include_oom_cb=True, include_vae=True, unsupported_groupsizes=(64,))
    loader._bind(lib_u18)
    with monkeypatch.context() as mp:
        _patch_cuda_to_for_cpu_fallback(mp)
        mp.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib_u18)
        vae_u18_fb = QuantFuncMiniMaxH3VideoVAE.from_pretrained(sol_gs64, device="cuda", backend="auto")
        assert vae_u18_fb.backend == "native" and vae_u18_fb.materialized is False
        assert len(lib_u18.vae_created) == 0
        assert vae_u18_fb.ensure() is False
        assert vae_u18_fb.backend == "python"
        assert len(lib_u18.vae_created) == 1
        with pytest.raises(RuntimeError, match="unsupported convrot_groupsize=64"):
            QuantFuncMiniMaxH3VideoVAE.from_pretrained(sol_gs64, device="cuda", backend="native", lazy=False)
        vae_u18_nat = QuantFuncMiniMaxH3VideoVAE.from_pretrained(sol_gs64, device="cuda", backend="native")
        with pytest.raises(RuntimeError, match="unsupported convrot_groupsize=64"):
            vae_u18_nat.ensure()

    # (h) Non-UNSUPPORTED create error fails closed even in "auto"
    lib_bad_arg = MockVaeEngineLib(include_oom_cb=True, include_vae=True, vae_create_rc=capi.QF_ERR_INVALID_ARG)
    loader._bind(lib_bad_arg)
    with monkeypatch.context() as mp:
        mp.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib_bad_arg)
        with pytest.raises(errors.InvalidArgError):
            QuantFuncMiniMaxH3VideoVAE.from_pretrained(sol_256, device="cuda", backend="auto", lazy=False)
        vae_bad_lazy = QuantFuncMiniMaxH3VideoVAE.from_pretrained(sol_256, device="cuda", backend="auto")
        with pytest.raises(errors.InvalidArgError):
            vae_bad_lazy.ensure()


# ── 4. decode(), decode_normalized_latents_to_pixels(), decode_tiled() ──────


def test_native_decode_dtypes_flags_fused_denorm_and_tiling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("QF_VAE_BACKEND", raising=False)
    ckpt, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "sol_decode.safetensors", arch="sol", num_layers=1, dim=256, heads=4, ffn_dim=512, convrot_groupsize=256
    )

    for dt_arg, expected_torch_dt, expected_qf_dt in (
        ("fp16", torch.float16, capi.QF_DTYPE_FP16),
        ("bf16", torch.bfloat16, capi.QF_DTYPE_BF16),
        ("fp32", torch.float32, capi.QF_DTYPE_FP32),
    ):
        lib = MockVaeEngineLib(raw_decode_value=0.375, rgb01_decode_value=0.625)
        loader._bind(lib)
        with monkeypatch.context() as mp:
            mp.setattr(minimax_h3_vae, "load_lib", lambda _l=lib, **_kw: _l)
            vae = QuantFuncMiniMaxH3VideoVAE.from_pretrained(ckpt, device="cuda", dtype=dt_arg)
        try:
            # decode(z) video (T=2): RAW, BCTHW, NO APPLY_LATENT_DENORM, NO STILL_FRAME_SINGLE, dtype=compute_dtype
            z_vid = torch.zeros((1, 24, 2, 2, 2), dtype=expected_torch_dt)
            dec_out = vae.decode(z_vid)
            assert isinstance(dec_out, DecoderOutput)
            assert dec_out.sample.shape == (1, 3, 5, 32, 32)
            assert dec_out.sample.dtype == expected_torch_dt
            assert torch.allclose(dec_out.sample.float(), torch.full((1, 3, 5, 32, 32), 0.375), atol=1e-2)

            rec = lib.vae_decode_records[-1]
            assert rec["out_layout"] == capi.QF_VAE_LAYOUT_BCTHW
            assert rec["color_space"] == capi.QF_VAE_COLOR_RAW
            assert rec["temporal_mode"] == capi.QF_VAE_TEMPORAL_AUTO
            assert rec["out_dtype"] == expected_qf_dt
            assert rec["latent_dtype"] == expected_qf_dt
            assert (rec["flags"] & capi.QF_VAE_FLAG_APPLY_LATENT_DENORM) == 0
            assert (rec["flags"] & capi.QF_VAE_FLAG_STILL_FRAME_SINGLE) == 0
            assert (rec["flags"] & capi.QF_VAE_FLAG_LATENT_IS_HOST) != 0
            assert (rec["flags"] & capi.QF_VAE_FLAG_OUTPUT_IS_HOST) != 0

            # return_dict=False + still frame (T=1) -> STILL_FRAME_SINGLE set, STILL no APPLY_LATENT_DENORM
            z_still = torch.zeros((1, 24, 1, 2, 2), dtype=torch.float64)  # also tests non-standard input cast
            (still_sample,) = vae.decode(z_still, return_dict=False)
            assert still_sample.shape == (1, 3, 1, 32, 32)
            assert still_sample.dtype == expected_torch_dt
            rec_still = lib.vae_decode_records[-1]
            assert (rec_still["flags"] & capi.QF_VAE_FLAG_STILL_FRAME_SINGLE) != 0
            assert (rec_still["flags"] & capi.QF_VAE_FLAG_APPLY_LATENT_DENORM) == 0
            assert rec_still["latent_dtype"] == expected_qf_dt
        finally:
            vae.close()

    # Single-call fused decode_normalized_latents_to_pixels(clamp=True) vs unclamped clamp=False parity
    lib_norm = MockVaeEngineLib(raw_decode_value=10.0, rgb01_decode_value=0.625)
    loader._bind(lib_norm)
    with monkeypatch.context() as mp:
        mp.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib_norm)
        vae = QuantFuncMiniMaxH3VideoVAE.from_pretrained(ckpt, device="cuda", dtype="fp16")
    try:
        z_norm = torch.zeros((1, 24, 2, 2, 2), dtype=torch.float16)
        px_clamped = vae.decode_normalized_latents_to_pixels(z_norm, clamp=True)
        assert len(lib_norm.vae_decode_records) == 1
        rec_c = lib_norm.vae_decode_records[-1]
        assert rec_c["color_space"] == capi.QF_VAE_COLOR_RGB_01
        assert rec_c["out_dtype"] == capi.QF_DTYPE_FP32
        assert rec_c["out_layout"] == capi.QF_VAE_LAYOUT_BCTHW
        assert (rec_c["flags"] & capi.QF_VAE_FLAG_APPLY_LATENT_DENORM) != 0
        assert px_clamped.dtype == torch.float32
        assert torch.allclose(px_clamped, torch.full((1, 3, 5, 32, 32), 0.625), atol=1e-6)

        # Still frame clamp=True sets STILL_FRAME_SINGLE + APPLY_LATENT_DENORM
        px_still = vae.decode_normalized_latents_to_pixels(z_norm[:, :, :1, :, :], clamp=True)
        assert px_still.shape == (1, 3, 1, 32, 32)
        assert (lib_norm.vae_decode_records[-1]["flags"] & capi.QF_VAE_FLAG_STILL_FRAME_SINGLE) != 0

        # clamp=False: raw value 10.0 * pixel_std + pixel_mean stays > 1.0 (unclamped, matching Python!)
        px_unclamped = vae.decode_normalized_latents_to_pixels(z_norm, clamp=False)
        rec_uc = lib_norm.vae_decode_records[-1]
        assert rec_uc["color_space"] == capi.QF_VAE_COLOR_RAW
        assert rec_uc["out_dtype"] == capi.QF_DTYPE_FP32
        assert (rec_uc["flags"] & capi.QF_VAE_FLAG_APPLY_LATENT_DENORM) != 0
        expected_unclamped = vae.denormalize_pixels(torch.full((1, 3, 5, 32, 32), 10.0), clamp=False)
        assert torch.allclose(px_unclamped, expected_unclamped, atol=1e-6)
        assert float(px_unclamped.max().item()) > 2.0

        # decode_tiled forwarding: tile_h, tile_w, tile_overlap, tile_t + clamping + validation
        z_tile = torch.zeros((1, 24, 10, 8, 10), dtype=torch.float16)
        tiled_out = vae.decode_tiled(z_tile, tile_x=8, tile_y=6, overlap=2, tile_t=5)
        assert tiled_out.sample.shape == (1, 3, 34, 128, 160)
        assert tiled_out.sample.dtype == torch.float16
        rec_t = lib_norm.vae_decode_records[-1]
        assert (rec_t["tile_h"], rec_t["tile_w"], rec_t["tile_overlap"], rec_t["tile_t"]) == (6, 8, 2, 5)
        assert (rec_t["flags"] & capi.QF_VAE_FLAG_APPLY_LATENT_DENORM) == 0
        assert rec_t["color_space"] == capi.QF_VAE_COLOR_RAW

        # Oversized overlap clamped < min(tile_h, tile_w); return_dict=False; still frame resets tile_t=0
        (tiled_ov,) = vae.decode_tiled(z_tile, tile_x=8, tile_y=6, overlap=99, return_dict=False)
        assert tiled_ov.shape == (1, 3, 34, 128, 160)
        rec_ov = lib_norm.vae_decode_records[-1]
        assert (rec_ov["tile_h"], rec_ov["tile_w"], rec_ov["tile_overlap"], rec_ov["tile_t"]) == (6, 8, 5, 0)

        vae.decode_tiled(z_tile[:, :, :1, :, :], tile_x=4, tile_y=4, overlap=1, tile_t=5)
        assert lib_norm.vae_decode_records[-1]["tile_t"] == 0

        # decode_tiled without tile_x/tile_y forwards 0/0/0, single-axis tile_x/tile_y fills counterpart
        vae.decode_tiled(z_tile)
        rec_auto = lib_norm.vae_decode_records[-1]
        assert (rec_auto["tile_h"], rec_auto["tile_w"], rec_auto["tile_overlap"], rec_auto["tile_t"]) == (0, 0, 0, 0)
        vae.decode_tiled(z_tile, tile_x=8)
        rec_x = lib_norm.vae_decode_records[-1]
        assert (rec_x["tile_h"], rec_x["tile_w"], rec_x["tile_overlap"]) == (8, 8, 0)
        vae.decode_tiled(z_tile, tile_y=6)
        rec_y = lib_norm.vae_decode_records[-1]
        assert (rec_y["tile_h"], rec_y["tile_w"], rec_y["tile_overlap"]) == (6, 10, 0)

        # B > 1 batch decode passes B through intact; invalid shapes/NaN/wrong channels fail closed
        z_b2 = torch.zeros((2, 24, 2, 2, 2), dtype=torch.float16)
        assert vae.decode(z_b2).sample.shape == (2, 3, 5, 32, 32)
        assert lib_norm.vae_decode_records[-1]["dims"][0] == 2

        for bad_z in (
            torch.zeros((1, 24, 2, 2), dtype=torch.float16),  # 4D != 5D
            torch.zeros((0, 24, 2, 2, 2), dtype=torch.float16),  # B == 0
            torch.zeros((1, 16, 2, 2, 2), dtype=torch.float16),  # wrong channels
            torch.full((1, 24, 1, 2, 2), float("nan"), dtype=torch.float16),
            torch.full((1, 24, 1, 2, 2), float("inf"), dtype=torch.float16),
        ):
            with pytest.raises(ValueError):
                vae.decode(bad_z)
            with pytest.raises(ValueError):
                vae.decode_tiled(bad_z)
            with pytest.raises(ValueError):
                vae.decode_normalized_latents_to_pixels(bad_z)

        # Non-contiguous latent tensor triggers contiguous() normalization
        z_nc = torch.zeros((1, 24, 2, 4, 6), dtype=torch.float16).transpose(-1, -2)
        assert not z_nc.is_contiguous()
        nc_out = vae.decode(z_nc)
        assert nc_out.sample.shape == (1, 3, 5, 96, 64)
        assert lib_norm.vae_decode_records[-1]["dims"] == (1, 24, 2, 6, 4)

        # Buffer capacity protection: queried_bytes > out_buf bytes raises RuntimeError
        lib_norm.vae_query_extra_bytes = 64
        try:
            with pytest.raises(RuntimeError, match="smaller than native required size"):
                vae.decode(z_norm)
        finally:
            lib_norm.vae_query_extra_bytes = 0

        # Producer stream resolution + CUDA / cross-GPU / non-contiguous branches (pure CPU & GPU)
        assert _resolve_vae_producer_stream(z_norm) == 0
        with monkeypatch.context() as mp:
            mp.setattr(torch.cuda, "is_available", lambda: True)
            mp.setattr(torch.cuda, "current_stream", lambda _dev: SimpleNamespace(cuda_stream=0xCAFE))
            assert _resolve_vae_producer_stream(SimpleNamespace(is_cuda=True, device=torch.device("cuda", 0))) == 0xCAFE
            mp.setattr(torch.cuda, "current_stream", lambda _dev: SimpleNamespace(cuda_stream=0))
            assert _resolve_vae_producer_stream(SimpleNamespace(is_cuda=True, device=torch.device("cuda", 0))) == 1

            def _err_stream(_dev: Any) -> Any:
                raise RuntimeError("stream error")

            mp.setattr(torch.cuda, "current_stream", _err_stream)
            assert _resolve_vae_producer_stream(SimpleNamespace(is_cuda=True, device=torch.device("cuda", 0))) == 0

        z_fake_cuda = torch.zeros((1, 24, 2, 2, 3), dtype=torch.float16).transpose(-1, -2).as_subclass(_FakeCudaTensor)
        z_fake_cuda._fake_dev_idx = 1  # mismatch vs handle device_id=0 forces cross-GPU copy
        orig_empty = torch.empty
        with monkeypatch.context() as mp:
            mp.setattr(torch.cuda, "is_available", lambda: True)
            mp.setattr(torch.cuda, "current_stream", lambda _dev: SimpleNamespace(cuda_stream=0))
            mp.setattr(
                torch,
                "empty",
                lambda *a, **kw: orig_empty(
                    *a,
                    **{**kw, "device": torch.device("cpu") if getattr(kw.get("device"), "type", None) == "cuda" else kw.get("device")},
                ),
            )
            vae.decode(z_fake_cuda)
        rec_fc = lib_norm.vae_decode_records[-1]
        assert (rec_fc["flags"] & capi.QF_VAE_FLAG_LATENT_IS_HOST) == 0
        assert (rec_fc["flags"] & capi.QF_VAE_FLAG_OUTPUT_IS_HOST) == 0
        assert rec_fc["producer_stream"] == 1
        assert rec_fc["dims"] == (1, 24, 2, 3, 2)
        assert rec_fc["latent_in"] != z_fake_cuda.data_ptr()

        if torch.cuda.is_available():
            custom_stream = torch.cuda.Stream(device=0)
            z_gpu_nc = torch.zeros((1, 24, 2, 2, 4), dtype=torch.float16, device="cuda:0")[..., ::2]
            assert not z_gpu_nc.is_contiguous()
            with torch.cuda.stream(custom_stream):
                vae.decode(z_gpu_nc)
            rec_g = lib_norm.vae_decode_records[-1]
            assert rec_g["producer_stream"] == int(custom_stream.cuda_stream)
            assert (rec_g["flags"] & capi.QF_VAE_FLAG_LATENT_IS_HOST) == 0
            assert (rec_g["flags"] & capi.QF_VAE_FLAG_OUTPUT_IS_HOST) == 0
            if torch.cuda.device_count() >= 2:
                vae.to("cuda:1")
                z_src0 = torch.zeros((1, 24, 1, 2, 2), dtype=torch.float16, device="cuda:0")
                vae.decode(z_src0)
                rec_xdev = lib_norm.vae_decode_records[-1]
                assert rec_xdev["latent_in"] != int(z_src0.data_ptr())
                vae.to("cuda:0")

        for bad_kw in (
            {"tile_x": 0},
            {"tile_y": -1},
            {"overlap": -1},
            {"tile_t": -2},
            {"tile_x": True},
        ):
            with pytest.raises(ValueError):
                vae.decode_tiled(z_tile, **bad_kw)  # type: ignore[arg-type]
    finally:
        vae.close()


# ── 5. Lifecycle, VRAM, error propagation, batch & lazy encode ──────────────


def test_native_lifecycle_vram_to_cpu_del_errors_and_lazy_encode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("QF_VAE_BACKEND", raising=False)
    ckpt, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "sol_life.safetensors",
        arch="sol",
        num_layers=1,
        dim=256,
        heads=4,
        ffn_dim=512,
        convrot_groupsize=256,
        has_encoder=True,
    )
    lib = MockVaeEngineLib(vae_initial_resident_bytes=300 * (1 << 20), vae_estimate_resident_bytes=400 * (1 << 20))
    loader._bind(lib)
    monkeypatch.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib)

    vae = QuantFuncMiniMaxH3VideoVAE.from_pretrained(ckpt, device="cuda", dtype="fp16")
    assert vae.materialized is False
    assert vae.resident_vram_bytes() == 0
    assert vae.unload_vram() == 0
    assert len(lib.vae_created) == 0
    assert vae.estimate_vram().resident_weight_bytes == 400 * (1 << 20)
    assert len(lib.vae_created) == 0
    assert vae.ensure() is True
    assert vae.materialized is True
    hid0 = lib._next_vae_id

    # estimate_vram + resident + partial/full unload_vram
    est = vae.estimate_vram()
    assert est.resident_weight_bytes == 400 * (1 << 20)
    assert vae.resident_vram_bytes() == 300 * (1 << 20)
    freed_partial = vae.unload_vram(100 * (1 << 20))
    assert freed_partial == 100 * (1 << 20)
    assert vae.resident_vram_bytes() == 200 * (1 << 20)
    with pytest.raises(ValueError):
        vae.unload_vram(-1)
    with pytest.raises(ValueError):
        vae.unload_vram(True)
    with pytest.raises(ValueError):
        vae.unload_vram(capi.QF_UINT64_MAX + 1)

    # to("cpu") calls qf_vae_unload_vram(QF_UINT64_MAX); decode on CPU rejected until .to("cuda")
    vae.to("cpu")
    assert vae.device == torch.device("cpu")
    assert lib.vae_unload_requests[-1] == capi.QF_UINT64_MAX
    assert vae.resident_vram_bytes() == 0
    with pytest.raises(RuntimeError, match="CUDA"):
        vae.decode(torch.zeros((1, 24, 1, 2, 2), dtype=torch.float16))

    # to("cuda:0") restores execution; subsequent decode reloads resident bytes in mock
    vae.to("cuda:0")
    assert vae.device == torch.device("cuda", 0)
    out_after = vae.decode(torch.zeros((1, 24, 1, 2, 2), dtype=torch.float16))
    assert out_after.sample.shape == (1, 3, 1, 32, 32)
    assert vae.resident_vram_bytes() == 300 * (1 << 20)

    # to("cuda:1") destroys old handle and recreates on device_id=1
    vae.to("cuda:1")
    assert hid0 in lib.vae_destroyed
    assert lib.vae_created[-1]["device_id"] == 1
    assert vae.device == torch.device("cuda", 1)

    # Error propagation from qf_vae_decode & qf_vae_query_output_shape & qf_vae_decode_batch
    z = torch.zeros((1, 24, 2, 2, 2), dtype=torch.float16)
    for err_code, exc_cls in (
        (capi.QF_ERR_OOM, errors.OutOfMemoryError),
        (capi.QF_ERR_BUSY, errors.EngineBusyError),
        (capi.QF_ERR_UNSUPPORTED, errors.UnsupportedError),
        (capi.QF_ERR_INVALID_ARG, errors.InvalidArgError),
        (capi.QF_ERR_BACKEND, errors.BackendError),
    ):
        lib.vae_decode_rc = err_code
        with pytest.raises(exc_cls) as exc_info:
            vae.decode(z)
        assert exc_info.value.status_code == err_code
    lib.vae_decode_rc = capi.QF_OK

    lib.vae_query_rc = capi.QF_ERR_UNSUPPORTED
    with pytest.raises(errors.UnsupportedError):
        vae.decode(z)
    lib.vae_query_rc = capi.QF_OK

    # Removal of dead methods/fields verified
    assert "checkpoint_info" not in inspect.signature(QuantFuncMiniMaxH3VideoVAE.__init__).parameters
    assert not hasattr(vae._native_handle, "cold_estimate")
    assert not hasattr(vae._native_handle, "new_decode_batch_params")
    assert not hasattr(vae._native_handle, "decode_batch")

    # _make_vae_create_params device_id validation & config_dict=None
    for bad_dev in (-1, True, 1 << 31):
        with pytest.raises(ValueError, match="device_id"):
            _make_vae_create_params(lib, weights_path=ckpt, device_id=bad_dev, config_dict=None)
    p_none_cfg = _make_vae_create_params(SimpleNamespace(), weights_path=ckpt, device_id=0, config_dict=None)
    assert p_none_cfg.config_json is None

    # qf_vae_create returning QF_OK with null handle fails closed as InternalEngineError
    lib_null = MockVaeEngineLib(vae_create_null_handle=True)
    loader._bind(lib_null)
    with monkeypatch.context() as mp:
        mp.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib_null)
        with pytest.raises(errors.InternalEngineError):
            QuantFuncMiniMaxH3VideoVAE.from_pretrained(ckpt, device="cuda", backend="native", lazy=False)
        vae_null_lazy = QuantFuncMiniMaxH3VideoVAE.from_pretrained(ckpt, device="cuda", backend="native")
        with pytest.raises(errors.InternalEngineError):
            vae_null_lazy.ensure()

    # to(torch.float64) / double() fail closed on ALL paths (CPU/CUDA, gpu count independent) + _decode_native ValueError guard
    for bad_cast in (
        lambda m: m.to(torch.float64),
        lambda m: m.to(dtype=torch.float64),
        lambda m: m.to("cuda:0", torch.float64),
        lambda m: m.to("cpu", torch.float64),
        lambda m: m.double(),
    ):
        with pytest.raises(ValueError, match="Unsupported native VAE"):
            bad_cast(vae)
    assert vae.dtype == torch.float16
    assert vae.device == torch.device("cuda", 1)

    with monkeypatch.context() as mp:
        mp.setattr(vae, "_compute_dtype", torch.float64)
        with pytest.raises(ValueError, match="Unsupported native VAE"):
            vae.decode(torch.zeros((1, 24, 1, 2, 2), dtype=torch.float64))

    # Error propagation from estimate_vram / resident_vram_bytes / unload_vram
    lib.vae_estimate_rc = capi.QF_ERR_IO
    bad_est = vae.estimate_vram()
    assert bad_est.resident_weight_bytes is None and "status 4" in (bad_est.note or "")
    lib.vae_estimate_rc = capi.QF_OK

    lib.vae_resident_rc = capi.QF_ERR_BACKEND
    with pytest.raises(errors.BackendError):
        vae.resident_vram_bytes()
    lib.vae_resident_rc = capi.QF_OK

    lib.vae_unload_rc = capi.QF_ERR_INVALID_ARG
    with pytest.raises(errors.InvalidArgError):
        vae.unload_vram()
    lib.vae_unload_rc = capi.QF_OK

    # Lazy encoder on native VAE + CPU fallback device match + multi-GPU sync + decoder-only check
    assert vae.encoder is None
    px = torch.zeros((1, 3, 1, 32, 32), dtype=torch.float16)
    vae.to("cuda:0")
    enc_out = vae.encode(px)
    assert vae.encoder is not None
    assert enc_out.latent_dist.mean.shape == (1, 24, 1, 2, 2)
    norm_lat = vae.encode_pixels_to_normalized_latents(torch.full((1, 3, 1, 32, 32), 0.5))
    assert norm_lat.shape == (1, 24, 1, 2, 2)
    if torch.cuda.device_count() >= 2:
        vae.to("cuda:1")
        assert next(vae.encoder.parameters()).device == torch.device("cuda", 1)
        assert vae.encode(px).latent_dist.mean.device == torch.device("cuda", 1)
        vae.to("cuda:0")

    assert vae.decode_output_shape((1, 24, 2, 2, 2)) == (1, 3, 5, 32, 32)
    dec_only_ckpt, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "sol_dec_only.safetensors",
        arch="sol",
        num_layers=1,
        dim=256,
        heads=4,
        ffn_dim=512,
        convrot_groupsize=256,
        has_encoder=False,
    )
    vae_dec_only = QuantFuncMiniMaxH3VideoVAE.from_pretrained(dec_only_ckpt, device="cuda", dtype="fp16")
    try:
        with pytest.raises(RuntimeError, match="decoder-only"):
            vae_dec_only.encode(px)
    finally:
        vae_dec_only.close()

    # Idempotent close() + fail-closed after close
    destroyed_before_close = len(lib.vae_destroyed)
    vae.close()
    vae.close()
    assert len(lib.vae_destroyed) == destroyed_before_close + 1
    assert vae.resident_vram_bytes() == 0
    assert vae.unload_vram() == 0
    with pytest.raises(RuntimeError, match="closed"):
        vae.decode(z)

    # __del__ destroys handle on GC, and safely short-circuits when sys is None or sys.is_finalizing() is True
    vae_gc = QuantFuncMiniMaxH3VideoVAE.from_pretrained(ckpt, device="cuda", dtype="fp16")
    assert vae_gc.ensure() is True
    gc_hid = lib._next_vae_id
    del vae_gc
    gc.collect()
    assert gc_hid in lib.vae_destroyed

    vae_fin = QuantFuncMiniMaxH3VideoVAE.from_pretrained(ckpt, device="cuda", dtype="fp16")
    assert vae_fin.ensure() is True
    fin_hid = lib._next_vae_id
    with monkeypatch.context() as mp:
        mp.setattr(sys, "is_finalizing", lambda: True)
        vae_fin.__del__()
        vae_fin._native_handle.__del__()
    assert fin_hid not in lib.vae_destroyed
    vae_fin.__del__(_sys=None)
    vae_fin._native_handle.__del__(_sys=None)
    assert fin_hid not in lib.vae_destroyed
    vae_fin.close()
    assert fin_hid in lib.vae_destroyed


def test_native_vae_clean_cpython_exit_without_close(tmp_path: Path) -> None:
    """Real CPython 3.12 process shutdown with live native VAE (no .close()) emits zero stderr/TypeError."""
    ckpt, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "exit_probe.safetensors", arch="sol", num_layers=1, dim=256, heads=4, ffn_dim=512, convrot_groupsize=256
    )
    script = textwrap.dedent(
        f"""
        import sys
        sys.path.insert(0, {str(REPO_ROOT / 'tests')!r})
        import torch
        from test_minimax_h3_vae_native import MockVaeEngineLib
        from quantfunc.models import minimax_h3_vae
        from quantfunc.native import loader
        lib = MockVaeEngineLib(include_oom_cb=True, include_vae=True)
        loader._bind(lib)
        minimax_h3_vae.load_lib = lambda **_kw: lib
        vae = minimax_h3_vae.QuantFuncMiniMaxH3VideoVAE.from_pretrained(
            {str(ckpt)!r}, device="cuda", dtype="fp16", backend="native"
        )
        vae.decode(torch.zeros((1, 24, 1, 2, 2), dtype=torch.float16))
        # Intentionally leave `vae` unclosed across interpreter finalization!
        """
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        [sys.executable, "-B", "-W", "ignore::FutureWarning", "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Exception ignored" not in proc.stderr
    assert "TypeError" not in proc.stderr
    assert proc.stderr == "", f"Unexpected stderr at interpreter exit:\n{proc.stderr}"


# ── 6. Forbidden term & non-4-SM leak guard ─────────────────────────────────


def test_zero_forbidden_terms_in_modified_sdk_files() -> None:
    forbidden = (
        ("competitor token", re.compile(r"\bt" + "ela" + r"\b", re.IGNORECASE)),
        ("non-4SM token", re.compile(r"\bSM(?:" + "80|90|100|103" + r")\b", re.IGNORECASE)),
        ("cloud GPU brand", re.compile(r"\b(?:" + "|".join(("A" + "100", "H" + "100", "H" + "200", "B" + "100", "B" + "200", "GB" + "300")) + r")\b", re.IGNORECASE)),
        ("legacy quant token", re.compile("sv" + "dq", re.IGNORECASE)),
        ("cloud client token", re.compile("QuantFunc" + "CloudClient")),
        ("comfy token", re.compile("comfy" + "ui", re.IGNORECASE)),
    )
    targets = (
        REPO_ROOT / "quantfunc" / "native" / "capi.py",
        REPO_ROOT / "quantfunc" / "native" / "handle.py",
        REPO_ROOT / "quantfunc" / "native" / "loader.py",
        REPO_ROOT / "quantfunc" / "core" / "config.py",
        REPO_ROOT / "quantfunc" / "models" / "minimax_h3_vae.py",
        REPO_ROOT / "quantfunc" / "pipelines" / "minimax_h3.py",
        REPO_ROOT / "quantfunc" / "pipelines" / "minimax_h3_image.py",
        REPO_ROOT / "tests" / "test_minimax_h3_vae_agile_loading.py",
        Path(__file__).resolve(),
    )
    for path in targets:
        text = path.read_text(encoding="utf-8")
        for label, pat in forbidden:
            assert pat.search(text) is None, f"Forbidden {label} found in {path.relative_to(REPO_ROOT)}"


# ── 7. Real source-mutated mutation tests (must turn RED when broken) ───────


def test_real_mutations_turn_red(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ckpt_256, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "mut_256.safetensors", arch="sol", num_layers=1, dim=256, heads=4, ffn_dim=512, convrot_groupsize=256
    )
    ckpt_64, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "mut_64.safetensors", arch="sol", num_layers=1, dim=64, heads=1, ffn_dim=128, convrot_groupsize=64
    )

    # M1: Mutating decode_tiled to drop overlap clamping -> oversized overlap leaks past < min(tile_h, tile_w) -> RED
    tiled_src = textwrap.dedent(inspect.getsource(QuantFuncMiniMaxH3VideoVAE.decode_tiled))
    mut_tiled_src = tiled_src.replace(
        "ov_lat = 0 if overlap is None else min(int(overlap), max(0, min(th_lat, tw_lat) - 1))",
        "ov_lat = 0 if overlap is None else int(overlap)",
        1,
    )
    assert mut_tiled_src != tiled_src
    ns_tiled: dict[str, Any] = {}
    exec(mut_tiled_src, minimax_h3_vae.__dict__, ns_tiled)

    lib = MockVaeEngineLib()
    loader._bind(lib)
    with monkeypatch.context() as mp:
        mp.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib)
        vae = QuantFuncMiniMaxH3VideoVAE.from_pretrained(ckpt_256, device="cuda", dtype="fp16")
    try:
        z_t = torch.zeros((1, 24, 2, 8, 10), dtype=torch.float16)
        vae.decode_tiled(z_t, tile_x=8, tile_y=6, overlap=99)
        assert lib.vae_decode_records[-1]["tile_overlap"] < min(6, 8)
        with monkeypatch.context() as mp:
            mp.setattr(QuantFuncMiniMaxH3VideoVAE, "decode_tiled", ns_tiled["decode_tiled"])
            vae.decode_tiled(z_t, tile_x=8, tile_y=6, overlap=99)
            with pytest.raises(AssertionError):
                assert lib.vae_decode_records[-1]["tile_overlap"] < min(6, 8)

        # M2: Mutating QuantFuncMiniMaxH3VideoVAE.decode to set apply_denorm=True -> turns RED
        dec_src = textwrap.dedent(inspect.getsource(QuantFuncMiniMaxH3VideoVAE.decode))
        mut_dec_src = dec_src.replace("apply_denorm=False,", "apply_denorm=True,", 1)
        assert mut_dec_src != dec_src
        ns_dec: dict[str, Any] = {}
        exec(mut_dec_src, minimax_h3_vae.__dict__, ns_dec)

        z = torch.zeros((1, 24, 2, 2, 2), dtype=torch.float16)
        vae.decode(z)
        assert (lib.vae_decode_records[-1]["flags"] & capi.QF_VAE_FLAG_APPLY_LATENT_DENORM) == 0

        with monkeypatch.context() as mp:
            mp.setattr(QuantFuncMiniMaxH3VideoVAE, "decode", ns_dec["decode"])
            vae.decode(z)
            with pytest.raises(AssertionError):
                assert (lib.vae_decode_records[-1]["flags"] & capi.QF_VAE_FLAG_APPLY_LATENT_DENORM) == 0

        # M7: Mutating _require_qf_vae_dtype to bypass ValueError -> to(torch.float64) fails to reject -> RED
        req_src = textwrap.dedent(inspect.getsource(minimax_h3_vae._require_qf_vae_dtype))
        mut_req_src = req_src.replace("if qf_dt is None:", "if False:", 1).replace(
            "return qf_dt", "return 0 if qf_dt is None else qf_dt", 1
        )
        assert mut_req_src != req_src
        ns_req: dict[str, Any] = {}
        exec(mut_req_src, minimax_h3_vae.__dict__, ns_req)
        with monkeypatch.context() as mp:
            mp.setattr(minimax_h3_vae, "_require_qf_vae_dtype", ns_req["_require_qf_vae_dtype"])
            with pytest.raises(pytest.fail.Exception):
                with pytest.raises(ValueError, match="Unsupported native VAE"):
                    vae.to(torch.float64)
        vae.to(torch.float16)
    finally:
        vae.close()

    # M3: Mutating decode_normalized_latents_to_pixels to drop APPLY_LATENT_DENORM -> turns RED
    norm_src = textwrap.dedent(inspect.getsource(QuantFuncMiniMaxH3VideoVAE.decode_normalized_latents_to_pixels))
    mut_norm_src = norm_src.replace("apply_denorm=True,", "apply_denorm=False,", 1)
    assert mut_norm_src != norm_src
    ns_norm: dict[str, Any] = {}
    exec(mut_norm_src, minimax_h3_vae.__dict__, ns_norm)

    with monkeypatch.context() as mp:
        mp.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib)
        vae2 = QuantFuncMiniMaxH3VideoVAE.from_pretrained(ckpt_256, device="cuda", dtype="fp16")
    try:
        z = torch.zeros((1, 24, 2, 2, 2), dtype=torch.float16)
        vae2.decode_normalized_latents_to_pixels(z, clamp=True)
        assert (lib.vae_decode_records[-1]["flags"] & capi.QF_VAE_FLAG_APPLY_LATENT_DENORM) != 0

        with monkeypatch.context() as mp:
            mp.setattr(
                QuantFuncMiniMaxH3VideoVAE,
                "decode_normalized_latents_to_pixels",
                ns_norm["decode_normalized_latents_to_pixels"],
            )
            vae2.decode_normalized_latents_to_pixels(z, clamp=True)
            with pytest.raises(AssertionError):
                assert (lib.vae_decode_records[-1]["flags"] & capi.QF_VAE_FLAG_APPLY_LATENT_DENORM) != 0
    finally:
        vae2.close()

    # M4: Mutating loader._bind_optional_vae to mark _qf_has_vae_api=True even on missing symbol -> turns RED
    bind_src = textwrap.dedent(inspect.getsource(loader._bind_optional_vae))
    mut_bind_src = bind_src.replace("lib._qf_has_vae_api = False", "lib._qf_has_vae_api = True", 1)
    assert mut_bind_src != bind_src
    ns_bind: dict[str, Any] = {}
    exec(mut_bind_src, loader.__dict__, ns_bind)

    lib25 = MockVaeEngineLib(include_oom_cb=False, include_vae=False)
    ns_bind["_bind_optional_vae"](lib25)
    with pytest.raises(AssertionError):
        assert loader.has_native_vae_api(lib25) is False

    # M5: Mutating _try_load_native_vae_handle to ignore require_native on UnsupportedError -> turns RED
    try_src = textwrap.dedent(inspect.getsource(minimax_h3_vae._try_load_native_vae_handle))
    mut_try_src = try_src.replace("if require_native:\n            raise RuntimeError(str(exc)) from exc", "pass", 1)
    assert mut_try_src != try_src
    ns_try: dict[str, Any] = {}
    exec(mut_try_src, minimax_h3_vae.__dict__, ns_try)

    lib_u18 = MockVaeEngineLib(unsupported_groupsizes=(64,))
    loader._bind(lib_u18)
    with monkeypatch.context() as mp:
        _patch_cuda_to_for_cpu_fallback(mp)
        mp.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib_u18)
        mp.setattr(minimax_h3_vae, "_try_load_native_vae_handle", ns_try["_try_load_native_vae_handle"])
        with pytest.raises(pytest.fail.Exception):
            with pytest.raises(RuntimeError, match="unsupported convrot_groupsize=64"):
                QuantFuncMiniMaxH3VideoVAE.from_pretrained(ckpt_64, device="cuda", backend="native", lazy=False)

    # M6: Mutating QuantFuncMiniMaxH3VideoVAE.__del__ to bypass sys.is_finalizing() guard -> turns RED
    del_src = textwrap.dedent(inspect.getsource(QuantFuncMiniMaxH3VideoVAE.__del__))
    mut_del_src = del_src.replace(
        'if _sys is None or getattr(_sys, "is_finalizing", lambda: True)():',
        "if False:",
        1,
    )
    assert mut_del_src != del_src
    ns_del: dict[str, Any] = {}
    exec(mut_del_src, minimax_h3_vae.__dict__, ns_del)

    with monkeypatch.context() as mp:
        mp.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib)
        vae_m6 = QuantFuncMiniMaxH3VideoVAE.from_pretrained(ckpt_256, device="cuda", dtype="fp16", lazy=False)
    m6_hid = lib._next_vae_id
    with monkeypatch.context() as mp:
        mp.setattr(QuantFuncMiniMaxH3VideoVAE, "__del__", ns_del["__del__"])
        mp.setattr(sys, "is_finalizing", lambda: True)
        vae_m6.__del__()
    with pytest.raises(AssertionError):
        assert m6_hid not in lib.vae_destroyed
