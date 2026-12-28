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

from quantfunc.core import checkpoint as ckpt_mod
from quantfunc.core import quant_ops as quant_ops_mod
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
        super().__init__(include_vae_encode=False)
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

    # __del__ enqueues handle non-blockingly on GC (drained at safe non-GC boundary), and short-circuits when finalizing
    vae_gc = QuantFuncMiniMaxH3VideoVAE.from_pretrained(ckpt, device="cuda", dtype="fp16")
    assert vae_gc.ensure() is True
    gc_hid = lib._next_vae_id
    del vae_gc
    gc.collect()
    from quantfunc.native import handle as qf_handle

    qf_handle._drain_deferred_raw_c_destroys(suppress_errors=True)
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
    from tests._source_map import resolve_logical_paths

    targets = (
        REPO_ROOT / "quantfunc" / "native" / "capi.py",
        *resolve_logical_paths(REPO_ROOT, "quantfunc/native/handle.py"),
        *resolve_logical_paths(REPO_ROOT, "quantfunc/native/loader.py"),
        REPO_ROOT / "quantfunc" / "core" / "config.py",
        *resolve_logical_paths(REPO_ROOT, "quantfunc/models/minimax_h3_vae.py"),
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
        "if _sys is None or _sys.is_finalizing():",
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
        from quantfunc.native import handle as qf_handle

        qf_handle._drain_deferred_raw_c_destroys(suppress_errors=True)
    with pytest.raises(AssertionError):
        assert m6_hid not in lib.vae_destroyed


# ── 8. S07 + M-S4a/b/c: Sealed & Unsealed 4-bit H3 Video VAE Full Lifecycle ──


def _write_raw_safetensors_file(
    path: Path,
    tensor_specs: dict[str, tuple[str, list[int], bytes]],
    metadata: dict[str, str] | None = None,
) -> Path:
    import struct as _st

    header: dict[str, Any] = {}
    if metadata is not None:
        header["__metadata__"] = dict(metadata)
    offset = 0
    chunks: list[bytes] = []
    for name, (dtype_str, shape, raw_bytes) in tensor_specs.items():
        nbytes = len(raw_bytes)
        header[name] = {"dtype": dtype_str, "shape": list(shape), "data_offsets": [offset, offset + nbytes]}
        chunks.append(raw_bytes)
        offset += nbytes
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(_st.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"".join(chunks))
    return path


def _build_sealed_h3_video_vae_ckpt(
    path: Path,
    *,
    latent_channels: int = 24,
    extra_tensors: dict[str, tuple[str, list[int], bytes]] | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> Path:
    ch = 4
    specs: dict[str, tuple[str, list[int], bytes]] = {
        "encoder.conv_in.weight": ("BF16", [ch, 3, 1, 1, 1], b"\x00\x3c" * (ch * 3)),
        "encoder.down.0.block.0.conv1.weight": ("BF16", [ch, ch, 1, 1, 1], b"\x00\x3c" * (ch * ch)),
        "encoder.conv_out.weight": ("BF16", [2 * latent_channels, ch, 1, 1, 1], b"\x00\x3c" * (2 * latent_channels * ch)),
        "qf_sealed_blob_0": ("U8", [16], b"\xaa" * 16),
    }
    if extra_tensors:
        specs.update(extra_tensors)
    meta: dict[str, Any] = {
        "quantfunc_metadata_kv": "1",
        "quantfunc_model_id": "h3_video_vae_36l_sealed",
    }
    if extra_meta:
        meta.update(extra_meta)
    return _write_raw_safetensors_file(
        path,
        specs,
        metadata=meta,
    )


def _build_unsealed_4bit_h3_vae_ckpt(
    path: Path,
    *,
    weight_suffix: str = ".qw_i4_packed",
    weight_dtype: str = "U8",
    scale_suffix: str = ".weight_scale",
    scale_dtype: str = "F16",
    weight_scale_2_dtype: str | None = None,
    input_scale_dtype: str | None = None,
    block_prefix: str = "decoder.blocks.",
    extra_metadata: dict[str, str] | None = None,
    bad_packed_cols: int = 0,
    omit_scale: bool = False,
    quant_format: str | None = None,
    linear_dtype: str | None = None,
) -> Path:
    dim = 64
    ffn = 128
    lat_c = 24
    out_proj = 3 * 4 * 16 * 16
    specs: dict[str, tuple[str, list[int], bytes]] = {
        "decoder.x_embedder.weight": ("F16", [dim, lat_c], b"\x00\x3c" * (dim * lat_c)),
        "decoder.norm_out.weight": ("F16", [dim], b"\x00\x3c" * dim),
        "decoder.proj_out.weight": ("F16", [out_proj, dim], b"\x00\x3c" * (out_proj * dim)),
        f"{block_prefix}0.norm1.weight": ("F16", [dim], b"\x00\x3c" * dim),
        f"{block_prefix}0.norm2.weight": ("F16", [dim], b"\x00\x3c" * dim),
        f"{block_prefix}0.scale1": ("F16", [dim], b"\x00\x3c" * dim),
        f"{block_prefix}0.scale2": ("F16", [dim], b"\x00\x3c" * dim),
    }
    if "transformer_blocks." in block_prefix:
        specs["post_quant_conv.weight"] = (
            "F16",
            [lat_c, lat_c, 1, 1, 1],
            b"\x00\x3c" * (lat_c * lat_c),
        )
    linears = (
        ("attn.to_qkv", 3 * dim, dim),
        ("attn.to_out", dim, dim),
        ("ff.w1", 2 * ffn, dim),
        ("ff.w2", dim, ffn),
    )

    def _elem_bytes(dt: str) -> int:
        return 4 if dt in ("F32", "I32") else (1 if dt in ("U8", "I8", "F8_E4M3") else 2)

    scale_elem_bytes = _elem_bytes(scale_dtype)
    qmeta_layers: dict[str, Any] = {}
    for lin_name, out_f, in_f in linears:
        base = f"{block_prefix}0.{lin_name}"
        cols = (in_f // 2) + (bad_packed_cols if lin_name == "attn.to_qkv" else 0)
        specs[f"{base}{weight_suffix}"] = (weight_dtype, [out_f, cols], b"\x11" * (out_f * cols))
        if not omit_scale:
            specs[f"{base}{scale_suffix}"] = (scale_dtype, [out_f], b"\x01" * (out_f * scale_elem_bytes))
        if weight_scale_2_dtype is not None:
            specs[f"{base}.weight_scale_2"] = (
                weight_scale_2_dtype,
                [out_f],
                b"\x01" * (out_f * _elem_bytes(weight_scale_2_dtype)),
            )
        if input_scale_dtype is not None:
            specs[f"{base}.input_scale"] = (
                input_scale_dtype,
                [1],
                b"\x01" * _elem_bytes(input_scale_dtype),
            )
        if quant_format is not None:
            entry: dict[str, Any] = {"format": quant_format}
            if linear_dtype is not None:
                entry["linear_dtype"] = linear_dtype
            qmeta_layers[base] = entry

    meta: dict[str, str] = {}
    if qmeta_layers:
        meta["_quantization_metadata"] = json.dumps({"layers": qmeta_layers})
    if extra_metadata:
        meta.update(extra_metadata)
    return _write_raw_safetensors_file(path, specs, metadata=meta or None)


class _H3EncodeMockVaeLib(MockVaeEngineLib):
    """Mock engine enforcing real qf_vae_encode flag exclusivity, 2*C moments, and optional auth echo."""

    def __init__(
        self,
        *,
        latent_channels: int = 24,
        has_encoder_flag: bool = True,
        include_vae_encode: bool = True,
        engine_version: tuple[int, int, int] = (0, 0, 28),
        echo_api_key_on_create_err: bool = False,
        echo_secret_on_op_err: str | None = None,
        **kw: Any,
    ) -> None:
        super().__init__(**kw)
        self._qf_engine_version = engine_version
        self._enc_latent_c = int(latent_channels)
        self.has_encoder_flag = bool(has_encoder_flag)
        self.echo_api_key_on_create_err = bool(echo_api_key_on_create_err)
        self.echo_secret_on_op_err = echo_secret_on_op_err
        self.h3_encode_records: list[dict[str, Any]] = []
        if not include_vae_encode:
            for sym_name in (
                "qf_default_vae_encode_params",
                "qf_vae_has_encoder",
                "qf_vae_query_encode_output_shape",
                "qf_vae_encode",
            ):
                if hasattr(self, sym_name):
                    delattr(self, sym_name)
        else:
            self.qf_default_vae_encode_params = _FakeSym(self._h3_default_encode_params)
            self.qf_vae_has_encoder = _FakeSym(self._h3_has_encoder)
            self.qf_vae_query_encode_output_shape = _FakeSym(self._h3_query_encode_output_shape)
            self.qf_vae_encode = _FakeSym(self._h3_encode)

    def _impl_vae_create(self, params_ptr: Any, out_ptr: Any) -> int:
        if self.echo_api_key_on_create_err:
            params = _deref(params_ptr)
            raw_cfg = _decode_cstr(params.config_json) if params is not None else ""
            cfg = json.loads(raw_cfg) if raw_cfg else {}
            leaked = cfg.get("api_key", "")
            return self._fail(capi.QF_ERR_AUTH, f"auth failed for key={leaked}")
        return super()._impl_vae_create(params_ptr, out_ptr)

    def _h3_default_encode_params(self) -> capi.QFVaeEncodeParams:
        # Mirror native qf_default_vae_encode_params which defaults APPLY_LATENT_NORM on!
        p = capi.QFVaeEncodeParams(struct_size=ctypes.sizeof(capi.QFVaeEncodeParams))
        p.flags = capi.QF_VAE_ENC_FLAG_APPLY_LATENT_NORM
        return p

    def _h3_has_encoder(self, vae: Any, out_has_ptr: Any) -> int:
        out_has = _deref(out_has_ptr)
        if _ptr_int(vae) == 0 or out_has is None:
            return self._fail(capi.QF_ERR_INVALID_ARG, "qf_vae_has_encoder: invalid args")
        out_has.value = 1 if self.has_encoder_flag else 0
        return self._ok()

    def _h3_check_flags(self, flags: int) -> int | None:
        if (flags & capi.QF_VAE_ENC_FLAG_APPLY_LATENT_NORM) and (flags & capi.QF_VAE_ENC_FLAG_RETURN_MOMENTS):
            return self._fail(capi.QF_ERR_INVALID_ARG, "CA_VE_FLGM: APPLY_LATENT_NORM conflicts with RETURN_MOMENTS")
        return None

    def _h3_query_encode_output_shape(
        self, vae: Any, params_ptr: Any, out_dims: Any, out_bytes_ptr: Any
    ) -> int:
        params = _deref(params_ptr)
        if _ptr_int(vae) == 0 or params is None:
            return self._fail(capi.QF_ERR_INVALID_ARG, "invalid args")
        bad = self._h3_check_flags(int(params.flags))
        if bad is not None:
            return bad
        b, _c, t, h, w = (int(params.dims[i]) for i in range(5))
        out_c = (2 * self._enc_latent_c) if (int(params.flags) & capi.QF_VAE_ENC_FLAG_RETURN_MOMENTS) else self._enc_latent_c
        od = [b, out_c, max(1, (t - 1) // 4 + 1), max(1, h // 16), max(1, w // 16)]
        for idx, val in enumerate(od):
            out_dims[idx] = val
        out_b = _deref(out_bytes_ptr)
        if out_b is not None:
            out_b.value = od[0] * od[1] * od[2] * od[3] * od[4] * 2
        return self._ok()

    def _impl_vae_query_output_shape(
        self, handle: Any, params_ptr: Any, out_dims_ptr: Any, out_bytes_ptr: Any
    ) -> int:
        if self.vae_query_rc != capi.QF_OK and self.echo_secret_on_op_err:
            return self._fail(self.vae_query_rc, f"query failed token={self.echo_secret_on_op_err}")
        return super()._impl_vae_query_output_shape(handle, params_ptr, out_dims_ptr, out_bytes_ptr)

    def _impl_vae_unload_vram(self, handle: Any, bytes_requested: int, out_freed_ptr: Any) -> int:
        if self.vae_unload_rc != capi.QF_OK and self.echo_secret_on_op_err:
            return self._fail(self.vae_unload_rc, f"unload failed token={self.echo_secret_on_op_err}")
        return super()._impl_vae_unload_vram(handle, bytes_requested, out_freed_ptr)

    def _impl_vae_resident_vram_bytes(self, handle: Any, out_bytes_ptr: Any) -> int:
        if self.vae_resident_rc != capi.QF_OK and self.echo_secret_on_op_err:
            return self._fail(self.vae_resident_rc, f"resident failed token={self.echo_secret_on_op_err}")
        return super()._impl_vae_resident_vram_bytes(handle, out_bytes_ptr)

    def _h3_encode(self, vae: Any, params_ptr: Any) -> int:
        params = _deref(params_ptr)
        if _ptr_int(vae) == 0 or params is None:
            return self._fail(capi.QF_ERR_INVALID_ARG, "invalid args")
        bad = self._h3_check_flags(int(params.flags))
        if bad is not None:
            return bad
        b, _c, t, h, w = (int(params.dims[i]) for i in range(5))
        out_c = (2 * self._enc_latent_c) if (int(params.flags) & capi.QF_VAE_ENC_FLAG_RETURN_MOMENTS) else self._enc_latent_c
        od = (b, out_c, max(1, (t - 1) // 4 + 1), max(1, h // 16), max(1, w // 16))
        dt = self._torch_dtype_for_qf(int(params.out_dtype))
        fill_t = torch.full(od, 0.25, dtype=dt).contiguous()
        nbytes = int(fill_t.numel()) * int(fill_t.element_size())
        out_ptr = _ptr_int(params.latent_out)
        if out_ptr != 0 and (int(params.flags) & capi.QF_VAE_ENC_FLAG_OUTPUT_IS_HOST) != 0:
            assert int(params.latent_out_capacity) >= nbytes
            ctypes.memmove(out_ptr, int(fill_t.data_ptr()), nbytes)
            self._keep_tensor_refs.append(fill_t)
        self.h3_encode_records.append(
            {
                "color_space": int(params.color_space),
                "in_layout": int(params.in_layout),
                "flags": int(params.flags),
                "dims": [int(params.dims[i]) for i in range(5)],
            }
        )
        return self._ok()


def test_sealed_and_unsealed_4bit_h3_vae_full_lifecycle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """S07 + M-S4a/b/c: Sealed & unsealed 4-bit H3 VAE routing, auth redaction, native encode protocol, fail-closed & mutations."""
    from quantfunc.core.quant_ops import SUPPORTED_4BIT_FORMATS, parse_comfy_quant_entry
    from quantfunc.models import vae as vae_mod

    # 1. parse_comfy_quant_entry strict allow_4bit=False default & allow_4bit=True + linear_dtype validation
    for fmt_4b in sorted(SUPPORTED_4BIT_FORMATS):
        with pytest.raises(ValueError, match="Unsupported quantization format"):
            parse_comfy_quant_entry({"format": fmt_4b})
        meta_ok = parse_comfy_quant_entry({"format": fmt_4b}, allow_4bit=True)
        assert meta_ok.is_4bit is True and meta_ok.fmt == fmt_4b
    conv_4b_fmt = "convrot_" + "w" + "4a4"
    for good_ld in ("", "int8", "int4"):
        assert parse_comfy_quant_entry({"format": conv_4b_fmt, "linear_dtype": good_ld}, allow_4bit=True).is_4bit
    for bad_ld in ("fp8", "fp16", 123):
        with pytest.raises(ValueError, match="linear_dtype"):
            parse_comfy_quant_entry({"format": conv_4b_fmt, "linear_dtype": bad_ld}, allow_4bit=True)

    # 2. Sealed H3 Video VAE detection (24-ch & non-24-ch 16-ch placeholder) + forged header rejection
    sealed_24 = _build_sealed_h3_video_vae_ckpt(tmp_path / "h3_sealed_24.safetensors", latent_channels=24)
    sealed_16 = _build_sealed_h3_video_vae_ckpt(tmp_path / "h3_sealed_16.safetensors", latent_channels=16)
    info_s24 = minimax_h3_vae.detect_minimax_h3_vae_checkpoint(sealed_24)
    assert info_s24.is_sealed is True and info_s24.is_4bit is True and info_s24.requires_native is True
    assert info_s24.arch == "sealed_h3" and info_s24.latent_channels == 24 and info_s24.vae_ratio == 16 and info_s24.vae_ratio_t == 4
    fast_info = vae_mod.detect_fast_vae_checkpoint(sealed_24)
    assert fast_info.family == "h3" and fast_info.arch == "minimax_h3_sealed"
    assert fast_info.quant == "quantfunc_sealed" and fast_info.latent_channels == 24

    info_s16 = minimax_h3_vae.detect_minimax_h3_vae_checkpoint(sealed_16)
    lm16, ls16 = minimax_h3_vae._resolve_latents_stats(info_s16, None, None)
    assert lm16 == (0.0,) * 16 and ls16 == (1.0,) * 16

    for excl_name, excl_spec in (
        ("forged_up.safetensors", {"decoder.up_blocks.0.weight": ("BF16", [4, 4, 1, 1], b"\x00\x3c" * 16)}),
        ("forged_down.safetensors", {"encoder.down_blocks.0.weight": ("BF16", [4, 4, 1, 1], b"\x00\x3c" * 16)}),
        ("forged_cin.safetensors", {"decoder.conv_in.conv.weight": ("BF16", [4, 4, 1, 1, 1], b"\x00\x3c" * 16)}),
        ("forged_aud.safetensors", {"pre_block.attn.zero_k_bias": ("BF16", [4], b"\x00\x3c" * 4)}),
    ):
        forged_p = _build_sealed_h3_video_vae_ckpt(tmp_path / excl_name, extra_tensors=excl_spec)
        with pytest.raises(ValueError):
            minimax_h3_vae.detect_minimax_h3_vae_checkpoint(forged_p)

    # 3. load_vae() forwards cache_dir/api_key/server_url/license_path, sends vae_arch="auto", omits latents_mean/std, redacts api_key
    secret_key = "qf_" + ("1234567890abcdef" * 4)
    fake_cache = str(tmp_path / "auth_cache")
    fake_lic = str(tmp_path / "license.lic")
    lib_enc = _H3EncodeMockVaeLib(latent_channels=24)
    loader._bind(lib_enc)
    monkeypatch.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib_enc)
    monkeypatch.delenv("QF_VAE_BACKEND", raising=False)

    vae_s = vae_mod.load_vae(
        sealed_24,
        device="cuda",
        dtype="fp16",
        lazy=True,
        cache_dir=fake_cache,
        api_key=secret_key,
        server_url="https://service.quantfunc.com",
        license_path=fake_lic,
    )
    try:
        assert isinstance(vae_s, QuantFuncMiniMaxH3VideoVAE)
        assert vae_s._native_handle is not None
        assert "api_key" not in vae_s._native_handle.create_cfg
        assert secret_key not in str(vae_s._native_handle.create_cfg)
        assert secret_key not in repr(vae_s._native_handle)

        # Native encode() materializes handle, sends exact C-API protocol, and never loads Python encoder
        px = torch.zeros((1, 3, 1, 32, 32), dtype=torch.float16)
        enc_out = vae_s.encode(px)
        assert vae_s.encoder is None and vae_s.quant_conv is None
        assert enc_out.latent_dist.mean.shape == (1, 24, 1, 2, 2)
        assert len(lib_enc.vae_created) == 1
        wire_cfg = lib_enc.vae_created[0]["config"]
        assert wire_cfg["vae_arch"] == "auto"
        assert "latents_mean" not in wire_cfg and "latents_std" not in wire_cfg
        assert wire_cfg["api_key"] == secret_key
        assert wire_cfg["server_url"] == "https://service.quantfunc.com"
        assert wire_cfg["cache_dir"] == fake_cache
        assert wire_cfg["license_path"] == fake_lic
        # Real handle also redacts api_key from create_cfg & repr
        assert "api_key" not in vae_s._native_handle._real.create_cfg
        assert secret_key not in repr(vae_s._native_handle._real)

        rec = lib_enc.h3_encode_records[-1]
        assert rec["color_space"] == capi.QF_VAE_COLOR_RAW
        assert rec["in_layout"] == capi.QF_VAE_LAYOUT_BCTHW
        assert (rec["flags"] & capi.QF_VAE_ENC_FLAG_APPLY_LATENT_NORM) == 0
        assert (rec["flags"] & capi.QF_VAE_ENC_FLAG_RETURN_MOMENTS) != 0

        # Mutation M-S4a: leaving APPLY_LATENT_NORM set triggers CA_VE_FLGM -> RED!
        enc_src = textwrap.dedent(inspect.getsource(QuantFuncMiniMaxH3VideoVAE._encode_native))
        mut_a = enc_src.replace(
            "(int(params.flags) & ~QF_VAE_ENC_FLAG_APPLY_LATENT_NORM) | QF_VAE_ENC_FLAG_RETURN_MOMENTS",
            "int(params.flags) | QF_VAE_ENC_FLAG_APPLY_LATENT_NORM | QF_VAE_ENC_FLAG_RETURN_MOMENTS",
            1,
        )
        assert mut_a != enc_src
        ns_a: dict[str, Any] = {}
        exec(mut_a, minimax_h3_vae.__dict__, ns_a)
        with monkeypatch.context() as mp:
            mp.setattr(QuantFuncMiniMaxH3VideoVAE, "_encode_native", ns_a["_encode_native"])
            with pytest.raises(errors.InvalidArgError, match="CA_VE_FLGM"):
                vae_s.encode(px)

        # Mutation M-S4b: clearing RETURN_MOMENTS returns C instead of 2*C -> RED!
        mut_b = enc_src.replace(
            "(int(params.flags) & ~QF_VAE_ENC_FLAG_APPLY_LATENT_NORM) | QF_VAE_ENC_FLAG_RETURN_MOMENTS",
            "int(params.flags) & ~QF_VAE_ENC_FLAG_APPLY_LATENT_NORM",
            1,
        )
        assert mut_b != enc_src
        ns_b: dict[str, Any] = {}
        exec(mut_b, minimax_h3_vae.__dict__, ns_b)
        with monkeypatch.context() as mp:
            mp.setattr(QuantFuncMiniMaxH3VideoVAE, "_encode_native", ns_b["_encode_native"])
            with pytest.raises(RuntimeError, match="posterior moment channels"):
                vae_s.encode(px)
    finally:
        vae_s.close()

    # Exception redaction: engine echoing api_key in qf_last_error is scrubbed
    lib_err = _H3EncodeMockVaeLib(echo_api_key_on_create_err=True)
    loader._bind(lib_err)
    with monkeypatch.context() as mp:
        mp.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib_err)
        with pytest.raises(errors.AuthError) as exc_info:
            QuantFuncMiniMaxH3VideoVAE.from_pretrained(
                sealed_24, device="cuda", lazy=False, api_key=secret_key
            )
        assert secret_key not in str(exc_info.value)
        assert "<redacted>" in str(exc_info.value)

    # 4. Unsealed 4-bit H3 Video VAE (INT4 & NVFP4 + invalid packed cols / missing scale / bad linear_dtype)
    unsealed_i4 = _build_unsealed_4bit_h3_vae_ckpt(tmp_path / "h3_unsealed_i4.safetensors", weight_suffix=".qw_i4_packed")
    unsealed_fp4 = _build_unsealed_4bit_h3_vae_ckpt(
        tmp_path / "h3_unsealed_fp4.safetensors",
        weight_suffix=".qw_fp4_packed",
        scale_dtype="F8_E4M3",
        quant_format="nvfp4",
    )
    info_i4 = minimax_h3_vae.detect_minimax_h3_vae_checkpoint(unsealed_i4)
    info_fp4 = minimax_h3_vae.detect_minimax_h3_vae_checkpoint(unsealed_fp4)
    assert info_i4.is_4bit is True and info_i4.is_sealed is False and info_i4.requires_native is True
    assert info_fp4.is_4bit is True and info_fp4.quant == "nvfp4"
    assert vae_mod.detect_fast_vae_checkpoint(unsealed_i4).family == "h3"
    assert vae_mod.detect_fast_vae_checkpoint(unsealed_fp4).family == "h3"

    bad_cols = _build_unsealed_4bit_h3_vae_ckpt(tmp_path / "h3_bad_cols.safetensors", bad_packed_cols=1)
    bad_noscale = _build_unsealed_4bit_h3_vae_ckpt(tmp_path / "h3_noscale.safetensors", omit_scale=True)
    bad_ld_ckpt = _build_unsealed_4bit_h3_vae_ckpt(
        tmp_path / "h3_bad_ld.safetensors", quant_format=conv_4b_fmt, linear_dtype="fp8"
    )
    for bad_ckpt in (bad_cols, bad_noscale, bad_ld_ckpt):
        with pytest.raises(ValueError):
            minimax_h3_vae.detect_minimax_h3_vae_checkpoint(bad_ckpt)

    # 5. Fail-closed no-fallback arms (backend="python", CPU, <0.0.28, missing encode API, has_encoder=False, UnsupportedError)
    for target_ckpt in (sealed_24, unsealed_i4):
        with pytest.raises(errors.UnsupportedError):
            QuantFuncMiniMaxH3VideoVAE.from_pretrained(target_ckpt, device="cuda", backend="python")
        with pytest.raises(errors.UnsupportedError):
            QuantFuncMiniMaxH3VideoVAE.from_pretrained(target_ckpt, device="cpu", backend="auto")

    lib27 = _H3EncodeMockVaeLib(engine_version=(0, 0, 27))
    loader._bind(lib27)
    with monkeypatch.context() as mp:
        mp.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib27)
        with pytest.raises(errors.UnsupportedError, match=r"0\.0\.28"):
            QuantFuncMiniMaxH3VideoVAE.from_pretrained(sealed_24, device="cuda")

    lib_no_enc = _H3EncodeMockVaeLib(include_vae_encode=False)
    loader._bind(lib_no_enc)
    with monkeypatch.context() as mp:
        mp.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib_no_enc)
        v_no_enc = QuantFuncMiniMaxH3VideoVAE.from_pretrained(sealed_24, device="cuda", dtype="fp16")
        try:
            with pytest.raises(errors.UnsupportedError, match="qf_vae_encode"):
                v_no_enc.encode(torch.zeros((1, 3, 1, 32, 32), dtype=torch.float16))
            assert v_no_enc.encoder is None
        finally:
            v_no_enc.close()

    lib_dec_only = _H3EncodeMockVaeLib(has_encoder_flag=False)
    loader._bind(lib_dec_only)
    with monkeypatch.context() as mp:
        mp.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib_dec_only)
        v_do = QuantFuncMiniMaxH3VideoVAE.from_pretrained(sealed_24, device="cuda", dtype="fp16")
        try:
            with pytest.raises(RuntimeError, match="decoder-only"):
                v_do.encode(torch.zeros((1, 3, 1, 32, 32), dtype=torch.float16))
            assert v_do.encoder is None
        finally:
            v_do.close()

    lib_unsup = _H3EncodeMockVaeLib(vae_create_rc=capi.QF_ERR_UNSUPPORTED)
    loader._bind(lib_unsup)
    with monkeypatch.context() as mp:
        mp.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib_unsup)
        v_unsup = QuantFuncMiniMaxH3VideoVAE.from_pretrained(sealed_24, device="cuda", dtype="fp16", lazy=True)
        try:
            with pytest.raises(errors.UnsupportedError):
                v_unsup.decode(torch.zeros((1, 24, 1, 2, 2), dtype=torch.float16))
            with pytest.raises(errors.UnsupportedError):
                v_unsup.decode_tiled(torch.zeros((1, 24, 1, 2, 2), dtype=torch.float16), tile_x=2, tile_y=2)
            with pytest.raises(errors.UnsupportedError):
                v_unsup.encode(torch.zeros((1, 3, 1, 32, 32), dtype=torch.float16))
            assert v_unsup.decoder is None and v_unsup.encoder is None
        finally:
            v_unsup.close()

    # Mutation M-S4c: disabling info.requires_native guard lets backend="python" bypass UnsupportedError -> RED!
    try_src = textwrap.dedent(inspect.getsource(minimax_h3_vae._try_load_native_vae_handle))
    mut_c = try_src.replace(
        "if info.requires_native:\n            raise UnsupportedError(",
        "if False:\n            raise UnsupportedError(",
        1,
    )
    assert mut_c != try_src
    ns_c: dict[str, Any] = {}
    exec(mut_c, minimax_h3_vae.__dict__, ns_c)
    with monkeypatch.context() as mp:
        mp.setattr(minimax_h3_vae, "_try_load_native_vae_handle", ns_c["_try_load_native_vae_handle"])
        assert (
            minimax_h3_vae._try_load_native_vae_handle(
                info_s24,
                sealed_24,
                torch.device("cuda", 0),
                torch.float16,
                dtype_arg="fp16",
                attention_mode="auto",
                eff_backend="python",
                vram_budget_bytes=None,
                latents_mean=DEFAULT_LATENTS_MEAN,
                latents_std=DEFAULT_LATENTS_STD,
            )
            is None
        )


def test_h3_4bit_sealed_default_cuda_forward_migration_and_full_redaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CR coverage: device=None auto-CUDA, full sealed/4-bit forward + native norm encode, non-lazy migration & op redaction."""
    from quantfunc.models import vae as vae_mod
    from quantfunc.pipelines import minimax_h3 as h3_pipe_mod

    sealed_24 = _build_sealed_h3_video_vae_ckpt(tmp_path / "h3_sealed_24_cov.safetensors", latent_channels=24)
    sealed_16 = _build_sealed_h3_video_vae_ckpt(tmp_path / "h3_sealed_16_cov.safetensors", latent_channels=16)
    unsealed_i4 = _build_unsealed_4bit_h3_vae_ckpt(tmp_path / "h3_i4_cov.safetensors", weight_suffix=".qw_i4_packed")
    unsealed_fp4 = _build_unsealed_4bit_h3_vae_ckpt(
        tmp_path / "h3_fp4_cov.safetensors",
        weight_suffix=".qw_fp4_packed",
        scale_dtype="F8_E4M3",
        quant_format="nvfp4",
    )

    lib_24 = _H3EncodeMockVaeLib(latent_channels=24)
    loader._bind(lib_24)
    monkeypatch.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib_24)
    monkeypatch.delenv("QF_VAE_BACKEND", raising=False)

    # 1. device=None auto-CUDA on CUDA hosts across from_pretrained(), load_vae(), and load_minimax_h3_pipeline(vae_path=...)
    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: True)
        mp.setattr(torch.cuda, "current_device", lambda: 0)
        for ckpt_auto in (sealed_24, unsealed_i4):
            v_auto = QuantFuncMiniMaxH3VideoVAE.from_pretrained(ckpt_auto)
            try:
                assert v_auto.device.type == "cuda"
                assert v_auto._native_handle is not None
            finally:
                v_auto.close()
        v_lv = vae_mod.load_vae(sealed_24)
        try:
            assert isinstance(v_lv, QuantFuncMiniMaxH3VideoVAE) and v_lv.device.type == "cuda"
        finally:
            v_lv.close()

        class _FakeH3Pipe:
            @classmethod
            def from_pretrained(cls, _model_id: str, **kw: Any) -> Any:
                return SimpleNamespace(**kw)

        stub_xfm = SimpleNamespace(
            set_refs_speedup=lambda *_a, **_kw: None,
            set_condition_select=lambda *_a, **_kw: None,
        )
        pipe_res = h3_pipe_mod.load_minimax_h3_pipeline(
            "MiniMaxAI/MiniMax-H3",
            vae_path=sealed_24,
            transformer=stub_xfm,
            pipeline_cls=_FakeH3Pipe,
            attach_hooks=False,
        )
        try:
            assert isinstance(pipe_res.vae, QuantFuncMiniMaxH3VideoVAE)
            assert pipe_res.vae.device.type == "cuda"
        finally:
            pipe_res.vae.close()

    # Negative: device=None still fails closed on CPU-only hosts
    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: False)
        with pytest.raises(errors.UnsupportedError, match="CUDA device"):
            QuantFuncMiniMaxH3VideoVAE.from_pretrained(sealed_24)
        with pytest.raises(errors.UnsupportedError, match="CUDA device"):
            vae_mod.load_vae(unsealed_i4)

    # 2. Full positive forward on sealed_24 & sealed_16 (decode, decode_tiled, decode_normalized, encode_pixels_to_normalized)
    v_s24 = QuantFuncMiniMaxH3VideoVAE.from_pretrained(sealed_24, device="cuda", dtype="fp16")
    try:
        z24 = torch.zeros((1, 24, 1, 2, 2), dtype=torch.float16)
        px_in = torch.full((1, 3, 1, 32, 32), 0.5, dtype=torch.float16)
        dec_out = v_s24.decode(z24).sample
        assert tuple(dec_out.shape) == (1, 3, 1, 32, 32)
        tiled_out = v_s24.decode_tiled(z24, tile_x=2, tile_y=2).sample
        assert tuple(tiled_out.shape) == (1, 3, 1, 32, 32)
        norm_dec = v_s24.decode_normalized_latents_to_pixels(z24, clamp=True)
        assert tuple(norm_dec.shape) == (1, 3, 1, 32, 32)
        assert (lib_24.vae_decode_records[-1]["flags"] & capi.QF_VAE_FLAG_APPLY_LATENT_DENORM) != 0

        norm_enc24 = v_s24.encode_pixels_to_normalized_latents(px_in)
        assert tuple(norm_enc24.shape) == (1, 24, 1, 2, 2)
        assert torch.isfinite(norm_enc24).all()
        rec_norm24 = lib_24.h3_encode_records[-1]
        assert (rec_norm24["flags"] & capi.QF_VAE_ENC_FLAG_APPLY_LATENT_NORM) != 0
        assert (rec_norm24["flags"] & capi.QF_VAE_ENC_FLAG_RETURN_MOMENTS) == 0
        assert v_s24.decoder is None and v_s24.encoder is None
    finally:
        v_s24.close()

    lib_16 = _H3EncodeMockVaeLib(latent_channels=16)
    loader._bind(lib_16)
    with monkeypatch.context() as mp:
        mp.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib_16)
        v_s16 = QuantFuncMiniMaxH3VideoVAE.from_pretrained(sealed_16, device="cuda", dtype="fp16")
        try:
            px_4d = torch.full((1, 3, 32, 32), 0.5, dtype=torch.float16)
            norm_enc16 = v_s16.encode_pixels_to_normalized_latents(px_4d)
            assert tuple(norm_enc16.shape) == (1, 16, 2, 2)
            assert torch.allclose(norm_enc16, torch.full((1, 16, 2, 2), 0.25, dtype=torch.float16))
            rec_norm16 = lib_16.h3_encode_records[-1]
            assert (rec_norm16["flags"] & capi.QF_VAE_ENC_FLAG_APPLY_LATENT_NORM) != 0
            assert (rec_norm16["flags"] & capi.QF_VAE_ENC_FLAG_RETURN_MOMENTS) == 0
        finally:
            v_s16.close()

    # 3. Full positive forward path on unsealed_i4 & unsealed_fp4 via from_pretrained() and load_vae()
    for unsealed_ckpt in (unsealed_i4, unsealed_fp4):
        for loader_call in (
            lambda p=unsealed_ckpt: QuantFuncMiniMaxH3VideoVAE.from_pretrained(p, device="cuda", dtype="fp16"),
            lambda p=unsealed_ckpt: vae_mod.load_vae(p, device="cuda", dtype="fp16"),
        ):
            vu = loader_call()
            try:
                assert isinstance(vu, QuantFuncMiniMaxH3VideoVAE)
                du = vu.decode(torch.zeros((1, 24, 1, 2, 2), dtype=torch.float16)).sample
                assert tuple(du.shape) == (1, 3, 1, 32, 32)
                eu = vu.encode(torch.zeros((1, 3, 1, 32, 32), dtype=torch.float16))
                assert tuple(eu.latent_dist.mean.shape) == (1, 24, 1, 2, 2)
                assert vu.decoder is None and vu.encoder is None
            finally:
                vu.close()

    # 4. Non-lazy (lazy=False) direct _NativeVaeHandle .to("cuda:1") preserves _secret_api_key on wire while staying redacted
    secret_key = "qf_" + ("fedcba0987654321" * 4)
    lib_mig = _H3EncodeMockVaeLib(latent_channels=24)
    loader._bind(lib_mig)
    with monkeypatch.context() as mp:
        mp.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib_mig)
        v_mig = QuantFuncMiniMaxH3VideoVAE.from_pretrained(
            sealed_24, device="cuda:0", dtype="fp16", lazy=False, api_key=secret_key
        )
        try:
            assert isinstance(v_mig._native_handle, minimax_h3_vae._LazyNativeVaeHandle)
            # Exercise the direct _NativeVaeHandle branch of QuantFuncMiniMaxH3VideoVAE.to() explicitly
            direct_handle = v_mig._native_handle._real
            assert isinstance(direct_handle, minimax_h3_vae._NativeVaeHandle)
            v_mig._native_handle._real = None
            v_mig._native_handle = direct_handle
            v_mig.to("cuda:1")
            assert len(lib_mig.vae_created) == 2
            assert lib_mig.vae_created[-1]["device_id"] == 1
            assert lib_mig.vae_created[-1]["config"]["api_key"] == secret_key
            assert isinstance(v_mig._native_handle, minimax_h3_vae._NativeVaeHandle)
            assert "api_key" not in v_mig._native_handle.create_cfg
            assert secret_key not in repr(v_mig._native_handle)
        finally:
            v_mig.close()

    # 5. Full-path last_err() redaction on resident_vram_bytes, unload_vram, query_output_shape with non-AUTH rc & non-qf secret
    opaque_secret = "opaque_non_qf_secret_token_98765"
    lib_op = _H3EncodeMockVaeLib(latent_channels=24, echo_secret_on_op_err=opaque_secret)
    loader._bind(lib_op)
    raw_h = minimax_h3_vae._NativeVaeHandle.create(
        lib_op,
        weights_path=sealed_24,
        device_id=0,
        config_dict={"vae_arch": "auto", "api_key": opaque_secret},
    )
    try:
        lib_op.vae_resident_rc = capi.QF_ERR_BACKEND
        with pytest.raises(errors.BackendError) as ei_res:
            raw_h.resident_vram_bytes()
        assert opaque_secret not in str(ei_res.value) and "<redacted>" in str(ei_res.value)
        lib_op.vae_resident_rc = capi.QF_OK

        lib_op.vae_unload_rc = capi.QF_ERR_BACKEND
        with pytest.raises(errors.BackendError) as ei_unl:
            raw_h.unload_vram()
        assert opaque_secret not in str(ei_unl.value) and "<redacted>" in str(ei_unl.value)
        lib_op.vae_unload_rc = capi.QF_OK

        lib_op.vae_query_rc = capi.QF_ERR_BACKEND
        p_dec = raw_h.new_decode_params()
        with pytest.raises(errors.BackendError) as ei_qry:
            raw_h.query_output_shape(p_dec)
        assert opaque_secret not in str(ei_qry.value) and "<redacted>" in str(ei_qry.value)
        lib_op.vae_query_rc = capi.QF_OK
    finally:
        raw_h.destroy()


def test_unsealed_4bit_v3_int4_i8_scale2_nvfp4_inference_and_auto_auth(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P0 regression tests: INT4 v3 I8 weight_scale_2, NVFP4 U8/F32 scale inference, shared auth on is_4bit, negative I32 reject, and mutation arm."""
    # 1. Positive: Released INT4 v3 4-bit VAEs (weight: U8, weight_scale: F32, weight_scale_2: I8, input_scale: F32)
    for idx, b_prefix in enumerate(("decoder.transformer_blocks.", "decoder.blocks.")):
        ckpt_i4_v3 = _build_unsealed_4bit_h3_vae_ckpt(
            tmp_path / f"h3_int4_v3_{idx}.safetensors",
            weight_suffix=".weight",
            weight_dtype="U8",
            scale_suffix=".weight_scale",
            scale_dtype="F32",
            weight_scale_2_dtype="I8",
            input_scale_dtype="F32",
            block_prefix=b_prefix,
            extra_metadata={
                "quantfunc_metadata_kv": "1",
                "quantfunc_model_id": f"h3_video_vae_int4_v3_{idx}",
            },
        )
        info_i4_v3 = minimax_h3_vae.detect_minimax_h3_vae_checkpoint(ckpt_i4_v3)
        assert info_i4_v3.is_sealed is False
        assert info_i4_v3.is_4bit is True
        assert info_i4_v3.requires_native is True
        assert info_i4_v3.quant == "int4"

    # 2. Positive: Released NVFP4 4-bit VAEs (weight: U8, weight_scale: U8/F8_E4M3, weight_scale_2: F32, no .qw_fp4_packed / no _quantization_metadata)
    for ws_dt in ("U8", "F8_E4M3"):
        ckpt_nvfp4 = _build_unsealed_4bit_h3_vae_ckpt(
            tmp_path / f"h3_nvfp4_{ws_dt}.safetensors",
            weight_suffix=".weight",
            weight_dtype="U8",
            scale_suffix=".weight_scale",
            scale_dtype=ws_dt,
            weight_scale_2_dtype="F32",
            extra_metadata={
                "quantfunc_metadata_kv": "1",
                "quantfunc_model_id": f"h3_video_vae_nvfp4_{ws_dt}",
            },
        )
        info_nv = minimax_h3_vae.detect_minimax_h3_vae_checkpoint(ckpt_nvfp4)
        assert info_nv.is_sealed is False
        assert info_nv.is_4bit is True
        assert info_nv.requires_native is True
        assert info_nv.quant == "nvfp4"

    # 3. Positive: Shared auth auto-resolution (QUANTFUNC_API_KEY, QF_SERVER_URL, QF_LICENSE_PATH, cache_dir) into create_cfg for unsealed 4-bit VAE
    ckpt_auth = tmp_path / "h3_int4_v3_0.safetensors"
    secret_key = "qf_" + ("0123456789abcdef" * 4)
    lic_path = str(tmp_path / "shared_test.lic")
    cfg_cache_dir = str(tmp_path / "qf_cache")
    lib_auth = _H3EncodeMockVaeLib(latent_channels=24)
    loader._bind(lib_auth)
    with monkeypatch.context() as mp:
        mp.delenv("QF_VAE_BACKEND", raising=False)
        mp.setenv("QUANTFUNC_API_KEY", secret_key)
        mp.setenv("QF_SERVER_URL", "https://service.quantfunc.com")
        mp.setenv("QF_LICENSE_PATH", lic_path)
        mp.setattr(
            minimax_h3_vae,
            "resolve_auth",
            lambda **_kw: SimpleNamespace(
                api_key=secret_key,
                server_url="https://service.quantfunc.com",
                cache_dir=cfg_cache_dir,
            ),
        )
        mp.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib_auth)
        v_i4 = QuantFuncMiniMaxH3VideoVAE.from_pretrained(ckpt_auth, device="cuda", dtype="fp16", lazy=False)
        try:
            assert len(lib_auth.vae_created) == 1
            wire_cfg = lib_auth.vae_created[-1]["config"]
            assert wire_cfg["api_key"] == secret_key
            assert wire_cfg["server_url"] == "https://service.quantfunc.com"
            assert wire_cfg["cache_dir"] == cfg_cache_dir
            assert wire_cfg["license_path"] == lic_path
            # Non-sealed 4-bit VAE must STILL emit latents_mean/latents_std and redact api_key in memory
            assert "latents_mean" in wire_cfg and "latents_std" in wire_cfg
            assert "api_key" not in v_i4._native_handle.create_cfg
            assert secret_key not in repr(v_i4._native_handle)
        finally:
            v_i4.close()

    # 4. Negative: unsupported 4-bit scale dtype (I32) on weight_scale or weight_scale_2 still raises ValueError
    bad_ws = _build_unsealed_4bit_h3_vae_ckpt(
        tmp_path / "h3_bad_ws_i32.safetensors",
        weight_suffix=".weight",
        weight_dtype="U8",
        scale_suffix=".weight_scale",
        scale_dtype="I32",
    )
    bad_ws2 = _build_unsealed_4bit_h3_vae_ckpt(
        tmp_path / "h3_bad_ws2_i32.safetensors",
        weight_suffix=".weight",
        weight_dtype="U8",
        scale_suffix=".weight_scale",
        scale_dtype="F32",
        weight_scale_2_dtype="I32",
    )
    for bad_p in (bad_ws, bad_ws2):
        with pytest.raises(ValueError, match="Invalid 4-bit scale dtype 'I32'"):
            minimax_h3_vae.detect_minimax_h3_vae_checkpoint(bad_p)

    # 5. Mutation arm: reverting needs_auth = bool(info.is_sealed or info.is_4bit) -> bool(info.is_sealed) drops auth on unsealed 4-bit VAE -> RED!
    try_src = textwrap.dedent(inspect.getsource(minimax_h3_vae._try_load_native_vae_handle))
    mut_src = try_src.replace(
        "needs_auth = bool(info.is_sealed or info.is_4bit)",
        "needs_auth = bool(info.is_sealed)",
        1,
    )
    assert mut_src != try_src
    ns_mut: dict[str, Any] = {}
    exec(mut_src, minimax_h3_vae.__dict__, ns_mut)
    lib_mut = _H3EncodeMockVaeLib(latent_channels=24)
    loader._bind(lib_mut)
    with monkeypatch.context() as mp:
        mp.delenv("QF_VAE_BACKEND", raising=False)
        mp.setenv("QUANTFUNC_API_KEY", secret_key)
        mp.setenv("QF_LICENSE_PATH", lic_path)
        mp.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib_mut)
        mp.setattr(minimax_h3_vae, "_try_load_native_vae_handle", ns_mut["_try_load_native_vae_handle"])
        v_mut = QuantFuncMiniMaxH3VideoVAE.from_pretrained(ckpt_auth, device="cuda", dtype="fp16", lazy=False)
        try:
            with pytest.raises(AssertionError):
                assert lib_mut.vae_created[-1]["config"].get("api_key") == secret_key
        finally:
            v_mut.close()


# ── 9. Track B SDK Alignment: attention_mode (U21/U22/U28) & untiled (U29) ───


def test_vae_attention_mode_alignment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """U21 + U22: attention_mode allowlist, create_cfg passthrough, Python exact-SDPA fallback, fail-closed, and B5-M3 mutation."""
    assert minimax_h3_vae._VALID_ATTENTION_MODES == frozenset(
        {"auto", "sdpa", "fp16", "bf16", "int8", "i4xi8", "int4_pv8", "int4", "sparse"}
    )

    sol_int8, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "sol_attn.safetensors",
        arch="sol",
        num_layers=1,
        dim=64,
        heads=1,
        ffn_dim=128,
        quant="int8_convrot",
        convrot_groupsize=64,
    )
    vit_int8, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "vit_attn.safetensors",
        arch="vit3d",
        num_layers=1,
        dim=64,
        heads=1,
        ffn_dim=128,
        quant="int8_convrot",
        convrot_groupsize=64,
        has_encoder=False,
    )
    sealed_24 = _build_sealed_h3_video_vae_ckpt(tmp_path / "sealed_attn.safetensors", latent_channels=24)
    unsealed_i4 = _build_unsealed_4bit_h3_vae_ckpt(tmp_path / "i4_attn.safetensors", weight_suffix=".qw_i4_packed")
    info_sol = minimax_h3_vae.detect_minimax_h3_vae_checkpoint(sol_int8)

    lib = _H3EncodeMockVaeLib(latent_channels=24)
    loader._bind(lib)
    monkeypatch.delenv("QF_VAE_BACKEND", raising=False)
    monkeypatch.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib)

    # 1. Positive: "auto", "fp16", "sparse" forward verbatim into create_cfg["attention_mode"] across sealed/4-bit/INT8 VAEs
    for ckpt in (sol_int8, vit_int8, sealed_24, unsealed_i4):
        for mode in ("auto", "fp16", "sparse"):
            vae = QuantFuncMiniMaxH3VideoVAE.from_pretrained(
                ckpt, device="cuda", dtype="fp16", attention_mode=mode, lazy=False
            )
            try:
                assert vae.backend == "native"
                assert vae.attention_mode == mode
                assert lib.vae_created[-1]["config"]["attention_mode"] == mode
            finally:
                vae.close()

    # Lazy materialization also preserves attention_mode
    vae_lazy = QuantFuncMiniMaxH3VideoVAE.from_pretrained(
        sol_int8, device="cuda", dtype="fp16", attention_mode="sparse", lazy=True
    )
    try:
        assert vae_lazy.ensure() is True
        assert lib.vae_created[-1]["config"]["attention_mode"] == "sparse"
    finally:
        vae_lazy.close()

    # 2. Negative: "sdpa" on requires_native / backend="native" fails closed with accurate OpSec-clean error
    for req_ckpt in (sealed_24, unsealed_i4):
        for bk in ("auto", "native"):
            with pytest.raises(errors.UnsupportedError) as ei:
                QuantFuncMiniMaxH3VideoVAE.from_pretrained(
                    req_ckpt, device="cuda", attention_mode="sdpa", backend=bk
                )
            msg = str(ei.value)
            assert "this checkpoint requires native execution" in msg
            assert "attention_mode='sdpa' is not supported" in msg
            assert "require native attention_mode='auto'" not in msg

    with pytest.raises(RuntimeError, match="sdpa"):
        QuantFuncMiniMaxH3VideoVAE.from_pretrained(
            sol_int8, device="cuda", attention_mode="sdpa", backend="native"
        )
    with monkeypatch.context() as mp:
        _patch_cuda_to_for_cpu_fallback(mp)
        vae_sdpa_fb = QuantFuncMiniMaxH3VideoVAE.from_pretrained(
            sol_int8, device="cuda", attention_mode="sdpa", backend="auto"
        )
        assert vae_sdpa_fb.backend == "python"
        assert vae_sdpa_fb.attention_mode == "sdpa"

    # 3. Negative: unsupported strings ("fp8", "invalid", "", "FP16") raise ValueError at entry
    for bad_mode in ("fp8", "invalid", "", "FP16"):
        with pytest.raises(ValueError, match="Unsupported attention_mode"):
            QuantFuncMiniMaxH3VideoVAE.from_pretrained(sol_int8, device="cpu", attention_mode=bad_mode)
        with pytest.raises(ValueError, match="Unsupported attention_mode"):
            QuantFuncMiniMaxH3VideoVAE(info_sol, attention_mode=bad_mode)

    # 4. Positive: Python fallback routes "fp16" / "sparse" / "sdpa" through exact SDPA (use_int8=False), unlike "auto"
    recorded_use_int8: list[bool] = []

    def _spy_fused_attn(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        use_int8: bool = True,
        min_sq_for_int8: int = 0,
        scale: float | None = None,
    ) -> torch.Tensor:
        del min_sq_for_int8
        recorded_use_int8.append(bool(use_int8))
        return torch.nn.functional.scaled_dot_product_attention(q, k, v, scale=scale)

    with monkeypatch.context() as mp:
        mp.setattr(minimax_h3_vae, "fused_int8_attention", _spy_fused_attn)
        z_py = torch.zeros((1, 24, 1, 2, 2), dtype=torch.float32)
        for ckpt in (sol_int8, vit_int8):
            recorded_use_int8.clear()
            v_auto_py = QuantFuncMiniMaxH3VideoVAE.from_pretrained(
                ckpt, device="cpu", dtype="fp32", attention_mode="auto", backend="python"
            )
            out_auto = v_auto_py.decode(z_py).sample
            assert out_auto.shape == (1, 3, 1, 32, 32) and torch.isfinite(out_auto).all()
            assert any(flag is True for flag in recorded_use_int8)

            for exact_mode in ("sdpa", "fp16", "sparse"):
                recorded_use_int8.clear()
                v_ex_py = QuantFuncMiniMaxH3VideoVAE.from_pretrained(
                    ckpt, device="cpu", dtype="fp32", attention_mode=exact_mode, backend="python"
                )
                out_ex = v_ex_py.decode(z_py).sample
                assert out_ex.shape == (1, 3, 1, 32, 32) and torch.isfinite(out_ex).all()
                assert recorded_use_int8 and all(flag is False for flag in recorded_use_int8)

    # 5. Mutation U22 (B5-M3): reverting create_cfg["attention_mode"] to hardcoded "auto" turns "fp16"/"sparse" RED
    try_src = textwrap.dedent(inspect.getsource(minimax_h3_vae._try_load_native_vae_handle))
    mut_try_src = try_src.replace('"attention_mode": attention_mode,', '"attention_mode": "auto",', 1)
    assert mut_try_src != try_src
    ns_try: dict[str, Any] = {}
    exec(mut_try_src, minimax_h3_vae.__dict__, ns_try)
    with monkeypatch.context() as mp:
        mp.setattr(minimax_h3_vae, "_try_load_native_vae_handle", ns_try["_try_load_native_vae_handle"])
        for mode in ("fp16", "sparse"):
            v_mut = QuantFuncMiniMaxH3VideoVAE.from_pretrained(
                sol_int8, device="cuda", dtype="fp16", attention_mode=mode, lazy=False
            )
            try:
                captured_cfg = lib.vae_created[-1]["config"]
                with pytest.raises(AssertionError):
                    assert captured_cfg["attention_mode"] == mode
            finally:
                v_mut.close()


def test_vae_attention_mode_pipeline_passthrough(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """U28: from_pretrained, load_minimax_h3_pipeline, and load_minimax_h3_image_pipeline forward vae_attention_mode."""
    from quantfunc.pipelines import minimax_h3 as h3_pipe_mod
    from quantfunc.pipelines import minimax_h3_image as h3_img_pipe_mod

    sealed_24 = _build_sealed_h3_video_vae_ckpt(tmp_path / "pipe_sealed.safetensors", latent_channels=24)
    sol_256, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "pipe_sol.safetensors", arch="sol", num_layers=1, dim=256, heads=4, ffn_dim=512, convrot_groupsize=256
    )

    lib = _H3EncodeMockVaeLib(latent_channels=24)
    loader._bind(lib)
    monkeypatch.delenv("QF_VAE_BACKEND", raising=False)
    monkeypatch.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    class _FakeH3Pipe:
        @classmethod
        def from_pretrained(cls, _model_id: str, **kw: Any) -> Any:
            return SimpleNamespace(**kw)

    stub_xfm = SimpleNamespace(
        device=torch.device("cuda", 0),
        set_refs_speedup=lambda *_a, **_kw: None,
        set_condition_select=lambda *_a, **_kw: None,
        end_session_if_open=lambda: (False, True),
    )

    # 1. Positive: "auto", "fp16", "sparse" forwarded to qf_vae_create config_json["attention_mode"]
    for mode in ("auto", "fp16", "sparse"):
        v_direct = QuantFuncMiniMaxH3VideoVAE.from_pretrained(
            sealed_24, device="cuda", dtype="fp16", attention_mode=mode, lazy=False
        )
        try:
            assert lib.vae_created[-1]["config"]["attention_mode"] == mode
        finally:
            v_direct.close()

        pipe_vid = h3_pipe_mod.load_minimax_h3_pipeline(
            "MiniMaxAI/MiniMax-H3",
            vae_path=sealed_24,
            vae_attention_mode=mode,
            vae_lazy=False,
            transformer=stub_xfm,
            pipeline_cls=_FakeH3Pipe,
            attach_hooks=False,
            scheduler=None,
        )
        try:
            assert isinstance(pipe_vid.vae, QuantFuncMiniMaxH3VideoVAE)
            assert pipe_vid.vae.attention_mode == mode
            assert lib.vae_created[-1]["config"]["attention_mode"] == mode
        finally:
            pipe_vid.vae.close()

        pipe_vid_sol = h3_pipe_mod.load_minimax_h3_pipeline(
            "MiniMaxAI/MiniMax-H3",
            vae_path=sol_256,
            vae_attention_mode=mode,
            vae_lazy=False,
            devices=[0],
            transformer=stub_xfm,
            pipeline_cls=_FakeH3Pipe,
            attach_hooks=False,
            scheduler=None,
        )
        try:
            assert pipe_vid_sol.vae.attention_mode == mode
            assert lib.vae_created[-1]["config"]["attention_mode"] == mode
        finally:
            pipe_vid_sol.vae.close()

        pipe_img = h3_img_pipe_mod.load_minimax_h3_image_pipeline(
            "MiniMaxAI/MiniMax-H3-Image",
            vae_path=sealed_24,
            vae_attention_mode=mode,
            vae_lazy=False,
            transformer=stub_xfm,
            pipeline_cls=_FakeH3Pipe,
            attach_hooks=False,
            scheduler=None,
        )
        try:
            assert isinstance(pipe_img.vae, QuantFuncMiniMaxH3VideoVAE)
            assert pipe_img.vae.attention_mode == mode
            assert lib.vae_created[-1]["config"]["attention_mode"] == mode
        finally:
            pipe_img.vae.close()

    # 2. Negative: invalid mode rejected at entry before qf_vae_create; "sdpa" on sealed fails closed
    created_before = len(lib.vae_created)
    for bad_mode in ("invalid", "fp8"):
        with pytest.raises(ValueError, match="Unsupported attention_mode"):
            QuantFuncMiniMaxH3VideoVAE.from_pretrained(sealed_24, device="cuda", attention_mode=bad_mode)
        with pytest.raises(ValueError, match="Unsupported attention_mode"):
            h3_pipe_mod.load_minimax_h3_pipeline(
                "MiniMaxAI/MiniMax-H3",
                vae_path=sealed_24,
                vae_attention_mode=bad_mode,
                transformer=stub_xfm,
                pipeline_cls=_FakeH3Pipe,
                attach_hooks=False,
                scheduler=None,
            )
        with pytest.raises(ValueError, match="Unsupported attention_mode"):
            h3_img_pipe_mod.load_minimax_h3_image_pipeline(
                "MiniMaxAI/MiniMax-H3-Image",
                vae_path=sealed_24,
                vae_attention_mode=bad_mode,
                transformer=stub_xfm,
                pipeline_cls=_FakeH3Pipe,
                attach_hooks=False,
                scheduler=None,
            )
    with pytest.raises(errors.UnsupportedError, match="attention_mode='sdpa'"):
        h3_pipe_mod.load_minimax_h3_pipeline(
            "MiniMaxAI/MiniMax-H3",
            vae_path=sealed_24,
            vae_attention_mode="sdpa",
            transformer=stub_xfm,
            pipeline_cls=_FakeH3Pipe,
            attach_hooks=False,
            scheduler=None,
        )
    with pytest.raises(errors.UnsupportedError, match="attention_mode='sdpa'"):
        h3_img_pipe_mod.load_minimax_h3_image_pipeline(
            "MiniMaxAI/MiniMax-H3-Image",
            vae_path=sealed_24,
            vae_attention_mode="sdpa",
            transformer=stub_xfm,
            pipeline_cls=_FakeH3Pipe,
            attach_hooks=False,
            scheduler=None,
        )
    assert len(lib.vae_created) == created_before


def test_decode_tiled_untiled_passthrough(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """U29: decode_tiled(tile_x=w_lat, tile_y=h_lat, overlap=0) forwards untiled bounds to QFVaeDecodeParams."""
    vit_ckpt, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "vit_untiled.safetensors",
        arch="vit3d",
        num_layers=1,
        dim=256,
        heads=4,
        ffn_dim=512,
        convrot_groupsize=256,
        has_encoder=False,
    )
    lib = MockVaeEngineLib(include_oom_cb=True, include_vae=True)
    loader._bind(lib)
    monkeypatch.delenv("QF_VAE_BACKEND", raising=False)
    monkeypatch.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib)

    vae = QuantFuncMiniMaxH3VideoVAE.from_pretrained(vit_ckpt, device="cuda", dtype="fp16", lazy=False)
    try:
        # 1. Non-square 480p latent grid (h_lat=30, w_lat=52): fixed-grid variant clamps oversized tiles to <= 16x16
        z_480 = torch.zeros((1, 24, 1, 30, 52), dtype=torch.float16)
        out_480 = vae.decode_tiled(z_480, tile_x=52, tile_y=30, overlap=0).sample
        assert tuple(out_480.shape) == (1, 3, 1, 480, 832)
        rec_480 = lib.vae_decode_records[-1]
        assert (rec_480["tile_h"], rec_480["tile_w"], rec_480["tile_overlap"], rec_480["tile_t"]) == (16, 16, 0, 0)

        # 2. Multi-frame non-square grid (t_lat=2, h_lat=12, w_lat=16): exact untiled forwarding vs default decode (0, 0, 0, 0)
        z_vid = torch.zeros((1, 24, 2, 12, 16), dtype=torch.float16)
        out_vid = vae.decode_tiled(z_vid, tile_x=16, tile_y=12, overlap=0).sample
        assert tuple(out_vid.shape) == (1, 3, 5, 192, 256)
        rec_vid = lib.vae_decode_records[-1]
        assert (rec_vid["tile_h"], rec_vid["tile_w"], rec_vid["tile_overlap"], rec_vid["tile_t"]) == (12, 16, 0, 0)

        vae.decode(z_vid)
        rec_def = lib.vae_decode_records[-1]
        assert (rec_def["tile_h"], rec_def["tile_w"], rec_def["tile_overlap"], rec_def["tile_t"]) == (0, 0, 0, 0)

        # 3. Negative controls: invalid tile_x/tile_y/overlap fail closed before native decode
        for bad_kw in (
            {"tile_x": 0, "tile_y": 12, "overlap": 0},
            {"tile_x": 16, "tile_y": 0, "overlap": 0},
            {"tile_x": 16, "tile_y": 12, "overlap": -1},
            {"tile_x": True, "tile_y": 12, "overlap": 0},
            {"tile_x": 16, "tile_y": 12, "overlap": False},
        ):
            with pytest.raises(ValueError):
                vae.decode_tiled(z_vid, **bad_kw)  # type: ignore[arg-type]
    finally:
        vae.close()


# ── 10. Track B Orthogonal Precision x Sparsity & FP8 Detection (T30/T31/T33/T35/T37/T46) ─


def _encode_scale_bytes(dtype_str: str, values: list[float]) -> bytes:
    import struct as _st

    if dtype_str == "F32":
        return b"".join(_st.pack("<f", v) for v in values)
    if dtype_str == "F16":
        t = torch.tensor(values, dtype=torch.float16)
        return bytes(t.view(torch.uint8).numpy().tobytes())
    if dtype_str == "BF16":
        t = torch.tensor(values, dtype=torch.bfloat16)
        return bytes(t.view(torch.uint8).numpy().tobytes())
    if dtype_str == "F64":
        return b"".join(_st.pack("<d", v) for v in values)
    raise ValueError(f"unsupported test scale dtype {dtype_str!r}")


def _build_fp8_h3_vae_ckpt(
    path: Path,
    *,
    latent_channels: int = 24,
    weight_dtype: str = "F8_E4M3",
    scale_suffix: str = ".weight_scale",
    scale_dtype: str = "F16",
    scale_shape_fn: Any | None = None,
    scale_value: float = 0.5,
    scale_override_values: list[float] | None = None,
    omit_scale: bool = False,
    include_input_scale: bool = False,
    comfy_quant_entry: dict[str, Any] | None = None,
    qmeta_entry: dict[str, Any] | None = None,
    global_quant_config: dict[str, Any] | str | None = None,
    extra_metadata: dict[str, str] | None = None,
    mix_int8: bool = False,
    mix_4bit: bool = False,
    dim: int = 64,
    ffn: int = 128,
    extra_tensors: dict[str, tuple[str, list[int], bytes]] | None = None,
) -> Path:
    out_proj = 3 * 4 * 16 * 16
    specs: dict[str, tuple[str, list[int], bytes]] = {
        "decoder.x_embedder.weight": ("F16", [dim, latent_channels], _encode_scale_bytes("F16", [1.0] * (dim * latent_channels))),
        "decoder.norm_out.weight": ("F16", [dim], _encode_scale_bytes("F16", [1.0] * dim)),
        "decoder.proj_out.weight": ("F16", [out_proj, dim], _encode_scale_bytes("F16", [1.0] * (out_proj * dim))),
        "decoder.blocks.0.norm1.weight": ("F16", [dim], _encode_scale_bytes("F16", [1.0] * dim)),
        "decoder.blocks.0.norm2.weight": ("F16", [dim], _encode_scale_bytes("F16", [1.0] * dim)),
        "decoder.blocks.0.scale1": ("F16", [dim], _encode_scale_bytes("F16", [1.0] * dim)),
        "decoder.blocks.0.scale2": ("F16", [dim], _encode_scale_bytes("F16", [1.0] * dim)),
    }
    linears = (
        ("attn.to_qkv", 3 * dim, dim),
        ("attn.to_out", dim, dim),
        ("ff.w1", 2 * ffn, dim),
        ("ff.w2", dim, ffn),
    )
    qmeta_layers: dict[str, Any] = {}
    for idx, (lin_name, out_f, in_f) in enumerate(linears):
        base = f"decoder.blocks.0.{lin_name}"
        if mix_int8 and idx == 1:
            specs[f"{base}.weight"] = ("I8", [out_f, in_f], b"\x01" * (out_f * in_f))
            specs[f"{base}.weight_scale"] = ("F16", [out_f], _encode_scale_bytes("F16", [0.25] * out_f))
            continue
        if mix_4bit and idx == 1:
            specs[f"{base}.qw_i4_packed"] = ("U8", [out_f, in_f // 2], b"\x11" * (out_f * (in_f // 2)))
            specs[f"{base}.weight_scale"] = ("F16", [out_f], _encode_scale_bytes("F16", [0.25] * out_f))
            continue
        if weight_dtype in ("F16", "BF16"):
            w_raw = b"\x00\x3c" * (out_f * in_f)
        elif weight_dtype == "F32":
            w_raw = b"\x00\x00\x80\x3f" * (out_f * in_f)
        else:
            w_raw = b"\x38" * (out_f * in_f)
        specs[f"{base}.weight"] = (weight_dtype, [out_f, in_f], w_raw)
        if not omit_scale:
            sh = list(scale_shape_fn(out_f, in_f)) if scale_shape_fn is not None else [out_f]
            numel = 1
            for d in sh:
                numel *= d
            if scale_override_values is not None and idx == 0:
                vals = list(scale_override_values)
                if len(vals) < numel:
                    vals = vals + [scale_value] * (numel - len(vals))
                vals = vals[:numel]
            else:
                vals = [scale_value] * numel
            specs[f"{base}{scale_suffix}"] = (scale_dtype, sh, _encode_scale_bytes(scale_dtype, vals))
        if include_input_scale:
            specs[f"{base}.input_scale"] = ("F32", [1], _encode_scale_bytes("F32", [1.0]))
        if comfy_quant_entry is not None and idx == 0:
            raw_cq = json.dumps(comfy_quant_entry).encode("utf-8")
            specs[f"{base}.comfy_quant"] = ("U8", [len(raw_cq)], raw_cq)
        if qmeta_entry is not None and idx == 0:
            qmeta_layers[base] = dict(qmeta_entry)
    if extra_tensors:
        specs.update(extra_tensors)
    meta: dict[str, str] = {}
    if qmeta_layers:
        meta["_quantization_metadata"] = json.dumps({"layers": qmeta_layers})
    if global_quant_config is not None:
        meta["quantization_config"] = (
            global_quant_config if isinstance(global_quant_config, str) else json.dumps(global_quant_config)
        )
    if extra_metadata:
        meta.update(extra_metadata)
    return _write_raw_safetensors_file(path, specs, metadata=meta or None)


def test_sdk_fp8_h3_vae_detection_and_native_gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T30 + T35 (O1-M2) + T37 (O1-M3): 1:1 FP8 F8_E4M3 detection, scale payload validation, 9/9 error copy, mutations."""
    # 1. Positive: 24-ch & 36-ch bare F8_E4M3 checkpoints
    for lat_c in (24, 36):
        p = _build_fp8_h3_vae_ckpt(tmp_path / f"fp8_{lat_c}l.safetensors", latent_channels=lat_c)
        info = minimax_h3_vae.detect_minimax_h3_vae_checkpoint(p)
        assert info.is_fp8 is True
        assert info.requires_native is True
        assert info.is_sealed is False
        assert info.is_4bit is False
        assert info.latent_channels == lat_c

    # 2. Positive: ALL 12 real FP8 scale suffixes (6 base + .weight.<suf>) and all 3 scale dtypes (F16, BF16, F32),
    # paired with explicit weight_block_size=[32, 32] so every suffix MUST genuinely match (not fall through as bare FP8!)
    base_suffixes = (".weight_scale", ".scale_weight", ".weight_scales", ".scales", ".weight_scale_inv", ".scale_inv")
    assert base_suffixes == minimax_h3_vae._H3_FP8_SCALE_SUFFIXES
    all_suffixes = base_suffixes + tuple(f".weight{s}" for s in base_suffixes)
    for idx, suf in enumerate(all_suffixes):
        sdt = ("F16", "BF16", "F32")[idx % 3]
        p = _build_fp8_h3_vae_ckpt(
            tmp_path / f"fp8_suf_{idx}.safetensors",
            scale_suffix=suf,
            scale_dtype=sdt,
            scale_shape_fn=lambda n, k: [n // 32, k // 32],
            global_quant_config={"quant_method": "fp8", "weight_block_size": [32, 32]},
        )
        info = minimax_h3_vae.detect_minimax_h3_vae_checkpoint(p)
        assert info.is_fp8 is True and info.requires_native is True and info.is_sealed is False

    # Negative control for suffixes: unrecognized suffix .w_scale MUST fail closed under weight_block_size=[32, 32]
    p_bad_suf = _build_fp8_h3_vae_ckpt(
        tmp_path / "fp8_bad_suf.safetensors",
        scale_suffix=".w_scale",
        scale_dtype="F16",
        scale_shape_fn=lambda n, k: [n // 32, k // 32],
        global_quant_config={"quant_method": "fp8", "weight_block_size": [32, 32]},
    )
    with pytest.raises(ValueError, match="without a companion scale"):
        minimax_h3_vae.detect_minimax_h3_vae_checkpoint(p_bad_suf)

    # Confirm NaN payload under newly-covered suffixes (.weight_scales / .scales / .scale_inv / .weight.scale_inv) is read & rejected
    for suf_idx, suf in enumerate((".weight_scales", ".scales", ".scale_inv", ".weight.scale_inv")):
        p_nan_suf = _build_fp8_h3_vae_ckpt(
            tmp_path / f"fp8_nan_suf_{suf_idx}.safetensors",
            scale_suffix=suf,
            scale_dtype="F32",
            scale_override_values=[float("nan")],
        )
        with pytest.raises(ValueError, match="finite and > 0"):
            minimax_h3_vae.detect_minimax_h3_vae_checkpoint(p_nan_suf)

    # 3. Positive: all 5 classifyFp8Scale2d scale shapes (Scalar, PerRow, PerCol, PerKGroup, Block2D)
    shape_cases = [
        ("scalar_0d", lambda _n, _k: []),
        ("scalar_1d", lambda _n, _k: [1]),
        ("scalar_2d", lambda _n, _k: [1, 1]),
        ("per_row_1d", lambda n, _k: [n]),
        ("per_row_2d", lambda n, _k: [n, 1]),
        ("per_col_2d", lambda _n, k: [1, k]),
        ("per_k_group", lambda n, k: [n, k // 32]),
        ("block_2d_div", lambda n, k: [n // 32, k // 32]),
    ]
    for label, fn in shape_cases:
        p = _build_fp8_h3_vae_ckpt(tmp_path / f"fp8_shape_{label}.safetensors", scale_shape_fn=fn)
        info = minimax_h3_vae.detect_minimax_h3_vae_checkpoint(p)
        assert info.is_fp8 is True

    # 4. Positive: non-divisible Block2D via per-layer comfy_quant / _quantization_metadata & file-level quantization_config
    p_cq_blk = _build_fp8_h3_vae_ckpt(
        tmp_path / "fp8_cq_nondiv.safetensors",
        dim=64,
        ffn=128,
        scale_shape_fn=lambda n, k: [(n + 47) // 48, (k + 47) // 48],
        global_quant_config={"quant_method": "fp8", "weight_block_size": [48, 48]},
    )
    assert minimax_h3_vae.detect_minimax_h3_vae_checkpoint(p_cq_blk).is_fp8 is True

    p_per_layer_blk = _build_fp8_h3_vae_ckpt(
        tmp_path / "fp8_per_layer_blk.safetensors",
        scale_shape_fn=lambda n, k: [n // 32, k // 32] if n != 192 else [5, 2],
        comfy_quant_entry={"format": "float8_e4m3fn_blockwise", "weight_block_size": [40, 40]},
    )
    assert minimax_h3_vae.detect_minimax_h3_vae_checkpoint(p_per_layer_blk).is_fp8 is True

    p_per_layer_grp = _build_fp8_h3_vae_ckpt(
        tmp_path / "fp8_per_layer_grp.safetensors",
        scale_shape_fn=lambda n, k: [n, (k + 47) // 48] if n == 192 else [n],
        qmeta_entry={"format": "float8_e4m3fn", "group_size": 48},
    )
    assert minimax_h3_vae.detect_minimax_h3_vae_checkpoint(p_per_layer_grp).is_fp8 is True

    # 4b. Dim 3 GAP 2 lock: per-layer group_size + file-level global weight_block_size matches native loader precedence
    # (global weight_block_size fills missing per-layer block_size_n/k and takes precedence over group_size)
    p_grp_plus_global_ok = _build_fp8_h3_vae_ckpt(
        tmp_path / "fp8_grp_plus_global_ok.safetensors",
        scale_shape_fn=lambda n, k: [n // 32, k // 32],
        qmeta_entry={"format": "float8_e4m3fn", "group_size": 48},
        global_quant_config={"quant_method": "fp8", "weight_block_size": [32, 32]},
    )
    info_gpg = minimax_h3_vae.detect_minimax_h3_vae_checkpoint(p_grp_plus_global_ok)
    assert info_gpg.is_fp8 is True
    q0 = info_gpg.layer_quant["decoder.blocks.0.attn.to_qkv"]
    assert q0.block_size_n == 32 and q0.block_size_k == 32 and q0.group_size == 48

    p_grp_plus_global_mismatch = _build_fp8_h3_vae_ckpt(
        tmp_path / "fp8_grp_plus_global_mismatch.safetensors",
        scale_shape_fn=lambda n, k: [n, (k + 47) // 48] if n == 192 else [n // 32, k // 32],
        qmeta_entry={"format": "float8_e4m3fn", "group_size": 48},
        global_quant_config={"quant_method": "fp8", "weight_block_size": [32, 32]},
    )
    with pytest.raises(ValueError, match="blockwise FP8 scale shape"):
        minimax_h3_vae.detect_minimax_h3_vae_checkpoint(p_grp_plus_global_mismatch)

    # 5. Positive: ALL 5 float8_e4m3fn* format names (incl. float8_e4m3fn_scaled), mixed I8+FP8, mixed 4bit+FP8, and .input_scale
    for fmt in (
        "float8_e4m3fn",
        "float8_e4m3fn_scaled",
        "float8_e4m3fn_blockwise",
        "float8_e4m3fn_rowwise",
        "fp8_e4m3fn",
    ):
        p_fmt = _build_fp8_h3_vae_ckpt(
            tmp_path / f"fp8_fmt_{fmt}.safetensors",
            comfy_quant_entry={"format": fmt},
            include_input_scale=True,
        )
        assert minimax_h3_vae.detect_minimax_h3_vae_checkpoint(p_fmt).is_fp8 is True
        # T30: parse_comfy_quant_entry(..., allow_fp8=False) and default allow_fp8 MUST reject all FP8 formats
        with pytest.raises(ValueError, match="Unsupported quantization format"):
            quant_ops_mod.parse_comfy_quant_entry({"format": fmt})
        with pytest.raises(ValueError, match="Unsupported quantization format"):
            quant_ops_mod.parse_comfy_quant_entry({"format": fmt}, allow_fp8=False)

    p_mix_i8 = _build_fp8_h3_vae_ckpt(tmp_path / "fp8_mix_i8.safetensors", mix_int8=True)
    info_mix_i8 = minimax_h3_vae.detect_minimax_h3_vae_checkpoint(p_mix_i8)
    assert info_mix_i8.is_fp8 is True and info_mix_i8.requires_native is True and info_mix_i8.is_sealed is False

    p_mix_4b = _build_fp8_h3_vae_ckpt(tmp_path / "fp8_mix_4b.safetensors", mix_4bit=True)
    info_mix_4b = minimax_h3_vae.detect_minimax_h3_vae_checkpoint(p_mix_4b)
    assert info_mix_4b.is_fp8 is True and info_mix_4b.is_4bit is True and info_mix_4b.requires_native is True

    # 6. Negative: .input_scale alone is NOT a weight scale (blockwise FP8 with only .input_scale fails closed)
    p_only_in = _build_fp8_h3_vae_ckpt(
        tmp_path / "fp8_only_in.safetensors",
        omit_scale=True,
        include_input_scale=True,
        global_quant_config={"quant_method": "fp8", "weight_block_size": [32, 32]},
    )
    with pytest.raises(ValueError, match="without a companion scale"):
        minimax_h3_vae.detect_minimax_h3_vae_checkpoint(p_only_in)

    # 7. Negative: F8_E5M2 rejected
    p_e5m2 = _build_fp8_h3_vae_ckpt(tmp_path / "fp8_e5m2.safetensors", weight_dtype="F8_E5M2")
    with pytest.raises(ValueError, match="F8_E5M2"):
        minimax_h3_vae.detect_minimax_h3_vae_checkpoint(p_e5m2)

    # 8. Negative: F64 scale rejected
    p_f64 = _build_fp8_h3_vae_ckpt(tmp_path / "fp8_f64.safetensors", scale_dtype="F64")
    with pytest.raises(ValueError, match="F64|scale dtype"):
        minimax_h3_vae.detect_minimax_h3_vae_checkpoint(p_f64)

    # 9. Negative: real NaN / +Inf / -Inf / 0.0 / -1.0 scale payloads rejected across F16/BF16/F32
    bad_payloads = [
        ("F16", [float("nan")]),
        ("BF16", [float("inf")]),
        ("F32", [float("-inf")]),
        ("F16", [0.0]),
        ("F32", [-1.0]),
    ]
    for b_idx, (sdt, bad_vals) in enumerate(bad_payloads):
        p_bad_val = _build_fp8_h3_vae_ckpt(
            tmp_path / f"fp8_badval_{b_idx}.safetensors",
            scale_dtype=sdt,
            scale_override_values=bad_vals,
        )
        with pytest.raises(ValueError, match="finite and > 0"):
            minimax_h3_vae.detect_minimax_h3_vae_checkpoint(p_bad_val)

    # 10. Negative: bad scale shapes (rank-3, wrong PerRow, non-divisible implicit Block2D without block_size)
    for b_label, fn in (
        ("rank3", lambda n, _k: [1, n, 1]),
        ("wrong_row", lambda n, _k: [n + 1]),
        ("nondiv_block2d", lambda _n, _k: [3, 3]),
    ):
        p_bsh = _build_fp8_h3_vae_ckpt(tmp_path / f"fp8_badsh_{b_label}.safetensors", scale_shape_fn=fn)
        with pytest.raises(ValueError):
            minimax_h3_vae.detect_minimax_h3_vae_checkpoint(p_bsh)

    # 11. Negative: convrot=True on FP8, bool disguised as int, malformed quantization_config (bool / 0 / len!=2 / bad json / depth>16)
    p_convrot = _build_fp8_h3_vae_ckpt(
        tmp_path / "fp8_convrot.safetensors",
        comfy_quant_entry={"format": "float8_e4m3fn", "convrot": True},
    )
    with pytest.raises(ValueError, match="convrot"):
        minimax_h3_vae.detect_minimax_h3_vae_checkpoint(p_convrot)

    p_bool_grp = _build_fp8_h3_vae_ckpt(
        tmp_path / "fp8_bool_grp.safetensors",
        comfy_quant_entry={"format": "float8_e4m3fn", "group_size": True},
    )
    with pytest.raises(ValueError):
        minimax_h3_vae.detect_minimax_h3_vae_checkpoint(p_bool_grp)

    # Invalid weight_block_size under valid quant_method=='fp8' MUST raise ValueError even with divisible scales
    for qcfg_idx, bad_qcfg in enumerate(
        (
            {"quant_method": "fp8", "weight_block_size": [True, 128]},
            {"quant_method": "fp8", "weight_block_size": [0, 128]},
            {"quant_method": "fp8", "weight_block_size": [128]},
            {"quant_method": "fp8", "weight_block_size": [1.5, 128]},
            {"quant_method": "fp8", "weight_block_size": [4097, 128]},
        )
    ):
        p_bq = _build_fp8_h3_vae_ckpt(
            tmp_path / f"fp8_badqcfg_{qcfg_idx}.safetensors",
            scale_shape_fn=lambda n, k: [n // 32, k // 32],
            global_quant_config=bad_qcfg,
        )
        with pytest.raises(ValueError):
            minimax_h3_vae.detect_minimax_h3_vae_checkpoint(p_bq)

    # Malformed / deep-nested / null-byte / >16 MiB quantization_config MUST safely fall back to (0, 0)
    oversize_qcfg = " " * (quant_ops_mod._FP8_QUANT_CONFIG_MAX_BYTES + 1)
    for fb_idx, fallback_qcfg in enumerate(
        (
            "{not-valid-json",
            "[" * 20 + "1" + "]" * 20,
            "[" * 500 + "1" + "]" * 500,
            '{"quant_method":"fp8",\x00"weight_block_size":[32,32]}',
            oversize_qcfg,
        )
    ):
        assert quant_ops_mod.parse_global_fp8_quant_config({"quantization_config": fallback_qcfg}) == (0, 0)
        if fb_idx < 4:
            # With divisible [n//32, k//32] scales, fallback (0, 0) accepts the checkpoint with block_size==(0, 0)
            p_fb_div = _build_fp8_h3_vae_ckpt(
                tmp_path / f"fp8_fb_div_{fb_idx}.safetensors",
                scale_shape_fn=lambda n, k: [n // 32, k // 32],
                global_quant_config=fallback_qcfg,
            )
            info_fb = minimax_h3_vae.detect_minimax_h3_vae_checkpoint(p_fb_div)
            assert info_fb.is_fp8 is True
            q_fb = info_fb.layer_quant["decoder.blocks.0.attn.to_qkv"]
            assert q_fb.block_size_n == 0 and q_fb.block_size_k == 0

            # With non-divisible block-48 scales, fallback (0, 0) fails implicit Block2D shape check
            p_fb_nondiv = _build_fp8_h3_vae_ckpt(
                tmp_path / f"fp8_fb_nondiv_{fb_idx}.safetensors",
                scale_shape_fn=lambda n, k: [(n + 47) // 48, (k + 47) // 48],
                global_quant_config=fallback_qcfg,
            )
            with pytest.raises(ValueError, match="Block2D"):
                minimax_h3_vae.detect_minimax_h3_vae_checkpoint(p_fb_nondiv)

    # 12. Negative: bidirectional metadata mismatch (4bit/INT8 meta on FP8, FP8 meta on dense BF16, I8, and packed 4-bit)
    p_i8_meta_on_fp8 = _build_fp8_h3_vae_ckpt(
        tmp_path / "fp8_with_i8_meta.safetensors",
        qmeta_entry={"format": "int8_convrot"},
    )
    with pytest.raises(ValueError):
        minimax_h3_vae.detect_minimax_h3_vae_checkpoint(p_i8_meta_on_fp8)

    p_4b_meta_on_fp8 = _build_fp8_h3_vae_ckpt(
        tmp_path / "fp8_with_4b_meta.safetensors",
        qmeta_entry={"format": "nvfp4"},
    )
    with pytest.raises(ValueError):
        minimax_h3_vae.detect_minimax_h3_vae_checkpoint(p_4b_meta_on_fp8)

    # Dense BF16 linear with FP8 _quantization_metadata must be rejected (:1375 guard)
    p_dense_fp8_meta = _build_fp8_h3_vae_ckpt(
        tmp_path / "dense_fp8_meta.safetensors",
        weight_dtype="BF16",
        omit_scale=True,
        qmeta_entry={"format": "float8_e4m3fn"},
    )
    with pytest.raises(ValueError, match="FP8 quantization"):
        minimax_h3_vae.detect_minimax_h3_vae_checkpoint(p_dense_fp8_meta)

    # I8 linear with FP8 _quantization_metadata must also be rejected (:1284 guard)
    p_i8_fp8_meta = _build_fp8_h3_vae_ckpt(
        tmp_path / "i8_fp8_meta.safetensors",
        weight_dtype="I8",
        qmeta_entry={"format": "float8_e4m3fn"},
    )
    with pytest.raises(ValueError, match="FP8 quantization"):
        minimax_h3_vae.detect_minimax_h3_vae_checkpoint(p_i8_fp8_meta)

    # Packed 4-bit linear (.qw_i4_packed) with FP8 metadata must be rejected (:1241 guard)
    p_packed4_fp8_meta = _build_fp8_h3_vae_ckpt(
        tmp_path / "packed4_fp8_meta.safetensors",
        mix_4bit=True,
        extra_metadata={
            "_quantization_metadata": json.dumps(
                {"layers": {"decoder.blocks.0.attn.to_out": {"format": "float8_e4m3fn"}}}
            )
        },
    )
    with pytest.raises(ValueError, match="packed 4-bit"):
        minimax_h3_vae.detect_minimax_h3_vae_checkpoint(p_packed4_fp8_meta)

    # 12b. T30: FP8 checkpoint has needs_auth == False (does NOT inject env QUANTFUNC_API_KEY / QF_SERVER_URL),
    # unlike mixed 4-bit which has is_4bit == True -> needs_auth == True
    p_fp8_auth = _build_fp8_h3_vae_ckpt(tmp_path / "fp8_no_auth.safetensors")
    synth_test_key = "qf_" + ("a" * 64)
    with monkeypatch.context() as mp:
        mp.setenv("QUANTFUNC_API_KEY", synth_test_key)
        mp.setenv("QF_SERVER_URL", "https://auth.example.invalid")
        lib_auth = _H3EncodeMockVaeLib(latent_channels=24)
        loader._bind(lib_auth)
        mp.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib_auth)
        vae_fp8_na = QuantFuncMiniMaxH3VideoVAE.from_pretrained(p_fp8_auth, device="cuda", dtype="fp16", lazy=False)
        try:
            fp8_cfg = lib_auth.vae_created[-1]["config"]
            assert "api_key" not in fp8_cfg
            assert "server_url" not in fp8_cfg
        finally:
            vae_fp8_na.close()
        vae_4b_auth = QuantFuncMiniMaxH3VideoVAE.from_pretrained(p_mix_4b, device="cuda", dtype="fp16", lazy=False)
        try:
            b4_cfg = lib_auth.vae_created[-1]["config"]
            assert b4_cfg.get("api_key") == synth_test_key
            assert b4_cfg.get("server_url") == "https://auth.example.invalid"
        finally:
            vae_4b_auth.close()

    # 12c. HF Hub symlink compatibility (default follow_symlinks=True) + explicit follow_symlinks=False O_NOFOLLOW,
    # overlapping data_offsets rejection, cumulative max_total_bytes enforcement, and single-FD proof (zero double-open TOCTOU)
    if hasattr(os, "symlink"):
        sym_fp8 = tmp_path / "sym_fp8.safetensors"
        sym_fp8.symlink_to(p_fp8_auth)
        # Default follow_symlinks=True MUST support HuggingFace Hub snapshot->blob symlinks cleanly!
        sym_spec = minimax_h3_vae.detect_minimax_h3_vae_checkpoint(sym_fp8)
        assert sym_spec.is_fp8 is True and sym_spec.requires_native is True
        sym_raw = ckpt_mod.read_safetensors_tensor_bytes(sym_fp8, ["decoder.blocks.0.attn.to_qkv.weight_scale"])
        assert len(sym_raw["decoder.blocks.0.attn.to_qkv.weight_scale"]) > 0
        # Explicit follow_symlinks=False enforces O_NOFOLLOW rejection!
        with pytest.raises(ValueError, match="symlink"):
            ckpt_mod.read_safetensors_tensor_bytes(
                sym_fp8, ["decoder.blocks.0.attn.to_qkv.weight_scale"], follow_symlinks=False
            )
        with pytest.raises(ValueError, match="symlink"):
            ckpt_mod.sniff_safetensors_header(sym_fp8, follow_symlinks=False)

    import struct as _st_ov

    ov_hdr = json.dumps(
        {
            "a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
            "b": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
        },
        separators=(",", ":"),
    ).encode("utf-8")
    ov_path = tmp_path / "overlapping_offsets.safetensors"
    ov_path.write_bytes(_st_ov.pack("<Q", len(ov_hdr)) + ov_hdr + b"\x00\x00\x80\x3f")
    with pytest.raises(ValueError, match="Overlapping data_offsets"):
        ckpt_mod.read_safetensors_tensor_bytes(ov_path, ["a", "b"])

    with pytest.raises(ValueError, match="Cumulative"):
        ckpt_mod.read_safetensors_tensor_bytes(
            p_fp8_auth,
            ["decoder.blocks.0.attn.to_qkv.weight_scale", "decoder.blocks.0.ff.w1.weight_scale"],
            max_total_bytes=16,
        )

    # Multi-U8-slice cumulative limit boundary (== passes, < total raises Cumulative slice payload)
    sl_hdr = json.dumps(
        {
            "s1.comfy_quant": {"dtype": "U8", "shape": [7], "data_offsets": [0, 7]},
            "s2.comfy_quant": {"dtype": "U8", "shape": [7], "data_offsets": [7, 14]},
        },
        separators=(",", ":"),
    ).encode("utf-8")
    sl_path = tmp_path / "multi_u8_slices.safetensors"
    sl_path.write_bytes(_st_ov.pack("<Q", len(sl_hdr)) + sl_hdr + b'{"a":1}{"b":2}')
    with ckpt_mod.open_safetensors_header_with_slices(
        sl_path, lambda k: k.endswith(".comfy_quant"), max_total_slice_bytes=14
    ) as (_p_sl, got_slices, _rt_sl):
        assert got_slices == {"s1.comfy_quant": b'{"a":1}', "s2.comfy_quant": b'{"b":2}'}
    with pytest.raises(ValueError, match="Cumulative slice payload"):
        with ckpt_mod.open_safetensors_header_with_slices(
            sl_path, lambda k: k.endswith(".comfy_quant"), max_total_slice_bytes=13
        ):
            pass

    open_calls = {"n": 0}
    orig_open_reg = ckpt_mod._open_regular_safetensors

    def _counting_open(p_arg: str, **kw: Any) -> tuple[Any, int]:
        open_calls["n"] += 1
        return orig_open_reg(p_arg, **kw)

    minimax_h3_vae.clear_h3_vae_spec_cache()
    with monkeypatch.context() as mp:
        mp.setattr(ckpt_mod, "_open_regular_safetensors", _counting_open)
        assert minimax_h3_vae.detect_minimax_h3_vae_checkpoint(p_fp8_auth, validate_scales=True).is_fp8 is True
    assert open_calls["n"] == 1, f"expected single FD open, got {open_calls['n']}"

    # 13. All 9 SDK error paths on FP8 checkpoint raise UnsupportedError with ZERO stale "sealed or 4-bit" text
    p_fp8 = _build_fp8_h3_vae_ckpt(tmp_path / "fp8_9paths.safetensors")
    info_fp8 = minimax_h3_vae.detect_minimax_h3_vae_checkpoint(p_fp8)
    monkeypatch.delenv("QF_VAE_BACKEND", raising=False)

    def _assert_clean_err(exc_info: Any) -> None:
        msg = str(exc_info.value)
        assert "sealed or 4-bit" not in msg.lower(), f"stale error copy: {msg}"

    # Path 1: backend="python"
    with pytest.raises(errors.UnsupportedError) as ei1:
        QuantFuncMiniMaxH3VideoVAE.from_pretrained(p_fp8, device="cuda", backend="python")
    _assert_clean_err(ei1)

    # Path 2: CPU device
    with pytest.raises(errors.UnsupportedError) as ei2:
        QuantFuncMiniMaxH3VideoVAE.from_pretrained(p_fp8, device="cpu", backend="auto")
    _assert_clean_err(ei2)

    # Path 3: attention_mode="sdpa" on requires_native
    with pytest.raises(errors.UnsupportedError) as ei3:
        QuantFuncMiniMaxH3VideoVAE.from_pretrained(p_fp8, device="cuda", attention_mode="sdpa")
    _assert_clean_err(ei3)

    # Path 4: load_lib returns None
    with monkeypatch.context() as mp:
        mp.setattr(minimax_h3_vae, "load_lib", lambda **_kw: None)
        with pytest.raises(errors.UnsupportedError) as ei4:
            QuantFuncMiniMaxH3VideoVAE.from_pretrained(p_fp8, device="cuda", lazy=False)
        _assert_clean_err(ei4)

    # Path 5: lib lacks qf_vae_* API
    with monkeypatch.context() as mp:
        lib_no_vae = MockVaeEngineLib(include_vae=False)
        loader._bind(lib_no_vae)
        mp.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib_no_vae)
        with pytest.raises(errors.UnsupportedError) as ei5:
            QuantFuncMiniMaxH3VideoVAE.from_pretrained(p_fp8, device="cuda", lazy=False)
        _assert_clean_err(ei5)

    # Path 6: engine version too old (simulated via _try_load_native_vae_handle checking version)
    with monkeypatch.context() as mp:
        lib_old = _H3EncodeMockVaeLib(engine_version=(0, 0, 26))
        loader._bind(lib_old)
        mp.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib_old)
        with pytest.raises(errors.UnsupportedError) as ei6:
            QuantFuncMiniMaxH3VideoVAE.from_pretrained(p_fp8, device="cuda", lazy=False)
        _assert_clean_err(ei6)

    # Path 7: direct __init__ with native_handle=None + decode/python-decoder/encoder fallback paths
    with pytest.raises(errors.UnsupportedError) as ei7a:
        QuantFuncMiniMaxH3VideoVAE(info_fp8, native_handle=None)
    _assert_clean_err(ei7a)

    with monkeypatch.context() as mp:
        lib_ok = _H3EncodeMockVaeLib(latent_channels=24)
        loader._bind(lib_ok)
        mp.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib_ok)
        vae_det = QuantFuncMiniMaxH3VideoVAE.from_pretrained(p_fp8, device="cuda", dtype="fp16", lazy=False)
        orig_nh = vae_det._native_handle
        try:
            vae_det._native_handle = None
            # Path 7b: decode with detached native handle
            with pytest.raises(errors.UnsupportedError) as ei7b:
                vae_det.decode(torch.zeros((1, 24, 1, 2, 2)))
            _assert_clean_err(ei7b)

            # Path 8: _load_python_decoder_from_checkpoint
            with pytest.raises(errors.UnsupportedError) as ei8:
                vae_det._load_python_decoder_from_checkpoint()
            _assert_clean_err(ei8)

            # Path 9a: _ensure_encoder without native encode API
            with pytest.raises(errors.UnsupportedError) as ei9a:
                vae_det._ensure_encoder()
            _assert_clean_err(ei9a)
        finally:
            vae_det._native_handle = orig_nh
            vae_det.close()

    # Path 9b: from_pretrained when _try_load_native_vae_handle returns None
    with monkeypatch.context() as mp:
        mp.setattr(minimax_h3_vae, "_try_load_native_vae_handle", lambda *a, **kw: None)
        with pytest.raises(errors.UnsupportedError) as ei9b:
            QuantFuncMiniMaxH3VideoVAE.from_pretrained(p_fp8, device="cuda", lazy=False)
        _assert_clean_err(ei9b)

    # 14. T35 (O1-M2) mutation: relaxing F8_E5M2 check turns F8_E5M2 rejection RED
    det_src = textwrap.dedent(inspect.getsource(minimax_h3_vae.detect_minimax_h3_vae_checkpoint))
    mut_e5m2_src = det_src.replace('elif w_dt == "F8_E4M3":', 'elif w_dt in ("F8_E4M3", "F8_E5M2"):')
    assert mut_e5m2_src != det_src
    ns_e5m2: dict[str, Any] = {}
    exec(mut_e5m2_src, minimax_h3_vae.__dict__, ns_e5m2)
    with pytest.raises(AssertionError):
        try:
            ns_e5m2["detect_minimax_h3_vae_checkpoint"](p_e5m2)
        except ValueError:
            pass
        else:
            raise AssertionError("mutation unexpectedly accepted F8_E5M2")

    # 15. T37 (O1-M3) mutation: skipping validate_scales payload read turns NaN scale rejection RED
    p_nan = _build_fp8_h3_vae_ckpt(tmp_path / "fp8_nan_mut.safetensors", scale_dtype="F32", scale_override_values=[float("nan")])
    with pytest.raises(ValueError, match="finite and > 0"):
        minimax_h3_vae.detect_minimax_h3_vae_checkpoint(p_nan, validate_scales=True)
    # Skipping scale payload validation accepts the NaN file -> proving the real payload check is load-bearing
    assert minimax_h3_vae.detect_minimax_h3_vae_checkpoint(p_nan, validate_scales=False).is_fp8 is True


def test_sdk_vae_orthogonal_attention_and_sparse(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T31 + T33 (O4-M4): all 9 attention_mode x sparse_attention matrix, omission of 'auto', conflicts, mutation."""
    sol_int8, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "ortho_sol.safetensors",
        arch="sol",
        num_layers=1,
        dim=64,
        heads=1,
        ffn_dim=128,
        quant="int8_convrot",
        convrot_groupsize=64,
    )
    fp8_ckpt = _build_fp8_h3_vae_ckpt(tmp_path / "ortho_fp8.safetensors")
    lib = _H3EncodeMockVaeLib(latent_channels=24)
    loader._bind(lib)
    monkeypatch.delenv("QF_VAE_BACKEND", raising=False)
    monkeypatch.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib)

    native_modes = ("auto", "fp16", "bf16", "int8", "i4xi8", "int4_pv8", "int4", "sparse")
    sparse_inputs: list[tuple[Any, str]] = [
        ("auto", "auto"),
        ("on", "on"),
        ("true", "on"),
        (True, "on"),
        ("off", "off"),
        ("false", "off"),
        (False, "off"),
    ]

    # 1. Positive matrix across all 8 native attention_mode x all sparse_attention spellings
    for ckpt in (sol_int8, fp8_ckpt):
        for attn in native_modes:
            for raw_sp, norm_sp in sparse_inputs:
                if attn == "sparse" and norm_sp == "off":
                    continue
                vae = QuantFuncMiniMaxH3VideoVAE.from_pretrained(
                    ckpt,
                    device="cuda",
                    dtype="fp16",
                    attention_mode=attn,
                    sparse_attention=raw_sp,
                    lazy=False,
                )
                try:
                    assert vae.backend == "native"
                    assert vae.attention_mode == attn
                    assert vae.sparse_attention == norm_sp
                    cfg = lib.vae_created[-1]["config"]
                    assert cfg["attention_mode"] == attn
                    if norm_sp == "auto":
                        assert "sparse_attention" not in cfg
                    else:
                        assert cfg["sparse_attention"] == norm_sp
                finally:
                    vae.close()

    # 2. Lazy materialization preserves both attention_mode and sparse_attention
    v_lazy = QuantFuncMiniMaxH3VideoVAE.from_pretrained(
        fp8_ckpt,
        device="cuda",
        dtype="fp16",
        attention_mode="int4_pv8",
        sparse_attention=True,
        lazy=True,
    )
    try:
        assert v_lazy.attention_mode == "int4_pv8"
        assert v_lazy.sparse_attention == "on"
        assert v_lazy.ensure() is True
        cfg = lib.vae_created[-1]["config"]
        assert cfg["attention_mode"] == "int4_pv8"
        assert cfg["sparse_attention"] == "on"
    finally:
        v_lazy.close()

    # 3. Negative controls: conflicts, bad types (int 0/1, None, bad str), sdpa + sparse_attention="on", sdpa + fp8
    for bad_sp in ("off", "false", False):
        with pytest.raises(ValueError, match="Conflicting VAE options"):
            QuantFuncMiniMaxH3VideoVAE.from_pretrained(
                sol_int8, device="cuda", attention_mode="sparse", sparse_attention=bad_sp
            )
    for invalid_sp in (0, 1, None, "", "maybe", 2.0):
        with pytest.raises(ValueError, match="Unsupported sparse_attention"):
            QuantFuncMiniMaxH3VideoVAE.from_pretrained(
                sol_int8, device="cuda", attention_mode="auto", sparse_attention=invalid_sp  # type: ignore[arg-type]
            )
    with pytest.raises(errors.UnsupportedError, match="attention_mode='sdpa'"):
        QuantFuncMiniMaxH3VideoVAE.from_pretrained(fp8_ckpt, device="cuda", attention_mode="sdpa")
    with pytest.raises(errors.UnsupportedError, match="attention_mode='sdpa'"):
        QuantFuncMiniMaxH3VideoVAE.from_pretrained(
            sol_int8, device="cuda", attention_mode="sdpa", sparse_attention="on"
        )

    # 4. T33 (O4-M4) mutation: dropping create_cfg["sparse_attention"] assignment turns assertion RED
    try_src = textwrap.dedent(inspect.getsource(minimax_h3_vae._try_load_native_vae_handle))
    mut_src = try_src.replace('create_cfg["sparse_attention"] = norm_sparse', "pass", 1)
    assert mut_src != try_src
    ns_mut: dict[str, Any] = {}
    exec(mut_src, minimax_h3_vae.__dict__, ns_mut)
    with monkeypatch.context() as mp:
        mp.setattr(minimax_h3_vae, "_try_load_native_vae_handle", ns_mut["_try_load_native_vae_handle"])
        v_mut = QuantFuncMiniMaxH3VideoVAE.from_pretrained(
            sol_int8,
            device="cuda",
            dtype="fp16",
            attention_mode="bf16",
            sparse_attention="on",
            lazy=False,
        )
        try:
            with pytest.raises(AssertionError):
                assert lib.vae_created[-1]["config"].get("sparse_attention") == "on"
        finally:
            v_mut.close()


def test_sdk_python_fallback_orthogonal_contract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """T46: Python fallback allows (bf16,auto)/(auto,off), rejects quantized & sparse_attention='on', preserves ('sparse','auto') + warn."""
    sol_int8, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "py_ortho_sol.safetensors",
        arch="sol",
        num_layers=1,
        dim=64,
        heads=1,
        ffn_dim=128,
        quant="int8_convrot",
        convrot_groupsize=64,
    )
    info_sol = minimax_h3_vae.detect_minimax_h3_vae_checkpoint(sol_int8)
    monkeypatch.delenv("QF_VAE_BACKEND", raising=False)

    recorded_use_int8: list[bool] = []

    def _spy_fused_attn(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        use_int8: bool = True,
        min_sq_for_int8: int = 0,
        scale: float | None = None,
    ) -> torch.Tensor:
        del min_sq_for_int8
        recorded_use_int8.append(bool(use_int8))
        return torch.nn.functional.scaled_dot_product_attention(q, k, v, scale=scale)

    z_py = torch.zeros((1, 24, 1, 2, 2), dtype=torch.float32)

    with monkeypatch.context() as mp:
        mp.setattr(minimax_h3_vae, "fused_int8_attention", _spy_fused_attn)

        # 1. Positive: ("bf16", "auto") and ("auto", "off") run on Python fallback
        recorded_use_int8.clear()
        v_bf16 = QuantFuncMiniMaxH3VideoVAE.from_pretrained(
            sol_int8, device="cpu", dtype="fp32", attention_mode="bf16", sparse_attention="auto", backend="python"
        )
        out_bf16 = v_bf16.decode(z_py).sample
        assert out_bf16.shape == (1, 3, 1, 32, 32) and torch.isfinite(out_bf16).all()
        assert recorded_use_int8 and all(flag is False for flag in recorded_use_int8)

        recorded_use_int8.clear()
        v_auto_off = QuantFuncMiniMaxH3VideoVAE.from_pretrained(
            sol_int8, device="cpu", dtype="fp32", attention_mode="auto", sparse_attention="off", backend="python"
        )
        out_auto_off = v_auto_off.decode(z_py).sample
        assert out_auto_off.shape == (1, 3, 1, 32, 32) and torch.isfinite(out_auto_off).all()
        assert any(flag is True for flag in recorded_use_int8)

        # 2. Legacy compat: ("sparse", "auto") runs exact SDPA on Python fallback and logs warning
        recorded_use_int8.clear()
        with caplog.at_level("WARNING", logger="quantfunc.models.minimax_h3_vae"):
            v_legacy_sparse = QuantFuncMiniMaxH3VideoVAE.from_pretrained(
                sol_int8,
                device="cpu",
                dtype="fp32",
                attention_mode="sparse",
                sparse_attention="auto",
                backend="python",
            )
            out_leg = v_legacy_sparse.decode(z_py).sample
        assert out_leg.shape == (1, 3, 1, 32, 32) and torch.isfinite(out_leg).all()
        assert recorded_use_int8 and all(flag is False for flag in recorded_use_int8)
        assert any("attention_mode='sparse'" in rec.message for rec in caplog.records)

    # 3. Negative: quantized modes & explicit sparse_attention='on'/True fail closed on Python fallback & direct __init__
    for q_mode in ("int8", "i4xi8", "int4_pv8", "int4"):
        with pytest.raises(errors.UnsupportedError):
            QuantFuncMiniMaxH3VideoVAE.from_pretrained(
                sol_int8, device="cpu", dtype="fp32", attention_mode=q_mode, backend="python"
            )
        with pytest.raises(errors.UnsupportedError):
            QuantFuncMiniMaxH3VideoVAE.from_pretrained(
                sol_int8, device="cpu", dtype="fp32", attention_mode=q_mode, backend="auto"
            )
        with pytest.raises(errors.UnsupportedError):
            QuantFuncMiniMaxH3VideoVAE(info_sol, attention_mode=q_mode, native_handle=None)

    for sp_on in ("on", True, "true"):
        with pytest.raises(errors.UnsupportedError):
            QuantFuncMiniMaxH3VideoVAE.from_pretrained(
                sol_int8, device="cpu", dtype="fp32", attention_mode="auto", sparse_attention=sp_on, backend="python"
            )
        with pytest.raises(errors.UnsupportedError):
            QuantFuncMiniMaxH3VideoVAE.from_pretrained(
                sol_int8, device="cpu", dtype="fp32", attention_mode="bf16", sparse_attention=sp_on, backend="auto"
            )
        with pytest.raises(errors.UnsupportedError):
            QuantFuncMiniMaxH3VideoVAE(info_sol, attention_mode="auto", sparse_attention=sp_on, native_handle=None)


def test_sealed_4bit_image_vae_detection_and_conflicts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FastVAE S4 + S5(g,h): 3-scope sealed 4-bit Image VAE detection, aliases, fallback enc_td, conflicts, & mutations."""
    from quantfunc.models import vae as vae_mod

    # 1. Classic 2-key video stub -> temporal_compression_ratio == 4 (bug-fix from 1 -> 4), is_video=True
    vid_stub = _build_sealed_h3_video_vae_ckpt(tmp_path / "sealed_vid_2key.safetensors")
    info_vid = minimax_h3_vae.detect_minimax_h3_vae_checkpoint(vid_stub)
    assert info_vid.vae_ratio_t == 4 and info_vid.clip_length == 17 and info_vid.token_drop == 3
    fast_vid = vae_mod.detect_fast_vae_checkpoint(vid_stub)
    assert fast_vid.temporal_compression_ratio == 4 and fast_vid.is_video is True

    # 2. All positive 3-scope & synonymous alias combinations resolve to image VAE (ratio_t=1, clip_length=1, token_drop=0)
    pos_metas: list[tuple[str, dict[str, Any]]] = [
        ("top_arch", {"vae_arch": "minimax_h3_image"}),
        ("top_ratio", {"vae_ratio_t": "1"}),
        ("top_not_video", {"not_video": "true"}),
        ("top_ph3", {"vae_arch": "ph3_vit"}),
        (
            "synonym_scopes",
            {
                "vae_arch": "vit2d",
                "minimax_h3_video_vae": json.dumps({"vae_arch": "minimax_h3_image", "source_config": {"vae_ratio_t": 1}}),
            },
        ),
        (
            "nested_meta",
            {"minimax_h3_video_vae": json.dumps({"vae_ratio_t": 1, "not_video": True})},
        ),
        (
            "nested_source_cfg",
            {"minimax_h3_video_vae": json.dumps({"source_config": {"not_video": "1"}})},
        ),
    ]
    for tag, extra_meta in pos_metas:
        p_img = _build_sealed_h3_video_vae_ckpt(tmp_path / f"sealed_img_{tag}.safetensors", extra_meta=extra_meta)
        info_i = minimax_h3_vae.detect_minimax_h3_vae_checkpoint(p_img)
        assert info_i.vae_ratio_t == 1, tag
        assert info_i.clip_length == 1 and info_i.token_drop == 0, tag
        assert info_i.encoder_conv_in_ndim == 5, tag
        assert info_i.encoder_time_down == (1, 1, 1, 1, 1, 1), tag
        fast_i = vae_mod.detect_fast_vae_checkpoint(p_img)
        assert fast_i.temporal_compression_ratio == 1 and fast_i.is_video is False, tag

    # 3. Minimal sealed image stub hitting `except ValueError:` in _probe_encoder_config -> encoder_time_down == (1,)*6
    min_stub = _build_sealed_h3_video_vae_ckpt(
        tmp_path / "sealed_img_min_stub.safetensors",
        extra_meta={"vae_arch": "minimax_h3_image"},
        extra_tensors={"encoder.down.0.block.0.conv1.weight": ("BF16", [1, 1, 1, 1, 1], b"\x00\x3c")},
    )
    info_min = minimax_h3_vae.detect_minimax_h3_vae_checkpoint(min_stub)
    assert info_min.vae_ratio_t == 1 and info_min.encoder_time_down == (1, 1, 1, 1, 1, 1)

    # 4. Sealed image VAE live load: _is_image_vae=True, 4D decode works without STILL_FRAME_SINGLE, T=2 rejected
    img_sealed_path = tmp_path / "sealed_img_top_arch.safetensors"
    lib_s = _H3EncodeMockVaeLib(latent_channels=24)
    loader._bind(lib_s)
    with monkeypatch.context() as mp:
        mp.setattr(minimax_h3_vae, "load_lib", lambda **_kw: lib_s)
        v_simg = QuantFuncMiniMaxH3VideoVAE.from_pretrained(img_sealed_path, device="cuda", dtype="fp16")
        try:
            assert v_simg._is_image_vae is True
            out_4d = v_simg.decode(torch.zeros((1, 24, 2, 2), dtype=torch.float16)).sample
            assert tuple(out_4d.shape) == (1, 3, 32, 32)
            assert (lib_s.vae_decode_records[-1]["flags"] & capi.QF_VAE_FLAG_STILL_FRAME_SINGLE) == 0
            with pytest.raises(ValueError, match="T=1"):
                v_simg.decode(torch.zeros((1, 24, 2, 2, 2), dtype=torch.float16))
        finally:
            v_simg.close()

    # 5. Full fail-closed negative matrix (direct _resolve_sealed_h3_temporal_ratio + safetensors header)
    neg_meta_cases: list[dict[str, Any]] = [
        {"vae_arch": 123},
        {"vae_arch": ""},
        {"vae_arch": "   "},
        {"vae_arch": "bogus_arch"},
        {"minimax_h3_video_vae": 123},
        {"minimax_h3_video_vae": None},
        {"minimax_h3_video_vae": [1]},
        {"minimax_h3_video_vae": True},
        {"minimax_h3_video_vae": "[1, 2]"},
        {"minimax_h3_video_vae": "{bad json"},
        {"minimax_h3_video_vae": '{"vae_ratio_t": NaN}'},
        {"minimax_h3_video_vae": '{"vae_ratio_t": Infinity}'},
        {"minimax_h3_video_vae": '{"source_config": [1, 2]}'},
        {"vae_arch": "minimax_h3_image", "minimax_h3_video_vae": json.dumps({"vae_arch": "minimax_ph3_image"})},
        {"vae_arch": "minimax_h3_sol", "minimax_h3_video_vae": json.dumps({"vae_arch": "minimax_h3_native"})},
        {"vae_ratio_t": "4", "minimax_h3_video_vae": json.dumps({"vae_ratio_t": 1})},
        {"vae_ratio_t": "4", "minimax_h3_video_vae": json.dumps({"source_config": {"vae_ratio_t": 1}})},
        {"vae_arch": "minimax_h3_image", "vae_ratio_t": "4"},
        {"vae_ratio_t": True},
        {"vae_ratio_t": 1.0},
        {"vae_ratio_t": -1},
        {"vae_ratio_t": 0},
        {"vae_ratio_t": 8},
        {"vae_ratio_t": "2"},
        {"vae_ratio_t": "\u0661"},
        {"vae_ratio_t": "\u00a01\u00a0"},
        {"vae_ratio_t": "1\n"},
        {"not_video": "maybe"},
        {"not_video": 1},
        {"not_video": None},
    ]
    for bad_m in neg_meta_cases:
        with pytest.raises(ValueError, match=".*"):
            minimax_h3_vae._resolve_sealed_h3_temporal_ratio(bad_m)

    # Also test end-to-end safetensors header rejection for string metadata variants
    for idx_b, bad_st_meta in enumerate(
        (
            {"vae_arch": ""},
            {"vae_ratio_t": "\u0661"},
            {"vae_arch": "minimax_h3_image", "vae_ratio_t": "4"},
            {"minimax_h3_video_vae": '{"vae_ratio_t": NaN}'},
            {"vae_arch": "minimax_h3_image", "minimax_h3_video_vae": json.dumps({"vae_arch": "minimax_ph3_image"})},
        )
    ):
        p_bad = _build_sealed_h3_video_vae_ckpt(tmp_path / f"sealed_bad_{idx_b}.safetensors", extra_meta=bad_st_meta)
        with pytest.raises(ValueError):
            minimax_h3_vae.detect_minimax_h3_vae_checkpoint(p_bad)
        with pytest.raises(ValueError):
            vae_mod.detect_fast_vae_checkpoint(p_bad)

    # 6. Mutation S5(g): reverting vae.py temporal_compression_ratio=1, is_video=True turns RED
    src_dfv = textwrap.dedent(inspect.getsource(vae_mod.detect_fast_vae_checkpoint))
    mut_g = src_dfv.replace(
        "temporal_compression_ratio=int(ratio_t),\n                latent_dim=3,\n                is_video=(int(ratio_t) > 1),",
        "temporal_compression_ratio=1,\n                latent_dim=3,\n                is_video=True,",
        1,
    )
    assert mut_g != src_dfv
    ns_g: dict[str, Any] = {}
    exec(mut_g, vae_mod.__dict__, ns_g)
    vae_mod.clear_fast_vae_spec_cache()
    bad_vid_info = ns_g["detect_fast_vae_checkpoint"](vid_stub)
    bad_img_info = ns_g["detect_fast_vae_checkpoint"](img_sealed_path)
    with pytest.raises(AssertionError):
        assert bad_vid_info.temporal_compression_ratio == 4
    with pytest.raises(AssertionError):
        assert bad_img_info.is_video is False

    # 7. Mutation S5(h): reverting minimax_h3_vae.py sealed ratio_t / enc_td / clip_length turns RED
    src_dh3 = textwrap.dedent(inspect.getsource(minimax_h3_vae.detect_minimax_h3_vae_checkpoint))
    mut_h = src_dh3.replace("vae_ratio_t = int(ratio_t)", "vae_ratio_t = 4", 1)
    assert mut_h != src_dh3
    ns_h: dict[str, Any] = {}
    exec(mut_h, minimax_h3_vae.__dict__, ns_h)
    minimax_h3_vae.clear_h3_vae_spec_cache()
    bad_h3_img = ns_h["detect_minimax_h3_vae_checkpoint"](img_sealed_path)
    with pytest.raises(AssertionError):
        assert bad_h3_img.vae_ratio_t == 1 and bad_h3_img.clip_length == 1 and bad_h3_img.token_drop == 0

    mut_h_td = src_dh3.replace(
        "enc_td = (1,) * len(enc_mult) if vae_ratio_t == 1 else _DEFAULT_ENCODER_TIME_DOWN",
        "enc_td = _DEFAULT_ENCODER_TIME_DOWN",
        1,
    )
    assert mut_h_td != src_dh3
    ns_h_td: dict[str, Any] = {}
    exec(mut_h_td, minimax_h3_vae.__dict__, ns_h_td)
    minimax_h3_vae.clear_h3_vae_spec_cache()
    bad_h3_td = ns_h_td["detect_minimax_h3_vae_checkpoint"](min_stub)
    assert bad_h3_td.vae_ratio_t == 1
    with pytest.raises(AssertionError):
        assert bad_h3_td.encoder_time_down == (1, 1, 1, 1, 1, 1)


def test_h3_vae_decode_tiled_defense_in_depth_16x16_tile_clamp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify <=16x16 latent tile & (edge-1)//2 overlap clamp for fixed-grid H3 variants (unclamped on unconstrained)."""
    from quantfunc.models._h3_vae import header_probe as hp  # noqa: PLC0415

    # 1. Verify sealed checkpoint preserves sealed_arch_hint
    sol_sealed = _build_sealed_h3_video_vae_ckpt(
        tmp_path / "sealed_sol_hint.safetensors", extra_meta={"vae_arch": "minimax_h3_sol"}
    )
    nat_sealed = _build_sealed_h3_video_vae_ckpt(
        tmp_path / "sealed_nat_hint.safetensors", extra_meta={"vae_arch": "minimax_h3_native"}
    )
    assert minimax_h3_vae.detect_minimax_h3_vae_checkpoint(sol_sealed).sealed_arch_hint == "minimax_h3_sol"
    assert minimax_h3_vae.detect_minimax_h3_vae_checkpoint(nat_sealed).sealed_arch_hint == "minimax_h3_native"

    def _run_native_tiled(arch: str, *, ratio_t: int, sealed_hint: str | None, z: torch.Tensor, **kw: Any) -> dict[str, int]:
        vae = object.__new__(QuantFuncMiniMaxH3VideoVAE)
        torch.nn.Module.__init__(vae)
        vae.arch = arch
        vae.sealed_arch_hint = sealed_hint
        vae.vae_ratio = 16
        vae.vae_ratio_t = ratio_t
        vae.tile_size = hp._DEFAULT_TILE_SIZE  # 256 -> 16 latent
        vae.tile_overlap_min = hp._DEFAULT_TILE_OVERLAP_MIN
        vae.latent_channels = 24
        vae.out_channels = 3
        vae._compute_dtype = torch.float16
        vae._device = torch.device("cuda", 0)
        vae._native_handle = object()
        vae._require_native = True
        vae._checkpoint_info = None
        captured: list[dict[str, int]] = []
        vae._check_compute_supported = lambda _caller: None
        vae._ensure_native_or_fallback = lambda: True

        def _fake_decode_native(z_in: torch.Tensor, **dkw: Any) -> torch.Tensor:
            captured.append({
                "tile_h": int(dkw["tile_h"]),
                "tile_w": int(dkw["tile_w"]),
                "tile_overlap": int(dkw["tile_overlap"]),
                "tile_t": int(dkw["tile_t"]),
            })
            return torch.zeros((1, 3, 1, 16, 16), dtype=torch.float16)

        vae._decode_native = _fake_decode_native
        monkeypatch.setattr(type(vae), "device", property(lambda self: self._device))
        vae.decode_tiled(z, **kw)
        assert len(captured) == 1
        return captured[0]

    z_vid = torch.zeros((1, 24, 5, 48, 84), dtype=torch.float16)
    z_img = torch.zeros((1, 24, 48, 84), dtype=torch.float16)
    z_small = torch.zeros((1, 24, 2, 12, 12), dtype=torch.float16)

    # 2. Fixed-grid variants clamp oversized requests to 16x16 with overlap <= (edge-1)//2 == 7
    for arch, rt, hint, z_in in (
        ("vit3d", 4, None, z_vid),
        ("image_2d", 1, None, z_img),
        ("ph3_image", 1, None, z_img),
        ("sealed_h3", 4, "minimax_h3_native", z_vid),
        ("sealed_h3", 1, "minimax_h3_image", z_img),
        ("sealed_h3", 4, None, z_vid),
    ):
        rec = _run_native_tiled(arch, ratio_t=rt, sealed_hint=hint, z=z_in, tile_x=32, tile_y=32, overlap=16)
        assert (rec["tile_h"], rec["tile_w"], rec["tile_overlap"]) == (16, 16, 7), (arch, hint, rec)

    # Asymmetric tile_x=32, tile_y=None clamps BOTH axes to 16; small <=16x16 stays at latent dims; shrink <16 preserved
    rec_asym = _run_native_tiled("vit3d", ratio_t=4, sealed_hint=None, z=z_vid, tile_x=32, tile_y=None, overlap=4)
    assert (rec_asym["tile_h"], rec_asym["tile_w"], rec_asym["tile_overlap"]) == (16, 16, 4)
    rec_sm = _run_native_tiled("vit3d", ratio_t=4, sealed_hint=None, z=z_small, tile_x=32, tile_y=32, overlap=4)
    assert (rec_sm["tile_h"], rec_sm["tile_w"], rec_sm["tile_overlap"]) == (12, 12, 4)
    rec_sh = _run_native_tiled("vit3d", ratio_t=4, sealed_hint=None, z=z_vid, tile_x=8, tile_y=8, overlap=6)
    assert (rec_sh["tile_h"], rec_sh["tile_w"], rec_sh["tile_overlap"]) == (8, 8, 3)

    # 3. Unconstrained decoder variants MUST NOT be clamped
    for arch, hint in (("sol", None), ("sealed_h3", "minimax_h3_sol")):
        rec_sol = _run_native_tiled(arch, ratio_t=4, sealed_hint=hint, z=z_vid, tile_x=32, tile_y=32, overlap=16)
        assert (rec_sol["tile_h"], rec_sol["tile_w"], rec_sol["tile_overlap"]) == (32, 32, 16)

    # 4. Python fallback path also clamps tile_size <= self.tile_size (256px)
    vae_py = object.__new__(QuantFuncMiniMaxH3VideoVAE)
    torch.nn.Module.__init__(vae_py)
    vae_py.arch = "vit3d"
    vae_py.sealed_arch_hint = None
    vae_py.vae_ratio = 16
    vae_py.vae_ratio_t = 4
    vae_py.tile_size = 256
    vae_py.tile_overlap_min = 64
    vae_py.latent_channels = 24
    vae_py.out_channels = 3
    vae_py._compute_dtype = torch.float32
    vae_py._device = torch.device("cpu")
    vae_py._native_handle = None
    vae_py._require_native = False
    vae_py._checkpoint_info = None
    py_calls: list[tuple[int, int]] = []
    vae_py._check_compute_supported = lambda _caller: None
    vae_py._ensure_decoder = lambda: None
    vae_py._decode_vit3d = lambda z5, *, tile_size, overlap_min, force_tiling: (
        py_calls.append((int(tile_size), int(overlap_min))) or torch.zeros((1, 3, 5, 16, 16))
    )
    vae_py.decode_tiled(z_vid, tile_x=32, tile_y=32, overlap=24)
    assert py_calls == [(256, 240)]



