"""Unit & mutation tests for v0.0.31 RC14 R4l SDK parity (P6a/P6b/P6c/P6d, U25b-U25e)."""

from __future__ import annotations

import ast
import ctypes
import inspect
import json
import os
import struct
import textwrap
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest
import torch

from quantfunc.core import checkpoint as _ckpt
from quantfunc.core import memory as _memory
from quantfunc.core import sol as _sol
from quantfunc.core.config import AuthConfig
from quantfunc.core.sol import SolConfig, resolve_continuation_first_layers_dense
from quantfunc.models import kandinsky_sr as _ksr
from quantfunc.models import vae as _mvae
from quantfunc.models import vsr as _mvsr
from quantfunc.models._h3_vae import header_probe as _hp
from quantfunc.models.upscalers import h3_latent_upscaler as _h3up
from quantfunc.native import capi as _capi
from quantfunc.native import handle as _handle
from quantfunc.pipelines import h3_upscaler as _p_h3up
from quantfunc.pipelines import minimax_h3 as _p_h3
from quantfunc.sampling.bundle import LatentBundle


def _write_minimal_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]], metadata: dict[str, str] | None = None) -> Path:
    header: dict[str, object] = {}
    if metadata is not None:
        header["__metadata__"] = dict(metadata)
    offset = 0
    chunks: list[bytes] = []
    for name, (dtype, shape, payload) in tensors.items():
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + len(payload)],
        }
        offset += len(payload)
        chunks.append(payload)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"".join(chunks))
    return path


def _make_sealed_h3_vae_ckpt(path: Path) -> Path:
    # Minimal sealed H3 video VAE header accepted by both detect_minimax_h3_vae_checkpoint and detect_fast_vae_checkpoint.
    cin = bytes(2 * 3 * 3 * 3 * 3 * 2)  # BF16 [2, 3, 3, 3, 3]
    cout = bytes(48 * 2 * 3 * 3 * 3 * 2)  # BF16 [48, 2, 3, 3, 3]
    blob = b"\x00" * 16
    return _write_minimal_safetensors(
        path,
        {
            "encoder.conv_in.weight": ("BF16", [2, 3, 3, 3, 3], cin),
            "encoder.down.0.block.0.conv1.weight": ("BF16", [2, 2, 3, 3, 3], bytes(2 * 2 * 3 * 3 * 3 * 2)),
            "encoder.conv_out.weight": ("BF16", [48, 2, 3, 3, 3], cout),
            "qf_sealed_payload": ("U8", [16], blob),
        },
        metadata={
            "quantfunc_metadata_kv": "sealed-kv-stub",
            "quantfunc_model_id": "minimax_h3_video_vae_sealed_test",
            "qf_sealed_temporal_ratio": "4",
        },
    )


def _make_flux1_2d_vae_ckpt(path: Path) -> Path:
    # Minimal Comfy/BFL 2D Flux1 VAE header accepted by detect_fast_vae_checkpoint.
    return _write_minimal_safetensors(
        path,
        {
            "decoder.conv_in.weight": ("BF16", [4, 16, 3, 3], bytes(4 * 16 * 3 * 3 * 2)),
            "decoder.up.0.block.0.conv1.weight": ("BF16", [4, 4, 3, 3], bytes(4 * 4 * 3 * 3 * 2)),
            "decoder.conv_out.weight": ("BF16", [3, 4, 3, 3], bytes(3 * 4 * 3 * 3 * 2)),
        },
    )


# ── U25b: P6a checkpoint.py + header_probe.py + models/vae.py ────────────────


def test_u25b_checkpoint_three_way_stat_binding_and_st_ino_zero(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ckpt = _make_flux1_2d_vae_ckpt(tmp_path / "flux_vae.safetensors")
    _ckpt.clear_safetensors_header_cache()
    orig_stat = os.stat
    orig_fstat = os.fstat

    # 1. Normal non-zero inode caches on 1st open and hits on 2nd open.
    read_calls = [0]
    orig_read_hdr = _ckpt._read_header_from_fh

    def _counting_read(*a, **kw):
        read_calls[0] += 1
        return orig_read_hdr(*a, **kw)

    monkeypatch.setattr(_ckpt, "_read_header_from_fh", _counting_read)
    with _ckpt.open_safetensors_header_with_slices(ckpt) as (h1, _, _):
        assert "decoder.conv_in.weight" in h1
    with _ckpt.open_safetensors_header_with_slices(ckpt) as (h2, _, _):
        assert "decoder.conv_in.weight" in h2
    assert read_calls[0] == 1

    # 2. st_ino == 0 on os.stat -> pre_key is None -> fail-closed NO store even if fstat has non-zero ino!
    _ckpt.clear_safetensors_header_cache()
    read_calls[0] = 0

    def _override_stat(st: os.stat_result, *, st_ino: int) -> SimpleNamespace:
        return SimpleNamespace(
            st_mode=st.st_mode,
            st_ino=st_ino,
            st_dev=st.st_dev,
            st_nlink=st.st_nlink,
            st_uid=st.st_uid,
            st_gid=st.st_gid,
            st_size=st.st_size,
            st_atime=st.st_atime,
            st_mtime=st.st_mtime,
            st_ctime=st.st_ctime,
            st_mtime_ns=st.st_mtime_ns,
            st_file_attributes=getattr(st, "st_file_attributes", 0),
        )

    def _zero_ino_stat(p, *a, **kw):
        return _override_stat(orig_stat(p, *a, **kw), st_ino=0)

    monkeypatch.setattr(os, "stat", _zero_ino_stat)
    with _ckpt.open_safetensors_header_with_slices(ckpt):
        pass
    assert len(_ckpt._ST_HEADER_CACHE) == 0
    with _ckpt.open_safetensors_header_with_slices(ckpt):
        pass
    assert read_calls[0] == 2

    # 3. fstat mismatch vs pre_key -> fail-closed NO store!
    monkeypatch.setattr(os, "stat", orig_stat)
    _ckpt.clear_safetensors_header_cache()
    read_calls[0] = 0

    def _mismatch_fstat(fd):
        st = orig_fstat(fd)
        return _override_stat(st, st_ino=int(st.st_ino) + 99999)

    monkeypatch.setattr(os, "fstat", _mismatch_fstat)
    with _ckpt.open_safetensors_header_with_slices(ckpt):
        pass
    assert len(_ckpt._ST_HEADER_CACHE) == 0
    assert read_calls[0] == 1
    _ckpt.clear_safetensors_header_cache()


def test_u25b_h3_vae_spec_cache_strength_isolation_ino0_and_eviction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt = _make_sealed_h3_vae_ckpt(tmp_path / "h3_sealed.safetensors")
    _hp.clear_h3_vae_spec_cache()
    _ckpt.clear_safetensors_header_cache()

    uncached_calls: list[int] = []
    orig_open = _hp.open_safetensors_header_with_slices

    def _spy_open(*a: Any, **kw: Any):
        uncached_calls.append(1)
        return orig_open(*a, **kw)

    monkeypatch.setattr(_hp, "open_safetensors_header_with_slices", _spy_open)

    # Weak call populates weak entry -> 2nd weak hits (0 extra reads).
    i_weak1 = _hp.detect_minimax_h3_vae_checkpoint(ckpt, validate_scales=False)
    i_weak2 = _hp.detect_minimax_h3_vae_checkpoint(ckpt, validate_scales=False)
    assert len(uncached_calls) == 1
    assert i_weak1.arch == i_weak2.arch == "sealed_h3"

    # Deep-copy isolation: mutating layer_quant on returned object MUST NOT pollute cache.
    i_weak1.layer_quant["poison"] = "mutated"
    i_weak3 = _hp.detect_minimax_h3_vae_checkpoint(ckpt, validate_scales=False)
    assert "poison" not in i_weak3.layer_quant

    # Weak entry MUST NEVER satisfy strong (validate_scales=True) lookup!
    i_strong = _hp.detect_minimax_h3_vae_checkpoint(ckpt, validate_scales=True)
    assert len(uncached_calls) == 2
    assert i_strong.arch == "sealed_h3"

    # Strong entry MUST satisfy BOTH strong AND weak lookups with 0 extra disk reads!
    _hp.detect_minimax_h3_vae_checkpoint(ckpt, validate_scales=True)
    _hp.detect_minimax_h3_vae_checkpoint(ckpt, validate_scales=False)
    assert len(uncached_calls) == 2

    # device_id=0 release_all preserves CPU spec cache; device_id=None release_all clears it!
    _memory.unload_vram(None, mode="release_all", device_id=0)
    assert len(_hp._H3_VAE_SPEC_CACHE) == 1
    _memory.unload_vram(None, mode="release_all")
    assert len(_hp._H3_VAE_SPEC_CACHE) == 0

    # st_ino == 0 -> bypasses cache completely (every call hits disk).
    orig_stat = os.stat
    monkeypatch.setattr(
        os,
        "stat",
        lambda p, *a, **kw: SimpleNamespace(
            st_mode=orig_stat(p, *a, **kw).st_mode,
            st_ino=0,
            st_dev=orig_stat(p, *a, **kw).st_dev,
            st_size=orig_stat(p, *a, **kw).st_size,
            st_mtime_ns=orig_stat(p, *a, **kw).st_mtime_ns,
            st_file_attributes=0,
        ),
    )
    uncached_calls.clear()
    _hp.detect_minimax_h3_vae_checkpoint(ckpt, validate_scales=True)
    _hp.detect_minimax_h3_vae_checkpoint(ckpt, validate_scales=True)
    assert len(uncached_calls) == 2
    assert len(_hp._H3_VAE_SPEC_CACHE) == 0

    # Oversized > 10 MiB entry is skipped; LRU=16 evicts oldest.
    monkeypatch.setattr(os, "stat", orig_stat)
    monkeypatch.setattr(_hp, "estimate_object_bytes", lambda _obj: (11 << 20))
    _hp.detect_minimax_h3_vae_checkpoint(ckpt, validate_scales=True)
    assert len(_hp._H3_VAE_SPEC_CACHE) == 0
    monkeypatch.setattr(_hp, "estimate_object_bytes", lambda _obj: 1024)
    for idx in range(18):
        _hp._put_cached_h3_vae_spec((f"/fake/{idx}", 1, idx + 1, 100, idx), i_strong, validated_scales=True)
    assert len(_hp._H3_VAE_SPEC_CACHE) == 16
    assert ("/fake/0", 1, 1, 100, 0) not in _hp._H3_VAE_SPEC_CACHE
    assert ("/fake/17", 1, 18, 100, 17) in _hp._H3_VAE_SPEC_CACHE
    _hp.clear_h3_vae_spec_cache()


def test_u25b_fast_vae_spec_cache_hit_path_preserve_ino0_and_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt = _make_flux1_2d_vae_ckpt(tmp_path / "flux1_vae.safetensors")
    _mvae.clear_fast_vae_spec_cache()
    open_calls = [0]
    orig_open = _mvae._open_regular_safetensors

    def _spy_open(*a, **kw):
        open_calls[0] += 1
        return orig_open(*a, **kw)

    monkeypatch.setattr(_mvae, "_open_regular_safetensors", _spy_open)
    info1 = _mvae.detect_fast_vae_checkpoint(ckpt)
    info2 = _mvae.detect_fast_vae_checkpoint(str(ckpt))
    assert open_calls[0] == 1
    assert info1.arch == info2.arch == "flux1_kl2d"
    assert info2.path == ckpt

    # File replacement (different size/mtime) invalidates cache.
    ckpt_alt = _make_sealed_h3_vae_ckpt(tmp_path / "flux1_vae.safetensors")
    info3 = _mvae.detect_fast_vae_checkpoint(ckpt_alt)
    assert open_calls[0] == 2
    assert info3.family == "h3"

    # release_all clears _FAST_VAE_SPEC_CACHE.
    _memory.unload_vram(None, mode="release_all")
    assert len(_mvae._FAST_VAE_SPEC_CACHE) == 0


# ── U25c: P6b NativeUpscalerHandle pool + memory.py single dispatch ──────────


class _FakePoolableLib:
    """Weak-referenceable mock native library."""

    def qf_upscaler_unload_vram(self, *_args: Any) -> int:
        return 0


class _FakePoolableUpscalerHandle:
    def __init__(
        self,
        lib,
        *,
        device_id: int = 0,
        _pool_managed: bool = False,
        resident_bytes: int = 700 << 20,
        fail_run: BaseException | None = None,
        fail_unload: bool = False,
        on_run=None,
    ) -> None:
        self.lib = lib
        self.device_id = device_id
        self._pool_managed = bool(_pool_managed)
        self._borrow_count = 0
        self._retire_when_idle = False
        self._resident = resident_bytes
        self.fail_run = fail_run
        self.fail_unload = fail_unload
        self.on_run = on_run
        self.run_count = 0
        self.unload_reqs: list[int] = []
        self.destroy_count = 0
        self.closed = False
        self._lock = threading.RLock()

    def acquire_borrow(self) -> bool:
        with self._lock:
            if self.closed or self._retire_when_idle:
                return False
            self._borrow_count += 1
            return True

    def release_borrow(self) -> None:
        do_destroy = False
        with self._lock:
            self._borrow_count = max(0, self._borrow_count - 1)
            if self._borrow_count == 0 and self._retire_when_idle and not self.closed:
                do_destroy = True
        if do_destroy:
            self.destroy()

    def new_run_params(self):
        return SimpleNamespace()

    def run(self, rp) -> None:
        if self.closed:
            raise RuntimeError("NativeUpscalerHandle.run: handle is closed")
        self.run_count += 1
        if callable(self.on_run):
            self.on_run(self, rp)
        if self.fail_run is not None:
            raise self.fail_run

    def resident_vram_bytes(self) -> int:
        return 0 if self.closed else self._resident

    def unload_vram(self, req: int = _capi.QF_UINT64_MAX) -> int:
        if self.fail_unload:
            raise RuntimeError("unload_failed")
        self.unload_reqs.append(int(req))
        freed = self._resident
        self._resident = 0
        return freed

    def destroy(self) -> None:
        with self._lock:
            if self.closed:
                return
            if self._borrow_count > 0:
                self._retire_when_idle = True
                return
            self.closed = True
            self.destroy_count += 1


def _patch_upscaler_cuda_env(monkeypatch: pytest.MonkeyPatch, *, free_gib: int, total_gib: int) -> None:
    orig_to = torch.Tensor.to
    orig_empty = torch.empty

    def _cpu_to(self_t, *a, **kw):
        dev = kw.get("device")
        if isinstance(dev, torch.device) and dev.type == "cuda":
            kw = dict(kw, device=torch.device("cpu"))
        return orig_to(self_t, *a, **kw)

    def _cpu_empty(*a, **kw):
        dev = kw.get("device")
        if isinstance(dev, torch.device) and dev.type == "cuda":
            kw = dict(kw, device=torch.device("cpu"))
        return torch.zeros(*a, **kw)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (12, 0))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _d: SimpleNamespace(cuda_stream=0x1234))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=0: (free_gib << 30, total_gib << 30))
    monkeypatch.setattr(torch.Tensor, "to", _cpu_to)
    monkeypatch.setattr(torch, "empty", _cpu_empty)


def test_u25c_native_upscaler_handle_sets_pool_managed_before_register(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_flags: list[bool] = []
    from quantfunc.native._handle import vsr_upscaler_handle as _vuh

    monkeypatch.setattr(_vuh._w, "register_live_handle", lambda h: seen_flags.append(bool(getattr(h, "_pool_managed", False))))
    h = _handle.NativeUpscalerHandle(_FakePoolableLib(), ctypes.c_void_p(0x9999), device_id=0, _pool_managed=True)
    assert seen_flags == [True]
    # Borrow blocks synchronous destroy until release_borrow().
    assert h.acquire_borrow() is True
    h.destroy()
    assert h.upscaler is not None  # deferred while borrowed!
    h.release_borrow()
    assert h.upscaler is None


def test_u25c_upscaler_pool_reuse_auth_isolation_memory_dispatch_and_thresholds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _h3up.clear_h3_upscaler_cache()
    monkeypatch.delenv("QF_VRAM_BUDGET_MB", raising=False)
    monkeypatch.delenv("QF_UPSCALER_KEEP_RESIDENT", raising=False)
    ckpt = tmp_path / "up3d.safetensors"
    ckpt.write_bytes(b"\x00" * 32)
    video = torch.zeros((1, len(_h3up.H3_LATENTS_MEAN), 2, 4, 4), dtype=torch.float32)

    _patch_upscaler_cuda_env(monkeypatch, free_gib=60, total_gib=96)
    lib = _FakePoolableLib()
    created: list[_FakePoolableUpscalerHandle] = []
    cur_auth = [AuthConfig(api_key="key_alpha_secret", server_url="https://api.example")]

    def _fake_create(l, *, weights_path, device_id=0, config_json=None, _pool_managed=False):
        h = _FakePoolableUpscalerHandle(l, device_id=device_id, _pool_managed=_pool_managed)
        created.append(h)
        return h

    with (
        mock.patch("quantfunc.native.handle.NativeUpscalerHandle.create", side_effect=_fake_create),
        mock.patch("quantfunc.native.loader.has_native_upscaler_api", return_value=True),
        mock.patch("quantfunc.native.loader.resolve_effective_engine_version", return_value=(0, 0, 31)),
        mock.patch("quantfunc.models.upscalers.h3_latent_upscaler.sync_native_auth_config", side_effect=lambda *a, **kw: cur_auth[0]),
    ):
        up = _h3up.QuantFuncH3LatentUpscalerModel(model_path=ckpt, backend="native", device="cuda:0", _lib=lib)
        # 1. Two calls on 96G with known next-stage need=16G -> single handle reused, 0 unload, 0 destroy!
        up.upscale_tensor(video, target_height=128, target_width=128, _next_stage_vram_need_bytes=16 << 30)
        up.upscale_tensor(video, target_height=128, target_width=128, _next_stage_vram_need_bytes=16 << 30)
        assert len(created) == 1
        assert created[0].run_count == 2
        assert created[0].unload_reqs == []
        assert created[0].destroy_count == 0
        assert created[0]._pool_managed is True

        # Key must NOT leak raw plaintext api_key.
        for k in _h3up._NATIVE_UPSCALER_CACHE:
            assert "key_alpha_secret" not in str(k)

        # 2. Auth isolation: different API key creates a distinct handle!
        cur_auth[0] = AuthConfig(api_key="key_beta_secret", server_url="https://api.example")
        up.upscale_tensor(video, target_height=128, target_width=128, _next_stage_vram_need_bytes=16 << 30)
        assert len(created) == 2

        # 3. memory.unload_vram(None, mode="offload_to_ram") -> SINGLE unload_vram(0) per handle, adds freed bytes!
        # Simulate that handles are ALSO in live handles registry to verify _expand_targets skips _pool_managed!
        with mock.patch("quantfunc.core.memory.iter_live_handles", return_value=list(created)):
            freed = _memory.unload_vram(None, mode="offload_to_ram")
        assert freed == 2 * (700 << 20)
        assert created[0].unload_reqs == [0]
        assert created[1].unload_reqs == [0]
        assert created[0].destroy_count == 0 and created[1].destroy_count == 0

        # 4. LRU=2 eviction: 3rd distinct auth evicts oldest idle entry (created[0]) and destroys it!
        cur_auth[0] = AuthConfig(api_key="key_gamma_secret", server_url="https://api.example")
        up.upscale_tensor(video, target_height=128, target_width=128, _next_stage_vram_need_bytes=16 << 30)
        assert len(created) == 3
        assert len(_h3up._NATIVE_UPSCALER_CACHE) == 2
        assert created[0].destroy_count == 1
        assert created[1].destroy_count == 0 and created[2].destroy_count == 0

        # 5. device_id filter on release_all: dev 1 release leaves dev 0 untouched; dev 0 clears dev 0.
        _memory.unload_vram(None, mode="release_all", device_id=1)
        assert len(_h3up._NATIVE_UPSCALER_CACHE) == 2
        _memory.unload_vram(None, mode="release_all", device_id=0)
        assert len(_h3up._NATIVE_UPSCALER_CACHE) == 0
        assert created[1].destroy_count == 1 and created[2].destroy_count == 1

        # 6. Continuous proportional co-residency thresholds (alpha=0.88, alpha_unk=0.50, beta_unk=0.025):
        #    (a) 28 GiB total / 20 GiB free (live_used=8G) + next_need=20G -> 28G > 0.88*28G (24.64G) -> REJECT, unload_vram(0)!
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=0: (20 << 30, 28 << 30))
        up.upscale_tensor(video, target_height=128, target_width=128, _next_stage_vram_need_bytes=20 << 30)
        assert created[-1].unload_reqs == [0]
        assert created[-1].destroy_count == 0

        #    (b) 96 GiB total / 12 GiB free (live_used=84G) + next_need=4G -> 88G > 0.88*96G (84.48G) -> REJECT, unload_vram(0)!
        _h3up.clear_h3_upscaler_cache()
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=0: (12 << 30, 96 << 30))
        up.upscale_tensor(video, target_height=128, target_width=128, _next_stage_vram_need_bytes=4 << 30)
        assert created[-1].unload_reqs == [0]

        #    (c) Unknown next-stage need: 24 GiB (700 MiB > 0.025*24G=614.4 MiB) -> REJECT; 96G/60G free -> KEEP!
        _h3up.clear_h3_upscaler_cache()
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=0: (20 << 30, 24 << 30))
        up.upscale_tensor(video, target_height=128, target_width=128, _next_stage_vram_need_bytes=None)
        assert created[-1].unload_reqs == [0]

        _h3up.clear_h3_upscaler_cache()
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=0: (60 << 30, 96 << 30))
        up.upscale_tensor(video, target_height=128, target_width=128, _next_stage_vram_need_bytes=None)
        assert created[-1].unload_reqs == []

        #    (d) Tight 24 GiB (live_used=4G + next_need=18G = 22G > 21.12G) and unload_vram fails -> MUST poison and destroy!
        _h3up.clear_h3_upscaler_cache()
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=0: (20 << 30, 24 << 30))
        created.clear()

        def _fake_create_fail_ul(l, *, weights_path, device_id=0, config_json=None, _pool_managed=False):
            h = _FakePoolableUpscalerHandle(l, device_id=device_id, _pool_managed=_pool_managed, fail_unload=True)
            created.append(h)
            return h

        with mock.patch("quantfunc.native.handle.NativeUpscalerHandle.create", side_effect=_fake_create_fail_ul):
            up.upscale_tensor(video, target_height=128, target_width=128, _next_stage_vram_need_bytes=18 << 30)
        assert len(created) == 1 and created[0].destroy_count == 1
        assert len(_h3up._NATIVE_UPSCALER_CACHE) == 0


def test_u25c_upscaler_pool_deferred_destroy_and_concurrent_poison_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _h3up.clear_h3_upscaler_cache()
    monkeypatch.delenv("QF_VRAM_BUDGET_MB", raising=False)
    monkeypatch.delenv("QF_UPSCALER_KEEP_RESIDENT", raising=False)
    ckpt = tmp_path / "up3d_conc.safetensors"
    ckpt.write_bytes(b"\x00" * 32)
    video = torch.zeros((1, len(_h3up.H3_LATENTS_MEAN), 2, 4, 4), dtype=torch.float32)
    _patch_upscaler_cuda_env(monkeypatch, free_gib=60, total_gib=96)
    lib = _FakePoolableLib()

    # Case A: release_all fires while borrowed -> handle stays alive during run, destroys cleanly after exit!
    in_run = threading.Event()
    allow_finish = threading.Event()
    created_a: list[_FakePoolableUpscalerHandle] = []

    def _on_run_a(h, _rp):
        in_run.set()
        assert allow_finish.wait(timeout=5.0)
        assert not h.closed

    def _create_a(l, *, weights_path, device_id=0, config_json=None, _pool_managed=False):
        h = _FakePoolableUpscalerHandle(l, device_id=device_id, _pool_managed=_pool_managed, on_run=_on_run_a)
        created_a.append(h)
        return h

    with (
        mock.patch("quantfunc.native.handle.NativeUpscalerHandle.create", side_effect=_create_a),
        mock.patch("quantfunc.native.loader.has_native_upscaler_api", return_value=True),
        mock.patch("quantfunc.native.loader.resolve_effective_engine_version", return_value=(0, 0, 31)),
        mock.patch("quantfunc.models.upscalers.h3_latent_upscaler.sync_native_auth_config", return_value=AuthConfig(api_key="k1")),
    ):
        up = _h3up.QuantFuncH3LatentUpscalerModel(model_path=ckpt, backend="native", device="cuda:0", _lib=lib)
        err_a: list[BaseException] = []

        def _worker_a():
            try:
                up.upscale_tensor(video, target_height=128, target_width=128, _next_stage_vram_need_bytes=16 << 30)
            except BaseException as exc:  # noqa: BLE001
                err_a.append(exc)

        t1 = threading.Thread(target=_worker_a)
        t1.start()
        assert in_run.wait(timeout=5.0)
        _memory.unload_vram(None, mode="release_all")
        assert created_a[0].destroy_count == 0  # still borrowed!
        allow_finish.set()
        t1.join(timeout=5.0)
        assert not err_a
        assert created_a[0].destroy_count == 1  # destroyed on release_borrow!

    # Case B: thread 1 fails and poisons entry; waiting thread 2 wakes up, detects poison, rebuilds fresh handle!
    _h3up.clear_h3_upscaler_cache()
    t1_in_run = threading.Event()
    t1_release = threading.Event()
    created_b: list[_FakePoolableUpscalerHandle] = []

    def _on_run_b(h, _rp):
        if len(created_b) == 1:
            t1_in_run.set()
            assert t1_release.wait(timeout=5.0)

    def _create_b(l, *, weights_path, device_id=0, config_json=None, _pool_managed=False):
        idx = len(created_b)
        h = _FakePoolableUpscalerHandle(
            l,
            device_id=device_id,
            _pool_managed=_pool_managed,
            fail_run=(RuntimeError("boom_t1") if idx == 0 else None),
            on_run=_on_run_b,
        )
        created_b.append(h)
        return h

    with (
        mock.patch("quantfunc.native.handle.NativeUpscalerHandle.create", side_effect=_create_b),
        mock.patch("quantfunc.native.loader.has_native_upscaler_api", return_value=True),
        mock.patch("quantfunc.native.loader.resolve_effective_engine_version", return_value=(0, 0, 31)),
        mock.patch("quantfunc.models.upscalers.h3_latent_upscaler.sync_native_auth_config", return_value=AuthConfig(api_key="k2")),
    ):
        up = _h3up.QuantFuncH3LatentUpscalerModel(model_path=ckpt, backend="native", device="cuda:0", _lib=lib)
        res_t1: list[BaseException] = []
        res_t2: list[object] = []

        def _w1():
            try:
                up.upscale_tensor(video, target_height=128, target_width=128, _next_stage_vram_need_bytes=16 << 30)
            except BaseException as exc:  # noqa: BLE001
                res_t1.append(exc)

        def _w2():
            out = up.upscale_tensor(video, target_height=128, target_width=128, _next_stage_vram_need_bytes=16 << 30)
            res_t2.append(out)

        th1 = threading.Thread(target=_w1)
        th1.start()
        assert t1_in_run.wait(timeout=5.0)
        th2 = threading.Thread(target=_w2)
        th2.start()
        # Wait briefly so th2 borrows entry 0 and blocks on entry.lock
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            with _h3up._NATIVE_UPSCALER_CACHE_LOCK:
                if created_b and created_b[0]._borrow_count >= 2:
                    break
            time.sleep(0.01)
        t1_release.set()
        th1.join(timeout=5.0)
        th2.join(timeout=5.0)
        assert len(res_t1) == 1 and "boom_t1" in str(res_t1[0])
        assert len(res_t2) == 1
        assert len(created_b) == 2
        assert created_b[0].destroy_count == 1
        assert created_b[1].run_count == 1 and created_b[1].destroy_count == 0
    _h3up.clear_h3_upscaler_cache()


def test_u25c_pipeline_forwards_next_stage_vram_need_bytes() -> None:
    captured: list[int | None] = []
    up = _p_h3up.MiniMaxH3NeuralLatentUpscaler(model_path="dummy.safetensors")

    def _fake_upscale(video, *, target_height=None, target_width=None, _next_stage_vram_need_bytes=None):
        captured.append(_next_stage_vram_need_bytes)
        return video

    up.upscale_tensor = _fake_upscale  # type: ignore[method-assign]
    b = LatentBundle(video_or_image=torch.zeros((1, 24, 2, 4, 4)), audio=None)
    up(b, target_height=64, target_width=64, _next_stage_vram_need_bytes=20 << 30)
    assert captured == [20 << 30]


# ── U25d: P6c models/vsr.py + models/kandinsky_sr.py ─────────────────────────


def test_u25d_vsr_headroom_coexist_keep_backup_same_device_budget_and_dit_res(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cuda0 = torch.device("cuda", 0)
    monkeypatch.delenv("QF_VRAM_BUDGET_MB", raising=False)
    events: list[str] = []

    class _DevCtx:
        def __enter__(self):
            return None

        def __exit__(self, *_a):
            return False

    def _mk_torch(phys_free_b: int, reserved_b: int = 0):
        return SimpleNamespace(
            cuda=SimpleNamespace(
                is_initialized=lambda: True,
                mem_get_info=lambda _d: (events.append("mem_get_info") or (phys_free_b, 24 << 30)),
                memory_reserved=lambda _d: reserved_b,
                empty_cache=lambda: events.append("empty_cache"),
                device=lambda _d: _DevCtx(),
            )
        )

    def _mk_peer(name: str, *, dev_id: int = 0, res: int | Exception | None = 2 << 30):
        def _res_fn():
            if isinstance(res, Exception):
                raise res
            return res

        return SimpleNamespace(
            device_id=dev_id,
            resident_vram_bytes=_res_fn,
            unload_vram=lambda req: events.append(f"unload:{name}:{req}") or 1024,
        )

    # 1. Coexistence tight (phys_free=4 GiB >= 256 MiB, dit_ws=5 GiB, dit_res=0) ->
    #    SINGLE mem_get_info, offloads same-device vae + upscaler with bytes_requested=0 (keeps Host Backup!),
    #    skips cross-device vae on cuda:1!
    vae0 = _mk_peer("vae0", dev_id=0, res=2 << 30)
    vae1 = _mk_peer("vae1", dev_id=1, res=2 << 30)
    lu0 = _mk_peer("lu0", dev_id=0, res=500 << 20)
    dit_ctx = SimpleNamespace(device_id=0, capacity_bytes=5 << 30, resident_vram_bytes=lambda: 0)
    ok = _ksr._ensure_stage_cuda_headroom(
        None,
        peer_handles=(("vae", vae0), ("vae", vae1)),
        extra_peers=(("upscaler", lu0),),
        device=cuda0,
        min_bytes=16 << 20,
        torch_mod=_mk_torch(4 << 30),
        dit_ctx=dit_ctx,
        dit_ws_bytes=5 << 30,
        soft_keep_backup=True,
    )
    assert ok is True
    assert events.count("mem_get_info") == 1  # single probe!
    assert "unload:vae0:0" in events
    assert "unload:lu0:0" in events
    assert not any(e.startswith("unload:vae1:") for e in events)  # cross-device untouched!
    assert events.count("empty_cache") == 1

    # 2. dit_res double-control: when dit_res == 5 GiB already resident, eff_free(4G)+dit_res(5G)=9G >= 7G -> NO offload!
    events.clear()
    ok2 = _ksr._ensure_stage_cuda_headroom(
        None,
        peer_handles=(("vae", vae0),),
        device=cuda0,
        min_bytes=16 << 20,
        torch_mod=_mk_torch(4 << 30),
        dit_resident_bytes=5 << 30,
        dit_ws_bytes=5 << 30,
        soft_keep_backup=True,
    )
    assert ok2 is False
    assert events == ["mem_get_info"]

    # 3. QF_VRAM_BUDGET_MB=8192 tighter than node vram_budget_mb=16384, deducting lu_res + torch_reserved!
    #    phys_free=20 GiB (plenty physically), eff_budget=8 GiB, peer_known=vae(2G)+lu(1G)+torch_res(2G)=5G ->
    #    eff_free=3 GiB < dit_ws(5G)+margin(2G)=7G -> MUST offload!
    monkeypatch.setenv("QF_VRAM_BUDGET_MB", "8192")
    events.clear()
    ok3 = _ksr._ensure_stage_cuda_headroom(
        None,
        peer_handles=(("vae", vae0), ("upscaler", _mk_peer("lu_b", dev_id=0, res=1 << 30))),
        device=cuda0,
        min_bytes=16 << 20,
        torch_mod=_mk_torch(20 << 30, reserved_b=2 << 30),
        dit_resident_bytes=0,
        dit_ws_bytes=5 << 30,
        vram_budget_mb=16384,
        soft_keep_backup=True,
    )
    assert ok3 is True
    assert "unload:vae0:0" in events and "unload:lu_b:0" in events

    # 4. Unknown peer resident (resident_vram_bytes raises -> None) still triggers offload!
    monkeypatch.delenv("QF_VRAM_BUDGET_MB", raising=False)
    events.clear()
    vae_unk = _mk_peer("vae_unk", dev_id=0, res=RuntimeError("probe_err"))
    assert _mvsr.safe_resident_vram_bytes_or_none(vae_unk) is None
    ok4 = _ksr._ensure_stage_cuda_headroom(
        None,
        peer_handles=(("vae", vae_unk),),
        device=cuda0,
        min_bytes=16 << 20,
        torch_mod=_mk_torch(4 << 30),
        dit_resident_bytes=0,
        dit_ws_bytes=5 << 30,
        soft_keep_backup=True,
    )
    assert ok4 is True and "unload:vae_unk:0" in events

    # 5. Legacy _soft_offload_peer still passes QF_UINT64_MAX!
    events.clear()
    assert _ksr._soft_offload_peer(None, "vae", vae0, device=cuda0) is True
    assert events == [f"unload:vae0:{_capi.QF_UINT64_MAX}"]


def test_u25d_vsr_base_passes_dit_capacity_bytes_to_qf_engine_handle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dit_f = tmp_path / "dit.safetensors"
    vae_f = tmp_path / "vae.safetensors"
    dit_f.write_bytes(b"x" * 4096)
    vae_f.write_bytes(b"y" * 2048)

    captured_kw: list[dict] = []

    def _fake_xfm_create(*a, **kw):
        captured_kw.append(dict(kw))
        return SimpleNamespace(capacity_bytes=kw.get("capacity_bytes", 0))

    class _DummySub(_mvsr.QuantFuncVsrTransformerBase):
        arch = "seedvr2"

    fake_lib = SimpleNamespace(qf_xfm_create=lambda *a: 0)
    monkeypatch.setattr(_mvsr, "assert_vsr_engine_version", lambda _l: None)
    monkeypatch.setattr(_mvsr._cfg, "sync_native_auth_config", lambda *a, **kw: None)
    monkeypatch.setattr(_mvsr._handle.QFEngineHandle, "create", staticmethod(_fake_xfm_create))

    obj = _DummySub(dit_path=str(dit_f), vae_path=str(vae_f), lib=fake_lib, _auto_load_lib=False)
    assert captured_kw and captured_kw[0]["capacity_bytes"] == 4096
    assert captured_kw[0]["host_weight_bytes"] == 4096
    assert obj._xfm_ctx.capacity_bytes == 4096


# ── U25e: P6d core/sol.py + pipelines/minimax_h3.py ──────────────────────────


def test_u25e_resolve_continuation_first_layers_dense_and_stage2_scope() -> None:
    # Exact truth table aligned 1:1 with Engine E6:
    assert resolve_continuation_first_layers_dense("fast", is_continuation=True, eff_dense_steps=0, explicit_first_layers_dense=None) == 0
    assert resolve_continuation_first_layers_dense("fast", is_continuation=True, eff_dense_steps=1, explicit_first_layers_dense=None) is None
    assert resolve_continuation_first_layers_dense("fast", is_continuation=True, eff_dense_steps=0, explicit_first_layers_dense=2) == 2
    assert resolve_continuation_first_layers_dense("balanced", is_continuation=True, eff_dense_steps=0, explicit_first_layers_dense=None) is None
    assert resolve_continuation_first_layers_dense("quality", is_continuation=True, eff_dense_steps=0, explicit_first_layers_dense=None) is None
    assert resolve_continuation_first_layers_dense("off", is_continuation=True, eff_dense_steps=0, explicit_first_layers_dense=None) is None
    assert resolve_continuation_first_layers_dense("fast", is_continuation=False, eff_dense_steps=0, explicit_first_layers_dense=None) is None
    assert resolve_continuation_first_layers_dense(None, is_continuation=True, eff_dense_steps=0, explicit_first_layers_dense=None) is None

    # End-to-end _stage_sparse_dense_scope:
    # 1. fast() Stage 2 with total=8, split=3 -> eff_dense=0 -> first_layers_dense=0!
    cfg_fast = SolConfig.from_profile("fast")
    pipe = SimpleNamespace(transformer=SimpleNamespace(sol_config=cfg_fast))
    with _p_h3._stage_sparse_dense_scope(pipe, total_steps=8, split_step=3, is_stage2=True):
        s2_cfg = pipe.transformer.sol_config
        assert s2_cfg.first_steps_dense == 0
        assert s2_cfg.first_layers_dense == 0
        wire = s2_cfg.to_native(total_steps=5)
        assert wire is not None
        assert wire["first_layers_dense"] == 0
        assert wire["budget_edge_steps"] == 0  # short-schedule 1..6 preserved!
        assert len(s2_cfg.to_dict()) == 24
    assert pipe.transformer.sol_config is cfg_fast

    # 2. fast() Stage 2 with first_steps_dense=3, total=4, split=2 -> eff_dense=1 > 0 -> first_layers_dense=None!
    cfg_fast_fsd3 = SolConfig.from_profile("fast", first_steps_dense=3)
    pipe2 = SimpleNamespace(transformer=SimpleNamespace(sol_config=cfg_fast_fsd3))
    with _p_h3._stage_sparse_dense_scope(pipe2, total_steps=4, split_step=2, is_stage2=True):
        assert pipe2.transformer.sol_config.first_steps_dense == 1
        assert pipe2.transformer.sol_config.first_layers_dense is None

    # 3. fast() Stage 2 with explicit first_layers_dense=2 -> preserved!
    cfg_fast_exp = SolConfig.from_profile("fast", first_layers_dense=2)
    pipe3 = SimpleNamespace(transformer=SimpleNamespace(sol_config=cfg_fast_exp))
    with _p_h3._stage_sparse_dense_scope(pipe3, total_steps=8, split_step=3, is_stage2=True):
        assert pipe3.transformer.sol_config.first_steps_dense == 0
        assert pipe3.transformer.sol_config.first_layers_dense == 2

    # 4. balanced() Stage 2 -> first_layers_dense untouched (None)!
    cfg_bal = SolConfig.from_profile("balanced")
    pipe4 = SimpleNamespace(transformer=SimpleNamespace(sol_config=cfg_bal))
    with _p_h3._stage_sparse_dense_scope(pipe4, total_steps=8, split_step=3, is_stage2=True):
        assert pipe4.transformer.sol_config.first_layers_dense is None


# ── CR Coverage Arms: TOCTOU fstat / st_ino==0 / Upscaler / VSR Multi-GPU ────


def _clone_stat_with(st: os.stat_result, **overrides: Any) -> SimpleNamespace:
    fields: dict[str, Any] = {
        "st_mode": st.st_mode,
        "st_ino": st.st_ino,
        "st_dev": st.st_dev,
        "st_nlink": st.st_nlink,
        "st_uid": st.st_uid,
        "st_gid": st.st_gid,
        "st_size": st.st_size,
        "st_atime": st.st_atime,
        "st_mtime": st.st_mtime,
        "st_ctime": st.st_ctime,
        "st_mtime_ns": st.st_mtime_ns,
        "st_file_attributes": getattr(st, "st_file_attributes", 0),
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


def test_u25b_fast_vae_st_ino_zero_and_fstat_toctou_bypass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt = _make_flux1_2d_vae_ckpt(tmp_path / "flux1_toctou.safetensors")
    _mvae.clear_fast_vae_spec_cache()
    orig_stat = os.stat
    orig_fstat = os.fstat
    open_calls = [0]
    orig_open = _mvae._open_regular_safetensors

    def _spy_open(*a: Any, **kw: Any):
        open_calls[0] += 1
        return orig_open(*a, **kw)

    monkeypatch.setattr(_mvae, "_open_regular_safetensors", _spy_open)

    # 1. st_ino == 0 on os.stat -> fail-closed bypass (zero cache entries, every call opens disk).
    monkeypatch.setattr(os, "stat", lambda p, *a, **kw: _clone_stat_with(orig_stat(p, *a, **kw), st_ino=0))
    i1 = _mvae.detect_fast_vae_checkpoint(ckpt)
    i2 = _mvae.detect_fast_vae_checkpoint(ckpt)
    assert i1.arch == i2.arch == "flux1_kl2d"
    assert open_calls[0] == 2
    assert len(_mvae._FAST_VAE_SPEC_CACHE) == 0

    # 2. Pre-open ABA swap: pre_key == post_key on os.stat, but open FD has different fstat inode -> NO cache!
    monkeypatch.setattr(os, "stat", orig_stat)
    _mvae.clear_fast_vae_spec_cache()
    open_calls[0] = 0
    monkeypatch.setattr(os, "fstat", lambda fd: _clone_stat_with(orig_fstat(fd), st_ino=int(orig_fstat(fd).st_ino) + 77777))
    info_swap = _mvae.detect_fast_vae_checkpoint(ckpt)
    assert info_swap.arch == "flux1_kl2d"
    assert len(_mvae._FAST_VAE_SPEC_CACHE) == 0
    assert open_calls[0] == 1

    # 3. Mid-read in-place drift: pre-fstat matches pre_key, post-fstat mtime_ns drifts -> NO cache!
    _mvae.clear_fast_vae_spec_cache()
    fstat_n = [0]

    def _drifting_fstat(fd: int):
        fstat_n[0] += 1
        st = orig_fstat(fd)
        # Call 1: _open_regular_safetensors, Call 2: pre-classify fstat, Call 3: post-classify fstat.
        if fstat_n[0] >= 3:
            return _clone_stat_with(st, st_mtime_ns=int(st.st_mtime_ns) + 1)
        return st

    monkeypatch.setattr(os, "fstat", _drifting_fstat)
    info_drift = _mvae.detect_fast_vae_checkpoint(ckpt)
    assert info_drift.arch == "flux1_kl2d"
    assert len(_mvae._FAST_VAE_SPEC_CACHE) == 0
    _mvae.clear_fast_vae_spec_cache()


def test_u25b_h3_vae_header_probe_three_way_fstat_toctou_bypass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt = _make_sealed_h3_vae_ckpt(tmp_path / "h3_toctou.safetensors")
    _hp.clear_h3_vae_spec_cache()
    _ckpt.clear_safetensors_header_cache()
    orig_fstat = os.fstat

    open_calls = [0]
    orig_open = _hp.open_safetensors_header_with_slices

    def _spy_open(*a: Any, **kw: Any):
        open_calls[0] += 1
        return orig_open(*a, **kw)

    monkeypatch.setattr(_hp, "open_safetensors_header_with_slices", _spy_open)

    # 1. Pre-open ABA swap: os.stat pre_key == post_key, but open FD fstat inode differs -> NO cache!
    monkeypatch.setattr(
        os,
        "fstat",
        lambda fd: _clone_stat_with(orig_fstat(fd), st_ino=int(orig_fstat(fd).st_ino) + 88888),
    )
    info1 = _hp.detect_minimax_h3_vae_checkpoint(ckpt, validate_scales=True)
    assert info1.arch == "sealed_h3"
    assert len(_hp._H3_VAE_SPEC_CACHE) == 0
    info2 = _hp.detect_minimax_h3_vae_checkpoint(ckpt, validate_scales=True)
    assert info2.arch == "sealed_h3"
    assert open_calls[0] == 2
    assert len(_hp._H3_VAE_SPEC_CACHE) == 0

    # 2. fstat reports st_ino == 0 while os.stat has real inode -> NO cache!
    _hp.clear_h3_vae_spec_cache()
    _ckpt.clear_safetensors_header_cache()
    monkeypatch.setattr(os, "fstat", lambda fd: _clone_stat_with(orig_fstat(fd), st_ino=0))
    _hp.detect_minimax_h3_vae_checkpoint(ckpt, validate_scales=True)
    assert len(_hp._H3_VAE_SPEC_CACHE) == 0

    # 3. Mid-read in-place drift: fst_pre/fst_post match, but post-yield fst_end mtime_ns drifts -> NO cache!
    _hp.clear_h3_vae_spec_cache()
    _ckpt.clear_safetensors_header_cache()
    fstat_n = [0]

    def _end_drift_fstat(fd: int):
        fstat_n[0] += 1
        st = orig_fstat(fd)
        # Call 1: _open_regular_safetensors, Call 2: fst_pre, Call 3: fst_post, Call 4: post-yield fst_end.
        if fstat_n[0] >= 4:
            return _clone_stat_with(st, st_mtime_ns=int(st.st_mtime_ns) + 1)
        return st

    monkeypatch.setattr(os, "fstat", _end_drift_fstat)
    _hp.detect_minimax_h3_vae_checkpoint(ckpt, validate_scales=True)
    assert len(_hp._H3_VAE_SPEC_CACHE) == 0

    # 4. Control: uncontested read binds pre_key == fd_key == post_key and caches!
    monkeypatch.setattr(os, "fstat", orig_fstat)
    _hp.clear_h3_vae_spec_cache()
    _ckpt.clear_safetensors_header_cache()
    open_calls[0] = 0
    _hp.detect_minimax_h3_vae_checkpoint(ckpt, validate_scales=True)
    _hp.detect_minimax_h3_vae_checkpoint(ckpt, validate_scales=True)
    assert open_calls[0] == 1
    assert len(_hp._H3_VAE_SPEC_CACHE) == 1
    _hp.clear_h3_vae_spec_cache()


def test_u25c_upscaler_non_weakref_lib_killswitch_single_cleaner_lock_and_atexit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _h3up.clear_h3_upscaler_cache()
    monkeypatch.delenv("QF_VRAM_BUDGET_MB", raising=False)
    monkeypatch.delenv("QF_UPSCALER_KEEP_RESIDENT", raising=False)
    ckpt = tmp_path / "up3d_cr_arms.safetensors"
    ckpt.write_bytes(b"\x00" * 32)
    video = torch.zeros((1, len(_h3up.H3_LATENTS_MEAN), 2, 4, 4), dtype=torch.float32)
    _patch_upscaler_cuda_env(monkeypatch, free_gib=60, total_gib=96)

    # 1. Non-weakrefable object() lib bypasses pool and destroys handle cleanly on every call.
    created_obj: list[_FakePoolableUpscalerHandle] = []

    def _create_obj(l, *, weights_path, device_id=0, config_json=None, _pool_managed=False):
        h = _FakePoolableUpscalerHandle(l, device_id=device_id, _pool_managed=_pool_managed)
        created_obj.append(h)
        return h

    with (
        mock.patch("quantfunc.native.handle.NativeUpscalerHandle.create", side_effect=_create_obj),
        mock.patch("quantfunc.native.loader.has_native_upscaler_api", return_value=True),
        mock.patch("quantfunc.native.loader.resolve_effective_engine_version", return_value=(0, 0, 31)),
        mock.patch("quantfunc.models.upscalers.h3_latent_upscaler.sync_native_auth_config", return_value=AuthConfig(api_key="k_obj")),
    ):
        up_obj = _h3up.QuantFuncH3LatentUpscalerModel(model_path=ckpt, backend="native", device="cuda:0", _lib=object())
        up_obj.upscale_tensor(video, target_height=128, target_width=128, _next_stage_vram_need_bytes=16 << 30)
        up_obj.upscale_tensor(video, target_height=128, target_width=128, _next_stage_vram_need_bytes=16 << 30)
        assert len(_h3up._NATIVE_UPSCALER_CACHE) == 0
        assert len(created_obj) == 2
        assert created_obj[0].destroy_count == 1
        assert created_obj[1].destroy_count == 1

    # 2. QF_UPSCALER_KEEP_RESIDENT kill switch on 96G and 80G (case-insensitive 0/false/no/off).
    cuda0 = torch.device("cuda", 0)
    for total_g, free_g, next_need in ((96, 60, 16 << 30), (80, 50, None)):
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=0, fg=free_g, tg=total_g: (fg << 30, tg << 30))
        monkeypatch.delenv("QF_UPSCALER_KEEP_RESIDENT", raising=False)
        assert _h3up._should_keep_native_upscaler_resident(
            cuda0, vram_budget_mb=0, upscaler_bytes=700 << 20, next_stage_vram_need_bytes=next_need
        ) is True
        for falsy_val in ("0", "false", "FALSE", "no", "NO", "off", "Off", " 0 "):
            monkeypatch.setenv("QF_UPSCALER_KEEP_RESIDENT", falsy_val)
            assert _h3up._should_keep_native_upscaler_resident(
                cuda0, vram_budget_mb=0, upscaler_bytes=700 << 20, next_stage_vram_need_bytes=next_need
            ) is False
        monkeypatch.setenv("QF_UPSCALER_KEEP_RESIDENT", "1")
        assert _h3up._should_keep_native_upscaler_resident(
            cuda0, vram_budget_mb=0, upscaler_bytes=700 << 20, next_stage_vram_need_bytes=next_need
        ) is True

    # End-to-end: QF_UPSCALER_KEEP_RESIDENT=0 on 96G forces unload_vram(0) instead of keeping resident!
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=0: (60 << 30, 96 << 30))
    monkeypatch.setenv("QF_UPSCALER_KEEP_RESIDENT", "0")
    lib = _FakePoolableLib()
    created_ks: list[_FakePoolableUpscalerHandle] = []

    def _create_ks(l, *, weights_path, device_id=0, config_json=None, _pool_managed=False):
        h = _FakePoolableUpscalerHandle(l, device_id=device_id, _pool_managed=_pool_managed)
        created_ks.append(h)
        return h

    with (
        mock.patch("quantfunc.native.handle.NativeUpscalerHandle.create", side_effect=_create_ks),
        mock.patch("quantfunc.native.loader.has_native_upscaler_api", return_value=True),
        mock.patch("quantfunc.native.loader.resolve_effective_engine_version", return_value=(0, 0, 31)),
        mock.patch("quantfunc.models.upscalers.h3_latent_upscaler.sync_native_auth_config", return_value=AuthConfig(api_key="k_ks")),
    ):
        up_ks = _h3up.QuantFuncH3LatentUpscalerModel(model_path=ckpt, backend="native", device="cuda:0", _lib=lib)
        up_ks.upscale_tensor(video, target_height=128, target_width=128, _next_stage_vram_need_bytes=16 << 30)
        assert len(created_ks) == 1
        assert created_ks[0].unload_reqs == [0]
    monkeypatch.delenv("QF_UPSCALER_KEEP_RESIDENT", raising=False)

    # 3. Single dispatch on unload_vram(None, mode="release_all"): _clean_native_upscaler_cache runs ONCE, not twice!
    native_clean_calls: list[tuple[str, int | None]] = []
    orig_native_clean = _h3up._clean_native_upscaler_cache

    def _spy_native_clean(mode: str, device_id: int | None, bytes_requested: int = _capi.QF_UINT64_MAX) -> int:
        native_clean_calls.append((mode, device_id))
        return orig_native_clean(mode, device_id, bytes_requested)

    monkeypatch.setattr(_h3up, "_clean_native_upscaler_cache", _spy_native_clean)
    orig_reg_cleaner = _memory._GLOBAL_VRAM_CACHE_CLEANERS["h3_latent_upscaler.native_cache"]
    monkeypatch.setitem(_memory._GLOBAL_VRAM_CACHE_CLEANERS, "h3_latent_upscaler.native_cache", _spy_native_clean)
    try:
        with _h3up._MODEL_CACHE_LOCK:
            _h3up._MODEL_CACHE[("fake", 1, 1, "fp32")] = object()
        _memory.unload_vram(None, mode="release_all")
        assert native_clean_calls == [("release_all", None)]
        assert len(_h3up._MODEL_CACHE) == 0

        # Direct clear_h3_upscaler_cache() clears BOTH CPU _MODEL_CACHE and native cache!
        native_clean_calls.clear()
        with _h3up._MODEL_CACHE_LOCK:
            _h3up._MODEL_CACHE[("fake2", 1, 1, "fp32")] = object()
        _h3up.clear_h3_upscaler_cache()
        assert len(_h3up._MODEL_CACHE) == 0
        assert native_clean_calls == [("release_all", None)]
    finally:
        monkeypatch.setitem(_memory._GLOBAL_VRAM_CACHE_CLEANERS, "h3_latent_upscaler.native_cache", orig_reg_cleaner)

    # 4. Lock discipline: setting _retire_when_idle MUST hold _destroy_lock on LRU eviction and poison paths!
    class _LockTrackingLock:
        def __init__(self) -> None:
            self._rlock = threading.RLock()
            self.depth = 0

        def __enter__(self) -> _LockTrackingLock:
            self._rlock.acquire()
            self.depth += 1
            return self

        def __exit__(self, *a: Any) -> bool:
            self.depth -= 1
            self._rlock.release()
            return False

    class _LockCheckedHandle(_FakePoolableUpscalerHandle):
        def __init__(self, *a: Any, **kw: Any) -> None:
            self._destroy_lock = _LockTrackingLock()
            self.retire_write_locked_states: list[bool] = []
            self._retire_backing = False
            super().__init__(*a, **kw)

        @property
        def _retire_when_idle(self) -> bool:
            return self._retire_backing

        @_retire_when_idle.setter
        def _retire_when_idle(self, val: bool) -> None:
            if val:
                self.retire_write_locked_states.append(self._destroy_lock.depth > 0)
            self._retire_backing = bool(val)

    # 4a. Poison on _exec_handle exception acquires _destroy_lock!
    _h3up.clear_h3_upscaler_cache()
    lh_exc = _LockCheckedHandle(lib, _pool_managed=True, fail_run=RuntimeError("boom_lock"))
    with (
        mock.patch("quantfunc.native.handle.NativeUpscalerHandle.create", return_value=lh_exc),
        mock.patch("quantfunc.native.loader.has_native_upscaler_api", return_value=True),
        mock.patch("quantfunc.native.loader.resolve_effective_engine_version", return_value=(0, 0, 31)),
        mock.patch("quantfunc.models.upscalers.h3_latent_upscaler.sync_native_auth_config", return_value=AuthConfig(api_key="k_lk1")),
    ):
        up_lk = _h3up.QuantFuncH3LatentUpscalerModel(model_path=ckpt, backend="native", device="cuda:0", _lib=lib)
        with pytest.raises(RuntimeError, match="boom_lock"):
            up_lk.upscale_tensor(video, target_height=128, target_width=128, _next_stage_vram_need_bytes=16 << 30)
    assert lh_exc.retire_write_locked_states and all(lh_exc.retire_write_locked_states)

    # 4b. LRU eviction of an actively borrowed handle MUST NOT prematurely set _retire_when_idle
    # while borrow_count > 0 (protects in-flight borrower); once returned, cache is clean!
    _h3up.clear_h3_upscaler_cache()
    lh_lru1 = _LockCheckedHandle(lib, _pool_managed=True)
    lh_lru2 = _LockCheckedHandle(lib, _pool_managed=True)
    lh_lru3 = _LockCheckedHandle(lib, _pool_managed=True)
    assert lh_lru1.acquire_borrow() is True
    with _h3up._NATIVE_UPSCALER_CACHE_LOCK:
        _h3up._NATIVE_UPSCALER_CACHE[("k1",)] = _h3up._NativeUpscalerPoolEntry(
            handle=lh_lru1, device_id=0, lock=threading.Lock(), borrow_count=1
        )
        _h3up._NATIVE_UPSCALER_CACHE[("k2",)] = _h3up._NativeUpscalerPoolEntry(
            handle=lh_lru2, device_id=0, lock=threading.Lock(), borrow_count=0
        )
    with (
        mock.patch("quantfunc.native.handle.NativeUpscalerHandle.create", return_value=lh_lru3),
        mock.patch("quantfunc.native.loader.has_native_upscaler_api", return_value=True),
        mock.patch("quantfunc.native.loader.resolve_effective_engine_version", return_value=(0, 0, 31)),
        mock.patch("quantfunc.models.upscalers.h3_latent_upscaler.sync_native_auth_config", return_value=AuthConfig(api_key="k_lru3")),
    ):
        up_lru = _h3up.QuantFuncH3LatentUpscalerModel(model_path=ckpt, backend="native", device="cuda:0", _lib=lib)
        up_lru.upscale_tensor(video, target_height=128, target_width=128, _next_stage_vram_need_bytes=16 << 30)
    assert lh_lru1._retire_when_idle is False
    assert lh_lru1.destroy_count == 0
    assert lh_lru1.retire_write_locked_states == []
    lh_lru1.release_borrow()
    _h3up.clear_h3_upscaler_cache()

    # 5. Live verification of the module-level __name__ guard (cleaner dedup + atexit registration)!
    tree = ast.parse(Path(_h3up.__file__).read_text(encoding="utf-8"))
    guard_nodes = [
        n
        for n in tree.body
        if isinstance(n, ast.If)
        and isinstance(n.test, ast.Compare)
        and isinstance(n.test.left, ast.Name)
        and n.test.left.id == "__name__"
    ]
    assert len(guard_nodes) == 1
    reg_cleaners: list[tuple[str, Any]] = []
    reg_atexit: list[Any] = []
    fake_ns: dict[str, Any] = {
        "__name__": "quantfunc.models.upscalers.h3_latent_upscaler",
        "_memory": SimpleNamespace(register_vram_cache_cleaner=lambda name, fn: reg_cleaners.append((name, fn))),
        "atexit": SimpleNamespace(register=lambda fn: reg_atexit.append(fn)),
        "_clear_cpu_model_cache": _h3up._clear_cpu_model_cache,
        "_clean_native_upscaler_cache": _h3up._clean_native_upscaler_cache,
        "clear_h3_upscaler_cache": _h3up.clear_h3_upscaler_cache,
    }
    exec(compile(ast.Module(body=guard_nodes, type_ignores=[]), str(_h3up.__file__), "exec"), fake_ns)
    assert [name for name, _ in reg_cleaners] == ["h3_latent_upscaler", "h3_latent_upscaler.native_cache"]
    assert reg_atexit == [_h3up.clear_h3_upscaler_cache]
    # Negative guard check: non-matching __name__ registers nothing.
    reg_cleaners.clear()
    reg_atexit.clear()
    fake_ns["__name__"] = "not_h3_latent_upscaler"
    exec(compile(ast.Module(body=guard_nodes, type_ignores=[]), str(_h3up.__file__), "exec"), fake_ns)
    assert reg_cleaners == [] and reg_atexit == []


def test_u25d_vsr_is_peer_same_cuda_device_multigpu_unknown_peer_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cuda0 = torch.device("cuda", 0)
    cuda1 = torch.device("cuda", 1)
    unk_peer = SimpleNamespace()
    none_peer = SimpleNamespace(device_id=None)
    bool_peer = SimpleNamespace(device_id=True)
    dev0_peer = SimpleNamespace(device_id=0)
    dev1_peer = SimpleNamespace(device_id=1)

    t_mgpu = SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: 2, current_device=lambda: 0))
    t_sgpu = SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: 1, current_device=lambda: 0))
    t_err = SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: (_ for _ in ()).throw(RuntimeError("probe"))))

    # Multi-GPU: unknown/None/bool peer_dev MUST return False (never evict across GPUs)!
    assert _mvsr._is_peer_same_cuda_device(unk_peer, cuda0, t_mgpu) is False
    assert _mvsr._is_peer_same_cuda_device(none_peer, cuda0, t_mgpu) is False
    assert _mvsr._is_peer_same_cuda_device(bool_peer, cuda0, t_mgpu) is False
    assert _mvsr._is_peer_same_cuda_device(dev0_peer, cuda0, t_mgpu) is True
    assert _mvsr._is_peer_same_cuda_device(dev1_peer, cuda0, t_mgpu) is False
    assert _mvsr._is_peer_same_cuda_device(dev1_peer, cuda1, t_mgpu) is True

    # Non-zero target device cuda:1 with unknown peer_dev fails closed even when device_count == 1/0!
    assert _mvsr._is_peer_same_cuda_device(none_peer, cuda1, t_sgpu) is False

    # device_count probe error fails closed!
    assert _mvsr._is_peer_same_cuda_device(none_peer, cuda0, t_err) is False

    # Single-GPU on cuda:0 permits unknown peer_dev; torch_mod=None consults torch.cuda.device_count!
    assert _mvsr._is_peer_same_cuda_device(none_peer, cuda0, t_sgpu) is True
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    assert _mvsr._is_peer_same_cuda_device(none_peer, cuda0) is False

    # End-to-end: ensure_stage_cuda_headroom on multi-GPU skips unknown-device peer!
    ev: list[str] = []
    unk_handle = SimpleNamespace(
        resident_vram_bytes=lambda: 2 << 30,
        unload_vram=lambda req: ev.append(f"unload:{req}") or 1,
    )
    ft_mg = SimpleNamespace(
        cuda=SimpleNamespace(
            device_count=lambda: 2,
            mem_get_info=lambda _d: (4 << 30, 24 << 30),
            memory_reserved=lambda _d: 0,
            empty_cache=lambda: ev.append("empty_cache"),
        )
    )
    ok = _ksr._ensure_stage_cuda_headroom(
        None,
        peer_handles=(("vae", unk_handle),),
        device=cuda0,
        min_bytes=16 << 20,
        torch_mod=ft_mg,
        dit_resident_bytes=0,
        dit_ws_bytes=5 << 30,
        soft_keep_backup=True,
    )
    assert ok is False
    assert ev == []


# ── Concrete Mutation Arms (M-P6a, M-P6b, M-P6c, M-P6d) ──────────────────────


def test_mutation_p6a_stat_ino_zero_and_fstat_toctou_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt_flux = _make_flux1_2d_vae_ckpt(tmp_path / "mut_p6a_flux.safetensors")
    ckpt_h3 = _make_sealed_h3_vae_ckpt(tmp_path / "mut_p6a_h3.safetensors")
    orig_stat = os.stat
    orig_fstat = os.fstat

    # M-P6a.1: removing `if st.st_ino == 0: return None` in checkpoint._make_st_header_cache_key turns RED!
    src_mk = textwrap.dedent(inspect.getsource(_ckpt._make_st_header_cache_key))
    mut_mk = src_mk.replace("if st.st_ino == 0:\n        return None", "if False:\n        return None", 1)
    assert mut_mk != src_mk
    ns_mk: dict[str, Any] = {}
    exec(mut_mk, _ckpt.__dict__, ns_mk)
    monkeypatch.setattr(_ckpt, "_make_st_header_cache_key", ns_mk["_make_st_header_cache_key"])
    zero_st = _clone_stat_with(orig_stat(ckpt_flux), st_ino=0)
    monkeypatch.setattr(os, "stat", lambda p, *a, **kw: zero_st)
    with pytest.raises(AssertionError):
        assert _ckpt.stat_identity_key(ckpt_flux) is None
    monkeypatch.undo()

    # M-P6a.2: removing 3-way `fd_key` guard in header_probe.detect_minimax_h3_vae_checkpoint turns RED!
    src_hp = textwrap.dedent(inspect.getsource(_hp.detect_minimax_h3_vae_checkpoint))
    mut_hp = src_hp.replace(
        "if pre_key is not None and fd_key is not None and pre_key == fd_key:",
        "if pre_key is not None:",
        1,
    )
    assert mut_hp != src_hp
    ns_hp: dict[str, Any] = {}
    exec(mut_hp, _hp.__dict__, ns_hp)
    _hp.clear_h3_vae_spec_cache()
    _ckpt.clear_safetensors_header_cache()
    monkeypatch.setattr(
        os, "fstat", lambda fd: _clone_stat_with(orig_fstat(fd), st_ino=int(orig_fstat(fd).st_ino) + 55555)
    )
    ns_hp["detect_minimax_h3_vae_checkpoint"](ckpt_h3, validate_scales=True)
    with pytest.raises(AssertionError):
        assert len(_hp._H3_VAE_SPEC_CACHE) == 0
    _hp.clear_h3_vae_spec_cache()
    monkeypatch.undo()

    # M-P6a.3: removing `and fstat_match` in vae.detect_fast_vae_checkpoint turns RED!
    src_vae = textwrap.dedent(inspect.getsource(_mvae.detect_fast_vae_checkpoint))
    mut_vae = src_vae.replace("if pre_key is not None and fstat_match:", "if pre_key is not None:", 1)
    assert mut_vae != src_vae
    ns_vae: dict[str, Any] = {}
    exec(mut_vae, _mvae.__dict__, ns_vae)
    _mvae.clear_fast_vae_spec_cache()
    monkeypatch.setattr(
        os, "fstat", lambda fd: _clone_stat_with(orig_fstat(fd), st_ino=int(orig_fstat(fd).st_ino) + 66666)
    )
    ns_vae["detect_fast_vae_checkpoint"](ckpt_flux)
    with pytest.raises(AssertionError):
        assert len(_mvae._FAST_VAE_SPEC_CACHE) == 0
    _mvae.clear_fast_vae_spec_cache()


def test_mutation_p6b_upscaler_killswitch_and_memory_pool_managed_skip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # M-P6b.1: removing QF_UPSCALER_KEEP_RESIDENT check in _should_keep_native_upscaler_resident turns RED!
    src_keep = textwrap.dedent(inspect.getsource(_h3up._should_keep_native_upscaler_resident))
    mut_keep = src_keep.replace("if raw_keep in _UPSCALER_FALSY_ENV_VALUES:\n        return False", "if False:\n        return False", 1)
    assert mut_keep != src_keep
    ns_keep: dict[str, Any] = {}
    exec(mut_keep, _h3up.__dict__, ns_keep)
    monkeypatch.delenv("QF_VRAM_BUDGET_MB", raising=False)
    monkeypatch.setenv("QF_UPSCALER_KEEP_RESIDENT", "0")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=0: (60 << 30, 96 << 30))
    with pytest.raises(AssertionError):
        assert (
            ns_keep["_should_keep_native_upscaler_resident"](
                torch.device("cuda", 0),
                vram_budget_mb=0,
                upscaler_bytes=700 << 20,
                next_stage_vram_need_bytes=16 << 30,
            )
            is False
        )
    monkeypatch.undo()

    # M-P6b.2: removing `_pool_managed` skip in memory._expand_targets causes double-dispatch (turns RED)!
    src_exp = textwrap.dedent(inspect.getsource(_memory._expand_targets))
    mut_exp = src_exp.replace(
        'if getattr(h, "_pool_managed", False):\n                continue',
        "if False:\n                continue",
        1,
    )
    assert mut_exp != src_exp
    ns_exp: dict[str, Any] = {}
    exec(mut_exp, _memory.__dict__, ns_exp)
    monkeypatch.setattr(_memory, "_expand_targets", ns_exp["_expand_targets"])

    _h3up.clear_h3_upscaler_cache()
    lib = _FakePoolableLib()
    h = _FakePoolableUpscalerHandle(lib, device_id=0, _pool_managed=True)
    with _h3up._NATIVE_UPSCALER_CACHE_LOCK:
        _h3up._NATIVE_UPSCALER_CACHE[("mut_k",)] = _h3up._NativeUpscalerPoolEntry(
            handle=h, device_id=0, lock=threading.Lock(), borrow_count=0
        )
    with mock.patch("quantfunc.core.memory.iter_live_handles", return_value=[h]):
        _memory.unload_vram(None, mode="offload_to_ram")
    with pytest.raises(AssertionError):
        assert h.unload_reqs == [0]  # mutated code double-dispatches [QF_UINT64_MAX, 0]!
    _h3up.clear_h3_upscaler_cache()


def test_mutation_p6c_vsr_capacity_keep_backup_and_multigpu_unknown_peer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cuda0 = torch.device("cuda", 0)

    # M-P6c.1: reverting keep-backup bytes_requested=0 -> QF_UINT64_MAX turns RED!
    src_kb = textwrap.dedent(inspect.getsource(_mvsr._soft_offload_peer_keep_backup))
    mut_kb = src_kb.replace(
        "req_bytes = 0 if kind in _STAGE_KEEP_BACKUP_KINDS else _capi.QF_UINT64_MAX",
        "req_bytes = _capi.QF_UINT64_MAX",
        1,
    )
    assert mut_kb != src_kb
    ns_kb: dict[str, Any] = {}
    exec(mut_kb, _mvsr.__dict__, ns_kb)
    reqs: list[int] = []
    peer_v = SimpleNamespace(device_id=0, unload_vram=lambda r: reqs.append(int(r)) or 1)
    assert ns_kb["_soft_offload_peer_keep_backup"](None, "vae", peer_v, device=cuda0) is True
    with pytest.raises(AssertionError):
        assert reqs == [0]

    # M-P6c.2: reverting multi-GPU unknown-peer guard in _is_peer_same_cuda_device turns RED!
    src_sd = textwrap.dedent(inspect.getsource(_mvsr._is_peer_same_cuda_device))
    mut_sd = src_sd.replace(
        "if _cuda_device_count_best_effort(torch_mod) > 1:\n        return False",
        "if False:\n        return False",
        1,
    )
    assert mut_sd != src_sd
    ns_sd: dict[str, Any] = {}
    exec(mut_sd, _mvsr.__dict__, ns_sd)
    t_mgpu = SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: 2, current_device=lambda: 0))
    with pytest.raises(AssertionError):
        assert ns_sd["_is_peer_same_cuda_device"](SimpleNamespace(device_id=None), cuda0, t_mgpu) is False

    # M-P6c.3: removing capacity_bytes=dit_sz in QuantFuncVsrTransformerBase._create_xfm_handle turns RED!
    src_init = textwrap.dedent(inspect.getsource(_mvsr.QuantFuncVsrTransformerBase._create_xfm_handle))
    mut_init = src_init.replace("capacity_bytes=dit_sz,\n", "", 1)
    assert mut_init != src_init
    ns_init: dict[str, Any] = {}
    exec(mut_init, _mvsr.__dict__, ns_init)
    dit_f = tmp_path / "mut_dit.safetensors"
    vae_f = tmp_path / "mut_vae.safetensors"
    dit_f.write_bytes(b"x" * 4096)
    vae_f.write_bytes(b"y" * 2048)
    seen_kw: list[dict[str, Any]] = []

    class _MutSub(_mvsr.QuantFuncVsrTransformerBase):
        arch = "seedvr2"
        _create_xfm_handle = ns_init["_create_xfm_handle"]

    fake_lib = SimpleNamespace(qf_xfm_create=lambda *a: 0)
    monkeypatch.setattr(_mvsr, "assert_vsr_engine_version", lambda _l: None)
    monkeypatch.setattr(_mvsr._cfg, "sync_native_auth_config", lambda *a, **kw: None)
    monkeypatch.setattr(
        _mvsr._handle.QFEngineHandle,
        "create",
        staticmethod(lambda *a, **kw: (seen_kw.append(dict(kw)) or SimpleNamespace(capacity_bytes=kw.get("capacity_bytes", 0)))),
    )
    obj = _MutSub(dit_path=str(dit_f), vae_path=str(vae_f), lib=fake_lib, _auto_load_lib=False)
    with pytest.raises(AssertionError):
        assert obj._xfm_ctx.capacity_bytes == 4096


def test_mutation_p6d_sol_continuation_fast_e6_parity() -> None:
    src_sol = textwrap.dedent(inspect.getsource(resolve_continuation_first_layers_dense))

    # M-P6d.1: dropping `and eff_ds == 0` violates eff_dense_steps > 0 E6 parity (turns RED)!
    mut_sol1 = src_sol.replace("and eff_ds == 0:", ":", 1)
    assert mut_sol1 != src_sol
    ns1: dict[str, Any] = {}
    exec(mut_sol1, _sol.__dict__, ns1)
    with pytest.raises(AssertionError):
        assert (
            ns1["resolve_continuation_first_layers_dense"](
                "fast", is_continuation=True, eff_dense_steps=1, explicit_first_layers_dense=None
            )
            is None
        )

    # M-P6d.2: returning None unconditionally breaks Stage 2 fast() first_layers_dense=0 (turns RED)!
    mut_sol2 = src_sol.replace("return 0", "return None", 1)
    assert mut_sol2 != src_sol
    ns2: dict[str, Any] = {}
    exec(mut_sol2, _sol.__dict__, ns2)
    with pytest.raises(AssertionError):
        assert (
            ns2["resolve_continuation_first_layers_dense"](
                "fast", is_continuation=True, eff_dense_steps=0, explicit_first_layers_dense=None
            )
            == 0
        )


def test_r4l_final_cr_universal_sdk_fixes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Covers Final CR R1 universal SDK fixes: cleaner dispatch, quant_ops 0 GPU bytes,
    WDDM eff_total + single probe, SCAIL-2 CPU cache + unload clear, and post-read path check."""
    from quantfunc.core import checkpoint as _ckpt
    from quantfunc.core import memory as _mem
    from quantfunc.core import quant_ops as _qops
    from quantfunc.models import vsr as _vsr
    from quantfunc.pipelines import scail2 as _scail2

    # 1. _invoke_cache_cleaner handles 2-arg, **kwargs, kw-only bytes_requested, and 3-arg-other cleanly.
    calls: list[str] = []
    _mem._invoke_cache_cleaner(lambda m, d: calls.append("pos2") or 0, mode="release_all", device_id=None, bytes_requested=99)
    _mem._invoke_cache_cleaner(lambda m, d, **kw: calls.append(f"kw:{kw.get('bytes_requested')}") or 0, mode="release_all", device_id=None, bytes_requested=99)
    _mem._invoke_cache_cleaner(lambda m, d, *, bytes_requested=0: calls.append(f"kwonly:{bytes_requested}") or 0, mode="release_all", device_id=None, bytes_requested=99)
    _mem._invoke_cache_cleaner(lambda m, d, flag=False: calls.append(f"other3:{flag}") or 0, mode="release_all", device_id=None, bytes_requested=99)
    assert calls == ["pos2", "kw:99", "kwonly:99", "other3:False"]

    # 2. quant_ops cleaner clears CPU caches and returns 0 GPU bytes (never item count).
    _qops.clear_caches()
    _ = _qops.regular_orthogonal_matrix(16, device=torch.device("cpu"))
    freed = _qops._clean_quant_ops_vram_cache("release_all", None)
    assert freed == 0

    # 3. SCAIL-2 ClipVisionFeatureCache stores on CPU and clears on unload_vram(release_all).
    vcache = _scail2.ClipVisionFeatureCache()
    vcache.put("k1", torch.ones((1, 4, 8), dtype=torch.float32))
    assert vcache.entry_count == 1
    _mem._run_global_vram_cache_cleaners(mode="release_all", device_id=None)
    assert vcache.entry_count == 0

    # 4. vsr.ensure_stage_cuda_headroom uses eff_total (min(phys_total, budget)) for WDDM 18%
    #    and performs a single probe (zero redundant empty_cache + re-probe) when coexist triggers.
    probe_cnt = {"mem": 0, "empty": 0, "offload": 0}
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            mem_get_info=lambda _dev: (probe_cnt.__setitem__("mem", probe_cnt["mem"] + 1) or (128 << 20, 24 << 30)),
            empty_cache=lambda: probe_cnt.__setitem__("empty", probe_cnt["empty"] + 1),
            memory_reserved=lambda _dev: 0,
            is_initialized=lambda: True,
        )
    )
    fake_peer = SimpleNamespace(
        device_id=0,
        resident_vram_bytes=lambda: 1536 << 20,
        unload_vram=lambda req=0: probe_cnt.__setitem__("offload", probe_cnt["offload"] + 1) or 1,
    )
    monkeypatch.setenv("QF_WDDM_SIMULATE", "1")
    offloaded = _vsr.ensure_stage_cuda_headroom(
        SimpleNamespace(),
        peer_handles=(("vae", fake_peer),),
        device=SimpleNamespace(type="cuda", index=0),
        min_bytes=8 << 20,
        torch_mod=fake_torch,
        dit_ctx=SimpleNamespace(resident_vram_bytes=lambda: 0),
        dit_ws_bytes=5 << 30,
        vram_budget_mb=8192,
        soft_keep_backup=True,
    )
    assert offloaded is True
    assert probe_cnt["mem"] == 1
    assert probe_cnt["empty"] == 1  # only post-offload empty_cache, NOT pre-offload double probe!

    # 5. checkpoint.py post-read path stat check uses non-raising stat_identity_key and avoids 3rd canon call.
    st_file = tmp_path / "hdr_check.safetensors"
    hdr = json.dumps({"w": {"dtype": "F16", "shape": [2], "data_offsets": [0, 4]}}).encode("utf-8")
    st_file.write_bytes(len(hdr).to_bytes(8, "little") + hdr + b"\x00\x00\x00\x00")
    stat_calls = {"pre": 0, "post": 0, "canon": 0}
    orig_stat_key = _ckpt._stat_key_for_read
    orig_stat_id = _ckpt.stat_identity_key
    orig_canon = _ckpt._canon_cache_path

    def _spy_stat(p: str, *, follow_symlinks: bool = True) -> Any:
        stat_calls["pre"] += 1
        return orig_stat_key(p, follow_symlinks=follow_symlinks)

    def _spy_stat_id(p: Any, *, follow_symlinks: bool = True) -> Any:
        stat_calls["post"] += 1
        return orig_stat_id(p, follow_symlinks=follow_symlinks)

    def _spy_canon(p: Any) -> str:
        stat_calls["canon"] += 1
        return orig_canon(p)

    monkeypatch.setattr(_ckpt, "_stat_key_for_read", _spy_stat)
    monkeypatch.setattr(_ckpt, "stat_identity_key", _spy_stat_id)
    monkeypatch.setattr(_ckpt, "_canon_cache_path", _spy_canon)
    _ckpt.clear_safetensors_header_cache()
    with _ckpt.open_safetensors_header_with_slices(st_file) as (parsed, _, _):
        assert "w" in parsed
    assert stat_calls["pre"] == 1
    assert stat_calls["post"] == 1
    assert stat_calls["canon"] == 2  # pre-read + post-read only (zero 3rd canonicalization!)


def test_r4l_r2_wddm_eff_total_discriminative_and_act_workspace_and_empty_peer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R2 discriminative & mutation tests for WDDM eff_total, +1 GiB act workspace, and empty-peer short-circuit."""
    cuda0 = torch.device("cuda", 0)
    monkeypatch.delenv("QF_VRAM_BUDGET_MB", raising=False)

    def _mk_probe(phys_free: int, phys_total: int, counts: dict[str, int]):
        return SimpleNamespace(
            cuda=SimpleNamespace(
                mem_get_info=lambda _d: (counts.__setitem__("mem", counts["mem"] + 1) or (phys_free, phys_total)),
                empty_cache=lambda: counts.__setitem__("empty", counts["empty"] + 1),
                memory_reserved=lambda _d: 0,
                is_initialized=lambda: True,
            )
        )

    def _mk_peer(name: str, res_b: int, offloads: list[tuple[str, int]]):
        return SimpleNamespace(
            device_id=0,
            resident_vram_bytes=lambda: res_b,
            unload_vram=lambda req=0: (offloads.append((name, int(req))) or 1),
        )

    # 1. WDDM 18% discriminative test: phys_total=24G vs eff_budget=12G (12288 MiB).
    #    dit_ws=5G, act_ws=1G, dit_res=0, vae_res=1G.
    #    - With eff_total=12G: 18% margin = 2.16G -> threshold = 8.16G.
    #    - With buggy phys_total=24G: min(3G, 4.32G)=3G -> threshold = 9.0G.
    #    At phys_free=8.5G (eff_free=min(8.5G, 12G-1G)=8.5G):
    #    - Correct code: 8.5G >= 8.16G -> NO offload (False).
    #    - Mutated code (phys_total): 8.5G < 9.0G -> offload (True) -> RED!
    monkeypatch.setenv("QF_WDDM_SIMULATE", "1")
    counts = {"mem": 0, "empty": 0}
    offloads: list[tuple[str, int]] = []
    vae1g = _mk_peer("vae", 1 << 30, offloads)
    res_above = _mvsr.ensure_stage_cuda_headroom(
        None,
        peer_handles=(("vae", vae1g),),
        device=cuda0,
        min_bytes=0,
        torch_mod=_mk_probe((8 << 30) + (512 << 20), 24 << 30, counts),
        dit_ctx=SimpleNamespace(resident_vram_bytes=lambda: 0),
        dit_ws_bytes=5 << 30,
        vram_budget_mb=12288,
        soft_keep_backup=True,
    )
    assert res_above is False
    assert offloads == [] and counts == {"mem": 1, "empty": 0}

    # At phys_free=8.1G (< 8.16G WDDM threshold, > 8.0G Linux threshold): MUST offload under WDDM!
    counts2 = {"mem": 0, "empty": 0}
    res_below = _mvsr.ensure_stage_cuda_headroom(
        None,
        peer_handles=(("vae", vae1g),),
        device=cuda0,
        min_bytes=0,
        torch_mod=_mk_probe((8 << 30) + (100 << 20), 24 << 30, counts2),
        dit_ctx=SimpleNamespace(resident_vram_bytes=lambda: 0),
        dit_ws_bytes=5 << 30,
        vram_budget_mb=12288,
        soft_keep_backup=True,
    )
    assert res_below is True
    assert offloads == [("vae", 0)] and counts2 == {"mem": 1, "empty": 1}

    # Mutation arm M-R2.1: reverting eff_total -> phys_total in WDDM 18% turns RED!
    src_hr = textwrap.dedent(inspect.getsource(_mvsr.ensure_stage_cuda_headroom))
    mut_wddm = src_hr.replace("(eff_total * 18) // 100", "(phys_total * 18) // 100", 1)
    assert mut_wddm != src_hr
    ns_wddm: dict[str, Any] = {}
    exec(mut_wddm, _mvsr.__dict__, ns_wddm)
    mut_off: list[tuple[str, int]] = []
    mut_res = ns_wddm["ensure_stage_cuda_headroom"](
        None,
        peer_handles=(("vae", _mk_peer("vae", 1 << 30, mut_off)),),
        device=cuda0,
        min_bytes=0,
        torch_mod=_mk_probe((8 << 30) + (512 << 20), 24 << 30, {"mem": 0, "empty": 0}),
        dit_ctx=SimpleNamespace(resident_vram_bytes=lambda: 0),
        dit_ws_bytes=5 << 30,
        vram_budget_mb=12288,
        soft_keep_backup=True,
    )
    with pytest.raises(AssertionError):
        assert mut_res is False

    # 2. +1 GiB activation workspace boundary (non-WDDM): dit_ws=5G + act=1G + margin=2G = 8G.
    monkeypatch.setenv("QF_WDDM_SIMULATE", "0")
    monkeypatch.setattr(os, "name", "posix")
    off_act: list[tuple[str, int]] = []
    assert (
        _mvsr.ensure_stage_cuda_headroom(
            None,
            peer_handles=(("vae", _mk_peer("vae", 1 << 30, off_act)),),
            device=cuda0,
            min_bytes=0,
            torch_mod=_mk_probe((8 << 30) - 1, 24 << 30, {"mem": 0, "empty": 0}),
            dit_ctx=SimpleNamespace(resident_vram_bytes=lambda: 0),
            dit_ws_bytes=5 << 30,
            soft_keep_backup=True,
        )
        is True
    )
    assert off_act == [("vae", 0)]
    off_act.clear()
    assert (
        _mvsr.ensure_stage_cuda_headroom(
            None,
            peer_handles=(("vae", _mk_peer("vae", 1 << 30, off_act)),),
            device=cuda0,
            min_bytes=0,
            torch_mod=_mk_probe(8 << 30, 24 << 30, {"mem": 0, "empty": 0}),
            dit_ctx=SimpleNamespace(resident_vram_bytes=lambda: 0),
            dit_ws_bytes=5 << 30,
            soft_keep_backup=True,
        )
        is False
    )
    assert off_act == []

    # Mutation arm M-R2.2: dropping + act_ws + turns RED at (8 GiB - 1)!
    mut_act = src_hr.replace("+ act_ws +", "+", 1)
    assert mut_act != src_hr
    ns_act: dict[str, Any] = {}
    exec(mut_act, _mvsr.__dict__, ns_act)
    with pytest.raises(AssertionError):
        assert (
            ns_act["ensure_stage_cuda_headroom"](
                None,
                peer_handles=(("vae", _mk_peer("vae", 1 << 30, [])),),
                device=cuda0,
                min_bytes=0,
                torch_mod=_mk_probe((8 << 30) - 1, 24 << 30, {"mem": 0, "empty": 0}),
                dit_ctx=SimpleNamespace(resident_vram_bytes=lambda: 0),
                dit_ws_bytes=5 << 30,
                soft_keep_backup=True,
            )
            is True
        )

    # 2b. Approved P5a formula: act_ws = max(4 * min_bytes, dit_ws // 5, 512 MiB) across 2 GiB / 5 GiB / 8 GiB DiT + 4*min_bytes.
    #     - 2 GiB DiT (min_bytes=0): act_ws = max(0, 409.6 MiB, 512 MiB) = 512 MiB -> threshold = 4.5 GiB.
    #       At phys_free=4.75 GiB (< old fixed 5.0 GiB, > P5a 4.5 GiB): NO offload!
    off_2g: list[tuple[str, int]] = []
    assert (
        _mvsr.ensure_stage_cuda_headroom(
            None,
            peer_handles=(("vae", _mk_peer("vae", 2 << 30, off_2g)),),
            device=cuda0,
            min_bytes=0,
            torch_mod=_mk_probe((4 << 30) + (768 << 20), 24 << 30, {"mem": 0, "empty": 0}),
            dit_ctx=SimpleNamespace(resident_vram_bytes=lambda: 0),
            dit_ws_bytes=2 << 30,
            soft_keep_backup=True,
        )
        is False
    )
    assert off_2g == []
    assert (
        _mvsr.ensure_stage_cuda_headroom(
            None,
            peer_handles=(("vae", _mk_peer("vae", 2 << 30, off_2g)),),
            device=cuda0,
            min_bytes=0,
            torch_mod=_mk_probe((4 << 30) + (512 << 20) - 1, 24 << 30, {"mem": 0, "empty": 0}),
            dit_ctx=SimpleNamespace(resident_vram_bytes=lambda: 0),
            dit_ws_bytes=2 << 30,
            soft_keep_backup=True,
        )
        is True
    )
    assert off_2g == [("vae", 0)]

    #     - 8 GiB DiT (min_bytes=0): act_ws = (8 GiB) // 5 (~1.6 GiB) -> threshold = 10 GiB + (8 GiB // 5) (~11.6 GiB).
    #       At phys_free=11.25 GiB (> old fixed 11.0 GiB, < P5a ~11.6 GiB): MUST offload!
    thr_8g = (8 << 30) + ((8 << 30) // 5) + (2 << 30)
    off_8g: list[tuple[str, int]] = []
    assert (
        _mvsr.ensure_stage_cuda_headroom(
            None,
            peer_handles=(("vae", _mk_peer("vae", 2 << 30, off_8g)),),
            device=cuda0,
            min_bytes=0,
            torch_mod=_mk_probe((11 << 30) + (256 << 20), 24 << 30, {"mem": 0, "empty": 0}),
            dit_ctx=SimpleNamespace(resident_vram_bytes=lambda: 0),
            dit_ws_bytes=8 << 30,
            soft_keep_backup=True,
        )
        is True
    )
    assert off_8g == [("vae", 0)]
    off_8g.clear()
    assert (
        _mvsr.ensure_stage_cuda_headroom(
            None,
            peer_handles=(("vae", _mk_peer("vae", 2 << 30, off_8g)),),
            device=cuda0,
            min_bytes=0,
            torch_mod=_mk_probe(thr_8g, 24 << 30, {"mem": 0, "empty": 0}),
            dit_ctx=SimpleNamespace(resident_vram_bytes=lambda: 0),
            dit_ws_bytes=8 << 30,
            soft_keep_backup=True,
        )
        is False
    )
    assert off_8g == []

    #     - 4 * min_bytes dominating (2 GiB DiT, min_bytes=512 MiB -> act_ws = 2 GiB -> threshold = 6 GiB).
    off_mb: list[tuple[str, int]] = []
    assert (
        _mvsr.ensure_stage_cuda_headroom(
            None,
            peer_handles=(("vae", _mk_peer("vae", 2 << 30, off_mb)),),
            device=cuda0,
            min_bytes=512 << 20,
            torch_mod=_mk_probe((6 << 30) - 1, 24 << 30, {"mem": 0, "empty": 0}),
            dit_ctx=SimpleNamespace(resident_vram_bytes=lambda: 0),
            dit_ws_bytes=2 << 30,
            soft_keep_backup=True,
        )
        is True
    )
    assert off_mb == [("vae", 0)]
    off_mb.clear()
    assert (
        _mvsr.ensure_stage_cuda_headroom(
            None,
            peer_handles=(("vae", _mk_peer("vae", 2 << 30, off_mb)),),
            device=cuda0,
            min_bytes=512 << 20,
            torch_mod=_mk_probe(6 << 30, 24 << 30, {"mem": 0, "empty": 0}),
            dit_ctx=SimpleNamespace(resident_vram_bytes=lambda: 0),
            dit_ws_bytes=2 << 30,
            soft_keep_backup=True,
        )
        is False
    )
    assert off_mb == []

    # Mutation arm M-R3.act_fixed: reverting P5a formula back to fixed 1 GiB turns RED at 8 GiB (11.25 GiB free)!
    mut_fixed_1g = src_hr.replace(
        "dit_ws // _STAGE_DIT_ACT_WORKSPACE_DIVISOR,",
        "1 << 30,",
        1,
    )
    assert mut_fixed_1g != src_hr
    ns_f1g: dict[str, Any] = {}
    exec(mut_fixed_1g, _mvsr.__dict__, ns_f1g)
    with pytest.raises(AssertionError):
        assert (
            ns_f1g["ensure_stage_cuda_headroom"](
                None,
                peer_handles=(("vae", _mk_peer("vae", 2 << 30, [])),),
                device=cuda0,
                min_bytes=0,
                torch_mod=_mk_probe((11 << 30) + (256 << 20), 24 << 30, {"mem": 0, "empty": 0}),
                dit_ctx=SimpleNamespace(resident_vram_bytes=lambda: 0),
                dit_ws_bytes=8 << 30,
                soft_keep_backup=True,
            )
            is True
        )

    # 3. min_bytes == 0 with all same-device peers resident == 0: ZERO mem_get_info, ZERO empty_cache, ZERO unload!
    counts_empty = {"mem": 0, "empty": 0}
    off_empty: list[tuple[str, int]] = []
    vae0 = _mk_peer("vae0", 0, off_empty)
    assert (
        _mvsr.ensure_stage_cuda_headroom(
            None,
            peer_handles=(("vae", vae0),),
            device=cuda0,
            min_bytes=0,
            torch_mod=_mk_probe(64 << 20, 24 << 30, counts_empty),
            dit_ctx=SimpleNamespace(resident_vram_bytes=lambda: 0),
            dit_ws_bytes=5 << 30,
            soft_keep_backup=True,
        )
        is False
    )
    assert counts_empty == {"mem": 0, "empty": 0}
    assert off_empty == []

    # Positive min_bytes > 0 with all same-device peers known resident == 0:
    # (a) phys_free < need: AT MOST 1 mem_get_info + 1 empty_cache, ZERO unload_vram(0), returns False!
    counts_pos = {"mem": 0, "empty": 0}
    off_pos: list[tuple[str, int]] = []
    assert (
        _mvsr.ensure_stage_cuda_headroom(
            None,
            peer_handles=(("vae", _mk_peer("vae0", 0, off_pos)),),
            device=cuda0,
            min_bytes=16 << 20,
            torch_mod=_mk_probe(128 << 20, 12 << 30, counts_pos),
            dit_ctx=SimpleNamespace(resident_vram_bytes=lambda: 0),
            dit_ws_bytes=5 << 30,
            soft_keep_backup=True,
        )
        is False
    )
    assert counts_pos == {"mem": 1, "empty": 1}
    assert off_pos == []

    # (b) phys_free >= need with all peers resident == 0: 1 mem_get_info, 0 empty_cache, 0 unload!
    counts_pos_ok = {"mem": 0, "empty": 0}
    off_pos_ok: list[tuple[str, int]] = []
    assert (
        _mvsr.ensure_stage_cuda_headroom(
            None,
            peer_handles=(("vae", _mk_peer("vae0", 0, off_pos_ok)),),
            device=cuda0,
            min_bytes=16 << 20,
            torch_mod=_mk_probe(512 << 20, 12 << 30, counts_pos_ok),
            dit_ctx=SimpleNamespace(resident_vram_bytes=lambda: 0),
            dit_ws_bytes=5 << 30,
            soft_keep_backup=True,
        )
        is False
    )
    assert counts_pos_ok == {"mem": 1, "empty": 0}
    assert off_pos_ok == []

    # Mixed peers (vae0 res=0, lu0 res=1G) with BOTH min_bytes=0 AND min_bytes>0 -> offloads ONLY lu0, skips empty vae0!
    for mb_mix in (0, 16 << 20):
        off_mix: list[tuple[str, int]] = []
        assert (
            _mvsr.ensure_stage_cuda_headroom(
                None,
                peer_handles=(("vae", _mk_peer("vae0", 0, off_mix)), ("upscaler", _mk_peer("lu0", 1 << 30, off_mix))),
                device=cuda0,
                min_bytes=mb_mix,
                torch_mod=_mk_probe(2 << 30, 24 << 30, {"mem": 0, "empty": 0}),
                dit_ctx=SimpleNamespace(resident_vram_bytes=lambda: 0),
                dit_ws_bytes=5 << 30,
                soft_keep_backup=True,
            )
            is True
        )
        assert off_mix == [("lu0", 0)]

    # 4. Non-DiT stage (dit_ws_bytes == 0): ZERO resident_vram_bytes() queries (no extra lock/C-API calls)!
    res_probe_calls = {"n": 0}
    non_dit_off: list[int] = []
    non_dit_peer = SimpleNamespace(
        device_id=0,
        resident_vram_bytes=lambda: (res_probe_calls.__setitem__("n", res_probe_calls["n"] + 1) or (2 << 30)),
        unload_vram=lambda req=0: (non_dit_off.append(int(req)) or 1),
    )
    assert (
        _ksr._ensure_stage_cuda_headroom(
            None,
            peer_handles=(("xfm", non_dit_peer),),
            device=cuda0,
            min_bytes=16 << 20,
            torch_mod=_mk_probe(20 << 30, 24 << 30, {"mem": 0, "empty": 0}),
            dit_ws_bytes=0,
        )
        is False
    )
    assert res_probe_calls["n"] == 0 and non_dit_off == []
    assert (
        _ksr._ensure_stage_cuda_headroom(
            None,
            peer_handles=(("xfm", non_dit_peer),),
            device=cuda0,
            min_bytes=16 << 20,
            torch_mod=_mk_probe(64 << 20, 24 << 30, {"mem": 0, "empty": 0}),
            dit_ws_bytes=0,
        )
        is True
    )
    assert res_probe_calls["n"] == 0 and non_dit_off == [_capi.QF_UINT64_MAX]


def test_r4l_r2_six_vsr_sr_families_node_budget_raw_lib_and_kandinsky_memory_unload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Covers all 6/6 VSR/SR families node-only vram_budget_mb, raw-lib fallback, and Kandinsky memory.unload_vram."""
    from quantfunc.models import pssr as _mpssr
    from quantfunc.pipelines import kandinsky_sr as _pksr

    monkeypatch.delenv("QF_VRAM_BUDGET_MB", raising=False)
    monkeypatch.setenv("QF_WDDM_SIMULATE", "0")

    # 1. Single-source effective_vram_budget_mb parity between vsr and h3_latent_upscaler.
    assert _mvsr.effective_vram_budget_mb(8192) == 8192
    assert _mvsr._effective_stage_budget_bytes(8192) == (8192 << 20)
    assert _h3up._effective_upscaler_vram_budget_mb(8192) == 8192
    assert _mvsr.effective_vram_budget_mb(True) == 0  # type: ignore[arg-type]
    monkeypatch.setenv("QF_VRAM_BUDGET_MB", "6144")
    assert _mvsr.effective_vram_budget_mb(8192) == 6144
    assert _h3up._effective_upscaler_vram_budget_mb(8192) == 6144
    monkeypatch.delenv("QF_VRAM_BUDGET_MB", raising=False)

    # 2. seedvr2 / relayvsr / flashvsr: QuantFuncVsrTransformerBase propagates vram_budget_mb to _xfm_ctx,
    #    and QuantFuncVsrRuntime.run_native_vsr_tile forwards it to execute_native_vsr_step.
    dit_f = tmp_path / "vsr_dit.safetensors"
    vae_f = tmp_path / "vsr_vae.safetensors"
    dit_f.write_bytes(b"d" * 8192)
    vae_f.write_bytes(b"v" * 4096)
    fake_lib = SimpleNamespace(qf_xfm_create=lambda *a: 0)
    monkeypatch.setattr(_mvsr, "assert_vsr_engine_version", lambda _l: None)
    monkeypatch.setattr(_mvsr, "assert_kandinsky_sr_engine_version", lambda _l: None)
    monkeypatch.setattr(_mvsr._cfg, "sync_native_auth_config", lambda *a, **kw: None)
    monkeypatch.setattr(
        _mvsr._handle.QFEngineHandle,
        "create",
        staticmethod(
            lambda *a, **kw: SimpleNamespace(
                xfm=ctypes.c_void_p(0x1111),
                device_id=0,
                capacity_bytes=int(kw.get("capacity_bytes", 0)),
                host_weight_bytes=int(kw.get("host_weight_bytes", 0)),
                resident_vram_bytes=lambda: 0,
            )
        ),
    )

    for arch_name in ("seedvr2", "relayvsr", "flashvsr"):
        class _SubVsr(_mvsr.QuantFuncVsrTransformerBase):
            arch = arch_name

        m = _SubVsr(dit_path=str(dit_f), vae_path=str(vae_f), vram_budget_mb=8192, lib=fake_lib, _auto_load_lib=False)
        assert m.vram_budget_mb == 8192
        assert m._xfm_ctx.vram_budget_mb == 8192
        seen_step_kw: dict[str, Any] = {}
        rt = _mvsr.QuantFuncVsrRuntime(transformer=m, explicit_lib=fake_lib, skip_autoload=True)
        with mock.patch.object(
            _mvsr,
            "execute_native_vsr_step",
            side_effect=lambda *a, **kw: seen_step_kw.update(kw) or "ok",
        ):
            assert rt.run_native_vsr_tile(arch=arch_name, tile_rgb=None, out_h=64, out_w=64, sigma=1.0, seed=1) == "ok"
        assert seen_step_kw["vram_budget_mb"] == 8192

    # 3. Raw-lib fallback path in execute_native_vsr_step ALSO runs ensure_stage_cuda_headroom BEFORE session_begin!
    order: list[str] = []
    cuda0 = torch.device("cuda", 0)
    raw_xfm = SimpleNamespace(
        xfm=ctypes.c_void_p(0x2222),
        device_id=0,
        capacity_bytes=5 << 30,
        vram_budget_mb=8192,
        resident_vram_bytes=lambda: 0,
    )
    raw_vae = SimpleNamespace(
        device_id=0,
        vae=ctypes.c_void_p(0x3333),
        resident_vram_bytes=lambda: 2 << 30,
        unload_vram=lambda req=0: (order.append(f"vae_unload:{int(req)}") or 1),
    )

    class _RawStepLib:
        def qf_default_step_vsr_params(self) -> _capi.QFStepVsrParams:
            return _capi.QFStepVsrParams()

        def qf_xfm_session_begin(self, _xfm: Any, _bp: Any, out_sess: Any) -> int:
            order.append("raw_session_begin")
            out_sess._obj.value = 0x5555
            return _capi.QF_OK

        def qf_xfm_step_vsr(self, _sess: Any, _sp: Any) -> int:
            order.append("raw_step_vsr")
            return _capi.QF_OK

        def qf_xfm_session_end(self, _sess: Any) -> int:
            order.append("raw_session_end")
            return _capi.QF_OK

    class _FakeCudaTensor:
        def __init__(self, t: torch.Tensor, dev: torch.device = cuda0):
            self._t = t
            self.device = dev
            self.dtype = t.dtype
            self.shape = t.shape

        def unsqueeze(self, d: int) -> Any:
            return _FakeCudaTensor(self._t.unsqueeze(d), self.device)

        def permute(self, *dims: int) -> Any:
            return _FakeCudaTensor(self._t.permute(*dims), self.device)

        def contiguous(self) -> Any:
            return _FakeCudaTensor(self._t.contiguous(), self.device)

        def float(self) -> Any:
            return _FakeCudaTensor(self._t.float(), self.device)

        def to(self, *a: Any, **kw: Any) -> Any:
            dev = kw.get("device", self.device)
            dt = kw.get("dtype", self.dtype)
            return _FakeCudaTensor(self._t.to(dtype=dt), dev)

        def __sub__(self, other: Any) -> Any:
            ot = other._t if isinstance(other, _FakeCudaTensor) else other
            return _FakeCudaTensor(self._t - ot, self.device)

        def __mul__(self, other: Any) -> Any:
            ot = other._t if isinstance(other, _FakeCudaTensor) else other
            return _FakeCudaTensor(self._t * ot, self.device)

        def __rmul__(self, other: Any) -> Any:
            return self.__mul__(other)

        def __getitem__(self, item: Any) -> Any:
            return _FakeCudaTensor(self._t[item], self.device)

        def data_ptr(self) -> int:
            return int(self._t.data_ptr())

        def numel(self) -> int:
            return int(self._t.numel())

        def element_size(self) -> int:
            return int(self._t.element_size())

    fake_cuda_torch = SimpleNamespace(
        float32=torch.float32,
        float16=torch.float16,
        bfloat16=torch.bfloat16,
        Generator=torch.Generator,
        randn=lambda shape, **kw: _FakeCudaTensor(torch.zeros(shape, dtype=torch.float32), torch.device("cpu")),
        empty_like=lambda t: _FakeCudaTensor(torch.zeros(t.shape, dtype=t.dtype), t.device),
        empty=lambda shape, **kw: _FakeCudaTensor(torch.zeros(shape, dtype=kw.get("dtype", torch.float32)), kw.get("device", cuda0)),
        cuda=SimpleNamespace(
            is_available=lambda: True,
            is_initialized=lambda: True,
            current_device=lambda: 0,
            device_count=lambda: 1,
            mem_get_info=lambda _d: (20 << 30, 24 << 30),  # physically ample; ONLY node vram_budget_mb=8192 makes it tight!
            memory_reserved=lambda _d: 0,
            empty_cache=lambda: order.append("empty_cache"),
            current_stream=lambda _d: SimpleNamespace(cuda_stream=0x99),
        ),
    )
    with (
        mock.patch.object(_mvsr, "_resolve_vsr_step_device", return_value=cuda0),
        mock.patch.object(_mvsr._loader, "resolve_native_compute_dtype", return_value=torch.float16),
        mock.patch.object(_mvsr, "_encode_seedvr2_cond_17ch", return_value=_FakeCudaTensor(torch.zeros((1, 17, 1, 8, 8), dtype=torch.float16))),
        mock.patch.object(_mvsr, "_decode_vsr_latent", side_effect=lambda *a, **kw: order.append("decode_latent")),
    ):
        _mvsr.execute_native_vsr_step(
            _RawStepLib(),
            xfm_ctx=raw_xfm,
            vae_ctx=raw_vae,
            tile_rgb=_FakeCudaTensor(torch.zeros((1, 64, 64, 3), dtype=torch.float32)),
            out_h=64,
            out_w=64,
            sigma=1.0,
            seed=7,
            arch="seedvr2",
            torch_mod=fake_cuda_torch,
        )
    assert "vae_unload:0" in order and "raw_session_begin" in order
    assert order.index("vae_unload:0") < order.index("raw_session_begin")

    # 3b. Object-handle execute_native_vsr_step respects explicit vram_budget_mb arg even when xfm_ctx lacks it!
    obj_order: list[str] = []
    obj_xfm = SimpleNamespace(
        device_id=0,
        capacity_bytes=5 << 30,
        resident_vram_bytes=lambda: 0,
        session_begin=lambda *a, **kw: obj_order.append("obj_session_begin"),
        step_vsr=lambda _sp: obj_order.append("obj_step_vsr"),
        end_session_if_open=lambda: obj_order.append("obj_session_end"),
    )
    obj_vae = SimpleNamespace(
        device_id=0,
        resident_vram_bytes=lambda: 2 << 30,
        unload_vram=lambda req=0: (obj_order.append(f"vae_unload:{int(req)}") or 1),
    )
    with (
        mock.patch.object(_mvsr, "_resolve_vsr_step_device", return_value=cuda0),
        mock.patch.object(_mvsr._loader, "resolve_native_compute_dtype", return_value=torch.float16),
        mock.patch.object(_mvsr, "_encode_seedvr2_cond_17ch", return_value=_FakeCudaTensor(torch.zeros((1, 17, 1, 8, 8), dtype=torch.float16))),
        mock.patch.object(_mvsr, "_decode_vsr_latent", side_effect=lambda *a, **kw: obj_order.append("decode_latent")),
    ):
        _mvsr.execute_native_vsr_step(
            _RawStepLib(),
            xfm_ctx=obj_xfm,
            vae_ctx=obj_vae,
            tile_rgb=_FakeCudaTensor(torch.zeros((1, 64, 64, 3), dtype=torch.float32)),
            out_h=64,
            out_w=64,
            sigma=1.0,
            seed=7,
            arch="seedvr2",
            vram_budget_mb=8192,
            torch_mod=fake_cuda_torch,
        )
    assert "vae_unload:0" in obj_order and "obj_session_begin" in obj_order
    assert obj_order.index("vae_unload:0") < obj_order.index("obj_session_begin")

    # 4. PSSR: vram_budget_mb property + host_weight_bytes aligned with capacity_bytes + node-budget coexist offload!
    pssr_f = tmp_path / "pssr_base.safetensors"
    pssr_f.write_bytes(b"p" * 12288)
    monkeypatch.setattr(_mpssr, "validate_pssr_base_header", lambda _p: None)
    monkeypatch.setattr(_mpssr, "assert_pssr_engine_version", lambda _l: None)
    monkeypatch.setattr(_mpssr, "sync_native_auth_config", lambda *a, **kw: None)
    pssr_m = _mpssr.QuantFuncPSSRTransformer3DModel.from_single_file(
        pssr_f,
        vram_budget_mb=8192,
        _lib=fake_lib,
        _auto_load_lib=False,
    )
    assert pssr_m.vram_budget_mb == 8192
    assert pssr_m._handle is not None
    assert pssr_m._handle.capacity_bytes == 12288
    assert pssr_m._handle.host_weight_bytes == 12288
    pssr_off: list[int] = []
    pssr_peer = SimpleNamespace(device_id=0, resident_vram_bytes=lambda: 2 << 30, unload_vram=lambda r=0: pssr_off.append(int(r)) or 1)
    assert (
        _mvsr.ensure_stage_cuda_headroom(
            fake_lib,
            peer_handles=(("vae", pssr_peer),),
            device=cuda0,
            min_bytes=0,
            torch_mod=fake_cuda_torch,
            dit_ctx=SimpleNamespace(resident_vram_bytes=lambda: 0),
            dit_ws_bytes=5 << 30,
            vram_budget_mb=max(0, int(getattr(pssr_m, "vram_budget_mb", 0) or 0)),
            soft_keep_backup=True,
        )
        is True
    )
    assert pssr_off == [0]

    # 5. Kandinsky ImageSR & VideoSR: node-only vram_budget_mb propagated + coexist offload,
    #    AND pipe.unload_vram() routes through memory.unload_vram (draining deferred destroys + empty_cache)!
    for k_arch, p_cls in (
        ("kandinsky_imagesr", _pksr.QuantFuncKandinskyImageSRPipeline),
        ("kandinsky_vsr", _pksr.QuantFuncKandinskyVideoSRPipeline),
    ):
        class _SubKsr(_mvsr.QuantFuncVsrTransformerBase):
            arch = k_arch

        km = _SubKsr(dit_path=str(dit_f), vae_path=str(vae_f), vram_budget_mb=8192, lib=fake_lib, _auto_load_lib=False)
        assert km.vram_budget_mb == 8192
        assert km._xfm_ctx.vram_budget_mb == 8192
        ksr_off: list[int] = []
        ksr_peer = SimpleNamespace(device_id=0, resident_vram_bytes=lambda: 2 << 30, unload_vram=lambda r=0: ksr_off.append(int(r)) or 1)
        assert (
            _ksr._ensure_stage_cuda_headroom(
                fake_lib,
                peer_handles=(("vae", ksr_peer),),
                device=cuda0,
                min_bytes=0,
                torch_mod=fake_cuda_torch,
                dit_ctx=SimpleNamespace(resident_vram_bytes=lambda: 0),
                dit_ws_bytes=5 << 30,
                vram_budget_mb=km.vram_budget_mb,
                soft_keep_backup=True,
            )
            is True
        )
        assert ksr_off == [0]

        # Pipe unload_vram routes through quantfunc.core.memory.unload_vram!
        mem_ev: list[str] = []
        fake_xfm_for_pipe = SimpleNamespace(
            arch=k_arch,
            vsr_config={},
            _auth=None,
            _lib=None,
            _lib_load_error=None,
            _auto_load_lib=False,
            _primary_device=0,
            resident_vram_bytes=lambda: 4096,
            unload_vram=lambda b=None, *, mode="offload_to_ram", device_id=None: (mem_ev.append(f"xfm:{mode}:{device_id}") or 4096),
            close=lambda: mem_ev.append("xfm:close"),
        )
        pipe = p_cls(fake_xfm_for_pipe, _auto_load_lib=False)  # type: ignore[arg-type]
        with (
            mock.patch.object(_memory, "_drain_deferred_raw_c_destroys", side_effect=lambda **kw: mem_ev.append("drain")),
            mock.patch.object(_memory, "_best_effort_empty_cuda_cache", side_effect=lambda d=None: mem_ev.append(f"empty_cache:{d}")),
        ):
            freed = pipe.unload_vram(mode="offload_to_ram")
            assert freed == 4096
            assert mem_ev == ["xfm:offload_to_ram:None", "drain", "empty_cache:None"]
            mem_ev.clear()
            freed_rel = pipe.unload_vram(mode="release_all")
            assert freed_rel == 4096
            assert mem_ev == ["xfm:release_all:None", "drain", "empty_cache:None"]


def test_r4l_r2_scail2_unload_vram_signature_scope_validation_and_cpu_cache() -> None:
    """Covers SCAIL-2 unload_vram signature parity, targeted/list release_all, device_id scope, validation, close, and CPU cache."""
    import quantfunc
    from quantfunc.pipelines.base_pipeline import BaseQuantFuncPipeline
    from quantfunc.pipelines.scail2 import ClipVisionFeatureCache, QuantFuncScail2Pipeline

    # 1. Signature 100% matches BaseQuantFuncPipeline.unload_vram.
    assert inspect.signature(QuantFuncScail2Pipeline.unload_vram) == inspect.signature(BaseQuantFuncPipeline.unload_vram)

    class _StubXfm:
        def __init__(self) -> None:
            self.calls: list[tuple[str, Any]] = []

        def resident_vram_bytes(self) -> int:
            return 1024

        def unload_vram(self, bytes_requested: int | None = None, *, mode: str = "offload_to_ram", device_id: int | None = None) -> int:
            self.calls.append(("unload", (bytes_requested, mode, device_id)))
            return 1024

        def close(self) -> None:
            self.calls.append(("close", None))

    def _mk_pipe() -> tuple[QuantFuncScail2Pipeline, _StubXfm]:
        xfm = _StubXfm()
        cache = ClipVisionFeatureCache()
        pipe = QuantFuncScail2Pipeline(transformer=xfm, clip_vision_cache=cache)  # type: ignore[arg-type]
        pipe.clip_vision_cache.put("k1", torch.ones((1, 4, 8), dtype=torch.float32))
        assert pipe.clip_vision_cache.entry_count == 1
        return pipe, xfm

    # 2. Default unload_vram() (offload_to_ram) preserves CPU clip_vision_cache!
    p1, _ = _mk_pipe()
    p1.unload_vram()
    assert p1.clip_vision_cache.entry_count == 1

    # 3. pipe.unload_vram(mode="release_all") clears clip_vision_cache!
    p1.unload_vram(mode="release_all")
    assert p1.clip_vision_cache.entry_count == 0

    # 4. quantfunc.unload_vram(pipe, mode="release_all") & list target both clear clip_vision_cache!
    p2, _ = _mk_pipe()
    quantfunc.unload_vram(p2, mode="release_all")
    assert p2.clip_vision_cache.entry_count == 0

    p3, _ = _mk_pipe()
    quantfunc.unload_vram([p3], mode="release_all")
    assert p3.clip_vision_cache.entry_count == 0

    # 5. device_id=0 preserves CPU-only clip_vision_cache across both direct and global release_all!
    p4, _ = _mk_pipe()
    p4.unload_vram(mode="release_all", device_id=0)
    assert p4.clip_vision_cache.entry_count == 1
    quantfunc.unload_vram(None, mode="release_all", device_id=0)
    assert p4.clip_vision_cache.entry_count == 1

    # 6. Invalid bytes_requested=-1 raises ValueError BEFORE clearing clip_vision_cache!
    with pytest.raises(ValueError, match="uint64"):
        p4.unload_vram(-1, mode="release_all")
    assert p4.clip_vision_cache.entry_count == 1

    # 7. close() clears clip_vision_cache; base _unload_vram_inner error STILL clears clip_vision_cache in finally!
    p4.close()
    assert p4.clip_vision_cache.entry_count == 0

    p_err, xfm_err = _mk_pipe()
    xfm_err.unload_vram = lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom"))  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="boom"):
        p_err.unload_vram(mode="release_all")
    assert p_err.clip_vision_cache.entry_count == 0

    # 8. Non-CPU tensor put into ClipVisionFeatureCache migrates to CPU (detached & contiguous).
    to_devs: list[Any] = []
    cache_gpu = ClipVisionFeatureCache()

    class _FakeGpuTensor(torch.Tensor):
        def to(self, *args: Any, **kwargs: Any) -> torch.Tensor:
            to_devs.append(kwargs.get("device", args[0] if args else None))
            return super().to(*args, **kwargs).as_subclass(torch.Tensor)

    gpu_like = torch.ones((1, 2, 4), dtype=torch.float32).as_subclass(_FakeGpuTensor)
    stored = cache_gpu.put("gpu_key", gpu_like)
    assert "cpu" in to_devs or torch.device("cpu") in to_devs
    assert stored.device.type == "cpu"
    got = cache_gpu.get("gpu_key")
    assert got is not None and got.device.type == "cpu"


def test_r4l_r2_cache_cleaner_dispatch_and_convrot_zero_gpu_bytes() -> None:
    """Covers _invoke_cache_cleaner signature edge cases and checkpoint_convert 0-GPU-byte cleaner."""
    from quantfunc.core import checkpoint_convert as _cc

    sentinel = object()
    seen: list[tuple[str, Any]] = []

    def _f_default_varpos(mode: str, dev: int | None, cache: Any = sentinel, *args: Any) -> int:
        seen.append(("default_varpos", (cache is sentinel, args)))
        return 0

    def _f_varpos_kwonly(mode: str, dev: int | None, *args: Any, bytes_requested: int = 0) -> int:
        seen.append(("varpos_kwonly", (args, bytes_requested)))
        return 0

    def _f_posonly_bytes(mode: str, dev: int | None, bytes_requested: int, /) -> int:
        seen.append(("posonly", bytes_requested))
        return 0

    def _f_later_kw(mode: str, dev: int | None, flag: bool = False, bytes_requested: int = 0) -> int:
        seen.append(("later_kw", (flag, bytes_requested)))
        return 0

    def _f_pure_varpos(mode: str, dev: int | None, *args: Any) -> int:
        seen.append(("pure_varpos", args))
        return 0

    for fn in (_f_default_varpos, _f_varpos_kwonly, _f_posonly_bytes, _f_later_kw, _f_pure_varpos):
        _memory._invoke_cache_cleaner(fn, mode="release_all", device_id=None, bytes_requested=99)

    assert seen == [
        ("default_varpos", (True, ())),
        ("varpos_kwonly", ((), 99)),
        ("posonly", 99),
        ("later_kw", (False, 99)),
        ("pure_varpos", (99,)),
    ]

    # ConvRot cleaner clears _ROT_CACHE and reports 0 GPU bytes (never evicted entry count!).
    _cc._ensure_rot_cache_cleaner_registered()
    _cc.clear_rot_cache()
    with _cc._ROT_CACHE_LOCK:
        _cc._ROT_CACHE[("rot", "cpu", 16)] = torch.eye(4)
        _cc._ROT_CACHE[("rot", "cuda:0", 16)] = torch.eye(4)
    assert _cc._clean_rot_cache_vram("offload_to_ram", None) == 0
    with _cc._ROT_CACHE_LOCK:
        # offload_to_ram with device_id=None clears cuda_only, retaining cpu entry!
        assert ("rot", "cuda:0", 16) not in _cc._ROT_CACHE
        assert ("rot", "cpu", 16) in _cc._ROT_CACHE
    # Run via global registry on release_all -> clears remaining CPU entry and still returns 0!
    cleaner_fn = _memory._GLOBAL_VRAM_CACHE_CLEANERS["checkpoint_convert"]
    assert _memory._invoke_cache_cleaner(cleaner_fn, mode="release_all", device_id=None, bytes_requested=0) == 0
    with _cc._ROT_CACHE_LOCK:
        assert len(_cc._ROT_CACHE) == 0


def test_r4l_r2_h3_stage2_vram_need_real_api_cold_fallback_and_interp_skip(tmp_path: Path) -> None:
    """Covers MiniMax-H3 _estimate_stage2_vram_need_bytes real vram_need_bytes + cold fallback + interp skip."""
    seen_shapes: list[tuple[int, ...]] = []

    # 1. Real vram_need_bytes(stage2_latent_shape) + capacity_bytes=0 cold fallbacks:
    #    (a) host_weight_bytes fallback
    ctx_hw = SimpleNamespace(
        capacity_bytes=0,
        host_weight_bytes=12 << 30,
        resident_vram_bytes=lambda: 10 << 30,
        vram_need_bytes=lambda shp: (seen_shapes.append(tuple(shp)) or (22 << 30)),
    )
    pipe_hw = SimpleNamespace(transformer=SimpleNamespace(_handle=ctx_hw))
    need_hw = _p_h3._estimate_stage2_vram_need_bytes(pipe_hw, stage2_latent_shape=(1, 24, 31, 68, 120))
    assert seen_shapes == [(1, 24, 31, 68, 120)]
    assert need_hw == (2 << 30) + (22 << 30)

    #    (b) xfm.estimate_vram() -> ColdNeed fallback when both capacity_bytes & host_weight_bytes are 0
    seen_shapes.clear()
    ctx_cold = SimpleNamespace(
        capacity_bytes=0,
        host_weight_bytes=0,
        resident_vram_bytes=lambda: 0,
        vram_need_bytes=lambda shp: (seen_shapes.append(tuple(shp)) or (18 << 30)),
    )
    xfm_cold = SimpleNamespace(
        _handle=ctx_cold,
        estimate_vram=lambda: _capi.ColdNeed(bytes=14 << 30),
    )
    need_cold = _p_h3._estimate_stage2_vram_need_bytes(SimpleNamespace(transformer=xfm_cold), stage2_latent_shape=(1, 24, 16, 48, 84))
    assert seen_shapes == [(1, 24, 16, 48, 84)]
    assert need_cold == (14 << 30) + (18 << 30)

    #    (c) _weights_path file-size fallback when estimate_vram() returns ColdNeed(None); zero 16 GiB hardcoded floor!
    wf = tmp_path / "h3_dit.safetensors"
    wf.write_bytes(b"w" * 4096)
    ctx_wf = SimpleNamespace(
        capacity_bytes=0,
        host_weight_bytes=0,
        resident_vram_bytes=lambda: 0,
        vram_need_bytes=lambda _shp: 1 << 30,
    )
    xfm_wf = SimpleNamespace(_handle=ctx_wf, _weights_path=str(wf), estimate_vram=lambda: _capi.ColdNeed(None))
    need_wf = _p_h3._estimate_stage2_vram_need_bytes(SimpleNamespace(transformer=xfm_wf), stage2_latent_shape=(1, 24, 4, 8, 8))
    assert need_wf == 4096 + (1 << 30)

    #    (d) All cold sources unavailable -> returns None (conservative fallback)
    ctx_unk = SimpleNamespace(capacity_bytes=0, host_weight_bytes=0, resident_vram_bytes=lambda: 0)
    assert _p_h3._estimate_stage2_vram_need_bytes(SimpleNamespace(transformer=SimpleNamespace(_handle=ctx_unk)), stage2_latent_shape=(1, 24, 4, 8, 8)) is None

    # 2. End-to-end make_minimax_h3_two_stage_stages:
    #    - upscaler="neural": Stage 1 adapter passes Stage 2 target latent shape to vram_need_bytes!
    #    - upscaler="interp": skips _estimate_stage2_vram_need_bytes / vram_need_bytes completely!
    for up_mode, expect_called in (("neural", True), ("interp", False)):
        e2e_shapes: list[tuple[int, ...]] = []
        e2e_ctx = SimpleNamespace(
            capacity_bytes=0,
            host_weight_bytes=10 << 30,
            resident_vram_bytes=lambda: 10 << 30,
            vram_need_bytes=lambda shp: (e2e_shapes.append(tuple(shp)) or (20 << 30)),
        )

        class _StubPipe:
            def __init__(self) -> None:
                self.transformer = SimpleNamespace(_handle=e2e_ctx, sol_config=None)

            def __call__(self, **_kw: Any) -> dict[str, Any]:
                return {"latents": torch.zeros((1, 24, 7, 24, 42))}

        stages = _p_h3.make_minimax_h3_two_stage_stages(
            width=672,
            height=384,
            scale_by=2.0,
            num_frames=22,
            total_steps=4,
            split_step=2,
            upscaler=up_mode,
        )
        pipe_e2e = _StubPipe()
        assert stages[0].stage_call_adapter is not None
        stages[0].stage_call_adapter(pipe_e2e, stages[0], None, {})
        if expect_called:
            # stage2_height = align(384*2=768, 32)=768 -> 768//16=48; stage2_width = align(672*2=1344, 32)=1344 -> 1344//16=84
            assert e2e_shapes == [(1, 24, 7, 48, 84)]
            getter = getattr(stages[1].upscaler, "_next_stage_vram_need_getter", None)
            assert callable(getter) and getter() == (20 << 30)
        else:
            assert e2e_shapes == []


def test_r4l_r2_checkpoint_post_read_unlink_symlink_and_hardlink_toctou(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Covers checkpoint.py non-raising post-read unlink, symlink swap, same-path os.replace swap, and hardlink swap (POSIX + Windows-safe)."""
    hdr = json.dumps({"w": {"dtype": "F16", "shape": [2], "data_offsets": [0, 4]}}).encode("utf-8")
    raw_bytes = len(hdr).to_bytes(8, "little") + hdr + b"\x00\x00\x00\x00"
    hdr_b = json.dumps({"w_new": {"dtype": "F16", "shape": [4], "data_offsets": [0, 8]}}).encode("utf-8")
    raw_bytes_b = len(hdr_b).to_bytes(8, "little") + hdr_b + (b"\x01" * 8)
    orig_read_hdr = _ckpt._read_header_from_fh

    # 1. Cross-platform (Windows + POSIX safe, no unlink of open handle):
    #    (a) post-read stat_identity_key returns None (simulating unlink or symlink swap on Windows/POSIX) -> succeeds & does NOT cache!
    f_xp = tmp_path / "xp_race.safetensors"
    f_xp.write_bytes(raw_bytes)
    _ckpt.clear_safetensors_header_cache()
    with mock.patch.object(_ckpt, "stat_identity_key", return_value=None):
        with _ckpt.open_safetensors_header_with_slices(f_xp) as (parsed, _, _):
            assert "w" in parsed
    assert len(_ckpt._ST_HEADER_CACHE) == 0

    #    (b) Same canonical path, changed file identity (st_ino/st_size/st_mtime_ns changed) -> succeeds & does NOT cache!
    real_key = _ckpt.stat_identity_key(f_xp)
    assert real_key is not None
    swapped_id_key = (real_key[0], real_key[1], real_key[2] + 999, real_key[3] + 16, real_key[4] + 1)
    _ckpt.clear_safetensors_header_cache()
    with mock.patch.object(_ckpt, "stat_identity_key", return_value=swapped_id_key):
        with _ckpt.open_safetensors_header_with_slices(f_xp) as (parsed, _, _):
            assert "w" in parsed
    assert len(_ckpt._ST_HEADER_CACHE) == 0

    #    (c) Mutation arm M-R3.ckpt_post_id: removing `and post_path_key[1:] == fst_post_s4` turns RED (caches stale header)!
    src_open = textwrap.dedent(inspect.getsource(_ckpt.open_safetensors_header_with_slices))
    mut_open = src_open.replace("and post_path_key[1:] == fst_post_s4", "and True", 1)
    assert mut_open != src_open
    ns_open: dict[str, Any] = {}
    exec(mut_open, _ckpt.__dict__, ns_open)
    _ckpt.clear_safetensors_header_cache()
    with mock.patch.object(_ckpt, "stat_identity_key", return_value=swapped_id_key):
        with ns_open["open_safetensors_header_with_slices"](f_xp) as (parsed_m, _, _):
            assert "w" in parsed_m
    with pytest.raises(AssertionError):
        assert len(_ckpt._ST_HEADER_CACHE) == 0
    _ckpt.clear_safetensors_header_cache()

    # 2. Real POSIX filesystem races (skipped on Windows where open regular files cannot be unlinked/replaced in-place):
    if os.name != "nt":
        # 2a. File unlinked after open (during header read) -> succeeds WITHOUT raising and does NOT cache!
        f_unlink = tmp_path / "unlink_race.safetensors"
        f_unlink.write_bytes(raw_bytes)

        def _unlink_during_read(fh: Any, file_size: int, p: str, *, max_header_bytes: int) -> Any:
            out = orig_read_hdr(fh, file_size, p, max_header_bytes=max_header_bytes)
            if os.path.lexists(p):
                os.unlink(p)
            return out

        _ckpt.clear_safetensors_header_cache()
        with mock.patch.object(_ckpt, "_read_header_from_fh", side_effect=_unlink_during_read):
            with _ckpt.open_safetensors_header_with_slices(f_unlink) as (parsed, _, _):
                assert "w" in parsed
        assert len(_ckpt._ST_HEADER_CACHE) == 0

        # 2b. Path replaced with symlink during header read (follow_symlinks=False) -> succeeds & does NOT cache!
        f_sym_race = tmp_path / "sym_race.safetensors"
        f_other = tmp_path / "other.safetensors"
        f_sym_race.write_bytes(raw_bytes)
        f_other.write_bytes(raw_bytes)

        def _swap_to_symlink(fh: Any, file_size: int, p: str, *, max_header_bytes: int) -> Any:
            out = orig_read_hdr(fh, file_size, p, max_header_bytes=max_header_bytes)
            os.unlink(p)
            os.symlink(f_other, p)
            return out

        _ckpt.clear_safetensors_header_cache()
        with mock.patch.object(_ckpt, "_read_header_from_fh", side_effect=_swap_to_symlink):
            with _ckpt.open_safetensors_header_with_slices(f_sym_race, follow_symlinks=False) as (parsed, _, _):
                assert "w" in parsed
        assert len(_ckpt._ST_HEADER_CACHE) == 0

        # 2c. Same canonical path atomic os.replace swap (file a -> file b during read):
        #     old header "w" MUST NOT be cached, and subsequent read returns new header "w_new"!
        f_rep_a = tmp_path / "replace_same_path.safetensors"
        f_rep_b = tmp_path / "replace_new_src.safetensors"
        f_rep_a.write_bytes(raw_bytes)
        f_rep_b.write_bytes(raw_bytes_b)

        def _replace_same_path_during_read(fh: Any, file_size: int, p: str, *, max_header_bytes: int) -> Any:
            out = orig_read_hdr(fh, file_size, p, max_header_bytes=max_header_bytes)
            if f_rep_b.exists():
                os.replace(f_rep_b, p)
            return out

        _ckpt.clear_safetensors_header_cache()
        with mock.patch.object(_ckpt, "_read_header_from_fh", side_effect=_replace_same_path_during_read):
            with _ckpt.open_safetensors_header_with_slices(f_rep_a) as (parsed_old, _, _):
                assert "w" in parsed_old and "w_new" not in parsed_old
        assert len(_ckpt._ST_HEADER_CACHE) == 0
        with _ckpt.open_safetensors_header_with_slices(f_rep_a) as (parsed_new, _, _):
            assert "w_new" in parsed_new and "w" not in parsed_new
        assert len(_ckpt._ST_HEADER_CACHE) == 1

        # Verify mutation M-R3.ckpt_post_id on real os.replace also fails (caches stale "w" under new file's stat key -> 2nd read returns stale "w"!).
        f_rep_a2 = tmp_path / "replace_same_path_mut.safetensors"
        f_rep_b2 = tmp_path / "replace_new_src_mut.safetensors"
        f_rep_a2.write_bytes(raw_bytes)
        f_rep_b2.write_bytes(raw_bytes_b)

        def _replace_same_path_mut(fh: Any, file_size: int, p: str, *, max_header_bytes: int) -> Any:
            out = orig_read_hdr(fh, file_size, p, max_header_bytes=max_header_bytes)
            if f_rep_b2.exists():
                os.replace(f_rep_b2, p)
            return out

        _ckpt.clear_safetensors_header_cache()
        with mock.patch.object(_ckpt, "_read_header_from_fh", side_effect=_replace_same_path_mut):
            with ns_open["open_safetensors_header_with_slices"](f_rep_a2) as (parsed_old2, _, _):
                assert "w" in parsed_old2
        assert len(_ckpt._ST_HEADER_CACHE) == 1
        with _ckpt.open_safetensors_header_with_slices(f_rep_a2) as (parsed_poisoned, _, _):
            with pytest.raises(AssertionError):
                assert "w_new" in parsed_poisoned
        _ckpt.clear_safetensors_header_cache()

        # 2d. Same-inode hardlink canonical-path swap (pre_key[0] != post_path_key[0], identical stat4) -> does NOT cache!
        f_hl_a = tmp_path / "hl_a.safetensors"
        f_hl_b = tmp_path / "hl_b.safetensors"
        f_hl_link = tmp_path / "hl_link.safetensors"
        f_hl_a.write_bytes(raw_bytes)
        os.link(f_hl_a, f_hl_b)
        os.symlink(f_hl_a, f_hl_link)

        def _swap_symlink_to_hardlink(fh: Any, file_size: int, p: str, *, max_header_bytes: int) -> Any:
            out = orig_read_hdr(fh, file_size, p, max_header_bytes=max_header_bytes)
            os.unlink(p)
            os.symlink(f_hl_b, p)
            return out

        _ckpt.clear_safetensors_header_cache()
        with mock.patch.object(_ckpt, "_read_header_from_fh", side_effect=_swap_symlink_to_hardlink):
            with _ckpt.open_safetensors_header_with_slices(f_hl_link, follow_symlinks=True) as (parsed, _, _):
                assert "w" in parsed
        assert len(_ckpt._ST_HEADER_CACHE) == 0


def test_r4l_r2_h3_upscaler_lru_borrowed_no_premature_retire_and_end_native_call_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Covers h3_latent_upscaler LRU eviction while borrow_count > 0 and NativeUpscalerHandle._end_native_call_locked."""
    from quantfunc.native._handle import vsr_upscaler_handle as _vuh

    # 1. LRU eviction while entry 0 has borrow_count > 0:
    #    must NOT prematurely set _retire_when_idle=True, allowing post-run resident_vram_bytes/unload_vram(0),
    #    and destroys handle cleanly once borrow_count reaches 0!
    _h3up.clear_h3_upscaler_cache()
    monkeypatch.delenv("QF_VRAM_BUDGET_MB", raising=False)
    monkeypatch.setenv("QF_UPSCALER_KEEP_RESIDENT", "0")
    video = torch.zeros((1, len(_h3up.H3_LATENTS_MEAN), 2, 4, 4), dtype=torch.float32)
    _patch_upscaler_cuda_env(monkeypatch, free_gib=60, total_gib=96)
    lib = _FakePoolableLib()

    ckpts = [tmp_path / f"lru_{i}.safetensors" for i in range(3)]
    for p in ckpts:
        p.write_bytes(b"\x00" * 32)

    t0_entered = threading.Event()
    t0_release = threading.Event()
    created: list[_FakePoolableUpscalerHandle] = []
    retire_state_during_run: list[bool] = []

    class _TrackingUpscalerHandle(_FakePoolableUpscalerHandle):
        def __init__(self, l: Any, idx: int, **kw: Any) -> None:
            super().__init__(l, **kw)
            self._idx = idx

        def run(self, params: Any) -> None:
            if self._idx == 0:
                t0_entered.set()
                assert t0_release.wait(timeout=5.0)
                retire_state_during_run.append(bool(self._retire_when_idle))
            super().run(params)

        def resident_vram_bytes(self) -> int:
            if self._retire_when_idle:
                return 0
            return super().resident_vram_bytes()

        def unload_vram(self, req: int = 0) -> int:
            if self._retire_when_idle:
                return 0
            return super().unload_vram(req)

    def _create_track(l, *, weights_path, device_id=0, config_json=None, _pool_managed=False):
        h = _TrackingUpscalerHandle(l, len(created), device_id=device_id, _pool_managed=_pool_managed)
        created.append(h)
        return h

    with (
        mock.patch("quantfunc.native.handle.NativeUpscalerHandle.create", side_effect=_create_track),
        mock.patch("quantfunc.native.loader.has_native_upscaler_api", return_value=True),
        mock.patch("quantfunc.native.loader.resolve_effective_engine_version", return_value=(0, 0, 31)),
        mock.patch("quantfunc.models.upscalers.h3_latent_upscaler.sync_native_auth_config", return_value=AuthConfig(api_key="k_lru")),
    ):
        u0 = _h3up.QuantFuncH3LatentUpscalerModel(model_path=ckpts[0], backend="native", device="cuda:0", _lib=lib)
        u1 = _h3up.QuantFuncH3LatentUpscalerModel(model_path=ckpts[1], backend="native", device="cuda:0", _lib=lib)
        u2 = _h3up.QuantFuncH3LatentUpscalerModel(model_path=ckpts[2], backend="native", device="cuda:0", _lib=lib)

        errs: list[BaseException] = []

        def _run_u0() -> None:
            try:
                u0.upscale_tensor(video, target_height=128, target_width=128, _next_stage_vram_need_bytes=16 << 30)
            except BaseException as exc:  # noqa: BLE001
                errs.append(exc)

        th0 = threading.Thread(target=_run_u0)
        th0.start()
        assert t0_entered.wait(timeout=5.0)
        # Fill cache past _MAX_NATIVE_UPSCALER_CACHE_ENTRIES (2) so u0's entry is LRU-evicted while borrowed!
        u1.upscale_tensor(video, target_height=128, target_width=128, _next_stage_vram_need_bytes=16 << 30)
        u2.upscale_tensor(video, target_height=128, target_width=128, _next_stage_vram_need_bytes=16 << 30)
        assert created[0]._retire_when_idle is False
        assert created[0].destroy_count == 0
        t0_release.set()
        th0.join(timeout=5.0)
        assert errs == []
        assert retire_state_during_run == [False]
        assert created[0].unload_reqs == [0]  # post-run unload_vram(0) ran cleanly!
        assert created[0].destroy_count == 1  # destroyed cleanly after borrow_count hit 0!
    _h3up.clear_h3_upscaler_cache()

    # 2. Real NativeUpscalerHandle._end_native_call_locked borrow_count == 0 guard:
    destroyed_ptrs: list[int] = []
    fake_raw_lib = SimpleNamespace(
        qf_upscaler_destroy=lambda ptr: destroyed_ptrs.append(int(ptr.value if isinstance(ptr, ctypes.c_void_p) else ptr)) or 0
    )
    enqueued_ptrs: list[Any] = []
    with mock.patch.object(_vuh._w, "register_live_handle", lambda _h: None):
        h_borrowed = _handle.NativeUpscalerHandle(fake_raw_lib, ctypes.c_void_p(0x7001), device_id=0, _pool_managed=True)
        h_idle = _handle.NativeUpscalerHandle(fake_raw_lib, ctypes.c_void_p(0x7002), device_id=0, _pool_managed=True)

    assert h_borrowed.acquire_borrow() is True
    with h_borrowed._destroy_lock:
        h_borrowed._begin_native_call_locked()
        h_borrowed._retire_when_idle = True
        with mock.patch.object(_vuh._w, "_enqueue_deferred_raw_c_destroy", side_effect=lambda *a: enqueued_ptrs.append(a)):
            # Active call ends while _borrow_count == 1 -> MUST NOT enqueue retirement!
            assert h_borrowed._end_native_call_locked() is False
    assert enqueued_ptrs == []
    assert h_borrowed.upscaler is not None
    # Releasing last borrow drops _borrow_count to 0 and destroys handle cleanly.
    h_borrowed.release_borrow()
    assert h_borrowed.upscaler is None
    assert destroyed_ptrs == [0x7001]

    # Contrast: when _borrow_count == 0 and _retire_when_idle == True, _end_native_call_locked enqueues retirement!
    with h_idle._destroy_lock:
        h_idle._begin_native_call_locked()
        h_idle._retire_when_idle = True
        with mock.patch.object(_vuh._w, "_enqueue_deferred_raw_c_destroy", side_effect=lambda *a: enqueued_ptrs.append(a)):
            assert h_idle._end_native_call_locked() is True
    assert len(enqueued_ptrs) == 1
    assert h_idle.upscaler is None


def test_r4l_r3_multigpu_bare_cuda_unknown_current_device_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R3 vuln #1: bare 'cuda' with unresolvable current_device() fails closed on multi-GPU / unknown count."""
    bare_cuda = torch.device("cuda")
    p0 = SimpleNamespace(device_id=0)
    p1 = SimpleNamespace(device_id=1)
    p_none = SimpleNamespace(device_id=None)

    def _raise_cur() -> int:
        raise RuntimeError("cuda_current_device_failed")

    # Ensure sys.modules["torch"].cuda.current_device also fails to isolate fallback.
    monkeypatch.setattr(torch.cuda, "current_device", _raise_cur)

    t_mgpu_err = SimpleNamespace(cuda=SimpleNamespace(current_device=_raise_cur, device_count=lambda: 2))
    t_zero_err = SimpleNamespace(cuda=SimpleNamespace(current_device=_raise_cur, device_count=lambda: 0))
    t_cnt_err = SimpleNamespace(
        cuda=SimpleNamespace(
            current_device=_raise_cur,
            device_count=lambda: (_ for _ in ()).throw(RuntimeError("cnt_err")),
        )
    )
    t_bad_ret = SimpleNamespace(
        cuda=SimpleNamespace(
            current_device=lambda: -1,
            device_count=lambda: -1,
        )
    )
    t_sgpu_err = SimpleNamespace(cuda=SimpleNamespace(current_device=_raise_cur, device_count=lambda: 1))

    # Multi-GPU / unknown count / count error / invalid return -> ALL peers (0, 1, None) MUST fail closed (False)!
    for tm in (t_mgpu_err, t_zero_err, t_cnt_err, t_bad_ret):
        assert _mvsr._is_peer_same_cuda_device(p0, bare_cuda, tm) is False
        assert _mvsr._is_peer_same_cuda_device(p1, bare_cuda, tm) is False
        assert _mvsr._is_peer_same_cuda_device(p_none, bare_cuda, tm) is False

    # Verified single-GPU (dev_count == 1): ONLY peer_dev == 0 or unknown peer_dev returns True; peer_dev == 1 returns False!
    assert _mvsr._is_peer_same_cuda_device(p0, bare_cuda, t_sgpu_err) is True
    assert _mvsr._is_peer_same_cuda_device(p1, bare_cuda, t_sgpu_err) is False
    assert _mvsr._is_peer_same_cuda_device(p_none, bare_cuda, t_sgpu_err) is True

    # End-to-end on BOTH coexist headroom AND Kandinsky _force_reclaim_stage_cuda on 2-GPU host:
    # - current_device() == 0 -> unloads ONLY dev 0
    # - current_device() == 1 -> unloads ONLY dev 1
    # - current_device() raises -> unloads NEITHER (0 calls)!
    for cur_spec, expect_dev in ((0, [0]), (1, [1]), ("err", [])):
        unloaded_coexist: list[tuple[int, int]] = []
        unloaded_force: list[tuple[int, int]] = []
        vae_c0 = SimpleNamespace(device_id=0, resident_vram_bytes=lambda: 2 << 30, unload_vram=lambda r=0: unloaded_coexist.append((0, int(r))) or 1)
        vae_c1 = SimpleNamespace(device_id=1, resident_vram_bytes=lambda: 2 << 30, unload_vram=lambda r=0: unloaded_coexist.append((1, int(r))) or 1)
        vae_f0 = SimpleNamespace(device_id=0, unload_vram=lambda r=0: unloaded_force.append((0, int(r))) or 1)
        vae_f1 = SimpleNamespace(device_id=1, unload_vram=lambda r=0: unloaded_force.append((1, int(r))) or 1)
        cur_fn = _raise_cur if cur_spec == "err" else (lambda v=cur_spec: v)
        tm_e2e = SimpleNamespace(
            cuda=SimpleNamespace(
                current_device=cur_fn,
                device_count=lambda: 2,
                mem_get_info=lambda _d: (2 << 30, 24 << 30),
                memory_reserved=lambda _d: 0,
                empty_cache=lambda: None,
                is_initialized=lambda: True,
            )
        )
        ok_c = _mvsr.ensure_stage_cuda_headroom(
            None,
            peer_handles=(("vae", vae_c0), ("vae", vae_c1)),
            device=bare_cuda,
            min_bytes=0,
            torch_mod=tm_e2e,
            dit_ctx=SimpleNamespace(resident_vram_bytes=lambda: 0),
            dit_ws_bytes=5 << 30,
            soft_keep_backup=True,
        )
        assert ok_c is bool(expect_dev)
        assert [d for d, _ in unloaded_coexist] == expect_dev
        assert all(req == 0 for _, req in unloaded_coexist)

        ok_f = _ksr._force_reclaim_stage_cuda(
            None,
            peer_handles=(("vae", vae_f0), ("vae", vae_f1)),
            device=bare_cuda,
            torch_mod=tm_e2e,
        )
        assert ok_f is bool(expect_dev)
        assert [d for d, _ in unloaded_force] == expect_dev
        assert all(req == _capi.QF_UINT64_MAX for _, req in unloaded_force)

    # Mutation arm M-R3.bare_cuda: reverting bare-cuda unknown-current-device fail-closed returns True on 2-GPU (RED)!
    src_sd = textwrap.dedent(inspect.getsource(_mvsr._is_peer_same_cuda_device))
    mut_sd = src_sd.replace("if _cuda_device_count_best_effort(torch_mod) == 1:\n            return peer_dev == 0\n        return False", "return True", 1)
    assert mut_sd != src_sd
    ns_sd: dict[str, Any] = {}
    exec(mut_sd, _mvsr.__dict__, ns_sd)
    with pytest.raises(AssertionError):
        assert ns_sd["_is_peer_same_cuda_device"](p0, bare_cuda, t_mgpu_err) is False


def test_r4l_r3_pssr_real_pipeline_headroom_wiring_getsize_oserror_and_mro(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R3 correctness #1 + simplicity #1/#2: real QuantFuncPSSRPipeline wiring, getsize OSError fallback, and unload_vram MRO."""
    from quantfunc.models import pssr as _mpssr
    from quantfunc.pipelines import kandinsky_sr as _pksr
    from quantfunc.pipelines import pssr as _ppssr
    from quantfunc.pipelines.base_pipeline import BaseQuantFuncPipeline
    from quantfunc.pipelines.scail2 import QuantFuncScail2Pipeline

    monkeypatch.delenv("QF_VRAM_BUDGET_MB", raising=False)
    monkeypatch.setenv("QF_WDDM_SIMULATE", "0")

    # 1. Redundant pass-through unload_vram overrides removed: direct inheritance preserves exact MRO & signature.
    assert QuantFuncScail2Pipeline.unload_vram is BaseQuantFuncPipeline.unload_vram
    assert _pksr.QuantFuncKandinskyImageSRPipeline.unload_vram is BaseQuantFuncPipeline.unload_vram
    assert _pksr.QuantFuncKandinskyVideoSRPipeline.unload_vram is BaseQuantFuncPipeline.unload_vram

    class _FakePssrLib:
        def __init__(self) -> None:
            self.events: list[str] = []

        def qf_default_create_params(self) -> _capi.QFXfmCreateParams:
            p = _capi.QFXfmCreateParams()
            p.struct_size = ctypes.sizeof(_capi.QFXfmCreateParams)
            return p

        def qf_xfm_create(self, _p: Any, out_h: Any) -> int:
            out_h._obj.value = 0x5510
            return _capi.QF_OK

        def qf_xfm_destroy(self, _h: Any) -> int:
            return _capi.QF_OK

        def qf_xfm_resident_vram_bytes(self, _h: Any, out_b: Any) -> int:
            out_b._obj.value = 0
            return _capi.QF_OK

        def qf_xfm_session_begin(self, _h: Any, _bp: Any, out_s: Any) -> int:
            self.events.append("qf_xfm_session_begin")
            out_s._obj.value = 0x5520
            return _capi.QF_OK

        def qf_xfm_step(self, _s: Any, _sp: Any) -> int:
            self.events.append("qf_xfm_step")
            return _capi.QF_OK

        def qf_xfm_session_end(self, _s: Any) -> int:
            self.events.append("qf_xfm_session_end")
            return _capi.QF_OK

        def qf_last_error(self) -> bytes:
            return b""

    pssr_f = tmp_path / "pssr_base_wire.safetensors"
    pssr_f.write_bytes(b"p" * 8192)
    vae_f = tmp_path / "wan21_vae.safetensors"
    vae_f.write_bytes(b"v" * 2048)

    fake_lib = _FakePssrLib()
    monkeypatch.setattr(_mpssr, "validate_pssr_base_header", lambda _p: None)
    monkeypatch.setattr(_mpssr, "assert_pssr_engine_version", lambda _l: None)
    monkeypatch.setattr(_mpssr, "sync_native_auth_config", lambda *a, **kw: None)

    # 2. os.path.getsize OSError fallback -> does NOT raise, sets capacity_bytes == 0 & host_weight_bytes == 0!
    orig_getsize = os.path.getsize

    def _fail_pssr_getsize(p: Any) -> int:
        if os.fspath(p) == str(pssr_f):
            raise OSError("simulated_stat_failure")
        return orig_getsize(p)

    with mock.patch("os.path.getsize", side_effect=_fail_pssr_getsize):
        pssr_oserr = _mpssr.QuantFuncPSSRTransformer3DModel.from_single_file(
            pssr_f,
            vram_budget_mb=8192,
            _lib=fake_lib,
            _auto_load_lib=False,
        )
    assert pssr_oserr._handle is not None
    assert pssr_oserr._handle.capacity_bytes == 0
    assert pssr_oserr._handle.host_weight_bytes == 0
    pssr_oserr.close()

    # 3. Real QuantFuncPSSRPipeline.__call__ wiring executes pssr.py:585-599:
    #    same-device vae_h unloaded with keep-backup (0) strictly BEFORE transformer forward;
    #    cross-device vae_h (device_id=1) untouched!
    orig_ensure = _mvsr.ensure_stage_cuda_headroom
    for vae_dev_id, expect_unload in ((0, True), (1, False)):
        pssr_m = _mpssr.QuantFuncPSSRTransformer3DModel.from_single_file(
            pssr_f,
            vram_budget_mb=8192,
            _lib=fake_lib,
            _auto_load_lib=False,
        )
        assert pssr_m._handle is not None
        pssr_m._handle.capacity_bytes = 5 << 30  # 5 GiB DiT working set

        pipe_events: list[str] = []
        fake_lib.events = pipe_events
        seen_headroom_kw: list[dict[str, Any]] = []

        def _spy_ensure(*args: Any, **kwargs: Any) -> bool:
            seen_headroom_kw.append(dict(kwargs))
            return orig_ensure(*args, **kwargs)

        fake_vae_h = SimpleNamespace(
            device_id=vae_dev_id,
            resident_vram_bytes=lambda: 2 << 30,
            unload_vram=lambda req=0: (pipe_events.append(f"vae_unload:{int(req)}") or (2 << 30)),
            destroy=lambda: pipe_events.append("vae_destroy"),
        )
        pipe = _ppssr.QuantFuncPSSRPipeline(
            transformer=pssr_m,
            vae_path=str(vae_f),
            _lib=fake_lib,
        )
        pipe._runtime.ensure_lib = lambda **_kw: fake_lib  # type: ignore[method-assign]
        pipe._runtime.assert_vae_api = lambda: None  # type: ignore[method-assign]
        pipe._runtime.requires_device_ptrs = lambda: True  # type: ignore[method-assign]
        pipe._runtime.resolve_work_dtype = lambda **_kw: torch.float32  # type: ignore[method-assign]
        pipe._runtime.plan_tiles = lambda **_kw: None  # type: ignore[method-assign]
        pipe._runtime.run_postprocess = lambda *_a, **_kw: None  # type: ignore[method-assign]
        pipe._runtime.create_vae_handle = lambda **_kw: fake_vae_h  # type: ignore[method-assign]
        pipe._runtime.encode_pixels_latent = lambda *_a, **_kw: torch.zeros((1, 16, 1, 8, 8), dtype=torch.float32)  # type: ignore[method-assign]
        pipe._runtime.decode_latent_f32 = lambda _vh, _lat, **kw: torch.zeros((1, 3, int(kw["f_keep"]), int(kw["out_h"]), int(kw["out_w"])), dtype=torch.float32)  # type: ignore[method-assign]

        with monkeypatch.context() as mp:
            _patch_upscaler_cuda_env(mp, free_gib=20, total_gib=24)
            mp.setattr(torch.cuda, "memory_reserved", lambda _d=0: 0)
            mp.setattr(torch.cuda, "empty_cache", lambda: pipe_events.append("empty_cache"))
            mp.setattr(torch.cuda, "is_initialized", lambda: True)
            mp.setattr(_mvsr, "ensure_stage_cuda_headroom", _spy_ensure)

            res = pipe(
                torch.zeros((1, 32, 32, 3), dtype=torch.float32),
                mode="fast",
                scale=2.0,
                static_stabilize=0.0,
                context_embeds=torch.zeros((1, 1, 16), dtype=torch.float32),
            )
        assert tuple(res.frames.shape) == (1, 64, 64, 3)
        assert len(seen_headroom_kw) == 1
        assert seen_headroom_kw[0]["vram_budget_mb"] == 8192
        assert seen_headroom_kw[0]["dit_ws_bytes"] == (5 << 30)
        assert seen_headroom_kw[0]["soft_keep_backup"] is True
        if expect_unload:
            assert "vae_unload:0" in pipe_events and "qf_xfm_session_begin" in pipe_events
            assert pipe_events.index("vae_unload:0") < pipe_events.index("qf_xfm_session_begin")
        else:
            assert not any(e.startswith("vae_unload:") for e in pipe_events)
            assert "qf_xfm_session_begin" in pipe_events
        pssr_m.close()


def test_r4l_r3_h3_explicit_upscaler_instance_stage1_formats_vram_need_err_and_boundary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R3 correctness #1, generality #1, regression #1, conformance #2 for MiniMax-H3 two-stage + upscaler resident policy."""
    from quantfunc.sampling.runner import MultiStageRunner
    from quantfunc.sampling.upscalers import _VideoOnlyUpscaler, video_only_upscaler

    monkeypatch.delenv("QF_VRAM_BUDGET_MB", raising=False)
    monkeypatch.delenv("QF_UPSCALER_KEEP_RESIDENT", raising=False)

    # 1. _estimate_stage2_vram_need_bytes: vram_need_bytes raising exception does NOT propagate;
    #    falls back cleanly to weight_deficit without any hardcoded 16 GiB cliff!
    ctx_err0 = SimpleNamespace(
        capacity_bytes=16 << 30,
        resident_vram_bytes=lambda: 0,
        vram_need_bytes=lambda _shp: (_ for _ in ()).throw(RuntimeError("engine_vram_need_failed")),
    )
    assert _p_h3._estimate_stage2_vram_need_bytes(
        SimpleNamespace(transformer=SimpleNamespace(_handle=ctx_err0)),
        stage2_latent_shape=(1, 24, 7, 48, 84),
    ) == (16 << 30)

    ctx_err6 = SimpleNamespace(
        capacity_bytes=16 << 30,
        resident_vram_bytes=lambda: 6 << 30,
        vram_need_bytes=lambda _shp: (_ for _ in ()).throw(RuntimeError("engine_vram_need_failed")),
    )
    assert _p_h3._estimate_stage2_vram_need_bytes(
        SimpleNamespace(transformer=SimpleNamespace(_handle=ctx_err6)),
        stage2_latent_shape=(1, 24, 7, 48, 84),
    ) == (10 << 30)

    # 2. _should_keep_native_upscaler_resident continuous proportional boundary (alpha=0.88 on Linux 48G):
    #    already-resident upscaler -> projected = live_used + next_b <= 0.88 * total_b <=> free >= next_b + 0.12 * total_b!
    import math
    from quantfunc.core import co_residency as _co_res

    cuda0 = torch.device("cuda", 0)
    up_b = 700 << 20
    total_48 = 48 << 30
    next_b = 30 << 30
    min_free_b = int(math.ceil(next_b + (1.0 - _co_res.CO_RES_ALPHA_LINUX) * total_48))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=0: (min_free_b - 1024, total_48))
    assert (
        _h3up._should_keep_native_upscaler_resident(
            cuda0, vram_budget_mb=0, upscaler_bytes=up_b, next_stage_vram_need_bytes=next_b
        )
        is False
    )
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=0: (min_free_b + 1024, total_48))
    assert (
        _h3up._should_keep_native_upscaler_resident(
            cuda0, vram_budget_mb=0, upscaler_bytes=up_b, next_stage_vram_need_bytes=next_b
        )
        is True
    )
    # Mutation arm M-R3.h3_need_cmp: removing proportional total ceiling check in can_admit_co_residency turns RED!
    src_co = textwrap.dedent(inspect.getsource(_co_res.can_admit_co_residency))
    mut_co = src_co.replace("if (used_plus_known + cand_delta + next_need) > alpha * eff_total_b:", "if False:", 1)
    assert mut_co != src_co
    ns_co: dict[str, Any] = {}
    exec(mut_co, _co_res.__dict__, ns_co)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=0: (min_free_b - 1024, total_48))
    with pytest.raises(AssertionError):
        assert (
            ns_co["can_admit_co_residency"](
                0,
                candidate_bytes=up_b,
                next_stage_need_bytes=next_b,
                candidate_already_resident=True,
                torch_mod=torch,
                require_cuda_available=False,
            )
            is False
        )

    # 3. Explicit MiniMaxH3NeuralLatentUpscaler instance (and pre-wrapped video_only_upscaler(instance))
    #    across BOTH fl2va and ref2va variants: installs getter on inner instance, queries Stage 2 shape,
    #    passes 40 GiB to upscale_tensor -> unloads under 48G total / 40G free (instead of unknown-need 48G/32G)!
    ckpt = tmp_path / "h3_up_explicit.safetensors"
    ckpt.write_bytes(b"\x00" * 32)
    video_s1 = torch.zeros((1, len(_h3up.H3_LATENTS_MEAN), 7, 24, 42), dtype=torch.float32)

    for variant in ("fl2va", "ref2va"):
        for prewrap in (False, True):
            _h3up.clear_h3_upscaler_cache()
            with monkeypatch.context() as mp:
                _patch_upscaler_cuda_env(mp, free_gib=40, total_gib=48)
                lib = _FakePoolableLib()
                created_h: list[_FakePoolableUpscalerHandle] = []

                def _mk_h(l, *, weights_path, device_id=0, config_json=None, _pool_managed=False):
                    h = _FakePoolableUpscalerHandle(l, device_id=device_id, _pool_managed=_pool_managed, resident_bytes=700 << 20)
                    created_h.append(h)
                    return h

                explicit_up = _p_h3up.MiniMaxH3NeuralLatentUpscaler(
                    model_path=ckpt, backend="native", device="cuda:0", _lib=lib
                )
                up_arg = video_only_upscaler(explicit_up) if prewrap else explicit_up
                seen_s2: list[tuple[int, ...]] = []
                ctx_40g = SimpleNamespace(
                    capacity_bytes=20 << 30,
                    resident_vram_bytes=lambda: 4 << 30,
                    vram_need_bytes=lambda shp: (seen_s2.append(tuple(shp)) or (24 << 30)),
                )

                class _PipeExp:
                    def __init__(self) -> None:
                        self.transformer = SimpleNamespace(_handle=ctx_40g, sol_config=None)

                    def __call__(self, **_kw: Any) -> dict[str, Any]:
                        return {"latents": video_s1}

                stages = _p_h3.make_minimax_h3_two_stage_stages(
                    variant=variant,
                    width=672,
                    height=384,
                    scale_by=2.0,
                    num_frames=22,
                    total_steps=4,
                    split_step=2,
                    upscaler=up_arg,
                )
                assert isinstance(stages[1].upscaler, _VideoOnlyUpscaler)
                assert stages[0].stage_call_adapter is not None
                stages[0].stage_call_adapter(_PipeExp(), stages[0], None, {})
                assert seen_s2 == [(1, 24, 7, 48, 84)]
                assert getattr(explicit_up, "_next_stage_vram_need_getter", None) is None
                getter = getattr(stages[1].upscaler, "_next_stage_vram_need_getter", None)
                assert callable(getter) and getter() == (40 << 30)

                with (
                    mock.patch("quantfunc.native.handle.NativeUpscalerHandle.create", side_effect=_mk_h),
                    mock.patch("quantfunc.native.loader.has_native_upscaler_api", return_value=True),
                    mock.patch("quantfunc.native.loader.resolve_effective_engine_version", return_value=(0, 0, 31)),
                    mock.patch("quantfunc.models.upscalers.h3_latent_upscaler.sync_native_auth_config", return_value=AuthConfig(api_key="k_exp")),
                ):
                    out_b = stages[1].upscaler(LatentBundle(video_or_image=video_s1, audio="aud"), target_height=768, target_width=1344)
                    assert out_b.audio == "aud"
                assert len(created_h) == 1
                # 40 GiB free < 40 GiB next_need + 700 MiB upscaler + 4 GiB margin -> MUST unload_vram(0)!
                assert created_h[0].unload_reqs == [0]
                assert created_h[0].resident_vram_bytes() == 0
            _h3up.clear_h3_upscaler_cache()

    # Non-neural custom callable upscaler does NOT invoke Stage 2 VRAM estimation.
    custom_shapes: list[tuple[int, ...]] = []
    st_custom = _p_h3.make_minimax_h3_two_stage_stages(
        width=672, height=384, scale_by=2.0, num_frames=22, total_steps=4, split_step=2, upscaler=lambda b, **_kw: b
    )
    assert st_custom[0].stage_call_adapter is not None

    class _CustomUpPipe:
        def __init__(self) -> None:
            self.transformer = SimpleNamespace(
                _handle=SimpleNamespace(
                    capacity_bytes=10 << 30,
                    resident_vram_bytes=lambda: 0,
                    vram_need_bytes=lambda s: custom_shapes.append(tuple(s)) or 0,
                ),
                sol_config=None,
            )

        def __call__(self, **_kw: Any) -> dict[str, Any]:
            return {"latents": video_s1}

    st_custom[0].stage_call_adapter(_CustomUpPipe(), st_custom[0], None, {})
    assert custom_shapes == []

    # Empty tuple / non-5D Stage 1 output cleanly falls back to ceil(num_frames / 4) == 31 without crashing.
    assert _p_h3._extract_stage1_latent_tensor(()) is None
    assert _p_h3._extract_stage1_latent_tensor(SimpleNamespace(shape=(1, 24, 37, 24, 42))).shape == (1, 24, 37, 24, 42)

    # 4. Stage 1 return formats (direct tensor, tuple, SimpleNamespace.frames, Mapping["latents"],
    #    Mapping["frames"], Mapping subclass with .frames attr, LatentBundle) all extract REAL T=37
    #    instead of falling back to ceil(num_frames=124 / 4) == 31!
    t_real37 = torch.zeros((1, 24, 37, 24, 42), dtype=torch.float32)

    class _BaseOutputLikeMapping(dict):
        def __init__(self, frames: torch.Tensor) -> None:
            super().__init__()
            self.frames = frames

    format_samples: list[tuple[str, Any]] = [
        ("mapping_latents", {"latents": t_real37}),
        ("mapping_frames", {"frames": t_real37}),
        ("mapping_attr_frames", _BaseOutputLikeMapping(t_real37)),
        ("ns_frames", SimpleNamespace(frames=t_real37)),
        ("direct_tensor", t_real37),
        ("tuple_tensor", (t_real37, torch.zeros((1, 8, 4)))),
        ("bundle", LatentBundle(video_or_image=t_real37)),
    ]
    for label, raw_ret in format_samples:
        fmt_shapes: list[tuple[int, ...]] = []
        ctx_t37 = SimpleNamespace(
            capacity_bytes=12 << 30,
            resident_vram_bytes=lambda: 2 << 30,
            vram_need_bytes=lambda shp: (fmt_shapes.append(tuple(shp)) or ((20 << 30) if shp[2] == 37 else (16 << 30))),
        )

        class _FmtPipe:
            def __init__(self, r: Any) -> None:
                self._r = r
                self.transformer = SimpleNamespace(_handle=ctx_t37, sol_config=None)

            def __call__(self, **_kw: Any) -> Any:
                return self._r

        st_fmt = _p_h3.make_minimax_h3_two_stage_stages(
            width=672,
            height=384,
            scale_by=2.0,
            num_frames=124,  # fallback would be 31, real tensor T is 37!
            total_steps=4,
            split_step=2,
            upscaler="neural",
        )
        assert st_fmt[0].stage_call_adapter is not None
        st_fmt[0].stage_call_adapter(_FmtPipe(raw_ret), st_fmt[0], None, {})
        assert fmt_shapes == [(1, 24, 32, 48, 84), (1, 24, 37, 48, 84)], f"format {label} got {fmt_shapes}"
        getter = getattr(st_fmt[1].upscaler, "_next_stage_vram_need_getter", None)
        assert callable(getter) and getter() == (30 << 30), f"format {label} got {getter() if callable(getter) else None}"

    # Full MultiStageRunner E2E check with direct tensor return (T=37):
    # total=40G, free=31G, cap=12G, res=2G, act(T=37)=20G -> total next_need=30G -> 31G < 30G+687M+4G -> MUST unload!
    _h3up.clear_h3_upscaler_cache()
    _patch_upscaler_cuda_env(monkeypatch, free_gib=31, total_gib=40)
    lib_msr = _FakePoolableLib()
    msr_handles: list[_FakePoolableUpscalerHandle] = []

    def _mk_msr_h(l, *, weights_path, device_id=0, config_json=None, _pool_managed=False):
        h = _FakePoolableUpscalerHandle(l, device_id=device_id, _pool_managed=_pool_managed, resident_bytes=687 << 20)
        msr_handles.append(h)
        return h

    msr_up = _p_h3up.MiniMaxH3NeuralLatentUpscaler(model_path=ckpt, backend="native", device="cuda:0", _lib=lib_msr)
    t_msr = torch.zeros((1, len(_h3up.H3_LATENTS_MEAN), 37, 4, 4), dtype=torch.float32)
    msr_shapes: list[tuple[int, ...]] = []
    ctx_msr = SimpleNamespace(
        capacity_bytes=12 << 30,
        resident_vram_bytes=lambda: 2 << 30,
        vram_need_bytes=lambda shp: (msr_shapes.append(tuple(shp)) or ((20 << 30) if shp[2] == 37 else (16 << 30))),
    )

    class _MsrPipe:
        def __init__(self) -> None:
            self.transformer = SimpleNamespace(_handle=ctx_msr, sol_config=None)
            self.stage_calls = 0

        def __call__(self, **kw: Any) -> Any:
            self.stage_calls += 1
            if self.stage_calls == 1:
                return t_msr  # direct tensor!
            return kw.get("latents", t_msr)

    st_msr = _p_h3.make_minimax_h3_two_stage_stages(
        width=64,
        height=64,
        scale_by=2.0,
        num_frames=124,
        total_steps=4,
        split_step=2,
        output_type="latent",
        upscaler=msr_up,
    )
    with (
        mock.patch("quantfunc.native.handle.NativeUpscalerHandle.create", side_effect=_mk_msr_h),
        mock.patch("quantfunc.native.loader.has_native_upscaler_api", return_value=True),
        mock.patch("quantfunc.native.loader.resolve_effective_engine_version", return_value=(0, 0, 31)),
        mock.patch("quantfunc.models.upscalers.h3_latent_upscaler.sync_native_auth_config", return_value=AuthConfig(api_key="k_msr")),
    ):
        MultiStageRunner(st_msr).run(_MsrPipe())
    assert msr_shapes == [(1, 24, 32, 8, 8), (1, 24, 37, 8, 8)]
    assert len(msr_handles) == 1 and msr_handles[0].unload_reqs == [0]
    _h3up.clear_h3_upscaler_cache()


def test_r4l_r3_h3_upscaler_release_all_in_borrow_to_run_window(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R3 correctness #2: concurrent release_all between acquire_borrow() and run() MUST NOT abort in-flight run."""
    from quantfunc.native._handle import vsr_upscaler_handle as _vuh

    ckpt = tmp_path / "h3_window.safetensors"
    ckpt.write_bytes(b"\x00" * 32)
    video = torch.zeros((1, len(_h3up.H3_LATENTS_MEAN), 2, 4, 4), dtype=torch.float32)

    def _run_window_scenario(cleaner_fn: Any) -> tuple[list[BaseException], list[int], list[int]]:
        _h3up.clear_h3_upscaler_cache()
        monkeypatch.delenv("QF_VRAM_BUDGET_MB", raising=False)
        monkeypatch.setenv("QF_UPSCALER_KEEP_RESIDENT", "1")
        _patch_upscaler_cuda_env(monkeypatch, free_gib=60, total_gib=96)

        destroyed_ptrs: list[int] = []
        run_ptrs: list[int] = []

        class _FakeRawUpLib:
            def qf_default_upscaler_run_params(self) -> _capi.QFUpscalerRunParams:
                p = _capi.QFUpscalerRunParams()
                p.struct_size = ctypes.sizeof(_capi.QFUpscalerRunParams)
                return p

            def qf_upscaler_run(self, ptr: Any, _params: Any) -> int:
                run_ptrs.append(int(ptr.value if isinstance(ptr, ctypes.c_void_p) else ptr))
                return _capi.QF_OK

            def qf_upscaler_resident_vram_bytes(self, _ptr: Any, out_b: Any) -> int:
                out_b._obj.value = 700 << 20
                return _capi.QF_OK

            def qf_upscaler_unload_vram(self, _ptr: Any, _req: int, out_f: Any) -> int:
                out_f._obj.value = 700 << 20
                return _capi.QF_OK

            def qf_upscaler_destroy(self, ptr: Any) -> int:
                destroyed_ptrs.append(int(ptr.value if isinstance(ptr, ctypes.c_void_p) else ptr))
                return _capi.QF_OK

            def qf_last_error(self) -> bytes:
                return b""

        raw_lib = _FakeRawUpLib()
        entered_pre_run = threading.Event()
        release_pre_run = threading.Event()
        real_handles: list[_handle.NativeUpscalerHandle] = []

        class _WindowNativeHandle(_handle.NativeUpscalerHandle):
            def new_run_params(self) -> _capi.QFUpscalerRunParams:
                p = super().new_run_params()
                # Exact window: AFTER acquire_borrow() succeeded, BEFORE handle.run() -> _begin_native_call_locked()!
                entered_pre_run.set()
                assert release_pre_run.wait(timeout=5.0)
                return p

        def _create_real(l, *, weights_path, device_id=0, config_json=None, _pool_managed=False):
            ptr_val = 0x8100 + len(real_handles)
            with mock.patch.object(_vuh._w, "register_live_handle", lambda _h: None):
                h = _WindowNativeHandle(l, ctypes.c_void_p(ptr_val), device_id=device_id, _pool_managed=_pool_managed)
            real_handles.append(h)
            return h

        errs: list[BaseException] = []
        with (
            mock.patch("quantfunc.native.handle.NativeUpscalerHandle.create", side_effect=_create_real),
            mock.patch("quantfunc.native.loader.has_native_upscaler_api", return_value=True),
            mock.patch("quantfunc.native.loader.resolve_effective_engine_version", return_value=(0, 0, 31)),
            mock.patch("quantfunc.models.upscalers.h3_latent_upscaler.sync_native_auth_config", return_value=AuthConfig(api_key="k_win")),
        ):
            up = _h3up.QuantFuncH3LatentUpscalerModel(model_path=ckpt, backend="native", device="cuda:0", _lib=raw_lib)

            def _worker() -> None:
                try:
                    up.upscale_tensor(video, target_height=128, target_width=128, _next_stage_vram_need_bytes=16 << 30)
                except BaseException as exc:  # noqa: BLE001
                    errs.append(exc)

            th = threading.Thread(target=_worker)
            th.start()
            assert entered_pre_run.wait(timeout=5.0)
            # Fire release_all while worker holds borrow_count==1 right before handle.run()!
            cleaner_fn("release_all", None)
            assert destroyed_ptrs == []  # must NOT destroy while borrowed!
            release_pre_run.set()
            th.join(timeout=5.0)
        _h3up.clear_h3_upscaler_cache()
        return errs, run_ptrs, destroyed_ptrs

    # 1. Production code: worker completes handle.run() cleanly with zero error, then destroys handle once on exit!
    errs_ok, runs_ok, dest_ok = _run_window_scenario(_h3up._clean_native_upscaler_cache)
    assert errs_ok == []
    assert runs_ok == [0x8100]
    assert dest_ok == [0x8100]

    # 2. Mutation arm M-R3.upscaler_early_retire: marking _retire_when_idle=True while borrow_count > 0
    #    aborts handle.run() with RuntimeError("retiring or closed") -> turns RED!
    src_clean = textwrap.dedent(inspect.getsource(_h3up._clean_native_upscaler_cache))
    mut_clean = src_clean.replace(
        "if entry.borrow_count == 0:\n                    destroy_now.append(entry)",
        "if entry.borrow_count == 0:\n                    destroy_now.append(entry)\n                else:\n                    _mark_handle_retire_when_idle(entry.handle)",
        1,
    )
    assert mut_clean != src_clean
    ns_clean: dict[str, Any] = {}
    exec(mut_clean, _h3up.__dict__, ns_clean)
    errs_mut, runs_mut, dest_mut = _run_window_scenario(ns_clean["_clean_native_upscaler_cache"])
    assert len(errs_mut) == 1 and isinstance(errs_mut[0], RuntimeError) and "retiring or closed" in str(errs_mut[0])
    assert runs_mut == []
    assert dest_mut == [0x8100]

