"""Track E v2.1 SDK unit & mutation tests: VRAM unload/offload-to-RAM, failure zero-poisoning, Krea-2 & LoRA diagnostics."""

from __future__ import annotations

import ctypes
import inspect
import json
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

import quantfunc
from quantfunc.core import lora as lora_mod
from quantfunc.core import memory as memory_mod
from quantfunc.models import base as base_mod
from quantfunc.models import clip as clip_mod
from quantfunc.models import krea2 as krea2_mod
from quantfunc.models import minimax_h3_vae as h3_vae_mod
from quantfunc.models import pssr as pssr_mod
from quantfunc.models import vae as vae_mod
from quantfunc.models import vsr as vsr_mod
from quantfunc.models import wan as wan_mod
from quantfunc.native import capi, errors, loader
from quantfunc.native import handle as handle_mod
from quantfunc.pipelines import minimax_h3 as h3_pipe_mod
from tests.conftest import FakeQFLib

# ── Helpers ──────────────────────────────────────────────────────────────────


def _write_safetensors_raw(
    path: Path,
    specs: dict[str, tuple[str, list[int], bytes]],
    metadata: dict[str, str] | None = None,
) -> Path:
    import struct

    hdr: dict[str, Any] = {}
    if metadata is not None:
        hdr["__metadata__"] = dict(metadata)
    off = 0
    chunks: list[bytes] = []
    for k, (dt, sh, raw) in specs.items():
        hdr[k] = {"dtype": dt, "shape": list(sh), "data_offsets": [off, off + len(raw)]}
        chunks.append(raw)
        off += len(raw)
    hdr_b = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr_b)) + hdr_b + b"".join(chunks))
    return path


def _write_wan_ckpt(path: Path) -> Path:
    specs: dict[str, tuple[str, list[int], bytes]] = {
        "patch_embedding.weight": ("F32", [5120, 16, 1, 2, 2], b""),
        "head.modulation": ("BF16", [1, 2, 5120], b""),
        "head.head.weight": ("BF16", [64, 5120], b""),
        "blocks.0.self_attn.q.weight": ("I8", [5120, 5120], b""),
        "blocks.0.ffn.0.weight": ("I8", [13824, 5120], b""),
    }
    return _write_safetensors_raw(path, specs)


def _open_sess(h: handle_mod.QFEngineHandle) -> None:
    h.session_begin(64, 64, 4, (1, 16, 64), 0)


class _BusyAwareQFLib(FakeQFLib):
    """FakeQFLib that enforces QF_ERR_BUSY if qf_xfm_unload_vram is called while a session is open."""

    def __init__(self, *, engine_version: tuple[int, int, int] = (0, 0, 30), **kw: Any) -> None:
        super().__init__(engine_version=engine_version, **kw)
        self.events: list[tuple[str, Any]] = []
        self.initial_resident_bytes = 512 * 1024 * 1024
        self.resident_bytes = 512 * 1024 * 1024
        self.fail_step_oom_once: bool = False
        self.fail_session_begin_code_once: int | None = None
        self.session_open: bool = False

    def _qf_xfm_session_begin(self, xfm: Any, opts: Any, out_sess: Any) -> int:
        self.events.append(("qf_xfm_session_begin", None))
        if self.fail_session_begin_code_once is not None:
            code = self.fail_session_begin_code_once
            self.fail_session_begin_code_once = None
            return self._fail(code, "injected session_begin fault")
        rc = super()._qf_xfm_session_begin(xfm, opts, out_sess)
        if rc == capi.QF_OK:
            self.session_open = True
        return rc

    def _qf_xfm_session_end(self, sess: Any) -> int:
        self.events.append(("qf_xfm_session_end", None))
        self.session_open = False
        return super()._qf_xfm_session_end(sess)

    def _qf_xfm_step(self, sess: Any, params: Any) -> int:
        self.events.append(("qf_xfm_step", None))
        if self.fail_step_oom_once:
            self.fail_step_oom_once = False
            return self._fail(capi.QF_ERR_OOM, "OOM during step")
        return super()._qf_xfm_step(sess, params)

    def _qf_xfm_unload_vram(self, xfm: Any, bytes_requested: int, out_freed: Any) -> int:
        self.events.append(("qf_xfm_unload_vram", int(bytes_requested)))
        if self.session_open:
            return self._fail(capi.QF_ERR_BUSY, "QF_ERR_BUSY: session still open")
        return super()._qf_xfm_unload_vram(xfm, bytes_requested, out_freed)

    def _qf_xfm_destroy(self, xfm: Any) -> None:
        self.events.append(("qf_xfm_destroy", None))
        super()._qf_xfm_destroy(xfm)


class _DummyAudioUpscalerLib:
    """Minimal mock C-API for NativeAudioVaeHandle & NativeUpscalerHandle unload/resident tests."""

    def __init__(self, *, include_unload: bool = True) -> None:
        self.calls: list[tuple[str, Any]] = []
        self.audio_resident: int = 128 * 1024 * 1024
        self.up_resident: int = 64 * 1024 * 1024
        if include_unload:
            self.qf_audio_vae_unload_vram = self._audio_unload
            self.qf_audio_vae_resident_vram_bytes = self._audio_resident
            self.qf_upscaler_unload_vram = self._up_unload
            self.qf_upscaler_resident_vram_bytes = self._up_resident

    def qf_last_error(self) -> bytes:
        return b""

    def qf_audio_vae_destroy(self, _h: Any) -> None:
        self.calls.append(("qf_audio_vae_destroy", None))

    def qf_upscaler_destroy(self, _h: Any) -> None:
        self.calls.append(("qf_upscaler_destroy", None))

    def _audio_unload(self, _h: Any, req: int, out_freed: Any) -> int:
        self.calls.append(("qf_audio_vae_unload_vram", int(req)))
        freed = min(self.audio_resident, int(req))
        self.audio_resident -= freed
        out_freed._obj.value = freed
        return capi.QF_OK

    def _audio_resident(self, _h: Any, out_b: Any) -> int:
        self.calls.append(("qf_audio_vae_resident_vram_bytes", None))
        out_b._obj.value = self.audio_resident
        return capi.QF_OK

    def _up_unload(self, _h: Any, req: int, out_freed: Any) -> int:
        self.calls.append(("qf_upscaler_unload_vram", int(req)))
        freed = min(self.up_resident, int(req))
        self.up_resident -= freed
        out_freed._obj.value = freed
        return capi.QF_OK

    def _up_resident(self, _h: Any, out_b: Any) -> int:
        self.calls.append(("qf_upscaler_resident_vram_bytes", None))
        out_b._obj.value = self.up_resident
        return capi.QF_OK


# ── U26: NativeAudioVaeHandle & NativeUpscalerHandle unload/resident ─────────


def test_u26_audio_vae_and_upscaler_handle_unload_vram() -> None:
    """U26: NativeAudioVaeHandle & NativeUpscalerHandle unload_vram/resident_vram_bytes + uint64 validation + closed/missing."""
    lib = _DummyAudioUpscalerLib(include_unload=True)
    aud_h = handle_mod.NativeAudioVaeHandle(lib, ctypes.c_void_p(0xA001), device_id=0)
    up_h = handle_mod.NativeUpscalerHandle(lib, ctypes.c_void_p(0xB001), device_id=1)

    try:
        assert aud_h.resident_vram_bytes() == 128 * 1024 * 1024
        assert up_h.resident_vram_bytes() == 64 * 1024 * 1024

        # Invalid bytes_requested fails closed (ValueError for bool/out-of-range, TypeError for non-int) with 0 C-API calls
        calls_before = len(lib.calls)
        for bad_val in (-1, True, False, capi.QF_UINT64_MAX + 1):
            with pytest.raises(ValueError):
                aud_h.unload_vram(bad_val)  # type: ignore[arg-type]
            with pytest.raises(ValueError):
                up_h.unload_vram(bad_val)  # type: ignore[arg-type]
        for bad_type in ("1024", 1.5, None):
            with pytest.raises(TypeError):
                aud_h.unload_vram(bad_type)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                up_h.unload_vram(bad_type)  # type: ignore[arg-type]
        assert len(lib.calls) == calls_before

        # Valid uint64 bounds: partial, 0, full (QF_UINT64_MAX)
        assert aud_h.unload_vram(1024) == 1024
        assert aud_h.unload_vram(0) == 0
        assert aud_h.unload_vram(capi.QF_UINT64_MAX) == (128 * 1024 * 1024 - 1024)
        assert aud_h.resident_vram_bytes() == 0

        assert up_h.unload_vram() == 64 * 1024 * 1024
        assert up_h.resident_vram_bytes() == 0
    finally:
        aud_h.destroy()
        up_h.destroy()

    # Closed handles return 0 without calling C-API (but still validate bad bytes_requested!)
    calls_after_close = len(lib.calls)
    assert aud_h.resident_vram_bytes() == 0
    assert aud_h.unload_vram() == 0
    assert up_h.resident_vram_bytes() == 0
    assert up_h.unload_vram() == 0
    assert len(lib.calls) == calls_after_close
    with pytest.raises(ValueError):
        aud_h.unload_vram(-1)
    with pytest.raises(ValueError):
        up_h.unload_vram(True)  # type: ignore[arg-type]

    # Missing C-API symbol fails closed with UnsupportedError (parity with NativeVaeHandle)
    lib_no = _DummyAudioUpscalerLib(include_unload=False)
    aud_no = handle_mod.NativeAudioVaeHandle(lib_no, ctypes.c_void_p(0xA002), device_id=0)
    up_no = handle_mod.NativeUpscalerHandle(lib_no, ctypes.c_void_p(0xB002), device_id=0)
    try:
        with pytest.raises(errors.UnsupportedError):
            aud_no.resident_vram_bytes()
        with pytest.raises(errors.UnsupportedError):
            aud_no.unload_vram()
        with pytest.raises(errors.UnsupportedError):
            up_no.resident_vram_bytes()
        with pytest.raises(errors.UnsupportedError):
            up_no.unload_vram()
    finally:
        aud_no.destroy()
        up_no.destroy()

    # All 4 native handle classes validate bytes_requested BEFORE closed check with unified TypeError/ValueError semantics
    qlib = _BusyAwareQFLib()
    eng_h = handle_mod.QFEngineHandle(qlib, ctypes.c_void_p(0xE001), device_id=0)
    eng_h.destroy()

    class _DummyVaeLib:
        def qf_vae_unload_vram(self, _h: Any, _req: int, out_freed: Any) -> int:
            out_freed._obj.value = 0
            return capi.QF_OK

        def qf_vae_resident_vram_bytes(self, _h: Any, out_b: Any) -> int:
            out_b._obj.value = 0
            return capi.QF_OK

        def qf_vae_destroy(self, _h: Any) -> None:
            pass

    vae_h = handle_mod.NativeVaeHandle(_DummyVaeLib(), ctypes.c_void_p(0xD001), device_id=0)
    vae_h.destroy()
    lazy_vae_h = handle_mod.LazyNativeVaeHandle(
        _DummyVaeLib(), weights_path="/tmp/fake_lazy_vae.safetensors", device_id=0
    )
    lazy_vae_h.destroy()
    for closed_h in (eng_h, vae_h, lazy_vae_h, aud_h, up_h):
        assert closed_h.resident_vram_bytes() == 0
        assert closed_h.unload_vram() == 0
        assert closed_h.unload_vram(0) == 0
        for bad_val in (-1, True, False, capi.QF_UINT64_MAX + 1):
            with pytest.raises(ValueError):
                closed_h.unload_vram(bad_val)  # type: ignore[arg-type]
        for bad_type in ("1024", 1.5, None):
            with pytest.raises(TypeError):
                closed_h.unload_vram(bad_type)  # type: ignore[arg-type]

    # Dim 4 DEFECT 1: concurrent destroy() vs unload_vram()/resident_vram_bytes() across all 4 handle classes (zero NULL/UAF)
    race_errors: list[str] = []

    class _RaceLib:
        def __init__(self) -> None:
            self.freed: set[int] = set()
            self.in_flight = 0
            self.lock = threading.Lock()

        def _enter_use(self, ptr: Any, tag: str) -> None:
            if ptr is None:
                race_errors.append(f"{tag}: NULL ptr")
                return
            val = int(ptr.value if hasattr(ptr, "value") else ptr)
            with self.lock:
                if val in self.freed:
                    race_errors.append(f"{tag}: UAF ptr={hex(val)}")
                self.in_flight += 1
            time.sleep(0.0005)
            with self.lock:
                if val in self.freed:
                    race_errors.append(f"{tag}: freed during call ptr={hex(val)}")
                self.in_flight -= 1

        def _destroy(self, ptr: Any, tag: str) -> None:
            val = int(ptr.value if hasattr(ptr, "value") else ptr)
            with self.lock:
                if self.in_flight > 0:
                    race_errors.append(f"{tag}: destroy overlapped active call (in_flight={self.in_flight})")
                self.freed.add(val)

        def qf_xfm_unload_vram(self, h: Any, _req: int, out_f: Any) -> int:
            self._enter_use(h, "xfm_unload")
            out_f._obj.value = 1
            return capi.QF_OK

        def qf_xfm_resident_vram_bytes(self, h: Any, out_b: Any) -> int:
            self._enter_use(h, "xfm_res")
            out_b._obj.value = 1
            return capi.QF_OK

        def qf_xfm_destroy(self, h: Any) -> None:
            self._destroy(h, "xfm_destroy")

        def qf_vae_unload_vram(self, h: Any, _req: int, out_f: Any) -> int:
            self._enter_use(h, "vae_unload")
            out_f._obj.value = 1
            return capi.QF_OK

        def qf_vae_resident_vram_bytes(self, h: Any, out_b: Any) -> int:
            self._enter_use(h, "vae_res")
            out_b._obj.value = 1
            return capi.QF_OK

        def qf_vae_destroy(self, h: Any) -> None:
            self._destroy(h, "vae_destroy")

        def qf_audio_vae_unload_vram(self, h: Any, _req: int, out_f: Any) -> int:
            self._enter_use(h, "aud_unload")
            out_f._obj.value = 1
            return capi.QF_OK

        def qf_audio_vae_resident_vram_bytes(self, h: Any, out_b: Any) -> int:
            self._enter_use(h, "aud_res")
            out_b._obj.value = 1
            return capi.QF_OK

        def qf_audio_vae_destroy(self, h: Any) -> None:
            self._destroy(h, "aud_destroy")

        def qf_upscaler_unload_vram(self, h: Any, _req: int, out_f: Any) -> int:
            self._enter_use(h, "up_unload")
            out_f._obj.value = 1
            return capi.QF_OK

        def qf_upscaler_resident_vram_bytes(self, h: Any, out_b: Any) -> int:
            self._enter_use(h, "up_res")
            out_b._obj.value = 1
            return capi.QF_OK

        def qf_upscaler_destroy(self, h: Any) -> None:
            self._destroy(h, "up_destroy")

    for r_idx in range(4):
        rlib = _RaceLib()
        r_handles = [
            handle_mod.QFEngineHandle(rlib, ctypes.c_void_p(0xF100 + r_idx), device_id=0),
            handle_mod.NativeVaeHandle(rlib, ctypes.c_void_p(0xF200 + r_idx), device_id=0),
            handle_mod.NativeAudioVaeHandle(rlib, ctypes.c_void_p(0xF300 + r_idx), device_id=0),
            handle_mod.NativeUpscalerHandle(rlib, ctypes.c_void_p(0xF400 + r_idx), device_id=0),
        ]
        for rh in r_handles:
            barrier = threading.Barrier(3)

            def _worker_unload(target_h: Any = rh, b: threading.Barrier = barrier) -> None:
                b.wait()
                for _ in range(5):
                    target_h.unload_vram(16)
                    target_h.resident_vram_bytes()

            def _worker_destroy(target_h: Any = rh, b: threading.Barrier = barrier) -> None:
                b.wait()
                time.sleep(0.0005)
                target_h.destroy()

            t1 = threading.Thread(target=_worker_unload)
            t2 = threading.Thread(target=_worker_unload)
            t3 = threading.Thread(target=_worker_destroy)
            for t in (t1, t2, t3):
                t.start()
            for t in (t1, t2, t3):
                t.join(timeout=5.0)
                assert not t.is_alive()
    assert race_errors == [], f"handle concurrency races: {race_errors}"


# ── U27 / U27b / U27c (M14) / U28: Top-level quantfunc.unload_vram ──────────


def test_u27_u28_top_level_unload_vram_targets_filters_and_validation(tmp_path: Path) -> None:
    """U27 + U28: quantfunc.unload_vram across None, models, Wan22DualExpertRouter, pipeline, containers, device_id, validation."""
    assert quantfunc.unload_vram is memory_mod.unload_vram
    assert quantfunc.VALID_UNLOAD_MODES == memory_mod.VALID_UNLOAD_MODES

    # U28: Invalid args fail closed with ValueError and 0 C-API calls
    lib_guard = _BusyAwareQFLib()
    h_guard = handle_mod.QFEngineHandle(lib_guard, ctypes.c_void_p(0x1001), device_id=0)
    try:
        for bad_mode in ("bogus", "", None, 123):
            with pytest.raises(ValueError, match="mode"):
                quantfunc.unload_vram(h_guard, mode=bad_mode)  # type: ignore[arg-type]
        for bad_bytes in (-1, True, False, capi.QF_UINT64_MAX + 1, "all"):
            with pytest.raises(ValueError, match="bytes_requested"):
                quantfunc.unload_vram(h_guard, bytes_requested=bad_bytes)  # type: ignore[arg-type]
        for bad_dev in (-1, True, False, "0", 0.5):
            with pytest.raises(ValueError, match="device_id"):
                quantfunc.unload_vram(h_guard, device_id=bad_dev)  # type: ignore[arg-type]
        assert lib_guard.events == []
    finally:
        h_guard.destroy()

    # U27: Wan22DualExpertRouter + pipeline + containers + device_id filter + target=None sweep
    ckpt_hi = _write_wan_ckpt(tmp_path / "wan_hi.safetensors")
    ckpt_lo = _write_wan_ckpt(tmp_path / "wan_lo.safetensors")
    lib_hi = _BusyAwareQFLib()
    lib_lo = _BusyAwareQFLib()
    m_hi = wan_mod.QuantFuncWanTransformer3DModel.from_pretrained(ckpt_hi, lib=lib_hi, device_id=0)
    m_lo = wan_mod.QuantFuncWanTransformer3DModel.from_pretrained(ckpt_lo, lib=lib_lo, device_id=1)
    router = wan_mod.Wan22DualExpertRouter(m_hi, m_lo, boundary_ratio=0.875)
    try:
        # device_id=0 filter unloads only m_hi (not m_lo)
        freed_d0 = quantfunc.unload_vram(router, device_id=0)
        assert freed_d0 == 512 * 1024 * 1024
        assert lib_hi.resident_bytes == 0
        assert lib_lo.resident_bytes == 512 * 1024 * 1024

        # Reset & unload whole router via pipeline + list/dict container with duplicate references (deduped!)
        lib_hi.resident_bytes = 200
        lib_lo.resident_bytes = 300
        pipe = SimpleNamespace(transformer=router, vae=None, extra=[m_hi, {"lo": m_lo}])
        freed_all = quantfunc.unload_vram([pipe, router, m_hi])
        assert freed_all == 500
        assert lib_hi.resident_bytes == 0 and lib_lo.resident_bytes == 0

        # target=None global live registry sweep
        lib_hi.resident_bytes = 400
        lib_lo.resident_bytes = 600
        freed_global = quantfunc.unload_vram()
        assert freed_global >= 1000
        assert lib_hi.resident_bytes == 0 and lib_lo.resident_bytes == 0

        # release_all closes both experts on router
        router.unload_vram(mode="release_all")
        assert ("qf_xfm_destroy", None) in lib_hi.events
        assert ("qf_xfm_destroy", None) in lib_lo.events
    finally:
        router.close()

    # Dim 4 DEFECT 2 & Dim 2 DEFECT 7: dict/Mapping containers (incl. cycle), kw-only bytes_requested,
    # **kwargs, mode-only, zero-arg with bytes_requested=0, close/destroy-only target (memory.py:226),
    # unmatched device_id=2, failed end_session_if_open(), and Wan22DualExpertRouter first-component error resilience
    dict_calls: list[Any] = []

    class _KwOnlyBytes:
        device_id = 0

        def unload_vram(self, *, bytes_requested: int | None = None) -> int:
            dict_calls.append(("kw_only", bytes_requested))
            return 11

    class _KwOnlyBytesAndMode:
        device_id = 0

        def unload_vram(self, *, bytes_requested: int | None = None, mode: str = "offload_to_ram") -> int:
            dict_calls.append(("kw_mode", bytes_requested, mode))
            return 22

    class _VarKwOnly:
        device_id = 0

        def unload_vram(self, **kw: Any) -> int:
            dict_calls.append(("varkw", dict(kw)))
            return 33

    class _ModeOnlyNoBytes:
        device_id = 0

        def unload_vram(self, *, mode: str = "offload_to_ram") -> int:
            dict_calls.append(("mode_only", mode))
            return 44

    class _NoArgUnload:
        device_id = 0

        def unload_vram(self) -> int:
            dict_calls.append(("no_arg",))
            return 55

    kw_obj = _KwOnlyBytes()
    cyclic_map: dict[str, Any] = {
        "kw": kw_obj,
        "nested": {"kwm": _KwOnlyBytesAndMode(), "vk": _VarKwOnly(), "mo": _ModeOnlyNoBytes(), "na": _NoArgUnload()},
    }
    cyclic_map["self"] = cyclic_map
    assert quantfunc.unload_vram(cyclic_map, 128) == 11 + 22 + 33 + 44 + 55
    assert ("kw_only", 128) in dict_calls
    assert ("kw_mode", 128, "offload_to_ram") in dict_calls
    assert ("varkw", {"mode": "offload_to_ram", "bytes_requested": 128}) in dict_calls
    assert ("mode_only", "offload_to_ram") in dict_calls
    assert ("no_arg",) in dict_calls

    # bytes_requested=0 skips zero-arg unload_vram() (not accepts_bytes & not accepts_mode)
    dict_calls.clear()
    assert quantfunc.unload_vram(_NoArgUnload(), bytes_requested=0) == 0
    assert dict_calls == []

    # device_id=2 matches nothing -> 0 freed, 0 calls
    assert quantfunc.unload_vram(kw_obj, device_id=2) == 0
    assert dict_calls == []

    # Close-only / destroy-only targets without unload_vram (memory.py:226 branch)
    close_only_events: list[str] = []

    class _CloseOnly:
        device_id = 0

        def resident_vram_bytes(self) -> int:
            return 77

        def close(self) -> None:
            close_only_events.append("closed")

    class _DestroyOnly:
        device_id = 0

        def resident_vram_bytes(self) -> int:
            return 88

        def destroy(self) -> None:
            close_only_events.append("destroyed")

    assert quantfunc.unload_vram([_CloseOnly(), _DestroyOnly()], mode="offload_to_ram") == 0
    assert close_only_events == []
    assert quantfunc.unload_vram([_CloseOnly(), _DestroyOnly()], mode="release_all") == 77 + 88
    assert close_only_events == ["closed", "destroyed"]

    # _close_open_session_before_unload returning (True, False) skips unload_vram instead of hitting BUSY
    sess_fail_calls: list[str] = []

    class _FailEndSess:
        device_id = 0

        def end_session_if_open(self) -> tuple[bool, bool]:
            sess_fail_calls.append("end_failed")
            return (True, False)

        def unload_vram(self, _req: int = capi.QF_UINT64_MAX) -> int:
            sess_fail_calls.append("unload_called")
            return 99

    assert quantfunc.unload_vram(_FailEndSess()) == 0
    assert sess_fail_calls == ["end_failed"]

    # Wan22DualExpertRouter: first component unload_vram error STILL unloads second component before re-raising
    wan_err_events: list[str] = []

    class _BoomExpert:
        def unload_vram(self, _req: Any = None, *, mode: str = "offload_to_ram") -> int:
            wan_err_events.append("hi_boom")
            raise RuntimeError("hi unload failed")

        def close(self) -> None:
            pass

    class _OkExpert:
        def unload_vram(self, _req: Any = None, *, mode: str = "offload_to_ram") -> int:
            wan_err_events.append(f"lo_ok:{mode}")
            return 123

        def close(self) -> None:
            pass

    err_router = wan_mod.Wan22DualExpertRouter(_BoomExpert(), _OkExpert(), boundary_ratio=0.875)  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="hi unload failed"):
        err_router.unload_vram(64)
    assert wan_err_events == ["hi_boom", "lo_ok:offload_to_ram"]


def test_u27b_u27c_m14_ref_audio_guard_shutdown_registry_stdlib_import_and_raw_handle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """U27b + U27c (M14): ref-audio guard, FastClip shutdown, iter_live_handles protocol, no-torch import, raw QFEngineHandle busy prevention."""
    # (a) reference_audio_pending() == True prevents destroy in mode="release_all" and falls back to session_end + unload_vram
    lib_ref = _BusyAwareQFLib()
    lib_ref._live_xfms[0x2001] = {"model_arch": "wan", "device_id": 0}
    h_ref = handle_mod.QFEngineHandle(lib_ref, ctypes.c_void_p(0x2001), device_id=0)
    _open_sess(h_ref)

    class _RefAudioModel:
        def __init__(self, h: handle_mod.QFEngineHandle) -> None:
            self._handle = h

        def reference_audio_pending(self) -> bool:
            return True

        def end_session(self) -> None:
            self._handle.end_session_if_open()

        def close(self) -> None:
            self._handle.destroy()

        def unload_vram(self, bytes_requested: int | None = None, *, mode: str = "offload_to_ram") -> int:
            mode_n = memory_mod.validate_unload_mode(mode)
            req = memory_mod.validate_unload_bytes(bytes_requested)
            self.end_session()
            if mode_n == "release_all" and not self.reference_audio_pending():
                self.close()
                return 0
            return int(self._handle.unload_vram(req))

    try:
        ref_m = _RefAudioModel(h_ref)
        freed = quantfunc.unload_vram(ref_m, mode="release_all")
        assert freed == 512 * 1024 * 1024
        names = [e[0] for e in lib_ref.events]
        assert "qf_xfm_destroy" not in names
        assert names.index("qf_xfm_session_end") < names.index("qf_xfm_unload_vram")
    finally:
        h_ref.destroy()

    # Also test raw object with reference_audio_pending() + close() + unload_vram() via memory_mod._unload_single_handle directly
    raw_calls: list[str] = []

    class _RawRefPending:
        device_id = 0

        def reference_audio_pending(self) -> bool:
            return True

        def end_session_if_open(self) -> None:
            raw_calls.append("session_end")

        def unload_vram(self, _req: int = capi.QF_UINT64_MAX) -> int:
            raw_calls.append("unload_vram")
            return 123

        def destroy(self) -> None:
            raw_calls.append("destroy")

    assert quantfunc.unload_vram(_RawRefPending(), mode="release_all") == 123
    assert raw_calls == ["session_end", "unload_vram"]

    # (b) Real handle._shutdown_all_handles() dispatch invokes FastClipEncoder._destroy_for_shutdown() -> qf_clip_destroy once
    destroyed_clip: list[int] = []

    class _MinClipLib:
        def qf_clip_destroy(self, h: Any) -> None:
            destroyed_clip.append(int(h.value if hasattr(h, "value") else h))

    clip_obj = object.__new__(clip_mod.FastClipEncoder)
    clip_obj._lib = _MinClipLib()
    clip_obj._handle = ctypes.c_void_p(0x9999)
    clip_obj._device_id = 0
    clip_obj._unload_after_encode = False
    clip_obj._lock = threading.RLock()

    with handle_mod._LIVE_HANDLES_LOCK:
        saved_live = list(handle_mod._LIVE_HANDLES)
        saved_pending = list(handle_mod._REFERENCE_AUDIO_PENDING_OWNERS)
        handle_mod._LIVE_HANDLES.clear()
        handle_mod._REFERENCE_AUDIO_PENDING_OWNERS.clear()
    try:
        handle_mod.register_live_handle(clip_obj)
        assert clip_obj in handle_mod.iter_live_handles()
        handle_mod._shutdown_all_handles()
        assert destroyed_clip == [0x9999]
        assert clip_obj._handle is None
        assert clip_obj not in handle_mod.iter_live_handles()
        # Idempotent second _shutdown_all_handles() call
        handle_mod._shutdown_all_handles()
        assert destroyed_clip == [0x9999]

        # U27c (M14-a) mutation: removing FastClipEncoder._destroy_for_shutdown fails shutdown cleanup -> RED
        destroyed_mut: list[int] = []

        class _MutClipLib:
            def qf_clip_destroy(self, h: Any) -> None:
                destroyed_mut.append(int(h.value if hasattr(h, "value") else h))

        class _NoShutdownClip(clip_mod.FastClipEncoder):
            _destroy_for_shutdown = None  # type: ignore[assignment]

        clip_mut = object.__new__(_NoShutdownClip)
        clip_mut._lib = _MutClipLib()
        clip_mut._handle = ctypes.c_void_p(0x999A)
        clip_mut._device_id = 0
        clip_mut._unload_after_encode = False
        clip_mut._lock = threading.RLock()
        handle_mod.register_live_handle(clip_mut)
        handle_mod._shutdown_all_handles()
        with pytest.raises(AssertionError):
            assert destroyed_mut == [0x999A]
        handle_mod.discard_live_handle(clip_mut)
        clip_mut._handle = None
    finally:
        with handle_mod._LIVE_HANDLES_LOCK:
            handle_mod._LIVE_HANDLES.clear()
            handle_mod._REFERENCE_AUDIO_PENDING_OWNERS.clear()
            for item in saved_live:
                handle_mod._LIVE_HANDLES.add(item)
            for item in saved_pending:
                handle_mod._REFERENCE_AUDIO_PENDING_OWNERS.add(item)

    # (c) iter_live_handles() obeys _REGISTRY_SNAPSHOT_DEPTH / _DEFERRED_REG_DISCARDS protocol
    class _WeakDummy:
        def __init__(self, name: str) -> None:
            self.name = name

    dummy_a = _WeakDummy("a")
    dummy_b = _WeakDummy("b")
    handle_mod.register_live_handle(dummy_a)
    handle_mod.register_live_handle(dummy_b)
    try:
        with handle_mod._LIVE_HANDLES_LOCK:
            handle_mod._REGISTRY_SNAPSHOT_DEPTH += 1
        try:
            # While snapshot depth > 0, discard_live_handle defers removal
            handle_mod.discard_live_handle(dummy_a)
            assert any(entry[0] is dummy_a for entry in handle_mod._DEFERRED_REG_DISCARDS)
            snap = handle_mod.iter_live_handles()
            assert dummy_b in snap
        finally:
            with handle_mod._LIVE_HANDLES_LOCK:
                handle_mod._REGISTRY_SNAPSHOT_DEPTH -= 1
                if handle_mod._REGISTRY_SNAPSHOT_DEPTH == 0 and handle_mod._DEFERRED_REG_DISCARDS:
                    handle_mod._apply_registry_discards_locked(handle_mod._DEFERRED_REG_DISCARDS)
                    handle_mod._DEFERRED_REG_DISCARDS.clear()
        assert dummy_a not in handle_mod.iter_live_handles()
    finally:
        handle_mod.discard_live_handle(dummy_a)
        handle_mod.discard_live_handle(dummy_b)

    # (d) Pure-Python import of quantfunc.core.memory with torch blocked (sys.modules["torch"] = None)
    repo_root = Path(__file__).resolve().parent.parent
    code = (
        "import sys\n"
        "sys.modules['torch'] = None\n"
        f"sys.path.insert(0, {str(repo_root)!r})\n"
        "import quantfunc.core.memory as m\n"
        "class _H:\n"
        "    def unload_vram(self, req=None): return 42\n"
        "assert m.unload_vram(_H()) == 42\n"
        "print('OK_NO_TORCH')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}"
    assert "OK_NO_TORCH" in proc.stdout

    # (e) Raw QFEngineHandle with active session via BOTH unload_vram(raw) and unload_vram() (target=None) -> 0 QF_ERR_BUSY
    lib_raw1 = _BusyAwareQFLib()
    lib_raw1._live_xfms[0x3001] = {"model_arch": "wan", "device_id": 0}
    raw1 = handle_mod.QFEngineHandle(lib_raw1, ctypes.c_void_p(0x3001), device_id=0)
    _open_sess(raw1)
    try:
        freed1 = quantfunc.unload_vram(raw1)
        assert freed1 == 512 * 1024 * 1024
        ev1 = [e[0] for e in lib_raw1.events]
        assert ev1.index("qf_xfm_session_end") < ev1.index("qf_xfm_unload_vram")
    finally:
        raw1.destroy()

    lib_raw2 = _BusyAwareQFLib()
    lib_raw2._live_xfms[0x3002] = {"model_arch": "wan", "device_id": 0}
    raw2 = handle_mod.QFEngineHandle(lib_raw2, ctypes.c_void_p(0x3002), device_id=0)
    _open_sess(raw2)
    try:
        freed2 = quantfunc.unload_vram()
        assert freed2 >= 512 * 1024 * 1024
        ev2 = [e[0] for e in lib_raw2.events]
        assert ev2.index("qf_xfm_session_end") < ev2.index("qf_xfm_unload_vram")
    finally:
        raw2.destroy()

    # U27c (M14-b) mutation: skipping _close_open_session_before_unload in _unload_single_target hits QF_ERR_BUSY -> RED
    src = textwrap.dedent(inspect.getsource(memory_mod._unload_single_target))
    mut_src = src.replace("_close_open_session_before_unload(obj)", "True", 1)
    assert mut_src != src
    ns_mut: dict[str, Any] = {}
    exec(mut_src, memory_mod.__dict__, ns_mut)
    lib_mut = _BusyAwareQFLib()
    lib_mut._live_xfms[0x3003] = {"model_arch": "wan", "device_id": 0}
    raw_mut = handle_mod.QFEngineHandle(lib_mut, ctypes.c_void_p(0x3003), device_id=0)
    _open_sess(raw_mut)
    try:
        with pytest.raises(errors.QuantFuncError, match="BUSY"):
            ns_mut["_unload_single_target"](raw_mut, req_bytes=capi.QF_UINT64_MAX, mode="offload_to_ram")
    finally:
        raw_mut.end_session_if_open()
        raw_mut.destroy()

    # U27c (M14-c) mutation: removing _is_reference_audio_pending(obj) guard destroys pending ref-audio handle -> RED
    mut_ref_src = src.replace("pending = _is_reference_audio_pending(obj)", "pending = False", 1)
    assert mut_ref_src != src
    ns_ref_mut: dict[str, Any] = {}
    exec(mut_ref_src, memory_mod.__dict__, ns_ref_mut)
    raw_calls_mut: list[str] = []

    class _PendingProbe:
        def reference_audio_pending(self) -> bool:
            return True

        def end_session_if_open(self) -> tuple[bool, bool]:
            raw_calls_mut.append("session_end")
            return (True, True)

        def unload_vram(self, _req: int = capi.QF_UINT64_MAX) -> int:
            raw_calls_mut.append("unload_vram")
            return 10

        def destroy(self) -> None:
            raw_calls_mut.append("destroy")

    ns_ref_mut["_unload_single_target"](_PendingProbe(), req_bytes=capi.QF_UINT64_MAX, mode="release_all")
    with pytest.raises(AssertionError):
        assert "destroy" not in raw_calls_mut


# ── U29 & U30 (M10): QuantFuncBaseTransformer.unload_vram ────────────────────


def test_u29_u30_m10_base_transformer_unload_vram_order_and_mutation(tmp_path: Path) -> None:
    """U29 + U30 (M10): BaseTransformer.unload_vram closes active session BEFORE qf_xfm_unload_vram + M10 mutation."""
    ckpt = _write_wan_ckpt(tmp_path / "base_unload.safetensors")
    lib = _BusyAwareQFLib()
    m = wan_mod.QuantFuncWanTransformer3DModel.from_pretrained(ckpt, lib=lib, device_id=0)
    try:
        _open_sess(m._handle)
        freed = m.unload_vram()
        assert freed == 512 * 1024 * 1024
        ev = [e[0] for e in lib.events]
        assert ev.index("qf_xfm_session_end") < ev.index("qf_xfm_unload_vram")
        assert "qf_xfm_destroy" not in ev

        # Dim 2 DEFECT 5: real QuantFuncBaseTransformer reference_audio_pending()==True & exception fail-closed
        _open_sess(m._handle)
        m._handle.retain_reference_audio(object())
        lib.events.clear()
        freed_pending = m.unload_vram(mode="release_all")
        assert freed_pending == 0 or freed_pending == lib.resident_bytes or ("qf_xfm_unload_vram", capi.QF_UINT64_MAX) in lib.events
        assert ("qf_xfm_destroy", None) not in lib.events
        assert m._handle is not None and m._handle.xfm is not None
        assert ("qf_xfm_unload_vram", capi.QF_UINT64_MAX) in lib.events

        # Raising reference_audio_pending() fails closed (downgrades to offload_to_ram, never destroys)
        _open_sess(m._handle)
        lib.events.clear()
        orig_ref_fn = m._handle.reference_audio_pending
        m._handle.reference_audio_pending = lambda: (_ for _ in ()).throw(RuntimeError("probe fail"))  # type: ignore[method-assign]
        try:
            m.unload_vram(mode="release_all")
            assert ("qf_xfm_destroy", None) not in lib.events
            assert ("qf_xfm_unload_vram", capi.QF_UINT64_MAX) in lib.events

            # Real BaseTransformer._abort_session_on_error OOM skips unload_vram when reference_audio_pending raises or is True
            lib.events.clear()
            m._abort_session_on_error(exc=errors.OutOfMemoryError("oom"))
            assert not any(e[0] == "qf_xfm_unload_vram" for e in lib.events)

            m._handle.reference_audio_pending = lambda: True  # type: ignore[method-assign]
            lib.events.clear()
            m._abort_session_on_error(exc=errors.OutOfMemoryError("oom"))
            assert not any(e[0] == "qf_xfm_unload_vram" for e in lib.events)
        finally:
            m._handle.reference_audio_pending = orig_ref_fn  # type: ignore[method-assign]
            m._handle.reference_audio_copy_completed()

        # release_all destroys handle when reference_audio_pending is False
        _open_sess(m._handle)
        m.unload_vram(mode="release_all")
        assert ("qf_xfm_destroy", None) in lib.events
    finally:
        m.close()

    # M10 mutation: dropping self._end_session_if_open() before self._handle.unload_vram triggers QF_ERR_BUSY
    src = textwrap.dedent(inspect.getsource(base_mod.QuantFuncBaseTransformer.unload_vram))
    mut_src = src.replace("self._end_session_if_open()", "(False, True)", 1)
    assert mut_src != src
    ns_mut: dict[str, Any] = {}
    exec(mut_src, base_mod.__dict__, ns_mut)
    lib_m = _BusyAwareQFLib()
    m_mut = wan_mod.QuantFuncWanTransformer3DModel.from_pretrained(ckpt, lib=lib_m, device_id=0)
    try:
        _open_sess(m_mut._handle)
        with pytest.raises(errors.QuantFuncError, match="BUSY"):
            ns_mut["unload_vram"](m_mut)
    finally:
        m_mut.close()


# ── U31 & U32 (M11): FastClipEncoder.encode try...finally unload ─────────────


def test_u31_u32_m11_fast_clip_encode_finally_and_no_exception_masking(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """U31 + U32 (M11): FastClipEncoder.encode unloads in finally on error/OOM without masking original exception + M11 mutation."""
    from tests.test_fast_clip import _MockClipLib

    class _FaultClipLib(_MockClipLib):
        def __init__(self) -> None:
            super().__init__()
            self.fail_encode_code: int | None = None
            self.fail_unload_code: int | None = None
            self.unload_reqs: list[int] = []

        def qf_clip_encode(self, clip: Any, params_ptr: Any) -> int:
            if self.fail_encode_code is not None:
                self.last_error_msg = b"injected encode fault"
                return self.fail_encode_code
            return super().qf_clip_encode(clip, params_ptr)

        def qf_clip_unload_vram(self, _clip: Any, out_freed: Any = None) -> int:
            self.unload_calls += 1
            if self.fail_unload_code is not None:
                self.last_error_msg = b"injected unload fault"
                return self.fail_unload_code
            if out_freed is not None:
                out_freed._obj.value = self.resident_bytes
            return capi.QF_OK

        def qf_clip_resident_vram_bytes(self, _clip: Any, out_bytes: Any) -> int:
            out_bytes._obj.value = self.resident_bytes
            return capi.QF_OK

    lib = _FaultClipLib()
    weights = tmp_path / "clip.safetensors"
    weights.write_bytes(b"clip")
    monkeypatch.setattr(loader, "load_lib", lambda **_kw: lib)
    monkeypatch.setattr(loader, "has_native_clip_api", lambda _l: True)
    monkeypatch.setattr(loader, "bind_optional_clip", lambda _l: True)

    enc = clip_mod.FastClipEncoder.from_pretrained(weights, unload_after_encode=True, device_id=0)
    try:
        ids = torch.tensor([[1, 2, 3]], dtype=torch.int32)

        # (1) Encode raises RuntimeError/QuantFuncError -> finally STILL runs unload_vram
        lib.fail_encode_code = capi.QF_ERR_INTERNAL
        lib.unload_calls = 0
        with pytest.raises(errors.QuantFuncError, match="injected encode fault"):
            enc.encode(ids)
        assert lib.unload_calls == 1

        # (2) Both encode AND unload fail -> original encode exception is NEVER masked!
        lib.fail_encode_code = capi.QF_ERR_OOM
        lib.fail_unload_code = capi.QF_ERR_INTERNAL
        lib.unload_calls = 0
        with pytest.raises(errors.OutOfMemoryError, match="injected encode fault"):
            enc.encode(ids)
        assert lib.unload_calls == 1

        # (3) Normal encode succeeds, unload fails -> unload error propagates (NOT swallowed)
        lib.fail_encode_code = None
        lib.fail_unload_code = capi.QF_ERR_INTERNAL
        lib.unload_calls = 0
        with pytest.raises(errors.QuantFuncError, match="injected unload fault"):
            enc.encode(ids)
        assert lib.unload_calls == 1

        # (4) unload_after_encode=False + OOM -> still unloads VRAM without masking OOM
        lib.fail_encode_code = capi.QF_ERR_OOM
        lib.fail_unload_code = None
        lib.unload_calls = 0
        with pytest.raises(errors.OutOfMemoryError):
            enc.encode(ids, unload_after_encode=False)
        assert lib.unload_calls == 1

        assert not hasattr(enc, "_sys"), "dead attribute _sys must be removed"

        # (5) M11 mutation: reverting try...finally causes unload NOT to run when encode fails -> RED
        src = textwrap.dedent(inspect.getsource(clip_mod.FastClipEncoder.encode))
        mut_src = src.replace("if (should_unload or is_oom) and self._handle is not None:", "if False:", 1)
        assert mut_src != src
        ns_mut: dict[str, Any] = {}
        exec(mut_src, clip_mod.__dict__, ns_mut)
        lib.fail_encode_code = capi.QF_ERR_INTERNAL
        lib.fail_unload_code = None
        lib.unload_calls = 0
        with pytest.raises(errors.QuantFuncError):
            ns_mut["encode"](enc, ids)
        with pytest.raises(AssertionError):
            assert lib.unload_calls == 1
    finally:
        enc.close()

    # Dim 4 DEFECT 3: FastClipEncoder RLock prevents qf_clip_destroy from overlapping active encode()/unload_vram()
    clip_race_errors: list[str] = []

    class _ConcurrentClipLib(_MockClipLib):
        def __init__(self) -> None:
            super().__init__()
            self._state_lock = threading.Lock()
            self._active_ops = 0
            self._destroyed = False

        def qf_clip_encode(self, clip: Any, params_ptr: Any) -> int:
            with self._state_lock:
                if self._destroyed:
                    clip_race_errors.append("encode after destroy")
                self._active_ops += 1
            time.sleep(0.002)
            res = super().qf_clip_encode(clip, params_ptr)
            with self._state_lock:
                if self._destroyed:
                    clip_race_errors.append("destroyed during encode")
                self._active_ops -= 1
            return res

        def qf_clip_unload_vram(self, _clip: Any, out_freed: Any = None) -> int:
            with self._state_lock:
                if self._destroyed:
                    clip_race_errors.append("unload after destroy")
                self._active_ops += 1
            time.sleep(0.001)
            if out_freed is not None:
                out_freed._obj.value = 16
            with self._state_lock:
                if self._destroyed:
                    clip_race_errors.append("destroyed during unload")
                self._active_ops -= 1
            return capi.QF_OK

        def qf_clip_destroy(self, clip: Any) -> None:
            with self._state_lock:
                if self._active_ops > 0:
                    clip_race_errors.append(f"destroy overlapped active op ({self._active_ops})")
                self._destroyed = True
            super().qf_clip_destroy(clip)

    clib = _ConcurrentClipLib()
    monkeypatch.setattr(loader, "load_lib", lambda **_kw: clib)
    c_enc = clip_mod.FastClipEncoder.from_pretrained(weights, unload_after_encode=True, device_id=0)
    ids_c = torch.tensor([[1, 2, 3]], dtype=torch.int32)
    b_clip = threading.Barrier(2)

    def _run_enc() -> None:
        b_clip.wait()
        try:
            c_enc.encode(ids_c)
        except RuntimeError:
            pass

    def _run_close() -> None:
        b_clip.wait()
        time.sleep(0.0005)
        c_enc.close()

    te1 = threading.Thread(target=_run_enc)
    te2 = threading.Thread(target=_run_close)
    te1.start()
    te2.start()
    te1.join(timeout=5.0)
    te2.join(timeout=5.0)
    assert not te1.is_alive() and not te2.is_alive()
    assert clip_race_errors == [], f"FastClipEncoder concurrency races: {clip_race_errors}"
    assert c_enc.is_closed is True


# ── U33: OOM recovery zero cross-run poisoning (Transformer + H3 VAE + VAE) ──


def test_u33_oom_recovery_zero_cross_run_poisoning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """U33: OOM on Transformer, MiniMaxH3VideoVAE, QuantFuncVAE & QuantFuncAudioVAE cleans up so 2nd run succeeds."""
    # (1) QuantFuncBaseTransformer: OOM during step -> session ended, unload_vram(QF_UINT64_MAX), 2nd forward succeeds
    ckpt = _write_wan_ckpt(tmp_path / "oom_wan.safetensors")
    lib_xfm = _BusyAwareQFLib()
    m = wan_mod.QuantFuncWanTransformer3DModel.from_pretrained(ckpt, lib=lib_xfm, device_id=0, torch_dtype=torch.float32)
    try:
        x = torch.randn(1, 16, 1, 4, 4, dtype=torch.float32)
        ctx = torch.randn(1, 8, 4096, dtype=torch.float32)
        lib_xfm.fail_step_oom_once = True
        with pytest.raises(errors.OutOfMemoryError):
            m(x, timestep=torch.tensor([500.0]), encoder_hidden_states=ctx)
        assert lib_xfm.session_open is False
        assert ("qf_xfm_unload_vram", capi.QF_UINT64_MAX) in lib_xfm.events

        # 2nd call succeeds with zero stale session poisoning
        out2 = m(x, timestep=torch.tensor([400.0]), encoder_hidden_states=ctx)
        assert out2.sample.shape == x.shape

        # Also non-OOM fault during session_begin -> calls unload_vram(0), OOM during session_begin -> unload_vram(QF_UINT64_MAX), 2nd call succeeds
        m.end_session_if_open()
        lib_xfm.events.clear()
        lib_xfm.fail_session_begin_code_once = capi.QF_ERR_INTERNAL
        with pytest.raises(errors.QuantFuncError):
            m(x, timestep=torch.tensor([350.0]), encoder_hidden_states=ctx)
        assert ("qf_xfm_unload_vram", 0) in lib_xfm.events

        lib_xfm.events.clear()
        lib_xfm.fail_session_begin_code_once = capi.QF_ERR_OOM
        with pytest.raises(errors.OutOfMemoryError):
            m(x, timestep=torch.tensor([300.0]), encoder_hidden_states=ctx)
        assert ("qf_xfm_unload_vram", capi.QF_UINT64_MAX) in lib_xfm.events
        out3 = m(x, timestep=torch.tensor([200.0]), encoder_hidden_states=ctx)
        assert out3.sample.shape == x.shape
    finally:
        m.close()

    # (2) QuantFuncMiniMaxH3VideoVAE: OOM during _decode_native -> unload_vram(QF_UINT64_MAX), 2nd decode succeeds
    from tests.test_minimax_h3_vae_native import _build_synthetic_vae_checkpoint, _H3EncodeMockVaeLib

    sol_ckpt, _ = _build_synthetic_vae_checkpoint(
        tmp_path / "oom_h3_vae.safetensors",
        arch="sol",
        num_layers=1,
        dim=64,
        heads=1,
        ffn_dim=128,
        quant="int8_convrot",
        convrot_groupsize=64,
    )

    class _OomH3VaeLib(_H3EncodeMockVaeLib):
        def __init__(self) -> None:
            super().__init__(latent_channels=24)
            self.fail_decode_oom_once = True
            self.unload_reqs: list[int] = []

        def _impl_vae_decode(self, h: Any, p: Any) -> int:
            if self.fail_decode_oom_once:
                self.fail_decode_oom_once = False
                return self._fail(capi.QF_ERR_OOM, "VAE OOM")
            return super()._impl_vae_decode(h, p)

        def _impl_vae_unload_vram(self, h: Any, req: int, out_freed: Any) -> int:
            self.unload_reqs.append(int(req))
            return super()._impl_vae_unload_vram(h, req, out_freed)

    lib_h3v = _OomH3VaeLib()
    loader._bind(lib_h3v)
    monkeypatch.delenv("QF_VAE_BACKEND", raising=False)
    monkeypatch.setattr(h3_vae_mod, "load_lib", lambda **_kw: lib_h3v)
    v_h3 = h3_vae_mod.QuantFuncMiniMaxH3VideoVAE.from_pretrained(sol_ckpt, device="cuda", dtype="fp16", lazy=False)
    try:
        z = torch.zeros((1, 24, 1, 2, 2), dtype=torch.float16)
        with pytest.raises(errors.OutOfMemoryError):
            v_h3.decode(z)
        assert capi.QF_UINT64_MAX in lib_h3v.unload_reqs
        # 2nd decode succeeds cleanly
        dec = v_h3.decode(z).sample
        assert dec.shape == (1, 3, 1, 32, 32)
    finally:
        v_h3.close()

    # (3) QuantFuncVAE & QuantFuncAudioVAE: OOM during decode triggers unload_vram(QF_UINT64_MAX) & 2nd call succeeds
    unload_calls_v: list[int] = []
    decode_calls_v = 0

    class _StubVaeHandle:
        device_id = 0
        lib = SimpleNamespace()
        vae = ctypes.c_void_p(0x7001)

        def _require_live(self, _caller: str) -> None:
            pass

        def new_decode_params(self) -> Any:
            return capi.QFVaeDecodeParams(struct_size=ctypes.sizeof(capi.QFVaeDecodeParams))

        def query_output_shape(self, _params: Any) -> tuple[tuple[int, ...], int]:
            return (1, 3, 1, 16, 16), 1 * 3 * 1 * 16 * 16 * 2

        def decode(self, _params: Any) -> None:
            nonlocal decode_calls_v
            decode_calls_v += 1
            if decode_calls_v == 1:
                raise errors.OutOfMemoryError("stub vae oom")

        def unload_vram(self, req: int = capi.QF_UINT64_MAX) -> int:
            unload_calls_v.append(int(req))
            return 2048

        def resident_vram_bytes(self) -> int:
            return 2048

        def destroy(self) -> None:
            self.vae = None

    v_info = vae_mod.FastVAECheckpointInfo(
        path=tmp_path / "wan_vae.safetensors",
        family="wan_causal_3d",
        arch="wan21_causal3d",
        key_style="wan21",
        latent_channels=16,
        in_channels=3,
        out_channels=3,
        spatial_compression_ratio=8,
        temporal_compression_ratio=4,
        latent_dim=5,
        is_video=True,
        truncates_unaligned_video_frames=False,
        pad_channel_value=None,
        has_encoder=True,
        has_bn=False,
        has_quant_conv=False,
        has_post_quant_conv=False,
        patch_size=1,
        temporal_kernel=3,
        quant="dense",
        checkpoint_dtype="F16",
    )
    qvae = vae_mod.QuantFuncVAE(
        v_info,
        native_handle=_StubVaeHandle(),  # type: ignore[arg-type]
        compute_dtype=torch.float16,
        device=torch.device("cuda", 0),
    )
    z_v = torch.zeros((1, 16, 1, 2, 2), dtype=torch.float16)
    with pytest.raises(errors.OutOfMemoryError):
        qvae._decode_native(z_v, caller="decode")
    assert capi.QF_UINT64_MAX in unload_calls_v
    out_v = qvae._decode_native(z_v, caller="decode")
    assert tuple(out_v.shape) == (1, 3, 1, 16, 16)

    # QuantFuncAudioVAE OOM cleanup + unload_vram
    unload_calls_a: list[int] = []
    decode_calls_a = 0

    class _StubAudioHandle:
        device_id = 0
        lib = SimpleNamespace()
        audio_vae = ctypes.c_void_p(0x7002)

        def query_info(self) -> Any:
            return SimpleNamespace(
                output_sample_rate=16000,
                input_sample_rate=16000,
                mel_hop_length=160,
                latent_downsample_factor=4,
                latent_channels=8,
                latent_freq_bins=16,
            )

        def new_decode_ex_params(self) -> Any:
            return capi.QFAudioVaeDecodeExParams(struct_size=ctypes.sizeof(capi.QFAudioVaeDecodeExParams))

        def query_output_shape(self, _params: Any) -> tuple[int, int, int]:
            return 2, 160, 2 * 160 * 4

        def decode_ex(self, _params: Any) -> None:
            nonlocal decode_calls_a
            decode_calls_a += 1
            if decode_calls_a == 1:
                raise errors.OutOfMemoryError("stub audio oom")

        def unload_vram(self, req: int = capi.QF_UINT64_MAX) -> int:
            unload_calls_a.append(int(req))
            return 512

        def resident_vram_bytes(self) -> int:
            return 512

        def destroy(self) -> None:
            self.audio_vae = None

    a_info = vae_mod.FastVAECheckpointInfo(
        path=tmp_path / "ltx_audio.safetensors",
        family="ltx25_audio",
        arch="ltx25_audio_vae",
        key_style="ltx25",
        latent_channels=8,
        in_channels=2,
        out_channels=2,
        spatial_compression_ratio=4,
        temporal_compression_ratio=1,
        latent_dim=4,
        is_video=False,
        truncates_unaligned_video_frames=False,
        pad_channel_value=None,
        has_encoder=True,
        has_bn=False,
        has_quant_conv=False,
        has_post_quant_conv=False,
        patch_size=1,
        temporal_kernel=1,
        quant="dense",
        checkpoint_dtype="F32",
    )
    avae = vae_mod.QuantFuncAudioVAE(
        a_info,
        native_handle=_StubAudioHandle(),  # type: ignore[arg-type]
        compute_dtype=torch.float32,
        device=torch.device("cpu"),
    )
    assert avae.resident_vram_bytes() == 512
    assert avae.unload_vram() == 512
    z_a = torch.zeros((1, 8, 2, 16), dtype=torch.float32)
    with pytest.raises(errors.OutOfMemoryError):
        avae.decode(z_a)
    assert capi.QF_UINT64_MAX in unload_calls_a
    out_a = avae.decode(z_a)
    assert out_a is not None
    # Dim 4 DEFECT 4: QuantFuncAudioVAE.close() clears self._handle = None and is idempotent
    avae.close()
    assert avae._handle is None
    avae.close()
    assert avae.resident_vram_bytes() == 0
    assert avae.unload_vram() == 0


# ── U34: VSR & PSSR unload_vram (offload_to_ram & release_all) ───────────────


def test_u34_vsr_and_pssr_unload_vram() -> None:
    """U34: QuantFuncVsrTransformerBase (_xfm_ctx/_vae_ctx) & QuantFuncPSSRTransformer3DModel (_handle/_slot_states) unload_vram."""
    # (1) VSR base (_xfm_ctx and _vae_ctx are native wrapper handles)
    vsr_events: list[tuple[str, str, Any]] = []

    class _StubVsrCtx:
        def __init__(self, tag: str, *, device_id: int = 0) -> None:
            self.tag = tag
            self.device_id = device_id
            self.res = 100
            self.pending_mode: Any = False
            self.fail_unload = False

        def reference_audio_pending(self) -> bool:
            if isinstance(self.pending_mode, BaseException):
                raise self.pending_mode
            return bool(self.pending_mode)

        def resident_vram_bytes(self) -> int:
            return self.res

        def end_session_if_open(self) -> tuple[bool, bool]:
            vsr_events.append(("end_session", self.tag, None))
            return (True, True)

        def unload_vram(self, req: int = capi.QF_UINT64_MAX) -> int:
            vsr_events.append(("unload", self.tag, int(req)))
            if self.fail_unload:
                raise RuntimeError(f"{self.tag} unload failed")
            freed = self.res
            self.res = 0
            return freed

        def destroy(self) -> None:
            vsr_events.append(("destroy", self.tag, None))

    vsr_obj = object.__new__(vsr_mod.QuantFuncSeedVR2Transformer)
    vsr_obj._primary_device = 0  # Matches real QuantFuncVsrTransformerBase.__init__!
    vsr_obj._xfm_ctx = _StubVsrCtx("xfm", device_id=0)
    vsr_obj._vae_ctx = _StubVsrCtx("vae", device_id=1)

    # Dim 4 DEFECT 2(c) & R2 Dim 4 DEFECT #1: cross-GPU VSR with _primary_device=0 MUST NOT skip dev=1 _vae_ctx!
    assert quantfunc.unload_vram(vsr_obj, device_id=1) == 100
    assert ("unload", "vae", capi.QF_UINT64_MAX) in vsr_events
    assert not any(e[1] == "xfm" for e in vsr_events)
    assert vsr_obj._xfm_ctx.res == 100 and vsr_obj._vae_ctx.res == 0

    vsr_events.clear()
    vsr_obj._vae_ctx.res = 100
    assert quantfunc.unload_vram(vsr_obj, device_id=0) == 100
    assert ("unload", "xfm", capi.QF_UINT64_MAX) in vsr_events
    assert not any(e[1] == "vae" for e in vsr_events)
    assert vsr_obj._xfm_ctx.res == 0 and vsr_obj._vae_ctx.res == 100

    vsr_events.clear()
    assert quantfunc.unload_vram(vsr_obj, device_id=2) == 0
    assert vsr_events == []

    # Duck-typed _VsrLike without device_id parameter on unload_vram still filters per-component via memory.unload_vram
    duck_calls: list[str] = []

    class _DuckCtx:
        def __init__(self, tag: str, dev: int) -> None:
            self.tag = tag
            self.device_id = dev

        def unload_vram(self, _req: int = capi.QF_UINT64_MAX) -> int:
            duck_calls.append(self.tag)
            return 50

    class _DuckVsr:
        def __init__(self) -> None:
            self._xfm_ctx = _DuckCtx("xfm", 0)
            self._vae_ctx = _DuckCtx("vae", 1)

        def unload_vram(self, _req: int | None = None) -> int:
            return self._xfm_ctx.unload_vram() + self._vae_ctx.unload_vram()

    assert quantfunc.unload_vram(_DuckVsr(), device_id=1) == 50
    assert duck_calls == ["vae"]
    duck_calls.clear()
    assert quantfunc.unload_vram(_DuckVsr(), device_id=0) == 50
    assert duck_calls == ["xfm"]

    # Dim 2 DEFECT 5: real VSR reference_audio_pending()==True and raising exception fail-closed in release_all
    vsr_events.clear()
    vsr_obj._xfm_ctx.res = 100
    vsr_obj._vae_ctx.res = 100
    vsr_obj._xfm_ctx.pending_mode = True
    assert vsr_obj.unload_vram(mode="release_all") == 200
    assert not any(e[0] == "destroy" for e in vsr_events)
    assert vsr_obj._xfm_ctx is not None and vsr_obj._vae_ctx is not None

    vsr_events.clear()
    vsr_obj._xfm_ctx.res = 100
    vsr_obj._vae_ctx.res = 100
    vsr_obj._xfm_ctx.pending_mode = RuntimeError("ref probe boom")
    assert vsr_obj.unload_vram(mode="release_all") == 200
    assert not any(e[0] == "destroy" for e in vsr_events)
    vsr_obj._xfm_ctx.pending_mode = False

    # Dim 4 DEFECT 2(d): first component unload_vram error does NOT skip second component
    vsr_events.clear()
    vsr_obj._xfm_ctx.res = 100
    vsr_obj._vae_ctx.res = 100
    vsr_obj._xfm_ctx.fail_unload = True
    with pytest.raises(RuntimeError, match="xfm unload failed"):
        vsr_obj.unload_vram()
    assert ("unload", "vae", capi.QF_UINT64_MAX) in vsr_events
    assert vsr_obj._vae_ctx.res == 0
    vsr_obj._xfm_ctx.fail_unload = False

    # Full offload + single-device release_all + remaining release_all
    vsr_events.clear()
    vsr_obj._xfm_ctx.res = 100
    vsr_obj._vae_ctx.res = 100
    assert vsr_obj.resident_vram_bytes() == 200
    freed_vsr = vsr_obj.unload_vram()
    assert freed_vsr == 200
    assert ("end_session", "xfm", None) in vsr_events
    assert ("unload", "xfm", capi.QF_UINT64_MAX) in vsr_events
    assert ("unload", "vae", capi.QF_UINT64_MAX) in vsr_events
    assert vsr_obj._xfm_ctx is not None and vsr_obj._vae_ctx is not None

    vsr_obj._vae_ctx.res = 75
    assert vsr_obj.unload_vram(mode="release_all", device_id=1) == 75
    assert vsr_obj._vae_ctx is None and vsr_obj._xfm_ctx is not None
    assert ("destroy", "vae", None) in vsr_events
    assert ("destroy", "xfm", None) not in vsr_events

    vsr_obj.unload_vram(mode="release_all")
    assert vsr_obj._xfm_ctx is None and vsr_obj._vae_ctx is None
    assert ("destroy", "xfm", None) in vsr_events

    # (2) PSSR (uses self._handle, self._slot_states, end_session(), close())
    lib_pssr = _BusyAwareQFLib()
    lib_pssr._live_xfms[0x6001] = {"model_arch": "pssr", "device_id": 0}
    h_pssr = handle_mod.QFEngineHandle(lib_pssr, ctypes.c_void_p(0x6001), device_id=0)
    _open_sess(h_pssr)

    pssr_obj = object.__new__(pssr_mod.QuantFuncPSSRTransformer3DModel)
    torch.nn.Module.__init__(pssr_obj)
    pssr_obj._handle = h_pssr
    pssr_obj._lib = lib_pssr
    pssr_obj._slot_states = {0: SimpleNamespace(active=True)}
    pssr_obj._closed = False
    pssr_obj._session_options = {}

    freed_pssr = pssr_obj.unload_vram()
    assert freed_pssr == 512 * 1024 * 1024
    assert pssr_obj._slot_states == {}
    ev_p = [e[0] for e in lib_pssr.events]
    assert ev_p.index("qf_xfm_session_end") < ev_p.index("qf_xfm_unload_vram")
    assert "qf_xfm_destroy" not in ev_p

    # Dim 2 DEFECT 5: real PSSR reference_audio_pending()==True & raising exception fail-closed in release_all
    _open_sess(h_pssr)
    h_pssr.retain_reference_audio(object())
    pssr_obj._slot_states = {0: SimpleNamespace(active=True)}
    lib_pssr.events.clear()
    pssr_obj.unload_vram(mode="release_all")
    assert ("qf_xfm_destroy", None) not in lib_pssr.events
    assert pssr_obj._handle is not None and pssr_obj._slot_states == {}
    assert ("qf_xfm_unload_vram", capi.QF_UINT64_MAX) in lib_pssr.events

    _open_sess(h_pssr)
    lib_pssr.events.clear()
    orig_p_ref = h_pssr.reference_audio_pending
    h_pssr.reference_audio_pending = lambda: (_ for _ in ()).throw(RuntimeError("pssr ref boom"))  # type: ignore[method-assign]
    try:
        pssr_obj.unload_vram(mode="release_all")
        assert ("qf_xfm_destroy", None) not in lib_pssr.events
        assert ("qf_xfm_unload_vram", capi.QF_UINT64_MAX) in lib_pssr.events
    finally:
        h_pssr.reference_audio_pending = orig_p_ref  # type: ignore[method-assign]
        h_pssr.reference_audio_copy_completed()

    pssr_obj.unload_vram(mode="release_all")
    assert ("qf_xfm_destroy", None) in lib_pssr.events


def test_u34b_fast_clip_adapter_end_session_fail_closed_and_wan_router_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """DEFECT-C1/C2/T1/T2: _DiffusersFastClipAdapter unload forwarding, end_session fail-closed, Wan router validation."""
    import logging

    # (1) _DiffusersFastClipAdapter forwarding (offload_to_ram / release_all / device_id / legacy / bare / mutation)
    class _SpyFastClipEncoder:
        def __init__(self, *, device_id: int = 1, resident: int = 256, offload_freed: int = 128) -> None:
            self.device_id = device_id
            self._resident = resident
            self._offload_freed = offload_freed
            self._closed = False
            self.calls: list[tuple[str, Any]] = []

        @property
        def is_closed(self) -> bool:
            return self._closed

        def resident_vram_bytes(self) -> int:
            if self._closed:
                raise RuntimeError("closed encoder")
            return self._resident

        def unload_vram(
            self,
            bytes_requested: int | None = None,
            *,
            mode: str = "offload_to_ram",
        ) -> int:
            self.calls.append(("unload_vram", (bytes_requested, mode)))
            if mode == "release_all":
                before = self._resident
                self.close()
                return before
            if bytes_requested == 0:
                return 0
            return self._offload_freed

        def close(self) -> None:
            self.calls.append(("close", None))
            self._closed = True
            self._resident = 0

    enc = _SpyFastClipEncoder(device_id=1, resident=256, offload_freed=128)
    adapter = h3_pipe_mod._DiffusersFastClipAdapter(enc)
    pipe = SimpleNamespace(text_encoder=adapter)

    assert adapter.device_id == 1
    assert adapter.resident_vram_bytes() == 256

    assert quantfunc.unload_vram(pipe, mode="offload_to_ram") == 128
    assert enc.calls[-1] == ("unload_vram", (capi.QF_UINT64_MAX, "offload_to_ram"))
    assert adapter.is_closed is False

    # device_id filtering skips non-matching device and hits matching device
    enc.calls.clear()
    assert quantfunc.unload_vram(pipe, device_id=0, mode="offload_to_ram") == 0
    assert enc.calls == []
    assert quantfunc.unload_vram(pipe, device_id=1, mode="offload_to_ram") == 128
    assert enc.calls == [("unload_vram", (capi.QF_UINT64_MAX, "offload_to_ram"))]

    # Partial and zero bytes forwarding
    assert adapter.unload_vram(64, mode="offload_to_ram") == 128
    assert enc.calls[-1] == ("unload_vram", (64, "offload_to_ram"))
    assert adapter.unload_vram(0, mode="offload_to_ram") == 0
    assert enc.calls[-1] == ("unload_vram", (0, "offload_to_ram"))

    # Invalid args rejected before checking closed state
    with pytest.raises(ValueError, match="Unsupported unload_vram mode"):
        adapter.unload_vram(mode="bad")
    with pytest.raises(ValueError, match="bytes_requested"):
        adapter.unload_vram(-1)

    # release_all via top-level quantfunc.unload_vram(pipe, mode="release_all")
    assert quantfunc.unload_vram(pipe, mode="release_all") == 256
    assert ("unload_vram", (capi.QF_UINT64_MAX, "release_all")) in enc.calls
    assert adapter.is_closed is True

    # Closed adapter returns 0 safely (and still validates bad args)
    enc.calls.clear()
    assert adapter.resident_vram_bytes() == 0
    assert adapter.unload_vram() == 0
    assert enc.calls == []
    with pytest.raises(ValueError, match="Unsupported unload_vram mode"):
        adapter.unload_vram(mode="bad")

    # Legacy encoder whose unload_vram lacks mode kwarg
    legacy_calls: list[tuple[str, Any]] = []

    class _LegacyEnc:
        def __init__(self) -> None:
            self.res = 192

        def resident_vram_bytes(self) -> int:
            return self.res

        def unload_vram(self, bytes_requested: int) -> int:
            legacy_calls.append(("unload", bytes_requested))
            return 96

        def close(self) -> None:
            legacy_calls.append(("close", None))
            self.res = 0

    legacy_adapter = h3_pipe_mod._DiffusersFastClipAdapter(_LegacyEnc())
    legacy_pipe = SimpleNamespace(text_encoder=legacy_adapter)
    assert quantfunc.unload_vram(legacy_pipe, mode="offload_to_ram") == 96
    assert legacy_calls == [("unload", capi.QF_UINT64_MAX)]
    assert quantfunc.unload_vram(legacy_pipe, mode="release_all") == 192
    assert legacy_calls[-1] == ("close", None)
    assert legacy_adapter.is_closed is True

    # Bare encoder without unload_vram/resident_vram_bytes/device_id
    bare_closed: list[bool] = []
    bare_adapter = h3_pipe_mod._DiffusersFastClipAdapter(
        SimpleNamespace(close=lambda: bare_closed.append(True))
    )
    assert bare_adapter.device_id is None
    assert bare_adapter.resident_vram_bytes() == 0
    assert bare_adapter.unload_vram(mode="offload_to_ram") == 0
    assert bare_adapter.unload_vram(mode="release_all") == 0
    assert bare_closed == [True]
    assert h3_pipe_mod._DiffusersFastClipAdapter(SimpleNamespace(device_id=True)).device_id is None
    assert h3_pipe_mod._DiffusersFastClipAdapter(SimpleNamespace(device_id=-1)).device_id is None

    # Mutation (DEFECT-T1): removing adapter forwarding methods makes offload_to_ram & release_all return 0
    enc_mut = _SpyFastClipEncoder(device_id=0, resident=256, offload_freed=128)
    adapter_mut = h3_pipe_mod._DiffusersFastClipAdapter(enc_mut)
    pipe_mut = SimpleNamespace(text_encoder=adapter_mut)
    with monkeypatch.context() as mp:
        mp.delattr(h3_pipe_mod._DiffusersFastClipAdapter, "unload_vram")
        mp.delattr(h3_pipe_mod._DiffusersFastClipAdapter, "resident_vram_bytes")
        with pytest.raises(AssertionError):
            assert quantfunc.unload_vram(pipe_mut, mode="offload_to_ram") == 128
        assert enc_mut.calls == []
        with pytest.raises(AssertionError):
            assert quantfunc.unload_vram(pipe_mut, mode="release_all") == 256
        assert adapter_mut.is_closed is True

    # (2) QuantFuncBaseTransformer.unload_vram() fail-closed when _end_session_if_open() fails
    ckpt = _write_wan_ckpt(tmp_path / "base_end_fail.safetensors")
    lib_b = _BusyAwareQFLib()
    m_b = wan_mod.QuantFuncWanTransformer3DModel.from_pretrained(ckpt, lib=lib_b, device_id=0)
    try:
        orig_end = m_b._end_session_if_open
        for bad_res in ((True, False), (False, False)):
            m_b._end_session_if_open = lambda _r=bad_res: _r  # type: ignore[method-assign]
            lib_b.events.clear()
            caplog.clear()
            with caplog.at_level(logging.WARNING):
                assert m_b.unload_vram() == 0
            assert not any(e[0] == "qf_xfm_unload_vram" for e in lib_b.events)
            assert any("_end_session_if_open() failed" in rec.message for rec in caplog.records)

            lib_b.events.clear()
            caplog.clear()
            with caplog.at_level(logging.WARNING):
                assert quantfunc.unload_vram(m_b) == 0
            assert not any(e[0] == "qf_xfm_unload_vram" for e in lib_b.events)
            assert any("end_session_if_open() failed" in rec.message for rec in caplog.records)

        # Legacy None return still proceeds to handle.unload_vram
        m_b._end_session_if_open = lambda: None  # type: ignore[method-assign]
        lib_b.resident_bytes = lib_b.initial_resident_bytes
        lib_b.events.clear()
        assert m_b.unload_vram() == 512 * 1024 * 1024
        assert any(e[0] == "qf_xfm_unload_vram" for e in lib_b.events)

        # Mutation (DEFECT-T2a): removing BaseTransformer ok-check calls handle.unload_vram even on (True, False)
        base_src = textwrap.dedent(inspect.getsource(base_mod.QuantFuncBaseTransformer.unload_vram))
        base_guard = "if isinstance(res, tuple) and len(res) >= 2 and not bool(res[1]):"
        mut_base_src = base_src.replace(base_guard, "if False:", 1)
        assert mut_base_src != base_src
        ns_base_mut: dict[str, Any] = {}
        exec(mut_base_src, base_mod.__dict__, ns_base_mut)
        m_b._end_session_if_open = lambda: (True, False)  # type: ignore[method-assign]
        lib_b.resident_bytes = lib_b.initial_resident_bytes
        lib_b.events.clear()
        mut_freed = ns_base_mut["unload_vram"](m_b)
        with pytest.raises(AssertionError):
            assert mut_freed == 0
        with pytest.raises(AssertionError):
            assert not any(e[0] == "qf_xfm_unload_vram" for e in lib_b.events)
        m_b._end_session_if_open = orig_end  # type: ignore[method-assign]
    finally:
        m_b.close()

    # (3) QuantFuncPSSRTransformer3DModel.end_session() & unload_vram() fail-closed
    lib_p = _BusyAwareQFLib()
    lib_p._live_xfms[0x6002] = {"model_arch": "pssr", "device_id": 0}
    h_p = handle_mod.QFEngineHandle(lib_p, ctypes.c_void_p(0x6002), device_id=0)
    pssr_obj = object.__new__(pssr_mod.QuantFuncPSSRTransformer3DModel)
    torch.nn.Module.__init__(pssr_obj)
    pssr_obj._handle = h_p
    pssr_obj._lib = lib_p
    pssr_obj._slot_states = {0: SimpleNamespace(active=True)}
    pssr_obj._closed = False
    pssr_obj._session_options = {}
    try:
        _open_sess(h_p)
        assert pssr_obj.end_session() == (True, True)
        assert pssr_obj._slot_states == {}

        orig_p_end = h_p.end_session_if_open
        h_p.end_session_if_open = lambda: (True, False)  # type: ignore[method-assign]
        pssr_obj._slot_states = {0: SimpleNamespace(active=True)}
        lib_p.events.clear()
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            assert pssr_obj.unload_vram() == 0
        assert pssr_obj._slot_states == {}
        assert not any(e[0] == "qf_xfm_unload_vram" for e in lib_p.events)
        assert any("end_session() failed" in rec.message for rec in caplog.records)

        # Top-level quantfunc.unload_vram(pssr) also sees (True, False) from pssr.end_session()
        lib_p.events.clear()
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            assert quantfunc.unload_vram(pssr_obj) == 0
        assert not any(e[0] == "qf_xfm_unload_vram" for e in lib_p.events)
        assert any("end_session() failed" in rec.message for rec in caplog.records)

        # Mutation (DEFECT-T2b): removing PSSR ok-check calls handle.unload_vram even on (True, False)
        pssr_src = textwrap.dedent(inspect.getsource(pssr_mod.QuantFuncPSSRTransformer3DModel.unload_vram))
        pssr_guard = "if isinstance(res, tuple) and len(res) >= 2 and not bool(res[1]):"
        mut_pssr_src = pssr_src.replace(pssr_guard, "if False:", 1)
        assert mut_pssr_src != pssr_src
        ns_pssr_mut: dict[str, Any] = {}
        exec(mut_pssr_src, pssr_mod.__dict__, ns_pssr_mut)
        lib_p.resident_bytes = lib_p.initial_resident_bytes
        lib_p.events.clear()
        mut_p_freed = ns_pssr_mut["unload_vram"](pssr_obj)
        with pytest.raises(AssertionError):
            assert mut_p_freed == 0
        with pytest.raises(AssertionError):
            assert not any(e[0] == "qf_xfm_unload_vram" for e in lib_p.events)

        # Mutation (DEFECT-T2c): dropping return in pssr.end_session() breaks top-level quantfunc.unload_vram guard
        end_src = textwrap.dedent(inspect.getsource(pssr_mod.QuantFuncPSSRTransformer3DModel.end_session))
        mut_end_src = end_src.replace(
            "return self._handle.end_session_if_open()", "self._handle.end_session_if_open()", 1
        )
        assert mut_end_src != end_src
        ns_end_mut: dict[str, Any] = {}
        exec(mut_end_src, pssr_mod.__dict__, ns_end_mut)
        with monkeypatch.context() as mp:
            mp.setattr(pssr_mod.QuantFuncPSSRTransformer3DModel, "end_session", ns_end_mut["end_session"])
            lib_p.resident_bytes = lib_p.initial_resident_bytes
            lib_p.events.clear()
            mut_top_freed = quantfunc.unload_vram(pssr_obj)
            with pytest.raises(AssertionError):
                assert mut_top_freed == 0
            with pytest.raises(AssertionError):
                assert not any(e[0] == "qf_xfm_unload_vram" for e in lib_p.events)

        h_p.end_session_if_open = orig_p_end  # type: ignore[method-assign]
    finally:
        pssr_obj.close()
    assert pssr_obj.end_session() == (False, True)

    # (4) Wan22DualExpertRouter.unload_vram validates mode & bytes_requested before touching experts
    empty_router = wan_mod.Wan22DualExpertRouter(None, None)  # type: ignore[arg-type]
    assert empty_router.unload_vram() == 0
    with pytest.raises(ValueError, match="Unsupported unload_vram mode"):
        empty_router.unload_vram(mode="bad")
    with pytest.raises(ValueError, match="bytes_requested"):
        empty_router.unload_vram(bytes_requested=-1)
    with pytest.raises(ValueError, match="bytes_requested"):
        empty_router.unload_vram(bytes_requested=True)

    wan_spy_calls: list[tuple[Any, str]] = []

    class _SpyExpert:
        def unload_vram(self, req: Any = None, *, mode: str = "offload_to_ram") -> int:
            wan_spy_calls.append((req, mode))
            return 10

    spy_router = wan_mod.Wan22DualExpertRouter(_SpyExpert(), None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unsupported unload_vram mode"):
        spy_router.unload_vram(mode="bad")
    assert wan_spy_calls == []

    # Mutation: removing validate_unload_mode(mode) stops rejecting mode="bad"
    wan_ul_src = textwrap.dedent(inspect.getsource(wan_mod.Wan22DualExpertRouter.unload_vram))
    mut_wan_ul_src = wan_ul_src.replace("eff_mode = validate_unload_mode(mode)", "eff_mode = mode", 1)
    assert mut_wan_ul_src != wan_ul_src
    ns_wan_mut: dict[str, Any] = {}
    exec(mut_wan_ul_src, wan_mod.__dict__, ns_wan_mut)
    assert ns_wan_mut["unload_vram"](empty_router, mode="bad") == 0


# ── U35 & U35b (M16): Krea-2 geometry alignment error ────────────────────────


def test_u35_m16_krea2_geometry_alignment_error(tmp_path: Path) -> None:
    """U35 + U35b (M16): Krea-2 unpatched 4D odd latent shows exact pixel dims and multiple-of-16 suggestion + M16 mutation."""
    ckpt = _write_safetensors_raw(tmp_path / "krea2_geom.safetensors", {"t.weight": ("F32", [2, 2], b"\x00\x00\x80\x3f" * 4)})
    lib = FakeQFLib()
    m = krea2_mod.QuantFuncKrea2Transformer2DModel.from_pretrained(ckpt, lib=lib, device_id=0)
    try:
        # 1. Odd H=167, W=94 -> pixel 752x1336, try 752x1328
        bad_lat = torch.zeros((1, 16, 167, 94), dtype=torch.float32)
        with pytest.raises(ValueError) as ei:
            m._prepare_latent(bad_lat, img_ids=None, position_ids=None, height=None, width=None)
        msg = str(ei.value)
        assert "pixel 752x1336" in msg
        assert "try 752x1328" in msg
        assert "divisible by 16" in msg

        # 2. Tiny odd H=1, W=1 -> clamped to min multiple 16 -> try 16x16 (not 0x0!)
        tiny_lat = torch.zeros((1, 16, 1, 1), dtype=torch.float32)
        with pytest.raises(ValueError) as ei_tiny:
            m._prepare_latent(tiny_lat, img_ids=None, position_ids=None, height=None, width=None)
        assert "pixel 8x8" in str(ei_tiny.value)
        assert "try 16x16" in str(ei_tiny.value)

        # 3. Positive controls: even unpatched 4D & pre-patched 4D (64ch) pass cleanly
        even_lat = torch.zeros((1, 16, 166, 94), dtype=torch.float32)
        x4d, _, _, gh, gw, unpatched = m._prepare_latent(
            even_lat, img_ids=None, position_ids=None, height=None, width=None
        )
        assert (gh, gw, unpatched) == (83, 47, True) and x4d.shape == even_lat.shape

        prepatched = torch.zeros((1, 64, 83, 47), dtype=torch.float32)
        x4d_p, _, _, gh_p, gw_p, unpatched_p = m._prepare_latent(
            prepatched, img_ids=None, position_ids=None, height=None, width=None
        )
        assert (gh_p, gw_p, unpatched_p) == (83, 47, False) and x4d_p.shape == prepatched.shape

        # 4. M16 mutation: reverting message to bare 'must be even' turns pixel recommendation assertion RED
        src = textwrap.dedent(inspect.getsource(krea2_mod.QuantFuncKrea2Transformer2DModel._prepare_latent))
        mut_src = src.replace("got pixel {px_w}x{px_h}; try {rec_w}x{rec_h}", "must be even", 1)
        assert mut_src != src
        ns_mut: dict[str, Any] = {}
        exec(mut_src, krea2_mod.__dict__, ns_mut)
        with pytest.raises(ValueError) as ei_mut:
            ns_mut["_prepare_latent"](m, bad_lat, img_ids=None, position_ids=None, height=None, width=None)
        with pytest.raises(AssertionError):
            assert "try 752x1328" in str(ei_mut.value)
    finally:
        m.close()


# ── U36: LoRA BFL ^blocks\.\d+\.attn\.w[qkvo]$ parity & docs URL hint ──────


def test_u36_lora_bfl_attn_block_parity_and_docs_hint(tmp_path: Path) -> None:
    """U36: 1:1 ^blocks\\.\\d+\\.attn\\.w[qkvo]$ conversion parity + doc-only vs convert-lora (--in/--out) hints."""
    url = "https://www.quantfunc.com/docs/lora-convert"
    expected_convert_cmd = "quantfunc convert-lora --in <input.safetensors> --out <output.safetensors>"
    assert lora_mod.LORA_CONVERT_URL == errors.LORA_CONVERT_URL == url
    assert errors.LORA_DOCS_HINT == lora_mod._LORA_DOCS_HINT == f"See {url}."
    assert "convert-lora" not in errors.LORA_DOCS_HINT
    assert errors.LORA_CONVERT_HINT == f"See {url} or run `{expected_convert_cmd}`."
    assert not hasattr(lora_mod, "_LORA_CONVERT_HINT")
    assert "--in <input.safetensors>" in errors.LORA_CONVERT_HINT
    assert "--out <output.safetensors>" in errors.LORA_CONVERT_HINT

    # CLI syntax contract: --in/--out flags accepted, positional args rejected
    from quantfunc import cli as cli_mod

    parser = cli_mod.build_parser()
    parsed = parser.parse_args(["convert-lora", "--in", "input.safetensors", "--out", "output.safetensors"])
    assert (parsed.in_path, parsed.out_path) == ("input.safetensors", "output.safetensors")
    with pytest.raises(SystemExit):
        parser.parse_args(["convert-lora", "input.safetensors", "output.safetensors"])

    # 1. Positive: blocks.0.attn.w[qkvo] triggers _needs_conversion()==True and converts to transformer_blocks.0.attn.to_*
    bfl_keys = [
        "blocks.0.attn.wq.lora_A.weight",
        "blocks.0.attn.wq.lora_B.weight",
        "blocks.0.attn.wk.lora_A.weight",
        "blocks.0.attn.wv.lora_A.weight",
        "blocks.0.attn.wo.lora_A.weight",
    ]
    assert lora_mod._needs_conversion(bfl_keys, "diffusers") is True
    conv, bfl_renamed = lora_mod._convert_keys(bfl_keys, "diffusers")
    assert bfl_renamed is True
    mapped = dict(conv)
    assert mapped["blocks.0.attn.wq.lora_A.weight"] == "transformer_blocks.0.attn.to_q.lora_A.weight"
    assert mapped["blocks.0.attn.wk.lora_A.weight"] == "transformer_blocks.0.attn.to_k.lora_A.weight"
    assert mapped["blocks.0.attn.wv.lora_A.weight"] == "transformer_blocks.0.attn.to_v.lora_A.weight"
    assert mapped["blocks.0.attn.wo.lora_A.weight"] == "transformer_blocks.0.attn.to_out.0.lora_A.weight"

    # 2. Negative: custom_layers.0.attn.wq does NOT match ^blocks\.\d+\.attn\.w[qkvo]$
    non_bfl_keys = [
        "custom_layers.0.attn.wq.lora_A.weight",
        "custom_layers.0.attn.wq.lora_B.weight",
    ]
    assert lora_mod._needs_conversion(non_bfl_keys, "diffusers") is False
    conv_non, bfl_non = lora_mod._convert_keys(non_bfl_keys, "diffusers")
    assert bfl_non is False
    assert dict(conv_non)["custom_layers.0.attn.wq.lora_A.weight"] == "custom_layers.0.attn.wq.lora_A.weight"

    # 3. Both convert_lora_file and LoRAManager._prepare_path refusals use LORA_DOCS_HINT (no convert-lora command).
    bad_lora = _write_safetensors_raw(
        tmp_path / "weird_lora.safetensors",
        {"totally_unknown.foo.bar": ("F16", [4, 4], b"\x00\x3c" * 16)},
    )
    lycoris_lora = _write_safetensors_raw(
        tmp_path / "lycoris_lora.safetensors",
        {"lora_unet_down_blocks_0.hada_w1_a": ("F16", [4, 4], b"\x00\x3c" * 16)},
    )
    dora_lora = _write_safetensors_raw(
        tmp_path / "dora_lora.safetensors",
        {
            "transformer_blocks.0.attn.to_q.lora_A.weight": ("F16", [4, 4], b"\x00\x3c" * 16),
            "transformer_blocks.0.attn.to_q.lora_magnitude_vector": ("F16", [4], b"\x00\x3c" * 4),
        },
    )
    oft_lora = _write_safetensors_raw(
        tmp_path / "oft_lora.safetensors",
        {"transformer_blocks.0.attn.to_q.oft_blocks": ("F16", [4, 4], b"\x00\x3c" * 16)},
    )
    refusal_lora = _write_safetensors_raw(
        tmp_path / "refusal_lora.safetensors",
        {
            "transformer_blocks.0.attn.to_q.lora_A.weight": ("F16", [4, 4], b"\x00\x3c" * 16),
            "transformer_blocks.0.attn.to_q.lora_B.weight": ("F16", [4, 4], b"\x00\x3c" * 16),
            "unmappable_extra.weight": ("F16", [4, 4], b"\x00\x3c" * 16),
        },
    )
    mgr = lora_mod.LoRAManager(SimpleNamespace(), cache_dir=tmp_path / "lora_cache")
    for idx, reject_p in enumerate((bad_lora, lycoris_lora, dora_lora, oft_lora, refusal_lora)):
        with pytest.raises(ValueError) as ei_conv:
            lora_mod.convert_lora_file(reject_p, tmp_path / f"out_{idx}.safetensors")
        msg_conv = str(ei_conv.value)
        assert errors.LORA_DOCS_HINT in msg_conv
        assert "convert-lora" not in msg_conv

        with pytest.raises(ValueError) as ei_mgr:
            mgr._prepare_path(str(reject_p))
        msg_mgr = str(ei_mgr.value)
        assert errors.LORA_DOCS_HINT in msg_mgr
        assert "convert-lora" not in msg_mgr

    # 4. preflight_lora_compatibility mismatch warnings (both excluded_hits & lora_families) use LORA_DOCS_HINT only
    lora_ok = _write_safetensors_raw(
        tmp_path / "mismatch_lora.safetensors",
        {
            "transformer_blocks.0.attn.to_q.lora_A.weight": ("F16", [4, 16], b"\x00\x3c" * 64),
            "transformer_blocks.0.attn.to_q.lora_B.weight": ("F16", [16, 4], b"\x00\x3c" * 64),
        },
        metadata={"base_model": "family_other"},
    )
    policy = lora_mod.LoRACompatibilityPolicy(
        model_family="family_target",
        model_name="TargetModel",
        family_aliases={"family_target": ("family_target",), "family_other": ("family_other",)},
    )
    warns = lora_mod.preflight_lora_compatibility(lora_ok, policy=policy)
    assert warns, "expected family mismatch warning"
    assert any(errors.LORA_DOCS_HINT in w and "convert-lora" not in w for w in warns)

    policy_excl = lora_mod.LoRACompatibilityPolicy(
        model_family="family_target",
        model_name="TargetModel",
        family_aliases={"family_target": ("family_target",), "family_other": ("family_other",)},
        family_exclude_aliases={"family_target": ("family_other",)},
    )
    warns_excl = lora_mod.preflight_lora_compatibility(lora_ok, policy=policy_excl)
    assert warns_excl, "expected excluded family mismatch warning"
    assert any(errors.LORA_DOCS_HINT in w and "convert-lora" not in w for w in warns_excl)


# ── U37: qf_xfm_set_loras native error friendly conversion docs URL hint ────


def test_u37_set_loras_native_error_docs_hint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """U37: positive-allowlist docs/convert-lora hint across Dev + hardened QF:<CODE> + mutations."""
    url = "https://www.quantfunc.com/docs/lora-convert"
    expected_convert_cmd = "quantfunc convert-lora --in <input.safetensors> --out <output.safetensors>"
    assert errors.LORA_CONVERT_URL == lora_mod.LORA_CONVERT_URL == url
    assert errors.LORA_DOCS_HINT == lora_mod._LORA_DOCS_HINT == f"See {url}."
    assert errors.LORA_CONVERT_HINT == f"See {url} or run `{expected_convert_cmd}`."
    assert not hasattr(lora_mod, "_LORA_CONVERT_HINT")

    def _make_handle(status: int, detail: str) -> tuple[FakeQFLib, handle_mod.QFEngineHandle]:
        lib = FakeQFLib()
        lib._live_xfms[0x7001] = {"model_arch": "auto", "device_id": 0}
        lib.qf_xfm_set_loras._fn = lambda _xfm, _payload: lib._fail(status, detail)
        return lib, handle_mod.QFEngineHandle(lib, ctypes.c_void_p(0x7001), device_id=0)

    # 1. Positive (two-tier split): cover 100% of EVERY entry in all 4 constant tables.
    convert_prefix_samples: dict[str, tuple[int, str, type[errors.QuantFuncError]]] = {
        "LoRA file matched zero model slots: ": (capi.QF_ERR_INVALID_ARG, "/tmp/foo/style.safetensors", errors.InvalidArgError),
        "Kohya LoRA format is not supported (convert to Diffusers/PEFT) (key: ": (capi.QF_ERR_INVALID_ARG, "lora_unet_x)", errors.InvalidArgError),
        "unsupported or unrecognized LoRA key: ": (capi.QF_ERR_INVALID_ARG, "foo.bar", errors.InvalidArgError),
    }
    assert set(convert_prefix_samples) == set(handle_mod._LORA_CONVERT_DEV_PREFIXES)
    convert_positive_cases = [
        (status, prefix + suffix, exc_cls)
        for prefix, (status, suffix, exc_cls) in convert_prefix_samples.items()
    ] + [
        (capi.QF_ERR_INTERNAL, "LoRA file matched zero model slots: /tmp/bar/style.safetensors", errors.InternalEngineError),
        (capi.QF_ERR_INVALID_ARG, "LoRA file matched zero model slots: /models/oom/style.safetensors", errors.InvalidArgError),
        (capi.QF_ERR_INVALID_ARG, "LoRA file matched zero model slots: /tmp/read-only/style.safetensors", errors.InvalidArgError),
        (capi.QF_ERR_INVALID_ARG, "LoRA file matched zero model slots: /tmp/permission denied/style.safetensors", errors.InvalidArgError),
        (capi.QF_ERR_INVALID_ARG, "LoRA file matched zero model slots: /tmp/api_key/style.safetensors", errors.InvalidArgError),
        (capi.QF_ERR_INVALID_ARG, "  LoRA file matched zero model slots: /tmp/ws/style.safetensors  ", errors.InvalidArgError),
    ]
    for status, detail, exc_cls in convert_positive_cases:
        _lib, eng = _make_handle(status, detail)
        try:
            with pytest.raises(exc_cls) as ei:
                eng.set_loras([("/tmp/foo/style.safetensors", 1.0)])
            msg = str(ei.value)
            stripped = detail.strip()
            assert f"{stripped}. {errors.LORA_CONVERT_HINT}" in msg
            assert msg.count(url) == 1
            assert expected_convert_cmd in msg
        finally:
            eng.destroy()

    docs_prefix_samples: dict[str, tuple[int, str, type[errors.QuantFuncError]]] = {
        "LoRA safetensors contains no adapter tensors: ": (capi.QF_ERR_INVALID_ARG, "/tmp/empty/s.safetensors", errors.InvalidArgError),
        "incomplete LoRA A/B pair for slot: ": (capi.QF_ERR_INVALID_ARG, "blocks.0.attn.to_q", errors.InvalidArgError),
        "LoRA A/B tensors must be 2D for slot: ": (capi.QF_ERR_INVALID_ARG, "blocks.0.attn.to_q", errors.InvalidArgError),
        "LoRA (N,K) shape mismatch for slot ": (capi.QF_ERR_INVALID_ARG, "s (key k): got (1,2), expected (3,4)", errors.InvalidArgError),
        "LoHa adapter format is not supported (key: ": (capi.QF_ERR_INVALID_ARG, "foo.hada_w1_a)", errors.InvalidArgError),
        "LoKr adapter format is not supported (key: ": (capi.QF_ERR_INVALID_ARG, "foo.lokr_w1)", errors.InvalidArgError),
        "DoRA adapter format is not supported (key: ": (capi.QF_ERR_INVALID_ARG, "foo.dora_scale)", errors.InvalidArgError),
        "OFT/BOFT adapter format is not supported (key: ": (capi.QF_ERR_INVALID_ARG, "foo.oft_blocks)", errors.InvalidArgError),
        "diff/diff_b weight-delta LoRA format is not supported (key: ": (capi.QF_ERR_UNSUPPORTED, "w.diff)", errors.UnsupportedError),
        "safetensors header_len out of bounds (": (capi.QF_ERR_IO, "999999999 bytes)", errors.EngineIOError),
        "invalid safetensors header JSON: ": (capi.QF_ERR_IO, "embedded NUL byte", errors.EngineIOError),
        "invalid safetensors header JSON at byte ": (capi.QF_ERR_IO, "12: syntax error", errors.EngineIOError),
        "unsupported safetensors dtype: ": (capi.QF_ERR_IO, "F64", errors.EngineIOError),
        "duplicate __metadata__ key: ": (capi.QF_ERR_IO, "ss_network_dim", errors.EngineIOError),
        "duplicate tensor key in safetensors header: ": (capi.QF_ERR_IO, "t0", errors.EngineIOError),
        "duplicate dtype key for tensor: ": (capi.QF_ERR_IO, "t0", errors.EngineIOError),
        "duplicate shape key for tensor: ": (capi.QF_ERR_IO, "t0", errors.EngineIOError),
        "duplicate data_offsets key for tensor: ": (capi.QF_ERR_IO, "t0", errors.EngineIOError),
        "safetensors __metadata__ value is not string for key: ": (capi.QF_ERR_IO, "k", errors.EngineIOError),
        "malformed tensor entry in safetensors header: ": (capi.QF_ERR_IO, "t0", errors.EngineIOError),
        "tensor rank exceeds kMaxRank for: ": (capi.QF_ERR_IO, "t0", errors.EngineIOError),
        "shape dim out of int32 range for: ": (capi.QF_ERR_IO, "t0", errors.EngineIOError),
        "non-integer shape dim for: ": (capi.QF_ERR_IO, "t0", errors.EngineIOError),
        "negative or non-integer data_offsets for: ": (capi.QF_ERR_IO, "t0", errors.EngineIOError),
        "data_offsets out of payload bounds for: ": (capi.QF_ERR_IO, "t0", errors.EngineIOError),
        "data_offsets span does not match checkedBytes for: ": (capi.QF_ERR_IO, "t0", errors.EngineIOError),
        "tensor byte size overflow for ": (capi.QF_ERR_IO, "t0: negative shape dim", errors.EngineIOError),
    }
    assert set(docs_prefix_samples) == set(handle_mod._LORA_DOCS_DEV_PREFIXES)
    docs_diag_statuses: dict[str, tuple[int, type[errors.QuantFuncError]]] = {
        "QF:UL_DIFF_UNSUP": (capi.QF_ERR_UNSUPPORTED, errors.UnsupportedError),
        "QF:SM_HDR_LEN": (capi.QF_ERR_IO, errors.EngineIOError),
        "QF:SM_HDR_JSON": (capi.QF_ERR_IO, errors.EngineIOError),
        "QF:SM_DTYPE": (capi.QF_ERR_IO, errors.EngineIOError),
        "QF:SM_DUP_KEY": (capi.QF_ERR_IO, errors.EngineIOError),
        "QF:SM_MD_OBJ": (capi.QF_ERR_IO, errors.EngineIOError),
        "QF:SM_MD_STR": (capi.QF_ERR_IO, errors.EngineIOError),
        "QF:SM_T_MAL": (capi.QF_ERR_IO, errors.EngineIOError),
        "QF:SM_T_RANK": (capi.QF_ERR_IO, errors.EngineIOError),
        "QF:SM_T_DIM_R": (capi.QF_ERR_IO, errors.EngineIOError),
        "QF:SM_T_DIM_T": (capi.QF_ERR_IO, errors.EngineIOError),
        "QF:SM_T_OFF_T": (capi.QF_ERR_IO, errors.EngineIOError),
        "QF:SM_T_OFF_B": (capi.QF_ERR_IO, errors.EngineIOError),
        "QF:SM_T_OFF_S": (capi.QF_ERR_IO, errors.EngineIOError),
        "QF:SM_T_OVF": (capi.QF_ERR_IO, errors.EngineIOError),
    }
    assert set(docs_diag_statuses) == set(handle_mod._LORA_DOCS_DIAG_CODES)
    assert len(handle_mod._LORA_DOCS_DEV_EXACT) == 15
    assert len(handle_mod._LORA_DOCS_DIAG_CODES) == 15
    assert len(handle_mod._LORA_CONVERT_DEV_PREFIXES) + len(handle_mod._LORA_DOCS_DEV_PREFIXES) == 30
    docs_positive_cases = (
        [(status, prefix + suffix, exc_cls) for prefix, (status, suffix, exc_cls) in docs_prefix_samples.items()]
        + [(capi.QF_ERR_IO, exact_msg, errors.EngineIOError) for exact_msg in sorted(handle_mod._LORA_DOCS_DEV_EXACT)]
        + [(status, tag, exc_cls) for tag, (status, exc_cls) in docs_diag_statuses.items()]
    )
    for status, detail, exc_cls in docs_positive_cases:
        _lib, eng = _make_handle(status, detail)
        try:
            with pytest.raises(exc_cls) as ei:
                eng.set_loras([("/tmp/foo/style.safetensors", 1.0)])
            msg = str(ei.value)
            stripped = detail.strip()
            assert f"{stripped}. {errors.LORA_DOCS_HINT}" in msg
            assert msg.count(url) == 1
            assert "convert-lora" not in msg
        finally:
            eng.destroy()

    # Separator boundary: trailing '.', '!', '?', ';' use single space (no double punctuation)
    for punct in (".", "!", "?", ";"):
        raw_p = f"unsupported or unrecognized LoRA key: foo{punct}"
        assert handle_mod._append_lora_convert_hint(capi.QF_ERR_INVALID_ARG, raw_p) == (
            f"{raw_p} {errors.LORA_CONVERT_HINT}"
        )
    assert handle_mod._append_lora_convert_hint(
        capi.QF_ERR_INVALID_ARG, "  unsupported or unrecognized LoRA key: foo  "
    ) == f"unsupported or unrecognized LoRA key: foo. {errors.LORA_CONVERT_HINT}"
    assert handle_mod._append_lora_convert_hint(
        capi.QF_ERR_INVALID_ARG, "LoHa adapter format is not supported (key: x."
    ) == f"LoHa adapter format is not supported (key: x. {errors.LORA_DOCS_HINT}"

    # 2. RankPinnedEngineHandle inherits set_loras hint verbatim
    _lib_pin, parent = _make_handle(
        capi.QF_ERR_INVALID_ARG,
        "LoRA file matched zero model slots: /tmp/pin/style.safetensors",
    )
    pinned = parent.fork_rank_view(0)
    try:
        with pytest.raises(errors.InvalidArgError) as ei_pin:
            pinned.set_loras([("/tmp/pin/style.safetensors", 0.8)])
        msg_pin = str(ei_pin.value)
        assert msg_pin.count(url) == 1
        assert expected_convert_cmd in msg_pin
    finally:
        pinned.destroy()
        parent.destroy()

    # 3. LoRAManager propagates engine error hint verbatim and clears _bound_stack_sig
    lora_ok = _write_safetensors_raw(
        tmp_path / "canonical_lora.safetensors",
        {
            "transformer_blocks.0.attn.to_q.lora_A.weight": ("F16", [4, 16], b"\x00\x3c" * 64),
            "transformer_blocks.0.attn.to_q.lora_B.weight": ("F16", [16, 4], b"\x00\x3c" * 64),
        },
    )
    _lib_mgr, eng_mgr = _make_handle(
        capi.QF_ERR_INVALID_ARG,
        f"LoRA file matched zero model slots: {lora_ok}",
    )
    mgr = lora_mod.LoRAManager(eng_mgr, cache_dir=tmp_path / "lora_cache_u37")
    try:
        with pytest.raises(errors.InvalidArgError) as ei_mgr:
            mgr.set_loras([(lora_ok, 1.0)])
        msg_mgr = str(ei_mgr.value)
        assert f"LoRA file matched zero model slots: {lora_ok}" in msg_mgr
        assert msg_mgr.count(url) == 1
        assert expected_convert_cmd in msg_mgr
        assert mgr._bound_stack_sig is None
    finally:
        eng_mgr.destroy()

    # 3b. QuantFuncBaseTransformer.set_loras passthrough propagates hint verbatim
    ckpt = _write_wan_ckpt(tmp_path / "base_lora_hint.safetensors")
    lib_base = FakeQFLib()
    lib_base.qf_xfm_set_loras._fn = lambda _xfm, _payload: lib_base._fail(
        capi.QF_ERR_INVALID_ARG, f"LoRA file matched zero model slots: {lora_ok}"
    )
    model = wan_mod.QuantFuncWanTransformer3DModel.from_pretrained(ckpt, lib=lib_base, device_id=0)
    try:
        with pytest.raises(errors.InvalidArgError) as ei_base:
            model.set_loras([(lora_ok, 1.0)])
        msg_base = str(ei_base.value)
        assert f"LoRA file matched zero model slots: {lora_ok}" in msg_base
        assert msg_base.count(url) == 1
        assert expected_convert_cmd in msg_base
    finally:
        model.close()

    # 4. Deduplication: already-present URL is NOT duplicated (incl. surrounding whitespace)
    dup_detail = f"LoRA file matched zero model slots: /tmp/foo.safetensors. See {url}"
    assert handle_mod._append_lora_convert_hint(capi.QF_ERR_INVALID_ARG, f"  {dup_detail}  ") == dup_detail
    _lib_dup, eng_dup = _make_handle(capi.QF_ERR_INVALID_ARG, dup_detail)
    try:
        with pytest.raises(errors.InvalidArgError) as ei_dup:
            eng_dup.set_loras([("/tmp/foo.safetensors", 1.0)])
        msg_dup = str(ei_dup.value)
        assert msg_dup.count(url) == 1
        assert msg_dup.endswith(dup_detail)
    finally:
        eng_dup.destroy()

    # 5. Negative: empty/(none), all 4 excluded statuses (even with positive text!), hardened non-format QF:<CODE>,
    #    dev non-format errors, and adversarial filepaths inside non-format errors
    negative_cases = [
        (capi.QF_ERR_INVALID_ARG, "", errors.InvalidArgError),
        (capi.QF_ERR_INVALID_ARG, "   ", errors.InvalidArgError),
        (capi.QF_ERR_INVALID_ARG, "(none)", errors.InvalidArgError),
        (capi.QF_ERR_AUTH, "LoRA file matched zero model slots: /tmp/foo.safetensors", errors.AuthError),
        (capi.QF_ERR_OOM, "LoRA file matched zero model slots: /tmp/foo.safetensors", errors.OutOfMemoryError),
        (capi.QF_ERR_BUSY, "QF:SM_HDR_JSON", errors.EngineBusyError),
        (capi.QF_ERR_CANCELLED, "QF:UL_DIFF_UNSUP", errors.CancelledError),
        (
            capi.QF_ERR_AUTH,
            "[QF_GUIDANCE:INVALID_API_KEY] Invalid API key "
            "(pricing: https://www.quantfunc.com/#pricing | account: https://www.quantfunc.com/account)",
            errors.AuthError,
        ),
        (capi.QF_ERR_OOM, "CUDA out of memory while loading LoRA", errors.OutOfMemoryError),
        (capi.QF_ERR_IO, "cannot open safetensors file: /tmp/lora/style.safetensors", errors.EngineIOError),
        (
            capi.QF_ERR_IO,
            "safetensors path is not a valid regular file (>= 8 bytes): /tmp/lora/style.safetensors",
            errors.EngineIOError,
        ),
        (capi.QF_ERR_IO, "Permission denied opening LoRA /tmp/foo.safetensors", errors.EngineIOError),
        (capi.QF_ERR_IO, "No such file or directory: /tmp/missing.safetensors", errors.EngineIOError),
        (capi.QF_ERR_IO, "Input/output error reading LoRA /tmp/foo.safetensors", errors.EngineIOError),
        (
            capi.QF_ERR_IO,
            "cannot open safetensors file: /tmp/matched zero model slots/style.safetensors",
            errors.EngineIOError,
        ),
        (
            capi.QF_ERR_IO,
            "cannot open safetensors file: /tmp/LoRA file matched zero model slots: x.safetensors",
            errors.EngineIOError,
        ),
        (
            capi.QF_ERR_IO,
            "cannot open safetensors file: /tmp/LoHa adapter format is not supported (key: x.safetensors",
            errors.EngineIOError,
        ),
        (
            capi.QF_ERR_IO,
            "cannot open safetensors file: /tmp/QF:UL_DIFF_UNSUP/x.safetensors",
            errors.EngineIOError,
        ),
        (capi.QF_ERR_BACKEND, "CUDA error: device-side assert triggered", errors.BackendError),
        (capi.QF_ERR_INTERNAL, "UserLoRABank: missing slot metadata for slot: s", errors.InternalEngineError),
        (capi.QF_ERR_INVALID_ARG, "ParallelTransformerProxy::setLoRAs: not loaded", errors.InvalidArgError),
        (capi.QF_ERR_INVALID_ARG, "qf_xfm_set_loras: invalid or destroyed handle", errors.InvalidArgError),
        (capi.QF_ERR_INVALID_ARG, "qf_xfm_set_loras: loras_json must be a JSON array", errors.InvalidArgError),
        (capi.QF_ERR_INVALID_ARG, "qf_xfm_set_loras: invalid scope 'bogus'", errors.InvalidArgError),
        (capi.QF_ERR_INVALID_ARG, "UL_SCOPE_NOAUDREF: ref_audio_only refused on flux2", errors.InvalidArgError),
        (capi.QF_ERR_INVALID_ARG, "Permission denied: /tmp/foo.safetensors", errors.InvalidArgError),
        # Hardened non-format QF:<CODE> tags must NEVER trigger the hint
        (capi.QF_ERR_INVALID_ARG, "QF:CA_LR_HDL", errors.InvalidArgError),
        (capi.QF_ERR_INVALID_ARG, "QF:CA_LR_ARG", errors.InvalidArgError),
        (capi.QF_ERR_INVALID_ARG, "QF:CA_LR_ARR", errors.InvalidArgError),
        (capi.QF_ERR_INVALID_ARG, "QF:CA_LR_OBJ", errors.InvalidArgError),
        (capi.QF_ERR_INVALID_ARG, "QF:CA_LR_KEY", errors.InvalidArgError),
        (capi.QF_ERR_INVALID_ARG, "QF:CA_LR_PATH", errors.InvalidArgError),
        (capi.QF_ERR_INVALID_ARG, "QF:CA_LR_SC_T", errors.InvalidArgError),
        (capi.QF_ERR_INVALID_ARG, "QF:CA_LR_SC_F", errors.InvalidArgError),
        (capi.QF_ERR_INVALID_ARG, "QF:CA_LORA_SCP", errors.InvalidArgError),
        (capi.QF_ERR_INVALID_ARG, "QF:PAR_XFM_NLD", errors.InvalidArgError),
        (capi.QF_ERR_INVALID_ARG, "QF:UL_SM75_OOR", errors.InvalidArgError),
        (capi.QF_ERR_INVALID_ARG, "QF:UL_RANK_LIM", errors.InvalidArgError),
        (capi.QF_ERR_INVALID_ARG, "QF:UL_CHAIN_LIM", errors.InvalidArgError),
        (capi.QF_ERR_UNSUPPORTED, "QF:UL_SCOPE_NOAUDREF", errors.UnsupportedError),
        (capi.QF_ERR_INVALID_ARG, "QF:UL_SCOPE_VAL", errors.InvalidArgError),
        (capi.QF_ERR_INVALID_ARG, "QF:UL_SCOPE_OUT", errors.InvalidArgError),
        (capi.QF_ERR_INVALID_ARG, "QF:UL_SCOPE_CONFLICT", errors.InvalidArgError),
        (capi.QF_ERR_INVALID_ARG, "QF:UL_META_ALPHA", errors.InvalidArgError),
        (capi.QF_ERR_INVALID_ARG, "QF:UL_QKV_HD", errors.InvalidArgError),
        (capi.QF_ERR_INVALID_ARG, "QF:UL_QKV_OVF", errors.InvalidArgError),
        (capi.QF_ERR_INVALID_ARG, "QF:UL_CHUNK_BUF", errors.InvalidArgError),
    ]
    for status, detail, exc_cls in negative_cases:
        _lib_neg, eng_neg = _make_handle(status, detail)
        try:
            with pytest.raises(exc_cls) as ei_neg:
                eng_neg.set_loras([("/tmp/foo.safetensors", 1.0)])
            msg_neg = str(ei_neg.value)
            assert url not in msg_neg
            assert "convert-lora" not in msg_neg
        finally:
            eng_neg.destroy()

    # Clear call (empty payload) must never suggest converting a LoRA file, even on allowlisted text
    _lib_clr, eng_clr = _make_handle(
        capi.QF_ERR_INVALID_ARG, "LoRA file matched zero model slots: /tmp/clear/style.safetensors"
    )
    try:
        with pytest.raises(errors.InvalidArgError) as ei_clr:
            eng_clr.set_loras([])
        assert url not in str(ei_clr.value)
        assert "convert-lora" not in str(ei_clr.value)
    finally:
        eng_clr.destroy()

    # 6. Mutation guards: (a) disable helper, (b) remove excluded-status guard, (c) remove `if payload:`,
    #    (d) remove dedup, (e) mutate index-0 `startswith` -> substring `in` (for both prefix tiers)
    helper_src = textwrap.dedent(inspect.getsource(handle_mod._append_lora_convert_hint))

    # (e) mutating startswith -> substring `in` triggers false positives on embedded real prefixes
    mut_conv_anchor_src = helper_src.replace(
        "text.startswith(_LORA_CONVERT_DEV_PREFIXES)",
        "any(p in text for p in _LORA_CONVERT_DEV_PREFIXES)",
        1,
    )
    assert mut_conv_anchor_src != helper_src
    ns_conv_anchor: dict[str, Any] = {}
    exec(mut_conv_anchor_src, handle_mod.__dict__, ns_conv_anchor)
    with pytest.raises(AssertionError):
        assert url not in ns_conv_anchor["_append_lora_convert_hint"](
            capi.QF_ERR_IO,
            "cannot open safetensors file: /tmp/LoRA file matched zero model slots: x.safetensors",
        )

    mut_docs_anchor_src = helper_src.replace(
        "text.startswith(_LORA_DOCS_DEV_PREFIXES)",
        "any(p in text for p in _LORA_DOCS_DEV_PREFIXES)",
        1,
    )
    assert mut_docs_anchor_src != helper_src
    ns_docs_anchor: dict[str, Any] = {}
    exec(mut_docs_anchor_src, handle_mod.__dict__, ns_docs_anchor)
    with pytest.raises(AssertionError):
        assert url not in ns_docs_anchor["_append_lora_convert_hint"](
            capi.QF_ERR_IO,
            "cannot open safetensors file: /tmp/LoHa adapter format is not supported (key: x.safetensors",
        )

    # (b) removing excluded-status guard lets QF_ERR_AUTH receive docs URL
    mut_excl_src = helper_src.replace(
        "    if code in _LORA_CONVERT_EXCLUDED_STATUSES:\n        return detail\n", "", 1
    )
    assert mut_excl_src != helper_src
    ns_excl: dict[str, Any] = {}
    exec(mut_excl_src, handle_mod.__dict__, ns_excl)
    with pytest.raises(AssertionError):
        assert url not in ns_excl["_append_lora_convert_hint"](
            capi.QF_ERR_AUTH, "LoRA file matched zero model slots: /tmp/mut/style.safetensors"
        )

    # (d) removing dedup guard duplicates docs URL
    mut_dedup_src = helper_src.replace(
        "    if LORA_CONVERT_URL in text:\n        return text\n", "", 1
    )
    assert mut_dedup_src != helper_src
    ns_dedup: dict[str, Any] = {}
    exec(mut_dedup_src, handle_mod.__dict__, ns_dedup)
    with pytest.raises(AssertionError):
        assert ns_dedup["_append_lora_convert_hint"](capi.QF_ERR_INVALID_ARG, dup_detail).count(url) == 1

    # (c) removing `if payload:` guard makes set_loras([]) append docs URL
    set_src = textwrap.dedent(inspect.getsource(handle_mod.QFEngineHandle.set_loras))
    mut_set_src = set_src.replace("if payload:", "if True:", 1)
    assert mut_set_src != set_src
    ns_set: dict[str, Any] = {}
    exec(mut_set_src, handle_mod.__dict__, ns_set)
    _lib_cm, eng_cm = _make_handle(
        capi.QF_ERR_INVALID_ARG, "LoRA file matched zero model slots: /tmp/mut_clr/style.safetensors"
    )
    try:
        with pytest.raises(errors.InvalidArgError) as ei_cm:
            ns_set["set_loras"](eng_cm, [])
        with pytest.raises(AssertionError):
            assert url not in str(ei_cm.value)
    finally:
        eng_cm.destroy()

    # (a) disabling _append_lora_convert_hint turns URL assertion RED
    monkeypatch.setattr(handle_mod, "_append_lora_convert_hint", lambda _st, d: d)
    _lib_mut, eng_mut = _make_handle(
        capi.QF_ERR_INVALID_ARG,
        "LoRA file matched zero model slots: /tmp/mut/style.safetensors",
    )
    try:
        with pytest.raises(errors.InvalidArgError) as ei_mut:
            eng_mut.set_loras([("/tmp/mut/style.safetensors", 1.0)])
        with pytest.raises(AssertionError):
            assert url in str(ei_mut.value)
    finally:
        eng_mut.destroy()


# ── DEFECT-1/2/3 regression & mutation guards (CR Round 2 10386d9f) ─────────


def test_defect1_fast_clip_closed_unload_vram_idempotent_and_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DEFECT-1: closed FastClipEncoder.unload_vram returns 0 idempotently while invalid args still raise ValueError."""
    from tests.test_fast_clip import _MockClipLib

    lib = _MockClipLib()
    weights = tmp_path / "clip_closed.safetensors"
    weights.write_bytes(b"clip")
    monkeypatch.setattr(loader, "load_lib", lambda **_kw: lib)
    monkeypatch.setattr(loader, "has_native_clip_api", lambda _l: True)
    monkeypatch.setattr(loader, "bind_optional_clip", lambda _l: True)

    enc = clip_mod.FastClipEncoder.from_pretrained(weights, device_id=0)
    enc.close()
    assert enc.is_closed and enc._handle is None

    # Positive: closed FastClipEncoder unload_vram is idempotent across modes
    assert enc.unload_vram(mode="offload_to_ram") == 0
    assert enc.unload_vram() == 0
    assert enc.unload_vram(mode="release_all") == 0

    # Positive: quantfunc.unload_vram([enc, xfm]) succeeds and still offloads/releases live xfm
    xfm_lib = _BusyAwareQFLib()
    xfm_lib._live_xfms[0x7101] = {"model_arch": "auto", "device_id": 0}
    xfm = handle_mod.QFEngineHandle(xfm_lib, ctypes.c_void_p(0x7101), device_id=0)
    xfm_freed = quantfunc.unload_vram([enc, xfm], mode="offload_to_ram")
    assert xfm_freed == 512 * 1024 * 1024
    assert quantfunc.unload_vram([enc, xfm], mode="release_all") == 0
    assert xfm.xfm is None and ("qf_xfm_destroy", None) in xfm_lib.events

    # Negative: invalid args still fail-closed with ValueError even after close; resident_vram_bytes() still raises closed
    with pytest.raises(ValueError, match="Unsupported unload_vram mode"):
        enc.unload_vram(mode="bogus")
    with pytest.raises(ValueError, match="bytes_requested"):
        enc.unload_vram(-1)
    with pytest.raises(ValueError, match="bytes_requested"):
        enc.unload_vram(True)
    with pytest.raises(RuntimeError, match="closed"):
        enc.resident_vram_bytes()

    # Mutation (a): dropping `if self._handle is None: return 0` on offload_to_ram path breaks closed idempotency -> RED
    src = textwrap.dedent(inspect.getsource(clip_mod.FastClipEncoder.unload_vram))
    mut_closed_src = src.replace(
        "    with self._handle_lock():\n        if self._handle is None:\n            return 0\n        if req == 0:",
        "    with self._handle_lock():\n        if req == 0:",
        1,
    )
    assert mut_closed_src != src
    ns_closed: dict[str, Any] = {}
    exec(mut_closed_src, clip_mod.__dict__, ns_closed)
    with pytest.raises(RuntimeError, match="closed"):
        ns_closed["unload_vram"](enc, mode="offload_to_ram")

    # Mutation (b): bypassing validate_unload_mode lets invalid mode slip through on closed encoder -> RED
    mut_val_src = src.replace("eff_mode = validate_unload_mode(mode)", "eff_mode = mode", 1)
    assert mut_val_src != src
    ns_val: dict[str, Any] = {}
    exec(mut_val_src, clip_mod.__dict__, ns_val)
    assert ns_val["unload_vram"](enc, mode="bogus") == 0


def test_defect2_serving_pipeline_unload_vram_and_mutation() -> None:
    """DEFECT-2: ServingPipeline.unload_vram forwards under _lock with release_all/device_id/pending-audio semantics."""
    from quantfunc.pipelines import serving as serving_mod

    class _FakeSched:
        def __init__(self) -> None:
            self.timesteps = [1000.0, 500.0]
            self.sigmas = [1.0, 0.5, 0.0]
            self.step_index: int | None = None

        def set_timesteps(self, n: int) -> None:
            self.timesteps = list(range(n, 0, -1))
            self.sigmas = [i / n for i in range(n, -1, -1)]
            self.step_index = None

    class _FakeComp:
        def __init__(
            self,
            *,
            device_id: int,
            resident: int,
            is_xfm: bool = False,
            pending_audio: bool = False,
            fail_release: bool = False,
        ) -> None:
            self._is_quantfunc_transformer = is_xfm
            self.device_id = device_id
            self._resident = resident
            self._pending_audio = pending_audio
            self._fail_release = fail_release
            self.closed = False
            self.reset_calls = 0
            self.calls: list[tuple[str, int, str, int | None]] = []

        def resident_vram_bytes(self) -> int:
            return 0 if self.closed else self._resident

        def reference_audio_pending(self) -> bool:
            return self._pending_audio

        def reset_request_state(self) -> None:
            self.reset_calls += 1

        def unload_vram(
            self,
            bytes_requested: int | None = None,
            *,
            mode: str = "offload_to_ram",
            device_id: int | None = None,
        ) -> int:
            req = memory_mod.validate_unload_bytes(bytes_requested)
            self.calls.append(("unload", req, mode, device_id))
            if mode == "release_all" and self._fail_release:
                raise RuntimeError("release boom")
            freed = 0 if self.closed else self._resident
            self._resident = 0
            if mode == "release_all":
                self.closed = True
            return freed

        def close(self) -> None:
            self.closed = True
            self._resident = 0

    def _make_pipe(
        *,
        pending_audio: bool = False,
        fail_release: bool = False,
    ) -> tuple[Any, _FakeComp, _FakeComp, serving_mod.ServingPipeline]:
        xfm = _FakeComp(
            device_id=0,
            resident=100,
            is_xfm=True,
            pending_audio=pending_audio,
            fail_release=fail_release,
        )
        vae = _FakeComp(device_id=1, resident=200, is_xfm=False)
        pipe = SimpleNamespace(transformer=xfm, vae=vae, scheduler=_FakeSched())
        pipe.__call__ = lambda **_kw: "ok"
        srv = serving_mod.ServingPipeline(pipe, attach_hooks=True)
        return pipe, xfm, vae, srv

    # (1) offload_to_ram forwards to both dev 0 and dev 1, keeps ServingPipeline open, refreshes status()
    _p1, xfm1, vae1, srv1 = _make_pipe()
    assert srv1.status()["transformers"][0]["resident_vram_bytes"] == 100
    assert quantfunc.unload_vram(srv1, 1234, mode="offload_to_ram") == 300
    assert xfm1.calls == [("unload", 1234, "offload_to_ram", None)]
    assert vae1.calls == [("unload", 1234, "offload_to_ram", None)]
    assert not srv1.closed and srv1._attached_hooks
    assert srv1.status()["transformers"][0]["resident_vram_bytes"] == 0

    # (2) device_id filter on offload_to_ram and release_all leaves other device alive and ServingPipeline open
    xfm1._resident = 100
    vae1._resident = 200
    assert quantfunc.unload_vram(srv1, mode="offload_to_ram", device_id=0) == 100
    assert xfm1._resident == 0 and vae1._resident == 200
    assert quantfunc.unload_vram(srv1, mode="release_all", device_id=99) == 0
    assert not srv1.closed and not vae1.closed
    xfm1._resident = 100
    assert quantfunc.unload_vram(srv1, mode="release_all", device_id=0) == 100
    assert xfm1.closed and not vae1.closed and not srv1.closed and srv1._attached_hooks

    # (3) release_all with reference_audio_pending downgrades to offload_to_ram and keeps ServingPipeline open
    _p2, xfm2, vae2, srv2 = _make_pipe(pending_audio=True)
    assert quantfunc.unload_vram(srv2, mode="release_all") == 300
    assert xfm2.calls[-1][2] == "offload_to_ram" and not xfm2.closed
    assert vae2.closed
    assert not srv2.closed and srv2._attached_hooks and xfm2.reset_calls == 0

    # (4) release_all (device_id=None, no pending audio, including bytes_requested=0) closes, detaches hooks & resets
    _p3, xfm3, vae3, srv3 = _make_pipe()
    assert quantfunc.unload_vram(srv3, 0, mode="release_all") == 300
    assert xfm3.closed and vae3.closed and xfm3.reset_calls == 1
    assert srv3.closed and not srv3._attached_hooks
    st3 = srv3.status()
    assert st3["closed"] is True and st3["ready"] is False and st3["transformers"][0]["resident_vram_bytes"] == 0
    with pytest.raises(RuntimeError, match="closed"):
        srv3.generate("hi")
    # Idempotent after close
    xfm3.calls.clear()
    assert srv3.unload_vram(mode="offload_to_ram") == 0
    assert srv3.unload_vram(mode="release_all") == 0
    assert xfm3.calls == []
    srv3.close()

    # (5) Error during release_all still marks closed, detaches hooks, clears cache, and propagates error
    _p_err, xfm_err, vae_err, srv_err = _make_pipe(fail_release=True)
    with pytest.raises(RuntimeError, match="release boom"):
        quantfunc.unload_vram(srv_err, mode="release_all")
    assert srv_err.closed and not srv_err._attached_hooks and vae_err.closed and xfm_err.reset_calls == 1
    assert srv_err.status()["transformers"][0]["resident_vram_bytes"] == 0

    # (6) Invalid args raise ValueError on both open and closed ServingPipeline
    for target_srv in (srv2, srv3):
        with pytest.raises(ValueError, match="Unsupported unload_vram mode"):
            target_srv.unload_vram(mode="bad")
        with pytest.raises(ValueError, match="bytes_requested"):
            target_srv.unload_vram(-1)
        with pytest.raises(ValueError, match="bytes_requested"):
            target_srv.unload_vram(True)
        with pytest.raises(ValueError, match="device_id"):
            target_srv.unload_vram(device_id=-1)
        with pytest.raises(ValueError, match="device_id"):
            target_srv.unload_vram(device_id=True)

    # (7) Thread-safety: unload_vram blocks until active holder of srv.lock releases it
    _pt, xfmt, _vaet, srvt = _make_pipe()
    entered = threading.Event()
    done = threading.Event()
    result_box: list[int] = []

    def _run_unload(s: serving_mod.ServingPipeline = srvt) -> None:
        entered.set()
        result_box.append(quantfunc.unload_vram(s, mode="offload_to_ram"))
        done.set()

    with srvt.lock:
        th = threading.Thread(target=_run_unload)
        th.start()
        assert entered.wait(timeout=2.0)
        assert not done.wait(timeout=0.1)
    assert done.wait(timeout=2.0)
    th.join(timeout=2.0)
    assert result_box == [300] and len(xfmt.calls) == 1

    # (8) Compile-level mutation guards on ServingPipeline.unload_vram
    srv_src = textwrap.dedent(inspect.getsource(serving_mod.ServingPipeline.unload_vram))

    # (8a) Dropping `with self._lock:` lets unload_vram bypass held lock -> RED
    mut_nolock_src = srv_src.replace("with self._lock:", "if True:", 1)
    assert mut_nolock_src != srv_src
    ns_nolock: dict[str, Any] = {}
    exec(mut_nolock_src, serving_mod.__dict__, ns_nolock)
    _pml, _xfl, _val, srv_ml = _make_pipe()
    ml_done = threading.Event()

    def _run_mut_nolock(fn: Any = ns_nolock["unload_vram"], s: serving_mod.ServingPipeline = srv_ml) -> None:
        fn(s, mode="offload_to_ram")
        ml_done.set()

    with srv_ml.lock:
        t_ml = threading.Thread(target=_run_mut_nolock)
        t_ml.start()
        with pytest.raises(AssertionError):
            assert not ml_done.wait(timeout=0.2)
    t_ml.join(timeout=2.0)

    # (8b) Returning 0 instead of forwarding to _memory.unload_vram breaks offload assertion -> RED
    mut_noop_src = srv_src.replace(
        "            freed = _memory.unload_vram(\n"
        "                self._pipe,\n"
        "                eff_bytes,\n"
        "                mode=eff_mode,\n"
        "                device_id=eff_dev,\n"
        "            )",
        "            freed = 0",
        1,
    )
    assert mut_noop_src != srv_src
    ns_noop: dict[str, Any] = {}
    exec(mut_noop_src, serving_mod.__dict__, ns_noop)
    _pnp, xfnp, _vanp, srv_np = _make_pipe()
    with pytest.raises(AssertionError):
        assert ns_noop["unload_vram"](srv_np, mode="offload_to_ram") == 300
    assert xfnp.calls == []

    # (8c) Dropping `and not has_pending_audio` wrongly closes ServingPipeline when audio is pending -> RED
    mut_pend_src = srv_src.replace(" and not has_pending_audio", "", 1)
    assert mut_pend_src != srv_src
    ns_pend: dict[str, Any] = {}
    exec(mut_pend_src, serving_mod.__dict__, ns_pend)
    _pp, _xfp, _vap, srv_pp = _make_pipe(pending_audio=True)
    ns_pend["unload_vram"](srv_pp, mode="release_all")
    with pytest.raises(AssertionError):
        assert not srv_pp.closed

    # (8d) Dropping `and eff_dev is None` from should_close wrongly closes ServingPipeline on single-device release_all -> RED
    mut_dev_src = srv_src.replace(
        'should_close = eff_mode == "release_all" and eff_dev is None and not has_pending_audio',
        'should_close = eff_mode == "release_all" and not has_pending_audio',
        1,
    )
    assert mut_dev_src != srv_src
    ns_dev: dict[str, Any] = {}
    exec(mut_dev_src, serving_mod.__dict__, ns_dev)
    _pd, _xfd, _vad, srv_pd = _make_pipe()
    ns_dev["unload_vram"](srv_pd, mode="release_all", device_id=0)
    with pytest.raises(AssertionError):
        assert not srv_pd.closed

    # (8e) Dropping `if self._closed: return 0` lets closed ServingPipeline invoke _memory.unload_vram -> RED
    mut_reopen_src = srv_src.replace("        if self._closed:\n            return 0\n", "", 1)
    assert mut_reopen_src != srv_src
    ns_reopen: dict[str, Any] = {}
    exec(mut_reopen_src, serving_mod.__dict__, ns_reopen)
    _pr, xfr, _var, srv_pr = _make_pipe()
    srv_pr.close()
    xfr.calls.clear()
    ns_reopen["unload_vram"](srv_pr, mode="offload_to_ram")
    with pytest.raises(AssertionError):
        assert xfr.calls == []


def test_defect3_attach_pipeline_close_ownership_final_no_ctx_and_mutation() -> None:
    """DEFECT-3: non-subclassable pipeline without __enter__/__exit__ wraps in _OwnedPipelineWrapper."""

    class _NoSubMeta(type):
        def __new__(mcls, name: str, bases: tuple[type[Any], ...], ns: dict[str, Any]) -> type[Any]:
            if bases:
                raise TypeError("subclassing forbidden")
            return super().__new__(mcls, name, bases, ns)

    class _FinalNoCtxPipe(metaclass=_NoSubMeta):
        def __init__(self) -> None:
            self.tag = "final"
            self.ext_closed = 0

        def close(self) -> None:
            self.ext_closed += 1

    class _OwnedComp:
        def __init__(self) -> None:
            self.closed = 0

        def close(self) -> None:
            self.closed += 1

    raw = _FinalNoCtxPipe()
    comp = _OwnedComp()
    wrapped = h3_pipe_mod._attach_pipeline_close_ownership(raw, (comp,))
    assert isinstance(wrapped, h3_pipe_mod._OwnedPipelineWrapper)
    assert wrapped.tag == "final"
    with wrapped as ctx:
        assert ctx is wrapped
    assert raw.ext_closed == 1 and comp.closed == 1
    wrapped.close()
    assert raw.ext_closed == 1 and comp.closed == 1

    # Exception inside `with wrapped:` propagates while still closing external pipe and owned component once
    raw2 = _FinalNoCtxPipe()
    comp2 = _OwnedComp()
    wrapped2 = h3_pipe_mod._attach_pipeline_close_ownership(raw2, (comp2,))
    with pytest.raises(ValueError, match="inner boom"):
        with wrapped2:
            raise ValueError("inner boom")
    assert raw2.ext_closed == 1 and comp2.closed == 1

    # Mutation: restoring `if has_ctx and not class_attached:` returns raw non-ctx pipe -> RED
    src = textwrap.dedent(inspect.getsource(h3_pipe_mod._attach_pipeline_close_ownership))
    mut_src = src.replace(
        "if not class_attached:",
        "if has_ctx and not class_attached:",
        1,
    )
    assert mut_src != src
    ns_mut: dict[str, Any] = {}
    exec(mut_src, h3_pipe_mod.__dict__, ns_mut)
    raw_mut = _FinalNoCtxPipe()
    comp_mut = _OwnedComp()
    res_mut = ns_mut["_attach_pipeline_close_ownership"](raw_mut, (comp_mut,))
    with pytest.raises(AssertionError):
        assert isinstance(res_mut, h3_pipe_mod._OwnedPipelineWrapper)
    with pytest.raises(TypeError):
        with res_mut:
            pass
