"""Comprehensive positive, negative, zero-cycle, subprocess, and mutation tests for SDK R16.5."""

from __future__ import annotations

import copy
import gc
import inspect
import os
import subprocess
import sys
import textwrap
import threading
import types
import weakref
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from quantfunc._enhance import detector as detector_mod
from quantfunc.core import _pipe_hooks
from quantfunc.core import checkpoint_convert as qcc
from quantfunc.core import memory as memory_mod
from quantfunc.core import quant_ops
from quantfunc.core import session as session_mod
from quantfunc.core.config import EngineConfig
from quantfunc.models import base as base_mod
from quantfunc.models import fibo2 as fibo2_mod
from quantfunc.models import krea2 as krea2_mod
from quantfunc.models import ltx25 as ltx25_mod
from quantfunc.models import minimax_h3 as h3_model_mod
from quantfunc.models import moss_image as moss_model_mod
from quantfunc.models import pssr as pssr_mod
from quantfunc.models import vae as vae_mod
from quantfunc.models import wan as wan_mod
from quantfunc.models.upscalers import h3_latent_upscaler as upscaler_mod
from quantfunc.native import capi
from quantfunc.native import handle as handle_mod
from quantfunc.native.handle import QFEngineHandle
from quantfunc.pipelines import base_pipeline as base_pipe_mod
from quantfunc.pipelines import fibo2 as fibo2_pipe_mod
from quantfunc.pipelines import flux2 as flux2_pipe_mod
from quantfunc.pipelines import flux3 as flux3_pipe_mod
from quantfunc.pipelines import http_server as http_mod
from quantfunc.pipelines import ideogram46 as ideogram46_pipe_mod
from quantfunc.pipelines import minimax_h3 as h3_pipe_mod
from quantfunc.pipelines import minimax_h3_image as h3_img_pipe_mod
from quantfunc.pipelines import moss_image as moss_pipe_mod
from quantfunc.pipelines import openh3_regenerate as ohr_mod
from quantfunc.pipelines import pssr as pssr_pipe_mod
from quantfunc.pipelines import qwen_image as qwen_pipe_mod
from quantfunc.pipelines import serving as serving_mod
from quantfunc.pipelines import vsr as vsr_pipe_mod
from quantfunc.pipelines import wan as wan_pipe_mod
from quantfunc.pipelines import zimage as zimage_pipe_mod

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _repo_env(*, include_repo: bool = True) -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    if include_repo:
        prev = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = str(_REPO_ROOT) + (os.pathsep + prev if prev else "")
    else:
        env["PYTHONPATH"] = ""
    return env


def _write_minimal_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> Path:
    import json
    import struct

    header: dict[str, Any] = {}
    body = bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        start = len(body)
        body.extend(raw)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [start, len(body)]}
    hb = json.dumps(header).encode("utf-8")
    pad = (8 - (len(hb) % 8)) % 8
    hb += b" " * pad
    path.write_bytes(struct.pack("<Q", len(hb)) + hb + bytes(body))
    return path


def _make_stub_handle(
    *,
    vram_bytes: int = 1024,
    pending_fn: Any = None,
    device_id: int = 0,
) -> Any:
    class _StubHandle:
        def __init__(self) -> None:
            self.device_id = device_id
            self.xfm = 0x1001
            self.current_session: Any = object()
            self.closed = False
            self.destroy_calls = 0
            self.end_calls = 0
            self.unload_calls: list[int] = []
            self._vram_bytes = vram_bytes

        def reference_audio_pending(self) -> bool:
            if pending_fn is not None:
                return bool(pending_fn())
            return False

        def end_session_if_open(self) -> tuple[bool, bool]:
            self.end_calls += 1
            was_open = self.current_session is not None
            self.current_session = None
            return (was_open, True)

        def resident_vram_bytes(self) -> int:
            return 0 if self.closed else self._vram_bytes

        def unload_vram(self, req_bytes: int = capi.QF_UINT64_MAX) -> int:
            self.unload_calls.append(int(req_bytes))
            return self._vram_bytes

        def unload_sync(self) -> int:
            return self._vram_bytes

        def destroy(self) -> None:
            self.destroy_calls += 1
            self.current_session = None
            self.closed = True

        def fork_rank_view(self, rank: int, *, device_id: int = 0) -> _StubHandle:
            return _StubHandle()

    return _StubHandle()


class _SpyComp:
    def __init__(
        self,
        name: str,
        events: list[str] | None = None,
        *,
        vram: int = 100,
        device_id: int | None = None,
        close_error: BaseException | None = None,
        pending: bool = False,
        with_closed_attr: bool = False,
    ) -> None:
        self.name = name
        self.events = events if events is not None else []
        self.close_calls = 0
        self.destroy_calls = 0
        self.unload_calls: list[tuple[int, str, int | None]] = []
        self.reset_calls = 0
        self._vram = vram
        self.device_id = device_id
        self._close_error = close_error
        self._pending = pending
        self.with_closed_attr = with_closed_attr
        if with_closed_attr:
            self._closed = False

    def reference_audio_pending(self) -> bool:
        return self._pending

    def resident_vram_bytes(self) -> int:
        return self._vram

    def reset_request_state(self) -> None:
        self.reset_calls += 1
        self.events.append(f"reset:{self.name}")

    def unload_vram(
        self,
        bytes_requested: int = capi.QF_UINT64_MAX,
        *,
        mode: str = "offload_to_ram",
        device_id: int | None = None,
    ) -> int:
        self.unload_calls.append((int(bytes_requested), mode, device_id))
        self.events.append(f"unload:{self.name}:{mode}:{device_id}")
        return self._vram

    def close(self) -> None:
        self.close_calls += 1
        self.events.append(f"close:{self.name}")
        if self.with_closed_attr:
            self._closed = True
        if self._close_error is not None:
            raise self._close_error


class _SpyTransformer(_SpyComp):
    _is_quantfunc_transformer = True


class _FakeScheduler:
    def __init__(self, steps: int = 2) -> None:
        self.sigmas = [1.0, 0.5, 0.0][: steps + 1]
        self.timesteps = [1000.0, 500.0][:steps]
        self.step_index = 0
        self.calls: list[str] = []

    def set_timesteps(self, n: int) -> None:
        self.sigmas = [1.0 - i / n for i in range(n + 1)]
        self.timesteps = [1000.0 * (1.0 - i / n) for i in range(n)]
        self.step_index = 0
        self.calls.append("set_timesteps")

    def step(self, model_output: Any, _t: Any, sample: Any) -> Any:
        self.step_index += 1
        self.calls.append(f"step:{self.step_index}")
        return sample


class _FakeXfmForHooks:
    _is_quantfunc_transformer = True

    def __init__(self, name: str = "xfm") -> None:
        self.name = name
        self._handle = _StubForHookHandle()
        self.bound_scheduler = None
        self.end_calls = 0
        self.peer_history: list[tuple[bool | None, str | None]] = []
        self._peer_release_on_last_step: bool | None = None
        self._peer_policy: str | None = None
        self.cursor = 0
        self.fwd_calls = 0

    def forward(self, x: Any = None) -> Any:
        self.fwd_calls += 1
        return x

    def set_bound_scheduler(self, sched: Any) -> None:
        self.bound_scheduler = session_mod._WeakOrDirectRef(sched) if sched is not None else None

    def set_staged_schedule(self, _sched: Any) -> None:
        pass

    def set_sol_sigmas(self, _sigmas: Any) -> None:
        pass

    def set_hook_step_cursor(self, cursor: int) -> None:
        self.cursor = cursor

    def set_peer_handoff(self, *, release_on_last_step: bool | None = None, peer_policy: str | None = None) -> None:
        self.peer_history.append((release_on_last_step, peer_policy))
        self._peer_release_on_last_step = release_on_last_step
        self._peer_policy = peer_policy

    def end_session_if_open(self) -> tuple[bool, bool]:
        self.end_calls += 1
        self._handle.current_session = None
        return (True, True)


class _StubForHookHandle:
    def __init__(self) -> None:
        self.current_session: Any = object()


class _FakePipe:
    def __init__(self, scheduler: Any, transformer: Any, transformer_2: Any = None) -> None:
        self.scheduler = scheduler
        self.transformer = transformer
        self.transformer_2 = transformer_2
        self.guidance_scale = 1.0
        self.do_classifier_free_guidance = False
        self.interrupt = False
        self.free_calls = 0

    def maybe_free_model_hooks(self) -> None:
        self.free_calls += 1


# ── Rows 1-3: [S-P0-1] Open-H3-Regenerate session teardown & M-P0-1 ─────────


def test_s_p0_1_openh3_regen_session_lifecycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sil = tmp_path / "silence_audio_124f.safetensors"
    _write_minimal_safetensors(
        sil,
        {"audio_latent": ("F32", [1, 124, 64], torch.zeros((1, 124, 64), dtype=torch.float32).numpy().tobytes())},
    )
    up_w = tmp_path / "h3_3d_upscaler.safetensors"
    _write_minimal_safetensors(up_w, {"conv.weight": ("F32", [1, 1], b"\x00" * 4)})
    lat = torch.ones((1, 24, 5, 16, 16), dtype=torch.float32)

    events: list[str] = []

    class _MockXfm:
        def __init__(
            self,
            *,
            fail_exc: BaseException | None = None,
            end_mode: str = "end_session_if_open",
            end_exc: BaseException | None = None,
        ) -> None:
            self._handle = SimpleNamespace(current_session=object(), xfm=0x100)
            self.fail_exc = fail_exc
            self.end_mode = end_mode
            self.end_exc = end_exc
            self.end_calls = 0
            if end_mode == "end_session_if_open":
                self.end_session_if_open = self._do_end
            elif end_mode == "end_session":
                self.end_session = self._do_end
            elif end_mode == "handle_only":
                self._handle.end_session_if_open = self._do_end

        def _do_end(self) -> tuple[bool, bool]:
            self.end_calls += 1
            events.append("xfm_end_session")
            self._handle.current_session = None
            if self.end_exc is not None:
                raise self.end_exc
            return (True, True)

        def __call__(self, x: torch.Tensor, **_kw: Any) -> tuple[torch.Tensor]:
            events.append("xfm_step")
            if self.fail_exc is not None:
                raise self.fail_exc
            return (torch.zeros_like(x),)

    class _MockRuntime:
        def ensure_lib(self, **_kw: Any) -> None:
            pass

        def requires_device_ptrs(self) -> bool:
            return False

        def set_step_roi(self, _xfm: Any, _ptr: Any, roi: Any) -> None:
            events.append("roi_reset(None)" if roi is None else "roi_set")

        def run_native_upscaler(self, x: torch.Tensor, *, lat_h: int, lat_w: int, **_kw: Any) -> torch.Tensor:
            return torch.zeros((x.shape[0], x.shape[1], x.shape[2], lat_h, lat_w), dtype=x.dtype)

    import quantfunc.pipelines.minimax_h3 as h3_pm

    def _fake_decode(_vae: Any, z: torch.Tensor) -> torch.Tensor:
        events.append("vae_decode")
        return torch.zeros((z.shape[0], 3, z.shape[2], z.shape[3] * 16, z.shape[4] * 16))

    monkeypatch.setattr(h3_pm, "_decode_h3_latent_to_01", _fake_decode)

    def _make_pipe(xfm: Any, sigmas: list[float] | None = None) -> ohr_mod.QuantFuncOpenH3RegeneratePipeline:
        p = ohr_mod.load_openh3_regenerate_pipeline(
            transformer=xfm,
            vae=object(),
            variant="regenerate_2k",
            silence_audio_path=sil,
            upscale_model_path=up_w,
        )
        p._runtime = _MockRuntime()  # type: ignore[assignment]
        if sigmas is not None:
            p.sigmas = sigmas
        return p

    # 1. Normal path: all xfm_step < roi_reset(None) < xfm_end_session < vae_decode
    events.clear()
    xfm_ok = _MockXfm()
    pipe_ok = _make_pipe(xfm_ok)
    out = pipe_ok(lat)
    assert out.roi_reset_verified is True
    assert xfm_ok._handle.current_session is None
    assert xfm_ok.end_calls == 1
    end_idx = events.index("xfm_end_session")
    dec_idx = events.index("vae_decode")
    last_roi_idx = len(events) - 1 - events[::-1].index("roi_reset(None)")
    step_idxs = [i for i, e in enumerate(events) if e == "xfm_step"]
    assert step_idxs and max(step_idxs) < last_roi_idx < end_idx < dec_idx

    # 2. Only end_session() / handle_only / 0-step boundary
    for mode in ("end_session", "handle_only"):
        events.clear()
        xfm_m = _MockXfm(end_mode=mode)
        _make_pipe(xfm_m)(lat)
        assert xfm_m.end_calls == 1
        assert events.index("xfm_end_session") < events.index("vae_decode")

    events.clear()
    xfm_zero = _MockXfm()
    with monkeypatch.context() as mp:
        mp.setattr(ohr_mod, "build_openh3_regen_sigmas", lambda *_a, **_kw: [0.0])
        _make_pipe(xfm_zero)(lat)
    assert xfm_zero.end_calls == 1
    assert "xfm_step" not in events

    # 3. Exceptions inside DiT loop still end session + reset ROI, never run VAE
    for exc_cls in (RuntimeError, MemoryError, KeyboardInterrupt):
        events.clear()
        orig_exc = exc_cls("loop boom")
        xfm_err = _MockXfm(fail_exc=orig_exc)
        with pytest.raises(exc_cls, match="loop boom"):
            _make_pipe(xfm_err)(lat)
        assert xfm_err.end_calls == 1
        assert "vae_decode" not in events
        err_steps = [i for i, e in enumerate(events) if e == "xfm_step"]
        err_last_roi = len(events) - 1 - events[::-1].index("roi_reset(None)")
        assert err_steps and max(err_steps) < err_last_roi < events.index("xfm_end_session")
        assert events[-1] == "xfm_end_session"

    # 4. Cleanup BaseException never masks loop_err; when no loop_err, cleanup error propagates
    for cleanup_exc in (RuntimeError("cleanup boom"), KeyboardInterrupt("cleanup ctrl-c")):
        events.clear()
        xfm_both = _MockXfm(fail_exc=RuntimeError("primary loop err"), end_exc=cleanup_exc)
        with pytest.raises(RuntimeError, match="primary loop err"):
            _make_pipe(xfm_both)(lat)
        assert xfm_both.end_calls == 1
        both_steps = [i for i, e in enumerate(events) if e == "xfm_step"]
        both_last_roi = len(events) - 1 - events[::-1].index("roi_reset(None)")
        assert both_steps and max(both_steps) < both_last_roi < events.index("xfm_end_session")
        assert events[-1] == "xfm_end_session"

    xfm_cleanup_only = _MockXfm(end_exc=RuntimeError("solo cleanup boom"))
    with pytest.raises(RuntimeError, match="solo cleanup boom"):
        _make_pipe(xfm_cleanup_only)(lat)

    # 5. Mutation M-P0-1: removing _end_transformer_session(self.transformer) turns ordering assertion RED
    src = textwrap.dedent(inspect.getsource(ohr_mod.QuantFuncOpenH3RegeneratePipeline.__call__))
    mut_src = src.replace(
        "was_open_end, ended_end = _end_transformer_session(self.transformer)",
        "was_open_end, ended_end = (False, True)",
        1,
    )
    assert mut_src != src
    ns_mut: dict[str, Any] = {}
    exec(mut_src, ohr_mod.__dict__, ns_mut)
    events.clear()
    xfm_mut = _MockXfm()
    pipe_mut = _make_pipe(xfm_mut)
    ns_mut["__call__"](pipe_mut, lat)
    with pytest.raises(AssertionError):
        assert "xfm_end_session" in events and events.index("xfm_end_session") < events.index("vae_decode")


# ── Rows 4-7: [S-P0-2] _pipe_hooks zero cycles, Arm A, deepcopy & mutations ─


def test_s_p0_2_pipe_hooks_zero_cycles_gc_disabled() -> None:
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        # Single transformer
        sched = _FakeScheduler(steps=2)
        xfm = _FakeXfmForHooks("single")
        pipe = _FakePipe(sched, xfm)
        w_pipe, w_sched, w_xfm = weakref.ref(pipe), weakref.ref(sched), weakref.ref(xfm)
        _pipe_hooks.attach_session_hooks(pipe)
        w_state = weakref.ref(pipe.__dict__[_pipe_hooks._HOOK_STATE_ATTR])
        sched.set_timesteps(2)
        sched.step(None, 0, None)
        sched.step(None, 1, None)
        pipe.maybe_free_model_hooks()
        del pipe, sched, xfm
        assert w_pipe() is None
        assert w_sched() is None
        assert w_xfm() is None
        assert w_state() is None

        # Dual transformer with >=2 switches (triggers co_resident_pair saved_peer_handoffs)
        sched2 = _FakeScheduler(steps=4)
        xfm1 = _FakeXfmForHooks("x1")
        xfm2 = _FakeXfmForHooks("x2")
        pipe2 = _FakePipe(sched2, xfm1, xfm2)
        refs = (
            weakref.ref(pipe2),
            weakref.ref(sched2),
            weakref.ref(xfm1),
            weakref.ref(xfm2),
            weakref.ref(xfm1._handle),
            weakref.ref(xfm2._handle),
        )
        _pipe_hooks.attach_session_hooks(pipe2)
        w_state2 = weakref.ref(pipe2.__dict__[_pipe_hooks._HOOK_STATE_ATTR])
        sched2.set_timesteps(4)
        xfm1.forward(1)
        sched2.step(None, 0, None)
        xfm2.forward(2)  # switch 1
        sched2.step(None, 1, None)
        xfm1.forward(3)  # switch 2 -> co_resident_pair
        assert xfm1._peer_policy == "co_resident_pair"
        sched2.step(None, 2, None)
        sched2.step(None, 3, None)
        pipe2.maybe_free_model_hooks()
        del pipe2, sched2, xfm1, xfm2
        assert all(r() is None for r in refs)
        assert w_state2() is None
    finally:
        if was_enabled:
            gc.enable()


def test_s_p0_2_preexisting_bound_method_in_dict_zero_cycles(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def _custom_step(self: Any, model_output: Any, t: Any, sample: Any) -> Any:
        calls.append("custom_step")
        self.step_index += 1
        return sample

    def _custom_fwd(self: Any, x: Any = None) -> Any:
        calls.append(f"custom_fwd:{self.name}")
        return x

    def _custom_free(self: Any) -> None:
        calls.append("custom_free")

    # (1) gc.disable() immediate zero-ref release without detach
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        sched = _FakeScheduler(steps=2)
        xfm1 = _FakeXfmForHooks("a")
        xfm2 = _FakeXfmForHooks("b")
        pipe = _FakePipe(sched, xfm1, xfm2)
        sched.step = types.MethodType(_custom_step, sched)  # type: ignore[method-assign]
        xfm1.forward = types.MethodType(_custom_fwd, xfm1)  # type: ignore[method-assign]
        pipe.maybe_free_model_hooks = types.MethodType(_custom_free, pipe)  # type: ignore[method-assign]
        refs = (weakref.ref(pipe), weakref.ref(sched), weakref.ref(xfm1), weakref.ref(xfm2))
        _pipe_hooks.attach_session_hooks(pipe)
        del pipe, sched, xfm1, xfm2
        assert all(r() is None for r in refs)
    finally:
        if was_enabled:
            gc.enable()

    # (2) detach_session_hooks restores exact bound MethodType on all three objects
    sched_d = _FakeScheduler(steps=2)
    xfm1_d = _FakeXfmForHooks("a")
    xfm2_d = _FakeXfmForHooks("b")
    pipe_d = _FakePipe(sched_d, xfm1_d, xfm2_d)
    sched_d.step = types.MethodType(_custom_step, sched_d)  # type: ignore[method-assign]
    xfm1_d.forward = types.MethodType(_custom_fwd, xfm1_d)  # type: ignore[method-assign]
    pipe_d.maybe_free_model_hooks = types.MethodType(_custom_free, pipe_d)  # type: ignore[method-assign]
    _pipe_hooks.attach_session_hooks(pipe_d)
    _pipe_hooks.detach_session_hooks(pipe_d)
    assert isinstance(sched_d.__dict__["step"], types.MethodType)
    assert sched_d.__dict__["step"].__self__ is sched_d
    assert isinstance(xfm1_d.__dict__["forward"], types.MethodType)
    assert xfm1_d.__dict__["forward"].__self__ is xfm1_d
    assert isinstance(pipe_d.__dict__["maybe_free_model_hooks"], types.MethodType)
    assert pipe_d.__dict__["maybe_free_model_hooks"].__self__ is pipe_d
    assert _pipe_hooks._HOOK_STATE_ATTR not in pipe_d.__dict__
    calls.clear()
    sched_d.step(None, 0, None)
    xfm1_d.forward(1)
    pipe_d.maybe_free_model_hooks()
    assert calls == ["custom_step", "custom_fwd:a", "custom_free"]

    # (3) Mutation M-P0-2b: via REAL attach_session_hooks + _PipeHookState (no manual _leak)
    save_src = textwrap.dedent(inspect.getsource(_pipe_hooks._save_and_wrap))
    mut_save_src = save_src.replace(
        "saved[attr] = (_BOUND_METHOD_MARKER, prev.__func__)",
        "saved[attr] = prev",
        1,
    )
    assert mut_save_src != save_src
    ns_save: dict[str, Any] = {}
    exec(mut_save_src, _pipe_hooks.__dict__, ns_save)
    gc.disable()
    try:
        with monkeypatch.context() as mp:
            mp.setattr(_pipe_hooks, "_save_and_wrap", ns_save["_save_and_wrap"])
            pm = _FakePipe(_FakeScheduler(steps=1), _FakeXfmForHooks())
            pm.maybe_free_model_hooks = types.MethodType(_custom_free, pm)  # type: ignore[method-assign]
            w_pm = weakref.ref(pm)
            _pipe_hooks.attach_session_hooks(pm)
            del pm
            with pytest.raises(AssertionError):
                assert w_pm() is None
    finally:
        gc.collect()
        if was_enabled:
            gc.enable()


def test_s_p0_2_deepcopy_no_owner_id_and_edge_cases() -> None:
    sched = _FakeScheduler(steps=2)
    xfm = _FakeXfmForHooks()
    pipe = _FakePipe(sched, xfm)
    _pipe_hooks.attach_session_hooks(pipe)

    hook = sched.__dict__["step"]
    assert not hasattr(hook, "_owner_id")
    assert not hasattr(hook, "_orig_method")
    assert hook.__name__ == "step"
    assert hook.__self__ is sched

    # deepcopy unwraps cleanly and calling copy does NOT trigger primary hook
    sched_copy = copy.deepcopy(sched)
    assert isinstance(sched_copy.step, types.MethodType)
    assert sched_copy.step.__self__ is sched_copy
    sched_copy.step(None, 0, None)
    assert xfm.cursor == 0

    # Pipe GC'd while standalone sched remains alive -> original method still runs safely
    del pipe
    assert sched.step(None, 0, "ok") == "ok"

    # Orphaned bound wrapper called after sched is GC'd raises ReferenceError
    orphan_step = sched.step
    old_id = id(sched)
    hook_ref = sched.__dict__["step"]
    del sched
    with pytest.raises(ReferenceError):
        orphan_step(None, 0, None)

    # Address-reuse defense: fake object registered at memo[old_id] is NOT bound
    fake_reused = _FakeScheduler(steps=1)
    copied_hook = copy.deepcopy(hook_ref, {old_id: fake_reused})
    assert getattr(copied_hook, "__self__", None) is not fake_reused

    # SimpleNamespace (non-weakrefable) pipeline attaches and detaches cleanly
    ns_pipe = SimpleNamespace(
        scheduler=SimpleNamespace(sigmas=[1.0, 0.0], timesteps=[1000.0], set_timesteps=lambda _n: None, step=lambda *a: None),
        transformer=xfm,
    )
    _pipe_hooks.attach_session_hooks(ns_pipe)
    _pipe_hooks.detach_session_hooks(ns_pipe)
    assert _pipe_hooks._HOOK_STATE_ATTR not in ns_pipe.__dict__

    # Mutation M-P0-2a: storing strong _orig_method leaks scheduler under gc.disable()
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        s_mut = _FakeScheduler(steps=1)
        w_sm = weakref.ref(s_mut)

        class _LeakyHook(_pipe_hooks._DeepcopySafeMethodHook):
            def __init__(self, owner: Any, orig_method: Any, wrapper: Any) -> None:
                self._orig_method = orig_method
                super().__init__(owner, orig_method.__func__, None, wrapper)

        s_mut.__dict__["step"] = _LeakyHook(s_mut, s_mut.step, lambda *a, **k: None)
        del s_mut
        with pytest.raises(AssertionError):
            assert w_sm() is None
    finally:
        gc.collect()
        if was_enabled:
            gc.enable()


# ── Rows 8-10: [S-P1-1] Transformer WeakMethod callbacks & MOSS session ─────


def _make_model_configs() -> dict[str, dict[str, Any]]:
    return {
        "krea2": {"num_layers": 2, "hidden_size": 64, "num_attention_heads": 4, "in_channels": 16, "out_channels": 16, "joint_attention_dim": 64},
        "wan": {"dim": 3072, "in_dim": 48, "out_dim": 48, "ffn_dim": 14336, "num_layers": 30, "text_dim": 4096},
        "fibo2": {"in_channels": 16, "dim": 64, "n_layers": 2, "cap_feat_dim": 64, "injection_layers": [0]},
        "minimax_h3": {"hidden_size": 64, "num_attention_heads": 4, "in_channels": 24, "out_channels": 24, "num_layers": 2, "text_dim": 64},
        "moss_image": {"latent_channels": 16, "text_dim": 64, "hidden_size": 64, "num_attention_heads": 4, "in_channels": 16, "out_channels": 16, "num_layers": 2},
    }


def _construct_base_like_xfm(cls: type, arch: str, cfg: dict[str, Any], *, extra_kw: dict[str, Any] | None = None) -> tuple[Any, Any]:
    hdl = _make_stub_handle(device_id=0)
    kw: dict[str, Any] = {
        "handle": hdl,
        "config": cfg,
        "engine_config": EngineConfig(model_arch=arch, device_id=0),
        "device_id": 0,
    }
    if extra_kw:
        kw.update(extra_kw)
    xfm = cls(**kw)
    return xfm, hdl


def test_s_p1_1_transformer_weakmethod_zero_cycles_gc_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    cfgs = _make_model_configs()
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        # Krea2
        k_xfm, k_hdl = _construct_base_like_xfm(krea2_mod.QuantFuncKrea2Transformer2DModel, "krea2", cfgs["krea2"])
        k_xfm._session_ctx_keepalive[1] = torch.zeros(1)
        k_xfm._session_tracker._on_session_reset()
        assert not k_xfm._session_ctx_keepalive
        wk, wh = weakref.ref(k_xfm), weakref.ref(k_hdl)
        del k_xfm, k_hdl
        assert wk() is None and wh() is None

        # Wan (real constructor + to("cuda:1") still clears _packed_b2_ctx_cache)
        w_xfm, w_hdl = _construct_base_like_xfm(wan_mod.QuantFuncWanTransformer3DModel, "wan", cfgs["wan"])
        w_xfm._packed_b2_ctx_cache[("k",)] = torch.zeros(1)
        w_xfm._session_tracker._on_session_reset()
        assert not w_xfm._packed_b2_ctx_cache
        # Simulate cross-GPU to() rebuild of tracker & lora_manager
        monkeypatch.setattr(
            QFEngineHandle,
            "create",
            classmethod(lambda cls, *_a, **_kw: _make_stub_handle(device_id=1)),
        )
        w_xfm._lib = object()
        w_xfm._weights_path = "/fake/wan.safetensors"
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(base_mod, "sync_native_auth_config", lambda *_a, **_kw: None)
        w_xfm.to("cuda:1")
        w_xfm._packed_b2_ctx_cache[("after_to",)] = torch.zeros(1)
        w_xfm._session_tracker._on_session_reset()
        assert not w_xfm._packed_b2_ctx_cache
        ww, wwh = weakref.ref(w_xfm), weakref.ref(w_hdl)
        del w_xfm, w_hdl
        assert ww() is None and wwh() is None

        # Fibo2 (including sampling_session)
        f_xfm, f_hdl = _construct_base_like_xfm(fibo2_mod.QuantFuncFibo2Transformer, "fibo2", cfgs["fibo2"])
        f_xfm._packed_b2_ctx_cache[("f",)] = torch.zeros(1)
        sess = f_xfm.sampling_session(width=64, height=64, num_steps=2)
        assert callable(sess.on_session_end)
        sess.on_session_end()
        assert not f_xfm._packed_b2_ctx_cache
        wf, wfh, ws = weakref.ref(f_xfm), weakref.ref(f_hdl), weakref.ref(sess)
        del sess, f_xfm, f_hdl
        assert wf() is None and wfh() is None and ws() is None

        # MiniMax-H3 + create_rank_pinned_view(0) (shared _lora_manager WeakMethod)
        h_xfm, h_hdl = _construct_base_like_xfm(
            h3_model_mod.QuantFuncMiniMaxH3Transformer3DModel, "minimax_h3", cfgs["minimax_h3"]
        )
        view = h_xfm.create_rank_pinned_view(0)
        wh3, wh3h, wv, wvh = (
            weakref.ref(h_xfm),
            weakref.ref(h_hdl),
            weakref.ref(view),
            weakref.ref(view._handle),
        )
        del view, h_xfm, h_hdl
        assert wh3() is None and wh3h() is None and wv() is None and wvh() is None

        # MOSSImage + sampling_session
        m_xfm, m_hdl = _construct_base_like_xfm(
            moss_model_mod.QuantFuncMOSSImageTransformer2DModel, "moss_image", cfgs["moss_image"]
        )
        msess = m_xfm.sampling_session(width=64, height=64, num_steps=2)
        wm, wmh, wms = weakref.ref(m_xfm), weakref.ref(m_hdl), weakref.ref(msess)
        del msess, m_xfm, m_hdl
        assert wm() is None and wmh() is None and wms() is None

        # Mutation M-P1-1: strong bound method on _session_tracker._on_session_reset leaks xfm
        mut_xfm, mut_hdl = _construct_base_like_xfm(krea2_mod.QuantFuncKrea2Transformer2DModel, "krea2", cfgs["krea2"])
        mut_xfm._session_tracker._on_session_reset = mut_xfm._clear_session_bind_caches
        w_mut = weakref.ref(mut_xfm)
        del mut_xfm, mut_hdl
        with pytest.raises(AssertionError):
            assert w_mut() is None
    finally:
        gc.collect()
        if was_enabled:
            gc.enable()


def test_s_p1_1_moss_sampling_session_full_lifecycle() -> None:
    cfgs = _make_model_configs()
    xfm, _ = _construct_base_like_xfm(
        moss_model_mod.QuantFuncMOSSImageTransformer2DModel, "moss_image", cfgs["moss_image"]
    )
    bias_opts = {"context_attention_biases": [{"cfg_context_key": 1, "bias": [0.0, 0.5]}]}

    class _SessionAwareHandle:
        def __init__(self) -> None:
            self.current_session: Any = None
            self.fail_begin = False

        def end_session_if_open(self) -> tuple[bool, bool]:
            was = self.current_session is not None
            self.current_session = None
            return (was, True)

        def session_begin(self, *_a: Any, **_kw: Any) -> Any:
            if self.fail_begin:
                raise RuntimeError("begin boom")
            tok = object()
            self.current_session = tok
            return tok

        def session_end(self, _tok: Any) -> bool:
            self.current_session = None
            return True

        def reference_audio_pending(self) -> bool:
            return False

    h = _SessionAwareHandle()
    xfm._handle = h  # type: ignore[assignment]
    xfm._session_tracker._handle = h  # type: ignore[assignment]

    # 1. Normal enter keeps bound bias digests/wire; exit clears both to None
    with xfm.sampling_session(width=64, height=64, num_steps=2, options=bias_opts):
        assert xfm._bound_session_bias_digests is not None
        assert xfm._bound_session_biases_wire is not None
    assert xfm._bound_session_bias_digests is None
    assert xfm._bound_session_biases_wire is None

    # 2. session_begin failure clears both to None
    h.fail_begin = True
    with pytest.raises(RuntimeError, match="begin boom"):
        with xfm.sampling_session(width=64, height=64, num_steps=2, options=bias_opts):
            pass
    assert xfm._bound_session_bias_digests is None
    assert xfm._bound_session_biases_wire is None

    # 3. Dead owner callback is a safe no-op under gc.disable()
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        xfm2, _ = _construct_base_like_xfm(
            moss_model_mod.QuantFuncMOSSImageTransformer2DModel, "moss_image", cfgs["moss_image"]
        )
        sess2 = xfm2.sampling_session(width=64, height=64, num_steps=2, options=bias_opts)
        cb = sess2.on_session_end
        w_x2, w_s2 = weakref.ref(xfm2), weakref.ref(sess2)
        del sess2, xfm2
        assert w_x2() is None and w_s2() is None
        assert cb() is None
    finally:
        if was_enabled:
            gc.enable()


# ── Rows 11-15: [S-P1-2] Unified BaseQuantFuncPipeline & ServingPipeline ───


def test_s_p1_2_base_pipeline_close_detach_error_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []

    class _P(base_pipe_mod.BaseQuantFuncPipeline):
        def __init__(self) -> None:
            self.text_encoder = _SpyComp("te", events)
            self.vae = _SpyComp("vae", events, close_error=RuntimeError("vae boom"))
            self.transformer = _SpyTransformer("xfm", events)

    pipe = _P()

    def _boom_detach(_p: Any) -> None:
        events.append("detach")
        raise RuntimeError("detach boom")

    monkeypatch.setattr(base_pipe_mod, "detach_session_hooks", _boom_detach)
    with pytest.raises(RuntimeError, match="detach boom"):
        pipe.close()
    assert pipe.text_encoder.close_calls == 1
    assert pipe.vae.close_calls == 1
    assert pipe.transformer.close_calls == 1
    assert events == ["detach", "close:te", "close:vae", "close:xfm"]


def test_s_p1_2_eight_standalone_pipelines_unified_lifecycle(monkeypatch: pytest.MonkeyPatch) -> None:
    all_pipe_classes = [
        moss_pipe_mod.QuantFuncMOSSImagePipeline,
        fibo2_pipe_mod.QuantFuncFibo2Pipeline,
        flux2_pipe_mod.QuantFuncFlux2Pipeline,
        flux3_pipe_mod.QuantFuncFlux3Pipeline,
        ideogram46_pipe_mod.QuantFuncIdeogram46Pipeline,
        qwen_pipe_mod.QuantFuncQwenImagePipeline,
        wan_pipe_mod.QuantFuncWanPipeline,
        zimage_pipe_mod.QuantFuncZImagePipeline,
        pssr_pipe_mod.QuantFuncPSSRPipeline,
        vsr_pipe_mod._BaseQuantFuncVsrPipeline,
        ohr_mod.QuantFuncOpenH3RegeneratePipeline,
    ]
    for cls in all_pipe_classes:
        assert issubclass(cls, base_pipe_mod.BaseQuantFuncPipeline), f"{cls} must inherit BaseQuantFuncPipeline"
        inst = object.__new__(cls)
        tx = _SpyTransformer(f"{cls.__name__}_x", vram=40, device_id=0)
        tv = _SpyComp(f"{cls.__name__}_v", vram=20, device_id=0)
        tt = _SpyComp(f"{cls.__name__}_t", vram=10, device_id=0)
        inst.transformer = tx
        inst.vae = tv
        inst.text_encoder = tt
        inst.scheduler = _FakeScheduler(steps=1)
        _pipe_hooks.attach_session_hooks(inst)
        assert inst.unload_vram() == 70
        with inst:
            assert _pipe_hooks._HOOK_STATE_ATTR in inst.__dict__
        assert _pipe_hooks._HOOK_STATE_ATTR not in inst.__dict__
        assert tx.close_calls == 1 and tv.close_calls == 1 and tt.close_calls == 1

    # Build a dual-expert Wan pipe and verify zero double-counting, zero recursion, single finalize
    drain_calls = 0
    empty_calls = 0
    orig_drain = memory_mod._drain_deferred_raw_c_destroys
    orig_empty = memory_mod._best_effort_empty_cuda_cache

    def _spy_drain(*, suppress_errors: bool = True) -> int:
        nonlocal drain_calls
        drain_calls += 1
        return orig_drain(suppress_errors=suppress_errors)

    def _spy_empty(dev_id: int | None) -> None:
        nonlocal empty_calls
        empty_calls += 1
        orig_empty(dev_id)

    monkeypatch.setattr(memory_mod, "_drain_deferred_raw_c_destroys", _spy_drain)
    monkeypatch.setattr(memory_mod, "_best_effort_empty_cuda_cache", _spy_empty)

    xfm1 = _SpyTransformer("xfm1", vram=100, device_id=0)
    xfm2 = _SpyTransformer("xfm2", vram=200, device_id=1)
    vae = _SpyComp("vae", vram=300, device_id=1)
    te = torch.nn.Identity()
    wan_pipe = wan_pipe_mod.QuantFuncWanPipeline(
        transformer=xfm1,  # type: ignore[arg-type]
        transformer_2=xfm2,  # type: ignore[arg-type]
        vae=vae,
        text_encoder=te,
    )
    assert wan_pipe.resident_vram_bytes() == 600  # no expert_router double count

    # 1. pipe.unload_vram() -> 0 recursion, exactly 1 finalize
    drain_calls = empty_calls = 0
    assert wan_pipe.unload_vram(device_id=0) == 100
    assert len(xfm1.unload_calls) == 1
    assert len(xfm2.unload_calls) == 0
    assert len(vae.unload_calls) == 0
    assert drain_calls == 1 and empty_calls == 1

    # 2. memory.unload_vram(pipe) -> exactly 1 finalize
    drain_calls = empty_calls = 0
    assert memory_mod.unload_vram(wan_pipe, device_id=1) == 500
    assert len(xfm2.unload_calls) == 1 and len(vae.unload_calls) == 1
    assert drain_calls == 1 and empty_calls == 1

    # 3. memory.unload_vram([p1, p2]) -> exactly 1 finalize total
    p2 = flux2_pipe_mod.QuantFuncFlux2Pipeline(
        transformer=_SpyTransformer("f2_x", vram=50, device_id=0),  # type: ignore[arg-type]
        vae=_SpyComp("f2_v", vram=25, device_id=0),
        text_encoder=_SpyComp("f2_te", vram=10, device_id=0),
    )
    drain_calls = empty_calls = 0
    assert memory_mod.unload_vram([wan_pipe, p2]) == 685
    assert drain_calls == 1 and empty_calls == 1

    # 4. with pipe: detaches hooks & closes all owned components (skipping nn.Identity safely)
    wan_pipe.scheduler = _FakeScheduler(steps=1)
    _pipe_hooks.attach_session_hooks(wan_pipe)
    with wan_pipe:
        assert _pipe_hooks._HOOK_STATE_ATTR in wan_pipe.__dict__
    assert _pipe_hooks._HOOK_STATE_ATTR not in wan_pipe.__dict__
    assert xfm1.close_calls == 1 and xfm2.close_calls == 1 and vae.close_calls == 1

    # 5. Mutation M-P1-2a: bypassing _unload_vram_inner triggers RecursionError
    class _RecursivePipe(base_pipe_mod.BaseQuantFuncPipeline):
        _unload_vram_inner = None  # type: ignore[assignment]

        def unload_vram(self, bytes_requested: int | None = None, *, mode: str = "offload_to_ram", device_id: int | None = None) -> int:
            return memory_mod.unload_vram(self, bytes_requested, mode=mode, device_id=device_id)

    rp = _RecursivePipe()
    rp.transformer = _SpyTransformer("rx")
    with pytest.raises(RecursionError):
        rp.unload_vram()


def test_s_p1_2_serving_pipeline_close_ownership_matrix() -> None:
    # (i) BaseQuantFuncPipeline: authoritative pipe.close() closes each component once
    class _BaseP(base_pipe_mod.BaseQuantFuncPipeline):
        def __init__(self) -> None:
            self.transformer = _SpyTransformer("xfm")
            self.vae = _SpyComp("vae")
            self.text_encoder = _SpyComp("te")

    bp = _BaseP()
    serving_mod.ServingPipeline(bp).close()
    assert bp.transformer.close_calls == 1
    assert bp.vae.close_calls == 1
    assert bp.text_encoder.close_calls == 1

    # (ii) QuantFuncMiniMaxH3ImagePipeline (M13): external transformer MUST NOT be closed
    ext_xfm = _SpyTransformer("ext_xfm")
    owned_vae = _SpyComp("owned_vae")
    owned_te = _SpyComp("owned_te")
    h3_img = h3_img_pipe_mod.QuantFuncMiniMaxH3ImagePipeline(
        transformer=ext_xfm,  # type: ignore[arg-type]
        vae=owned_vae,
        text_encoder=owned_te,
        _owned_components=(owned_vae, owned_te),
    )
    serving_mod.ServingPipeline(h3_img).close()
    assert owned_vae.close_calls == 1
    assert owned_te.close_calls == 1
    assert ext_xfm.close_calls == 0

    # (iii) Custom pipe WITH close() whose components lack _closed: zero double-close
    class _CustomWithClose:
        def __init__(self) -> None:
            self.transformer = _SpyTransformer("c_xfm", with_closed_attr=False)
            self.vae = _SpyComp("c_vae", with_closed_attr=False)
            self.text_encoder = _SpyComp("c_te", with_closed_attr=False)

        def close(self) -> None:
            self.transformer.close()
            self.vae.close()
            self.text_encoder.close()

    cp = _CustomWithClose()
    serving_mod.ServingPipeline(cp).close()
    assert cp.transformer.close_calls == 1
    assert cp.vae.close_calls == 1
    assert cp.text_encoder.close_calls == 1

    # (iv) Bare diffusers-like pipe WITHOUT close(): all 6 components closed exactly once
    bare = SimpleNamespace(
        transformer=_SpyTransformer("b_xfm"),
        vae=_SpyComp("b_vae"),
        audio_vae=_SpyComp("b_avae"),
        text_encoder=_SpyComp("b_te", close_error=RuntimeError("te close err")),
        text_encoder_2=_SpyComp("b_te2"),
        upscaler=_SpyComp("b_up"),
    )
    with pytest.raises(RuntimeError, match="te close err"):
        serving_mod.ServingPipeline(bare).close()
    for name in ("transformer", "vae", "audio_vae", "text_encoder", "text_encoder_2", "upscaler"):
        assert getattr(bare, name).close_calls == 1

    # (iv-b) Seat A explicit amendment: pipe WITHOUT close() BUT WITH unload_vram() + non-transformer children
    class _NoCloseWithUnload:
        def __init__(self) -> None:
            self.transformer = _SpyTransformer("ncu_xfm")
            self.vae = _SpyComp("ncu_vae")
            self.text_encoder = _SpyComp("ncu_te")
            self.audio_vae = _SpyComp("ncu_avae")
            self.upscaler = _SpyComp("ncu_up")
            self.components = {
                "transformer": self.transformer,
                "vae": self.vae,
                "text_encoder": self.text_encoder,
                "audio_vae": self.audio_vae,
                "upscaler": self.upscaler,
            }

        def unload_vram(self, *_a: Any, **_kw: Any) -> int:
            return 0

    ncu = _NoCloseWithUnload()
    serving_mod.ServingPipeline(ncu).close()
    for name in ("transformer", "vae", "text_encoder", "audio_vae", "upscaler"):
        assert getattr(ncu, name).close_calls == 1

    # (v) Nested reference_audio_pending() protection via BaseQuantFuncPipeline + ServingPipeline
    class _PendingPipe(base_pipe_mod.BaseQuantFuncPipeline):
        def __init__(self) -> None:
            self.transformer = _SpyTransformer("p_xfm", pending=True)
            self.vae = _SpyComp("p_vae")

    pp = _PendingPipe()
    sp = serving_mod.ServingPipeline(pp)
    sp.unload_vram(mode="release_all")
    assert pp.transformer.close_calls == 0
    assert sp.status()["closed"] is False

    # (vi) _OwnedPipelineWrapper.close() detaches hooks from BOTH wrapper and wrapped
    for hook_on_wrapped in (True, False):
        inner = _FakePipe(_FakeScheduler(steps=1), _FakeXfmForHooks("inner"))
        owned_comp = _SpyComp("ow")
        wrapper = h3_pipe_mod._OwnedPipelineWrapper(inner, (owned_comp,))
        _pipe_hooks.attach_session_hooks(inner if hook_on_wrapped else wrapper)
        wrapper.close()
        assert _pipe_hooks._HOOK_STATE_ATTR not in inner.__dict__
        assert _pipe_hooks._HOOK_STATE_ATTR not in wrapper.__dict__
        assert owned_comp.close_calls == 1

    # (vii) Mutations M-P1-2b/c
    close_src = textwrap.dedent(inspect.getsource(serving_mod.ServingPipeline.close))
    mut_b = close_src.replace(
        "for attr in _memory._PIPELINE_COMPONENT_ATTRS:",
        "for attr in ():",
        1,
    )
    assert mut_b != close_src
    ns_b: dict[str, Any] = {}
    exec(mut_b, serving_mod.__dict__, ns_b)
    bare_m = SimpleNamespace(
        transformer=_SpyTransformer("m_xfm"),
        vae=_SpyComp("m_vae"),
        text_encoder=_SpyComp("m_te"),
    )
    sp_m = serving_mod.ServingPipeline(bare_m)
    ns_b["close"](sp_m)
    with pytest.raises(AssertionError):
        assert bare_m.vae.close_calls == 1 and bare_m.text_encoder.close_calls == 1

    mut_c = close_src.replace(
        "if callable(pipe_close):",
        "if False:",
        1,
    )
    assert mut_c != close_src
    ns_c: dict[str, Any] = {}
    exec(mut_c, serving_mod.__dict__, ns_c)
    ext_m = _SpyTransformer("ext_m")
    img_m = h3_img_pipe_mod.QuantFuncMiniMaxH3ImagePipeline(
        transformer=ext_m,  # type: ignore[arg-type]
        vae=_SpyComp("v_m"),
        text_encoder=_SpyComp("t_m"),
        _owned_components=(),
    )
    sp_c = serving_mod.ServingPipeline(img_m)
    ns_c["close"](sp_c)
    with pytest.raises(AssertionError):
        assert ext_m.close_calls == 0


# ── Rows 16-20: [S-P1-3] Global caches, exact tokens, zero cold CUDA, drains ─


def test_s_p1_3_quant_ops_clear_caches() -> None:
    with quant_ops._CACHE_LOCK:
        saved_o = dict(quant_ops._ORTHOGONAL_CACHE)
        saved_r = dict(quant_ops._ROPE_LUT_CACHE)
        quant_ops._ORTHOGONAL_CACHE.clear()
        quant_ops._ROPE_LUT_CACHE.clear()
    try:
        cpu_t = torch.zeros(1)
        quant_ops._ORTHOGONAL_CACHE[(4, ("cpu", None), torch.float32)] = cpu_t
        quant_ops._ORTHOGONAL_CACHE[(4, ("cuda", 0), torch.float32)] = cpu_t
        quant_ops._ORTHOGONAL_CACHE[(4, ("cuda", 1), torch.float32)] = cpu_t
        quant_ops._ROPE_LUT_CACHE[(1, 1, 1, 6, 10.0, ("cpu", None), torch.float32)] = cpu_t
        quant_ops._ROPE_LUT_CACHE[(1, 1, 1, 6, 10.0, ("cuda", 0), torch.float32)] = cpu_t
        quant_ops._ROPE_LUT_CACHE[(1, 1, 1, 6, 10.0, ("cuda", 1), torch.float32)] = cpu_t

        assert quant_ops.clear_caches(device_id=0) == 2
        assert (4, ("cuda", 0), torch.float32) not in quant_ops._ORTHOGONAL_CACHE
        assert (4, ("cuda", 1), torch.float32) in quant_ops._ORTHOGONAL_CACHE
        assert (4, ("cpu", None), torch.float32) in quant_ops._ORTHOGONAL_CACHE

        assert quant_ops.clear_caches(cuda_only=True) == 2
        assert (4, ("cuda", 1), torch.float32) not in quant_ops._ORTHOGONAL_CACHE
        assert (4, ("cpu", None), torch.float32) in quant_ops._ORTHOGONAL_CACHE

        assert quant_ops.clear_caches() == 2
        assert not quant_ops._ORTHOGONAL_CACHE and not quant_ops._ROPE_LUT_CACHE

        for bad in (-1, True, "0"):
            with pytest.raises(ValueError):
                quant_ops.clear_caches(device_id=bad)  # type: ignore[arg-type]
    finally:
        with quant_ops._CACHE_LOCK:
            quant_ops._ORTHOGONAL_CACHE.clear()
            quant_ops._ORTHOGONAL_CACHE.update(saved_o)
            quant_ops._ROPE_LUT_CACHE.clear()
            quant_ops._ROPE_LUT_CACHE.update(saved_r)


def test_s_p1_3_exact_device_token_and_standalone_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Exact device-token matching prevents "cuda:1" from evicting "cuda:10"
    with qcc._ROT_CACHE_LOCK:
        qcc._ROT_CACHE.clear()
        for tok in ("cuda:1", "cuda:10", "cuda:0", "cuda", "cpu"):
            qcc._ROT_CACHE[(4, tok)] = f"rot:{tok}"
    with detector_mod._DETECTOR_CACHE_LOCK:
        detector_mod._DETECTOR_CACHE.clear()
        for tok in ("cuda:1", "cuda:10", "cuda:0", "cuda", "auto", "cpu"):
            detector_mod._DETECTOR_CACHE[("m", 1, 1, tok)] = f"det:{tok}"

    assert qcc.clear_rot_cache(device_id=1) == 1
    assert {k[1] for k in qcc._ROT_CACHE} == {"cuda:10", "cuda:0", "cuda", "cpu"}
    assert qcc.clear_rot_cache(device_id=0) == 2
    assert {k[1] for k in qcc._ROT_CACHE} == {"cuda:10", "cpu"}
    assert qcc.clear_rot_cache(cuda_only=True) == 1
    assert {k[1] for k in qcc._ROT_CACHE} == {"cpu"}
    assert qcc.clear_rot_cache() == 1

    detector_mod.clear_detector_cache(device_id=1)
    assert {k[3] for k in detector_mod._DETECTOR_CACHE} == {"cuda:10", "cuda:0", "cuda", "auto", "cpu"}
    detector_mod.clear_detector_cache(device_id=0)
    # "auto" is NOT hardcoded to device_id=0; only explicit "cuda:0" and uninitialized bare "cuda" drop
    assert {k[3] for k in detector_mod._DETECTOR_CACHE} == {"cuda:10", "auto", "cpu"}
    detector_mod.clear_detector_cache()
    assert not detector_mod._DETECTOR_CACHE

    # Detector canonicalizes bare "cuda" to f"cuda:{current_device()}" when torch CUDA is initialized
    fake_det_cuda = SimpleNamespace(is_initialized=lambda: True, current_device=lambda: 2)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=fake_det_cuda))
    assert detector_mod._canonical_detector_device_key("cuda") == "cuda:2"
    assert detector_mod._canonical_detector_device_key(None) == "auto"
    assert detector_mod._canonical_detector_device_key("cpu") == "cpu"

    # 2. Bare "cuda" normalized to f"cuda:{current_device()}"
    class _FakeTorchForRot:
        float32 = torch.float32

        class cuda:
            @staticmethod
            def is_available() -> bool:
                return True

            @staticmethod
            def current_device() -> int:
                return 2

        @staticmethod
        def device(spec: Any) -> Any:
            if spec == "cuda":
                return SimpleNamespace(type="cuda", index=None)
            return SimpleNamespace(type="cpu", index=None)

        @staticmethod
        def tensor(rows: Any, *, dtype: Any, device: Any) -> torch.Tensor:
            return torch.tensor(rows, dtype=dtype, device="cpu")

        @staticmethod
        def kron(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return torch.kron(a, b)

    monkeypatch.setattr(qcc, "_require_torch", lambda: _FakeTorchForRot)
    qcc._ROT_CACHE.clear()
    qcc.build_convrot_basis(4, device="cuda")
    assert (4, "cuda:2") in qcc._ROT_CACHE
    assert (4, "cuda") not in qcc._ROT_CACHE
    qcc._ROT_CACHE.clear()

    # 3. Standalone CLI runs with PYTHONPATH="" AND does not import quantfunc even when repo is importable
    probe = subprocess.run(
        [sys.executable, str(_REPO_ROOT / "quantfunc" / "core" / "checkpoint_convert.py"), "--help"],
        env=_repo_env(include_repo=False),
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe.returncode == 0, f"STDERR:\n{probe.stderr}"
    probe_no_qf = subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent(
                """
                import runpy, sys
                sys.argv = ['checkpoint_convert.py', '--help']
                try:
                    runpy.run_path(sys.argv[0], run_name='__main__')
                except SystemExit as e:
                    assert e.code == 0, e.code
                assert not any(m == 'quantfunc' or m.startswith('quantfunc.') for m in sys.modules)
                """
            ),
        ],
        cwd=str(_REPO_ROOT / "quantfunc" / "core"),
        env=_repo_env(include_repo=True),
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe_no_qf.returncode == 0, f"STDERR:\n{probe_no_qf.stderr}"


def test_s_p1_3_empty_cuda_cache_zero_cold_init_and_multigpu(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Subprocess: torch absent -> neither helper imports torch
    probe = (
        "import sys; "
        "import quantfunc.core.memory as m; "
        "import quantfunc.core.session as s; "
        "m._best_effort_empty_cuda_cache(None); "
        "s._maybe_soft_empty_torch_cache(0); "
        "assert 'torch' not in sys.modules"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        env=_repo_env(include_repo=True),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDERR:\n{proc.stderr}"

    # 2. is_initialized()==False -> is_available() MUST NOT be called (zero cuInit)
    avail_calls = 0

    def _boom_avail() -> bool:
        nonlocal avail_calls
        avail_calls += 1
        raise AssertionError("is_available() must not be called before CUDA init")

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", _boom_avail)
    memory_mod._best_effort_empty_cuda_cache(None)
    assert session_mod._maybe_soft_empty_torch_cache(0) is False
    assert avail_calls == 0

    # 3. Multi-GPU: only memory_reserved > 0 devices touched (never idle current_device=0!)
    cleared: list[int | None] = []
    cur_ctx = {"dev": None}
    reserved_map = {0: 0, 1: 4096, 2: 0, 3: 8192}

    class _DevCtx:
        def __init__(self, idx: int) -> None:
            self.idx = idx

        def __enter__(self) -> None:
            cur_ctx["dev"] = self.idx

        def __exit__(self, *_a: Any) -> None:
            cur_ctx["dev"] = None

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.setattr(torch.cuda, "device", _DevCtx)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda idx=None: reserved_map[0 if idx is None else int(idx)])
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: cleared.append(cur_ctx["dev"]))

    memory_mod._best_effort_empty_cuda_cache(None)
    assert cleared == [1, 3]

    # Explicit device_id=0 (reserved==0) skipped; device_id=1 cleared
    cleared.clear()
    memory_mod._best_effort_empty_cuda_cache(0)
    assert cleared == []
    memory_mod._best_effort_empty_cuda_cache(1)
    assert cleared == [1]

    # Per-device probe failure on GPU 1 still cleans GPU 3 (Seat A amendment!)
    def _flaky_reserved(idx: int = 0) -> int:
        if int(idx) == 1:
            raise RuntimeError("gpu1 probe fail")
        return reserved_map[int(idx)]

    cleared.clear()
    monkeypatch.setattr(torch.cuda, "memory_reserved", _flaky_reserved)
    memory_mod._best_effort_empty_cuda_cache(None)
    assert cleared == [3]

    # Missing memory_reserved falls back to single bare empty_cache() (never loops range(dev_count))
    cleared.clear()
    fake_cuda = SimpleNamespace(
        is_initialized=lambda: True,
        is_available=lambda: True,
        device_count=lambda: 4,
        device=_DevCtx,
        empty_cache=lambda: cleared.append(cur_ctx["dev"]),
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=fake_cuda))
    memory_mod._best_effort_empty_cuda_cache(None)
    assert cleared == [None]


def test_s_p1_3_unload_vram_drain_and_global_cleaners(monkeypatch: pytest.MonkeyPatch) -> None:
    # Trigger checkpoint_convert lazy cleaner registration via build_convrot_basis() (Seat A note!)
    class _FakeTorchForLazy:
        float32 = torch.float32

        class cuda:
            @staticmethod
            def is_available() -> bool:
                return False

        @staticmethod
        def device(spec: Any) -> Any:
            return torch.device(spec)

        @staticmethod
        def tensor(rows: Any, *, dtype: Any, device: Any) -> torch.Tensor:
            return torch.tensor(rows, dtype=dtype, device="cpu")

        @staticmethod
        def kron(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return torch.kron(a, b)

    monkeypatch.setattr(qcc, "_require_torch", lambda: _FakeTorchForLazy)
    qcc._ROT_CACHE_CLEANER_REGISTERED = False
    qcc._ROT_CACHE.clear()
    qcc.build_convrot_basis(4, device="cpu")
    qcc.build_convrot_basis(4, device="cuda:0")
    assert "checkpoint_convert" in memory_mod._GLOBAL_VRAM_CACHE_CLEANERS

    # Populate all 4 caches
    quant_ops._ORTHOGONAL_CACHE[(4, ("cpu", None), torch.float32)] = torch.zeros(1)
    quant_ops._ORTHOGONAL_CACHE[(4, ("cuda", 0), torch.float32)] = torch.zeros(1)
    detector_mod._DETECTOR_CACHE[("d", 1, 1, "cuda:0")] = "det"
    upscaler_mod._MODEL_CACHE[("u", 1, 1, "fp32")] = "up"

    # 1. Specific target drains deferred C destroys WITHOUT triggering global cleaners
    drained: list[int] = []
    fake_destroy_lib = SimpleNamespace(fake_destroy=lambda ptr: drained.append(int(ptr.value)))
    handle_mod._DEFERRED_RAW_C_DESTROYS.append((fake_destroy_lib, "fake_destroy", 1))
    memory_mod.unload_vram(_SpyComp("solo", vram=0))
    assert drained == [1]
    assert (4, ("cuda", 0), torch.float32) in quant_ops._ORTHOGONAL_CACHE
    assert ("u", 1, 1, "fp32") in upscaler_mod._MODEL_CACHE

    # 2. target=None, offload_to_ram clears CUDA caches & detector, keeps CPU & upscaler
    memory_mod.register_vram_cache_cleaner("boom_test", lambda _m, _d: (_ for _ in ()).throw(RuntimeError("bad cleaner")))
    try:
        handle_mod._DEFERRED_RAW_C_DESTROYS.append((fake_destroy_lib, "fake_destroy", 2))
        memory_mod.unload_vram(None, mode="offload_to_ram")
        assert drained == [1, 2]
        assert (4, ("cuda", 0), torch.float32) not in quant_ops._ORTHOGONAL_CACHE
        assert (4, ("cpu", None), torch.float32) in quant_ops._ORTHOGONAL_CACHE
        assert (4, "cuda:0") not in qcc._ROT_CACHE
        assert (4, "cpu") in qcc._ROT_CACHE
        assert not detector_mod._DETECTOR_CACHE
        assert ("u", 1, 1, "fp32") in upscaler_mod._MODEL_CACHE

        # 3. target=None, release_all clears CPU caches and upscaler too
        memory_mod.unload_vram(None, mode="release_all")
        assert (4, ("cpu", None), torch.float32) not in quant_ops._ORTHOGONAL_CACHE
        assert (4, "cpu") not in qcc._ROT_CACHE
        assert not upscaler_mod._MODEL_CACHE
    finally:
        with memory_mod._CACHE_CLEANERS_LOCK:
            memory_mod._GLOBAL_VRAM_CACHE_CLEANERS.pop("boom_test", None)
        quant_ops.clear_caches()
        detector_mod.clear_detector_cache()
        upscaler_mod.clear_h3_upscaler_cache()
        qcc.clear_rot_cache()


def test_s_p1_3_four_cleaners_mutations_and_reimport_idempotency(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeTorchRot:
        float32 = torch.float32

        class cuda:
            @staticmethod
            def is_available() -> bool:
                return False

        @staticmethod
        def device(spec: Any) -> Any:
            return torch.device(spec)

        @staticmethod
        def tensor(rows: Any, *, dtype: Any, device: Any) -> torch.Tensor:
            return torch.tensor(rows, dtype=dtype, device="cpu")

        @staticmethod
        def kron(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return torch.kron(a, b)

    monkeypatch.setattr(qcc, "_require_torch", lambda: _FakeTorchRot)
    qcc._ROT_CACHE_CLEANER_REGISTERED = False
    qcc.build_convrot_basis(4, device="cpu")
    orig_count = len(memory_mod._GLOBAL_VRAM_CACHE_CLEANERS)
    qcc._ROT_CACHE_CLEANER_REGISTERED = False
    qcc._ensure_rot_cache_cleaner_registered()
    assert len(memory_mod._GLOBAL_VRAM_CACHE_CLEANERS) == orig_count

    # Independent mutation arm for each of the 4 registered cleaners
    saved_cleaners = dict(memory_mod._GLOBAL_VRAM_CACHE_CLEANERS)
    try:
        for missing_name, populate_fn, check_evicted_fn in (
            (
                "quant_ops",
                lambda: quant_ops._ORTHOGONAL_CACHE.__setitem__((4, ("cuda", 0), torch.float32), torch.zeros(1)),
                lambda: (4, ("cuda", 0), torch.float32) not in quant_ops._ORTHOGONAL_CACHE,
            ),
            (
                "enhance_detector",
                lambda: detector_mod._DETECTOR_CACHE.__setitem__(("d", 1, 1, "cuda:0"), "det"),
                lambda: ("d", 1, 1, "cuda:0") not in detector_mod._DETECTOR_CACHE,
            ),
            (
                "h3_latent_upscaler",
                lambda: upscaler_mod._MODEL_CACHE.__setitem__(("u", 1, 1, "fp32"), "up"),
                lambda: ("u", 1, 1, "fp32") not in upscaler_mod._MODEL_CACHE,
            ),
            (
                "checkpoint_convert",
                lambda: qcc._ROT_CACHE.__setitem__((4, "cuda:0"), "rot"),
                lambda: (4, "cuda:0") not in qcc._ROT_CACHE,
            ),
        ):
            with memory_mod._CACHE_CLEANERS_LOCK:
                memory_mod._GLOBAL_VRAM_CACHE_CLEANERS.clear()
                memory_mod._GLOBAL_VRAM_CACHE_CLEANERS.update(saved_cleaners)
                memory_mod._GLOBAL_VRAM_CACHE_CLEANERS.pop(missing_name)
            populate_fn()
            memory_mod.unload_vram(None, mode="release_all")
            with pytest.raises(AssertionError):
                assert check_evicted_fn()
    finally:
        with memory_mod._CACHE_CLEANERS_LOCK:
            memory_mod._GLOBAL_VRAM_CACHE_CLEANERS.clear()
            memory_mod._GLOBAL_VRAM_CACHE_CLEANERS.update(saved_cleaners)
        quant_ops.clear_caches()
        detector_mod.clear_detector_cache()
        upscaler_mod.clear_h3_upscaler_cache()
        qcc.clear_rot_cache()

    # Additional Row 20 mutation arm: removing _drain_deferred_raw_c_destroys leaves queue non-empty -> RED
    ul_src = textwrap.dedent(inspect.getsource(memory_mod.unload_vram))
    mut_ul_drain = ul_src.replace("_drain_deferred_raw_c_destroys(suppress_errors=True)", "pass", 1)
    assert mut_ul_drain != ul_src
    ns_ul: dict[str, Any] = {}
    exec(mut_ul_drain, memory_mod.__dict__, ns_ul)
    drained_m: list[int] = []
    lib_m = SimpleNamespace(fake_destroy=lambda ptr: drained_m.append(int(ptr.value)))
    handle_mod._DEFERRED_RAW_C_DESTROYS.clear()
    handle_mod._DEFERRED_RAW_C_DESTROYS.append((lib_m, "fake_destroy", 7))
    try:
        ns_ul["unload_vram"](_SpyComp("drain_m", vram=0))
        with pytest.raises(AssertionError):
            assert len(handle_mod._DEFERRED_RAW_C_DESTROYS) == 0
    finally:
        handle_mod._DEFERRED_RAW_C_DESTROYS.clear()

    # Additional Row 20 mutation arm: reverting _best_effort_empty_cuda_cache to single empty_cache() breaks [1, 3]
    ec_src = textwrap.dedent(inspect.getsource(memory_mod._best_effort_empty_cuda_cache))
    mut_ec = ec_src.replace(
        "        for idx in range(dev_count):",
        "        empty_fn()\n        return\n        for idx in range(dev_count):",
        1,
    )
    assert mut_ec != ec_src
    ns_ec: dict[str, Any] = {}
    exec(mut_ec, memory_mod.__dict__, ns_ec)
    cleared_m: list[int | None] = []
    cur_m: dict[str, int | None] = {"dev": None}

    class _DevCtxM:
        def __init__(self, idx: int) -> None:
            self.idx = idx

        def __enter__(self) -> None:
            cur_m["dev"] = self.idx

        def __exit__(self, *_a: Any) -> None:
            cur_m["dev"] = None

    rmap = {0: 0, 1: 4096, 2: 0, 3: 8192}
    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_initialized", lambda: True)
        mp.setattr(torch.cuda, "is_available", lambda: True)
        mp.setattr(torch.cuda, "device_count", lambda: 4)
        mp.setattr(torch.cuda, "device", _DevCtxM)
        mp.setattr(torch.cuda, "memory_reserved", lambda idx=None: rmap[0 if idx is None else int(idx)])
        mp.setattr(torch.cuda, "empty_cache", lambda: cleared_m.append(cur_m["dev"]))
        ns_ec["_best_effort_empty_cuda_cache"](None)
    with pytest.raises(AssertionError):
        assert cleared_m == [1, 3]


# ── Rows 21-22: [S-P1-4] Subclass VRAM caches & QuantFuncVAE hooks ──────────


def test_s_p1_4_subclass_vram_caches_and_vae_hooks() -> None:
    cfgs = _make_model_configs()

    # 1. LTX-2.5 pending protection on unload_vram vs unconditional clear on close()
    pending_state = {"val": True}
    ltx_cfg = {"hidden_size": 64, "num_attention_heads": 4, "in_channels": 16, "out_channels": 16, "text_dim": 64, "num_layers": 2}
    ltx_xfm, ltx_hdl = _construct_base_like_xfm(
        ltx25_mod.QuantFuncLTX25Transformer3DModel,
        "ltx25",
        ltx_cfg,
    )
    ltx_hdl.reference_audio_pending = lambda: pending_state["val"]
    ltx_xfm._ref_audio_state = ("state",)  # type: ignore[assignment]
    ltx_xfm._ref_audio_waveform = torch.zeros(4)
    ltx_xfm._ref_audio_bound = True
    # Pending=True -> unload_vram keeps ref audio
    ltx_xfm.unload_vram()
    assert ltx_xfm._ref_audio_state is not None
    assert ltx_xfm._ref_audio_waveform is not None
    # Pending=False -> unload_vram clears ref audio
    pending_state["val"] = False
    ltx_xfm.unload_vram()
    assert ltx_xfm._ref_audio_state is None
    assert ltx_xfm._ref_audio_waveform is None

    # close(): pending flips True -> False during _end_session_if_open() -> cleared unconditionally once _closed=True
    ltx_xfm._ref_audio_state = ("state2",)  # type: ignore[assignment]
    ltx_xfm._ref_audio_waveform = torch.zeros(4)
    pending_state["val"] = True
    orig_end = ltx_xfm._end_session_if_open

    def _flip_and_end(*a: Any, **kw: Any) -> tuple[bool, bool]:
        pending_state["val"] = False
        return orig_end(*a, **kw)

    ltx_xfm._end_session_if_open = _flip_and_end  # type: ignore[method-assign]
    ltx_xfm.close()
    assert ltx_xfm._closed is True
    assert ltx_xfm._ref_audio_state is None
    assert ltx_xfm._ref_audio_waveform is None

    # LTX-2.5 pending probe raising: unload_vram keeps ref audio, _end_session_if_open keeps _ref_audio_bound=True
    ltx_err_xfm, ltx_err_hdl = _construct_base_like_xfm(
        ltx25_mod.QuantFuncLTX25Transformer3DModel, "ltx25", ltx_cfg
    )
    ltx_err_hdl.reference_audio_pending = lambda: (_ for _ in ()).throw(RuntimeError("pending boom"))
    ltx_err_xfm._ref_audio_state = ("err_state",)  # type: ignore[assignment]
    ltx_err_xfm._ref_audio_waveform = torch.zeros(4)
    ltx_err_xfm._ref_audio_bound = True
    ltx_err_xfm.unload_vram()
    assert ltx_err_xfm._ref_audio_state is not None and ltx_err_xfm._ref_audio_waveform is not None
    assert ltx_err_xfm._ref_audio_bound is True

    # LTX-2.5 close() where destroy() fails keeps _closed=False and retains _ref_audio_*
    def _boom_destroy() -> None:
        raise RuntimeError("destroy boom")

    ltx_err_hdl.destroy = _boom_destroy  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="destroy boom"):
        ltx_err_xfm.close()
    assert ltx_err_xfm._closed is False
    assert ltx_err_xfm._ref_audio_state is not None and ltx_err_xfm._ref_audio_waveform is not None

    # LTX-2.5 close() where _end_session_if_open() raises and destroy() succeeds clears _ref_audio_* AND propagates end_err
    ltx_end_xfm, _ = _construct_base_like_xfm(
        ltx25_mod.QuantFuncLTX25Transformer3DModel, "ltx25", ltx_cfg
    )
    ltx_end_xfm._ref_audio_state = ("end_err_state",)  # type: ignore[assignment]
    ltx_end_xfm._ref_audio_waveform = torch.zeros(4)
    ltx_end_xfm._end_session_if_open = lambda: (_ for _ in ()).throw(RuntimeError("end err"))  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="end err"):
        ltx_end_xfm.close()
    assert ltx_end_xfm._closed is True
    assert ltx_end_xfm._ref_audio_state is None and ltx_end_xfm._ref_audio_waveform is None

    # 2. Fibo2 unload_vram + close & MOSSImage unload_vram + close
    f_xfm, _ = _construct_base_like_xfm(fibo2_mod.QuantFuncFibo2Transformer, "fibo2", cfgs["fibo2"])
    f_xfm._packed_b2_ctx_cache[("k",)] = torch.zeros(1)
    f_xfm._active_ref_latents = [torch.zeros(1)]
    f_xfm.unload_vram()
    assert not f_xfm._packed_b2_ctx_cache and f_xfm._active_ref_latents is None
    f_xfm._packed_b2_ctx_cache[("k2",)] = torch.zeros(1)
    f_xfm._active_ref_latents = [torch.zeros(1)]
    f_xfm.close()
    assert not f_xfm._packed_b2_ctx_cache and f_xfm._active_ref_latents is None

    m_xfm, _ = _construct_base_like_xfm(moss_model_mod.QuantFuncMOSSImageTransformer2DModel, "moss_image", cfgs["moss_image"])
    m_xfm._active_ref_latents = (torch.zeros(1),)
    m_xfm.unload_vram()
    assert m_xfm._active_ref_latents is None
    m_xfm._active_ref_latents = (torch.zeros(1),)
    m_xfm.close()
    assert m_xfm._active_ref_latents is None

    # 3. Wan clears _packed_b2_ctx_cache on reset, unload_vram, and close
    w_xfm, _ = _construct_base_like_xfm(wan_mod.QuantFuncWanTransformer3DModel, "wan", cfgs["wan"])
    w_xfm._packed_b2_ctx_cache[("w",)] = torch.zeros(1)
    w_xfm._active_cfg_context_pairs[1] = {"pos": 1}
    w_xfm._active_cfg_biases[1] = [0.1]
    w_xfm._session_tracker._on_session_reset()
    assert not w_xfm._packed_b2_ctx_cache
    assert not w_xfm._active_cfg_context_pairs
    assert not w_xfm._active_cfg_biases
    w_xfm._packed_b2_ctx_cache[("w2",)] = torch.zeros(1)
    w_xfm.unload_vram()
    assert not w_xfm._packed_b2_ctx_cache
    w_xfm._packed_b2_ctx_cache[("w3",)] = torch.zeros(1)
    w_xfm.close()
    assert not w_xfm._packed_b2_ctx_cache

    # 4. BaseTransformer clears _active_ref_keep_masks & _active_condition_keep_plan on unload_vram & close
    k_xfm, _ = _construct_base_like_xfm(krea2_mod.QuantFuncKrea2Transformer2DModel, "krea2", cfgs["krea2"])
    k_xfm._active_ref_keep_masks = [object()]
    k_xfm._active_condition_keep_plan = object()
    k_xfm.unload_vram()
    assert k_xfm._active_ref_keep_masks is None and k_xfm._active_condition_keep_plan is None
    k_xfm._active_ref_keep_masks = [object()]
    k_xfm._active_condition_keep_plan = object()
    k_xfm.close()
    assert k_xfm._active_ref_keep_masks is None and k_xfm._active_condition_keep_plan is None

    # 5. QuantFuncVAE.close() clears _provenance_hooks
    vae = object.__new__(vae_mod.QuantFuncVAE)
    vae._provenance_lock = threading.Lock()
    vae._provenance_hooks = [lambda *_a, **_kw: None]
    vae._native_handle = _make_stub_handle()
    vae.close()
    assert len(vae._provenance_hooks) == 0

    # 6. All 6 Mutation M-P1-4 arms (LTX25 sub, LTX25 close, Fibo2 sub, Wan sub, MOSSImage sub, VAE close)
    ltx_m, _ = _construct_base_like_xfm(ltx25_mod.QuantFuncLTX25Transformer3DModel, "ltx25", ltx_cfg)
    ltx_m._ref_audio_state = ("s",)  # type: ignore[assignment]
    ltx_m._clear_subclass_vram_caches = lambda: None  # type: ignore[method-assign]
    ltx_m.unload_vram()
    with pytest.raises(AssertionError):
        assert ltx_m._ref_audio_state is None

    ltx_c_src = textwrap.dedent(inspect.getsource(ltx25_mod.QuantFuncLTX25Transformer3DModel.close))
    mut_ltx_c = ltx_c_src.replace("super().close()", "super(QuantFuncLTX25Transformer3DModel, self).close()", 1).replace(
        "self._clear_ref_audio_state()",
        "pass",
        1,
    )
    assert mut_ltx_c != ltx_c_src
    ns_lc: dict[str, Any] = {}
    exec(mut_ltx_c, ltx25_mod.__dict__, ns_lc)
    ltx_cm, _ = _construct_base_like_xfm(ltx25_mod.QuantFuncLTX25Transformer3DModel, "ltx25", ltx_cfg)
    ltx_cm._ref_audio_state = ("s2",)  # type: ignore[assignment]
    ltx_cm._clear_subclass_vram_caches = lambda: None  # type: ignore[method-assign]
    ns_lc["close"](ltx_cm)
    with pytest.raises(AssertionError):
        assert ltx_cm._ref_audio_state is None

    f_m, _ = _construct_base_like_xfm(fibo2_mod.QuantFuncFibo2Transformer, "fibo2", cfgs["fibo2"])
    f_m._active_ref_latents = [torch.zeros(1)]
    f_m._packed_b2_ctx_cache[("k",)] = torch.zeros(1)
    f_m._end_session_if_open = lambda: (False, True)  # type: ignore[method-assign]
    f_m._clear_subclass_vram_caches = lambda: None  # type: ignore[method-assign]
    f_m.unload_vram()
    with pytest.raises(AssertionError):
        assert not f_m._packed_b2_ctx_cache and f_m._active_ref_latents is None

    w_m, _ = _construct_base_like_xfm(wan_mod.QuantFuncWanTransformer3DModel, "wan", cfgs["wan"])
    w_m._packed_b2_ctx_cache[("w",)] = torch.zeros(1)
    w_m._end_session_if_open = lambda: (False, True)  # type: ignore[method-assign]
    w_m._clear_subclass_vram_caches = lambda: None  # type: ignore[method-assign]
    w_m.unload_vram()
    with pytest.raises(AssertionError):
        assert not w_m._packed_b2_ctx_cache

    m_m, _ = _construct_base_like_xfm(moss_model_mod.QuantFuncMOSSImageTransformer2DModel, "moss_image", cfgs["moss_image"])
    m_m._active_ref_latents = (torch.zeros(1),)
    m_m._clear_subclass_vram_caches = lambda: None  # type: ignore[method-assign]
    m_m.unload_vram()
    with pytest.raises(AssertionError):
        assert m_m._active_ref_latents is None

    vae_src = textwrap.dedent(inspect.getsource(vae_mod.QuantFuncVAE.close))
    mut_vae_src = vae_src.replace("self.clear_provenance_hooks()", "pass", 1)
    assert mut_vae_src != vae_src
    ns_vae: dict[str, Any] = {}
    exec(mut_vae_src, vae_mod.__dict__, ns_vae)
    vae_m = object.__new__(vae_mod.QuantFuncVAE)
    vae_m._provenance_lock = threading.Lock()
    vae_m._provenance_hooks = [lambda *_a, **_kw: None]
    vae_m._native_handle = _make_stub_handle()
    ns_vae["close"](vae_m)
    with pytest.raises(AssertionError):
        assert len(vae_m._provenance_hooks) == 0


# ── Rows 23-25: [S-P2] PSSR close, bounded _ROT_CACHE, HTTP shutdown ────────


def test_s_p2_pssr_close_dual_exception_and_mutation() -> None:
    def _make_pssr(*, end_exc: BaseException | None = None, destroy_exc: BaseException | None = None) -> tuple[Any, dict[str, int]]:
        stats = {"destroy": 0}
        obj = object.__new__(pssr_mod.QuantFuncPSSRTransformer3DModel)
        obj._closed = False
        obj._slot_states = {1: {"shape": (1,), "step": 0}}
        obj._native_xfm = 0x1

        class _H:
            def destroy(self) -> None:
                stats["destroy"] += 1
                if destroy_exc is not None:
                    raise destroy_exc

        obj._handle = _H()

        def _end() -> None:
            if end_exc is not None:
                raise end_exc

        obj.end_session = _end  # type: ignore[method-assign]
        return obj, stats

    # 1. end_session throws E1, destroy succeeds
    e1 = RuntimeError("end E1")
    p1, s1 = _make_pssr(end_exc=e1)
    with pytest.raises(RuntimeError, match="end E1"):
        p1.close()
    assert s1["destroy"] == 1 and p1._handle is None and p1._slot_states == {} and p1._closed is True

    # 2. destroy throws E2 -> retains _handle, _slot_states, _closed=False, retryable
    e2 = RuntimeError("destroy E2")
    p2, s2 = _make_pssr(destroy_exc=e2)
    with pytest.raises(RuntimeError, match="destroy E2"):
        p2.close()
    assert p2._handle is not None and p2._slot_states and p2._closed is False
    p2._handle.destroy = lambda: None
    p2.close()
    assert p2._handle is None and p2._slot_states == {} and p2._closed is True

    # 3. Dual exception: E1 propagated with __cause__ is E2, _slot_states retained
    e1b, e2b = RuntimeError("end E1b"), RuntimeError("destroy E2b")
    p3, _ = _make_pssr(end_exc=e1b, destroy_exc=e2b)
    with pytest.raises(RuntimeError) as ei:
        p3.close()
    assert ei.value is e1b and ei.value.__cause__ is e2b
    assert p3._slot_states and p3._closed is False

    # 4. Mutation M-P2-1: removing try...finally skips destroy when end_session raises
    pssr_src = textwrap.dedent(inspect.getsource(pssr_mod.QuantFuncPSSRTransformer3DModel.close))
    mut_src = pssr_src.replace(
        "        try:\n            self.end_session()",
        "        self.end_session()\n        try:\n            pass",
        1,
    )
    assert mut_src != pssr_src
    ns_mut: dict[str, Any] = {}
    exec(mut_src, pssr_mod.__dict__, ns_mut)
    pm, sm = _make_pssr(end_exc=RuntimeError("boom"))
    with pytest.raises(RuntimeError, match="boom"):
        ns_mut["close"](pm)
    with pytest.raises(AssertionError):
        assert sm["destroy"] == 1


def test_s_p2_rot_cache_bounded_lru_and_concurrency(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeTorchLru:
        float32 = torch.float32

        class cuda:
            @staticmethod
            def is_available() -> bool:
                return False

        @staticmethod
        def device(spec: Any) -> Any:
            return torch.device(spec)

        @staticmethod
        def tensor(rows: Any, *, dtype: Any, device: Any) -> torch.Tensor:
            return torch.tensor(rows, dtype=dtype, device="cpu")

        @staticmethod
        def kron(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return torch.kron(a, b)

    monkeypatch.setattr(qcc, "_require_torch", lambda: _FakeTorchLru)
    qcc._ROT_CACHE.clear()
    for i in range(40):
        qcc.build_convrot_basis(4, device=f"cuda:{i}")
        if i == 31:
            qcc.build_convrot_basis(4, device="cuda:0")  # promote key 0 via LRU hit
    assert len(qcc._ROT_CACHE) == 32
    assert (4, "cuda:0") in qcc._ROT_CACHE
    assert (4, "cuda:1") not in qcc._ROT_CACHE

    # 8-thread concurrent write + clear_rot_cache()
    errors: list[BaseException] = []

    def _worker(tid: int) -> None:
        try:
            for k in range(25):
                qcc.build_convrot_basis(4, device=f"cuda:{tid * 10 + (k % 5)}")
                if k % 7 == 0:
                    qcc.clear_rot_cache()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(t,)) for t in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert not errors
    assert len(qcc._ROT_CACHE) <= 32

    # Mutation M-P2-2: removing LRU eviction loop exceeds cap 32
    b_src = textwrap.dedent(inspect.getsource(qcc.build_convrot_basis))
    mut_b = b_src.replace("while len(_ROT_CACHE) > _ROT_CACHE_MAX_ENTRIES:", "while False:", 1)
    assert mut_b != b_src
    ns_b: dict[str, Any] = {}
    exec(mut_b, qcc.__dict__, ns_b)
    qcc._ROT_CACHE.clear()
    for i in range(40):
        ns_b["build_convrot_basis"](4, device=f"cuda:{i}")
    with pytest.raises(AssertionError):
        assert len(qcc._ROT_CACHE) <= 32
    qcc._ROT_CACHE.clear()


def test_s_p2_http_server_shutdown_and_concurrency(monkeypatch: pytest.MonkeyPatch) -> None:
    class _SpySrv:
        def __init__(self) -> None:
            self.closed = False
            self.close_calls = 0

        def status(self) -> dict[str, Any]:
            return {"ready": not self.closed, "closed": self.closed}

        def close(self) -> None:
            self.closed = True
            self.close_calls += 1

    # 1. ServingHTTPController context manager
    s1 = _SpySrv()
    with http_mod.ServingHTTPController(s1):  # type: ignore[arg-type]
        assert s1.closed is False
    assert s1.closed is True

    # 2. Invalid non-bool close_on_shutdown rejected on both builders
    with pytest.raises(ValueError, match="close_on_shutdown"):
        http_mod.build_app(s1, close_on_shutdown="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="close_on_shutdown"):
        http_mod.build_stdlib_server(s1, close_on_shutdown="yes")  # type: ignore[arg-type]

    # 3. stdlib server default False vs True
    s_def = _SpySrv()
    httpd_def = http_mod.build_stdlib_server(s_def, port=0)  # type: ignore[arg-type]
    httpd_def.server_close()
    assert s_def.closed is False

    s_own = _SpySrv()
    httpd_own = http_mod.build_stdlib_server(s_own, port=0, close_on_shutdown=True)  # type: ignore[arg-type]
    httpd_own.server_close()
    assert s_own.closed is True

    # 4. Stub FastAPI testing BOTH modern lifespan and legacy add_event_handler("shutdown", ...)
    import asyncio

    class _ModernFastAPI:
        def __init__(self, *, title: str = "", version: str = "", lifespan: Any = None) -> None:
            self.lifespan = lifespan

        def get(self, _path: str) -> Any:
            return lambda fn: fn

        def post(self, _path: str) -> Any:
            return lambda fn: fn

    class _LegacyFastAPI:
        def __init__(self, *, title: str = "", version: str = "") -> None:
            self.shutdown_handlers: list[Any] = []

        def get(self, _path: str) -> Any:
            return lambda fn: fn

        def post(self, _path: str) -> Any:
            return lambda fn: fn

        def add_event_handler(self, event: str, handler: Any) -> None:
            if event == "shutdown":
                self.shutdown_handlers.append(handler)

    class _DummyReq:
        pass

    monkeypatch.setattr(http_mod, "_has_fastapi", lambda: True)
    monkeypatch.setattr(http_mod, "_get_generate_request_cls", lambda: _DummyReq)

    fake_resp = types.ModuleType("fastapi.responses")
    fake_resp.JSONResponse = lambda **kw: kw  # type: ignore[attr-defined]
    fake_fa = types.ModuleType("fastapi")
    fake_fa.FastAPI = _ModernFastAPI  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fastapi", fake_fa)
    monkeypatch.setitem(sys.modules, "fastapi.responses", fake_resp)

    s_mod_false = _SpySrv()
    app_false = http_mod.build_app(s_mod_false)  # type: ignore[arg-type]
    assert app_false.lifespan is None
    assert s_mod_false.closed is False

    s_mod_true = _SpySrv()
    app_true = http_mod.build_app(s_mod_true, close_on_shutdown=True)  # type: ignore[arg-type]

    async def _run_lifespan(app: Any) -> None:
        async with app.lifespan(app):
            assert s_mod_true.closed is False

    asyncio.run(_run_lifespan(app_true))
    assert s_mod_true.closed is True

    fake_fa.FastAPI = _LegacyFastAPI  # type: ignore[attr-defined]
    s_leg = _SpySrv()
    app_leg = http_mod.build_app(s_leg, close_on_shutdown=True)  # type: ignore[arg-type]
    assert len(app_leg.shutdown_handlers) == 1
    app_leg.shutdown_handlers[0]()
    assert s_leg.closed is True

    # Mutation M-P2-3: removing lifespan/shutdown wiring leaves s_m open after shutdown attempt -> RED
    ba_src = textwrap.dedent(inspect.getsource(http_mod.build_app))
    mut_ba = ba_src.replace("if close_on_shutdown:", "if False:", 1)
    assert mut_ba != ba_src
    ns_ba: dict[str, Any] = {}
    exec(mut_ba, http_mod.__dict__, ns_ba)
    fake_fa.FastAPI = _ModernFastAPI  # type: ignore[attr-defined]
    s_m = _SpySrv()
    app_m = ns_ba["build_app"](s_m, close_on_shutdown=True)

    async def _run_mut_shutdown(app: Any) -> None:
        if app.lifespan is not None:
            async with app.lifespan(app):
                pass

    asyncio.run(_run_mut_shutdown(app_m))
    with pytest.raises(AssertionError):
        assert s_m.closed is True

    # 4b. Real FastAPI TestClient shutdown checks (when fastapi + httpx installed)
    monkeypatch.undo()
    try:
        from fastapi.testclient import TestClient  # noqa: PLC0415
    except ImportError:
        TestClient = None  # type: ignore[assignment]
    if TestClient is not None:
        s_tc_def = _SpySrv()
        with TestClient(http_mod.build_app(s_tc_def)) as client_def:  # type: ignore[arg-type]
            assert client_def.get("/health").status_code == 200
        assert s_tc_def.closed is False

        s_tc_own = _SpySrv()
        with TestClient(http_mod.build_app(s_tc_own, close_on_shutdown=True)) as client_own:  # type: ignore[arg-type]
            assert client_own.get("/health").status_code == 200
        assert s_tc_own.closed is True

    # 5. Concurrent unload_vram / close stress across 8 threads
    class _ConcPipe(base_pipe_mod.BaseQuantFuncPipeline):
        def __init__(self) -> None:
            self.transformer = _SpyTransformer("cx", vram=10)
            self.vae = _SpyComp("cv", vram=20)

    cp = _ConcPipe()
    sp = serving_mod.ServingPipeline(cp)
    errs: list[BaseException] = []

    def _race(tid: int) -> None:
        try:
            for _ in range(5):
                if tid % 2 == 0:
                    cp.unload_vram()
                    sp.unload_vram()
                else:
                    sp.close()
                    cp.close()
        except BaseException as exc:  # noqa: BLE001
            errs.append(exc)

    ts = [threading.Thread(target=_race, args=(i,)) for i in range(8)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert not errs


def test_r16_5_cr_round2_targeted_regressions() -> None:
    # 1. Fix #2: _expand_targets respects _owned_components (M13) across memory.unload_vram, ServingPipeline, and _OwnedPipelineWrapper
    ext_xfm = _SpyTransformer("ext_m13", vram=500)
    own_vae = _SpyComp("own_vae", vram=100)
    own_te = _SpyComp("own_te", vram=50)
    h3_img = h3_img_pipe_mod.QuantFuncMiniMaxH3ImagePipeline(
        transformer=ext_xfm,  # type: ignore[arg-type]
        vae=own_vae,
        text_encoder=own_te,
        _owned_components=(own_vae, own_te),
    )
    assert memory_mod.unload_vram(h3_img, mode="release_all") == 150
    assert own_vae.unload_calls and own_vae.unload_calls[-1][1] == "release_all"
    assert own_te.unload_calls and own_te.unload_calls[-1][1] == "release_all"
    assert ext_xfm.close_calls == 0 and not ext_xfm.unload_calls

    ext_xfm2 = _SpyTransformer("ext_m13_srv", vram=500)
    own_vae2 = _SpyComp("own_vae2", vram=100)
    h3_img2 = h3_img_pipe_mod.QuantFuncMiniMaxH3ImagePipeline(
        transformer=ext_xfm2,  # type: ignore[arg-type]
        vae=own_vae2,
        _owned_components=(own_vae2,),
    )
    serving_mod.ServingPipeline(h3_img2).unload_vram(mode="release_all")
    assert own_vae2.unload_calls and own_vae2.unload_calls[-1][1] == "release_all"
    assert ext_xfm2.close_calls == 0 and not ext_xfm2.unload_calls

    ext_xfm3 = _SpyTransformer("ext_m13_empty", vram=500)
    h3_empty = h3_img_pipe_mod.QuantFuncMiniMaxH3ImagePipeline(
        transformer=ext_xfm3,  # type: ignore[arg-type]
        _owned_components=(),
    )
    assert memory_mod.unload_vram(h3_empty, mode="release_all") == 0
    assert ext_xfm3.close_calls == 0 and not ext_xfm3.unload_calls

    ext_wrap_xfm = _SpyTransformer("ext_wrap", vram=500)
    own_wrap_comp = _SpyComp("own_wrap", vram=80)
    inner_with_unload = SimpleNamespace(
        transformer=ext_wrap_xfm,
        unload_vram=lambda *_a, **_kw: ext_wrap_xfm.unload_vram(),
    )
    wrapped = h3_pipe_mod._OwnedPipelineWrapper(inner_with_unload, (own_wrap_comp,))
    assert memory_mod.unload_vram(wrapped, mode="release_all") == 80
    assert own_wrap_comp.unload_calls and own_wrap_comp.unload_calls[-1][1] == "release_all"
    assert ext_wrap_xfm.close_calls == 0 and not ext_wrap_xfm.unload_calls

    # 2. Fix #3: nested multi-GPU composite returns None (never collapses to _primary_device=0);
    #    child with no device info falls through to parent.device_id
    mid_multi = SimpleNamespace(
        high_noise_transformer=SimpleNamespace(device_id=0),
        low_noise_transformer=SimpleNamespace(device_id=1),
    )
    parent_multi = SimpleNamespace(_primary_device=0, transformer=mid_multi)
    assert memory_mod._resolve_obj_device_id(parent_multi) is None

    parent_fallthrough = SimpleNamespace(device_id=2, _handle=SimpleNamespace())
    assert memory_mod._resolve_obj_device_id(parent_fallthrough) == 2

    # 3. Fix #4: detach_session_hooks restores remaining peer handoffs and pipe attrs even when one peer raises
    sched = _FakeScheduler(steps=2)
    x1 = _FakeXfmForHooks("p1")
    x2 = _FakeXfmForHooks("p2")
    pipe = _FakePipe(sched, x1, x2)

    def _custom_free(_self: Any) -> None:
        pass

    pipe.maybe_free_model_hooks = types.MethodType(_custom_free, pipe)  # type: ignore[method-assign]
    _pipe_hooks.attach_session_hooks(pipe)
    sched.set_timesteps(2)
    x1.forward(1)
    x2.forward(2)
    x1.forward(3)  # triggers switch 2 -> saved_peer_handoffs for x1 & x2

    def _boom_handoff(**_kw: Any) -> None:
        raise RuntimeError("handoff boom")

    x1.set_peer_handoff = _boom_handoff  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="handoff boom"):
        _pipe_hooks.detach_session_hooks(pipe)
    assert x2._peer_policy is None
    assert isinstance(pipe.__dict__["maybe_free_model_hooks"], types.MethodType)
    assert pipe.__dict__["maybe_free_model_hooks"].__self__ is pipe

    # 4. Fix #5: QuantFuncBaseTransformer.close() dual exception preserves end_err from destroy_exc
    cfgs = _make_model_configs()
    k_xfm, k_hdl = _construct_base_like_xfm(krea2_mod.QuantFuncKrea2Transformer2DModel, "krea2", cfgs["krea2"])
    e1, e2 = RuntimeError("base end E1"), RuntimeError("base destroy E2")
    k_xfm._end_session_if_open = lambda: (_ for _ in ()).throw(e1)  # type: ignore[method-assign]
    k_hdl.destroy = lambda: (_ for _ in ()).throw(e2)  # type: ignore[method-assign]
    with pytest.raises(RuntimeError) as exc_info:
        k_xfm.close()
    assert exc_info.value is e1 and exc_info.value.__cause__ is e2
    assert k_xfm._closed is False

    # 5. Fix #6: BaseQuantFuncPipeline._unload_vram_inner downgrades release_all -> offload_to_ram uniformly on pending
    class _HalfPendingPipe(base_pipe_mod.BaseQuantFuncPipeline):
        def __init__(self) -> None:
            self.transformer = _SpyTransformer("hp_xfm", vram=100, pending=True)
            self.vae = _SpyComp("hp_vae", vram=50, pending=False)
            self.scheduler = _FakeScheduler(steps=1)

    hp = _HalfPendingPipe()
    _pipe_hooks.attach_session_hooks(hp)
    assert hp.unload_vram(mode="release_all") == 150
    assert hp.transformer.close_calls == 0
    assert hp.vae.close_calls == 0
    assert hp.vae.unload_calls and hp.vae.unload_calls[-1][1] == "offload_to_ram"
    assert _pipe_hooks._HOOK_STATE_ATTR in hp.__dict__

    # 6. Fix #7: Concurrent PSSR.close() destroys handle at most once
    pssr_obj = object.__new__(pssr_mod.QuantFuncPSSRTransformer3DModel)
    pssr_obj._closed = False
    pssr_obj._slot_states = {1: {"shape": (1,), "step": 0}}
    pssr_obj._native_xfm = 0x1
    d_count = {"n": 0}
    d_lock = threading.Lock()
    barrier = threading.Barrier(8)

    class _SlowH:
        def destroy(self) -> None:
            import time

            time.sleep(0.01)
            with d_lock:
                d_count["n"] += 1

    pssr_obj._handle = _SlowH()
    pssr_obj.end_session = lambda: None  # type: ignore[method-assign]
    race_errs: list[BaseException] = []

    def _close_worker() -> None:
        try:
            barrier.wait()
            pssr_obj.close()
        except BaseException as exc:  # noqa: BLE001
            race_errs.append(exc)

    workers = [threading.Thread(target=_close_worker) for _ in range(8)]
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    assert not race_errs
    assert d_count["n"] == 1 and pssr_obj._closed is True and pssr_obj._handle is None
