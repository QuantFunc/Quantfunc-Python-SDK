"""Unit and mutation tests for Track 9A Python SDK #97 VRAM telemetry & zero-side-effect fallback."""
from __future__ import annotations

import ctypes
import json
import sys
import types
from pathlib import Path
from unittest import mock

import pytest

import quantfunc
from quantfunc.core import memory as mem
from quantfunc.native import capi, handle as qf_handle, loader
from quantfunc.native._handle import introspection, wire_transport

SDK_ROOT = Path(__file__).resolve().parents[1]


class _FakeCDLL(ctypes.CDLL):
    """Simulates ctypes.CDLL: isinstance(..., CDLL) is True and missing symbols raise AttributeError."""

    def __init__(self, symbols: dict[str, object]) -> None:
        self._symbols = dict(symbols)

    def __getattr__(self, name: str) -> object:
        if name in self._symbols:
            return self._symbols[name]
        raise AttributeError(f"undefined symbol: {name}")


class _DummyHandle:
    def __init__(
        self,
        *,
        device_id: int = 0,
        model_arch: str = "minimax_h3",
        resident: int = 0,
        retiring: bool = False,
        destroying: bool = False,
        closed: bool = False,
        active_calls: int = 0,
    ) -> None:
        self.device_id = device_id
        self._model_arch = model_arch
        self._last_resident_vram_bytes = resident
        self._retire_when_idle = retiring
        self._destroying = destroying
        self._closed = closed
        self._active_native_calls = active_calls

    def resident_vram_bytes(self) -> int:
        raise AssertionError("get_vram_telemetry fallback must never call resident_vram_bytes()")


def _c_val(v: object) -> int:
    return int(v.value) if hasattr(v, "value") else int(v)


def _write_c_json(payload: dict[str, object], buf: object, cap: object, out_len_ptr: object) -> int:
    cap_i = _c_val(cap)
    raw = json.dumps(payload).encode("utf-8") + b"\x00"
    out_len_ptr._obj.value = len(raw)
    if buf is None or cap_i < len(raw):
        if buf is not None and cap_i > 0:
            buf[0] = b"\x00"
        return capi.QF_ERR_BUFFER_TOO_SMALL
    ctypes.memmove(buf, raw, len(raw))
    return capi.QF_OK


def _make_95_96_symbols() -> dict[str, object]:
    def fn95(path_b, hint_b, buf, cap, out_len_ptr):
        return _write_c_json({"arch": "minimax_h3", "path": path_b.decode("utf-8")}, buf, cap, out_len_ptr)

    def fn96(arch_b, sm_i, buf, cap, out_len_ptr):
        return _write_c_json({"arch": arch_b.decode("utf-8"), "sm": _c_val(sm_i)}, buf, cap, out_len_ptr)

    return {
        "qf_probe_checkpoint_capabilities_json": fn95,
        "qf_query_model_runtime_policy_json": fn96,
    }


def test_top_level_export_and_signature_group_isolation() -> None:
    assert "get_vram_telemetry" in quantfunc.__all__
    assert quantfunc.get_vram_telemetry is mem.get_vram_telemetry
    assert [n for n, _, _ in capi._OPTIONAL_INTROSPECTION_CAPI_SIGNATURES] == [
        "qf_probe_checkpoint_capabilities_json",
        "qf_query_model_runtime_policy_json",
    ]
    assert [n for n, _, _ in capi._OPTIONAL_VRAM_TELEMETRY_CAPI_SIGNATURES] == [
        "qf_get_vram_telemetry_json",
    ]


def test_v030_compat_preserves_95_and_96_cdll_like(tmp_path: Path) -> None:
    ckpt = tmp_path / "m.safetensors"
    ckpt.write_bytes(b"")
    lib96 = _FakeCDLL(_make_95_96_symbols())

    assert loader.bind_optional_introspection(lib96) is True
    assert loader.has_native_introspection_api(lib96) is True
    assert getattr(lib96, "_qf_has_introspection_api") is True
    assert introspection.probe_checkpoint_capabilities(lib96, ckpt, use_cache=False)["arch"] == "minimax_h3"
    assert introspection.query_model_runtime_policy(lib96, "minimax_h3", sm_arch=89, use_cache=False)["sm"] == 89

    # #97 missing on 96-symbol engine -> independent flag False & fallback.
    assert loader.bind_optional_vram_telemetry(lib96) is False
    assert loader.has_native_vram_telemetry_api(lib96) is False
    assert getattr(lib96, "_qf_has_vram_telemetry_api") is False

    snap = quantfunc.get_vram_telemetry(lib=lib96)
    assert snap["telemetry_source"] == "python_fallback"
    assert snap["schema_version"] == 1

    # #95/#96 remain fully usable on the same 96-symbol library.
    assert loader.has_native_introspection_api(lib96) is True
    assert introspection.query_model_runtime_policy(lib96, "minimax_h3", sm_arch=120, use_cache=False)["sm"] == 120


def test_mutation_m9a4_putting_97_into_introspection_group_breaks_v030(tmp_path: Path) -> None:
    """M-9A-4: merging #97 into _OPTIONAL_INTROSPECTION_CAPI_SIGNATURES breaks v0.0.30 #95/#96."""
    ckpt = tmp_path / "m.safetensors"
    ckpt.write_bytes(b"")
    lib96_mut = _FakeCDLL(_make_95_96_symbols())
    merged = capi._OPTIONAL_INTROSPECTION_CAPI_SIGNATURES + capi._OPTIONAL_VRAM_TELEMETRY_CAPI_SIGNATURES
    with mock.patch.object(loader, "_OPTIONAL_INTROSPECTION_CAPI_SIGNATURES", merged):
        assert loader.bind_optional_introspection(lib96_mut) is False
        assert loader.has_native_introspection_api(lib96_mut) is False
        assert introspection.probe_checkpoint_capabilities(lib96_mut, ckpt, use_cache=False) is None


def test_capi_97_explicit_lib_fresh_no_cache_and_bounded_retries() -> None:
    # Explicit lib= overrides loader._LIB; consecutive calls return fresh values (zero cache).
    seq = [10, 20]
    calls: list[tuple[int, int]] = []

    def fn_explicit(dev_i, buf, cap, out_len_ptr):
        calls.append((_c_val(dev_i), _c_val(cap)))
        return _write_c_json({"schema_version": 1, "seq": seq[len(calls) - 1], "components": []}, buf, cap, out_len_ptr)

    def fn_global(_dev_i, _buf, _cap, _out_len_ptr):
        raise AssertionError("global _LIB must not be used when explicit lib= is passed")

    lib_exp = _FakeCDLL({"qf_get_vram_telemetry_json": fn_explicit})
    lib_glob = _FakeCDLL({"qf_get_vram_telemetry_json": fn_global})
    with mock.patch.object(loader, "_LIB", lib_glob):
        r1 = quantfunc.get_vram_telemetry(device_id=0, lib=lib_exp)
        r2 = quantfunc.get_vram_telemetry(device_id=0, lib=lib_exp)
    assert r1["telemetry_source"] == "engine_capi_97"
    assert r1["seq"] == 10
    assert r2["seq"] == 20
    assert calls == [(0, 32768), (0, 32768)]

    # Retry succeeds on exact 4th retry (5 total calls) with growth max(out_len+4096, cap*2).
    caps_seen: list[int] = []
    needs = [40000, 80000, 150000, 300000]

    def fn_retry4(dev_i, buf, cap, out_len_ptr):
        del dev_i
        caps_seen.append(_c_val(cap))
        idx = len(caps_seen) - 1
        if idx < 4:
            out_len_ptr._obj.value = needs[idx]
            return capi.QF_ERR_BUFFER_TOO_SMALL
        return _write_c_json({"schema_version": 1, "retry_ok": 4, "components": []}, buf, cap, out_len_ptr)

    res_r4 = quantfunc.get_vram_telemetry(lib=_FakeCDLL({"qf_get_vram_telemetry_json": fn_retry4}))
    assert res_r4["retry_ok"] == 4
    assert caps_seen == [32768, 65536, 131072, 262144, 524288]

    # 5th retry still too small -> RuntimeError.
    def fn_retry5(dev_i, buf, cap, out_len_ptr):
        del dev_i, buf, cap
        out_len_ptr._obj.value = 40000
        return capi.QF_ERR_BUFFER_TOO_SMALL

    with pytest.raises(RuntimeError, match="4 buffer resize retries"):
        quantfunc.get_vram_telemetry(lib=_FakeCDLL({"qf_get_vram_telemetry_json": fn_retry5}))

    # > 1 MiB rejected immediately.
    big_calls = 0

    def fn_big(dev_i, buf, cap, out_len_ptr):
        nonlocal big_calls
        del dev_i, buf, cap
        big_calls += 1
        out_len_ptr._obj.value = (1 << 20) + 1
        return capi.QF_ERR_BUFFER_TOO_SMALL

    with pytest.raises(RuntimeError, match="1 MiB"):
        quantfunc.get_vram_telemetry(lib=_FakeCDLL({"qf_get_vram_telemetry_json": fn_big}))
    assert big_calls == 1


@pytest.mark.parametrize("bad_dev", [True, False, -2, 0x80000000, 1.5, "0"])
def test_invalid_device_id_raises_value_error(bad_dev: object) -> None:
    with pytest.raises(ValueError):
        quantfunc.get_vram_telemetry(device_id=bad_dev)  # type: ignore[arg-type]


def test_fallback_zero_side_effect_no_drain_no_load_no_cuda_init() -> None:
    destroy_calls: list[int] = []
    fake_destroy_lib = types.SimpleNamespace(qf_xfm_destroy=lambda ptr: destroy_calls.append(int(ptr.value)))
    wire_transport._DEFERRED_RAW_C_DESTROYS.clear()
    wire_transport._enqueue_deferred_raw_c_destroy(fake_destroy_lib, "qf_xfm_destroy", 0xABCD)

    live_h = _DummyHandle(device_id=1, model_arch="minimax_h3", resident=4096, active_calls=1)
    retiring_h = _DummyHandle(device_id=1, model_arch="minimax_h3", resident=2048, retiring=True)
    gpu0_handles = [_DummyHandle(device_id=0, resident=10) for _ in range(260)]

    fake_cuda = types.SimpleNamespace(
        is_initialized=lambda: False,
        mem_get_info=lambda *_a: (_ for _ in ()).throw(AssertionError("mem_get_info called while uninitialized")),
        device_count=lambda: (_ for _ in ()).throw(AssertionError("device_count called while uninitialized")),
        is_available=lambda: (_ for _ in ()).throw(AssertionError("is_available called while uninitialized")),
    )
    fake_torch = types.SimpleNamespace(cuda=fake_cuda)

    orig_handles = list(wire_transport._LIVE_HANDLES)
    try:
        with wire_transport._LIVE_HANDLES_LOCK:
            wire_transport._LIVE_HANDLES.clear()
            wire_transport._LIVE_HANDLES.add(live_h)
            wire_transport._LIVE_HANDLES.add(retiring_h)
            for gh in gpu0_handles:
                wire_transport._LIVE_HANDLES.add(gh)

        with (
            mock.patch.object(loader, "_LIB", None),
            mock.patch.object(loader, "load_lib", side_effect=AssertionError("load_lib must never be called")),
            mock.patch.dict(sys.modules, {"torch": fake_torch}),
        ):
            snap1 = quantfunc.get_vram_telemetry(device_id=1)
            assert snap1["telemetry_source"] == "python_fallback"
            assert snap1["cuda_initialized"] is False
            assert snap1["devices"] == []
            assert snap1["truncated"] is False
            assert len(snap1["components"]) == 1
            assert snap1["components"][0]["in_flight"] is True
            assert destroy_calls == []
            assert len(wire_transport._DEFERRED_RAW_C_DESTROYS) == 1

            snap_all = quantfunc.get_vram_telemetry(device_id=-1)
            assert len(snap_all["components"]) == 256
            assert snap_all["truncated"] is True
            assert destroy_calls == []
            assert len(wire_transport._DEFERRED_RAW_C_DESTROYS) == 1
    finally:
        with wire_transport._LIVE_HANDLES_LOCK:
            wire_transport._LIVE_HANDLES.clear()
            for h in orig_handles:
                wire_transport._LIVE_HANDLES.add(h)
        wire_transport._DEFERRED_RAW_C_DESTROYS.clear()


def test_mutation_m9a5_iter_live_handles_drains_destroys() -> None:
    """M-9A-5: iter_live_handles() drains deferred destroys; iter_live_handles_readonly() does not."""
    destroy_calls: list[int] = []
    fake_destroy_lib = types.SimpleNamespace(qf_xfm_destroy=lambda ptr: destroy_calls.append(int(ptr.value)))
    wire_transport._DEFERRED_RAW_C_DESTROYS.clear()
    wire_transport._enqueue_deferred_raw_c_destroy(fake_destroy_lib, "qf_xfm_destroy", 0x1234)

    qf_handle.iter_live_handles_readonly()
    assert destroy_calls == []
    assert len(wire_transport._DEFERRED_RAW_C_DESTROYS) == 1

    # Mutation arm: switching back to iter_live_handles() triggers deferred destruction.
    qf_handle.iter_live_handles()
    assert destroy_calls == [0x1234]
    assert len(wire_transport._DEFERRED_RAW_C_DESTROYS) == 0


def test_no_opsec_terms_in_telemetry_outputs_and_source() -> None:
    with mock.patch.object(loader, "_LIB", None):
        snap = quantfunc.get_vram_telemetry()
    blob = json.dumps(snap)
    assert "slot28" not in blob.lower()
    assert "is_sealed_envelope" not in blob.lower()

    mem_src = (SDK_ROOT / "quantfunc" / "core" / "memory.py").read_text(encoding="utf-8")
    intro_src = (SDK_ROOT / "quantfunc" / "native" / "_handle" / "introspection.py").read_text(encoding="utf-8")
    for text in (mem_src, intro_src):
        assert "slot28" not in text.lower()
        assert "is_sealed_envelope" not in text.lower()


def test_native_and_sol_exports_and_has_native_api_flags() -> None:
    import quantfunc.core.sol as qf_sol
    import quantfunc.native as qf_native

    for sym in (
        "_OPTIONAL_VRAM_TELEMETRY_CAPI_SIGNATURES",
        "bind_optional_vram_telemetry",
        "has_native_vram_telemetry_api",
        "call_vram_telemetry_json",
    ):
        assert sym in qf_native.__all__
        assert hasattr(qf_native, sym)
    assert "_OPTIONAL_VRAM_TELEMETRY_CAPI_SIGNATURES" in capi.__all__
    for sym in ("compute_effective_dense_steps", "split_stage_dense_steps"):
        assert sym in qf_sol.__all__

    lib96 = _FakeCDLL(_make_95_96_symbols())
    lib97 = _FakeCDLL({
        **_make_95_96_symbols(),
        "qf_get_vram_telemetry_json": lambda d, b, c, o: _write_c_json(
            {"schema_version": 1, "dev": _c_val(d), "components": []}, b, c, o
        ),
    })
    assert loader.has_native_vram_telemetry_api(None) is False
    with mock.patch.object(loader, "_LIB", None):
        assert loader.has_native_vram_telemetry_api() is False
    assert loader.has_native_vram_telemetry_api(lib96) is False
    assert loader.has_native_vram_telemetry_api(lib97) is True

    # get_vram_telemetry(lib=None) reads loader._LIB directly (both 97 and 96 symbol engines)
    with mock.patch.object(loader, "_LIB", lib97):
        res97 = quantfunc.get_vram_telemetry(device_id=2)
        assert res97["telemetry_source"] == "engine_capi_97"
        assert res97["dev"] == 2
    with mock.patch.object(loader, "_LIB", lib96):
        res96 = quantfunc.get_vram_telemetry(device_id=2)
        assert res96["telemetry_source"] == "python_fallback"


def test_call_vram_telemetry_json_error_and_edge_branches() -> None:
    # Invalid device_id rejected directly on call_vram_telemetry_json
    for bad in (True, False, -2, 0x80000000, "0"):
        with pytest.raises(ValueError):
            introspection.call_vram_telemetry_json(object(), bad)  # type: ignore[arg-type]

    # Non-QF_OK error status raises
    lib_err = _FakeCDLL({
        "qf_get_vram_telemetry_json": lambda _d, _b, _c, _o: 4,
        "qf_last_error": lambda: b"native_fail",
    })
    with pytest.raises(RuntimeError, match="native_fail"):
        introspection.call_vram_telemetry_json(lib_err, 0)

    # Non-dict JSON payload raises
    def _fn_list(_d, b, c, o):
        raw = b"[1, 2, 3]\x00"
        o._obj.value = len(raw)
        ctypes.memmove(b, raw, len(raw))
        return capi.QF_OK

    with pytest.raises(RuntimeError, match="JSON object"):
        introspection.call_vram_telemetry_json(_FakeCDLL({"qf_get_vram_telemetry_json": _fn_list}), -1)

    # Invalid JSON payload raises JSONDecodeError
    def _fn_bad_json(_d, b, c, o):
        raw = b"{not_json\x00"
        o._obj.value = len(raw)
        ctypes.memmove(b, raw, len(raw))
        return capi.QF_OK

    with pytest.raises(json.JSONDecodeError):
        introspection.call_vram_telemetry_json(_FakeCDLL({"qf_get_vram_telemetry_json": _fn_bad_json}), -1)

    # out_need == 0 with QF_OK raises JSONDecodeError (empty payload)
    def _fn_zero_ok(_d, _b, _c, o):
        o._obj.value = 0
        return capi.QF_OK

    with pytest.raises(json.JSONDecodeError):
        introspection.call_vram_telemetry_json(_FakeCDLL({"qf_get_vram_telemetry_json": _fn_zero_ok}), -1)

    # out_need == 0 with BUFFER_TOO_SMALL doubles cleanly; cap == 1 MiB short-circuits immediately
    seen_caps: list[int] = []

    def _fn_zero_small(_d, _b, c, o):
        seen_caps.append(_c_val(c))
        o._obj.value = 0
        return capi.QF_ERR_BUFFER_TOO_SMALL

    with pytest.raises(RuntimeError, match="4 buffer resize retries"):
        introspection.call_vram_telemetry_json(_FakeCDLL({"qf_get_vram_telemetry_json": _fn_zero_small}), -1)
    assert seen_caps == [32768, 65536, 131072, 262144, 524288]

    cap_1m_calls: list[int] = []

    def _fn_1m_overflow(_d, _b, c, o):
        cap_1m_calls.append(_c_val(c))
        o._obj.value = 1 << 20
        return capi.QF_ERR_BUFFER_TOO_SMALL

    with pytest.raises(RuntimeError, match="1 MiB"):
        introspection.call_vram_telemetry_json(_FakeCDLL({"qf_get_vram_telemetry_json": _fn_1m_overflow}), -1)
    # 1st call at 32 KiB resizes to exact 1 MiB; 2nd call still BUFFER_TOO_SMALL -> short-circuits immediately!
    assert cap_1m_calls == [32768, 1 << 20]


def test_collect_cuda_devices_multigpu_safe_and_exceptions() -> None:
    queried: list[int] = []

    def _mem_info(idx: int) -> tuple[int, int]:
        queried.append(idx)
        return (1000 * (idx + 1), 8000)

    fake_cuda = types.SimpleNamespace(
        is_initialized=lambda: True,
        device_count=lambda: 4,
        current_device=lambda: 2,
        mem_get_info=_mem_info,
    )
    with mock.patch.dict(sys.modules, {"torch": types.SimpleNamespace(cuda=fake_cuda)}):
        ok, devs = mem._collect_cuda_devices_if_initialized(-1, live_device_ids={0})
    assert ok is True
    # Only live handle GPU 0 and current_device 2 are queried; idle GPUs 1 & 3 are never touched!
    assert queried == [0, 2]
    assert [d["device_id"] for d in devs] == [0, 2]

    # End-to-end get_vram_telemetry(device_id=-1) aggregates qf_component_resident_sum_bytes per device
    e2e_queried: list[int] = []
    e2e_cuda = types.SimpleNamespace(
        is_initialized=lambda: True,
        device_count=lambda: 3,
        current_device=lambda: 2,
        mem_get_info=lambda idx: (e2e_queried.append(idx), (5000, 10000))[1],
    )
    h_gpu0_a = _DummyHandle(device_id=0, resident=4096)
    h_gpu0_b = _DummyHandle(device_id=0, resident=1024)
    orig_live = list(wire_transport._LIVE_HANDLES)
    try:
        with wire_transport._LIVE_HANDLES_LOCK:
            wire_transport._LIVE_HANDLES.clear()
            wire_transport._LIVE_HANDLES.add(h_gpu0_a)
            wire_transport._LIVE_HANDLES.add(h_gpu0_b)
        with (
            mock.patch.object(loader, "_LIB", None),
            mock.patch.dict(sys.modules, {"torch": types.SimpleNamespace(cuda=e2e_cuda)}),
        ):
            snap = quantfunc.get_vram_telemetry(device_id=-1)
    finally:
        with wire_transport._LIVE_HANDLES_LOCK:
            wire_transport._LIVE_HANDLES.clear()
            for x in orig_live:
                wire_transport._LIVE_HANDLES.add(x)

    assert snap["telemetry_source"] == "python_fallback"
    assert snap["cuda_initialized"] is True
    assert e2e_queried == [0, 2]
    dev_by_id = {d["device_id"]: d for d in snap["devices"]}
    assert set(dev_by_id.keys()) == {0, 2}
    assert dev_by_id[0]["qf_component_resident_sum_bytes"] == 5120
    assert dev_by_id[2]["qf_component_resident_sum_bytes"] == 0

    # Exception branches fail safe without raising
    exc_init = types.SimpleNamespace(is_initialized=lambda: (_ for _ in ()).throw(RuntimeError("init")))
    with mock.patch.dict(sys.modules, {"torch": types.SimpleNamespace(cuda=exc_init)}):
        assert mem._collect_cuda_devices_if_initialized(-1) == (False, [])

    exc_cnt = types.SimpleNamespace(
        is_initialized=lambda: True,
        device_count=lambda: (_ for _ in ()).throw(RuntimeError("cnt")),
        mem_get_info=_mem_info,
    )
    with mock.patch.dict(sys.modules, {"torch": types.SimpleNamespace(cuda=exc_cnt)}):
        assert mem._collect_cuda_devices_if_initialized(-1) == (True, [])

    exc_mem = types.SimpleNamespace(
        is_initialized=lambda: True,
        device_count=lambda: 2,
        current_device=lambda: 0,
        mem_get_info=lambda _i: (_ for _ in ()).throw(RuntimeError("oom")),
    )
    with mock.patch.dict(sys.modules, {"torch": types.SimpleNamespace(cuda=exc_mem)}):
        assert mem._collect_cuda_devices_if_initialized(0) == (True, [])


def test_iter_live_handles_readonly_union_dedup_and_classify_all_six_kinds() -> None:
    # Union & dedup across _LIVE_HANDLES and _REFERENCE_AUDIO_PENDING_OWNERS with zero drain
    destroy_calls: list[int] = []
    fake_lib = types.SimpleNamespace(qf_xfm_destroy=lambda ptr: destroy_calls.append(int(ptr.value)))
    wire_transport._DEFERRED_RAW_C_DESTROYS.clear()
    wire_transport._enqueue_deferred_raw_c_destroy(fake_lib, "qf_xfm_destroy", 0x999)

    h_both = _DummyHandle(device_id=0)
    h_only_live = _DummyHandle(device_id=0)
    h_only_pending = _DummyHandle(device_id=1)

    orig_live = list(wire_transport._LIVE_HANDLES)
    orig_pending = list(wire_transport._REFERENCE_AUDIO_PENDING_OWNERS)
    try:
        with wire_transport._LIVE_HANDLES_LOCK:
            wire_transport._LIVE_HANDLES.clear()
            wire_transport._REFERENCE_AUDIO_PENDING_OWNERS.clear()
            wire_transport._LIVE_HANDLES.add(h_both)
            wire_transport._LIVE_HANDLES.add(h_only_live)
            wire_transport._REFERENCE_AUDIO_PENDING_OWNERS.add(h_both)
            wire_transport._REFERENCE_AUDIO_PENDING_OWNERS.add(h_only_pending)
        snap = wire_transport.iter_live_handles_readonly()
        assert {id(x) for x in snap} == {id(h_both), id(h_only_live), id(h_only_pending)}
        assert len(snap) == 3
        assert destroy_calls == []
    finally:
        with wire_transport._LIVE_HANDLES_LOCK:
            wire_transport._LIVE_HANDLES.clear()
            wire_transport._REFERENCE_AUDIO_PENDING_OWNERS.clear()
            for x in orig_live:
                wire_transport._LIVE_HANDLES.add(x)
            for x in orig_pending:
                wire_transport._REFERENCE_AUDIO_PENDING_OWNERS.add(x)
        wire_transport._DEFERRED_RAW_C_DESTROYS.clear()

    # All 6 component kinds incl. QFEngineHandle with VSR _model_arch
    class NativeClipHandle:
        pass

    class NativeAudioVaeHandle:
        pass

    class NativeUpscalerHandle:
        pass

    class NativeVaeHandle:
        pass

    class _NamedVsrHandle:
        pass

    class QFEngineHandle:
        def __init__(self, arch: str) -> None:
            self._model_arch = arch

    assert mem._classify_fallback_component_kind(NativeClipHandle()) == "fast_clip"
    assert mem._classify_fallback_component_kind(NativeAudioVaeHandle()) == "audio_vae"
    assert mem._classify_fallback_component_kind(NativeUpscalerHandle()) == "upscaler"
    assert mem._classify_fallback_component_kind(NativeVaeHandle()) == "video_vae"
    assert mem._classify_fallback_component_kind(_NamedVsrHandle()) == "vsr"
    for vsr_arch in ("seedvr2", "relayvsr", "flashvsr", "kandinsky_vsr", "custom_vsr"):
        assert mem._classify_fallback_component_kind(QFEngineHandle(vsr_arch)) == "vsr", vsr_arch
    assert mem._classify_fallback_component_kind(QFEngineHandle("minimax_h3")) == "dit"


def test_real_xfm_handle_caches_resident_vram_for_python_fallback() -> None:
    """CR R1 #9 + R2 #6: All 5 real native handles populate fallback cache read by get_vram_telemetry without #97."""
    calls: dict[str, int] = {"xfm": 0, "vae": 0, "audio_vae": 0, "upscaler": 0, "clip": 0}
    expected_bytes = {
        "xfm": 123_456_789,
        "vae": 23_456_789,
        "audio_vae": 3_456_789,
        "upscaler": 4_567_890,
        "clip": 56_789_012,
    }

    def _mk_res(kind: str):
        def _fn(_ptr: Any, out_ptr: Any) -> int:
            calls[kind] += 1
            out_ptr._obj.value = expected_bytes[kind]
            return capi.QF_OK

        return _fn

    def _fake_destroy(_ptr: Any) -> int:
        return capi.QF_OK

    lib96 = _FakeCDLL(
        {
            **_make_95_96_symbols(),
            "qf_xfm_resident_vram_bytes": _mk_res("xfm"),
            "qf_xfm_destroy": _fake_destroy,
            "qf_vae_resident_vram_bytes": _mk_res("vae"),
            "qf_vae_destroy": _fake_destroy,
            "qf_audio_vae_resident_vram_bytes": _mk_res("audio_vae"),
            "qf_audio_vae_destroy": _fake_destroy,
            "qf_upscaler_resident_vram_bytes": _mk_res("upscaler"),
            "qf_upscaler_destroy": _fake_destroy,
            "qf_clip_resident_vram_bytes": _mk_res("clip"),
            "qf_clip_destroy": _fake_destroy,
            "qf_last_error": lambda: b"",
        }
    )
    h_xfm = qf_handle.QFEngineHandle(lib96, ctypes.c_void_p(0x5551), device_id=0, model_arch="minimax_h3")
    h_vae = qf_handle.NativeVaeHandle(lib96, ctypes.c_void_p(0x5552), device_id=0)
    h_aud = qf_handle.NativeAudioVaeHandle(lib96, ctypes.c_void_p(0x5553), device_id=0)
    h_up = qf_handle.NativeUpscalerHandle(lib96, ctypes.c_void_p(0x5554), device_id=0)
    h_clip = qf_handle.NativeClipHandle(lib96, ctypes.c_void_p(0x5555), device_id=0)
    all_handles = [
        ("xfm", h_xfm, "dit"),
        ("vae", h_vae, "video_vae"),
        ("audio_vae", h_aud, "audio_vae"),
        ("upscaler", h_up, "upscaler"),
        ("clip", h_clip, "fast_clip"),
    ]
    try:
        for key, h, _kind in all_handles:
            assert h._last_resident_vram_bytes == 0
            assert h.resident_vram_bytes() == expected_bytes[key]
            assert h._last_resident_vram_bytes == expected_bytes[key]
            assert calls[key] == 1

        snap = quantfunc.get_vram_telemetry(device_id=0, lib=lib96)
        assert snap["telemetry_source"] == "python_fallback"
        # Fallback MUST read cached values without re-invoking any C-API resident_vram_bytes!
        assert all(v == 1 for v in calls.values())
        by_id = {c["handle_id"]: c for c in snap["components"]}
        for key, h, expected_kind in all_handles:
            matched = [c for cid, c in by_id.items() if cid.endswith(f":{id(h):x}")]
            assert len(matched) == 1, key
            assert matched[0]["resident_vram_bytes"] == expected_bytes[key], key
            assert matched[0]["component_kind"] == expected_kind, key
        xfm_entry = next(c for cid, c in by_id.items() if cid.endswith(f":{id(h_xfm):x}"))
        assert xfm_entry["arch_id"] == "minimax_h3"
    finally:
        for _key, h, _kind in all_handles:
            h.destroy()
