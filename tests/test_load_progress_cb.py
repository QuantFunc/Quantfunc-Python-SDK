"""Pure-CPU unit, lifecycle, concurrency, and mutation tests for optional load-progress callback binding."""

from __future__ import annotations

import atexit
import ctypes
import gc
import inspect
import os
import subprocess
import sys
import textwrap
import threading
import weakref
from pathlib import Path
from typing import Any

import pytest
from conftest import FakeQFLib

from quantfunc.native import capi, loader


def _reset_progress_globals(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(loader, "_LOAD_PROGRESS_CB_REF", None)
    monkeypatch.setattr(loader, "_LOAD_PROGRESS_CB_FN", None)
    monkeypatch.setattr(loader, "_LOAD_PROGRESS_CB_LIB", None)
    monkeypatch.setattr(loader, "_LOAD_PROGRESS_CB_USER_DATA", None)
    monkeypatch.setattr(loader, "_LOAD_PROGRESS_CB_ATEXIT_REGISTERED", False)
    monkeypatch.setattr(loader, "_LOAD_PROGRESS_CB_ACTIVE_DEPTH", 0)
    monkeypatch.setattr(loader, "_LOAD_PROGRESS_CB_RETIRED", [])
    monkeypatch.setattr(loader, "_HOST_OOM_CB_REF", None)
    monkeypatch.setattr(loader, "_HOST_OOM_CB_FN", None)
    monkeypatch.setattr(loader, "_HOST_OOM_CB_ATEXIT_REGISTERED", False)
    monkeypatch.setattr(loader, "_CANCEL_CB_REF", None)
    monkeypatch.setattr(loader, "_CANCEL_CB_FN", None)
    monkeypatch.setattr(loader, "_CANCEL_CB_LIB", None)
    monkeypatch.setattr(loader, "_CANCEL_CB_USER_DATA", None)
    monkeypatch.setattr(loader, "_CANCEL_CB_ATEXIT_REGISTERED", False)
    monkeypatch.setattr(loader, "_LIB", None)


def _make_legacy_52_symbol_lib() -> FakeQFLib:
    """Create a FakeQFLib with 52 symbols (core 25 + OOM + 11 VAE + cancel + 14 extras, no load progress)."""
    lib = FakeQFLib()
    lib.qf_set_host_oom_reclaim_cb = lambda _cb, _ud: capi.QF_OK
    for sym_name, _, _ in capi._OPTIONAL_VAE_CAPI_SIGNATURES:
        setattr(lib, sym_name, lambda *a, **kw: capi.QF_OK)
    lib.qf_set_cancel_cb = lambda _cb, _ud: capi.QF_OK
    return lib


def test_load_progress_legacy_compat_and_abi_frozen(monkeypatch: pytest.MonkeyPatch) -> None:
    """Old 25/37/38/52-symbol libs return False gracefully; frozen 25-symbol ABI stays untouched."""
    _reset_progress_globals(monkeypatch)

    # Core 25-symbol signature table must remain strictly frozen.
    assert len(capi._CAPI_SIGNATURES) == 25
    sig_names = [name for name, _, _ in capi._CAPI_SIGNATURES]
    assert "qf_set_load_progress_cb" not in sig_names

    # ctypes.c_void_p accepts both QF_LOAD_PROGRESS_CB_TYPE callbacks and None (NULL).
    sample_c_cb = loader.QF_LOAD_PROGRESS_CB_TYPE(lambda _c, _t, _s, _u: None)
    assert ctypes.c_void_p.from_param(sample_c_cb) is not None
    assert ctypes.c_void_p.from_param(None) is None

    # Legacy 25-symbol library.
    lib25 = FakeQFLib()
    assert loader._bind(lib25) is lib25
    assert lib25._qf_has_load_progress_cb_api is False
    assert loader.bind_optional_load_progress_cb(lib25) is False
    assert loader.has_load_progress_callback_api(lib25) is False
    assert loader.set_load_progress_callback(lib25, lambda c, t, s: None) is False
    assert loader.set_load_progress_callback(lib25, None) is False

    # Legacy 52-symbol library (missing 53rd symbol qf_set_load_progress_cb).
    lib52 = _make_legacy_52_symbol_lib()
    assert loader._bind(lib52) is lib52
    assert lib52._qf_has_load_progress_cb_api is False
    assert loader.has_load_progress_callback_api(lib52) is False
    assert loader.set_load_progress_callback(lib52, lambda c, t, s: None) is False
    assert loader.set_load_progress_callback(lib52, None) is False

    # lib=None when global _LIB is None.
    assert loader.bind_optional_load_progress_cb(None) is False
    assert loader.has_load_progress_callback_api(None) is False
    assert loader.set_load_progress_callback(None, lambda c, t, s: None) is False
    assert loader.set_load_progress_callback(None, None) is False

    # Non-callable callback raises TypeError.
    with pytest.raises(TypeError, match="callable or None"):
        loader.set_load_progress_callback(lib52, 12345)  # type: ignore[arg-type]

    # Non-callable symbol & read-only __slots__ library objects.
    class _ReadOnlySlottedFn:
        __slots__ = ()

        def __call__(self, _cb: Any, _ud: Any) -> int:
            return capi.QF_OK

    class _ReadOnlySlottedLib:
        __slots__ = ("qf_set_load_progress_cb",)

        def __init__(self, fn_val: Any) -> None:
            object.__setattr__(self, "qf_set_load_progress_cb", fn_val)

    ro_noncallable = _ReadOnlySlottedLib(999)
    assert loader.bind_optional_load_progress_cb(ro_noncallable) is False
    assert loader.has_load_progress_callback_api(ro_noncallable) is False

    ro_callable = _ReadOnlySlottedLib(_ReadOnlySlottedFn())
    assert loader.bind_optional_load_progress_cb(ro_callable) is True
    assert loader.has_load_progress_callback_api(ro_callable) is True


def test_load_progress_bind_invoke_unregister_pin_and_safety(monkeypatch: pytest.MonkeyPatch) -> None:
    """53-symbol lib binds, pins refs across drain, handles 2/3/4/cfunc arity, exceptions, and shutdown."""
    _reset_progress_globals(monkeypatch)
    atexit_calls: list[Any] = []
    monkeypatch.setattr(atexit, "register", lambda fn: atexit_calls.append(fn))

    lib53 = _make_legacy_52_symbol_lib()
    events: list[tuple[Any, Any, bool, bool]] = []
    active_slot: list[Any] = [None, None]
    prev_weak_alive_during_swap: list[bool] = []
    watched_prev_weak: list[weakref.ref[Any]] = []

    def _mock_set_progress(cb: Any, user_data: Any) -> int:
        if watched_prev_weak:
            prev_weak_alive_during_swap.append(watched_prev_weak[0]() is not None)
        active_slot[0] = cb
        active_slot[1] = user_data
        events.append((cb, user_data, loader._LOAD_PROGRESS_CB_REF is not None, cb is None))
        return capi.QF_OK

    lib53.qf_set_load_progress_cb = _mock_set_progress
    assert loader._bind(lib53) is lib53
    assert lib53._qf_has_load_progress_cb_api is True
    assert loader.has_load_progress_callback_api(lib53) is True
    assert lib53.qf_set_load_progress_cb.restype == ctypes.c_int
    assert lib53.qf_set_load_progress_cb.argtypes == [ctypes.c_void_p, ctypes.c_void_p]
    assert events == []
    # _bind() may register host-OOM reclaim atexit; isolate progress-cb registration below.
    atexit_calls.clear()

    # 1. 3-arg Python callable receives monotonic decoded (current, total, stage_str).
    seen_3: list[tuple[int, int, str]] = []
    assert loader.set_load_progress_callback(lib53, lambda cur, tot, stg: seen_3.append((cur, tot, stg))) is True
    assert len(events) == 1
    assert loader._LOAD_PROGRESS_CB_REF is events[-1][0]
    assert loader._LOAD_PROGRESS_CB_FN is _mock_set_progress
    assert atexit_calls == [loader._unregister_load_progress_cb]

    active_slot[0](0, 1000, b"open", active_slot[1])
    active_slot[0](500, 1000, b"blocks", active_slot[1])
    active_slot[0](990, 1000, None, active_slot[1])
    active_slot[0](1000, 1000, b"done", active_slot[1])
    assert seen_3 == [
        (0, 1000, "open"),
        (500, 1000, "blocks"),
        (990, 1000, ""),
        (1000, 1000, "done"),
    ]

    # 2. Replacing callback keeps previous ref alive during native swap/drain, dedupes atexit, supports 4-arg + ud.
    seen_4: list[tuple[int, int, str, Any]] = []
    watched_prev_weak.append(weakref.ref(loader._LOAD_PROGRESS_CB_REF))
    assert (
        loader.set_load_progress_callback(
            lib53,
            lambda cur, tot, stg, ud: seen_4.append((cur, tot, stg, ud)),
            user_data=77,
        )
        is True
    )
    assert prev_weak_alive_during_swap == [True]
    assert len(atexit_calls) == 1
    active_slot[0](250, 1000, b"body_blocks", active_slot[1])
    assert seen_4 == [(250, 1000, "body_blocks", 77)]
    watched_prev_weak.clear()
    prev_weak_alive_during_swap.clear()
    gc.collect()

    # 3. 2-arg callable, *args callable, uninspectable callable, and raw QF_LOAD_PROGRESS_CB_TYPE.
    seen_2: list[tuple[int, int]] = []
    assert loader.set_load_progress_callback(lib53, lambda cur, tot: seen_2.append((cur, tot))) is True
    active_slot[0](123, 1000, b"stage", None)
    assert seen_2 == [(123, 1000)]

    seen_var: list[tuple[Any, ...]] = []
    assert loader.set_load_progress_callback(lib53, lambda *args: seen_var.append(args), user_data=55) is True
    active_slot[0](321, 1000, b"varargs", active_slot[1])
    assert seen_var == [(321, 1000, "varargs", 55)]

    class _UninspectableCb:
        def __init__(self) -> None:
            self.calls: list[tuple[int, int, str]] = []

        @property
        def __signature__(self) -> Any:
            raise TypeError("broken signature")

        def __call__(self, cur: int, tot: int, stg: str) -> None:
            self.calls.append((cur, tot, stg))

    uninsp = _UninspectableCb()
    assert loader.set_load_progress_callback(lib53, uninsp) is True
    active_slot[0](400, 1000, b"uninsp", None)
    assert uninsp.calls == [(400, 1000, "uninsp")]

    seen_raw: list[tuple[int, int, bytes | None, Any]] = []
    raw_cb = loader.QF_LOAD_PROGRESS_CB_TYPE(lambda c, t, s, u: seen_raw.append((c, t, s, u)))
    assert loader.set_load_progress_callback(lib53, raw_cb, user_data=99) is True
    active_slot[0](700, 1000, b"raw_stage", active_slot[1])
    active_slot[0](800, 1000, None, active_slot[1])
    assert seen_raw == [(700, 1000, b"raw_stage", 99), (800, 1000, None, 99)]

    # 4. Explicit unregister calls fn(None, None) BEFORE dropping _LOAD_PROGRESS_CB_REF.
    assert loader.set_load_progress_callback(lib53, None) is True
    assert events[-1][0] is None and events[-1][1] is None
    assert events[-1][2] is True  # pinned ref still alive during drain!
    assert loader._LOAD_PROGRESS_CB_REF is None
    assert loader._LOAD_PROGRESS_CB_FN is None
    assert loader._LOAD_PROGRESS_CB_LIB is None
    assert loader._LOAD_PROGRESS_CB_USER_DATA is None

    # Idempotent atexit unregister + BaseException tolerance during drain.
    loader._unregister_load_progress_cb()
    monkeypatch.setattr(loader, "_LOAD_PROGRESS_CB_REF", sample_c_cb := loader.QF_LOAD_PROGRESS_CB_TYPE(lambda *a: None))
    assert sample_c_cb is not None
    monkeypatch.setattr(loader, "_LOAD_PROGRESS_CB_USER_DATA", 123)
    monkeypatch.setattr(loader, "_LOAD_PROGRESS_CB_LIB", lib53)
    monkeypatch.setattr(
        loader,
        "_LOAD_PROGRESS_CB_FN",
        lambda _cb, _ud: (_ for _ in ()).throw(KeyboardInterrupt("drain interrupted")),
    )
    loader._unregister_load_progress_cb()
    assert loader._LOAD_PROGRESS_CB_REF is None
    assert loader._LOAD_PROGRESS_CB_FN is None
    assert loader._LOAD_PROGRESS_CB_LIB is None
    assert loader._LOAD_PROGRESS_CB_USER_DATA is None

    # 5. Exception safety (RuntimeError & KeyboardInterrupt) & sys.is_finalizing() guard.
    def _boom_runtime(_c: int, _t: int, _s: str) -> None:
        raise RuntimeError("boom inside progress cb")

    def _boom_kb(_c: int, _t: int, _s: str) -> None:
        raise KeyboardInterrupt("simulated interrupt inside progress cb")

    assert loader.set_load_progress_callback(lib53, _boom_runtime) is True
    active_slot[0](10, 1000, b"open", None)  # must not raise

    assert loader.set_load_progress_callback(lib53, _boom_kb) is True
    active_slot[0](20, 1000, b"open", None)  # must not unwind across C boundary

    shutdown_hits = [0]
    assert (
        loader.set_load_progress_callback(lib53, lambda _c, _t, _s: shutdown_hits.__setitem__(0, shutdown_hits[0] + 1))
        is True
    )
    monkeypatch.setattr(sys, "is_finalizing", lambda: True)
    try:
        active_slot[0](50, 1000, b"shutdown", None)
        assert shutdown_hits == [0]
    finally:
        monkeypatch.setattr(sys, "is_finalizing", lambda: False)
        assert loader.set_load_progress_callback(lib53, None) is True

    # 6. Failed or raising registration/unregistration rolls back state cleanly (preserving pinned refs).
    prev_ref_sentinel = object()
    prev_ud_sentinel = 456
    monkeypatch.setattr(loader, "_LOAD_PROGRESS_CB_REF", prev_ref_sentinel)
    monkeypatch.setattr(loader, "_LOAD_PROGRESS_CB_USER_DATA", prev_ud_sentinel)
    monkeypatch.setattr(loader, "_LOAD_PROGRESS_CB_FN", _mock_set_progress)
    monkeypatch.setattr(loader, "_LOAD_PROGRESS_CB_LIB", lib53)

    lib53.qf_set_load_progress_cb = lambda _cb, _ud: capi.QF_ERR_INTERNAL
    assert loader.set_load_progress_callback(lib53, lambda c, t, s: None) is False
    assert loader._LOAD_PROGRESS_CB_REF is prev_ref_sentinel
    assert loader._LOAD_PROGRESS_CB_FN is _mock_set_progress
    assert loader._LOAD_PROGRESS_CB_USER_DATA == prev_ud_sentinel

    lib53.qf_set_load_progress_cb = lambda _cb, _ud: capi.QF_ERR_BUSY
    assert loader.set_load_progress_callback(lib53, None) is False
    assert loader._LOAD_PROGRESS_CB_REF is prev_ref_sentinel
    assert loader._LOAD_PROGRESS_CB_FN is _mock_set_progress

    lib53.qf_set_load_progress_cb = lambda _cb, _ud: (_ for _ in ()).throw(OSError("set fail"))
    assert loader.set_load_progress_callback(lib53, lambda c, t, s: None) is False
    assert loader.set_load_progress_callback(lib53, None) is False
    assert loader._LOAD_PROGRESS_CB_REF is prev_ref_sentinel
    assert loader._LOAD_PROGRESS_CB_FN is _mock_set_progress

    lib53.qf_set_load_progress_cb = _mock_set_progress
    assert loader.set_load_progress_callback(lib53, None) is True
    assert loader._LOAD_PROGRESS_CB_REF is None

    # 7. Global _LIB resolution & cross-lib switching + pre-validation of user_data.
    monkeypatch.setattr(loader, "_LIB", lib53)
    assert loader.has_load_progress_callback_api(None) is True
    assert loader.set_load_progress_callback(None, lambda c, t, s: None) is True
    assert loader.set_load_progress_callback(None, None) is True
    monkeypatch.setattr(loader, "_LIB", None)

    lib1_ev: list[tuple[Any, Any]] = []
    lib2_ev: list[tuple[Any, Any]] = []
    lib1 = FakeQFLib()
    lib1.qf_set_load_progress_cb = lambda cb, ud: (lib1_ev.append((cb, ud)) or capi.QF_OK)
    lib2 = FakeQFLib()
    lib2.qf_set_load_progress_cb = lambda cb, ud: (lib2_ev.append((cb, ud)) or capi.QF_OK)

    assert loader.set_load_progress_callback(lib1, lambda c, t, s: None) is True
    lib1_ref = loader._LOAD_PROGRESS_CB_REF
    for bad_ud in ({"bad": 1}, object()):
        with pytest.raises(TypeError):
            loader.set_load_progress_callback(lib2, lambda c, t, s, u: None, user_data=bad_ud)
    assert len(lib1_ev) == 1 and loader._LOAD_PROGRESS_CB_REF is lib1_ref

    # Unregistering unrelated lib2 leaves lib1 intact.
    assert loader.set_load_progress_callback(lib2, None) is True
    assert lib2_ev == [(None, None)]
    assert loader._LOAD_PROGRESS_CB_REF is lib1_ref and loader._LOAD_PROGRESS_CB_LIB is lib1

    # Switching lib1 -> lib2 drains lib1 automatically.
    assert loader.set_load_progress_callback(lib2, lambda c, t, s: None) is True
    assert lib1_ev[-1] == (None, None)
    assert loader._LOAD_PROGRESS_CB_LIB is lib2
    assert loader.set_load_progress_callback(lib2, None) is True


def test_load_progress_reentrancy_mt_stress_and_mutations(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify reentrant retirement, multi-threaded concurrent drain, mutation arms, and zero-torch import."""
    _reset_progress_globals(monkeypatch)
    monkeypatch.setattr(atexit, "register", lambda _fn: None)

    # 1. Reentrant unregister & nested replace keep retired thunks alive until outermost frame exits.
    reent_slot: list[Any] = [None]
    reent_lib = FakeQFLib()
    reent_lib.qf_set_load_progress_cb = lambda cb, _ud: (reent_slot.__setitem__(0, cb) or capi.QF_OK)

    reent_weak: list[weakref.ref[Any]] = []
    reent_alive_inside: list[bool] = []

    def _reent_unreg(_c: int, _t: int, _s: str) -> None:
        assert loader._LOAD_PROGRESS_CB_ACTIVE_DEPTH == 1
        assert loader.set_load_progress_callback(reent_lib, None) is True
        assert reent_slot[0] is None and loader._LOAD_PROGRESS_CB_REF is None
        gc.collect()
        reent_alive_inside.append(reent_weak[0]() is not None)

    assert loader.set_load_progress_callback(reent_lib, _reent_unreg) is True
    reent_weak.append(weakref.ref(loader._LOAD_PROGRESS_CB_REF))
    reent_slot[0](100, 1000, b"reent", None)
    assert reent_alive_inside == [True]
    assert loader._LOAD_PROGRESS_CB_ACTIVE_DEPTH == 0
    assert loader._LOAD_PROGRESS_CB_RETIRED == []
    gc.collect()
    assert reent_weak[0]() is None

    # 2. Multi-threaded concurrent invoke / replace / unregister stress test.
    mt_lock = threading.Lock()
    mt_cond = threading.Condition(mt_lock)
    mt_slot: dict[str, Any] = {"cb": None, "ud": None, "in_flight": 0}
    mt_lib = FakeQFLib()

    def _mt_set(cb: Any, ud: Any) -> int:
        with mt_cond:
            mt_slot["cb"] = cb
            mt_slot["ud"] = ud
            if loader._LOAD_PROGRESS_CB_ACTIVE_DEPTH == 0:
                while mt_slot["in_flight"] > 0:
                    mt_cond.wait(timeout=1.0)
        return capi.QF_OK

    mt_lib.qf_set_load_progress_cb = _mt_set
    mt_errors: list[BaseException] = []

    def _mt_caller() -> None:
        try:
            for step in range(40):
                with mt_cond:
                    fn_ptr = mt_slot["cb"]
                    ud_ptr = mt_slot["ud"]
                    if fn_ptr is not None:
                        mt_slot["in_flight"] += 1
                if fn_ptr is not None:
                    try:
                        fn_ptr(step * 25, 1000, b"blocks", ud_ptr)
                    finally:
                        with mt_cond:
                            mt_slot["in_flight"] -= 1
                            mt_cond.notify_all()
        except BaseException as exc:  # noqa: BLE001
            mt_errors.append(exc)

    def _mt_mutator(idx: int) -> None:
        try:
            for j in range(30):
                if j % 3 == 0:
                    loader.set_load_progress_callback(mt_lib, None)
                elif j % 2 == 0:
                    loader.set_load_progress_callback(mt_lib, lambda c, t, s, u: None, user_data=idx + 1)
                else:
                    loader.set_load_progress_callback(mt_lib, lambda c, t, s: None)
        except BaseException as exc:  # noqa: BLE001
            mt_errors.append(exc)

    threads = [threading.Thread(target=_mt_caller) for _ in range(3)] + [
        threading.Thread(target=_mt_mutator, args=(k,)) for k in range(2)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
        assert not t.is_alive()
    assert mt_errors == []
    loader._unregister_load_progress_cb()
    assert loader._LOAD_PROGRESS_CB_ACTIVE_DEPTH == 0
    assert loader._LOAD_PROGRESS_CB_RETIRED == []

    # 3. Mutation arm M1: Dropping _LOAD_PROGRESS_CB_REF before fn(None, None) turns RED.
    drain_src = textwrap.dedent(inspect.getsource(loader._drain_load_progress_cb_locked))
    assert "    _LOAD_PROGRESS_CB_REF = None\n" in drain_src
    assert "    if fn is not None:\n" in drain_src
    mut_drain_src = (
        drain_src.replace("def _drain_load_progress_cb_locked", "def _mut_drain_early_drop", 1)
        .replace("    _LOAD_PROGRESS_CB_REF = None\n", "", 1)
        .replace("    if fn is not None:\n", "    _LOAD_PROGRESS_CB_REF = None\n    if fn is not None:\n", 1)
    )
    assert mut_drain_src != drain_src
    mut_ns: dict[str, Any] = {}
    exec(mut_drain_src, loader.__dict__, mut_ns)
    observed_ref: list[bool] = []
    monkeypatch.setattr(loader, "_LOAD_PROGRESS_CB_REF", loader.QF_LOAD_PROGRESS_CB_TYPE(lambda *a: None))
    monkeypatch.setattr(
        loader,
        "_LOAD_PROGRESS_CB_FN",
        lambda cb, _ud: observed_ref.append(loader._LOAD_PROGRESS_CB_REF is not None) if cb is None else 0,
    )
    mut_ns["_mut_drain_early_drop"]()
    assert observed_ref == [False]
    with pytest.raises(AssertionError):
        assert observed_ref == [True]

    # 4. Mutation arm M2: Narrowing BaseException or removing sys.is_finalizing() guard turns RED.
    tramp_src = textwrap.dedent(inspect.getsource(loader._make_load_progress_trampoline))
    mut_exc_src = tramp_src.replace(
        "def _make_load_progress_trampoline", "def _mut_tramp_exc", 1
    ).replace("except BaseException:", "except Exception:", 1)
    assert mut_exc_src != tramp_src
    exec(mut_exc_src, loader.__dict__, mut_ns)
    mut_tramp_exc = mut_ns["_mut_tramp_exc"](
        lambda _c, _t, _s: (_ for _ in ()).throw(KeyboardInterrupt("mut kb"))
    )
    with pytest.raises(KeyboardInterrupt, match="mut kb"):
        mut_tramp_exc(1, 1000, b"x", None)

    mut_fin_src = tramp_src.replace(
        "def _make_load_progress_trampoline", "def _mut_tramp_fin", 1
    ).replace("if _sys is None or _sys.is_finalizing():", "if False:", 1)
    assert mut_fin_src != tramp_src
    exec(mut_fin_src, loader.__dict__, mut_ns)
    fin_hits = [0]
    mut_tramp_fin = mut_ns["_mut_tramp_fin"](lambda _c, _t, _s: fin_hits.__setitem__(0, 1))
    monkeypatch.setattr(sys, "is_finalizing", lambda: True)
    try:
        mut_tramp_fin(1, 1000, b"x", None)
        with pytest.raises(AssertionError):
            assert fin_hits == [0]
    finally:
        monkeypatch.setattr(sys, "is_finalizing", lambda: False)

    # 5. Subprocess zero-torch / zero-numpy clean-import check.
    repo_root = Path(__file__).resolve().parent.parent
    probe = (
        "import sys; sys.modules['torch'] = None; sys.modules['numpy'] = None; "
        "from quantfunc.native import capi, loader; "
        "assert len(capi._CAPI_SIGNATURES) == 25; "
        "assert callable(loader.bind_optional_load_progress_cb); "
        "assert callable(loader.has_load_progress_callback_api); "
        "assert callable(loader.set_load_progress_callback); "
        "assert sys.modules.get('torch') is None; "
        "assert sys.modules.get('numpy') is None"
    )
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = str(repo_root) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"STDERR:\n{proc.stderr}"
