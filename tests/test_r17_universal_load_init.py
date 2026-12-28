"""Unit, negative, security, and mutation tests for R17 universal load & cold-init optimizations."""

from __future__ import annotations

import ctypes
import errno
import gc
import hashlib
import json
import os
import struct
import subprocess
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

from quantfunc.core import checkpoint, config, lora, registry
from quantfunc.models import auto as models_auto
from quantfunc.native import capi, errors, handle, installer, loader
from quantfunc.pipelines import h3_upscaler, minimax_h3_image

REPO_ROOT = Path(__file__).resolve().parent.parent


def _write_safetensors(
    path: Path,
    header_obj: Any,
    *,
    payload: bytes = b"",
    raw_header_bytes: bytes | None = None,
    declared_header_len: int | None = None,
) -> Path:
    hdr_bytes = (
        raw_header_bytes
        if raw_header_bytes is not None
        else json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
    )
    hdr_len = len(hdr_bytes) if declared_header_len is None else declared_header_len
    path.write_bytes(struct.pack("<Q", hdr_len) + hdr_bytes + payload)
    return path


def _fake_stat(
    st: os.stat_result,
    *,
    st_ino: int | None = None,
    st_size: int | None = None,
    st_mtime_ns: int | None = None,
    st_ctime_ns: int | None = None,
    st_dev: int | None = None,
    st_mode: int | None = None,
    st_file_attributes: int | None = None,
) -> types.SimpleNamespace:
    ns = types.SimpleNamespace(
        st_mode=st.st_mode if st_mode is None else st_mode,
        st_ino=st.st_ino if st_ino is None else st_ino,
        st_dev=st.st_dev if st_dev is None else st_dev,
        st_size=st.st_size if st_size is None else st_size,
        st_mtime_ns=st.st_mtime_ns if st_mtime_ns is None else st_mtime_ns,
        st_mtime=st.st_mtime,
        st_ctime_ns=st.st_ctime_ns if st_ctime_ns is None else st_ctime_ns,
    )
    if st_file_attributes is not None:
        ns.st_file_attributes = st_file_attributes
    return ns


def _make_fake_cdll_class(
    fn_impl: Any,
    *,
    version: bytes = b"0.0.29",
) -> type[ctypes.CDLL]:
    class _FakeCDLL(ctypes.CDLL):
        def __init__(self) -> None:  # noqa: D401 - skip dlopen in unit test
            self._name = "fake_libquantfunc.so"
            self._handle = 0x1234
            self.qf_auth_configure = fn_impl
            self.qf_last_error = lambda: b""
            self.qf_version = lambda: version

    return _FakeCDLL


def _make_fake_engine_lib() -> Any:
    class _Lib:
        def __init__(self) -> None:
            self.created_configs: list[dict[str, Any]] = []

        def qf_version(self) -> bytes:
            return b"0.0.29"

        def qf_last_error(self) -> bytes:
            return b""

        def qf_auth_configure(self, _ptr: Any) -> int:
            return capi.QF_OK

        def qf_xfm_create(self, params_ptr: Any, out_ptr: Any) -> int:
            raw = params_ptr._obj.config_json
            cfg = json.loads(raw.decode("utf-8")) if raw else {}
            self.created_configs.append(cfg)
            out_ptr._obj.value = 0xBEEF
            return capi.QF_OK

        def qf_xfm_destroy(self, _h: int) -> None:
            pass

    return _Lib()


@pytest.fixture(autouse=True)
def _reset_r17_caches() -> Any:
    installer.clear_sha256_cache()
    checkpoint.clear_safetensors_header_cache()
    config.clear_config_json_cache()
    handle.clear_bundle_sync_cache()
    handle.clear_auth_sync_cache()
    registry.clear_bundled_presets_cache()
    yield
    installer.clear_sha256_cache()
    checkpoint.clear_safetensors_header_cache()
    config.clear_config_json_cache()
    handle.clear_bundle_sync_cache()
    handle.clear_auth_sync_cache()
    registry.clear_bundled_presets_cache()


def _setup_installed_engine(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Path, Path, Path, dict[str, Any]]:
    plat = installer._engine_platform()
    assert plat is not None
    engine_dir = tmp_path / "engine_root"
    bin_dir = Path(installer._engine_bin_dir(engine_dir))
    host_name = plat["hosts"][12]
    meta = {
        "version": "0.0.29",
        "set": "consumer",
        "cuda": 12,
        "sms": [89],
        "host": host_name,
        "sha256": {},
    }
    pair_dir = bin_dir / installer._pair_dir(meta)
    pair_dir.mkdir(parents=True)
    host_path = pair_dir / host_name
    host_bytes = b"\x7fELF" + b"A" * 65536
    host_path.write_bytes(host_bytes)
    aged_ns = time.time_ns() - 2_000_000_000
    os.utime(host_path, ns=(aged_ns, aged_ns))
    meta["sha256"][host_name] = hashlib.sha256(host_bytes).hexdigest()
    marker_path = bin_dir / ".engine-consumer-cu12.json"
    marker_path.write_text(json.dumps(meta), encoding="utf-8")

    monkeypatch.setenv("QF_ENGINE_DIR", str(engine_dir))
    monkeypatch.delenv("QF_NATIVE_SO_PATH", raising=False)
    monkeypatch.setattr(installer, "_torch_cuda_major", lambda: 12)
    monkeypatch.setattr(installer, "_gpu_sm", lambda _dev: 89)
    monkeypatch.setattr(installer, "_markers", lambda _d=None: [(str(marker_path), meta)])
    return engine_dir, pair_dir, host_path, meta


# ---------------------------------------------------------------------------
# S-01 / S-02 (M-S1): P0-1 SHA-256 cache, loader dedup, TOCTOU & symlinks
# ---------------------------------------------------------------------------


def test_p0_sha256_cache_invalidation_toctou_and_parent_symlinks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from quantfunc.native._installer import atomic_store as _a

    real_time_ns = time.time_ns
    monkeypatch.setattr(_a.time, "time_ns", lambda: real_time_ns() + 2_000_000_000)

    engine_dir, pair_dir, host_path, meta = _setup_installed_engine(tmp_path, monkeypatch)
    bin_dir = Path(installer._engine_bin_dir(engine_dir))

    # loader must keep has_ready_so attribute for monkeypatch compatibility
    assert hasattr(loader, "has_ready_so")

    real_open_helper = installer._open_regular_ro_nonblock
    open_calls: list[str] = []

    def _spy_open(path: str | os.PathLike[str], *, nofollow: bool = False) -> Any:
        open_calls.append(os.fspath(path))
        return real_open_helper(path, nofollow=nofollow)

    monkeypatch.setattr(installer, "_open_regular_ro_nonblock", _spy_open)

    # Cold start: has_ready_so() -> load_lib() hashes host binary strictly once
    class _DummyCDLL:
        def __init__(self) -> None:
            for sym, _, _ in (*capi._CAPI_SIGNATURES, *capi._OPTIONAL_VAE_CAPI_SIGNATURES):
                setattr(self, sym, lambda *a, **kw: 0)
            self.qf_version = lambda: b"0.0.29"
            self.qf_last_error = lambda: b""
            self.qf_get_log_level = lambda: 3

    monkeypatch.setattr(loader, "_LIB", None)
    monkeypatch.setattr(loader, "_engine_local_choice", lambda: None)
    monkeypatch.setattr(loader, "assert_toolchain_compatible", lambda *a, **kw: None)
    monkeypatch.setattr(loader, "_register_windows_dll_dirs", lambda *a, **kw: None)
    monkeypatch.setattr(loader, "_engine_cuda_needs", lambda *a, **kw: None)
    monkeypatch.setattr(loader, "_torch_cuda_plan", lambda *a, **kw: ([], set(), []))
    monkeypatch.setattr(loader, "_sidecar_preloads", lambda *a, **kw: [])
    monkeypatch.setattr(loader, "_assert_torch_cuda_family", lambda *a, **kw: None)
    monkeypatch.setattr(loader, "_engine_load_ok", lambda *a, **kw: True)
    monkeypatch.setattr(loader, "_bind", lambda raw: raw)
    monkeypatch.setattr(loader.ctypes, "CDLL", lambda *a, **kw: _DummyCDLL())

    assert installer.has_ready_so(device_id=0, engine_dir=engine_dir) is True
    assert loader.load_lib(device_id=0) is not None
    assert len(open_calls) == 1

    # chmod / st_ctime_ns change safely invalidates SHA-256 cache (guards against utime backdating),
    # while repeated reads without metadata mutation stay cached (0 extra reads).
    st_before_chmod = os.lstat(host_path)
    os.chmod(host_path, 0o750)
    st_after_chmod = os.lstat(host_path)
    assert installer._sha256_of(str(host_path)) == meta["sha256"][meta["host"]]
    expected_opens_after_chmod = 2 if st_after_chmod.st_ctime_ns != st_before_chmod.st_ctime_ns else 1
    assert len(open_calls) == expected_opens_after_chmod
    assert installer._sha256_of(str(host_path)) == meta["sha256"][meta["host"]]
    assert len(open_calls) == expected_opens_after_chmod
    # Explicit deterministic st_ctime_ns bump MUST miss cache and re-read
    with (
        mock.patch.object(os, "lstat", return_value=_fake_stat(st_after_chmod, st_ctime_ns=st_after_chmod.st_ctime_ns + 1)),
        mock.patch.object(os, "fstat", return_value=_fake_stat(st_after_chmod, st_ctime_ns=st_after_chmod.st_ctime_ns + 1)),
    ):
        assert installer._sha256_of(str(host_path)) == meta["sha256"][meta["host"]]
    assert len(open_calls) == expected_opens_after_chmod + 1

    # normcase path alias shares the same cache entry (simulate case-insensitive realpath on Linux)
    real_realpath = os.path.realpath
    with (
        mock.patch.object(os.path, "normcase", side_effect=lambda p: p.lower()),
        mock.patch.object(os.path, "realpath", side_effect=lambda p: real_realpath(p).upper()),
    ):
        installer.clear_sha256_cache()
        open_calls.clear()
        d1 = installer._sha256_of(str(host_path))
    with (
        mock.patch.object(os.path, "normcase", side_effect=lambda p: p.lower()),
        mock.patch.object(os.path, "realpath", side_effect=lambda p: real_realpath(p).lower()),
    ):
        d2 = installer._sha256_of(str(host_path))
    assert d1 == d2
    assert len(open_calls) == 1
    assert len(installer._SHA256_CACHE) == 1

    # mtime_ns change invalidates
    st_now = os.stat(host_path)
    os.utime(host_path, ns=(st_now.st_atime_ns, st_now.st_mtime_ns + 10_000_000))
    assert installer._sha256_of(str(host_path)) == meta["sha256"][meta["host"]]
    assert len(open_calls) == 2

    # size change invalidates (using >=64 KiB aged binary so cache is genuinely populated first!)
    installer.clear_sha256_cache()
    tampered_size = tmp_path / "tampered_size.so"
    tampered_size.write_bytes(b"short" + b"S" * 65536)
    d_short = installer._sha256_of(str(tampered_size))
    assert len(installer._SHA256_CACHE) == 1
    st_t = os.stat(tampered_size)
    tampered_size.write_bytes(b"longer_payload_bytes" + b"L" * 65536)
    os.utime(tampered_size, ns=(st_t.st_atime_ns, st_t.st_mtime_ns))
    assert installer._sha256_of(str(tampered_size)) != d_short

    # Atomic replace (new st_ino) invalidates and resolve_so_path fails closed & removes marker
    marker_path = Path(installer._markers(engine_dir)[0][0])
    repl = pair_dir / "host.tmp"
    repl.write_bytes(b"\x7fELF" + b"B" * 65536)
    os.utime(repl, ns=(st_now.st_atime_ns, st_now.st_mtime_ns + 10_000_000))
    os.replace(repl, host_path)
    assert installer.has_ready_so(device_id=0, engine_dir=engine_dir) is False
    with pytest.raises(RuntimeError, match="failed SHA-256"):
        installer.resolve_so_path(device_id=0, engine_dir=engine_dir)
    assert not marker_path.exists()

    # st_ino == 0 never cached (positive baseline proves file WOULD be cached when st_ino != 0!)
    installer.clear_sha256_cache()
    zero_ino_file = tmp_path / "zero_ino.so"
    zero_payload = b"zero_ino_data" + b"Z" * 65536
    zero_ino_file.write_bytes(zero_payload)
    assert installer._sha256_of(str(zero_ino_file)) == hashlib.sha256(zero_payload).hexdigest()
    assert len(installer._SHA256_CACHE) == 1
    installer.clear_sha256_cache()
    real_lstat = os.lstat
    real_fstat = os.fstat
    with (
        mock.patch.object(os, "lstat", side_effect=lambda p: _fake_stat(real_lstat(p), st_ino=0)),
        mock.patch.object(os, "fstat", side_effect=lambda fd: _fake_stat(real_fstat(fd), st_ino=0)),
    ):
        assert installer._sha256_of(str(zero_ino_file)) == hashlib.sha256(zero_payload).hexdigest()
    assert len(installer._SHA256_CACHE) == 0

    # TOCTOU: st_pre != fst_pre, fst_pre != fst_post, total_read != st_size never cached
    # (positive baseline proves >=64 KiB aged file IS cached when stats match!)
    toctou_file = tmp_path / "toctou.so"
    toctou_file.write_bytes(b"1234567890" + b"T" * 65536)
    installer.clear_sha256_cache()
    installer._sha256_of(str(toctou_file))
    assert len(installer._SHA256_CACHE) == 1
    installer.clear_sha256_cache()

    real_st = real_lstat(toctou_file)
    with mock.patch.object(os, "fstat", return_value=_fake_stat(real_st, st_mtime_ns=real_st.st_mtime_ns + 1)):
        installer._sha256_of(str(toctou_file))
    assert len(installer._SHA256_CACHE) == 0

    fstat_seq = iter([real_st, _fake_stat(real_st, st_size=real_st.st_size + 1)])
    with mock.patch.object(os, "fstat", side_effect=lambda _fd: next(fstat_seq)):
        installer._sha256_of(str(toctou_file))
    assert len(installer._SHA256_CACHE) == 0

    with mock.patch.object(os, "lstat", return_value=_fake_stat(real_st, st_size=real_st.st_size + 5)), \
         mock.patch.object(os, "fstat", return_value=_fake_stat(real_st, st_size=real_st.st_size + 5)):
        installer._sha256_of(str(toctou_file))
    assert len(installer._SHA256_CACHE) == 0

    # FIFO rejected without blocking; symlink rejected by _sha256_of directly
    if hasattr(os, "mkfifo"):
        fifo = tmp_path / "evil.so"
        os.mkfifo(fifo)
        with pytest.raises(OSError) as exc_info:
            installer._sha256_of(str(fifo))
        assert exc_info.value.errno == errno.EINVAL

    sym_file = tmp_path / "sym.so"
    sym_file.symlink_to(toctou_file)
    with pytest.raises(OSError) as exc_info:
        installer._sha256_of(str(sym_file))
    assert exc_info.value.errno == errno.ELOOP

    # _pair_intact rejects symlink root_dir / bin_dir / pair / fp with 0 _sha256_of calls
    for target in (str(engine_dir), str(bin_dir), str(pair_dir), str(host_path)):
        sha_spy = mock.Mock(side_effect=AssertionError("_sha256_of must not be called"))
        real_islink = os.path.islink
        with (
            mock.patch.object(installer, "_sha256_of", sha_spy),
            mock.patch.object(os.path, "islink", side_effect=lambda p, t=target, r=real_islink: True if p == t else r(p)),
        ):
            assert installer._pair_intact(meta, engine_dir=engine_dir) is False
        sha_spy.assert_not_called()

    # LRU-64 eviction & 8-thread concurrency (using >=64 KiB aged binaries eligible for SHA-256 cache)
    installer.clear_sha256_cache()
    files = []
    lru_aged_ns = time.time_ns() - 2_000_000_000
    for i in range(80):
        fp = tmp_path / f"lru_{i}.so"
        fp.write_bytes(f"payload-{i:02d}".encode() + b"\x00" * 65536)
        os.utime(fp, ns=(lru_aged_ns, lru_aged_ns))
        files.append(fp)
        installer._sha256_of(str(fp))
    assert len(installer._SHA256_CACHE) == 64
    oldest_key = (installer._canon_cache_path(files[0]), *installer._sha256_stat_key(os.lstat(files[0])))
    newest_key = (installer._canon_cache_path(files[-1]), *installer._sha256_stat_key(os.lstat(files[-1])))
    assert oldest_key not in installer._SHA256_CACHE
    assert newest_key in installer._SHA256_CACHE

    expected = hashlib.sha256(b"payload-79" + b"\x00" * 65536).hexdigest()
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: installer._sha256_of(str(files[-1])), range(32)))
    assert all(r == expected for r in results)


def test_mut_p0_sdk_sha256_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M-S1: dropping st_ino, st_size, or st_ctime_ns from _sha256_stat_key breaks invalidation invariants."""
    from quantfunc.native._installer import atomic_store as _a

    real_time_ns = time.time_ns
    monkeypatch.setattr(_a.time, "time_ns", lambda: real_time_ns() + 2_000_000_000)

    fp = tmp_path / "mut.so"
    aged_ns = time.time_ns() - 2_000_000_000
    fp.write_bytes(b"original-bytes" + b"A" * 65536)
    os.utime(fp, ns=(aged_ns, aged_ns))
    orig_digest = installer._sha256_of(str(fp))
    st_orig = os.lstat(fp)

    # Mutate 1: drop st_ino & st_ctime_ns -> atomic replace with matching mtime/size returns stale digest
    installer.clear_sha256_cache()
    monkeypatch.setattr(
        installer,
        "_sha256_stat_key",
        lambda s: (int(s.st_dev), 1, int(s.st_size), int(s.st_mtime_ns), 1),
    )
    assert installer._sha256_of(str(fp)) == orig_digest
    repl = tmp_path / "mut_repl.so"
    repl.write_bytes(b"REPLACED-BYTES" + b"A" * 65536)
    os.utime(repl, ns=(st_orig.st_atime_ns, st_orig.st_mtime_ns))
    os.replace(repl, fp)
    with pytest.raises(AssertionError):
        assert installer._sha256_of(str(fp)) != orig_digest

    # Mutate 2: drop st_size & st_ctime_ns -> same-mtime resize returns stale digest
    installer.clear_sha256_cache()
    monkeypatch.setattr(
        installer,
        "_sha256_stat_key",
        lambda s: (int(s.st_dev), int(s.st_ino), 0, int(s.st_mtime_ns), 1),
    )
    d1 = installer._sha256_of(str(fp))
    st1 = os.lstat(fp)
    fp.write_bytes(b"DIFFERENT-LENGTH-DATA" + b"B" * 65536)
    os.utime(fp, ns=(st1.st_atime_ns, st1.st_mtime_ns))
    with pytest.raises(AssertionError):
        assert installer._sha256_of(str(fp)) != d1


# ---------------------------------------------------------------------------
# S-03 / S-04 / S-05 / S-06 (M-S2): P1-3 safetensors header cache
# ---------------------------------------------------------------------------


def _build_flux2_ckpt(path: Path) -> Path:
    hdr = {
        "img_in.weight": {"dtype": "F16", "shape": [64, 32], "data_offsets": [0, 4096]},
        "txt_in.weight": {"dtype": "F16", "shape": [64, 128], "data_offsets": [4096, 20480]},
        "double_blocks.0.img_attn.qkv.weight": {"dtype": "F16", "shape": [4, 4], "data_offsets": [20480, 20512]},
        "double_stream_modulation_img.lin.weight": {"dtype": "F16", "shape": [4, 4], "data_offsets": [20512, 20544]},
        "double_stream_modulation_txt.lin.weight": {"dtype": "F16", "shape": [4, 4], "data_offsets": [20544, 20576]},
        "single_stream_modulation.lin.weight": {"dtype": "F16", "shape": [4, 4], "data_offsets": [20576, 20608]},
    }
    return _write_safetensors(path, hdr, payload=b"\x00" * 20608)


def _build_flux3_ckpt(path: Path) -> Path:
    hdr = {
        "img_in.weight": {"dtype": "F16", "shape": [64, 32], "data_offsets": [0, 4096]},
        "txt_in.weight": {"dtype": "F16", "shape": [64, 128], "data_offsets": [4096, 20480]},
        "content_mode_blocks.image.0.attn.qkv.weight": {"dtype": "F16", "shape": [4, 4], "data_offsets": [20480, 20512]},
        "content_mode_blocks.image_cond.0.attn.qkv.weight": {"dtype": "F16", "shape": [4, 4], "data_offsets": [20512, 20544]},
        "txt_mode_blocks.0.attn.qkv.weight": {"dtype": "F16", "shape": [4, 4], "data_offsets": [20544, 20576]},
        "single_stream_modulations.txt.lin.weight": {"dtype": "F16", "shape": [4, 4], "data_offsets": [20576, 20608]},
    }
    return _write_safetensors(path, hdr, payload=b"\x00" * 20608)


def test_p1_flux2_flux3_slices_and_h3_image_header_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_loads = json.loads
    real_read_hdr = checkpoint._read_header_from_fh
    parse_calls = 0
    read_hdr_calls = 0

    def _spy_loads(*args: Any, **kwargs: Any) -> Any:
        nonlocal parse_calls
        if kwargs.get("parse_constant") is checkpoint._reject_json_constant:
            parse_calls += 1
        return real_loads(*args, **kwargs)

    def _spy_read_hdr(*args: Any, **kwargs: Any) -> Any:
        nonlocal read_hdr_calls
        read_hdr_calls += 1
        return real_read_hdr(*args, **kwargs)

    # FLUX.2 Auto full chain parses safetensors header strictly once
    flux2_ckpt = _build_flux2_ckpt(tmp_path / "flux2_dev.safetensors")
    lib = _make_fake_engine_lib()
    monkeypatch.setattr(checkpoint.json, "loads", _spy_loads)
    monkeypatch.setattr(checkpoint, "_read_header_from_fh", _spy_read_hdr)
    parse_calls = 0
    read_hdr_calls = 0
    m2 = models_auto.AutoQuantFuncTransformer.from_single_file(
        flux2_ckpt,
        config={"in_channels": 32, "context_in_dim": 128},
        lib=lib,
    )
    try:
        assert m2.model_arch == "flux2"
        assert parse_calls == 1
        assert read_hdr_calls == 1
    finally:
        m2.close()

    # FLUX.3 Auto full chain parses safetensors header strictly once
    flux3_ckpt = _build_flux3_ckpt(tmp_path / "flux3_base.safetensors")
    parse_calls = 0
    read_hdr_calls = 0
    m3 = models_auto.AutoQuantFuncTransformer.from_single_file(
        flux3_ckpt,
        config={"in_channels": 32, "context_in_dim": 128},
        lib=lib,
    )
    try:
        assert m3.model_arch == "flux3"
        assert parse_calls == 1
        assert read_hdr_calls == 1
    finally:
        m3.close()

    # open_safetensors_header_with_slices: miss isolates mutation; hit reads slices & tensors from FD
    q_bytes = b'{"format":"int8"}'
    t_bytes = b"\x01\x02\x03\x04"
    sliced_ckpt = _write_safetensors(
        tmp_path / "sliced.safetensors",
        {
            "w.comfy_quant": {"dtype": "U8", "shape": [len(q_bytes)], "data_offsets": [0, len(q_bytes)]},
            "w.weight": {"dtype": "U8", "shape": [len(t_bytes)], "data_offsets": [len(q_bytes), len(q_bytes) + len(t_bytes)]},
        },
        payload=q_bytes + t_bytes,
    )
    parse_calls = 0
    with checkpoint.open_safetensors_header_with_slices(
        sliced_ckpt,
        slice_predicate=lambda k: k.endswith(".comfy_quant"),
    ) as (hdr1, slices1, read_t1):
        assert parse_calls == 1
        assert slices1 == {"w.comfy_quant": q_bytes}
        assert read_t1(["w.weight"]) == {"w.weight": t_bytes}
        hdr1.pop("w.weight")
        hdr1["w.comfy_quant"]["shape"].append(999)

    with checkpoint.open_safetensors_header_with_slices(
        sliced_ckpt,
        slice_predicate=lambda k: k.endswith(".comfy_quant"),
    ) as (hdr2, slices2, read_t2):
        assert parse_calls == 1
        assert "w.weight" in hdr2
        assert hdr2["w.comfy_quant"]["shape"] == [len(q_bytes)]
        assert slices2 == {"w.comfy_quant": q_bytes}
        assert read_t2(["w.weight"]) == {"w.weight": t_bytes}

    # minimax_h3_image._try_load_embedded_safetensors_tokenizer hits header cache
    tok_ckpt = _write_safetensors(
        tmp_path / "h3_img_tok.safetensors",
        {
            "__metadata__": {"qwen_tokenizer_json": '{"dummy":true}'},
            "a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
        },
        payload=b"\x00" * 4,
    )
    fake_tok_mod = types.SimpleNamespace(
        Tokenizer=types.SimpleNamespace(
            from_str=lambda s: types.SimpleNamespace(
                encode=lambda txt: types.SimpleNamespace(ids=[1, 2], attention_mask=[1, 1]),
                token_to_id=lambda _t: 0,
                get_vocab_size=lambda: 16,
                raw=s,
            )
        )
    )
    monkeypatch.setitem(sys.modules, "tokenizers", fake_tok_mod)
    parse_calls = 0
    _ = checkpoint.sniff_safetensors_header(tok_ckpt)
    assert parse_calls == 1
    tok_obj = minimax_h3_image._try_load_embedded_safetensors_tokenizer(tok_ckpt)
    assert tok_obj is not None
    assert parse_calls == 1


def test_p1_checkpoint_security_budget_and_toctou(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    valid = _write_safetensors(
        tmp_path / "sec.safetensors",
        {
            "__metadata__": {"k": "v"},
            "a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
        },
        payload=b"\x00" * 4,
    )
    _ = checkpoint.sniff_safetensors_header(valid, validate_offsets=False)

    # follow_symlinks=False rejects live symlink (even when target is cached!), broken link, reparse point
    sym = tmp_path / "sec_link.safetensors"
    sym.symlink_to(valid)
    with pytest.raises(ValueError, match="must not be a symlink"):
        checkpoint.sniff_safetensors_header(sym, follow_symlinks=False)

    broken = tmp_path / "broken_link.safetensors"
    broken.symlink_to(tmp_path / "does_not_exist.safetensors")
    with pytest.raises(FileNotFoundError):
        checkpoint.sniff_safetensors_header(broken, follow_symlinks=False)

    real_lstat = os.lstat
    with mock.patch.object(
        os,
        "lstat",
        side_effect=lambda p: _fake_stat(real_lstat(p), st_file_attributes=0x0400),
    ):
        with pytest.raises(ValueError, match="must not be a symlink"):
            checkpoint.sniff_safetensors_header(valid, follow_symlinks=False)

    # Tightened max_header_bytes fails even on cache hit
    with pytest.raises(ValueError, match="Implausible"):
        checkpoint.sniff_safetensors_header(valid, max_header_bytes=4)

    # Copy-on-read isolation
    h1 = checkpoint.sniff_safetensors_header(valid)
    h1["__metadata__"]["k"] = "poisoned"
    h1["a"]["data_offsets"][0] = 999
    h2 = checkpoint.sniff_safetensors_header(valid)
    assert h2["__metadata__"]["k"] == "v"
    assert h2["a"]["data_offsets"] == [0, 4]

    # offsets_validated False -> True upgrade rejects bad offsets & upgrades on valid
    bad_off = _write_safetensors(
        tmp_path / "overlap.safetensors",
        {
            "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
            "b": {"dtype": "F32", "shape": [1], "data_offsets": [4, 8]},
        },
        payload=b"\x00" * 8,
    )
    _ = checkpoint.sniff_safetensors_header(bad_off, validate_offsets=False)
    bad_key = (installer._canon_cache_path(bad_off), *installer._stat4(os.stat(bad_off)))
    assert checkpoint._ST_HEADER_CACHE[bad_key][3] is False
    with pytest.raises(ValueError, match="Overlapping"):
        checkpoint.sniff_safetensors_header(bad_off, validate_offsets=True)
    assert checkpoint._ST_HEADER_CACHE[bad_key][3] is False

    valid_key = (installer._canon_cache_path(valid), *installer._stat4(os.stat(valid)))
    assert checkpoint._ST_HEADER_CACHE[valid_key][3] is False
    _ = checkpoint.sniff_safetensors_header(valid, validate_offsets=True)
    assert checkpoint._ST_HEADER_CACHE[valid_key][3] is True

    # Byte budget: 64 MiB total cap evicts oldest; >8 MiB single entry skipped (real file!)
    checkpoint.clear_safetensors_header_cache()
    assert checkpoint._ST_HEADER_CACHE_CUR_BYTES == 0
    for i in range(10):
        checkpoint._put_cached_st_header(
            (f"/synthetic/{i}", 1, i + 1, 100, 100),
            {"x": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]}},
            8,
            1,
            offsets_validated=True,
            raw_hdr_len=7 * 1024 * 1024,
        )
    assert checkpoint._ST_HEADER_CACHE_CUR_BYTES <= 64 * 1024 * 1024
    assert ("/synthetic/0", 1, 1, 100, 100) not in checkpoint._ST_HEADER_CACHE

    checkpoint.clear_safetensors_header_cache()
    pad_len = 8 * 1024 * 1024 + 64
    big_hdr = b'{"__metadata__":{"p":"' + (b"x" * pad_len) + b'"}}'
    big_file = _write_safetensors(tmp_path / "big_hdr.safetensors", None, raw_header_bytes=big_hdr)
    parsed_big = checkpoint.sniff_safetensors_header(big_file)
    assert "__metadata__" in parsed_big
    assert len(checkpoint._ST_HEADER_CACHE) == 0
    assert checkpoint._ST_HEADER_CACHE_CUR_BYTES == 0

    # st_ino == 0 never cached
    real_stat = os.stat
    real_fstat = os.fstat
    with (
        mock.patch.object(os, "stat", side_effect=lambda p: _fake_stat(real_stat(p), st_ino=0)),
        mock.patch.object(os, "fstat", side_effect=lambda fd: _fake_stat(real_fstat(fd), st_ino=0)),
    ):
        _ = checkpoint.sniff_safetensors_header(valid)
    assert len(checkpoint._ST_HEADER_CACHE) == 0

    # TOCTOU fst_pre != fst_post never cached
    # open_safetensors_header_with_slices calls os.fstat 3x: _open_regular_safetensors, fst_pre, fst_post
    st_v = real_stat(valid)
    fstat_seq = iter([st_v, st_v, _fake_stat(st_v, st_mtime_ns=st_v.st_mtime_ns + 1)])
    with mock.patch.object(os, "fstat", side_effect=lambda _fd: next(fstat_seq)):
        _ = checkpoint.sniff_safetensors_header(valid)
    assert len(checkpoint._ST_HEADER_CACHE) == 0

    # 8-thread concurrent reads stay consistent
    with ThreadPoolExecutor(max_workers=8) as pool:
        outs = list(pool.map(lambda _: checkpoint.sniff_safetensors_header(valid), range(24)))
    assert all(o["__metadata__"] == {"k": "v"} for o in outs)


def test_p1_lora_and_h3_upscaler_cache_and_error_regexes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_loads = json.loads
    parse_calls = 0

    def _spy_loads(*args: Any, **kwargs: Any) -> Any:
        nonlocal parse_calls
        parse_calls += 1
        return real_loads(*args, **kwargs)

    # 1. LoRA cache hit (header + read_blob=True) and exact error regexes
    blob = b"\xaa\xbb\xcc\xdd"
    valid_lora = _write_safetensors(
        tmp_path / "ok_lora.safetensors",
        {
            "__metadata__": {"rank": "4"},
            "w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
        },
        payload=blob,
    )
    monkeypatch.setattr(lora.json, "loads", _spy_loads)
    monkeypatch.setattr(h3_upscaler.json, "loads", _spy_loads)
    monkeypatch.setattr(checkpoint.json, "loads", _spy_loads)

    parse_calls = 0
    h1 = lora._read_safetensors_header(str(valid_lora))
    h2, got_blob = lora._read_safetensors(str(valid_lora))
    assert parse_calls == 1
    assert h1 == h2
    assert got_blob == blob

    tiny = tmp_path / "tiny.safetensors"
    tiny.write_bytes(b"1234")
    with pytest.raises(ValueError, match="too small"):
        lora._read_safetensors_header(str(tiny))

    oversized_lora = tmp_path / "oversized_lora.safetensors"
    oversized_lora.write_bytes(struct.pack("<Q", lora._MAX_HEADER_BYTES + 1) + b"{}")
    with pytest.raises(ValueError, match="Implausible safetensors header size"):
        lora._read_safetensors_header(str(oversized_lora))

    exceeds_lora = tmp_path / "exceeds_lora.safetensors"
    exceeds_lora.write_bytes(struct.pack("<Q", 512) + b'{"a":1}')
    with pytest.raises(ValueError, match="exceeds file size"):
        lora._read_safetensors_header(str(exceeds_lora))

    # 2. H3 upscaler cache hit and exact error regexes
    valid_up = _write_safetensors(
        tmp_path / "ok_up.safetensors",
        {"resizer.conv_in.weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}},
        payload=b"\x00" * 4,
    )
    parse_calls = 0
    m1 = h3_upscaler._read_safetensors_header(str(valid_up))
    m2 = h3_upscaler._read_safetensors_header(str(valid_up))
    assert parse_calls == 1
    assert m1 == m2 == {"resizer.conv_in.weight": ("F32", (1,))}

    if hasattr(os, "mkfifo"):
        fifo = tmp_path / "evil_up.safetensors"
        os.mkfifo(fifo)
        with pytest.raises(ValueError, match="not a regular file"):
            h3_upscaler._read_safetensors_header(str(fifo))

    trunc = tmp_path / "trunc_up.safetensors"
    trunc.write_bytes(b"\x01\x02")
    with pytest.raises(ValueError, match="truncated safetensors header"):
        h3_upscaler._read_safetensors_header(str(trunc))

    bad_size = tmp_path / "big_up.safetensors"
    bad_size.write_bytes(struct.pack("<Q", 65 * 1024 * 1024) + b"{}")
    with pytest.raises(ValueError, match="invalid safetensors header size"):
        h3_upscaler._read_safetensors_header(str(bad_size))

    corrupt_up = _write_safetensors(tmp_path / "corrupt_up.safetensors", None, raw_header_bytes=b"{bad")
    with pytest.raises(ValueError, match="corrupt safetensors JSON header"):
        h3_upscaler._read_safetensors_header(str(corrupt_up))

    # Cross-pollution check: I32 cached by checkpoint must still be rejected by h3_upscaler
    i32_up = _write_safetensors(
        tmp_path / "i32_up.safetensors",
        {"resizer.conv_in.weight": {"dtype": "I32", "shape": [1], "data_offsets": [0, 4]}},
        payload=b"\x00" * 4,
    )
    _ = checkpoint.sniff_safetensors_header(i32_up)
    with pytest.raises(ValueError, match="unsupported tensor dtype"):
        h3_upscaler._read_safetensors_header(str(i32_up))

    # 3. Strict JSON parity: NaN / Infinity / -Infinity never enter checkpoint._ST_HEADER_CACHE
    for idx, bad_json in enumerate((b'{"a": NaN}', b'{"a": Infinity}', b'{"a": -Infinity}')):
        bad_file = _write_safetensors(tmp_path / f"bad_const_{idx}.safetensors", None, raw_header_bytes=bad_json)
        with pytest.raises(ValueError, match="Non-standard JSON constant"):
            lora._read_safetensors_header(str(bad_file))
        with pytest.raises(ValueError, match="corrupt safetensors JSON header"):
            h3_upscaler._read_safetensors_header(str(bad_file))
        bad_key = (installer._canon_cache_path(bad_file), *installer._stat4(os.stat(bad_file)))
        assert bad_key not in checkpoint._ST_HEADER_CACHE
        with pytest.raises(ValueError, match="Non-standard JSON constant"):
            checkpoint.sniff_safetensors_header(bad_file)


def test_mut_p1_checkpoint_security_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M-S2: bypassing lstat symlink guard or offsets_validated upgrade breaks security tests."""
    valid = _write_safetensors(
        tmp_path / "m_sec.safetensors",
        {"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}},
        payload=b"\x00" * 4,
    )
    _ = checkpoint.sniff_safetensors_header(valid)
    sym = tmp_path / "m_link.safetensors"
    sym.symlink_to(valid)

    # Mutate 1: skip follow_symlinks=False lstat check -> live symlink slips through via cache
    orig_stat_key = checkpoint._stat_key_for_read
    monkeypatch.setattr(checkpoint, "_stat_key_for_read", lambda p, *, follow_symlinks: orig_stat_key(p, follow_symlinks=True))
    sym_rejected = False
    try:
        checkpoint.sniff_safetensors_header(sym, follow_symlinks=False)
    except ValueError as exc:
        sym_rejected = "must not be a symlink" in str(exc)
    with pytest.raises(AssertionError):
        assert sym_rejected

    # Mutate 2: no-op _validate_safetensors_offsets -> overlapping offsets not rejected on upgrade
    monkeypatch.setattr(checkpoint, "_stat_key_for_read", orig_stat_key)
    bad_off = _write_safetensors(
        tmp_path / "m_overlap.safetensors",
        {
            "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
            "b": {"dtype": "F32", "shape": [1], "data_offsets": [4, 8]},
        },
        payload=b"\x00" * 8,
    )
    _ = checkpoint.sniff_safetensors_header(bad_off, validate_offsets=False)
    monkeypatch.setattr(checkpoint, "_validate_safetensors_offsets", lambda *a, **kw: None)
    overlap_rejected = False
    try:
        checkpoint.sniff_safetensors_header(bad_off, validate_offsets=True)
    except ValueError as exc:
        overlap_rejected = "Overlapping" in str(exc)
    with pytest.raises(AssertionError):
        assert overlap_rejected


# ---------------------------------------------------------------------------
# S-07 / S-08 (M-S3): P1-4 bundle sync, config.json cache, auth dedup + ABA
# ---------------------------------------------------------------------------


def test_p1_sdk_bundle_config_and_auth_dedup_all_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. _BUNDLE_SYNCED_DIRS
    stale_ts = handle._BUNDLE_SYNC_CUTOFF_TS - 3600.0
    cache_dir = tmp_path / "bundle_cache"
    cache_dir.mkdir()
    stale_fp = cache_dir / f"km_{handle._BUNDLE_SYNC_IDS[0]}.env"
    stale_fp.write_bytes(b"old")
    os.utime(stale_fp, (stale_ts, stale_ts))

    real_refresh = handle._refresh_stale_cached_bundles
    refresh_calls = 0

    def _spy_refresh(d: str) -> int:
        nonlocal refresh_calls
        refresh_calls += 1
        return real_refresh(d)

    monkeypatch.setattr(handle, "_refresh_stale_cached_bundles", _spy_refresh)
    assert handle._refresh_stale_cached_bundles_cached(str(cache_dir)) == 1
    assert refresh_calls == 1
    assert not stale_fp.exists()

    # 2nd call hits cache (0 os.open and 0 underlying refresh calls)
    with mock.patch.object(os, "open", side_effect=AssertionError("should not open dir on hit")):
        assert handle._refresh_stale_cached_bundles_cached(str(cache_dir)) == 0
    assert refresh_calls == 1

    # Same-tick unlink(marker) with restored dir mtime MUST still invalidate & rebuild marker!
    dir_st = os.lstat(cache_dir)
    marker = cache_dir / handle._BUNDLE_SYNC_MARKER
    os.unlink(marker)
    os.utime(cache_dir, ns=(dir_st.st_atime_ns, dir_st.st_mtime_ns))
    handle._refresh_stale_cached_bundles_cached(str(cache_dir))
    assert refresh_calls == 2
    assert marker.is_file()

    # Windows reparse point, st_ino == 0, had_unlink_error, offline env never cache
    handle.clear_bundle_sync_cache()
    reparse_dir = tmp_path / "reparse_cache"
    reparse_dir.mkdir()
    real_lstat = os.lstat
    with mock.patch.object(
        os,
        "lstat",
        side_effect=lambda p, *a, **kw: _fake_stat(real_lstat(p, *a, **kw), st_file_attributes=0x0400),
    ):
        handle._refresh_stale_cached_bundles_cached(str(reparse_dir))
    assert len(handle._BUNDLE_SYNCED_DIRS) == 0

    zero_dir = tmp_path / "zero_ino_cache"
    zero_dir.mkdir()
    with mock.patch.object(
        os,
        "lstat",
        side_effect=lambda p, *a, **kw: _fake_stat(real_lstat(p, *a, **kw), st_ino=0),
    ):
        handle._refresh_stale_cached_bundles_cached(str(zero_dir))
    assert len(handle._BUNDLE_SYNCED_DIRS) == 0

    err_dir = tmp_path / "err_cache"
    err_dir.mkdir()
    err_fp = err_dir / f"km_{handle._BUNDLE_SYNC_IDS[0]}.env"
    err_fp.write_bytes(b"locked")
    os.utime(err_fp, (stale_ts, stale_ts))
    with mock.patch.object(os, "unlink", side_effect=OSError(errno.EACCES, "denied")):
        handle._refresh_stale_cached_bundles_cached(str(err_dir))
    assert len(handle._BUNDLE_SYNCED_DIRS) == 0

    with monkeypatch.context() as mc:
        mc.setenv("QF_ENGINE_OFFLINE_MANIFEST", "1")
        off_dir = tmp_path / "off_cache"
        off_dir.mkdir()
        assert handle._refresh_stale_cached_bundles_cached(str(off_dir)) == 0
    assert len(handle._BUNDLE_SYNCED_DIRS) == 0

    # custom config_json["cache_dir"] refreshed
    custom_dir = tmp_path / "custom_cfg_cache"
    custom_dir.mkdir()
    custom_stale = custom_dir / f"km_{handle._BUNDLE_SYNC_IDS[1]}.env"
    custom_stale.write_bytes(b"stale")
    os.utime(custom_stale, (stale_ts, stale_ts))
    handle._refresh_cache_dir_best_effort(config_json={"cache_dir": str(custom_dir)})
    assert not custom_stale.exists()

    # 2. config._read_config_json cache, isolation, invalidation, st_ino==0, TOCTOU
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps({"api_key": "qf_" + "1" * 64, "nested": {"x": 1}}), encoding="utf-8")
    real_cfg_loads = json.loads
    cfg_parses = 0

    def _spy_cfg_loads(*a: Any, **kw: Any) -> Any:
        nonlocal cfg_parses
        cfg_parses += 1
        return real_cfg_loads(*a, **kw)

    monkeypatch.setattr(config.json, "loads", _spy_cfg_loads)
    c1 = config._read_config_json(str(cfg_path))
    c1["nested"]["x"] = 999
    c2 = config._read_config_json(str(cfg_path))
    assert cfg_parses == 1
    assert c2["nested"]["x"] == 1

    os.chmod(cfg_path, 0o600)
    _ = config._read_config_json(str(cfg_path))
    assert cfg_parses == 1

    cfg_repl = tmp_path / "config.tmp"
    cfg_repl.write_text(json.dumps({"api_key": "qf_" + "2" * 64}), encoding="utf-8")
    os.replace(cfg_repl, cfg_path)
    c3 = config._read_config_json(str(cfg_path))
    assert cfg_parses == 2
    assert c3["api_key"] == "qf_" + "2" * 64

    config.clear_config_json_cache()
    real_stat = os.stat
    with mock.patch.object(os, "stat", side_effect=lambda p: _fake_stat(real_stat(p), st_ino=0)):
        _ = config._read_config_json(str(cfg_path))
    assert len(config._CONFIG_JSON_CACHE) == 0

    bad_cfg = tmp_path / "bad_config.json"
    bad_cfg.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        config._read_config_json(str(bad_cfg))
    assert len(config._CONFIG_JSON_CACHE) == 0
    assert config._read_config_json(str(tmp_path / "missing_cfg.json")) == {}

    # > 1 MiB config.json returns parsed dict without entering _CONFIG_JSON_CACHE
    config.clear_config_json_cache()
    big_cfg = tmp_path / "big_config.json"
    big_pad = "z" * (config._MAX_CONFIG_JSON_CACHE_BYTES + 128)
    big_cfg.write_text(json.dumps({"pad": big_pad}), encoding="utf-8")
    big_parsed = config._read_config_json(str(big_cfg))
    assert len(big_parsed["pad"]) == len(big_pad)
    assert len(config._CONFIG_JSON_CACHE) == 0

    # 3. configure_native_auth: CDLL dedup, None normalization, zero plaintext, non-CDLL, struct_size, QF_ERR_AUTH, ABA, weakref GC
    calls: list[dict[str, Any]] = []
    auth_rc = capi.QF_OK

    def _record_auth(cfg_ptr: Any) -> int:
        c = cfg_ptr._obj
        calls.append(
            {
                "url": c.server_url,
                "key": c.api_key,
                "cache": c.cache_dir,
                "dev": c.device_id,
                "promo": c.plugin_promo_code,
                "size": c.struct_size,
            }
        )
        return auth_rc

    FakeCDLL = _make_fake_cdll_class(_record_auth)
    lib = FakeCDLL()
    monkeypatch.setattr(handle, "resolve_effective_engine_version", lambda _l: (0, 0, 29))

    secret_key = "qf_super_secret_" + "a" * 40
    assert handle.configure_native_auth(lib, server_url="https://example.com", api_key=secret_key, cache_dir=str(cache_dir)) is True
    assert handle.configure_native_auth(lib, server_url="https://example.com", api_key=secret_key, cache_dir=str(cache_dir)) is True
    assert len(calls) == 1
    assert len(handle._AUTH_SYNC_INFLIGHT) == 0
    assert secret_key not in repr(handle._AUTH_SYNC_CACHE)

    # None normalization never crashes
    assert handle.configure_native_auth(lib, server_url=None, api_key=None, cache_dir=None, plugin_promo_code=None) is True  # type: ignore[arg-type]
    assert len(calls) == 2

    # struct_size change (v1 40B <-> v2 48B) invalidates
    monkeypatch.setattr(handle, "resolve_effective_engine_version", lambda _l: (0, 0, 28))
    assert handle.configure_native_auth(lib, server_url=None, api_key=None, cache_dir=None, plugin_promo_code=None) is True  # type: ignore[arg-type]
    assert len(calls) == 3
    monkeypatch.setattr(handle, "resolve_effective_engine_version", lambda _l: (0, 0, 29))

    # QF_ERR_AUTH never cached
    auth_rc = capi.QF_ERR_AUTH
    with pytest.raises(errors.AuthError):
        handle.configure_native_auth(lib, server_url="https://bad.example", api_key="k_bad", cache_dir=str(cache_dir))
    assert id(lib) not in handle._AUTH_SYNC_CACHE
    assert len(handle._AUTH_SYNC_INFLIGHT) == 0
    auth_rc = capi.QF_OK
    handle.configure_native_auth(lib, server_url="https://bad.example", api_key="k_bad", cache_dir=str(cache_dir))
    assert len(calls) == 5

    # Non-CDLL stub never skips
    ns_calls = 0

    def _ns_auth(_ptr: Any) -> int:
        nonlocal ns_calls
        ns_calls += 1
        return capi.QF_OK

    ns_lib = types.SimpleNamespace(qf_auth_configure=_ns_auth, qf_last_error=lambda: b"")
    handle.configure_native_auth(ns_lib, server_url="https://s", api_key="k", cache_dir=str(cache_dir))
    handle.configure_native_auth(ns_lib, server_url="https://s", api_key="k", cache_dir=str(cache_dir))
    assert ns_calls == 2

    # ABA overlapping concurrent T1(A) & T2(B): BOTH completion orders MUST evict cache!
    for finish_t1_first in (False, True):
        handle.clear_auth_sync_cache()
        t1_entered = threading.Event()
        t2_entered = threading.Event()
        t1_release = threading.Event()
        t2_release = threading.Event()
        aba_calls: list[bytes | None] = []

        def _aba_auth(
            cfg_ptr: Any,
            aba_calls: list[bytes | None] = aba_calls,
            t1_entered: threading.Event = t1_entered,
            t1_release: threading.Event = t1_release,
            t2_entered: threading.Event = t2_entered,
            t2_release: threading.Event = t2_release,
        ) -> int:
            k = cfg_ptr._obj.api_key
            aba_calls.append(k)
            if k == b"key_A":
                t1_entered.set()
                assert t1_release.wait(timeout=5.0)
            elif k == b"key_B":
                t2_entered.set()
                assert t2_release.wait(timeout=5.0)
            return capi.QF_OK

        aba_lib = _make_fake_cdll_class(_aba_auth)()
        t1 = threading.Thread(
            target=lambda aba_lib=aba_lib: handle.configure_native_auth(aba_lib, server_url="https://aba", api_key="key_A", cache_dir=str(cache_dir))
        )
        t2 = threading.Thread(
            target=lambda aba_lib=aba_lib: handle.configure_native_auth(aba_lib, server_url="https://aba", api_key="key_B", cache_dir=str(cache_dir))
        )
        t1.start()
        assert t1_entered.wait(timeout=5.0)
        t2.start()
        assert t2_entered.wait(timeout=5.0)
        if finish_t1_first:
            t1_release.set()
            t1.join(timeout=5.0)
            t2_release.set()
            t2.join(timeout=5.0)
        else:
            t2_release.set()
            t2.join(timeout=5.0)
            t1_release.set()
            t1.join(timeout=5.0)
        assert id(aba_lib) not in handle._AUTH_SYNC_CACHE
        assert len(handle._AUTH_SYNC_INFLIGHT) == 0
        aba_calls.clear()
        t1_release.set()
        t2_release.set()
        handle.configure_native_auth(aba_lib, server_url="https://aba", api_key="key_B", cache_dir=str(cache_dir))
        assert aba_calls == [b"key_B"]
        handle.configure_native_auth(aba_lib, server_url="https://aba", api_key="key_A", cache_dir=str(cache_dir))
        assert aba_calls == [b"key_B", b"key_A"]

    # T1 raises exception or returns QF_ERR_AUTH while overlapping T2 returning QF_OK -> MUST evict cache!
    for t1_mode in ("exc", "err_auth"):
        handle.clear_auth_sync_cache()
        t1_in = threading.Event()
        t2_in = threading.Event()
        t1_go = threading.Event()
        t2_go = threading.Event()
        t1_errs: list[BaseException] = []
        ov_calls: list[bytes | None] = []

        def _ov_auth(
            cfg_ptr: Any,
            mode: str = t1_mode,
            ov_calls: list[bytes | None] = ov_calls,
            t1_in: threading.Event = t1_in,
            t1_go: threading.Event = t1_go,
            t2_in: threading.Event = t2_in,
            t2_go: threading.Event = t2_go,
        ) -> int:
            k = cfg_ptr._obj.api_key
            ov_calls.append(k)
            if k == b"fail_A":
                t1_in.set()
                assert t1_go.wait(timeout=5.0)
                if mode == "exc":
                    raise RuntimeError("boom_in_ffi")
                return capi.QF_ERR_AUTH
            if k == b"ok_B":
                t2_in.set()
                assert t2_go.wait(timeout=5.0)
            return capi.QF_OK

        ov_lib = _make_fake_cdll_class(_ov_auth)()

        def _run_fail_t1(ov_lib: Any = ov_lib, t1_errs: list[BaseException] = t1_errs) -> None:
            try:
                handle.configure_native_auth(ov_lib, server_url="https://ov", api_key="fail_A", cache_dir=str(cache_dir))
            except BaseException as exc:  # noqa: BLE001
                t1_errs.append(exc)

        t1 = threading.Thread(target=_run_fail_t1)
        t2 = threading.Thread(
            target=lambda ov_lib=ov_lib: handle.configure_native_auth(ov_lib, server_url="https://ov", api_key="ok_B", cache_dir=str(cache_dir))
        )
        t1.start()
        assert t1_in.wait(timeout=5.0)
        t2.start()
        assert t2_in.wait(timeout=5.0)
        t1_go.set()
        t1.join(timeout=5.0)
        t2_go.set()
        t2.join(timeout=5.0)
        assert len(t1_errs) == 1
        assert id(ov_lib) not in handle._AUTH_SYNC_CACHE
        assert len(handle._AUTH_SYNC_INFLIGHT) == 0
        ov_calls.clear()
        handle.configure_native_auth(ov_lib, server_url="https://ov", api_key="ok_B", cache_dir=str(cache_dir))
        assert ov_calls == [b"ok_B"]

    # cross-clear_auth_sync_cache interleaving:
    # T1 enters -> clear_auth_sync_cache(lib) -> T2 enters -> T1 exits -> T3 enters/exits while T2 in FFI -> T2 exits
    handle.clear_auth_sync_cache()
    cc_t1_in = threading.Event()
    cc_t2_in = threading.Event()
    cc_t1_go = threading.Event()
    cc_t2_go = threading.Event()
    cc_calls: list[bytes | None] = []

    def _cc_auth(cfg_ptr: Any) -> int:
        k = cfg_ptr._obj.api_key
        cc_calls.append(k)
        if k == b"cc_1":
            cc_t1_in.set()
            assert cc_t1_go.wait(timeout=5.0)
        elif k == b"cc_2":
            cc_t2_in.set()
            assert cc_t2_go.wait(timeout=5.0)
        return capi.QF_OK

    cc_lib = _make_fake_cdll_class(_cc_auth)()
    t1 = threading.Thread(
        target=lambda: handle.configure_native_auth(cc_lib, server_url="https://cc", api_key="cc_1", cache_dir=str(cache_dir))
    )
    t2 = threading.Thread(
        target=lambda: handle.configure_native_auth(cc_lib, server_url="https://cc", api_key="cc_2", cache_dir=str(cache_dir))
    )
    t1.start()
    assert cc_t1_in.wait(timeout=5.0)
    handle.clear_auth_sync_cache(cc_lib)
    t2.start()
    assert cc_t2_in.wait(timeout=5.0)
    cc_t1_go.set()
    t1.join(timeout=5.0)
    handle.configure_native_auth(cc_lib, server_url="https://cc", api_key="cc_3", cache_dir=str(cache_dir))
    cc_t2_go.set()
    t2.join(timeout=5.0)
    assert id(cc_lib) not in handle._AUTH_SYNC_CACHE
    assert len(handle._AUTH_SYNC_INFLIGHT) == 0
    cc_calls.clear()
    handle.configure_native_auth(cc_lib, server_url="https://cc", api_key="cc_2", cache_dir=str(cache_dir))
    assert cc_calls == [b"cc_2"]

    # weakref GC sweeps dead entries from BOTH _AUTH_SYNC_CACHE and _AUTH_SYNC_INFLIGHT
    handle.clear_auth_sync_cache()
    ephemeral = FakeCDLL()
    handle.configure_native_auth(ephemeral, server_url="https://gc", api_key="gc_k", cache_dir=str(cache_dir))
    eph_id = id(ephemeral)
    import weakref
    handle._AUTH_SYNC_INFLIGHT[eph_id] = [weakref.ref(ephemeral), 999, {999}, False]
    del ephemeral
    gc.collect()
    handle.configure_native_auth(lib, server_url="https://other", api_key="o", cache_dir=str(cache_dir))
    assert eph_id not in handle._AUTH_SYNC_CACHE
    assert eph_id not in handle._AUTH_SYNC_INFLIGHT


def test_mut_p1_sdk_bundle_and_auth_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M-S3: dropping reparse check or ABA inflight tracking breaks S-07 guarantees."""
    # Mutate 1: disable _is_reparse_point -> reparse dir wrongly enters _BUNDLE_SYNCED_DIRS
    rp_dir = tmp_path / "m_reparse"
    rp_dir.mkdir()
    real_lstat = os.lstat
    monkeypatch.setattr(handle, "_is_reparse_point", lambda _st: False)
    with mock.patch.object(
        os,
        "lstat",
        side_effect=lambda p, *a, **kw: _fake_stat(real_lstat(p, *a, **kw), st_file_attributes=0x0400),
    ):
        handle._refresh_stale_cached_bundles_cached(str(rp_dir))
    with pytest.raises(AssertionError):
        assert len(handle._BUNDLE_SYNCED_DIRS) == 0

    # Mutate 2: remove _BUNDLE_SYNCED_DIRS marker lstat re-check -> same-tick unlink goes undetected
    import inspect

    handle.clear_bundle_sync_cache()
    monkeypatch.setattr(handle, "_is_reparse_point", installer._is_reparse_point)
    mk_dir = tmp_path / "m_marker_unlink"
    mk_dir.mkdir()
    src = inspect.getsource(handle._refresh_stale_cached_bundles_cached)
    needle = "mk_st = os.lstat(marker_path)\n                if stat.S_ISREG(mk_st.st_mode) and not _is_reparse_point(mk_st):\n"
    assert needle in src
    mut_src = src.replace(needle, "if True:\n", 1)
    mut_ns = dict(vars(handle))
    exec(mut_src, mut_ns)
    mut_refresh = mut_ns["_refresh_stale_cached_bundles_cached"]
    mut_refresh(str(mk_dir))
    mk_file = mk_dir / handle._BUNDLE_SYNC_MARKER
    assert mk_file.is_file()
    dir_st = os.lstat(mk_dir)
    os.unlink(mk_file)
    os.utime(mk_dir, ns=(dir_st.st_atime_ns, dir_st.st_mtime_ns))
    mut_refresh(str(mk_dir))
    with pytest.raises(AssertionError):
        assert mk_file.is_file()

    # Mutate 3: drop overlapped flag on finish_t1_first=True -> T2 wrongly commits B into _AUTH_SYNC_CACHE
    handle.clear_auth_sync_cache()
    monkeypatch.setattr(handle, "resolve_effective_engine_version", lambda _l: (0, 0, 29))
    t1_in = threading.Event()
    t2_in = threading.Event()
    t1_go = threading.Event()
    t2_go = threading.Event()

    def _aba_fn(cfg_ptr: Any) -> int:
        if cfg_ptr._obj.api_key == b"A":
            t1_in.set()
            t1_go.wait(timeout=5.0)
        elif cfg_ptr._obj.api_key == b"B":
            t2_in.set()
            t2_go.wait(timeout=5.0)
        return capi.QF_OK

    lib = _make_fake_cdll_class(_aba_fn)()

    class _DropOverlappedList(list):  # type: ignore[type-arg]
        def __setitem__(self, idx: Any, val: Any) -> None:
            if idx == 3:
                return
            super().__setitem__(idx, val)

    class _DropOverlappedInflight(dict):  # type: ignore[type-arg]
        def __setitem__(self, k: Any, v: Any) -> None:
            super().__setitem__(k, _DropOverlappedList(v))

    monkeypatch.setattr(handle, "_AUTH_SYNC_INFLIGHT", _DropOverlappedInflight())
    t1 = threading.Thread(
        target=lambda: handle.configure_native_auth(lib, server_url="https://m", api_key="A", cache_dir=str(rp_dir))
    )
    t2 = threading.Thread(
        target=lambda: handle.configure_native_auth(lib, server_url="https://m", api_key="B", cache_dir=str(rp_dir))
    )
    t1.start()
    assert t1_in.wait(timeout=5.0)
    t2.start()
    assert t2_in.wait(timeout=5.0)
    t1_go.set()
    t1.join(timeout=5.0)
    t2_go.set()
    t2.join(timeout=5.0)
    with pytest.raises(AssertionError):
        assert id(lib) not in handle._AUTH_SYNC_CACHE


# ---------------------------------------------------------------------------
# S-09 / S-10 / S-11 (M-S4): P1-5 lazy imports & preset cache
# ---------------------------------------------------------------------------


def _run_clean_py(code: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["CUDA_VISIBLE_DEVICES"] = ""
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
        check=False,
    )


def test_p1_lazy_imports_clean_subprocess_and_common_excluded() -> None:
    cases = [
        (
            "import quantfunc, sys; "
            "assert not [m for m in sys.modules if m.startswith('quantfunc.models.')]; "
            "assert not [m for m in sys.modules if m.startswith('quantfunc.pipelines.')]"
        ),
        (
            "from quantfunc.models import QuantFuncKrea2Transformer2DModel; import sys; "
            "loaded = {m for m in sys.modules if m.startswith('quantfunc.models.')}; "
            "assert 'quantfunc.models.krea2' in loaded; "
            "assert 'quantfunc.models.flux2' not in loaded and 'quantfunc.models.wan' not in loaded; "
            "assert not [m for m in sys.modules if m.startswith('quantfunc.pipelines.')]"
        ),
        (
            "from quantfunc.pipelines import load_krea2_pipeline; import sys; "
            "loaded = {m for m in sys.modules if m.startswith('quantfunc.pipelines.')}; "
            "assert 'quantfunc.pipelines.krea2' in loaded; "
            "assert 'quantfunc.pipelines.flux2' not in loaded and 'quantfunc.pipelines.wan' not in loaded"
        ),
        (
            "from quantfunc.models.auto import _ensure_builtin_models_registered; import sys; "
            "_ensure_builtin_models_registered('krea2'); "
            "loaded = {m for m in sys.modules if m.startswith('quantfunc.models.')}; "
            "assert 'quantfunc.models.krea2' in loaded; "
            "assert 'quantfunc.models.flux3' not in loaded and 'quantfunc.models.ltx25' not in loaded"
        ),
        (
            "import quantfunc.models.krea2, sys; "
            "assert 'quantfunc.models.flux2' not in sys.modules and 'quantfunc.models.zimage' not in sys.modules"
        ),
        (
            "import quantfunc.pipelines as qp; "
            "assert not hasattr(qp, '_common'); "
            "assert '_common' not in qp.__all__; "
            "assert '_common' not in qp._LAZY_SUBMODULES"
        ),
    ]
    for script in cases:
        proc = _run_clean_py(script)
        assert proc.returncode == 0, f"Script failed:\n{script}\nstderr:\n{proc.stderr}"


def test_p1_lazy_exports_parity_auto_edges_and_preset_invalidation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import quantfunc.models as qm
    import quantfunc.pipelines as qp

    assert len(qm.__all__) == 52
    assert len(qm._LAZY_SUBMODULES) == 20
    assert len(qp.__all__) == 90
    assert len(qp._LAZY_SUBMODULES) == 20
    assert "_common" not in qp._LAZY_SUBMODULES

    # dir() and from ... import * parity
    m_dir = set(dir(qm))
    assert set(qm.__all__).issubset(m_dir)
    assert qm._LAZY_SUBMODULES.issubset(m_dir)
    p_dir = set(dir(qp))
    assert set(qp.__all__).issubset(p_dir)
    assert qp._LAZY_SUBMODULES.issubset(p_dir)

    m_ns: dict[str, Any] = {}
    exec("from quantfunc.models import *", m_ns)
    assert set(qm.__all__).issubset(m_ns.keys())
    p_ns: dict[str, Any] = {}
    exec("from quantfunc.pipelines import *", p_ns)
    assert set(qp.__all__).issubset(p_ns.keys())

    # Submodule attribute access
    assert qm.krea2.__name__ == "quantfunc.models.krea2"
    assert qp.krea2.__name__ == "quantfunc.pipelines.krea2"

    # arch="" falls through to detect; arch="KREA2" case-normalizes; arch="unknown" raises KeyError
    flux2_ckpt = _build_flux2_ckpt(tmp_path / "flux2_auto.safetensors")
    lib = _make_fake_engine_lib()
    for empty_arch in ("", "   "):
        inst = models_auto.AutoQuantFuncTransformer.from_single_file(
            flux2_ckpt,
            arch=empty_arch,
            config={"in_channels": 32, "context_in_dim": 128},
            lib=lib,
        )
        try:
            assert inst.model_arch == "flux2"
        finally:
            inst.close()

    with pytest.raises(KeyError):
        models_auto.AutoQuantFuncTransformer.from_single_file(
            flux2_ckpt,
            arch="nonexistent_arch_xyz",
            lib=lib,
        )

    # Clean subprocess: arch="KREA2" loads only krea2; pssr (no preset) falls back to full registration
    proc_krea = _run_clean_py(
        "from quantfunc.models.auto import _ensure_builtin_models_registered; "
        "import sys; _ensure_builtin_models_registered('KREA2'); "
        "assert 'quantfunc.models.krea2' in sys.modules; "
        "assert 'quantfunc.models.wan' not in sys.modules"
    )
    assert proc_krea.returncode == 0, proc_krea.stderr

    proc_pssr = _run_clean_py(
        "import sys\n"
        "from unittest import mock\n"
        "from quantfunc.models.auto import AutoQuantFuncTransformer\n"
        "import quantfunc.core.registry as reg\n"
        "assert 'quantfunc.models.pssr' not in sys.modules\n"
        "real_get = reg.get_model_class\n"
        "def _spy_get(arch):\n"
        "    cls = real_get(arch)\n"
        "    assert arch == 'pssr' and cls.__name__ == 'QuantFuncPSSRTransformer3DModel'\n"
        "    return type('_Stub', (), {'from_pretrained': classmethod(lambda _c, *a, **kw: 'OK')})\n"
        "with mock.patch('quantfunc.models.auto.get_model_class', side_effect=_spy_get):\n"
        "    assert AutoQuantFuncTransformer.from_pretrained('fake_pssr_model_v1.safetensors', config={'_class_name': 'PSSRTransformer3DModel'}) == 'OK'\n"
    )
    assert proc_pssr.returncode == 0, proc_pssr.stderr

    # registry._iter_bundled_presets cache + in-place invalidation + isolation + st_ino==0 skip
    presets_root = tmp_path / "presets"
    p_dir_a = presets_root / "alpha"
    (p_dir_a / "transformer").mkdir(parents=True)
    preset_file = p_dir_a / "preset.json"
    cfg_file = p_dir_a / "transformer" / "config.json"
    preset_file.write_text(
        json.dumps({"arch": "alpha", "display_name": "AlphaV1", "frame_grid": {"base_frames": 1, "frame_stride": 4, "base_latent_t": 1, "latent_t_stride": 1}}),
        encoding="utf-8",
    )
    cfg_file.write_text(json.dumps({"hidden_size": 64}), encoding="utf-8")

    monkeypatch.setattr(checkpoint, "bundled_presets_root", lambda: presets_root)
    real_from_mapping = checkpoint.PresetMetadata._from_mapping
    from_file_calls = 0

    def _spy_from_mapping(raw: Any, p: Any) -> Any:
        nonlocal from_file_calls
        from_file_calls += 1
        return real_from_mapping(raw, p)

    monkeypatch.setattr(
        checkpoint.PresetMetadata,
        "_from_mapping",
        classmethod(lambda _cls, raw, p: _spy_from_mapping(raw, p)),
    )
    res1 = registry._iter_bundled_presets()
    assert from_file_calls == 1
    assert res1[0][0].display_name == "AlphaV1"
    # Mutating returned frame_grid & cfg does not pollute cache
    assert res1[0][0].frame_grid is not None
    res1[0][0].frame_grid["base_frames"] = 999
    res1[0][1]["hidden_size"] = 999

    res2 = registry._iter_bundled_presets()
    assert from_file_calls == 1
    assert res2[0][0].frame_grid["base_frames"] == 1
    assert res2[0][1]["hidden_size"] == 64

    # In-place preset.json edit invalidates
    preset_file.write_text(json.dumps({"arch": "alpha", "display_name": "AlphaV2_Updated"}), encoding="utf-8")
    res3 = registry._iter_bundled_presets()
    assert from_file_calls == 2
    assert res3[0][0].display_name == "AlphaV2_Updated"

    # In-place transformer/config.json edit invalidates
    cfg_file.write_text(json.dumps({"hidden_size": 1280}), encoding="utf-8")
    res4 = registry._iter_bundled_presets()
    assert from_file_calls == 3
    assert res4[0][1]["hidden_size"] == 1280

    # st_ino == 0 bypasses cache
    registry.clear_bundled_presets_cache()
    real_stat = os.stat
    with mock.patch.object(os, "stat", side_effect=lambda p, *a, **kw: _fake_stat(real_stat(p, *a, **kw), st_ino=0)):
        _ = registry._iter_bundled_presets()
    assert registry._BUNDLED_PRESETS_CACHE_VAL is None

    # INV-3 TOCTOU: fst_pre != fst_post still returns valid parsed preset without caching
    registry.clear_bundled_presets_cache()
    real_fstat = os.fstat

    def _mut_fstat(fd: int) -> Any:
        st = real_fstat(fd)
        return _fake_stat(st, st_mtime_ns=st.st_mtime_ns + 1)

    with mock.patch.object(os, "fstat", side_effect=_mut_fstat):
        toctou_res = registry._iter_bundled_presets()
    assert toctou_res[0][0].display_name == "AlphaV2_Updated"
    assert registry._BUNDLED_PRESETS_CACHE_VAL is None


def test_mut_p1_auto_lazy_exports_and_preset_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M-S4: removing lazy export, fallback registration, or stat signature breaks S-10."""
    import quantfunc.models as qm

    # Mutate 1: remove item from _LAZY_EXPORTS -> getattr fails
    orig_exports = dict(qm._LAZY_EXPORTS)
    monkeypatch.delitem(qm._LAZY_EXPORTS, "QuantFuncKrea2Transformer2DModel")
    qm.__dict__.pop("QuantFuncKrea2Transformer2DModel", None)
    try:
        with pytest.raises(AttributeError):
            _ = qm.QuantFuncKrea2Transformer2DModel
    finally:
        qm._LAZY_EXPORTS.clear()
        qm._LAZY_EXPORTS.update(orig_exports)

    # Mutate 2: freeze registry._stat4 -> in-place preset edit serves stale value
    presets_root = tmp_path / "m_presets"
    pdir = presets_root / "beta"
    pdir.mkdir(parents=True)
    pf = pdir / "preset.json"
    pf.write_text(json.dumps({"arch": "beta", "display_name": "BetaV1"}), encoding="utf-8")
    monkeypatch.setattr(checkpoint, "bundled_presets_root", lambda: presets_root)
    monkeypatch.setattr(registry, "_stat4", lambda _st: (1, 1, 1, 1))
    assert registry._iter_bundled_presets()[0][0].display_name == "BetaV1"
    pf.write_text(json.dumps({"arch": "beta", "display_name": "BetaV2"}), encoding="utf-8")
    with pytest.raises(AssertionError):
        assert registry._iter_bundled_presets()[0][0].display_name == "BetaV2"

    # Mutate 3: disable fallback registration in clean subprocess -> pssr discovery fails
    proc = _run_clean_py(
        "from unittest import mock; "
        "from quantfunc.models import auto; "
        "with mock.patch.object(auto, '_ensure_builtin_models_registered', side_effect=lambda *a, **kw: None): "
        "  auto.AutoQuantFuncTransformer.from_pretrained('fake_pssr.safetensors', config={'_class_name': 'PSSRTransformer3DModel'})"
    )
    assert proc.returncode != 0


def test_probe_machine_gpu_uuid_create_no_window_and_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Windows nvidia-smi probe injects CREATE_NO_WINDOW; POSIX / missing flag omit it; mutations fail."""
    import inspect

    sample_out = "GPU-9F8E7D6C-5B4A-3210-FEDC-BA9876543210\n"
    win_flag = 0x08000000

    def _run_probe(
        probe_fn: Any,
        *,
        os_name: str,
        create_no_window: int | None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        captured: list[dict[str, Any]] = []

        def _fake_check_output(cmd: Any, **kw: Any) -> str:
            captured.append(dict(kw))
            return sample_out

        with monkeypatch.context() as mp:
            mp.setattr(loader, "_LIB", None)
            mp.setattr(loader, "_CACHED_DEVICE_ID", None)
            mp.setattr(loader, "resolve_so_path", lambda: None)
            mp.setattr(loader, "_find_nvidia_smi", lambda: "nvidia-smi")
            mp.setattr(loader.subprocess, "check_output", _fake_check_output)
            if create_no_window is None:
                mp.delattr(loader.subprocess, "CREATE_NO_WINDOW", raising=False)
            else:
                mp.setattr(loader.subprocess, "CREATE_NO_WINDOW", create_no_window, raising=False)
            mp.setattr(loader.os, "name", os_name)
            res = probe_fn(lib=None, allow_load=False)
        assert len(captured) == 1
        return res, captured[0]

    def _assert_nt_flag(probe_fn: Any) -> None:
        res_nt, kw_nt = _run_probe(probe_fn, os_name="nt", create_no_window=win_flag)
        assert res_nt["source"] == "nvidia_smi"
        assert res_nt["machine_gpu_uuid"] is not None
        assert kw_nt.get("creationflags") == win_flag

    def _assert_posix_omits(probe_fn: Any) -> None:
        res_px, kw_px = _run_probe(probe_fn, os_name="posix", create_no_window=win_flag)
        assert res_px["source"] == "nvidia_smi"
        assert res_px["machine_gpu_uuid"] is not None
        assert "creationflags" not in kw_px

    # Positive: Windows injects CREATE_NO_WINDOW = 0x08000000
    _assert_nt_flag(loader.probe_machine_gpu_uuid)

    # Negative: POSIX omits creationflags even if CREATE_NO_WINDOW attribute exists
    _assert_posix_omits(loader.probe_machine_gpu_uuid)

    # Negative: Windows without subprocess.CREATE_NO_WINDOW omits creationflags (matches qf_engine.py)
    res_noattr, kw_noattr = _run_probe(loader.probe_machine_gpu_uuid, os_name="nt", create_no_window=None)
    assert res_noattr["source"] == "nvidia_smi"
    assert "creationflags" not in kw_noattr

    # Mutation arms
    src = inspect.getsource(loader.probe_machine_gpu_uuid)
    inject_line = 'popen_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW'
    guard_line = 'if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW"):'
    assert inject_line in src
    assert guard_line in src

    def _compile_mut(mut_src: str) -> Any:
        mut_ns = dict(vars(loader))
        exec(mut_src, mut_ns)
        return mut_ns["probe_machine_gpu_uuid"]

    # Mutate 1: drop creationflags injection -> NT assertion fails
    mut_drop = _compile_mut(src.replace(inject_line, "pass", 1))
    with pytest.raises(AssertionError):
        _assert_nt_flag(mut_drop)

    # Mutate 2: pass creationflags=0 -> NT assertion fails
    mut_zero = _compile_mut(src.replace(inject_line, 'popen_kwargs["creationflags"] = 0', 1))
    with pytest.raises(AssertionError):
        _assert_nt_flag(mut_zero)

    # Mutate 3: drop os.name == "nt" guard -> POSIX assertion fails
    mut_no_guard = _compile_mut(src.replace(guard_line, 'if hasattr(subprocess, "CREATE_NO_WINDOW"):', 1))
    with pytest.raises(AssertionError):
        _assert_posix_omits(mut_no_guard)


def test_windll_subclass_and_auth_sync_clear_cache_boundaries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """WinDLL(CDLL) compat, weakref GC, non-CDLL stub, and clear_auth_sync_cache taint/evict boundaries.

    Note: Quantfunc-Python-SDK has no ``auth_sync_external_bypass`` helper because all
    ``qf_auth_configure`` calls route through ``handle.configure_native_auth``; the
    equivalent cache-invalidation and inflight-taint API is ``handle.clear_auth_sync_cache``.
    """
    import inspect
    import weakref

    assert not hasattr(handle, "auth_sync_external_bypass")

    cache_dir = tmp_path / "windll_auth_cache"
    cache_dir.mkdir()
    monkeypatch.setattr(handle, "resolve_effective_engine_version", lambda _l: (0, 0, 29))

    def _make_fake_windll_class(fn_impl: Any) -> type[ctypes.CDLL]:
        # Mirrors Windows stdlib ctypes.WinDLL(ctypes.CDLL) inheritance on POSIX test hosts.
        class _FakeWinDLL(ctypes.CDLL):
            def __init__(self) -> None:  # noqa: D401 - skip LoadLibrary in unit test
                self._name = "fake_quantfunc.dll"
                self._handle = 0x5678
                self.qf_auth_configure = fn_impl
                self.qf_last_error = lambda: b""
                self.qf_version = lambda: b"0.0.29"

        return _FakeWinDLL

    calls: list[bytes | None] = []
    FakeWinDLL = _make_fake_windll_class(lambda cfg_ptr: (calls.append(cfg_ptr._obj.api_key), capi.QF_OK)[1])
    assert issubclass(FakeWinDLL, ctypes.CDLL)
    win_lib = FakeWinDLL()
    other_win_lib = FakeWinDLL()
    assert isinstance(win_lib, ctypes.CDLL)
    assert weakref.ref(win_lib)() is win_lib

    # Positive: WinDLL subclass participates in auth dedup without leaking plaintext key
    secret = "qf_windll_secret_" + "b" * 32
    assert handle.configure_native_auth(win_lib, server_url="https://w", api_key=secret, cache_dir=str(cache_dir)) is True
    assert handle.configure_native_auth(win_lib, server_url="https://w", api_key=secret, cache_dir=str(cache_dir)) is True
    assert handle.configure_native_auth(other_win_lib, server_url="https://w", api_key="other_k", cache_dir=str(cache_dir)) is True
    assert calls == [secret.encode("utf-8"), b"other_k"]
    assert id(win_lib) in handle._AUTH_SYNC_CACHE
    assert id(other_win_lib) in handle._AUTH_SYNC_CACHE
    assert secret not in repr(handle._AUTH_SYNC_CACHE)

    # Scoped clear_auth_sync_cache(win_lib) evicts only win_lib
    handle.clear_auth_sync_cache(win_lib)
    assert id(win_lib) not in handle._AUTH_SYNC_CACHE
    assert id(other_win_lib) in handle._AUTH_SYNC_CACHE

    # Global clear_auth_sync_cache(None) evicts all cached handles
    handle.clear_auth_sync_cache(None)
    assert id(other_win_lib) not in handle._AUTH_SYNC_CACHE

    # Negative: non-CDLL stub never caches/dedups and returns False when qf_auth_configure is absent
    stub_calls = 0

    class _NonCDLLWinStub:
        def qf_auth_configure(self, _ptr: Any) -> int:
            nonlocal stub_calls
            stub_calls += 1
            return capi.QF_OK

        def qf_last_error(self) -> bytes:
            return b""

    stub_lib = _NonCDLLWinStub()
    assert not isinstance(stub_lib, ctypes.CDLL)
    handle.configure_native_auth(stub_lib, server_url="https://w", api_key="s", cache_dir=str(cache_dir))
    handle.configure_native_auth(stub_lib, server_url="https://w", api_key="s", cache_dir=str(cache_dir))
    assert stub_calls == 2
    assert handle.configure_native_auth(object(), server_url="https://w", api_key="s", cache_dir=str(cache_dir)) is False

    # Negative: weakref TypeError fallback does not crash and never caches
    with monkeypatch.context() as mp:
        def _no_weakref(_obj: Any) -> Any:
            raise TypeError("cannot create weak reference")

        mp.setattr(handle.weakref, "ref", _no_weakref)
        nw_calls = 0

        def _nw_auth(_p: Any) -> int:
            nonlocal nw_calls
            nw_calls += 1
            return capi.QF_OK

        nw_lib = _make_fake_windll_class(_nw_auth)()
        handle.configure_native_auth(nw_lib, server_url="https://w", api_key="nw", cache_dir=str(cache_dir))
        handle.configure_native_auth(nw_lib, server_url="https://w", api_key="nw", cache_dir=str(cache_dir))
        assert nw_calls == 2
        assert id(nw_lib) not in handle._AUTH_SYNC_CACHE

    # Inflight taint & cleanup: clear_auth_sync_cache(lib) and clear_auth_sync_cache(None)
    for clear_target in ("single", "all"):
        handle.clear_auth_sync_cache()
        entered = threading.Event()
        release = threading.Event()
        other_entered = threading.Event()
        other_release = threading.Event()

        def _blocking_auth(
            cfg_ptr: Any,
            entered: threading.Event = entered,
            release: threading.Event = release,
            other_entered: threading.Event = other_entered,
            other_release: threading.Event = other_release,
        ) -> int:
            if cfg_ptr._obj.api_key == b"t_win":
                entered.set()
                assert release.wait(timeout=5.0)
            elif cfg_ptr._obj.api_key == b"t_other":
                other_entered.set()
                assert other_release.wait(timeout=5.0)
            return capi.QF_OK

        t_win = _make_fake_windll_class(_blocking_auth)()
        t_other = _make_fake_windll_class(_blocking_auth)()
        th1 = threading.Thread(
            target=lambda t_win=t_win: handle.configure_native_auth(t_win, server_url="https://t", api_key="t_win", cache_dir=str(cache_dir))
        )
        th2 = threading.Thread(
            target=lambda t_other=t_other: handle.configure_native_auth(t_other, server_url="https://t", api_key="t_other", cache_dir=str(cache_dir))
        )
        th1.start()
        th2.start()
        assert entered.wait(timeout=5.0)
        assert other_entered.wait(timeout=5.0)
        epoch_before = handle._AUTH_SYNC_STATE.epoch
        handle.clear_auth_sync_cache(t_win if clear_target == "single" else None)
        assert handle._AUTH_SYNC_STATE.epoch > epoch_before
        assert handle._AUTH_SYNC_INFLIGHT[id(t_win)][3] is True
        assert handle._AUTH_SYNC_INFLIGHT[id(t_win)][1] == handle._AUTH_SYNC_STATE.epoch
        if clear_target == "single":
            assert handle._AUTH_SYNC_INFLIGHT[id(t_other)][3] is False
        else:
            assert handle._AUTH_SYNC_INFLIGHT[id(t_other)][3] is True
        release.set()
        other_release.set()
        th1.join(timeout=5.0)
        th2.join(timeout=5.0)
        assert id(t_win) not in handle._AUTH_SYNC_CACHE
        if clear_target == "single":
            assert id(t_other) in handle._AUTH_SYNC_CACHE
        else:
            assert id(t_other) not in handle._AUTH_SYNC_CACHE
        assert len(handle._AUTH_SYNC_INFLIGHT) == 0

    # Weakref GC sweeps dead WinDLL subclass from both cache and inflight
    handle.clear_auth_sync_cache()
    ephemeral_win = FakeWinDLL()
    handle.configure_native_auth(ephemeral_win, server_url="https://gc", api_key="gc_win", cache_dir=str(cache_dir))
    eph_id = id(ephemeral_win)
    handle._AUTH_SYNC_INFLIGHT[eph_id] = [weakref.ref(ephemeral_win), 999, {999}, False]
    del ephemeral_win
    gc.collect()
    handle.configure_native_auth(win_lib, server_url="https://gc", api_key="alive", cache_dir=str(cache_dir))
    assert eph_id not in handle._AUTH_SYNC_CACHE
    assert eph_id not in handle._AUTH_SYNC_INFLIGHT

    # Mutation arm: dropping inflight taint/epoch update in clear_auth_sync_cache lets stale OK commit
    clear_src = inspect.getsource(handle.clear_auth_sync_cache)
    taint_block = "if entry is not None and entry[0]() is lib:\n                entry[1] = new_epoch\n                entry[3] = True"
    assert taint_block in clear_src
    mut_ns = dict(vars(handle))
    exec(clear_src.replace(taint_block, "if False:\n                pass", 1), mut_ns)
    mut_clear = mut_ns["clear_auth_sync_cache"]

    handle.clear_auth_sync_cache()
    m_in = threading.Event()
    m_go = threading.Event()

    def _mut_auth(_cfg_ptr: Any) -> int:
        m_in.set()
        assert m_go.wait(timeout=5.0)
        return capi.QF_OK

    m_lib = _make_fake_windll_class(_mut_auth)()
    m_th = threading.Thread(
        target=lambda: handle.configure_native_auth(m_lib, server_url="https://m", api_key="m_k", cache_dir=str(cache_dir))
    )
    m_th.start()
    assert m_in.wait(timeout=5.0)
    mut_clear(m_lib)
    m_go.set()
    m_th.join(timeout=5.0)
    with pytest.raises(AssertionError):
        assert id(m_lib) not in handle._AUTH_SYNC_CACHE
