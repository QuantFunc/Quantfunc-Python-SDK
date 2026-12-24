"""Pure-stdlib unit and mutation tests for one-time stale local cached model bundle sync."""

from __future__ import annotations

import ast
import ctypes
import os
import stat
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from quantfunc.core import config as qf_cfg
from quantfunc.native import capi
from quantfunc.native import handle as qf_handle
from quantfunc.native._handle import wire_transport as _qf_wire_transport
from tests._source_map import read_logical_source

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _touch_with_mtime(path: str, mtime: float, content: bytes = b"cached-entry\n") -> None:
    with open(path, "wb") as fh:
        fh.write(content)
    os.utime(path, (mtime, mtime))


def _fake_symlink_stat(mtime: float) -> os.stat_result:
    return os.stat_result((stat.S_IFLNK | 0o777, 0, 0, 1, 0, 0, 0, mtime, mtime, mtime))


def _extract_handle_fn_source(fn_name: str) -> str:
    src = read_logical_source(_REPO_ROOT, "quantfunc/native/handle.py")
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == fn_name:
            seg = ast.get_source_segment(src, node)
            if seg:
                return seg
    raise AssertionError(f"{fn_name} not found in quantfunc/native/handle.py logical source")


def _compile_mutated_refresh(old_snippet: str, new_snippet: str):
    fn_src = _extract_handle_fn_source("_refresh_stale_cached_bundles")
    if old_snippet not in fn_src:
        raise AssertionError(f"mutation target missing: {old_snippet!r}")
    mut_src = "from __future__ import annotations\n" + fn_src.replace(old_snippet, new_snippet, 1)
    ns = {
        "os": os,
        "stat": stat,
        "secrets": qf_handle.secrets,
        "_ENV_OFFLINE_MANIFEST": qf_handle._ENV_OFFLINE_MANIFEST,
        "_TRUTHY_ENV": qf_handle._TRUTHY_ENV,
        "_BUNDLE_SYNC_MARKER": qf_handle._BUNDLE_SYNC_MARKER,
        "_BUNDLE_SYNC_CUTOFF_TS": qf_handle._BUNDLE_SYNC_CUTOFF_TS,
        "_BUNDLE_SYNC_IDS": qf_handle._BUNDLE_SYNC_IDS,
    }
    exec(compile(mut_src, "<mutated_refresh_stale_cached_bundles>", "exec"), ns)  # noqa: S102
    return ns["_refresh_stale_cached_bundles"]


def _compile_mutated_handle_fn(fn_name: str, old_snippet: str, new_snippet: str):
    fn_src = _extract_handle_fn_source(fn_name)
    if old_snippet not in fn_src:
        raise AssertionError(f"mutation target missing in {fn_name}: {old_snippet!r}")
    mut_src = "from __future__ import annotations\n" + fn_src.replace(old_snippet, new_snippet, 1)
    ns = dict(qf_handle.__dict__)
    ns["_w"] = _qf_wire_transport
    exec(compile(mut_src, f"<mutated_{fn_name}>", "exec"), ns)  # noqa: S102
    return ns[fn_name]


class CacheBundleSyncTests(unittest.TestCase):
    def setUp(self) -> None:
        self._saved_env = {
            k: os.environ.get(k)
            for k in (qf_handle._ENV_OFFLINE_MANIFEST, "QF_OFFLINE_MANIFEST")
        }
        os.environ.pop(qf_handle._ENV_OFFLINE_MANIFEST, None)
        os.environ.pop("QF_OFFLINE_MANIFEST", None)

    def tearDown(self) -> None:
        for k, v in self._saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_stale_target_bundles_removed_once_and_marker_blocks_repeat(self) -> None:
        stale_ts = qf_handle._BUNDLE_SYNC_CUTOFF_TS - 3600.0
        for mode in ("default", "fallback_no_dir_fd"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as cache_dir:
                for mid in qf_handle._BUNDLE_SYNC_IDS:
                    _touch_with_mtime(os.path.join(cache_dir, f"km_{mid}.env"), stale_ts)
                patcher = (
                    mock.patch.object(os, "supports_dir_fd", set())
                    if mode == "fallback_no_dir_fd"
                    else mock.patch.dict(os.environ, {}, clear=False)
                )
                with patcher:
                    removed = qf_handle._refresh_stale_cached_bundles(cache_dir)
                    self.assertEqual(removed, len(qf_handle._BUNDLE_SYNC_IDS))
                    self.assertTrue(
                        os.path.isfile(os.path.join(cache_dir, qf_handle._BUNDLE_SYNC_MARKER))
                    )
                    for mid in qf_handle._BUNDLE_SYNC_IDS:
                        self.assertFalse(
                            os.path.exists(os.path.join(cache_dir, f"km_{mid}.env"))
                        )
                    # Second call is a no-op once the one-time marker is present.
                    replay_path = os.path.join(
                        cache_dir, f"km_{qf_handle._BUNDLE_SYNC_IDS[0]}.env"
                    )
                    _touch_with_mtime(replay_path, stale_ts)
                    self.assertEqual(qf_handle._refresh_stale_cached_bundles(cache_dir), 0)
                    self.assertTrue(os.path.isfile(replay_path))

    def test_fresh_target_bundles_at_or_after_cutoff_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as cache_dir:
            at_cutoff = os.path.join(cache_dir, f"km_{qf_handle._BUNDLE_SYNC_IDS[0]}.env")
            after_cutoff = os.path.join(cache_dir, f"km_{qf_handle._BUNDLE_SYNC_IDS[1]}.env")
            _touch_with_mtime(at_cutoff, qf_handle._BUNDLE_SYNC_CUTOFF_TS)
            _touch_with_mtime(after_cutoff, qf_handle._BUNDLE_SYNC_CUTOFF_TS + 120.0)

            self.assertEqual(qf_handle._refresh_stale_cached_bundles(cache_dir), 0)
            self.assertTrue(os.path.isfile(at_cutoff))
            self.assertTrue(os.path.isfile(after_cutoff))
            self.assertTrue(
                os.path.isfile(os.path.join(cache_dir, qf_handle._BUNDLE_SYNC_MARKER))
            )

    def test_unrelated_cache_files_and_license_never_touched(self) -> None:
        stale_ts = qf_handle._BUNDLE_SYNC_CUTOFF_TS - 7200.0
        with tempfile.TemporaryDirectory() as cache_dir:
            other_bundle = os.path.join(
                cache_dir, "km_00000000-0000-0000-0000-000000000000.env"
            )
            license_file = os.path.join(cache_dir, ".qf_license")
            target_bundle = os.path.join(cache_dir, f"km_{qf_handle._BUNDLE_SYNC_IDS[0]}.env")
            _touch_with_mtime(other_bundle, stale_ts)
            _touch_with_mtime(license_file, stale_ts)
            _touch_with_mtime(target_bundle, stale_ts)

            self.assertEqual(qf_handle._refresh_stale_cached_bundles(cache_dir), 1)
            self.assertFalse(os.path.exists(target_bundle))
            self.assertTrue(os.path.isfile(other_bundle))
            self.assertTrue(os.path.isfile(license_file))

    def test_symlink_target_bundle_never_deleted_or_followed(self) -> None:
        stale_ts = qf_handle._BUNDLE_SYNC_CUTOFF_TS - 3600.0
        target_fname = f"km_{qf_handle._BUNDLE_SYNC_IDS[0]}.env"

        # 1. Real symlink when supported, falling back to synthetic lstat S_IFLNK without skipping.
        with tempfile.TemporaryDirectory() as root:
            cache_dir = os.path.join(root, "cache")
            os.makedirs(cache_dir)
            outside = os.path.join(root, "outside.env")
            _touch_with_mtime(outside, stale_ts, content=b"keep-me\n")
            link_path = os.path.join(cache_dir, target_fname)
            try:
                os.symlink(outside, link_path)
                created_symlink = True
            except (OSError, NotImplementedError):
                created_symlink = False

            if created_symlink:
                try:
                    os.utime(link_path, (stale_ts, stale_ts), follow_symlinks=False)
                except (NotImplementedError, OSError):
                    pass
                self.assertEqual(qf_handle._refresh_stale_cached_bundles(cache_dir), 0)
                self.assertTrue(os.path.islink(link_path))
                self.assertTrue(os.path.isfile(outside))
                with open(outside, "rb") as fh:
                    self.assertEqual(fh.read(), b"keep-me\n")
            else:
                _touch_with_mtime(link_path, stale_ts, content=b"keep-me\n")
                real_lstat = os.lstat

                def _synth_file_lstat(path, *args, **kwargs):
                    if os.path.basename(os.fspath(path)) == target_fname:
                        return _fake_symlink_stat(stale_ts)
                    return real_lstat(path, *args, **kwargs)

                with mock.patch.object(os, "lstat", side_effect=_synth_file_lstat):
                    self.assertEqual(qf_handle._refresh_stale_cached_bundles(cache_dir), 0)
                self.assertTrue(os.path.isfile(link_path))

        # 2. Synthetic S_IFLNK lstat branch exercised unconditionally on every platform.
        with tempfile.TemporaryDirectory() as cache_dir:
            fp = os.path.join(cache_dir, target_fname)
            _touch_with_mtime(fp, stale_ts, content=b"keep-synth\n")
            real_lstat = os.lstat

            def _synth_lstat(path, *args, **kwargs):
                if os.path.basename(os.fspath(path)) == target_fname:
                    return _fake_symlink_stat(stale_ts)
                return real_lstat(path, *args, **kwargs)

            with mock.patch.object(os, "lstat", side_effect=_synth_lstat):
                self.assertEqual(qf_handle._refresh_stale_cached_bundles(cache_dir), 0)
            self.assertTrue(os.path.isfile(fp))

    def test_symlink_cache_dir_and_trailing_slash_refused(self) -> None:
        stale_ts = qf_handle._BUNDLE_SYNC_CUTOFF_TS - 3600.0
        target_fname = f"km_{qf_handle._BUNDLE_SYNC_IDS[0]}.env"

        with tempfile.TemporaryDirectory() as root:
            real_dir = os.path.join(root, "real_cache")
            os.makedirs(real_dir)
            stale_fp = os.path.join(real_dir, target_fname)
            _touch_with_mtime(stale_fp, stale_ts)
            link_dir = os.path.join(root, "link_cache")
            try:
                os.symlink(real_dir, link_dir)
                created_symlink = True
            except (OSError, NotImplementedError):
                created_symlink = False

            if created_symlink:
                for candidate in (link_dir, link_dir + os.sep, link_dir + "/"):
                    self.assertEqual(qf_handle._refresh_stale_cached_bundles(candidate), 0)
                self.assertTrue(os.path.isfile(stale_fp))
                self.assertFalse(
                    os.path.exists(os.path.join(real_dir, qf_handle._BUNDLE_SYNC_MARKER))
                )
            else:
                real_lstat = os.lstat
                norm_real = real_dir.rstrip("/\\")

                def _synth_dir_lstat(path, *args, **kwargs):
                    if os.fspath(path) == norm_real:
                        return _fake_symlink_stat(stale_ts)
                    return real_lstat(path, *args, **kwargs)

                with mock.patch.object(os, "lstat", side_effect=_synth_dir_lstat):
                    for candidate in (real_dir, real_dir + os.sep, real_dir + "/"):
                        self.assertEqual(qf_handle._refresh_stale_cached_bundles(candidate), 0)
                self.assertTrue(os.path.isfile(stale_fp))
                self.assertFalse(
                    os.path.exists(os.path.join(real_dir, qf_handle._BUNDLE_SYNC_MARKER))
                )

        # Synthetic symlink-dir refusal with trailing slash verified unconditionally.
        with tempfile.TemporaryDirectory() as cache_dir:
            stale_fp = os.path.join(cache_dir, target_fname)
            _touch_with_mtime(stale_fp, stale_ts)
            norm_cache = cache_dir.rstrip("/\\")
            real_lstat = os.lstat

            def _always_link_dir(path, *args, **kwargs):
                if os.fspath(path) == norm_cache:
                    return _fake_symlink_stat(stale_ts)
                return real_lstat(path, *args, **kwargs)

            with mock.patch.object(os, "lstat", side_effect=_always_link_dir):
                self.assertEqual(qf_handle._refresh_stale_cached_bundles(cache_dir + os.sep), 0)
            self.assertTrue(os.path.isfile(stale_fp))
            self.assertFalse(
                os.path.exists(os.path.join(cache_dir, qf_handle._BUNDLE_SYNC_MARKER))
            )

    def test_partial_unlink_failure_suppresses_marker_and_allows_retry(self) -> None:
        stale_ts = qf_handle._BUNDLE_SYNC_CUTOFF_TS - 3600.0
        fail_fname = f"km_{qf_handle._BUNDLE_SYNC_IDS[1]}.env"
        with tempfile.TemporaryDirectory() as cache_dir:
            for mid in qf_handle._BUNDLE_SYNC_IDS:
                _touch_with_mtime(os.path.join(cache_dir, f"km_{mid}.env"), stale_ts)
            real_unlink = os.unlink

            def _flaky_unlink(path, *args, **kwargs):
                if os.path.basename(os.fspath(path)) == fail_fname:
                    raise PermissionError("transient lock")
                return real_unlink(path, *args, **kwargs)

            with mock.patch.object(os, "unlink", side_effect=_flaky_unlink):
                removed_first = qf_handle._refresh_stale_cached_bundles(cache_dir)

            self.assertEqual(removed_first, len(qf_handle._BUNDLE_SYNC_IDS) - 1)
            self.assertTrue(os.path.isfile(os.path.join(cache_dir, fail_fname)))
            self.assertFalse(
                os.path.exists(os.path.join(cache_dir, qf_handle._BUNDLE_SYNC_MARKER))
            )

            # Retry after transient error clears removes the remaining file and writes marker.
            removed_retry = qf_handle._refresh_stale_cached_bundles(cache_dir)
            self.assertEqual(removed_retry, 1)
            self.assertFalse(os.path.exists(os.path.join(cache_dir, fail_fname)))
            self.assertTrue(
                os.path.isfile(os.path.join(cache_dir, qf_handle._BUNDLE_SYNC_MARKER))
            )

    def _assert_fail_op_cleans_fd_and_tmp(self, fail_op: str) -> None:
        with tempfile.TemporaryDirectory() as cache_dir:
            opened_fds: list[int] = []
            closed_fds: list[int] = []
            real_open = os.open
            real_close = os.close

            def _track_open(*args, **kwargs):
                fd = real_open(*args, **kwargs)
                opened_fds.append(fd)
                return fd

            def _track_close(fd):
                closed_fds.append(fd)
                return real_close(fd)

            op_patch = (
                mock.patch.object(os, "write", side_effect=OSError("disk full"))
                if fail_op == "write"
                else mock.patch.object(os, "replace", side_effect=OSError("replace failed"))
            )
            with (
                mock.patch.object(os, "open", side_effect=_track_open),
                mock.patch.object(os, "close", side_effect=_track_close),
                op_patch,
            ):
                self.assertEqual(qf_handle._refresh_stale_cached_bundles(cache_dir), 0)

            self.assertGreaterEqual(len(opened_fds), 1)
            self.assertEqual(sorted(opened_fds), sorted(closed_fds))
            leftovers = os.listdir(cache_dir)
            self.assertEqual(leftovers, [])
            self.assertFalse(
                os.path.exists(os.path.join(cache_dir, qf_handle._BUNDLE_SYNC_MARKER))
            )

    def test_write_and_replace_failures_close_fd_and_clean_tmp_files(self) -> None:
        for fail_op in ("write", "replace"):
            with self.subTest(fail_op=fail_op):
                self._assert_fail_op_cleans_fd_and_tmp(fail_op)

    def test_offline_mode_skips_sync_and_marker(self) -> None:
        stale_ts = qf_handle._BUNDLE_SYNC_CUTOFF_TS - 3600.0
        for env_key in (qf_handle._ENV_OFFLINE_MANIFEST, "QF_OFFLINE_MANIFEST"):
            with self.subTest(env_key=env_key), tempfile.TemporaryDirectory() as cache_dir:
                fp = os.path.join(cache_dir, f"km_{qf_handle._BUNDLE_SYNC_IDS[0]}.env")
                _touch_with_mtime(fp, stale_ts)
                with mock.patch.dict(os.environ, {env_key: "1"}, clear=False):
                    self.assertEqual(qf_handle._refresh_stale_cached_bundles(cache_dir), 0)
                self.assertTrue(os.path.isfile(fp))
                self.assertFalse(
                    os.path.exists(os.path.join(cache_dir, qf_handle._BUNDLE_SYNC_MARKER))
                )

    def test_missing_invalid_or_readonly_cache_dir_never_raises(self) -> None:
        self.assertEqual(qf_handle._refresh_stale_cached_bundles(None), 0)  # type: ignore[arg-type]
        self.assertEqual(qf_handle._refresh_stale_cached_bundles(""), 0)
        self.assertEqual(qf_handle._refresh_stale_cached_bundles("   "), 0)
        with tempfile.TemporaryDirectory() as root:
            missing = os.path.join(root, "does-not-exist")
            self.assertEqual(qf_handle._refresh_stale_cached_bundles(missing), 0)
            regular_file = os.path.join(root, "not_a_dir")
            _touch_with_mtime(regular_file, qf_handle._BUNDLE_SYNC_CUTOFF_TS - 60.0)
            self.assertEqual(qf_handle._refresh_stale_cached_bundles(regular_file), 0)

        stale_ts = qf_handle._BUNDLE_SYNC_CUTOFF_TS - 3600.0
        with tempfile.TemporaryDirectory() as cache_dir:
            fp = os.path.join(cache_dir, f"km_{qf_handle._BUNDLE_SYNC_IDS[0]}.env")
            _touch_with_mtime(fp, stale_ts)
            real_open = os.open

            def _ro_open(path, flags, *args, **kwargs):
                if flags & os.O_CREAT:
                    raise PermissionError("read-only")
                return real_open(path, flags, *args, **kwargs)

            with (
                mock.patch.object(os, "unlink", side_effect=PermissionError("read-only")),
                mock.patch.object(os, "open", side_effect=_ro_open),
            ):
                self.assertEqual(qf_handle._refresh_stale_cached_bundles(cache_dir), 0)
            self.assertTrue(os.path.isfile(fp))
            self.assertFalse(
                os.path.exists(os.path.join(cache_dir, qf_handle._BUNDLE_SYNC_MARKER))
            )

    def test_configure_native_auth_and_sync_native_auth_config_refresh_before_capi(self) -> None:
        stale_ts = qf_handle._BUNDLE_SYNC_CUTOFF_TS - 3600.0

        # 1. Direct configure_native_auth refreshes stale cache BEFORE calling qf_auth_configure
        with tempfile.TemporaryDirectory() as cache_dir:
            fp = os.path.join(cache_dir, f"km_{qf_handle._BUNDLE_SYNC_IDS[0]}.env")
            _touch_with_mtime(fp, stale_ts)
            observed: dict[str, bool] = {}

            def _fake_configure(_cfg_ptr):
                observed["stale_exists_during_configure"] = os.path.exists(fp)
                observed["marker_exists_during_configure"] = os.path.isfile(
                    os.path.join(cache_dir, qf_handle._BUNDLE_SYNC_MARKER)
                )
                return capi.QF_OK

            stub_lib = types.SimpleNamespace(
                qf_auth_configure=_fake_configure,
                qf_last_error=lambda: b"",
            )
            ok = qf_handle.configure_native_auth(stub_lib, cache_dir=cache_dir)
            self.assertTrue(ok)
            self.assertFalse(observed["stale_exists_during_configure"])
            self.assertTrue(observed["marker_exists_during_configure"])

            # Failure inside refresh helper must never break auth configuration.
            qf_handle.clear_bundle_sync_cache()
            with mock.patch.object(
                qf_handle, "_refresh_stale_cached_bundles", side_effect=RuntimeError("boom")
            ):
                self.assertTrue(qf_handle.configure_native_auth(stub_lib, cache_dir=cache_dir))

        # 2. L1 sync_native_auth_config routes through configure_native_auth & refreshes cache
        with tempfile.TemporaryDirectory() as cache_dir:
            fp = os.path.join(cache_dir, f"km_{qf_handle._BUNDLE_SYNC_IDS[2]}.env")
            _touch_with_mtime(fp, stale_ts)
            observed_sync: dict[str, bool] = {}

            def _fake_configure_sync(_cfg_ptr):
                observed_sync["stale_exists_during_configure"] = os.path.exists(fp)
                observed_sync["marker_exists_during_configure"] = os.path.isfile(
                    os.path.join(cache_dir, qf_handle._BUNDLE_SYNC_MARKER)
                )
                return capi.QF_OK

            stub_lib = types.SimpleNamespace(
                qf_auth_configure=_fake_configure_sync,
                qf_last_error=lambda: b"",
            )
            auth_cfg = qf_cfg.AuthConfig(
                api_key="",
                server_url=qf_cfg.DEFAULT_SERVER_URL,
                cache_dir=cache_dir,
            )
            qf_cfg.sync_native_auth_config(stub_lib, auth_cfg)
            self.assertFalse(observed_sync["stale_exists_during_configure"])
            self.assertTrue(observed_sync["marker_exists_during_configure"])

    def test_l0_create_transformer_handle_and_estimate_vram_refresh_before_capi(self) -> None:
        stale_ts = qf_handle._BUNDLE_SYNC_CUTOFF_TS - 3600.0

        # 1. create_transformer with default cache_dir (config_json=None)
        with tempfile.TemporaryDirectory() as default_dir:
            fp = os.path.join(default_dir, f"km_{qf_handle._BUNDLE_SYNC_IDS[0]}.env")
            _touch_with_mtime(fp, stale_ts)
            observed: dict[str, bool] = {}

            def _fake_xfm_create(_p_ptr, out_ptr):
                observed["stale_exists"] = os.path.exists(fp)
                observed["marker_exists"] = os.path.isfile(
                    os.path.join(default_dir, qf_handle._BUNDLE_SYNC_MARKER)
                )
                out_ptr._obj.value = 0x1001
                return capi.QF_OK

            stub_lib = types.SimpleNamespace(
                qf_xfm_create=_fake_xfm_create,
                qf_xfm_destroy=lambda _h: None,
                qf_last_error=lambda: b"",
            )
            with mock.patch.dict(os.environ, {"QF_CACHE_DIR": default_dir}, clear=False):
                xfm = qf_handle.create_transformer(stub_lib, weights_path="dummy.safetensors")
            self.assertEqual(xfm.value, 0x1001)
            self.assertFalse(observed["stale_exists"])
            self.assertTrue(observed["marker_exists"])

        # 2. QFEngineHandle.create with custom config_json["cache_dir"]
        with tempfile.TemporaryDirectory() as default_dir, tempfile.TemporaryDirectory() as custom_dir:
            fp = os.path.join(custom_dir, f"km_{qf_handle._BUNDLE_SYNC_IDS[1]}.env")
            _touch_with_mtime(fp, stale_ts)
            observed_h: dict[str, bool] = {}

            def _fake_xfm_create_custom(_p_ptr, out_ptr):
                observed_h["stale_exists"] = os.path.exists(fp)
                observed_h["marker_exists"] = os.path.isfile(
                    os.path.join(custom_dir, qf_handle._BUNDLE_SYNC_MARKER)
                )
                out_ptr._obj.value = 0x1002
                return capi.QF_OK

            stub_lib = types.SimpleNamespace(
                qf_xfm_create=_fake_xfm_create_custom,
                qf_xfm_destroy=lambda _h: None,
                qf_last_error=lambda: b"",
            )
            with mock.patch.dict(os.environ, {"QF_CACHE_DIR": default_dir}, clear=False):
                handle = qf_handle.QFEngineHandle.create(
                    stub_lib,
                    weights_path="dummy.safetensors",
                    config_json={"cache_dir": custom_dir},
                )
                try:
                    self.assertFalse(observed_h["stale_exists"])
                    self.assertTrue(observed_h["marker_exists"])
                finally:
                    handle.destroy()

        # 3. estimate_vram with default and custom config_json["cache_dir"]
        with tempfile.TemporaryDirectory() as default_dir, tempfile.TemporaryDirectory() as custom_dir:
            fp_def = os.path.join(default_dir, f"km_{qf_handle._BUNDLE_SYNC_IDS[2]}.env")
            fp_cus = os.path.join(custom_dir, f"km_{qf_handle._BUNDLE_SYNC_IDS[3]}.env")
            _touch_with_mtime(fp_def, stale_ts)
            _touch_with_mtime(fp_cus, stale_ts)
            seen_est: list[tuple[bool, bool]] = []

            def _fake_estimate_vram(_p_ptr, est_ptr):
                est_ptr._obj.resident_weight_bytes = 2048
                target_fp = fp_def if len(seen_est) == 0 else fp_cus
                target_dir = default_dir if len(seen_est) == 0 else custom_dir
                seen_est.append(
                    (
                        os.path.exists(target_fp),
                        os.path.isfile(os.path.join(target_dir, qf_handle._BUNDLE_SYNC_MARKER)),
                    )
                )
                return capi.QF_OK

            stub_lib = types.SimpleNamespace(
                qf_xfm_estimate_vram=_fake_estimate_vram,
                qf_last_error=lambda: b"",
            )
            with mock.patch.dict(os.environ, {"QF_CACHE_DIR": default_dir}, clear=False):
                p_def = qf_handle.make_create_params(weights_path="dummy.safetensors")
                need_def = qf_handle.estimate_vram(stub_lib, p_def)
                p_cus = qf_handle.make_create_params(
                    weights_path="dummy.safetensors",
                    config_json={"cache_dir": custom_dir},
                )
                need_cus = qf_handle.estimate_vram(stub_lib, p_cus)
            self.assertEqual(need_def.resident_weight_bytes, 2048)
            self.assertEqual(need_cus.resident_weight_bytes, 2048)
            self.assertEqual(seen_est, [(False, True), (False, True)])

    def test_l0_native_vae_and_audio_vae_handles_refresh_custom_cache_dir(self) -> None:
        stale_ts = qf_handle._BUNDLE_SYNC_CUTOFF_TS - 3600.0

        # 1. NativeVaeHandle.create & NativeVaeHandle.estimate_vram
        with tempfile.TemporaryDirectory() as vae_create_dir, tempfile.TemporaryDirectory() as vae_est_dir:
            fp_create = os.path.join(vae_create_dir, f"km_{qf_handle._BUNDLE_SYNC_IDS[0]}.env")
            fp_est = os.path.join(vae_est_dir, f"km_{qf_handle._BUNDLE_SYNC_IDS[1]}.env")
            _touch_with_mtime(fp_create, stale_ts)
            _touch_with_mtime(fp_est, stale_ts)
            obs_create: dict[str, bool] = {}
            obs_est: dict[str, bool] = {}

            def _fake_vae_create(_p_ptr, out_ptr):
                obs_create["stale_exists"] = os.path.exists(fp_create)
                obs_create["marker_exists"] = os.path.isfile(
                    os.path.join(vae_create_dir, qf_handle._BUNDLE_SYNC_MARKER)
                )
                out_ptr._obj.value = 0x2001
                return capi.QF_OK

            def _fake_vae_est(_p_ptr, est_ptr):
                obs_est["stale_exists"] = os.path.exists(fp_est)
                obs_est["marker_exists"] = os.path.isfile(
                    os.path.join(vae_est_dir, qf_handle._BUNDLE_SYNC_MARKER)
                )
                est_ptr._obj.resident_weight_bytes = 4096
                return capi.QF_OK

            vae_attrs: dict[str, object] = {
                name: (lambda *_a, **_kw: capi.QF_OK)
                for name, _, _ in capi._OPTIONAL_VAE_CAPI_SIGNATURES
            }
            vae_attrs["qf_default_vae_create_params"] = lambda: capi.QFVaeCreateParams(
                struct_size=ctypes.sizeof(capi.QFVaeCreateParams)
            )
            vae_attrs["qf_vae_create"] = _fake_vae_create
            vae_attrs["qf_vae_estimate_vram"] = _fake_vae_est
            vae_attrs["qf_vae_destroy"] = lambda _h: None
            vae_attrs["qf_last_error"] = lambda: b""
            vae_lib = types.SimpleNamespace(**vae_attrs)

            vh = qf_handle.NativeVaeHandle.create(
                vae_lib,
                weights_path="vae.safetensors",
                config_json={"cache_dir": vae_create_dir},
            )
            try:
                self.assertFalse(obs_create["stale_exists"])
                self.assertTrue(obs_create["marker_exists"])
            finally:
                vh.destroy()

            est = qf_handle.NativeVaeHandle.estimate_vram(
                vae_lib,
                weights_path="vae.safetensors",
                config_json={"cache_dir": vae_est_dir},
            )
            self.assertEqual(est.resident_weight_bytes, 4096)
            self.assertFalse(obs_est["stale_exists"])
            self.assertTrue(obs_est["marker_exists"])

        # 2. NativeAudioVaeHandle.create
        with tempfile.TemporaryDirectory() as audio_dir:
            fp_audio = os.path.join(audio_dir, f"km_{qf_handle._BUNDLE_SYNC_IDS[2]}.env")
            _touch_with_mtime(fp_audio, stale_ts)
            obs_audio: dict[str, bool] = {}

            def _fake_audio_create(_p_ptr, out_ptr):
                obs_audio["stale_exists"] = os.path.exists(fp_audio)
                obs_audio["marker_exists"] = os.path.isfile(
                    os.path.join(audio_dir, qf_handle._BUNDLE_SYNC_MARKER)
                )
                out_ptr._obj.value = 0x3001
                return capi.QF_OK

            aud_attrs: dict[str, object] = {
                name: (lambda *_a, **_kw: capi.QF_OK)
                for name, _, _ in capi._OPTIONAL_AUDIO_VAE_CAPI_SIGNATURES
            }
            aud_attrs["qf_default_audio_vae_create_params"] = lambda: capi.QFAudioVaeCreateParams(
                struct_size=ctypes.sizeof(capi.QFAudioVaeCreateParams)
            )
            aud_attrs["qf_audio_vae_create"] = _fake_audio_create
            aud_attrs["qf_audio_vae_destroy"] = lambda _h: None
            aud_attrs["qf_last_error"] = lambda: b""
            aud_lib = types.SimpleNamespace(**aud_attrs)

            ah = qf_handle.NativeAudioVaeHandle.create(
                aud_lib,
                weights_path="audio_vae.safetensors",
                config_json={"cache_dir": audio_dir},
            )
            try:
                self.assertFalse(obs_audio["stale_exists"])
                self.assertTrue(obs_audio["marker_exists"])
            finally:
                ah.destroy()

    def test_minimax_h3_vae_and_clip_refresh_custom_cache_dir(self) -> None:
        from quantfunc.models import clip as qf_clip
        from quantfunc.models import minimax_h3_vae as qf_h3_vae

        stale_ts = qf_handle._BUNDLE_SYNC_CUTOFF_TS - 3600.0

        # 1. minimax_h3_vae._NativeVaeHandle.create & _estimate_vram_with_params with custom cache_dir
        with (
            tempfile.TemporaryDirectory() as default_dir,
            tempfile.TemporaryDirectory() as h3_create_dir,
            tempfile.TemporaryDirectory() as h3_est_dir,
        ):
            fp_create = os.path.join(h3_create_dir, f"km_{qf_handle._BUNDLE_SYNC_IDS[0]}.env")
            fp_est = os.path.join(h3_est_dir, f"km_{qf_handle._BUNDLE_SYNC_IDS[1]}.env")
            _touch_with_mtime(fp_create, stale_ts)
            _touch_with_mtime(fp_est, stale_ts)
            obs_create: dict[str, bool] = {}
            obs_est: dict[str, bool] = {}

            def _fake_h3_vae_create(_p_ptr, out_ptr):
                obs_create["stale_exists"] = os.path.exists(fp_create)
                obs_create["marker_exists"] = os.path.isfile(
                    os.path.join(h3_create_dir, qf_handle._BUNDLE_SYNC_MARKER)
                )
                out_ptr._obj.value = 0x4001
                return capi.QF_OK

            def _fake_h3_vae_est(_p_ptr, est_ptr):
                obs_est["stale_exists"] = os.path.exists(fp_est)
                obs_est["marker_exists"] = os.path.isfile(
                    os.path.join(h3_est_dir, qf_handle._BUNDLE_SYNC_MARKER)
                )
                est_ptr._obj.resident_weight_bytes = 8192
                return capi.QF_OK

            h3_attrs: dict[str, object] = {
                name: (lambda *_a, **_kw: capi.QF_OK)
                for name, _, _ in capi._OPTIONAL_VAE_CAPI_SIGNATURES
            }
            h3_attrs["qf_default_vae_create_params"] = lambda: capi.QFVaeCreateParams(
                struct_size=ctypes.sizeof(capi.QFVaeCreateParams)
            )
            h3_attrs["qf_vae_create"] = _fake_h3_vae_create
            h3_attrs["qf_vae_estimate_vram"] = _fake_h3_vae_est
            h3_attrs["qf_vae_destroy"] = lambda _h: None
            h3_attrs["qf_auth_configure"] = lambda _p: capi.QF_OK
            h3_attrs["qf_last_error"] = lambda: b""
            h3_lib = types.SimpleNamespace(**h3_attrs)

            with mock.patch.dict(os.environ, {"QF_CACHE_DIR": default_dir}, clear=False):
                nh = qf_h3_vae._NativeVaeHandle.create(
                    h3_lib,
                    weights_path="h3_vae.safetensors",
                    config_dict={"cache_dir": h3_create_dir},
                )
                try:
                    self.assertFalse(obs_create["stale_exists"])
                    self.assertTrue(obs_create["marker_exists"])
                finally:
                    nh.destroy()

                p_est = qf_h3_vae._make_vae_create_params(
                    h3_lib,
                    weights_path="h3_vae.safetensors",
                    device_id=0,
                    config_dict={"cache_dir": h3_est_dir},
                )
                need = qf_h3_vae._NativeVaeHandle._estimate_vram_with_params(h3_lib, p_est)
                self.assertEqual(need.resident_weight_bytes, 8192)
                self.assertFalse(obs_est["stale_exists"])
                self.assertTrue(obs_est["marker_exists"])

        # 2. FastClipEncoder.__init__ & FastClipEncoder.probe with custom cache_dir
        with (
            tempfile.TemporaryDirectory() as default_dir,
            tempfile.TemporaryDirectory() as clip_create_dir,
            tempfile.TemporaryDirectory() as clip_probe_dir,
        ):
            fp_clip_c = os.path.join(clip_create_dir, f"km_{qf_handle._BUNDLE_SYNC_IDS[2]}.env")
            fp_clip_p = os.path.join(clip_probe_dir, f"km_{qf_handle._BUNDLE_SYNC_IDS[3]}.env")
            _touch_with_mtime(fp_clip_c, stale_ts)
            _touch_with_mtime(fp_clip_p, stale_ts)
            obs_clip_c: dict[str, bool] = {}
            obs_clip_p: dict[str, bool] = {}

            def _fake_clip_create(_w, _cfg_ptr, out_ptr):
                obs_clip_c["stale_exists"] = os.path.exists(fp_clip_c)
                obs_clip_c["marker_exists"] = os.path.isfile(
                    os.path.join(clip_create_dir, qf_handle._BUNDLE_SYNC_MARKER)
                )
                out_ptr._obj.value = 0x5001
                return capi.QF_OK

            def _fake_clip_probe(_w, _cfg_ptr, _info_ptr):
                obs_clip_p["stale_exists"] = os.path.exists(fp_clip_p)
                obs_clip_p["marker_exists"] = os.path.isfile(
                    os.path.join(clip_probe_dir, qf_handle._BUNDLE_SYNC_MARKER)
                )
                return capi.QF_OK

            clip_attrs: dict[str, object] = {
                name: (lambda *_a, **_kw: capi.QF_OK)
                for name, _, _ in capi._OPTIONAL_CLIP_CAPI_SIGNATURES
            }
            clip_attrs["qf_clip_create"] = _fake_clip_create
            clip_attrs["qf_clip_probe"] = _fake_clip_probe
            clip_attrs["qf_clip_get_info"] = lambda _h, _i: capi.QF_OK
            clip_attrs["qf_clip_destroy"] = lambda _h: None
            clip_attrs["qf_auth_configure"] = lambda _p: capi.QF_OK
            clip_attrs["qf_last_error"] = lambda: b""
            clip_lib = types.SimpleNamespace(**clip_attrs)

            with mock.patch.dict(os.environ, {"QF_CACHE_DIR": default_dir}, clear=False):
                enc = qf_clip.FastClipEncoder(
                    "clip.safetensors",
                    config_json={"cache_dir": clip_create_dir},
                    lib=clip_lib,
                )
                try:
                    self.assertFalse(obs_clip_c["stale_exists"])
                    self.assertTrue(obs_clip_c["marker_exists"])
                finally:
                    enc.close()

                qf_clip.FastClipEncoder.probe(
                    "clip.safetensors",
                    config_json={"cache_dir": clip_probe_dir},
                    lib=clip_lib,
                )
                self.assertFalse(obs_clip_p["stale_exists"])
                self.assertTrue(obs_clip_p["marker_exists"])


class TestMutations(unittest.TestCase):
    def setUp(self) -> None:
        self._saved_env = {
            k: os.environ.get(k)
            for k in (qf_handle._ENV_OFFLINE_MANIFEST, "QF_OFFLINE_MANIFEST")
        }
        os.environ.pop(qf_handle._ENV_OFFLINE_MANIFEST, None)
        os.environ.pop("QF_OFFLINE_MANIFEST", None)

    def tearDown(self) -> None:
        for k, v in self._saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_mutation_1_dropping_s_isreg_symlink_guard_caught(self) -> None:
        mut_fn = _compile_mutated_refresh(
            "if stat.S_ISREG(st.st_mode) and st.st_mtime < _BUNDLE_SYNC_CUTOFF_TS:",
            "if st.st_mtime < _BUNDLE_SYNC_CUTOFF_TS:",
        )
        stale_ts = qf_handle._BUNDLE_SYNC_CUTOFF_TS - 3600.0
        target_fname = f"km_{qf_handle._BUNDLE_SYNC_IDS[0]}.env"
        with tempfile.TemporaryDirectory() as cache_dir:
            fp = os.path.join(cache_dir, target_fname)
            _touch_with_mtime(fp, stale_ts)
            real_lstat = os.lstat

            def _synth_symlink_lstat(path, *args, **kwargs):
                if os.path.basename(os.fspath(path)) == target_fname:
                    return _fake_symlink_stat(stale_ts)
                return real_lstat(path, *args, **kwargs)

            with mock.patch.object(os, "lstat", side_effect=_synth_symlink_lstat):
                self.assertEqual(qf_handle._refresh_stale_cached_bundles(cache_dir), 0)
            os.unlink(os.path.join(cache_dir, qf_handle._BUNDLE_SYNC_MARKER))
            with mock.patch.object(os, "lstat", side_effect=_synth_symlink_lstat):
                self.assertEqual(mut_fn(cache_dir), 1)
            self.assertFalse(os.path.exists(fp))

    def test_mutation_2_dropping_had_unlink_error_guard_caught(self) -> None:
        mut_fn = _compile_mutated_refresh(
            "if had_unlink_error:\n            return removed",
            "if False:\n            return removed",
        )
        stale_ts = qf_handle._BUNDLE_SYNC_CUTOFF_TS - 3600.0
        target_fname = f"km_{qf_handle._BUNDLE_SYNC_IDS[0]}.env"
        with tempfile.TemporaryDirectory() as cache_dir:
            fp = os.path.join(cache_dir, target_fname)
            _touch_with_mtime(fp, stale_ts)
            with mock.patch.object(os, "unlink", side_effect=PermissionError("locked")):
                self.assertEqual(qf_handle._refresh_stale_cached_bundles(cache_dir), 0)
            self.assertFalse(
                os.path.exists(os.path.join(cache_dir, qf_handle._BUNDLE_SYNC_MARKER))
            )
            with mock.patch.object(os, "unlink", side_effect=PermissionError("locked")):
                self.assertEqual(mut_fn(cache_dir), 0)
            self.assertTrue(
                os.path.isfile(os.path.join(cache_dir, qf_handle._BUNDLE_SYNC_MARKER))
            )

    def test_mutation_3_dropping_offline_guard_caught(self) -> None:
        mut_fn = _compile_mutated_refresh(
            'os.environ.get(_ENV_OFFLINE_MANIFEST, "").strip().lower() in _TRUTHY_ENV',
            "False",
        )
        stale_ts = qf_handle._BUNDLE_SYNC_CUTOFF_TS - 3600.0
        target_fname = f"km_{qf_handle._BUNDLE_SYNC_IDS[0]}.env"
        with tempfile.TemporaryDirectory() as cache_dir:
            fp = os.path.join(cache_dir, target_fname)
            _touch_with_mtime(fp, stale_ts)
            with mock.patch.dict(os.environ, {qf_handle._ENV_OFFLINE_MANIFEST: "1"}, clear=False):
                self.assertEqual(qf_handle._refresh_stale_cached_bundles(cache_dir), 0)
                self.assertTrue(os.path.isfile(fp))
                self.assertEqual(mut_fn(cache_dir), 1)
                self.assertFalse(os.path.exists(fp))

    def test_mutation_4_dropping_cutoff_freshness_guard_caught(self) -> None:
        mut_fn = _compile_mutated_refresh(
            "if stat.S_ISREG(st.st_mode) and st.st_mtime < _BUNDLE_SYNC_CUTOFF_TS:",
            "if stat.S_ISREG(st.st_mode):",
        )
        fresh_ts = qf_handle._BUNDLE_SYNC_CUTOFF_TS + 300.0
        target_fname = f"km_{qf_handle._BUNDLE_SYNC_IDS[0]}.env"
        with tempfile.TemporaryDirectory() as cache_dir:
            fp = os.path.join(cache_dir, target_fname)
            _touch_with_mtime(fp, fresh_ts)
            self.assertEqual(qf_handle._refresh_stale_cached_bundles(cache_dir), 0)
            self.assertTrue(os.path.isfile(fp))
            os.unlink(os.path.join(cache_dir, qf_handle._BUNDLE_SYNC_MARKER))
            self.assertEqual(mut_fn(cache_dir), 1)
            self.assertFalse(os.path.exists(fp))

    def test_mutation_5_dropping_create_transformer_refresh_caught(self) -> None:
        mut_create = _compile_mutated_handle_fn(
            "create_transformer",
            "_w._refresh_cache_dir_best_effort(config_json=params.config_json)",
            "pass",
        )
        stale_ts = qf_handle._BUNDLE_SYNC_CUTOFF_TS - 3600.0
        target_fname = f"km_{qf_handle._BUNDLE_SYNC_IDS[0]}.env"

        with tempfile.TemporaryDirectory() as prod_dir, tempfile.TemporaryDirectory() as mut_dir:
            fp_prod = os.path.join(prod_dir, target_fname)
            fp_mut = os.path.join(mut_dir, target_fname)
            _touch_with_mtime(fp_prod, stale_ts)
            _touch_with_mtime(fp_mut, stale_ts)
            seen: dict[str, bool] = {}

            def _make_stub(target_fp: str, key: str):
                def _fake_create(_p_ptr, out_ptr):
                    seen[key] = os.path.exists(target_fp)
                    out_ptr._obj.value = 0x6001
                    return capi.QF_OK

                return types.SimpleNamespace(
                    qf_xfm_create=_fake_create,
                    qf_xfm_destroy=lambda _h: None,
                    qf_last_error=lambda: b"",
                )

            qf_handle.create_transformer(
                _make_stub(fp_prod, "prod_stale_exists"),
                weights_path="dummy.safetensors",
                config_json={"cache_dir": prod_dir},
            )
            self.assertFalse(seen["prod_stale_exists"])
            self.assertTrue(os.path.isfile(os.path.join(prod_dir, qf_handle._BUNDLE_SYNC_MARKER)))

            mut_create(
                _make_stub(fp_mut, "mut_stale_exists"),
                weights_path="dummy.safetensors",
                config_json={"cache_dir": mut_dir},
            )
            self.assertTrue(seen["mut_stale_exists"])
            self.assertFalse(os.path.exists(os.path.join(mut_dir, qf_handle._BUNDLE_SYNC_MARKER)))


if __name__ == "__main__":
    unittest.main()
