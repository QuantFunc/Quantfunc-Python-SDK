"""Thin zero-shadow facade for the decomposed L0 engine binary installer (quantfunc/native/_installer/)."""

from __future__ import annotations

from ._facade import build_symbol_owner_map, install_facade
from ._installer import (
    atomic_store as _atomic_store,
    binary_inspect as _binary_inspect,
    download as _download,
    manifest as _manifest,
)

__all__ = [
    "ENGINE_COMPAT_VERSION",
    "UpdateInfo",
    "default_engine_dir",
    "validate_https_url",
    "validate_plugin_dir",
    "engine_choice",
    "check_engine_update",
    "install_engine",
    "start_engine_install",
    "engine_install_status",
    "has_ready_so",
    "resolve_so_path",
    "elf_needed",
    "pe_imports",
    "elf_pair_id",
    "pe_pair_id",
    "_WIN_KERNEL_DLL_RE",
    "_discover_windows_kernel_dlls",
    "ACTIVE_REL_DIR_RE",
    "INSTALL_GC_GRACE_SEC",
    "_atomic_replace_with_retry",
    "validate_active_pointer_doc",
    "resolve_active_release_dir",
    "write_active_release_pointer",
    "commit_staging_release",
    "gc_stale_releases",
    "assert_toolchain_compatible",
    "load_engine_manifest",
    "validate_engine_manifest",
    "verify_signed_manifest_envelope",
    "build_manifest_direct_urls",
    "resolve_manifest_release",
    "verify_windows_authenticode",
]

_OWNERS = build_symbol_owner_map(_manifest, _binary_inspect, _atomic_store, _download)
for _alias in ("_m", "_b", "_a", "_d", "_download", "_binary", "_atomic"):
    _OWNERS.pop(_alias, None)
# Ensure cross-imported stdlib/facade constants map cleanly to their canonical owners
for _sym in (
    "ENGINE_COMPAT_VERSION",
    "_IS_WINDOWS",
    "_IS_DARWIN",
    "_BIN_SUBDIR",
    "_LIB_BASENAME",
    "_ENV_ENGINE_DIR",
    "_ENV_SO_OVERRIDE",
    "_ENV_KERNEL_PLUGIN_DIR",
    "_ENV_ENGINE_BASE_URL",
    "_ENV_ENGINE_MIRROR",
    "_ENV_OFFLINE_MANIFEST",
    "_ENV_ALLOW_PRIVATE_MIRROR",
    "_ENV_ENGINE_COMPAT_VERSION",
    "_ENV_ALLOW_UNVERIFIED_TOOLCHAIN",
    "_ENV_AUTO_UPDATE",
    "_ENGINE_PLATFORMS",
    "_ENGINE_PAIR_RE",
    "_ENGINE_MARKER_RE",
    "_ENGINE_STATUS",
    "_ENGINE_STATUS_LOCK",
    "_ENGINE_DEVICE",
    "UpdateInfo",
):
    if hasattr(_manifest, _sym):
        _OWNERS[_sym] = _manifest

install_facade(__name__, _OWNERS, default_owner=_download)
