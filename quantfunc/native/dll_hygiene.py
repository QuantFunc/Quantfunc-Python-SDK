"""L0 OS dynamic library loader hygiene (Windows os.add_dll_directory + POSIX preload guard).

Pure stdlib at import time; checks ``sys.modules.get("torch")`` opportunistically without
forcing an eager ``import torch``.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from typing import Any

_ENV_KERNEL_PLUGIN_DIR = "QF_KERNEL_PLUGIN_DIR"


def should_run_posix_elf_preload(*, is_windows_flag: bool = False) -> bool:
    """Return True iff POSIX ``RTLD_LOCAL`` / ELF ``DT_NEEDED`` preloading should run."""
    return not (bool(is_windows_flag) or os.name == "nt")


def collect_windows_dll_dirs(so_path: str) -> list[str]:
    """Collect canonical existing directories for Windows ``os.add_dll_directory`` registration.

    Includes:
    1. Directory containing the host ``quantfunc.dll`` (``so_dir``).
    2. ``QF_KERNEL_PLUGIN_DIR`` when set and pointing to an existing directory.
    3. ``torch/lib`` (if ``torch`` is imported or importable) and/or ``CUDA_PATH/bin``.
    """
    candidates: list[str] = []
    so_dir = os.path.dirname(os.path.abspath(so_path))
    if so_dir and os.path.isdir(so_dir):
        candidates.append(so_dir)

    env_plugin_dir = os.environ.get(_ENV_KERNEL_PLUGIN_DIR, "").strip()
    if env_plugin_dir and os.path.isdir(env_plugin_dir):
        candidates.append(os.path.abspath(env_plugin_dir))

    torch_mod = sys.modules.get("torch")
    torch_file = getattr(torch_mod, "__file__", None) if torch_mod is not None else None
    if not (isinstance(torch_file, str) and torch_file):
        try:
            spec = importlib.util.find_spec("torch")
            origin = getattr(spec, "origin", None) if spec is not None else None
            if isinstance(origin, str) and origin:
                torch_file = origin
            elif spec is not None and getattr(spec, "submodule_search_locations", None):
                first_loc = next(iter(spec.submodule_search_locations), None)
                if isinstance(first_loc, str) and first_loc:
                    torch_file = os.path.join(first_loc, "__init__.py")
        except Exception:  # noqa: BLE001
            torch_file = None
    if isinstance(torch_file, str) and torch_file:
        torch_lib = os.path.join(os.path.dirname(os.path.abspath(torch_file)), "lib")
        if os.path.isdir(torch_lib):
            candidates.append(torch_lib)

    cuda_path = os.environ.get("CUDA_PATH", "").strip()
    if cuda_path:
        cuda_bin = os.path.join(os.path.abspath(cuda_path), "bin")
        if os.path.isdir(cuda_bin):
            candidates.append(cuda_bin)

    seen: set[str] = set()
    out: list[str] = []
    for d in candidates:
        norm = os.path.normcase(os.path.normpath(d))
        if norm not in seen:
            seen.add(norm)
            out.append(d)
    return out


def register_windows_dll_dirs(
    so_path: str,
    handles_sink: list[Any],
    *,
    is_windows_flag: bool = False,
) -> list[str]:
    """Register canonical DLL search directories on Windows and retain handles in *handles_sink*."""
    add_dll_dir = getattr(os, "add_dll_directory", None)
    if not (bool(is_windows_flag) or os.name == "nt") or add_dll_dir is None:
        return []
    dirs = collect_windows_dll_dirs(so_path)
    registered: list[str] = []
    for d in dirs:
        if d:
            handles_sink.append(add_dll_dir(d))
            registered.append(d)
    return registered


__all__ = [
    "should_run_posix_elf_preload",
    "collect_windows_dll_dirs",
    "register_windows_dll_dirs",
]
