"""Command-line interface facade for the QuantFunc Python SDK over ``quantfunc._cli``."""

from __future__ import annotations

from quantfunc._cli import (
    convert_cmds as _convert_cmds,
    diag_cmds as _diag_cmds,
    engine_cmds as _engine_cmds,
    serve_cmds as _serve_cmds,
)
from quantfunc._cli.convert_cmds import *  # noqa: F403
from quantfunc._cli.diag_cmds import *  # noqa: F403
from quantfunc._cli.engine_cmds import *  # noqa: F403
from quantfunc._cli.serve_cmds import *  # noqa: F403
from quantfunc.native._facade import build_symbol_owner_map, install_facade

__all__ = ["build_parser", "main"]

_SUBMODULES = (_engine_cmds, _convert_cmds, _diag_cmds, _serve_cmds)
_SYMBOL_OWNERS = build_symbol_owner_map(*_SUBMODULES)
# Pin monkeypatched symbols to their exact runtime consumer submodules.
for _sym in (
    "install_engine",
    "check_engine_update",
    "engine_choice",
    "engine_install_status",
    "default_engine_dir",
    "resolve_so_path",
    "validate_https_url",
    "_resolve_dry_run_sources",
    "_resolve_engine_sources",
    "_ENGINE_VERSION_RE",
    "_normalize_cuda_major",
    "_normalize_mirror",
    "_normalize_sm",
    "_validate_device_idx",
):
    _SYMBOL_OWNERS[_sym] = _engine_cmds
_SYMBOL_OWNERS["convert_lora_file"] = _convert_cmds
for _sym in (
    "load_lib",
    "has_native_license_tier_api",
    "has_native_vae_api",
    "has_native_vae_encode_api",
    "device_supports_native_bf16",
    "resolve_effective_engine_version",
    "sanitize_device_id",
    "compute_machine_gpu_uuid",
    "_loader_probe_machine_gpu_uuid",
    "_normalize_gpu_uuid",
    "_UUID_CANON_RE",
    "estimate_vram",
    "get_license_tier_info",
    "make_create_params",
    "_post_license_json",
    "_probe_machine_gpu_uuid",
    "resolve_auth",
    "save_api_key",
    "validate_api_key",
    "default_config_path",
    "list_registered_models",
):
    _SYMBOL_OWNERS[_sym] = _diag_cmds
_SYMBOL_OWNERS["validate_refine_options"] = _serve_cmds

install_facade(__name__, _SYMBOL_OWNERS, default_owner=_serve_cmds)

if __name__ == "__main__":
    raise SystemExit(_serve_cmds.main())
