"""CLI engine install/update subcommands."""

from __future__ import annotations

import argparse
import getpass
import importlib
import inspect
import json
import math
import os
import platform
import re
import subprocess
import sys
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

from quantfunc import __version__
from quantfunc.core.config import (
    DEFAULT_SERVER_URL,
    OFFLOAD_MODES,
    PARALLEL_STRATEGIES,
    REFINE_STEP_ANCHORS,
    _atomic_write_config_json,
    _normalize_plugin_promo_code,
    redact_api_key,
)
from quantfunc.native.errors import (
    _CODE_METADATA,
    _DEFAULT_ACCOUNT_URL,
    _DEFAULT_UPGRADE_URL,
    AuthError,
    console_safe,
    is_allowed_guidance_url,
    normalize_guidance_code,
    redact_auth_secrets,
    sanitize_guidance_text,
)

from quantfunc.native.installer import (
    _ENGINE_VERSION_RE,
    _normalize_cuda_major,
    _normalize_mirror,
    _normalize_sm,
    _resolve_dry_run_sources,
    _resolve_engine_sources,
    _validate_device_idx,
    check_engine_update,
    default_engine_dir,
    engine_choice,
    engine_install_status,
    install_engine,
    resolve_so_path,
    validate_https_url,
)


def _lazy_diag():
    from . import diag_cmds
    return diag_cmds


_RAW_KEY_PATTERN = re.compile(r"qf_[0-9a-fA-F]{8,}")

_DEFAULT_PKG_SPEC = "quantfunc @ git+https://github.com/QuantFunc/Quantfunc-Python-SDK.git"

_PKG_EXTRAS = r"(?:all|diffusers|transformers|hf|modelscope|video|serve|vae-fast)"

_PKG_EXTRAS_LIST = rf"\[{_PKG_EXTRAS}(?:,{_PKG_EXTRAS})*\]"

_PKG_VER_CLAUSE = r"(?:==|!=|<=|>=|<|>|~=)\d+(?:\.\d+){0,3}(?:(?:a|b|rc)\d+)?(?:\.post\d+)?(?:\.dev\d+)?"

_PKG_NAME_SPEC_RE = re.compile(
    rf"^quantfunc(?:{_PKG_EXTRAS_LIST})?(?:{_PKG_VER_CLAUSE}(?:,{_PKG_VER_CLAUSE})*)?$",
    re.ASCII,
)

_PKG_GIT_SPEC_RE = re.compile(
    rf"^(?:quantfunc(?:{_PKG_EXTRAS_LIST})? @ )?"
    r"git\+https://github\.com/QuantFunc/Quantfunc-Python-SDK(?:\.git)?"
    r"(?:@([A-Za-z0-9][A-Za-z0-9._/-]{0,127}))?$",
    re.ASCII,
)

_PKG_SHELL_META = frozenset(";|&$()`")

_ENV_UPDATE_PHASE = "_QF_UPDATE_PHASE"

_OPTIONAL_PACKAGES = (
    "diffusers",
    "transformers",
    "accelerate",
    "safetensors",
    "huggingface_hub",
    "modelscope",
)

def _serialize_update_info(info: Any) -> dict[str, Any]:
    if is_dataclass(info):
        return asdict(info)
    if hasattr(info, "_asdict"):
        return dict(info._asdict())
    if isinstance(info, dict):
        return dict(info)
    return {
        key: getattr(info, key)
        for key in (
            "installed_version",
            "latest_version",
            "update_available",
            "up_to_date",
            "status",
            "message",
            "error",
            "engine_dir",
            "pair_name",
            "detail",
            "release_notes_url",
            "required_sdk_version",
            "manifest_source",
        )
        if hasattr(info, key)
    }

def _format_engine_check_text(payload: Mapping[str, Any]) -> str:
    """Render read-only engine version check text without misreporting sdk_update_required as up to date."""
    installed = payload.get("installed_version") or "none"
    latest = payload.get("latest_version") or "unknown"
    avail = bool(payload.get("update_available", False))
    status_code = str(payload.get("status") or "").strip().lower()
    req_sdk = payload.get("required_sdk_version")
    notes_url = payload.get("release_notes_url")
    detail = str(payload.get("detail") or "").strip()

    lines: list[str] = []
    if status_code == "sdk_update_required":
        req_str = f" (requires quantfunc SDK >= {req_sdk})" if req_sdk else ""
        lines.append(
            f"Engine version check: SDK update required{req_str} (installed={installed}, latest={latest})"
        )
        lines.append("  Upgrade SDK first: quantfunc update --upgrade-pkg")
    elif avail or status_code == "update_available":
        lines.append(f"Engine version check: update available (installed={installed}, latest={latest})")
        lines.append("  Apply engine update: quantfunc update --engine-only")
    elif status_code == "local":
        lines.append(f"Engine version check: local override ({detail or 'local library'})")
    elif status_code == "unavailable":
        lines.append(f"Engine version check: unavailable ({detail or 'check unavailable'})")
    else:
        lines.append(f"Engine version check: up to date (installed={installed}, latest={latest})")
    if notes_url:
        lines.append(f"  Release notes: {notes_url}")
    return "\n".join(lines)

def _validate_pkg_spec(spec: str) -> str:
    """Strictly validate ``--pkg-spec`` against the official QuantFunc PEP 508 allowlist."""
    if not isinstance(spec, str) or not spec or spec != spec.strip():
        raise ValueError("Invalid --pkg-spec: must be a non-empty string without leading/trailing whitespace")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in spec):
        raise ValueError("Invalid --pkg-spec: control characters are not allowed")
    if any(ch in _PKG_SHELL_META for ch in spec) or "\\" in spec or ".." in spec:
        raise ValueError(f"Invalid --pkg-spec: disallowed characters in {spec!r}")
    low = spec.lower()
    if "file:" in low or "http:" in low:
        raise ValueError(f"Invalid --pkg-spec: non-HTTPS or file URL rejected in {spec!r}")
    if _PKG_NAME_SPEC_RE.fullmatch(spec):
        return spec
    m_git = _PKG_GIT_SPEC_RE.fullmatch(spec)
    if m_git is not None:
        ref = m_git.group(1)
        if ref is not None and (".." in ref or "//" in ref or ref.endswith("/") or ref.startswith("-")):
            raise ValueError(f"Invalid --pkg-spec git ref: {ref!r}")
        return spec
    raise ValueError(
        f"Disallowed --pkg-spec {spec!r}: only official 'quantfunc[...]' or "
        "'git+https://github.com/QuantFunc/Quantfunc-Python-SDK.git[@ref]' specs are permitted"
    )

def _preflight_update_args(args: argparse.Namespace) -> dict[str, Any]:
    """Validate all update/install CLI arguments before touching filesystem, pip, or network."""
    device_raw = getattr(args, "device", None)
    if device_raw is None:
        device_raw = getattr(args, "device_idx", None)
    dev_idx = _validate_device_idx(device_raw)
    cuda_raw = getattr(args, "cuda", None)
    cuda_major = _normalize_cuda_major(cuda_raw) if cuda_raw is not None else None
    sm_raw = getattr(args, "sm", None)
    sm = _normalize_sm(sm_raw) if sm_raw is not None else None
    version = getattr(args, "version", None)
    if version is not None:
        if not isinstance(version, str) or _ENGINE_VERSION_RE.fullmatch(version.strip()) is None:
            raise ValueError(f"Invalid --version {version!r}: expected X.Y.Z")
        version = version.strip()
    source = str(getattr(args, "source", "auto") or "auto").strip().lower()
    raw_mirror = getattr(args, "mirror", None)
    mirror = _normalize_mirror(raw_mirror)
    base_url = getattr(args, "base_url", None)
    allow_private_mirror = bool(getattr(args, "allow_private_mirror", False))
    source_resolver = _resolve_dry_run_sources if bool(getattr(args, "dry_run", False)) else _resolve_engine_sources
    sources = source_resolver(
        source=source,
        base_url=base_url,
        allow_private_mirror=allow_private_mirror,
        mirror=raw_mirror,
    )
    pkg_spec_raw = getattr(args, "pkg_spec", None)
    upgrade_pkg = bool(getattr(args, "upgrade_pkg", False))
    if upgrade_pkg and (
        bool(getattr(args, "check", False))
        or bool(getattr(args, "dry_run", False))
        or bool(getattr(args, "engine_only", False))
    ):
        raise ValueError("--upgrade-pkg cannot be combined with --check, --dry-run, or --engine-only")
    validated_pkg_spec: str | None = None
    if pkg_spec_raw is not None:
        validated_pkg_spec = _validate_pkg_spec(pkg_spec_raw)
    elif upgrade_pkg:
        validated_pkg_spec = _validate_pkg_spec(_DEFAULT_PKG_SPEC)
    return {
        "device_idx": dev_idx,
        "cuda_major": cuda_major,
        "sm": sm,
        "version": version,
        "source": source,
        "mirror": mirror,
        "base_url": base_url,
        "allow_private_mirror": allow_private_mirror,
        "sources": sources,
        "pkg_spec": validated_pkg_spec,
    }

def _resolve_installed_host_path(
    marker: Mapping[str, Any],
    *,
    device_idx: int | None,
    engine_dir: str | None,
) -> str | None:
    version = marker.get("version")
    gpu_set = marker.get("set")
    cuda = marker.get("cuda")
    host = marker.get("host")
    if version and gpu_set and cuda is not None and host:
        plat_sys = platform.system()
        subdir = "windows" if plat_sys == "Windows" else ("darwin" if plat_sys == "Darwin" else "linux")
        base = str(default_engine_dir(engine_dir) if engine_dir is not None else default_engine_dir())
        candidate = os.path.join(base, subdir, f"{version}-{gpu_set}-cu{cuda}", str(host))
        return os.path.realpath(candidate) if os.path.exists(candidate) else candidate
    try:
        return resolve_so_path(
            device_id=device_idx,
            engine_dir=engine_dir,
            trigger_self_heal=False,
        )
    except Exception:
        return str(host) if host else None

def _emit_install_result(
    res: Any,
    *,
    verb: str,
    as_json: bool,
    device_idx: int | None,
    engine_dir: str | None,
    force: bool | None = None,
) -> None:
    if res is None:
        raw_status = engine_install_status()
        if isinstance(raw_status, tuple) and len(raw_status) >= 2:
            state, detail = str(raw_status[0]), str(raw_status[1])
        else:
            state, detail = "skipped", str(raw_status)
        reason = _lazy_diag()._sanitize_text(detail or state or "local engine override active")
        payload: dict[str, Any] = {
            "status": "skipped",
            "installed": None,
            "version": None,
            "state": state,
            "reason": reason,
        }
        if force is not None:
            payload["force"] = bool(force)
        if as_json:
            print(json.dumps(payload, indent=2, sort_keys=True))
        else:
            print(f"Engine {verb} skipped ({state}): {reason}")
        return

    if isinstance(res, Mapping):
        marker = dict(res)
        version = marker.get("version")
        gpu_set = marker.get("set")
        cuda = marker.get("cuda")
        host_path = _resolve_installed_host_path(
            marker,
            device_idx=device_idx,
            engine_dir=engine_dir,
        )
        payload = {
            "status": "installed",
            "installed": marker,
            "version": version,
            "gpu_set": gpu_set,
            "cuda": cuda,
            "installed_path": host_path,
        }
        if force is not None:
            payload["force"] = bool(force)
        if as_json:
            print(json.dumps(payload, indent=2, sort_keys=True))
        else:
            label = "Engine ready" if verb == "install" else "Engine updated"
            parts = []
            if version is not None:
                parts.append(f"version={version}")
            if gpu_set is not None:
                parts.append(f"set={gpu_set}")
            if cuda is not None:
                parts.append(f"cuda={cuda}")
            if host_path is not None:
                parts.append(f"path={host_path}")
            detail_str = ", ".join(parts) if parts else str(marker)
            print(f"{label}: {detail_str}")
        return

    path_str = os.fspath(res) if isinstance(res, str | os.PathLike) else str(res)
    payload = {
        "status": "installed",
        "installed": path_str,
        "version": None,
        "installed_path": path_str,
    }
    if force is not None:
        payload["force"] = bool(force)
    if as_json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        label = "Engine ready at" if verb == "install" else "Engine updated at"
        print(f"{label}: {path_str}")

def _build_install_result_payload(
    res: Any,
    *,
    device_idx: int | None,
    engine_dir: str | None,
    force: bool | None = None,
) -> dict[str, Any]:
    if res is None:
        raw_status = engine_install_status()
        if isinstance(raw_status, tuple) and len(raw_status) >= 2:
            state, detail = str(raw_status[0]), str(raw_status[1])
        else:
            state, detail = "skipped", str(raw_status)
        reason = _lazy_diag()._sanitize_text(detail or state or "local engine override active")
        payload: dict[str, Any] = {
            "status": "skipped",
            "installed": None,
            "version": None,
            "state": state,
            "reason": reason,
        }
        if force is not None:
            payload["force"] = bool(force)
        return payload

    if isinstance(res, Mapping):
        marker = dict(res)
        version = marker.get("version")
        gpu_set = marker.get("set")
        cuda = marker.get("cuda")
        host_path = _resolve_installed_host_path(
            marker,
            device_idx=device_idx,
            engine_dir=engine_dir,
        )
        payload = {
            "status": "installed",
            "installed": marker,
            "version": version,
            "gpu_set": gpu_set,
            "cuda": cuda,
            "installed_path": host_path,
        }
        if force is not None:
            payload["force"] = bool(force)
        return payload

    path_str = os.fspath(res) if isinstance(res, str | os.PathLike) else str(res)
    payload = {
        "status": "installed",
        "installed": path_str,
        "version": None,
        "installed_path": path_str,
    }
    if force is not None:
        payload["force"] = bool(force)
    return payload

def _format_dry_run_target(choice: tuple[int, int] | None) -> dict[str, Any] | None:
    if choice is None:
        return None
    cuda_major, sm = choice
    return {
        "cuda_major": int(cuda_major),
        "sm": int(sm),
        "cuda": f"cu{int(cuda_major)}",
        "arch": f"sm{int(sm)}",
    }

def _cmd_install_engine(args: argparse.Namespace) -> int:
    try:
        pre = _preflight_update_args(args)
        if getattr(args, "dry_run", False):
            choice = engine_choice(
                device_idx=pre["device_idx"] if pre["device_idx"] is not None else 0,
                cuda_major=pre["cuda_major"],
                sm=pre["sm"],
            )
            dry_payload = {
                "status": "dry_run",
                "target": _format_dry_run_target(choice),
                "version": pre["version"] or "latest",
                "sources": list(pre["sources"]),
                "engine_dir": str(default_engine_dir(args.engine_dir)),
            }
            if bool(getattr(args, "json", False)):
                print(json.dumps(dry_payload, indent=2, sort_keys=True))
            else:
                print(f"Engine install dry-run: {dry_payload}")
            return 0
        install_kw: dict[str, Any] = {
            "device_idx": args.device_idx,
            "force": args.force,
            "engine_dir": args.engine_dir,
            "base_url": args.base_url,
        }
        if pre["version"] is not None:
            install_kw["version"] = pre["version"]
        if pre["source"] != "auto":
            install_kw["source"] = pre["source"]
        if pre["mirror"] is not None:
            install_kw["mirror"] = pre["mirror"]
        if pre["cuda_major"] is not None:
            install_kw["cuda_major"] = pre["cuda_major"]
        if pre["sm"] is not None:
            install_kw["sm"] = pre["sm"]
        if pre["allow_private_mirror"]:
            install_kw["allow_private_mirror"] = True
        installed = install_engine(**install_kw)
    except Exception as exc:
        print(f"Failed to install engine: {_lazy_diag()._sanitize_text(str(exc))}", file=sys.stderr)
        return 1
    _emit_install_result(
        installed,
        verb="install",
        as_json=bool(getattr(args, "json", False)),
        device_idx=args.device_idx,
        engine_dir=args.engine_dir,
    )
    return 0

def _cmd_update_engine(args: argparse.Namespace) -> int:
    try:
        pre = _preflight_update_args(args)
    except Exception as exc:
        print(f"Failed to update engine: {_lazy_diag()._sanitize_text(str(exc))}", file=sys.stderr)
        return 1

    if getattr(args, "dry_run", False):
        try:
            choice = engine_choice(
                device_idx=pre["device_idx"] if pre["device_idx"] is not None else 0,
                cuda_major=pre["cuda_major"],
                sm=pre["sm"],
            )
            target_payload = _format_dry_run_target(choice)
        except Exception as exc:
            print(f"Failed to dry-run engine update: {_lazy_diag()._sanitize_text(str(exc))}", file=sys.stderr)
            return 1
        dry_payload = {
            "status": "dry_run",
            "target": target_payload,
            "version": pre["version"] or "latest",
            "sources": list(pre["sources"]),
            "engine_dir": str(default_engine_dir(args.engine_dir)),
        }
        if args.json:
            print(json.dumps(dry_payload, indent=2, sort_keys=True))
        else:
            print(f"Engine update dry-run: {dry_payload}")
        return 0

    if args.check:
        try:
            check_kw: dict[str, Any] = {
                "device_idx": args.device,
                "engine_dir": args.engine_dir,
                "base_url": args.base_url,
            }
            if pre["version"] is not None:
                check_kw["version"] = pre["version"]
            if pre["source"] != "auto":
                check_kw["source"] = pre["source"]
            if pre["mirror"] is not None:
                check_kw["mirror"] = pre["mirror"]
            if pre["cuda_major"] is not None:
                check_kw["cuda_major"] = pre["cuda_major"]
            if pre["sm"] is not None:
                check_kw["sm"] = pre["sm"]
            if pre["allow_private_mirror"]:
                check_kw["allow_private_mirror"] = True
            info = check_engine_update(**check_kw)
        except Exception as exc:
            print(f"Failed to check engine update: {_lazy_diag()._sanitize_text(str(exc))}", file=sys.stderr)
            return 1
        payload = _serialize_update_info(info)
        if args.json:
            print(json.dumps(payload, indent=2, sort_keys=True))
        else:
            print(_format_engine_check_text(payload))
        return 0

    try:
        install_kw: dict[str, Any] = {
            "device_idx": args.device,
            "force": args.force,
            "engine_dir": args.engine_dir,
            "base_url": args.base_url,
        }
        if pre["version"] is not None:
            install_kw["version"] = pre["version"]
        if pre["source"] != "auto":
            install_kw["source"] = pre["source"]
        if pre["mirror"] is not None:
            install_kw["mirror"] = pre["mirror"]
        if pre["cuda_major"] is not None:
            install_kw["cuda_major"] = pre["cuda_major"]
        if pre["sm"] is not None:
            install_kw["sm"] = pre["sm"]
        if pre["allow_private_mirror"]:
            install_kw["allow_private_mirror"] = True
        installed_res = install_engine(**install_kw)
    except Exception as exc:
        print(f"Failed to update engine: {_lazy_diag()._sanitize_text(str(exc))}", file=sys.stderr)
        return 1

    _emit_install_result(
        installed_res,
        verb="update",
        as_json=bool(args.json),
        device_idx=args.device,
        engine_dir=args.engine_dir,
        force=bool(args.force),
    )
    return 0

def _build_engine_phase_argv(args: argparse.Namespace) -> list[str]:
    argv = [sys.executable, "-m", "quantfunc.cli", "update", "--engine-only"]
    if args.check:
        argv.append("--check")
    if args.dry_run:
        argv.append("--dry-run")
    if args.force:
        argv.append("--force")
    if args.yes:
        argv.append("--yes")
    if args.json:
        argv.append("--json")
    if args.version is not None:
        argv.extend(["--version", str(args.version)])
    if args.source and args.source != "auto":
        argv.extend(["--source", str(args.source)])
    if getattr(args, "mirror", None) and args.mirror != "auto":
        argv.extend(["--mirror", str(args.mirror)])
    if args.cuda is not None:
        argv.extend(["--cuda", str(args.cuda)])
    if args.sm is not None:
        argv.extend(["--sm", str(args.sm)])
    if args.device is not None:
        argv.extend(["--device", str(args.device)])
    if args.engine_dir is not None:
        argv.extend(["--engine-dir", str(args.engine_dir)])
    if args.base_url is not None:
        argv.extend(["--base-url", str(args.base_url)])
    if args.allow_private_mirror:
        argv.append("--allow-private-mirror")
    return argv

def _cmd_update(args: argparse.Namespace) -> int:
    """Explicit manual updater for the native engine and optional SDK package upgrade."""
    mode = "check" if args.check else ("dry_run" if args.dry_run else "update")

    def _emit_error(
        message: str,
        *,
        pkg_payload: dict[str, Any] | None = None,
        engine_payload: dict[str, Any] | None = None,
        exit_code: int = 1,
    ) -> int:
        safe_msg = _lazy_diag()._sanitize_text(message)
        if args.json:
            print(
                json.dumps(
                    {
                        "ok": False,
                        "mode": mode,
                        "pkg_upgrade": pkg_payload,
                        "engine": engine_payload,
                        "error": safe_msg,
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
        else:
            print(f"Update failed: {safe_msg}", file=sys.stderr)
        return exit_code

    try:
        pre = _preflight_update_args(args)
    except ValueError as exc:
        return _emit_error(str(exc), exit_code=2)
    except Exception as exc:
        return _emit_error(str(exc), exit_code=1)

    in_phase2 = os.environ.get(_ENV_UPDATE_PHASE) == "engine"
    pkg_payload: dict[str, Any] | None = None

    if args.upgrade_pkg and not in_phase2:
        pkg_spec = pre["pkg_spec"]
        assert pkg_spec is not None
        pip_cmd = [sys.executable, "-m", "pip", "install", "--upgrade", "--", pkg_spec]
        if args.dry_run or args.check:
            pkg_payload = {
                "ok": True,
                "status": "dry_run" if args.dry_run else "check",
                "pkg_spec": pkg_spec,
                "command": pip_cmd,
            }
        else:
            proc = subprocess.run(
                pip_cmd,
                shell=False,
                capture_output=bool(args.json),
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                err_tail = _lazy_diag()._sanitize_text((proc.stderr or proc.stdout or f"pip exited with code {proc.returncode}").strip())
                return _emit_error(
                    f"SDK package upgrade failed (rc={proc.returncode}): {err_tail}",
                    pkg_payload={
                        "ok": False,
                        "status": "error",
                        "pkg_spec": pkg_spec,
                        "returncode": int(proc.returncode),
                    },
                )
            pkg_payload = {
                "ok": True,
                "status": "upgraded",
                "pkg_spec": pkg_spec,
                "returncode": 0,
            }
            phase2_env = dict(os.environ)
            phase2_env[_ENV_UPDATE_PHASE] = "engine"
            child_argv = _build_engine_phase_argv(args)
            child = subprocess.run(
                child_argv,
                shell=False,
                env=phase2_env,
                capture_output=bool(args.json),
                text=True,
                check=False,
            )
            if args.json:
                child_stdout = (child.stdout or "").strip()
                if child.stderr:
                    print(_lazy_diag()._sanitize_text(child.stderr.rstrip()), file=sys.stderr)
                child_doc: dict[str, Any] | None = None
                try:
                    parsed = json.loads(child_stdout) if child_stdout else None
                    if isinstance(parsed, dict):
                        child_doc = parsed
                except ValueError:
                    child_doc = None
                if child_doc is not None:
                    engine_sub = child_doc.get("engine")
                    child_err = child_doc.get("error")
                    ok_val = bool(child.returncode == 0 and child_doc.get("ok", child.returncode == 0))
                else:
                    engine_sub = None
                    child_err = _lazy_diag()._sanitize_text(
                        child_stdout or f"engine update phase exited with code {child.returncode}"
                    ) if child.returncode != 0 else None
                    ok_val = child.returncode == 0
                print(
                    json.dumps(
                        {
                            "ok": ok_val,
                            "mode": mode,
                            "pkg_upgrade": pkg_payload,
                            "engine": engine_sub,
                            "error": child_err,
                        },
                        indent=2,
                        sort_keys=True,
                    )
                )
            return int(child.returncode)

    # Phase 2 / direct --engine-only execution
    if args.dry_run:
        try:
            choice = engine_choice(
                device_idx=pre["device_idx"] if pre["device_idx"] is not None else 0,
                cuda_major=pre["cuda_major"],
                sm=pre["sm"],
            )
            target_payload = _format_dry_run_target(choice)
        except Exception as exc:
            return _emit_error(str(exc), pkg_payload=pkg_payload)
        engine_payload: dict[str, Any] = {
            "status": "dry_run",
            "target": target_payload,
            "version": pre["version"] or "latest",
            "sources": list(pre["sources"]),
            "engine_dir": str(default_engine_dir(args.engine_dir)),
        }
        if args.json:
            print(
                json.dumps(
                    {
                        "ok": True,
                        "mode": mode,
                        "pkg_upgrade": pkg_payload,
                        "engine": engine_payload,
                        "error": None,
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
        else:
            print(
                f"QuantFunc update dry-run: target={engine_payload['target']}, "
                f"version={engine_payload['version']}, sources={engine_payload['sources']}"
            )
        return 0

    if args.check:
        try:
            info = check_engine_update(
                device_idx=pre["device_idx"],
                engine_dir=args.engine_dir,
                base_url=pre["base_url"],
                source=pre["source"],
                mirror=pre["mirror"],
                version=pre["version"],
                cuda_major=pre["cuda_major"],
                sm=pre["sm"],
                allow_private_mirror=pre["allow_private_mirror"],
            )
        except Exception as exc:
            return _emit_error(str(exc), pkg_payload=pkg_payload)
        engine_payload = _serialize_update_info(info)
        if args.json:
            print(
                json.dumps(
                    {
                        "ok": True,
                        "mode": mode,
                        "pkg_upgrade": pkg_payload,
                        "engine": engine_payload,
                        "error": None,
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
        else:
            print(_format_engine_check_text(engine_payload))
        return 0

    try:
        installed_res = install_engine(
            device_idx=pre["device_idx"],
            force=args.force,
            engine_dir=args.engine_dir,
            base_url=pre["base_url"],
            version=pre["version"],
            source=pre["source"],
            mirror=pre["mirror"],
            cuda_major=pre["cuda_major"],
            sm=pre["sm"],
            allow_private_mirror=pre["allow_private_mirror"],
        )
    except Exception as exc:
        return _emit_error(str(exc), pkg_payload=pkg_payload)

    engine_payload = _build_install_result_payload(
        installed_res,
        device_idx=pre["device_idx"],
        engine_dir=args.engine_dir,
        force=bool(args.force),
    )
    if args.json:
        print(
            json.dumps(
                {
                    "ok": True,
                    "mode": mode,
                    "pkg_upgrade": pkg_payload,
                    "engine": engine_payload,
                    "error": None,
                },
                indent=2,
                sort_keys=True,
            )
        )
    else:
        _emit_install_result(
            installed_res,
            verb="update",
            as_json=False,
            device_idx=pre["device_idx"],
            engine_dir=args.engine_dir,
            force=bool(args.force),
        )
    return 0
