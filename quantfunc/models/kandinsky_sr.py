"""L2 QuantFunc Kandinsky ImageSR 2.0 (4B / Flash 2B) and Kandinsky 6.0 Video SR 2.0 wrappers.

Obeys the strict 5-layer SDK DAG (imports only L0 native, L1 core, L2 models), keeps zero
top-level optional-dependency imports, and avoids hardcoded geometry integer literals in
arithmetic expressions.
"""

from __future__ import annotations

import contextlib
import ctypes
import json
import logging
import math
import os
import re
import stat
import struct
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from quantfunc.core import checkpoint as _ckpt
from quantfunc.core import config as _cfg
from quantfunc.core.registry import register_model
from quantfunc.models import vsr as _mvsr
from quantfunc.native import capi as _capi
from quantfunc.native import errors as _errors
from quantfunc.native import handle as _handle
from quantfunc.native import loader as _loader

logger = logging.getLogger(__name__)

VALID_IMAGESR_VARIANTS: tuple[str, ...] = ("auto", "base_4b", "flash_2b")
VALID_KANDINSKY_LU_SCALES: tuple[int, ...] = (2, 4)

_MAX_COMPANION_JSON_BYTES: int = 1 << 16  # 64 KiB
_DIM5 = ctypes.c_int32 * 5

# Strict independent whitelist for qf_upscaler_create config_json (zero DiT key leakage).
KANDINSKY_UPSCALER_CONFIG_ALLOWLIST: frozenset[str] = frozenset(
    {"offload_mode", "vram_budget_mb", "target_scale", "parallel", "license_path"}
)


def _reject_nonfinite_json(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {token!r} is forbidden in scheduler_config.json")


def _extract_tensor_shapes(hdr: Mapping[str, Any]) -> tuple[list[str], dict[str, list[int]]]:
    keys: list[str] = []
    shapes: dict[str, list[int]] = {}
    for k, entry in hdr.items():
        if k == "__metadata__" or not isinstance(entry, Mapping):
            continue
        ks = str(k)
        keys.append(ks)
        shp = entry.get("shape")
        if isinstance(shp, list) and all(isinstance(d, int) and not isinstance(d, bool) for d in shp):
            shapes[ks] = [int(d) for d in shp]
    return keys, shapes


def _sniff_strict(path: str | os.PathLike[str]) -> dict[str, Any]:
    return _ckpt.sniff_safetensors_header(
        path,
        follow_symlinks=False,
        max_header_bytes=_mvsr.MAX_SAFETENSORS_HEADER_BYTES,
        validate_offsets=True,
    )


def _match_hint(key: str, hints: Sequence[str]) -> bool:
    for raw_h in hints:
        h = raw_h.strip(".")
        if not h:
            continue
        if key == h or key.startswith(f"{h}.") or key.endswith(f".{h}") or f".{h}." in key:
            return True
    return False


def _read_companion_scheduler_config(
    dit_path: str | os.PathLike[str],
    defaults: Mapping[str, Any],
) -> dict[str, Any]:
    """Safely read optional companion ``scheduler_config.json`` (non-symlink, <= 64 KiB, finite JSON)."""
    out = dict(defaults)
    base = Path(os.path.abspath(os.path.expanduser(os.fspath(dit_path))))
    dit_dir = base if base.is_dir() else base.parent
    candidates = (
        dit_dir / "scheduler_config.json",
        dit_dir.parent / "scheduler" / "scheduler_config.json",
    )
    use_dir_fd = hasattr(os, "O_DIRECTORY") and (os.open in getattr(os, "supports_dir_fd", ()))
    for cand in candidates:
        parent_str = os.fspath(cand.parent)
        cand_str = os.fspath(cand)
        if cand.parent != dit_dir:
            if not os.path.lexists(parent_str):
                continue
            plst = os.lstat(parent_str)
            if stat.S_ISLNK(plst.st_mode) or _ckpt.is_reparse_point(plst) or not stat.S_ISDIR(plst.st_mode):
                raise ValueError(f"Companion scheduler directory must be a non-symlink directory: {parent_str!r}")
        if not os.path.lexists(cand_str):
            continue
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
        if use_dir_fd:
            dir_flags = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0)
            try:
                dir_fd = os.open(parent_str, dir_flags)
            except OSError as exc:
                raise ValueError(
                    f"Companion scheduler directory must be a non-symlink directory: {parent_str!r}"
                ) from exc
            try:
                lst = os.lstat(cand.name, dir_fd=dir_fd)
                if stat.S_ISLNK(lst.st_mode) or _ckpt.is_reparse_point(lst) or not stat.S_ISREG(lst.st_mode):
                    raise ValueError(f"Companion scheduler_config.json must be a regular non-symlink file: {cand_str!r}")
                if lst.st_size > _MAX_COMPANION_JSON_BYTES:
                    raise ValueError(
                        f"Companion scheduler_config.json exceeds {_MAX_COMPANION_JSON_BYTES} bytes: {cand_str!r}"
                    )
                fd = os.open(cand.name, flags, dir_fd=dir_fd)
            finally:
                os.close(dir_fd)
        else:
            lst = os.lstat(cand_str)
            if stat.S_ISLNK(lst.st_mode) or _ckpt.is_reparse_point(lst) or not stat.S_ISREG(lst.st_mode):
                raise ValueError(f"Companion scheduler_config.json must be a regular non-symlink file: {cand_str!r}")
            if lst.st_size > _MAX_COMPANION_JSON_BYTES:
                raise ValueError(
                    f"Companion scheduler_config.json exceeds {_MAX_COMPANION_JSON_BYTES} bytes: {cand_str!r}"
                )
            fd = os.open(cand_str, flags)
        try:
            with os.fdopen(fd, "rb") as fh:
                fd = -1
                raw = fh.read(_MAX_COMPANION_JSON_BYTES + 1)
        finally:
            if fd >= 0:
                os.close(fd)
        if len(raw) > _MAX_COMPANION_JSON_BYTES:
            raise ValueError(
                f"Companion scheduler_config.json exceeds {_MAX_COMPANION_JSON_BYTES} bytes: {cand_str!r}"
            )
        try:
            doc = json.loads(raw.decode("utf-8"), parse_constant=_reject_nonfinite_json)
        except ValueError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"Invalid companion scheduler_config.json at {cand_str!r}: {exc}") from exc
        if not isinstance(doc, dict):
            raise ValueError(f"Companion scheduler_config.json must be a JSON object: {cand_str!r}")
        if "shift" in doc:
            shift_val = _mvsr.validate_finite_range(
                doc["shift"], "scheduler_config.shift", 0.0, 1000.0, strict_lo=True
            )
            try:
                shift_f32 = struct.unpack("<f", struct.pack("<f", float(shift_val)))[0]
            except OverflowError as exc:
                raise ValueError(f"scheduler_config.shift overflows float32: {shift_val!r}") from exc
            if not math.isfinite(shift_f32) or shift_f32 <= 0.0:
                raise ValueError(
                    f"scheduler_config.shift underflows to 0 in float32: {shift_val!r}"
                )
            out["shift"] = shift_val
        if "eps" in doc:
            eps_val = _mvsr.validate_finite_range(doc["eps"], "scheduler_config.eps", 0.0, 1.0, strict_lo=True)
            if eps_val >= 1.0:
                raise ValueError(f"scheduler_config.eps must be strictly < 1.0, got {eps_val!r}")
            eps_f32 = float(ctypes.c_float(float(eps_val)).value)
            if not math.isfinite(eps_f32) or eps_f32 <= 0.0:
                raise ValueError(
                    f"scheduler_config.eps underflows to 0 in float32: {eps_val!r}"
                )
            out["eps"] = eps_val
        if "final_step_size_scale" in doc:
            out["final_step_size_scale"] = _mvsr.validate_finite_range(
                doc["final_step_size_scale"],
                "scheduler_config.final_step_size_scale",
                0.0,
                1.0,
                strict_lo=True,
            )
        if "num_policy_substeps" in doc:
            nps = doc["num_policy_substeps"]
            if isinstance(nps, bool) or not isinstance(nps, int) or not (1 <= nps <= 4096):
                raise ValueError(f"scheduler_config.num_policy_substeps must be an int in [1, 4096], got {nps!r}")
            out["num_policy_substeps"] = int(nps)
        if "nfe" in doc:
            nfe = doc["nfe"]
            if isinstance(nfe, bool) or not isinstance(nfe, int) or not (1 <= nfe <= 16):
                raise ValueError(f"scheduler_config.nfe must be an int in [1, 16], got {nfe!r}")
            out["nfe"] = int(nfe)
        return out
    return out


def _validate_flux1_kl2d_vae_header(vae_path: str | os.PathLike[str], expected_z_ch: int) -> None:
    hdr = _sniff_strict(vae_path)
    keys, shapes = _extract_tensor_shapes(hdr)
    if not keys:
        raise ValueError(f"Empty FLUX.1 VAE safetensors header: {os.fspath(vae_path)!r}")
    if any(_match_hint(k, ("quant_conv", "post_quant_conv")) for k in keys):
        raise ValueError(
            f"Unsupported VAE at {os.fspath(vae_path)!r}: Kandinsky ImageSR 2.0 requires FLUX.1 16ch AutoencoderKL "
            "(no quant_conv/post_quant_conv)"
        )
    enc_w = shapes.get("encoder.conv_in.weight") or shapes.get("encoder.conv_in.conv.weight")
    dec_w = shapes.get("decoder.conv_in.weight") or shapes.get("decoder.conv_in.conv.weight")
    if enc_w is None or dec_w is None:
        raise ValueError(
            f"Invalid FLUX.1 VAE checkpoint {os.fspath(vae_path)!r}: "
            "missing required encoder.conv_in.weight or decoder.conv_in.weight tensor"
        )
    if len(dec_w) < 2 or dec_w[1] != expected_z_ch:
        raise ValueError(
            f"FLUX.1 VAE latent channel mismatch in {os.fspath(vae_path)!r}: "
            f"expected {expected_z_ch}, got {dec_w[1] if len(dec_w) >= 2 else dec_w}"
        )


def _validate_kvae_3d_header(vae_path: str | os.PathLike[str], expected_z_ch: int) -> None:
    hdr = _sniff_strict(vae_path)
    keys, shapes = _extract_tensor_shapes(hdr)
    if not keys:
        raise ValueError(f"Empty KVAE-3D safetensors header: {os.fspath(vae_path)!r}")
    dec_w = shapes.get("decoder.conv_in.conv.weight") or shapes.get("decoder.conv_in.weight")
    if dec_w is None:
        raise ValueError(
            f"Invalid KVAE-3D checkpoint {os.fspath(vae_path)!r}: missing decoder.conv_in weight"
        )
    if len(dec_w) < 2 or dec_w[1] != expected_z_ch:
        raise ValueError(
            f"KVAE-3D latent channel mismatch in {os.fspath(vae_path)!r}: "
            f"expected z_channels={expected_z_ch}, got {dec_w[1] if len(dec_w) >= 2 else dec_w}"
        )
    has_spade = (
        any(_match_hint(k, ("conv_y",)) and k.endswith(".weight") for k in keys)
        and any(_match_hint(k, ("conv_b",)) and k.endswith(".weight") for k in keys)
    )
    if not has_spade:
        raise ValueError(
            f"Invalid KVAE-3D checkpoint {os.fspath(vae_path)!r}: missing CachedSpatialNorm3D (conv_y/conv_b) weights"
        )


def _validate_kandinsky_lu_header(
    lu_path: str | os.PathLike[str],
    expected_z_ch: int,
) -> frozenset[int]:
    hdr = _sniff_strict(lu_path)
    keys, shapes = _extract_tensor_shapes(hdr)
    if not keys:
        raise ValueError(f"Empty Kandinsky3D LatentUpscaler safetensors header: {os.fspath(lu_path)!r}")

    groups: dict[str, list[str]] = {}
    for k in keys:
        if k.startswith("_models."):
            parts = k.split(".", 2)
            prefix = f"{parts[0]}.{parts[1]}" if len(parts) >= 2 else "_models"
        else:
            prefix = ""
        groups.setdefault(prefix, []).append(k)

    scales: set[int] = set()
    for _prefix, gkeys in groups.items():
        has_x2 = any(_match_hint(k, ("x2_branch", "mid_input_proj")) for k in gkeys)
        has_x4 = any(_match_hint(k, ("upsample_2",)) for k in gkeys) and not has_x2
        if not (has_x2 or has_x4):
            continue
        in_proj_keys = [
            k
            for k in gkeys
            if (k.endswith("input_proj.0.weight") or k.endswith("mid_input_proj.0.weight")) and k in shapes
        ]
        if not in_proj_keys:
            raise ValueError(
                f"Invalid Kandinsky3D LatentUpscaler checkpoint {os.fspath(lu_path)!r}: "
                f"branch {_prefix or 'root'!r} is missing required input_proj.0.weight / mid_input_proj.0.weight"
            )
        for k in in_proj_keys:
            shp = shapes[k]
            if len(shp) < 2 or shp[1] != expected_z_ch:
                raise ValueError(
                    f"Kandinsky3D LatentUpscaler channel mismatch at {k!r}: "
                    f"expected in_channels={expected_z_ch}, got {shp}"
                )
        if has_x2:
            scales.add(2)
        if has_x4:
            scales.add(4)

    if not scales:
        raise ValueError(
            f"Unrecognized Kandinsky3D LatentUpscaler checkpoint {os.fspath(lu_path)!r}: "
            "no valid 2x or 4x branch signature found"
        )
    return frozenset(scales)


def validate_kandinsky_imagesr_checkpoint(
    path: str | os.PathLike[str],
    *,
    vae_path: str | os.PathLike[str] | None = None,
    variant: str = "auto",
) -> dict[str, Any]:
    """Fail-closed safetensors header & variant validator for Kandinsky ImageSR 2.0 (4B / Flash 2B)."""
    if not isinstance(variant, str) or variant not in VALID_IMAGESR_VARIANTS:
        raise ValueError(f"variant must be one of {VALID_IMAGESR_VARIANTS}, got {variant!r}")
    meta, _, vcfg = _mvsr.load_vsr_preset("kandinsky_imagesr")
    hdr = _sniff_strict(path)
    keys, shapes = _extract_tensor_shapes(hdr)
    if not keys:
        raise ValueError(f"Empty safetensors header in {os.fspath(path)!r}")

    for k in keys:
        if meta.exclude_tensor_hints and _match_hint(k, meta.exclude_tensor_hints):
            raise ValueError(
                f"Cross-family checkpoint mismatch in {os.path.basename(os.fspath(path))!r}: "
                f"tensor {k!r} is excluded for 'kandinsky_imagesr'"
            )
    for req in meta.required_tensor_hints:
        if not any(_match_hint(k, (req,)) for k in keys):
            raise ValueError(
                f"Checkpoint {os.path.basename(os.fspath(path))!r} is missing required "
                f"'kandinsky_imagesr' tensor signature {req!r}"
            )

    baked_timesteps = tuple(float(t) for t in vcfg["baked_timesteps"])
    expected_t_rows = len(baked_timesteps)
    te_keys = [k for k in keys if _match_hint(k, ("time_embed_table",))]
    for te_k in te_keys:
        te_shp = shapes.get(te_k)
        if not isinstance(te_shp, list) or len(te_shp) < 1 or int(te_shp[0]) != expected_t_rows:
            raise ValueError(
                f"Kandinsky ImageSR {te_k!r} row count mismatch in {os.path.basename(os.fspath(path))!r}: "
                f"expected {expected_t_rows} rows to match baked_timesteps, got shape {te_shp!r}"
            )

    has_flash = any(
        k == "bridge.weight" or k == "bridge_bias" or ".self_attention.qkv." in k
        for k in keys
    )
    has_base = any(".self_attention.to_query." in k for k in keys)
    if has_flash:
        detected = "flash_2b"
    elif has_base:
        detected = "base_4b"
    else:
        raise ValueError(
            f"Unrecognized Kandinsky ImageSR checkpoint variant in {os.path.basename(os.fspath(path))!r}: "
            "missing both Flash 2B (bridge/qkv) and Base 4B (self_attention.to_query) structural anchors"
        )

    if variant != "auto" and variant != detected:
        raise ValueError(
            f"Requested Kandinsky ImageSR variant={variant!r} conflicts with checkpoint variant={detected!r} "
            f"({os.path.basename(os.fspath(path))!r})"
        )

    if vae_path is not None:
        _validate_flux1_kl2d_vae_header(vae_path, int(vcfg["latent_channels"]))

    return {
        "arch": "kandinsky_imagesr",
        "variant": detected,
        "tensor_count": len(keys),
        "baked_timesteps": baked_timesteps,
    }


def validate_kandinsky_vsr_checkpoint(
    path: str | os.PathLike[str],
    *,
    vae_path: str | os.PathLike[str] | None = None,
    latent_upscaler_path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Fail-closed safetensors header, companion JSON, KVAE-3D, and LU validator for Kandinsky 6.0 VSR 2.0."""
    meta, raw_preset, vcfg = _mvsr.load_vsr_preset("kandinsky_vsr")
    hdr = _sniff_strict(path)
    keys, shapes = _extract_tensor_shapes(hdr)
    if not keys:
        raise ValueError(f"Empty safetensors header in {os.fspath(path)!r}")

    for k in keys:
        if meta.exclude_tensor_hints and _match_hint(k, meta.exclude_tensor_hints):
            raise ValueError(
                f"Cross-family checkpoint mismatch in {os.path.basename(os.fspath(path))!r}: "
                f"tensor {k!r} is excluded for 'kandinsky_vsr'"
            )
    for req in meta.required_tensor_hints:
        if not any(_match_hint(k, (req,)) for k in keys):
            raise ValueError(
                f"Checkpoint {os.path.basename(os.fspath(path))!r} is missing required "
                f"'kandinsky_vsr' tensor signature {req!r}"
            )

    expected_in_ch = int(vcfg["visual_cond_in_channels"])
    in_w = shapes.get("visual_embeddings.in_layer.weight")
    if in_w is None or len(in_w) < 2 or in_w[1] != expected_in_ch:
        raise ValueError(
            f"Kandinsky VSR checkpoint {os.path.basename(os.fspath(path))!r} is missing or has invalid "
            f"visual_embeddings.in_layer.weight: expected dim[1]={expected_in_ch}, got {in_w}"
        )

    piflow_out_ch = int(vcfg["piflow_out_channels"])
    teacher_out_ch = int(vcfg["teacher_out_channels"])
    out_w = shapes.get("out_layer.out_layer.weight")
    if out_w is None:
        raise ValueError(
            f"Kandinsky VSR checkpoint {os.path.basename(os.fspath(path))!r} is missing required "
            "out_layer.out_layer.weight tensor"
        )
    if len(out_w) < 2 or out_w[0] not in (piflow_out_ch, teacher_out_ch):
        raise ValueError(
            f"Kandinsky VSR out_layer.out_layer.weight dim[0] must be {piflow_out_ch} (distilled) "
            f"or {teacher_out_ch} (teacher), got {out_w}"
        )
    out_ch = int(out_w[0])

    if out_ch == piflow_out_ch:
        mode = "distilled"
        n_grid = int(vcfg["piflow_n_grid"])
    else:
        mode = "teacher"
        n_grid = 1

    default_sampling = dict(raw_preset.get("sampling_settings") or {})
    default_sampling.setdefault("shift", float(vcfg["piflow_shift"]))
    default_sampling.setdefault("nfe", int(vcfg["piflow_nfe"]))
    default_sampling.setdefault("eps", float(vcfg["piflow_eps"]))
    default_sampling.setdefault("final_step_size_scale", float(vcfg["piflow_final_step_size_scale"]))
    default_sampling.setdefault("num_policy_substeps", int(vcfg["piflow_num_policy_substeps"]))
    sampling_settings = _read_companion_scheduler_config(path, default_sampling)

    expected_z_ch = int(vcfg["latent_channels"])
    if vae_path is not None:
        _validate_kvae_3d_header(vae_path, expected_z_ch)

    avail_lu_scales: frozenset[int] = frozenset()
    if latent_upscaler_path is not None:
        avail_lu_scales = _validate_kandinsky_lu_header(latent_upscaler_path, expected_z_ch)

    return {
        "arch": "kandinsky_vsr",
        "mode": mode,
        "n_grid": n_grid,
        "out_channels": out_ch,
        "sampling_settings": sampling_settings,
        "available_lu_scales": avail_lu_scales,
        "tensor_count": len(keys),
    }


def _reject_if_symlink(path: Path | str, *, role: str) -> None:
    if os.path.islink(os.fspath(path)):
        raise ValueError(f"Refusing symlink {role} path: {os.fspath(path)!r}")


def _resolve_bundle_file(
    base: Path,
    candidates: Sequence[str],
    *,
    role: str,
) -> str | None:
    _reject_if_symlink(base, role=f"{role} directory")
    for rel in candidates:
        parts = Path(rel).parts
        cur = base
        for part in parts[:-1]:
            cur = cur / part
            if os.path.islink(os.fspath(cur)):
                raise ValueError(f"Refusing symlink {role} subdirectory: {os.fspath(cur)!r}")
        cand = base / rel
        if os.path.lexists(os.fspath(cand)):
            _reject_if_symlink(cand, role=role)
            return os.fspath(cand)
    return None


def _qf_dtype(dtype: Any) -> int:
    from quantfunc.models.base import _torch_dtype_to_qf  # noqa: PLC0415

    return _torch_dtype_to_qf(dtype)


def _tensor_nbytes(tensor: Any) -> int:
    try:
        return max(0, int(tensor.numel()) * int(tensor.element_size()))
    except Exception:  # noqa: BLE001
        return 0


_NATIVE_STATUS_RE = re.compile(r"\bstatus\s*(?:=|\s)\s*(\d+)\b")
_NATIVE_OOM_STATUS_RE = re.compile(rf"\(status(?:\s+|=){_capi.QF_ERR_OOM}\)|\bqf_err_oom\b")


def _validate_optional_config_arch(
    config: Mapping[str, Any] | None,
    *,
    expected_arch: str,
) -> None:
    if config is None:
        return
    if not isinstance(config, Mapping):
        raise TypeError(f"config must be a mapping or None, got {type(config).__name__}")
    for key in ("arch", "model_arch"):
        val = config.get(key)
        if val is None:
            continue
        if not isinstance(val, str) or val.strip().lower() != expected_arch:
            raise ValueError(
                f"config[{key!r}]={val!r} does not match expected architecture {expected_arch!r}"
            )


def _is_cuda_oom_error(exc: BaseException, torch_mod: Any = None) -> bool:
    """Return True strictly for CUDA / Accelerator / native QF_ERR_OOM errors."""
    for attr in ("status_code", "status", "qf_status"):
        st = getattr(exc, attr, None)
        if isinstance(st, int) and not isinstance(st, bool):
            return st == _capi.QF_ERR_OOM
    if isinstance(exc, _errors.OutOfMemoryError):
        return True
    seen_mods: list[Any] = []
    for mod in (torch_mod, sys.modules.get("torch")):
        if mod is None or any(mod is prev for prev in seen_mods):
            continue
        seen_mods.append(mod)
        cuda_oom = getattr(getattr(mod, "cuda", None), "OutOfMemoryError", None)
        if isinstance(cuda_oom, type) and issubclass(cuda_oom, BaseException) and isinstance(exc, cuda_oom):
            return True
        accel_err = getattr(mod, "AcceleratorError", None)
        if (
            isinstance(accel_err, type)
            and issubclass(accel_err, BaseException)
            and isinstance(exc, accel_err)
        ):
            msg = str(exc).lower()
            m_status = _NATIVE_STATUS_RE.search(msg)
            if m_status is not None and int(m_status.group(1)) != _capi.QF_ERR_OOM:
                return False
            if "out of memory" in msg:
                return True
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        m_status = _NATIVE_STATUS_RE.search(msg)
        if m_status is not None and int(m_status.group(1)) != _capi.QF_ERR_OOM:
            return False
        return (
            "out of memory" in msg
            or "cublas_status_alloc_failed" in msg
            or "cudaerrormemoryallocation" in msg
            or bool(_NATIVE_OOM_STATUS_RE.search(msg))
        )
    return False


def _empty_cuda_cache_best_effort(torch_mod: Any, device: Any) -> None:
    cuda_mod = getattr(torch_mod, "cuda", None)
    empty_fn = getattr(cuda_mod, "empty_cache", None) if cuda_mod is not None else None
    if not callable(empty_fn):
        return
    try:
        dev_ctx = getattr(cuda_mod, "device", None)
        is_init = getattr(cuda_mod, "is_initialized", None)
        use_ctx = (
            callable(dev_ctx)
            and getattr(device, "type", None) == "cuda"
            and (not callable(is_init) or bool(is_init()))
        )
        if use_ctx:
            with dev_ctx(device):
                empty_fn()
        else:
            empty_fn()
    except Exception as exc:  # noqa: BLE001
        logger.debug("Best-effort CUDA empty_cache failed: %s", exc)


def _soft_offload_peer(
    lib: Any,
    kind: str,
    target: Any,
    *,
    device: Any = None,
    torch_mod: Any = None,
) -> bool:
    return _mvsr._soft_offload_peer_keep_backup(
        lib,
        kind,
        target,
        device=device,
        torch_mod=torch_mod,
        keep_backup=False,
    )


def _force_reclaim_stage_cuda(
    lib: Any,
    *,
    peer_handles: Sequence[tuple[str, Any]],
    device: Any,
    torch_mod: Any,
) -> bool:
    offloaded = False
    for kind, target in peer_handles:
        if _soft_offload_peer(lib, kind, target, device=device, torch_mod=torch_mod):
            offloaded = True
    _empty_cuda_cache_best_effort(torch_mod, device)
    return offloaded


_soft_offload_peer_keep_backup = _mvsr._soft_offload_peer_keep_backup


def _ensure_stage_cuda_headroom(
    lib: Any,
    *,
    peer_handles: Sequence[tuple[str, Any]],
    device: Any,
    min_bytes: int,
    torch_mod: Any,
    dit_ctx: Any = None,
    dit_resident_bytes: int | None = None,
    dit_ws_bytes: int = 0,
    vram_budget_mb: int = 0,
    extra_peers: Sequence[tuple[str, Any]] = (),
    soft_keep_backup: bool = False,
) -> bool:
    """Ensure free CUDA VRAM & DiT/peer coexistence before staging/session_begin (single probe)."""
    return _mvsr.ensure_stage_cuda_headroom(
        lib,
        peer_handles=peer_handles,
        device=device,
        min_bytes=min_bytes,
        torch_mod=torch_mod,
        dit_ctx=dit_ctx,
        dit_resident_bytes=dit_resident_bytes,
        dit_ws_bytes=dit_ws_bytes,
        vram_budget_mb=vram_budget_mb,
        extra_peers=extra_peers,
        soft_keep_backup=soft_keep_backup,
        empty_cache_fn=_empty_cuda_cache_best_effort,
        legacy_offload_fn=lambda l, k, t, device=None: _soft_offload_peer(
            l, k, t, device=device, torch_mod=torch_mod
        ),
    )


def _run_with_stage_oom_retry(
    op: Callable[[], Any],
    *,
    lib: Any,
    peer_handles: Sequence[tuple[str, Any]],
    device: Any,
    torch_mod: Any,
) -> Any:
    """Run a PyTorch CUDA staging op with 1-shot peer-offload + empty_cache retry on CUDA OOM."""
    if getattr(device, "type", None) != "cuda":
        return op()
    try:
        return op()
    except BaseException as exc:
        if not _is_cuda_oom_error(exc, torch_mod):
            raise
    _force_reclaim_stage_cuda(lib, peer_handles=peer_handles, device=device, torch_mod=torch_mod)
    return op()


def _eval_stage_math_with_cpu_fallback(
    tensor: Any,
    calc_fn: Callable[[Any], Any],
    *,
    lib: Any,
    peer_handles: Sequence[tuple[str, Any]],
    torch_mod: Any,
) -> Any:
    """Run elementwise stage math on CUDA with 1-shot OOM reclaim retry, then safe CPU fallback."""
    dev = tensor.device
    if getattr(dev, "type", None) != "cuda":
        return calc_fn(tensor)
    try:
        return calc_fn(tensor)
    except BaseException as exc:
        if not _is_cuda_oom_error(exc, torch_mod):
            raise
    _force_reclaim_stage_cuda(lib, peer_handles=peer_handles, device=dev, torch_mod=torch_mod)
    try:
        return calc_fn(tensor)
    except BaseException as exc:
        if not _is_cuda_oom_error(exc, torch_mod):
            raise
    return calc_fn(tensor.to(device="cpu"))


def _finalize_step_output(
    out_buf: Any,
    orig_dev: Any,
    *,
    lib: Any,
    peer_handles: Sequence[tuple[str, Any]],
    torch_mod: Any,
) -> Any:
    if out_buf.device != orig_dev and getattr(orig_dev, "type", None) == "cpu":
        return out_buf.to(device=orig_dev).float()
    out_f32 = _eval_stage_math_with_cpu_fallback(
        out_buf,
        lambda t: t.float(),
        lib=lib,
        peer_handles=peer_handles,
        torch_mod=torch_mod,
    )
    if out_f32.device == orig_dev or getattr(out_f32.device, "type", None) == "cpu":
        return out_f32
    return out_f32.to(device=orig_dev)


def _resolve_vae_stage_devices(handle_ctx: Any, orig_dev: Any, torch_mod: Any) -> tuple[Any, Any]:
    """Return ``(headroom_dev, io_dev)`` honoring handle ``device_id`` (e.g. ``devices=[1]``)."""
    raw_id = getattr(handle_ctx, "device_id", None)
    if not (isinstance(raw_id, int) and not isinstance(raw_id, bool) and raw_id >= 0):
        return orig_dev, orig_dev
    dev_ctor = getattr(torch_mod, "device", None)
    if not callable(dev_ctor):
        import torch as _real_torch  # noqa: PLC0415

        dev_ctor = _real_torch.device
    target_cuda = dev_ctor("cuda", int(raw_id))
    if getattr(orig_dev, "type", None) == "cuda":
        return target_cuda, target_cuda
    cuda_mod = getattr(torch_mod, "cuda", None)
    is_avail = getattr(cuda_mod, "is_available", None) if cuda_mod is not None else None
    if callable(is_avail) and bool(is_avail()):
        return target_cuda, orig_dev
    return orig_dev, orig_dev


def _native_vae_encode_5d(
    vae_ctx: Any,
    pixels_bthwc: Any,
    *,
    c_lat: int,
    t_lat: int,
    h_lat: int,
    w_lat: int,
    scaling_factor: float,
    shift_factor: float = 0.0,
    lib: Any = None,
    peer_handles: Sequence[tuple[str, Any]] = (),
    torch_mod: Any,
) -> Any:
    """Encode ``[1, T, H, W, 3]`` RGB ``[0, 1]`` pixels via ``qf_vae_encode`` without native norm."""
    if vae_ctx is None:
        raise RuntimeError("Native VAE handle is not initialized")
    orig_dev = pixels_bthwc.device
    headroom_dev, io_dev = _resolve_vae_stage_devices(vae_ctx, orig_dev, torch_mod)
    elem_sz = int(pixels_bthwc.element_size())
    out_bytes = int(c_lat) * int(t_lat) * int(h_lat) * int(w_lat) * elem_sz
    _ensure_stage_cuda_headroom(
        lib,
        peer_handles=peer_handles,
        device=headroom_dev,
        min_bytes=_tensor_nbytes(pixels_bthwc) + out_bytes,
        torch_mod=torch_mod,
    )

    def _stage_io() -> tuple[Any, Any]:
        p_src = pixels_bthwc if pixels_bthwc.device == io_dev else pixels_bthwc.to(device=io_dev)
        p_buf = p_src.contiguous()
        l_buf = torch_mod.empty((1, c_lat, t_lat, h_lat, w_lat), device=io_dev, dtype=p_buf.dtype)
        return p_buf, l_buf

    pix, out_lat = _run_with_stage_oom_retry(
        _stage_io,
        lib=lib,
        peer_handles=peer_handles,
        device=io_dev,
        torch_mod=torch_mod,
    )
    qf_dt = _qf_dtype(pix.dtype)
    flags = 0
    if pix.device.type == "cpu":
        flags |= _capi.QF_VAE_ENC_FLAG_PIXELS_IS_HOST | _capi.QF_VAE_ENC_FLAG_OUTPUT_IS_HOST
    vae_ctx.encode(
        pixels_ptr=int(pix.data_ptr()),
        latent_out_ptr=int(out_lat.data_ptr()),
        latent_out_capacity=int(out_lat.numel()) * int(out_lat.element_size()),
        dims=(1, int(pix.shape[1]), int(pix.shape[2]), int(pix.shape[3]), int(pix.shape[4])),
        pixels_dtype=qf_dt,
        out_dtype=qf_dt,
        in_layout=_capi.QF_VAE_LAYOUT_BTHWC,
        color_space=_capi.QF_VAE_COLOR_RGB_01,
        flags=flags,
        producer_stream=_mvsr._current_cuda_stream_ptr(io_dev, torch_mod),
    )
    del pix
    sf = float(shift_factor)
    sc = float(scaling_factor)
    res = _eval_stage_math_with_cpu_fallback(
        out_lat,
        (lambda t: (t.float() - sf) * sc) if sf != 0.0 else (lambda t: t.float() * sc),
        lib=lib,
        peer_handles=peer_handles,
        torch_mod=torch_mod,
    )
    if getattr(res.device, "type", None) == "cuda" and res.device != orig_dev:
        return _finalize_step_output(
            res,
            orig_dev,
            lib=lib,
            peer_handles=peer_handles,
            torch_mod=torch_mod,
        )
    return res


def _native_vae_decode_5d(
    vae_ctx: Any,
    latent_bcthw: Any,
    *,
    out_t: int,
    out_h: int,
    out_w: int,
    scaling_factor: float,
    shift_factor: float = 0.0,
    lib: Any = None,
    peer_handles: Sequence[tuple[str, Any]] = (),
    torch_mod: Any,
) -> Any:
    """Decode scaled ``[1, C, T_lat, H_lat, W_lat]`` latent via ``qf_vae_decode`` without native denorm."""
    if vae_ctx is None:
        raise RuntimeError("Native VAE handle is not initialized")
    orig_dev = latent_bcthw.device
    headroom_dev, io_dev = _resolve_vae_stage_devices(vae_ctx, orig_dev, torch_mod)
    elem_sz = int(latent_bcthw.element_size())
    out_bytes = int(out_t) * int(out_h) * int(out_w) * 3 * elem_sz
    _ensure_stage_cuda_headroom(
        lib,
        peer_handles=peer_handles,
        device=headroom_dev,
        min_bytes=_tensor_nbytes(latent_bcthw) + out_bytes,
        torch_mod=torch_mod,
    )
    sc = float(scaling_factor)
    sf = float(shift_factor)
    target_dtype = latent_bcthw.dtype

    def _unscale(t: Any) -> Any:
        f = t.float() / sc
        if sf != 0.0:
            f = f + sf
        return f.to(dtype=target_dtype).contiguous()

    scaled = _eval_stage_math_with_cpu_fallback(
        latent_bcthw,
        _unscale,
        lib=lib,
        peer_handles=peer_handles,
        torch_mod=torch_mod,
    )
    eff_io_dev = io_dev if getattr(scaled.device, "type", None) == "cuda" else scaled.device

    def _stage_dec() -> tuple[Any, Any]:
        s_buf = scaled if scaled.device == eff_io_dev else scaled.to(device=eff_io_dev).contiguous()
        o_buf = torch_mod.empty((1, out_t, out_h, out_w, 3), device=eff_io_dev, dtype=s_buf.dtype)
        return s_buf, o_buf

    scaled_io, out_rgb = _run_with_stage_oom_retry(
        _stage_dec,
        lib=lib,
        peer_handles=peer_handles,
        device=eff_io_dev,
        torch_mod=torch_mod,
    )
    del scaled
    qf_dt = _qf_dtype(scaled_io.dtype)
    dp = vae_ctx.new_decode_params()
    dp.struct_size = ctypes.sizeof(_capi.QFVaeDecodeParams)
    dp.latent_in = int(scaled_io.data_ptr())
    dp.pixels_out = int(out_rgb.data_ptr())
    dp.pixels_out_capacity = int(out_rgb.numel()) * int(out_rgb.element_size())
    dp.dims = _DIM5(*(int(d) for d in scaled_io.shape))
    dp.latent_dtype = qf_dt
    dp.out_dtype = qf_dt
    dp.out_layout = _capi.QF_VAE_LAYOUT_BTHWC
    dp.color_space = _capi.QF_VAE_COLOR_RGB_01
    flags = 0
    if scaled_io.device.type == "cpu":
        flags |= _capi.QF_VAE_FLAG_LATENT_IS_HOST | _capi.QF_VAE_FLAG_OUTPUT_IS_HOST
    dp.flags = flags
    stream_ptr = _mvsr._current_cuda_stream_ptr(scaled_io.device, torch_mod)
    if stream_ptr and hasattr(dp, "producer_stream"):
        dp.producer_stream = stream_ptr
    vae_ctx.decode(dp)
    del scaled_io
    res = _eval_stage_math_with_cpu_fallback(
        out_rgb,
        lambda t: t.float(),
        lib=lib,
        peer_handles=peer_handles,
        torch_mod=torch_mod,
    )
    if getattr(res.device, "type", None) == "cuda" and res.device != orig_dev:
        return _finalize_step_output(
            res,
            orig_dev,
            lib=lib,
            peer_handles=peer_handles,
            torch_mod=torch_mod,
        )
    return res


@register_model(
    "kandinsky_imagesr",
    pipeline_classes=("QuantFuncKandinskyImageSRPipeline",),
    transformer_classes=("QuantFuncKandinskyImageSRTransformer",),
    file_hints=("*kandinsky*imagesr*", "*kandinsky*image_sr*", "*kandinsky*image-sr*"),
    engine_arch="kandinsky_imagesr",
    supports_vae_path=True,
)
class QuantFuncKandinskyImageSRTransformer(_mvsr.QuantFuncVsrTransformerBase):
    """L2 Kandinsky ImageSR 2.0 (Base 4B & Flash 2B) native transformer + FLUX.1 VAE wrapper."""

    arch = "kandinsky_imagesr"
    _native_ctx_attrs: tuple[str, ...] = ("_xfm_ctx", "_vae_ctx")

    def __init__(
        self,
        *,
        dit_path: str | os.PathLike[str],
        vae_path: str | os.PathLike[str],
        variant: str = "auto",
        attention_backend: str = "auto",
        offload_mode: str = "auto",
        vram_budget_mb: int = 0,
        parallel_config: Any = None,
        license_path: str | os.PathLike[str] | None = None,
        api_key: str | None = None,
        cache_dir: str | os.PathLike[str] | None = None,
        auth: _cfg.AuthConfig | str | None = None,
        lib: Any = None,
        sm_probe: Callable[[int], int | None] | None = None,
        device_count_probe: Callable[[], int | None] | None = None,
        _auto_load_lib: bool = True,
        _prevalidated: Mapping[str, Any] | None = None,
    ) -> None:
        info = (
            dict(_prevalidated)
            if _prevalidated is not None
            else validate_kandinsky_imagesr_checkpoint(dit_path, vae_path=vae_path, variant=variant)
        )
        self.variant: str = str(info["variant"])
        self.baked_timesteps: tuple[float, ...] = tuple(info["baked_timesteps"])
        super().__init__(
            dit_path=os.fspath(dit_path),
            vae_path=os.fspath(vae_path),
            attention_backend=attention_backend,
            offload_mode=offload_mode,
            vram_budget_mb=vram_budget_mb,
            parallel_config=parallel_config,
            license_path=license_path,
            api_key=api_key,
            cache_dir=cache_dir,
            auth=auth,
            lib=lib,
            sm_probe=sm_probe,
            device_count_probe=device_count_probe,
            _auto_load_lib=_auto_load_lib,
        )

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | os.PathLike[str],
        *,
        config: Mapping[str, Any] | None = None,
        vae_path: str | os.PathLike[str] | None = None,
        variant: str = "auto",
        **kwargs: Any,
    ) -> QuantFuncKandinskyImageSRTransformer:
        raw_path = Path(os.path.expanduser(os.fspath(pretrained_model_name_or_path)))
        _reject_if_symlink(raw_path, role="checkpoint")
        _validate_optional_config_arch(config, expected_arch=cls.arch)
        if raw_path.is_dir():
            dit_file = _resolve_bundle_file(
                raw_path,
                (
                    "transformer/diffusion_pytorch_model.safetensors",
                    "diffusion_pytorch_model.safetensors",
                ),
                role="transformer",
            )
            if dit_file is None:
                raise FileNotFoundError(f"No Kandinsky ImageSR DiT safetensors found in {raw_path}")
            eff_vae = os.fspath(vae_path) if vae_path is not None else _resolve_bundle_file(
                raw_path,
                ("vae/diffusion_pytorch_model.safetensors", "vae.safetensors"),
                role="vae",
            )
        else:
            dit_file = os.fspath(raw_path)
            eff_vae = os.fspath(vae_path) if vae_path is not None else None

        # Always run strict first-probe header check before rejecting missing vae_path.
        info = validate_kandinsky_imagesr_checkpoint(dit_file, vae_path=eff_vae, variant=variant)
        if eff_vae is None:
            raise ValueError(
                "QuantFuncKandinskyImageSRTransformer.from_pretrained requires vae_path= "
                "(FLUX.1 16ch AutoencoderKL safetensors)"
            )
        return cls(dit_path=dit_file, vae_path=eff_vae, variant=variant, _prevalidated=info, **kwargs)

    def encode_image_latent(self, pixels_bthwc: Any, *, torch_mod: Any = None) -> Any:
        if torch_mod is None:
            import torch as torch_mod  # noqa: PLC0415
        self._ensure_native_handles(need_vae=True)
        s_scale = int(self.vsr_config["spatial_scale"])
        c_lat = int(self.vsr_config["latent_channels"])
        h_px, w_px = int(pixels_bthwc.shape[2]), int(pixels_bthwc.shape[3])
        return _native_vae_encode_5d(
            self._vae_ctx,
            pixels_bthwc,
            c_lat=c_lat,
            t_lat=1,
            h_lat=h_px // s_scale,
            w_lat=w_px // s_scale,
            scaling_factor=float(self.vsr_config["vae_scaling_factor"]),
            shift_factor=float(self.vsr_config.get("vae_shift_factor", 0.0)),
            lib=self._lib,
            peer_handles=(("xfm", self._xfm_ctx),),
            torch_mod=torch_mod,
        )

    def decode_image_latent(self, latent_bcthw: Any, *, torch_mod: Any = None) -> Any:
        if torch_mod is None:
            import torch as torch_mod  # noqa: PLC0415
        self._ensure_native_handles(need_vae=True)
        s_scale = int(self.vsr_config["spatial_scale"])
        h_lat, w_lat = int(latent_bcthw.shape[3]), int(latent_bcthw.shape[4])
        return _native_vae_decode_5d(
            self._vae_ctx,
            latent_bcthw,
            out_t=1,
            out_h=h_lat * s_scale,
            out_w=w_lat * s_scale,
            scaling_factor=float(self.vsr_config["vae_scaling_factor"]),
            shift_factor=float(self.vsr_config.get("vae_shift_factor", 0.0)),
            lib=self._lib,
            peer_handles=(("xfm", self._xfm_ctx),),
            torch_mod=torch_mod,
        )

    def begin_dit_session(
        self,
        *,
        width_px: int,
        height_px: int,
        num_steps: int,
        dtype: Any,
        device: Any = None,
        torch_mod: Any = None,
    ) -> None:
        """Open a reusable Kandinsky ImageSR DiT session across Phase-2 spatial tiles."""
        if torch_mod is None:
            import torch as torch_mod  # noqa: PLC0415
        self._ensure_native_handles(need_xfm=True)
        if self._xfm_ctx is None:
            raise RuntimeError("Native ImageSR transformer handle is not initialized")
        if isinstance(num_steps, bool) or not isinstance(num_steps, int) or num_steps < 1:
            raise ValueError(f"ImageSR begin_dit_session requires num_steps >= 1, got {num_steps!r}")
        qf_dt = _qf_dtype(dtype)
        req_dev = device if device is not None else torch_mod.device("cpu")
        step_dev = _mvsr._resolve_vsr_step_device(self._lib, self._xfm_ctx, req_dev, torch_mod)
        s_scale = int(self.vsr_config["spatial_scale"])
        c_lat = int(self.vsr_config["latent_channels"])
        elem_sz = int(getattr(dtype, "itemsize", 4) or 4)
        est_bytes = max(0, int(height_px) // s_scale) * max(0, int(width_px) // s_scale) * c_lat * elem_sz * 2
        dit_ws = max(0, int(getattr(self._xfm_ctx, "capacity_bytes", 0) or 0))
        _ensure_stage_cuda_headroom(
            self._lib,
            peer_handles=(("vae", self._vae_ctx),),
            device=step_dev,
            min_bytes=est_bytes,
            torch_mod=torch_mod,
            dit_ctx=self._xfm_ctx,
            dit_ws_bytes=dit_ws,
            vram_budget_mb=self.vram_budget_mb,
            soft_keep_backup=(dit_ws > 0),
        )
        stream_ptr = _mvsr._current_cuda_stream_ptr(step_dev, torch_mod)
        self._xfm_ctx.session_begin(
            width=int(width_px),
            height=int(height_px),
            num_steps=int(num_steps),
            max_context_dims=(0, 0, 0),
            cond_dtype=qf_dt,
            options_dict=None,
            producer_stream=stream_ptr,
        )

    def end_dit_session(self) -> None:
        """Close the active Kandinsky ImageSR DiT session if open."""
        if self._xfm_ctx is None:
            return
        end_if_open = getattr(self._xfm_ctx, "end_session_if_open", None)
        if callable(end_if_open):
            res = end_if_open()
            if isinstance(res, tuple) and len(res) >= 2 and bool(res[0]) and not bool(res[1]):
                raise RuntimeError(
                    f"Failed to end active Kandinsky ImageSR DiT session{_loader.last_error_detail(self._lib)}"
                )
        else:
            self._xfm_ctx.session_end()

    @contextlib.contextmanager
    def dit_session(
        self,
        *,
        width_px: int,
        height_px: int,
        num_steps: int,
        dtype: Any,
        device: Any = None,
        torch_mod: Any = None,
    ) -> Iterator[None]:
        """Context manager hoisting an ImageSR DiT session across multiple tiles."""
        self.begin_dit_session(
            width_px=width_px,
            height_px=height_px,
            num_steps=num_steps,
            dtype=dtype,
            device=device,
            torch_mod=torch_mod,
        )
        exc_raised = False
        try:
            yield
        except BaseException:
            exc_raised = True
            raise
        finally:
            try:
                self.end_dit_session()
            except Exception:  # noqa: BLE001
                if not exc_raised:
                    raise

    def step_dit(
        self,
        latent_bcthw: Any,
        *,
        timestep: float,
        step_index: int = 0,
        total_steps: int = 1,
        reuse_session: bool = False,
        torch_mod: Any = None,
    ) -> Any:
        """Run one ImageSR DiT velocity step, optionally reusing an already-open hoisted session."""
        if torch_mod is None:
            import torch as torch_mod  # noqa: PLC0415
        self._ensure_native_handles(need_xfm=True)
        if self._xfm_ctx is None:
            raise RuntimeError("Native ImageSR transformer handle is not initialized")
        if latent_bcthw.ndim != 5 or int(latent_bcthw.shape[0]) != 1 or int(latent_bcthw.shape[2]) != 1:
            raise ValueError(
                f"ImageSR predict_velocity expects [1, C, 1, H_lat, W_lat], got {tuple(latent_bcthw.shape)}"
            )
        c_lat = int(self.vsr_config["latent_channels"])
        if int(latent_bcthw.shape[1]) != c_lat:
            raise ValueError(f"ImageSR latent channels must be {c_lat}, got {int(latent_bcthw.shape[1])}")
        if isinstance(total_steps, bool) or not isinstance(total_steps, int) or total_steps < 1:
            raise ValueError(f"ImageSR total_steps must be >= 1, got {total_steps!r}")
        if isinstance(step_index, bool) or not isinstance(step_index, int) or not (0 <= step_index < total_steps):
            raise ValueError(
                f"ImageSR step_index={step_index!r} out of bounds for total_steps={total_steps!r}"
            )
        s_scale = int(self.vsr_config["spatial_scale"])
        h_lat, w_lat = int(latent_bcthw.shape[3]), int(latent_bcthw.shape[4])
        orig_dev = latent_bcthw.device
        step_dev = _mvsr._resolve_vsr_step_device(self._lib, self._xfm_ctx, orig_dev, torch_mod)
        peers = (("vae", self._vae_ctx),)
        if not reuse_session:
            dit_ws = max(0, int(getattr(self._xfm_ctx, "capacity_bytes", 0) or 0))
            _ensure_stage_cuda_headroom(
                self._lib,
                peer_handles=peers,
                device=step_dev,
                min_bytes=_tensor_nbytes(latent_bcthw) * 2,
                torch_mod=torch_mod,
                dit_ctx=self._xfm_ctx,
                dit_ws_bytes=dit_ws,
                vram_budget_mb=self.vram_budget_mb,
                soft_keep_backup=(dit_ws > 0),
            )

        def _stage_dit() -> tuple[Any, Any]:
            l_buf = latent_bcthw.to(device=step_dev).contiguous()
            v_buf = torch_mod.empty_like(l_buf)
            return l_buf, v_buf

        lat, vel_out = _run_with_stage_oom_retry(
            _stage_dit,
            lib=self._lib,
            peer_handles=peers,
            device=step_dev,
            torch_mod=torch_mod,
        )
        qf_dt = _qf_dtype(lat.dtype)
        stream_ptr = _mvsr._current_cuda_stream_ptr(step_dev, torch_mod)
        sp = _capi.QFStepParams()
        ctypes.memset(ctypes.byref(sp), 0, ctypes.sizeof(sp))
        sp.struct_size = ctypes.sizeof(_capi.QFStepParams)
        sp.latent_in = int(lat.data_ptr())
        sp.velocity_out = int(vel_out.data_ptr())
        sp.velocity_out_capacity = int(vel_out.numel()) * int(vel_out.element_size())
        sp.dims = _DIM5(1, c_lat, 1, h_lat, w_lat)
        sp.dtype = qf_dt
        sp.sigma = float(timestep)
        sp.step_index = int(step_index)
        sp.total_steps = int(total_steps)
        sp.producer_stream = stream_ptr
        if reuse_session:
            self._xfm_ctx.step(sp)
            del lat
        else:
            self._xfm_ctx.session_begin(
                width=w_lat * s_scale,
                height=h_lat * s_scale,
                num_steps=int(total_steps),
                max_context_dims=(0, 0, 0),
                cond_dtype=qf_dt,
                options_dict=None,
                producer_stream=stream_ptr,
            )
            try:
                self._xfm_ctx.step(sp)
                del lat
            finally:
                self._xfm_ctx.session_end()
        return _finalize_step_output(
            vel_out,
            orig_dev,
            lib=self._lib,
            peer_handles=peers,
            torch_mod=torch_mod,
        )

    def predict_velocity(
        self,
        latent_bcthw: Any,
        *,
        timestep: float,
        step_index: int = 0,
        total_steps: int = 1,
        reuse_session: bool = False,
        torch_mod: Any = None,
    ) -> Any:
        return self.step_dit(
            latent_bcthw,
            timestep=timestep,
            step_index=step_index,
            total_steps=total_steps,
            reuse_session=reuse_session,
            torch_mod=torch_mod,
        )

    def reclaim_idle_cuda(self, *, device: Any, torch_mod: Any = None) -> bool:
        """Soft-offload idle native handles on ``device`` and release cached CUDA blocks."""
        if torch_mod is None:
            import torch as torch_mod  # noqa: PLC0415
        if getattr(device, "type", None) != "cuda":
            return False
        return _force_reclaim_stage_cuda(
            self._lib,
            peer_handles=(("vae", self._vae_ctx), ("xfm", self._xfm_ctx)),
            device=device,
            torch_mod=torch_mod,
        )

    def apply_color_fix(
        self,
        src_frames: Any,
        ref_frames: Any,
        *,
        mode: str,
        luminance_weight: float,
        fidelity_blend: float,
        wavelet_levels: int,
        strict_dilations: bool = True,
        native_wavelet_min_side: int | None = None,
        use_native: bool = True,
        torch_mod: Any = None,
    ) -> Any:
        return _mvsr.apply_vsr_color_fix_streaming(
            src_frames,
            ref_frames,
            mode=mode,
            luminance_weight=luminance_weight,
            fidelity_blend=fidelity_blend,
            wavelet_levels=wavelet_levels,
            strict_dilations=strict_dilations,
            native_wavelet_min_side=native_wavelet_min_side,
            use_native=use_native,
            lib=self._lib,
            vae_ctx=self._vae_ctx,
            xfm_ctx=self._xfm_ctx,
            torch_mod=torch_mod,
        )


@register_model(
    "kandinsky_vsr",
    pipeline_classes=("QuantFuncKandinskyVideoSRPipeline",),
    transformer_classes=("QuantFuncKandinskyVideoSRTransformer",),
    file_hints=("*kandinsky*vsr*", "*kandinsky*video_sr*", "*kandinsky*video-sr*"),
    engine_arch="kandinsky_vsr",
    supports_vae_path=True,
)
class QuantFuncKandinskyVideoSRTransformer(_mvsr.QuantFuncVsrTransformerBase):
    """L2 Kandinsky 6.0 Video SR 2.0 native transformer + KVAE-3D + optional Kandinsky3D LU wrapper."""

    arch = "kandinsky_vsr"
    _native_ctx_attrs: tuple[str, ...] = ("_xfm_ctx", "_vae_ctx", "_upscaler_ctx")

    def __init__(
        self,
        *,
        dit_path: str | os.PathLike[str],
        vae_path: str | os.PathLike[str],
        latent_upscaler_path: str | os.PathLike[str] | None = None,
        attention_backend: str = "auto",
        offload_mode: str = "auto",
        vram_budget_mb: int = 0,
        parallel_config: Any = None,
        license_path: str | os.PathLike[str] | None = None,
        api_key: str | None = None,
        cache_dir: str | os.PathLike[str] | None = None,
        auth: _cfg.AuthConfig | str | None = None,
        lib: Any = None,
        sm_probe: Callable[[int], int | None] | None = None,
        device_count_probe: Callable[[], int | None] | None = None,
        _auto_load_lib: bool = True,
        _prevalidated: Mapping[str, Any] | None = None,
    ) -> None:
        norm_lu = _mvsr.normalize_vsr_optional_artifact_path(latent_upscaler_path)
        info = (
            dict(_prevalidated)
            if _prevalidated is not None
            else validate_kandinsky_vsr_checkpoint(
                dit_path,
                vae_path=vae_path,
                latent_upscaler_path=norm_lu,
            )
        )
        self.mode: str = str(info["mode"])
        self.n_grid: int = int(info["n_grid"])
        self.out_channels: int = int(info["out_channels"])
        self.sampling_settings: dict[str, Any] = dict(info["sampling_settings"])
        self.latent_upscaler_path: str | None = norm_lu
        self.available_lu_scales: frozenset[int] = frozenset(info["available_lu_scales"])
        self._upscaler_ctx: Any = None

        super().__init__(
            dit_path=os.fspath(dit_path),
            vae_path=os.fspath(vae_path),
            attention_backend=attention_backend,
            offload_mode=offload_mode,
            vram_budget_mb=vram_budget_mb,
            parallel_config=parallel_config,
            license_path=license_path,
            api_key=api_key,
            cache_dir=cache_dir,
            auth=auth,
            lib=lib,
            sm_probe=sm_probe,
            device_count_probe=device_count_probe,
            _auto_load_lib=_auto_load_lib,
        )

        if self._lib is not None and self.latent_upscaler_path is not None:
            try:
                self._create_upscaler_handle()
            except BaseException:
                self.close()
                raise

    def _create_upscaler_handle(self) -> Any:
        if self._lib is None or self.latent_upscaler_path is None:
            return None
        lu_cfg: dict[str, Any] = {
            "offload_mode": self.offload_mode,
            "vram_budget_mb": self.vram_budget_mb,
            "target_scale": "auto",
        }
        lu_dev = self._primary_device
        if self._parallel_obj is not None:
            lu_par = self._parallel_obj.to_wire_dict(role="vae")
            if lu_par is not None:
                lu_cfg["parallel"] = lu_par
                lu_devs = lu_par.get("devices")
                if isinstance(lu_devs, list | tuple) and lu_devs:
                    lu_dev = int(lu_devs[0])
        if self.license_path is not None:
            lu_cfg["license_path"] = self.license_path
        extra_lu_keys = set(lu_cfg.keys()) - KANDINSKY_UPSCALER_CONFIG_ALLOWLIST
        if extra_lu_keys:
            raise ValueError(f"Disallowed upscaler config_json key(s): {sorted(extra_lu_keys)}")
        ctx = _handle.NativeUpscalerHandle.create(
            self._lib,
            weights_path=self.latent_upscaler_path,
            device_id=lu_dev,
            config_json=lu_cfg,
        )
        self._upscaler_ctx = ctx
        return ctx

    def _ensure_upscaler_handle(self) -> None:
        if getattr(self, "_closed", False):
            return
        if self._lib is None or self.latent_upscaler_path is None:
            return
        released = bool(getattr(self, "_released_for_reload", False))
        up_dead = (self._upscaler_ctx is None and released) or (
            self._upscaler_ctx is not None and _mvsr._is_native_ctx_dead(self._upscaler_ctx)
        )
        if not up_dead:
            return
        _cfg.sync_native_auth_config(self._lib, self._resolve_live_auth(), device_id=self._primary_device)
        self._upscaler_ctx = None
        self._create_upscaler_handle()

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | os.PathLike[str],
        *,
        config: Mapping[str, Any] | None = None,
        vae_path: str | os.PathLike[str] | None = None,
        latent_upscaler_path: str | os.PathLike[str] | None = None,
        **kwargs: Any,
    ) -> QuantFuncKandinskyVideoSRTransformer:
        raw_path = Path(os.path.expanduser(os.fspath(pretrained_model_name_or_path)))
        _reject_if_symlink(raw_path, role="checkpoint")
        _validate_optional_config_arch(config, expected_arch=cls.arch)
        if raw_path.is_dir():
            dit_file = _resolve_bundle_file(
                raw_path,
                (
                    "transformer/diffusion_pytorch_model.safetensors",
                    "diffusion_pytorch_model.safetensors",
                ),
                role="transformer",
            )
            if dit_file is None:
                raise FileNotFoundError(f"No Kandinsky VSR DiT safetensors found in {raw_path}")
            eff_vae = os.fspath(vae_path) if vae_path is not None else _resolve_bundle_file(
                raw_path,
                ("vae/diffusion_pytorch_model.safetensors", "vae.safetensors"),
                role="vae",
            )
            eff_lu = (
                os.fspath(latent_upscaler_path)
                if latent_upscaler_path is not None
                else _resolve_bundle_file(
                    raw_path,
                    ("latent_upscaler/diffusion_pytorch_model.safetensors",),
                    role="latent_upscaler",
                )
            )
        else:
            dit_file = os.fspath(raw_path)
            eff_vae = os.fspath(vae_path) if vae_path is not None else None
            eff_lu = os.fspath(latent_upscaler_path) if latent_upscaler_path is not None else None

        info = validate_kandinsky_vsr_checkpoint(dit_file, vae_path=eff_vae, latent_upscaler_path=eff_lu)
        if eff_vae is None:
            raise ValueError(
                "QuantFuncKandinskyVideoSRTransformer.from_pretrained requires vae_path= "
                "(KVAE-3D 64ch safetensors)"
            )
        return cls(
            dit_path=dit_file,
            vae_path=eff_vae,
            latent_upscaler_path=eff_lu,
            _prevalidated=info,
            **kwargs,
        )

    def has_latent_upscaler_route(self, runtime: Any = None) -> bool:
        """Return True if the Latent Upscaler route is loaded or transparently reloadable."""
        if self._upscaler_ctx is not None:
            return True
        return bool(
            self._released_for_reload
            and self.latent_upscaler_path is not None
            and (self._lib is not None or getattr(runtime, "lib", None) is not None)
        )

    def encode_video_latent(self, pixels_bthwc: Any, *, torch_mod: Any = None) -> Any:
        if torch_mod is None:
            import torch as torch_mod  # noqa: PLC0415
        self._ensure_native_handles(need_vae=True)
        s_scale = int(self.vsr_config["spatial_scale"])
        t_scale = int(self.vsr_config["temporal_scale"])
        c_lat = int(self.vsr_config["latent_channels"])
        f_px, h_px, w_px = int(pixels_bthwc.shape[1]), int(pixels_bthwc.shape[2]), int(pixels_bthwc.shape[3])
        t_lat = 1 if f_px == 1 else (f_px - 1) // t_scale + 1
        return _native_vae_encode_5d(
            self._vae_ctx,
            pixels_bthwc,
            c_lat=c_lat,
            t_lat=t_lat,
            h_lat=h_px // s_scale,
            w_lat=w_px // s_scale,
            scaling_factor=float(self.vsr_config["vae_scaling_factor"]),
            shift_factor=float(self.vsr_config.get("vae_shift_factor", 0.0)),
            lib=self._lib,
            peer_handles=(("xfm", self._xfm_ctx), ("upscaler", self._upscaler_ctx)),
            torch_mod=torch_mod,
        )

    def decode_video_latent(
        self,
        latent_bcthw: Any,
        *,
        out_frames: int | None = None,
        torch_mod: Any = None,
    ) -> Any:
        if torch_mod is None:
            import torch as torch_mod  # noqa: PLC0415
        self._ensure_native_handles(need_vae=True)
        s_scale = int(self.vsr_config["spatial_scale"])
        t_scale = int(self.vsr_config["temporal_scale"])
        t_lat, h_lat, w_lat = int(latent_bcthw.shape[2]), int(latent_bcthw.shape[3]), int(latent_bcthw.shape[4])
        eff_t = int(out_frames) if out_frames is not None else (1 if t_lat == 1 else (t_lat - 1) * t_scale + 1)
        return _native_vae_decode_5d(
            self._vae_ctx,
            latent_bcthw,
            out_t=eff_t,
            out_h=h_lat * s_scale,
            out_w=w_lat * s_scale,
            scaling_factor=float(self.vsr_config["vae_scaling_factor"]),
            shift_factor=float(self.vsr_config.get("vae_shift_factor", 0.0)),
            lib=self._lib,
            peer_handles=(("xfm", self._xfm_ctx), ("upscaler", self._upscaler_ctx)),
            torch_mod=torch_mod,
        )

    def upscale_latent(
        self,
        latent_bcthw: Any,
        *,
        scale: int,
        target_latent_t: int | None = None,
        target_latent_h: int | None = None,
        target_latent_w: int | None = None,
        out_buf: Any | None = None,
        torch_mod: Any = None,
    ) -> Any:
        """Upscale a ``[1, 64, T_lat, H_lat, W_lat]`` latent via the single ``target_scale='auto'`` LU handle."""
        if torch_mod is None:
            import torch as torch_mod  # noqa: PLC0415
        self._ensure_upscaler_handle()
        if self._upscaler_ctx is None:
            raise RuntimeError("Kandinsky3D LatentUpscaler handle is not initialized")
        if isinstance(scale, bool) or not isinstance(scale, int) or scale not in VALID_KANDINSKY_LU_SCALES:
            raise ValueError(f"LatentUpscaler scale must be in {VALID_KANDINSKY_LU_SCALES}, got {scale!r}")
        if self.available_lu_scales and scale not in self.available_lu_scales:
            raise ValueError(
                f"Requested LatentUpscaler scale={scale}x is missing from checkpoint "
                f"(available branches: {sorted(self.available_lu_scales)})"
            )
        if latent_bcthw.ndim != 5:
            raise ValueError(f"LatentUpscaler expects 5D [1, C, T, H, W], got {tuple(latent_bcthw.shape)}")
        b, c, t_in, h_in, w_in = (int(d) for d in latent_bcthw.shape)
        c_lat = int(self.vsr_config["latent_channels"])
        if b != 1 or c != c_lat or t_in < 1 or h_in < 1 or w_in < 1:
            raise ValueError(
                f"LatentUpscaler expects dims [1, {c_lat}, T>=1, H>=1, W>=1], got {(b, c, t_in, h_in, w_in)}"
            )
        exp_t = t_in
        exp_h = h_in * scale
        exp_w = w_in * scale
        if target_latent_t is not None and int(target_latent_t) not in (0, exp_t):
            raise ValueError(f"LatentUpscaler target_latent_t={target_latent_t} mismatches input T={exp_t}")
        if target_latent_h is not None and int(target_latent_h) != exp_h:
            raise ValueError(f"LatentUpscaler target_latent_h={target_latent_h} mismatches expected {exp_h}")
        if target_latent_w is not None and int(target_latent_w) != exp_w:
            raise ValueError(f"LatentUpscaler target_latent_w={target_latent_w} mismatches expected {exp_w}")

        elem_sz = int(latent_bcthw.element_size())
        needed_elems = b * c * exp_t * exp_h * exp_w
        needed_bytes = needed_elems * elem_sz
        if out_buf is not None:
            out_t = out_buf
            if not isinstance(out_t, torch_mod.Tensor):
                raise ValueError(f"LatentUpscaler out_buf must be a torch.Tensor, got {type(out_t).__name__}")
            if out_t.ndim != 5:
                raise ValueError(
                    f"LatentUpscaler out_buf must be 5D [1, {c}, {exp_t}, {exp_h}, {exp_w}], got {out_t.ndim}D {tuple(out_t.shape)}"
                )
            if not out_t.is_contiguous():
                raise ValueError("LatentUpscaler out_buf must be contiguous")
            if out_t.dtype != latent_bcthw.dtype:
                raise ValueError(
                    f"LatentUpscaler out_buf dtype {out_t.dtype} mismatches input latent dtype {latent_bcthw.dtype}"
                )
            if latent_bcthw.device.type == "cuda" and out_t.device.type == "cuda" and out_t.device != latent_bcthw.device:
                raise ValueError(
                    f"LatentUpscaler out_buf device {out_t.device} mismatches input latent device {latent_bcthw.device}"
                )
            raw_u_dev = getattr(self._upscaler_ctx, "device_id", None)
            if (
                out_t.device.type == "cuda"
                and isinstance(raw_u_dev, int)
                and not isinstance(raw_u_dev, bool)
                and raw_u_dev >= 0
            ):
                dev_ctor = getattr(torch_mod, "device", None)
                if not callable(dev_ctor):
                    import torch as _real_torch  # noqa: PLC0415

                    dev_ctor = _real_torch.device
                target_cuda = dev_ctor("cuda", int(raw_u_dev))
                if out_t.device != target_cuda:
                    raise ValueError(
                        f"LatentUpscaler out_buf device {out_t.device} mismatches native upscaler device {target_cuda}"
                    )
            if (
                int(out_t.shape[0]) != 1
                or int(out_t.shape[1]) != c
                or int(out_t.shape[2]) != exp_t
                or int(out_t.shape[3]) != exp_h
                or int(out_t.shape[4]) != exp_w
            ):
                raise ValueError(
                    f"LatentUpscaler output buffer shape {tuple(out_t.shape)} mismatches expected "
                    f"(1, {c}, {exp_t}, {exp_h}, {exp_w})"
                )
            cap = int(out_t.numel()) * int(out_t.element_size())
            if cap < needed_bytes:
                raise ValueError(
                    f"LatentUpscaler output buffer capacity {cap} bytes is smaller than required {needed_bytes} bytes"
                )

        peers = (("xfm", self._xfm_ctx), ("vae", self._vae_ctx))
        orig_dev = latent_bcthw.device
        headroom_dev, io_dev = _resolve_vae_stage_devices(self._upscaler_ctx, orig_dev, torch_mod)
        if out_buf is not None:
            io_dev = out_buf.device
        stage_bytes = _tensor_nbytes(latent_bcthw) + (needed_bytes if out_buf is None else 0)
        _ensure_stage_cuda_headroom(
            self._lib,
            peer_handles=peers,
            device=headroom_dev,
            min_bytes=stage_bytes,
            torch_mod=torch_mod,
        )

        def _stage_lu() -> tuple[Any, Any]:
            l_src = latent_bcthw if latent_bcthw.device == io_dev else latent_bcthw.to(device=io_dev)
            l_buf = l_src.contiguous()
            o_buf = (
                out_buf
                if out_buf is not None
                else torch_mod.empty((1, c, exp_t, exp_h, exp_w), device=io_dev, dtype=l_buf.dtype)
            )
            return l_buf, o_buf

        lat, out_t = _run_with_stage_oom_retry(
            _stage_lu,
            lib=self._lib,
            peer_handles=peers,
            device=io_dev,
            torch_mod=torch_mod,
        )
        qf_dt = _qf_dtype(lat.dtype)

        rp = self._upscaler_ctx.new_run_params()
        rp.struct_size = ctypes.sizeof(_capi.QFUpscalerRunParams)
        rp.latent_in = int(lat.data_ptr())
        rp.latent_in_bytes = int(lat.numel()) * int(lat.element_size())
        rp.latent_out = int(out_t.data_ptr())
        rp.latent_out_capacity = int(out_t.numel()) * int(out_t.element_size())
        rp.in_dims = _DIM5(1, c, t_in, h_in, w_in)
        rp.target_latent_t = int(exp_t if target_latent_t is None else target_latent_t)
        rp.target_latent_h = exp_h
        rp.target_latent_w = exp_w
        rp.scale_override = float(scale)
        rp.in_dtype = qf_dt
        rp.out_dtype = _qf_dtype(out_t.dtype)
        flags = 0
        if lat.device.type == "cpu":
            flags |= _capi.QF_UPSCALER_FLAG_INPUT_IS_HOST
        if out_t.device.type == "cpu":
            flags |= _capi.QF_UPSCALER_FLAG_OUTPUT_IS_HOST
        rp.flags = flags
        rp.producer_stream = _mvsr._current_cuda_stream_ptr(lat.device, torch_mod)
        self._upscaler_ctx.run(rp)
        del lat
        res = _eval_stage_math_with_cpu_fallback(
            out_t,
            lambda t: t.float(),
            lib=self._lib,
            peer_handles=peers,
            torch_mod=torch_mod,
        )
        if out_buf is None and getattr(res.device, "type", None) == "cuda" and res.device != orig_dev:
            return _finalize_step_output(
                res,
                orig_dev,
                lib=self._lib,
                peer_handles=peers,
                torch_mod=torch_mod,
            )
        return res

    @contextlib.contextmanager
    def dit_session(
        self,
        *,
        width_px: int,
        height_px: int,
        num_steps: int,
        num_frames_lat: int,
        dtype: Any,
        device: Any = None,
        torch_mod: Any = None,
    ) -> Iterator[None]:
        """Open a Kandinsky VSR denoising session (Phase 1 never sends ``sparse``)."""
        if torch_mod is None:
            import torch as torch_mod  # noqa: PLC0415
        self._ensure_native_handles(need_xfm=True)
        if self._xfm_ctx is None:
            raise RuntimeError("Native VSR transformer handle is not initialized")
        qf_dt = _qf_dtype(dtype)
        req_dev = device if device is not None else torch_mod.device("cpu")
        eff_dev = _mvsr._resolve_vsr_step_device(self._lib, self._xfm_ctx, req_dev, torch_mod)
        s_scale = int(self.vsr_config["spatial_scale"])
        c_lat = int(self.vsr_config["latent_channels"])
        elem_sz = int(getattr(dtype, "itemsize", 4) or 4)
        est_stage_bytes = (
            max(0, int(num_frames_lat))
            * max(0, int(height_px) // s_scale)
            * max(0, int(width_px) // s_scale)
            * (c_lat + int(self.out_channels))
            * elem_sz
        )
        dit_ws = max(0, int(getattr(self._xfm_ctx, "capacity_bytes", 0) or 0))
        _ensure_stage_cuda_headroom(
            self._lib,
            peer_handles=(("vae", self._vae_ctx), ("upscaler", self._upscaler_ctx)),
            device=eff_dev,
            min_bytes=est_stage_bytes,
            torch_mod=torch_mod,
            dit_ctx=self._xfm_ctx,
            dit_ws_bytes=dit_ws,
            vram_budget_mb=self.vram_budget_mb,
            soft_keep_backup=(dit_ws > 0),
        )
        stream_ptr = _mvsr._current_cuda_stream_ptr(eff_dev, torch_mod)
        t_scale = int(self.vsr_config["temporal_scale"])
        num_frames_px = (int(num_frames_lat) - 1) * t_scale + 1
        self._xfm_ctx.session_begin(
            width=int(width_px),
            height=int(height_px),
            num_steps=int(num_steps),
            max_context_dims=(0, 0, 0),
            cond_dtype=qf_dt,
            options_dict={"num_frames": num_frames_px},
            producer_stream=stream_ptr,
        )
        try:
            yield
        finally:
            self._xfm_ctx.session_end()

    def dit_step(
        self,
        latent_bcthw: Any,
        *,
        sigma: float,
        step_index: int,
        total_steps: int,
        torch_mod: Any = None,
    ) -> Any:
        """Execute one ``qf_xfm_step`` returning ``[1, 640|64, T_lat, H_lat, W_lat]`` (channel order ``grid*64+c``)."""
        if torch_mod is None:
            import torch as torch_mod  # noqa: PLC0415
        self._ensure_native_handles(need_xfm=True)
        if self._xfm_ctx is None:
            raise RuntimeError("Native VSR transformer handle is not initialized")
        if latent_bcthw.ndim != 5 or int(latent_bcthw.shape[0]) != 1:
            raise ValueError(f"VSR dit_step expects [1, C, T, H, W], got {tuple(latent_bcthw.shape)}")
        c_lat = int(self.vsr_config["latent_channels"])
        if int(latent_bcthw.shape[1]) != c_lat:
            raise ValueError(f"VSR dit_step input channels must be {c_lat}, got {int(latent_bcthw.shape[1])}")
        t_lat, h_lat, w_lat = int(latent_bcthw.shape[2]), int(latent_bcthw.shape[3]), int(latent_bcthw.shape[4])
        orig_dev = latent_bcthw.device
        step_dev = _mvsr._resolve_vsr_step_device(self._lib, self._xfm_ctx, orig_dev, torch_mod)
        peers = (("vae", self._vae_ctx), ("upscaler", self._upscaler_ctx))

        # Never call _ensure_stage_cuda_headroom mid-DiT-session; only 1-shot OOM recovery on real OOM.
        def _stage_step() -> tuple[Any, Any]:
            l_buf = latent_bcthw.to(device=step_dev).contiguous()
            o_buf = torch_mod.empty(
                (1, self.out_channels, t_lat, h_lat, w_lat),
                device=step_dev,
                dtype=l_buf.dtype,
            )
            return l_buf, o_buf

        lat, out_buf = _run_with_stage_oom_retry(
            _stage_step,
            lib=self._lib,
            peer_handles=peers,
            device=step_dev,
            torch_mod=torch_mod,
        )
        qf_dt = _qf_dtype(lat.dtype)
        sp = _capi.QFStepParams()
        ctypes.memset(ctypes.byref(sp), 0, ctypes.sizeof(sp))
        sp.struct_size = ctypes.sizeof(_capi.QFStepParams)
        sp.latent_in = int(lat.data_ptr())
        sp.velocity_out = int(out_buf.data_ptr())
        sp.velocity_out_capacity = int(out_buf.numel()) * int(out_buf.element_size())
        sp.dims = _DIM5(1, c_lat, t_lat, h_lat, w_lat)
        sp.dtype = qf_dt
        if (
            isinstance(sigma, bool)
            or not isinstance(sigma, int | float)
            or not math.isfinite(float(sigma))
            or float(sigma) < 0.0
        ):
            raise ValueError(f"VSR dit_step requires a finite non-negative sigma, got {sigma!r}")
        sig_f64 = float(sigma)
        sig_f32 = float(ctypes.c_float(sig_f64).value)
        if not math.isfinite(sig_f32) or (sig_f64 > 0.0 and sig_f32 <= 0.0):
            raise ValueError(
                f"VSR dit_step sigma={sigma!r} is not representable as a finite non-zero float32 (got {sig_f32!r})"
            )
        sp.sigma = sig_f32
        sp.step_index = int(step_index)
        sp.total_steps = int(total_steps)
        sp.producer_stream = _mvsr._current_cuda_stream_ptr(step_dev, torch_mod)
        self._xfm_ctx.step(sp)
        del lat
        return _finalize_step_output(
            out_buf,
            orig_dev,
            lib=self._lib,
            peer_handles=peers,
            torch_mod=torch_mod,
        )


__all__ = [
    "KANDINSKY_UPSCALER_CONFIG_ALLOWLIST",
    "VALID_IMAGESR_VARIANTS",
    "VALID_KANDINSKY_LU_SCALES",
    "QuantFuncKandinskyImageSRTransformer",
    "QuantFuncKandinskyVideoSRTransformer",
    "validate_kandinsky_imagesr_checkpoint",
    "validate_kandinsky_vsr_checkpoint",
]
