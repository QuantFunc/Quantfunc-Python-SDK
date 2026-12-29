"""Extensible model architecture registry and data-driven architecture auto-detection.

100% model-agnostic: zero hardcoded model names; all detection is driven by registered
``ModelSpec`` entries and bundled ``presets/*/preset.json`` + ``transformer/config.json``.
"""

from __future__ import annotations

import copy
import json
import os
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from quantfunc.native.installer import (
    _canon_cache_path,
    _open_regular_ro_nonblock,
    _stat4,
)

from . import checkpoint as _ckpt
from .checkpoint import (
    PresetMetadata,
    bundled_preset_dir,
    list_bundled_presets,
    name_matches_hints,
    sniff_safetensors_header,
)


@dataclass(frozen=True)
class ModelCapabilities:
    """Zero-heavy-import capability bits mirrored 1:1 with built-in ``@register_model`` specs."""

    supports_vae_path: bool = False
    supports_refs_speedup: bool = False
    supports_ref_latents_method: bool = False
    supports_rope_scale: bool = False

    def __post_init__(self) -> None:
        _validate_capability_bool("supports_vae_path", self.supports_vae_path)
        _validate_capability_bool("supports_refs_speedup", self.supports_refs_speedup)
        _validate_capability_bool("supports_ref_latents_method", self.supports_ref_latents_method)
        _validate_capability_bool("supports_rope_scale", self.supports_rope_scale)


_CAPABILITY_ATTRS: frozenset[str] = frozenset(
    {
        "supports_vae_path",
        "supports_refs_speedup",
        "supports_ref_latents_method",
        "supports_rope_scale",
    }
)


def _validate_capability_bool(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, got {value!r}")
    return value


@dataclass(frozen=True)
class ModelSpec:
    """Registration descriptor for a QuantFunc transformer architecture."""

    arch: str
    cls: type
    pipeline_classes: tuple[str, ...] = ()
    transformer_classes: tuple[str, ...] = ()
    file_hints: tuple[str, ...] = ()
    default_config_path: Path | None = None
    engine_arch: str = "auto"
    supports_vae_path: bool = False
    supports_refs_speedup: bool = False
    supports_ref_latents_method: bool = False
    supports_rope_scale: bool = False

    def __post_init__(self) -> None:
        _validate_capability_bool("supports_vae_path", self.supports_vae_path)
        _validate_capability_bool("supports_refs_speedup", self.supports_refs_speedup)
        _validate_capability_bool("supports_ref_latents_method", self.supports_ref_latents_method)
        _validate_capability_bool("supports_rope_scale", self.supports_rope_scale)


_REGISTRY_LOCK = threading.RLock()
_REGISTRY: dict[str, ModelSpec] = {}
_BUILTIN_CAPABILITIES: dict[str, ModelCapabilities] = {}
_UNREGISTERED_BUILTINS: set[str] = set()


def register_builtin_capabilities(capabilities: Mapping[str, ModelCapabilities]) -> None:
    """Register a model-layer static capability table for zero-heavy-import lookups."""
    normalized: dict[str, ModelCapabilities] = {}
    for arch, caps in capabilities.items():
        if not isinstance(arch, str) or not arch.strip():
            raise ValueError(f"arch must be a non-empty string, got {arch!r}")
        if not isinstance(caps, ModelCapabilities):
            raise ValueError(f"capabilities[{arch!r}] must be ModelCapabilities, got {caps!r}")
        normalized[arch.strip().lower()] = caps
    with _REGISTRY_LOCK:
        _BUILTIN_CAPABILITIES.clear()
        _BUILTIN_CAPABILITIES.update(normalized)
        _UNREGISTERED_BUILTINS.intersection_update(_BUILTIN_CAPABILITIES)


def register_model(
    arch: str,
    *,
    cls: type | None = None,
    pipeline_classes: Sequence[str] = (),
    transformer_classes: Sequence[str] = (),
    file_hints: Sequence[str] = (),
    default_config_path: str | os.PathLike[str] | None = None,
    engine_arch: str = "auto",
    supports_vae_path: bool = False,
    supports_refs_speedup: bool = False,
    supports_ref_latents_method: bool = False,
    supports_rope_scale: bool = False,
) -> Any:
    """Register a transformer model class (usable both as ``@register_model(...)`` and direct call)."""
    if not isinstance(arch, str) or not arch.strip():
        raise ValueError(f"arch must be a non-empty string, got {arch!r}")
    norm_arch = arch.strip().lower()
    if not isinstance(engine_arch, str) or not engine_arch.strip():
        raise ValueError(f"engine_arch must be a non-empty string, got {engine_arch!r}")
    vae_path_ok = _validate_capability_bool("supports_vae_path", supports_vae_path)
    refs_speedup_ok = _validate_capability_bool("supports_refs_speedup", supports_refs_speedup)
    ref_latents_ok = _validate_capability_bool("supports_ref_latents_method", supports_ref_latents_method)
    rope_scale_ok = _validate_capability_bool("supports_rope_scale", supports_rope_scale)
    cfg_path = Path(os.path.expanduser(os.fspath(default_config_path))) if default_config_path is not None else None

    def _register(target_cls: type) -> type:
        spec = ModelSpec(
            arch=norm_arch,
            cls=target_cls,
            pipeline_classes=tuple(str(x) for x in pipeline_classes),
            transformer_classes=tuple(str(x) for x in transformer_classes),
            file_hints=tuple(str(x) for x in file_hints),
            default_config_path=cfg_path,
            engine_arch=engine_arch.strip(),
            supports_vae_path=vae_path_ok,
            supports_refs_speedup=refs_speedup_ok,
            supports_ref_latents_method=ref_latents_ok,
            supports_rope_scale=rope_scale_ok,
        )
        with _REGISTRY_LOCK:
            _REGISTRY[norm_arch] = spec
            _UNREGISTERED_BUILTINS.discard(norm_arch)
        return target_cls

    if cls is not None:
        return _register(cls)
    return _register


def unregister_model(arch: str) -> None:
    """Remove a registered architecture (primarily for test isolation)."""
    key = arch.strip().lower()
    with _REGISTRY_LOCK:
        _REGISTRY.pop(key, None)
        if not _BUILTIN_CAPABILITIES or key in _BUILTIN_CAPABILITIES:
            _UNREGISTERED_BUILTINS.add(key)


def get_model_spec(arch: str) -> ModelSpec:
    """Return the registered ``ModelSpec`` for ``arch``."""
    key = arch.strip().lower()
    with _REGISTRY_LOCK:
        if key not in _REGISTRY:
            raise KeyError(f"Unknown model architecture {arch!r}; registered: {sorted(_REGISTRY)}")
        return _REGISTRY[key]


def get_model_class(arch: str) -> type:
    """Return the registered transformer class for ``arch``."""
    return get_model_spec(arch).cls


def list_registered_models() -> dict[str, ModelSpec]:
    """Return a shallow copy of registered ``arch -> ModelSpec`` entries."""
    with _REGISTRY_LOCK:
        return dict(_REGISTRY)


def models_with_capability(
    attr: str,
    *,
    builtin_capabilities: Mapping[str, ModelCapabilities] | None = None,
    extra: Sequence[str] | frozenset[str] = (),
) -> frozenset[str]:
    """Return architectures supporting ``attr`` from static builtins + live registry (zero heavy imports)."""
    if attr not in _CAPABILITY_ATTRS:
        raise ValueError(f"Unknown capability attribute {attr!r}; expected one of {sorted(_CAPABILITY_ATTRS)}")
    with _REGISTRY_LOCK:
        live = dict(_REGISTRY)
        builtins = dict(builtin_capabilities) if builtin_capabilities is not None else dict(_BUILTIN_CAPABILITIES)
        unreg = set(_UNREGISTERED_BUILTINS)
    matched: set[str] = set()
    for arch, caps in builtins.items():
        if arch in live or arch in unreg:
            continue
        if getattr(caps, attr, False):
            matched.add(arch)
    for arch, spec in live.items():
        if getattr(spec, attr, False):
            matched.add(arch)
    if extra:
        matched.update(extra)
    return frozenset(matched)


_MAX_META_CONFIG_BYTES = 64 * 1024
_MAX_META_CONFIG_DEPTH = 8


def _reject_meta_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant {token!r} in metadata config")


def _check_meta_config_depth(obj: Any, *, max_depth: int = _MAX_META_CONFIG_DEPTH) -> None:
    stack: list[tuple[Any, int]] = [(obj, 0)]
    while stack:
        cur, depth = stack.pop()
        if isinstance(cur, dict):
            nxt = depth + 1
            if nxt > max_depth:
                raise ValueError(f"Metadata config nesting depth exceeds limit ({max_depth})")
            for v in cur.values():
                if isinstance(v, dict | list):
                    stack.append((v, nxt))
        elif isinstance(cur, list):
            nxt = depth + 1
            if nxt > max_depth:
                raise ValueError(f"Metadata config nesting depth exceeds limit ({max_depth})")
            for v in cur:
                if isinstance(v, dict | list):
                    stack.append((v, nxt))


def _parse_metadata_config_json(raw_cfg: str) -> dict[str, Any] | None:
    if not raw_cfg or not raw_cfg.strip():
        return None
    if len(raw_cfg.encode("utf-8")) > _MAX_META_CONFIG_BYTES:
        return None
    parsed = json.loads(raw_cfg, parse_constant=_reject_meta_json_constant)
    if not isinstance(parsed, dict):
        return None
    _check_meta_config_depth(parsed, max_depth=_MAX_META_CONFIG_DEPTH)
    return parsed


_BUNDLED_PRESETS_CACHE_LOCK = threading.Lock()
_BUNDLED_PRESETS_CACHE_KEY: tuple[str, tuple[Any, ...]] | None = None
_BUNDLED_PRESETS_CACHE_VAL: list[tuple[PresetMetadata, dict[str, Any]]] | None = None


def clear_bundled_presets_cache() -> None:
    """Clear the process-local bundled presets metadata cache."""
    global _BUNDLED_PRESETS_CACHE_KEY, _BUNDLED_PRESETS_CACHE_VAL
    with _BUNDLED_PRESETS_CACHE_LOCK:
        _BUNDLED_PRESETS_CACHE_KEY = None
        _BUNDLED_PRESETS_CACHE_VAL = None


def _clone_preset_entry(
    meta: PresetMetadata,
    cfg: dict[str, Any],
) -> tuple[PresetMetadata, dict[str, Any]]:
    cloned_meta = (
        replace(meta, frame_grid=dict(meta.frame_grid))
        if meta.frame_grid is not None
        else meta
    )
    return (cloned_meta, copy.deepcopy(cfg))


def _read_json_verified(
    path: Path,
    st_pre: os.stat_result | None,
) -> tuple[Any, bool]:
    fh, fst_pre = _open_regular_ro_nonblock(path, nofollow=False)
    with fh:
        raw = fh.read()
        fst_post = os.fstat(fh.fileno())
    parsed = json.loads(raw.decode("utf-8"))
    fst_pre_s4 = _stat4(fst_pre)
    ok = (
        st_pre is not None
        and fst_pre.st_ino != 0
        and _stat4(st_pre) == fst_pre_s4 == _stat4(fst_post)
        and len(raw) == fst_pre.st_size
    )
    return parsed, ok


def _iter_bundled_presets() -> list[tuple[PresetMetadata, dict[str, Any]]]:
    global _BUNDLED_PRESETS_CACHE_KEY, _BUNDLED_PRESETS_CACHE_VAL
    root = _ckpt.bundled_presets_root()
    canon_root = _canon_cache_path(root)
    arches = list_bundled_presets()
    sig_items: list[tuple[str, tuple[int, int, int, int], tuple[int, int, int, int] | None]] = []
    entries: list[tuple[str, Path, os.stat_result, Path, os.stat_result | None]] = []
    cacheable = True
    for arch in arches:
        try:
            pdir = bundled_preset_dir(arch)
            preset_file = pdir / "preset.json"
            p_st = os.stat(preset_file)
            if p_st.st_ino == 0:
                cacheable = False
            cfg_file = pdir / "transformer" / "config.json"
            c_st: os.stat_result | None = None
            c_sig: tuple[int, int, int, int] | None = None
            if cfg_file.is_file():
                c_st = os.stat(cfg_file)
                if c_st.st_ino == 0:
                    cacheable = False
                c_sig = _stat4(c_st)
            sig_items.append((arch, _stat4(p_st), c_sig))
            entries.append((arch, preset_file, p_st, cfg_file, c_st))
        except OSError:
            cacheable = False
            continue
    cache_key = (canon_root, tuple(sig_items)) if cacheable else None
    if cache_key is not None:
        with _BUNDLED_PRESETS_CACHE_LOCK:
            if _BUNDLED_PRESETS_CACHE_KEY == cache_key and _BUNDLED_PRESETS_CACHE_VAL is not None:
                return [_clone_preset_entry(meta, cfg) for meta, cfg in _BUNDLED_PRESETS_CACHE_VAL]

    out: list[tuple[PresetMetadata, dict[str, Any]]] = []
    for _arch, preset_file, p_st, cfg_file, c_st in entries:
        try:
            raw_preset, p_ok = _read_json_verified(preset_file, p_st)
            if not p_ok:
                cacheable = False
            meta = PresetMetadata._from_mapping(raw_preset, preset_file)
            cfg: dict[str, Any] = {}
            if c_st is not None:
                try:
                    loaded, c_ok = _read_json_verified(cfg_file, c_st)
                    if not c_ok:
                        cacheable = False
                    if isinstance(loaded, dict):
                        cfg = loaded
                except Exception:  # noqa: BLE001
                    cacheable = False
            out.append((meta, cfg))
        except Exception:  # noqa: BLE001
            cacheable = False
            continue
    out.sort(key=lambda item: (-item[0].detect_priority, item[0].arch.lower()))
    if cacheable and cache_key is not None:
        stored = [_clone_preset_entry(meta, cfg) for meta, cfg in out]
        with _BUNDLED_PRESETS_CACHE_LOCK:
            _BUNDLED_PRESETS_CACHE_KEY = cache_key
            _BUNDLED_PRESETS_CACHE_VAL = stored
    return [_clone_preset_entry(meta, cfg) for meta, cfg in out]


def _detect_from_mapping(cfg: Mapping[str, Any]) -> str | None:
    bundled = _iter_bundled_presets()
    with _REGISTRY_LOCK:
        reg_items = list(_REGISTRY.items())
    known_arches = {arch for arch, _ in reg_items} | {m.arch.lower() for m, _ in bundled}

    for key in ("model_arch", "arch"):
        val = cfg.get(key)
        if isinstance(val, str) and val.strip().lower() in known_arches:
            return val.strip().lower()

    image_model = cfg.get("image_model")
    if isinstance(image_model, str) and image_model.strip():
        im_norm = image_model.strip().lower()
        if im_norm in known_arches:
            return im_norm
        for meta, pcfg in bundled:
            if str(pcfg.get("image_model", "")).strip().lower() == im_norm:
                return meta.arch.lower()

    class_name = cfg.get("_class_name") or cfg.get("transformer_class")
    if isinstance(class_name, str) and class_name.strip():
        cname = class_name.strip()
        for arch, spec in reg_items:
            if cname in spec.transformer_classes or cname in spec.pipeline_classes:
                return arch
        for meta, pcfg in bundled:
            if (
                cname in meta.transformer_classes
                or cname in meta.pipeline_classes
                or str(pcfg.get("_class_name", "")) == cname
            ):
                return meta.arch.lower()

    pipe_name = cfg.get("_pipeline_class") or cfg.get("pipeline_class")
    if isinstance(pipe_name, str) and pipe_name.strip():
        pname = pipe_name.strip()
        for arch, spec in reg_items:
            if pname in spec.pipeline_classes:
                return arch
        for meta, _ in bundled:
            if pname in meta.pipeline_classes:
                return meta.arch.lower()

    return None


def _detect_from_filename(path_str: str) -> str | None:
    bundled = _iter_bundled_presets()
    bundled_by_arch = {meta.arch.lower(): meta for meta, _ in bundled}
    with _REGISTRY_LOCK:
        reg_items = list(_REGISTRY.items())
    candidates: list[tuple[int, str, tuple[str, ...], tuple[str, ...]]] = []
    seen: set[str] = set()
    for arch, spec in reg_items:
        meta = bundled_by_arch.get(arch)
        prio = meta.detect_priority if meta is not None else 0
        hints = spec.file_hints or (meta.file_hints if meta is not None else ())
        excludes = meta.exclude_file_hints if meta is not None else ()
        if hints:
            candidates.append((prio, arch, hints, excludes))
        seen.add(arch)
    for meta, _ in bundled:
        arch = meta.arch.lower()
        if arch in seen or not meta.file_hints:
            continue
        candidates.append((meta.detect_priority, arch, meta.file_hints, meta.exclude_file_hints))
    candidates.sort(key=lambda item: (-item[0], item[1]))
    for _, arch, hints, excludes in candidates:
        if name_matches_hints(path_str, hints, exclude_patterns=excludes):
            return arch
    return None


def _preset_matches_tensor_keys(preset: PresetMetadata, keys: Sequence[str]) -> bool:
    if not (preset.tensor_hints or preset.all_tensor_hints or preset.required_tensor_hints):
        return False
    if preset.exclude_tensor_hints and any(
        any(ex in k for ex in preset.exclude_tensor_hints) for k in keys
    ):
        return False
    if preset.all_tensor_hints:
        if not all(
            any(any(hint in k for hint in group) for k in keys)
            for group in preset.all_tensor_hints
        ):
            return False
    if preset.required_tensor_hints:
        if not all(any(hint in k for k in keys) for hint in preset.required_tensor_hints):
            return False
    if preset.tensor_hints and not (preset.all_tensor_hints or preset.required_tensor_hints):
        if not any(any(hint in k for hint in preset.tensor_hints) for k in keys):
            return False
    return True


_STRICT_SAFETENSORS_MAX_HEADER_BYTES: int = 128 << 20


def is_strict_header_arch(arch: str) -> bool:
    """Return True if the bundled preset for ``arch`` requires strict symlink & header security."""
    key = arch.strip().lower()
    if not key:
        return False
    for preset, _ in _iter_bundled_presets():
        if preset.arch.lower() == key:
            return bool(preset.strict_header_security)
    return False


def _sniff_strict_header(path: Path) -> dict[str, Any]:
    return sniff_safetensors_header(
        path,
        follow_symlinks=False,
        max_header_bytes=_STRICT_SAFETENSORS_MAX_HEADER_BYTES,
        validate_offsets=True,
    )


def _extract_safetensors_metadata_arch(hdr: Mapping[str, Any]) -> str | None:
    meta_dict = hdr.get("__metadata__")
    if not isinstance(meta_dict, dict):
        return None
    hit = _detect_from_mapping(meta_dict)
    if hit is not None:
        return hit
    for cfg_key in ("config", "source_config"):
        raw_cfg = meta_dict.get(cfg_key)
        if isinstance(raw_cfg, str):
            try:
                meta_cfg = _parse_metadata_config_json(raw_cfg)
            except (OSError, ValueError, RecursionError):
                meta_cfg = None
            if meta_cfg is not None:
                hit = _detect_from_mapping(meta_cfg)
                if hit is not None:
                    return hit
                nested_xfm = meta_cfg.get("transformer")
                if isinstance(nested_xfm, Mapping):
                    hit = _detect_from_mapping(nested_xfm)
                    if hit is not None:
                        return hit
    return None


def _detect_from_safetensors_header(
    path: Path,
    *,
    strict_header: bool = False,
    fail_on_implausible_header: bool = True,
) -> str | None:
    if strict_header:
        hdr = _sniff_strict_header(path)
    else:
        try:
            hdr = sniff_safetensors_header(path, max_header_bytes=_STRICT_SAFETENSORS_MAX_HEADER_BYTES)
        except ValueError as exc:
            if fail_on_implausible_header and "implausible safetensors header length" in str(exc).lower():
                raise
            return None
        except (OSError, RecursionError):
            return None
    bundled = _iter_bundled_presets()
    bundled_by_arch = {preset.arch.lower(): preset for preset, _ in bundled}
    keys = [k for k in hdr if k != "__metadata__"]

    def _enforce_strict_if_required(arch_hit: str | None) -> str | None:
        if arch_hit is None:
            return None
        preset = bundled_by_arch.get(arch_hit.lower())
        if preset is not None and preset.strict_header_security:
            if not keys:
                raise ValueError(f"Empty safetensors header at {str(path)!r} is rejected for {arch_hit!r}")
            if not strict_header:
                _sniff_strict_header(path)
        return arch_hit

    def _accept_meta_hit(cand: str | None) -> str | None:
        if cand is None:
            return None
        preset = bundled_by_arch.get(cand.lower())
        if preset is not None and preset.require_header_check:
            matched = cand.lower() if _preset_matches_tensor_keys(preset, keys) else None
            return _enforce_strict_if_required(matched)
        return _enforce_strict_if_required(cand)

    meta_hit = _accept_meta_hit(_extract_safetensors_metadata_arch(hdr))
    if meta_hit is not None:
        return meta_hit
    for preset, _ in bundled:
        if _preset_matches_tensor_keys(preset, keys):
            return _enforce_strict_if_required(preset.arch.lower())
    return None


def _confirm_file_hit(path: Path, hit: str, *, strict_header: bool = False) -> str:
    bundled_by_arch = {preset.arch.lower(): preset for preset, _ in _iter_bundled_presets()}
    preset = bundled_by_arch.get(hit.lower())
    eff_strict = bool(strict_header or (preset is not None and preset.strict_header_security))
    is_st_target = path.suffix.lower() == ".safetensors" and (path.is_file() or (eff_strict and os.path.lexists(path)))
    if is_st_target:
        if eff_strict:
            hdr = _sniff_strict_header(path)
        else:
            hdr = sniff_safetensors_header(path, max_header_bytes=_STRICT_SAFETENSORS_MAX_HEADER_BYTES)
            if not any(k != "__metadata__" for k in hdr):
                raise ValueError(f"Empty safetensors header at {str(path)!r} is rejected for {hit!r}")
        if eff_strict or (preset is not None and preset.require_header_check):
            hdr_hit = _detect_from_safetensors_header(path, strict_header=eff_strict)
            if hdr_hit != hit.lower():
                keys = [k for k in hdr if k != "__metadata__"]
                meta_arch = _extract_safetensors_metadata_arch(hdr)
                meta_conflicts = meta_arch is not None and meta_arch.lower() != hit.lower()
                if not (
                    not meta_conflicts
                    and preset is not None
                    and keys
                    and _preset_matches_tensor_keys(preset, keys)
                ):
                    raise ValueError(
                        f"Safetensors header at {str(path)!r} failed verification for architecture "
                        f"{hit!r} (header resolved to {hdr_hit!r})"
                    )
    return hit


def detect_model_arch(
    path_or_config: str | os.PathLike[str] | Mapping[str, Any],
    *,
    strict_header: bool = False,
) -> str:
    """Detect the QuantFunc model architecture from a config dict, directory, JSON file, or checkpoint path.

    Raises ``ValueError`` if no registered architecture or bundled preset matches.
    """
    if isinstance(path_or_config, Mapping):
        hit = _detect_from_mapping(path_or_config)
        if hit is not None:
            return hit
        raise ValueError("Unable to detect QuantFunc model architecture from config mapping")

    raw = os.fspath(path_or_config)
    p = Path(os.path.expanduser(raw))

    if p.is_dir():
        is_dir_symlink = os.path.islink(p)
        if strict_header and is_dir_symlink:
            raise ValueError(f"Refusing symlink model directory under strict header security: {raw!r}")

        def _check_dir_hit(hit_arch: str, *, extra_symlink: bool = False) -> str:
            if (is_dir_symlink or extra_symlink) and (strict_header or is_strict_header_arch(hit_arch)):
                raise ValueError(
                    f"Refusing symlink model directory {raw!r} for strict-header architecture {hit_arch!r}"
                )
            return hit_arch

        for rel in ("transformer/config.json", "config.json", "model_index.json"):
            cand = p / rel
            if cand.is_file():
                try:
                    with open(cand, encoding="utf-8") as fh:
                        doc = json.load(fh)
                    if isinstance(doc, dict):
                        hit = _detect_from_mapping(doc)
                        if hit is not None:
                            sub_is_link = os.path.islink(cand) or os.path.islink(cand.parent)
                            return _check_dir_hit(hit, extra_symlink=sub_is_link)
                except (OSError, ValueError):
                    pass
        st_candidates: list[tuple[Path, bool]] = [(f, False) for f in sorted(p.glob("*.safetensors"))]
        xfm_sub = p / "transformer"
        if xfm_sub.is_dir():
            xfm_is_link = os.path.islink(xfm_sub)
            st_candidates.extend((f, xfm_is_link) for f in sorted(xfm_sub.glob("*.safetensors")))
        last_confirm_err: ValueError | None = None
        for st_file, sub_is_link in st_candidates:
            fn_hit = _detect_from_filename(str(st_file))
            if fn_hit is not None:
                if strict_header or is_strict_header_arch(fn_hit):
                    hit = _confirm_file_hit(st_file, fn_hit, strict_header=strict_header)
                    return _check_dir_hit(hit, extra_symlink=sub_is_link)
                try:
                    hit = _confirm_file_hit(st_file, fn_hit, strict_header=False)
                except (OSError, ValueError, RecursionError) as exc:
                    if last_confirm_err is None and isinstance(exc, ValueError):
                        last_confirm_err = exc
                    continue
                return _check_dir_hit(hit, extra_symlink=sub_is_link)
            hdr_hit = _detect_from_safetensors_header(
                st_file,
                strict_header=strict_header,
                fail_on_implausible_header=strict_header,
            )
            if hdr_hit is not None:
                return _check_dir_hit(hdr_hit, extra_symlink=sub_is_link)
        if last_confirm_err is not None:
            raise last_confirm_err
        raise ValueError(f"Unable to detect QuantFunc model architecture from directory {raw!r}")

    if p.suffix.lower() == ".json" and (p.is_file() or (strict_header and os.path.lexists(p))):
        is_json_symlink = os.path.islink(p)
        if strict_header and is_json_symlink:
            raise ValueError(f"Refusing symlink config JSON under strict header security: {raw!r}")
        with open(p, encoding="utf-8") as fh:
            doc = json.load(fh)
        if isinstance(doc, dict):
            hit = _detect_from_mapping(doc)
            if hit is not None:
                if is_json_symlink and is_strict_header_arch(hit):
                    raise ValueError(
                        f"Refusing symlink config JSON {raw!r} for strict-header architecture {hit!r}"
                    )
                return hit
        raise ValueError(f"Unable to detect QuantFunc model architecture from config file {raw!r}")

    hit = _detect_from_filename(raw)
    if hit is not None:
        return _confirm_file_hit(p, hit, strict_header=strict_header)

    if p.suffix.lower() == ".safetensors" and (p.is_file() or (strict_header and os.path.lexists(p))):
        hit = _detect_from_safetensors_header(p, strict_header=strict_header)
        if hit is not None:
            return hit

    raise ValueError(f"Unable to detect QuantFunc model architecture from {raw!r}")


__all__ = [
    "ModelCapabilities",
    "ModelSpec",
    "register_model",
    "unregister_model",
    "get_model_spec",
    "get_model_class",
    "list_registered_models",
    "models_with_capability",
    "detect_model_arch",
    "is_strict_header_arch",
]
