"""Extensible model architecture registry and data-driven architecture auto-detection.

100% model-agnostic: zero hardcoded model names; all detection is driven by registered
``ModelSpec`` entries and bundled ``presets/*/preset.json`` + ``transformer/config.json``.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .checkpoint import (
    PresetMetadata,
    bundled_preset_dir,
    list_bundled_presets,
    name_matches_hints,
    sniff_safetensors_header,
)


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


_REGISTRY: dict[str, ModelSpec] = {}


def register_model(
    arch: str,
    *,
    cls: type | None = None,
    pipeline_classes: Sequence[str] = (),
    transformer_classes: Sequence[str] = (),
    file_hints: Sequence[str] = (),
    default_config_path: str | os.PathLike[str] | None = None,
    engine_arch: str = "auto",
) -> Any:
    """Register a transformer model class (usable both as ``@register_model(...)`` and direct call)."""
    if not isinstance(arch, str) or not arch.strip():
        raise ValueError(f"arch must be a non-empty string, got {arch!r}")
    norm_arch = arch.strip().lower()
    if not isinstance(engine_arch, str) or not engine_arch.strip():
        raise ValueError(f"engine_arch must be a non-empty string, got {engine_arch!r}")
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
        )
        _REGISTRY[norm_arch] = spec
        return target_cls

    if cls is not None:
        return _register(cls)
    return _register


def unregister_model(arch: str) -> None:
    """Remove a registered architecture (primarily for test isolation)."""
    _REGISTRY.pop(arch.strip().lower(), None)


def get_model_spec(arch: str) -> ModelSpec:
    """Return the registered ``ModelSpec`` for ``arch``."""
    key = arch.strip().lower()
    if key not in _REGISTRY:
        raise KeyError(f"Unknown model architecture {arch!r}; registered: {sorted(_REGISTRY)}")
    return _REGISTRY[key]


def get_model_class(arch: str) -> type:
    """Return the registered transformer class for ``arch``."""
    return get_model_spec(arch).cls


def list_registered_models() -> dict[str, ModelSpec]:
    """Return a shallow copy of registered ``arch -> ModelSpec`` entries."""
    return dict(_REGISTRY)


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


def _iter_bundled_presets() -> list[tuple[PresetMetadata, dict[str, Any]]]:
    out: list[tuple[PresetMetadata, dict[str, Any]]] = []
    for arch in list_bundled_presets():
        try:
            pdir = bundled_preset_dir(arch)
            meta = PresetMetadata.from_file(pdir / "preset.json")
            cfg_file = pdir / "transformer" / "config.json"
            cfg: dict[str, Any] = {}
            if cfg_file.is_file():
                with open(cfg_file, encoding="utf-8") as fh:
                    loaded = json.load(fh)
                    if isinstance(loaded, dict):
                        cfg = loaded
            out.append((meta, cfg))
        except Exception:  # noqa: BLE001
            continue
    out.sort(key=lambda item: (-item[0].detect_priority, item[0].arch.lower()))
    return out


def _detect_from_mapping(cfg: Mapping[str, Any]) -> str | None:
    bundled = _iter_bundled_presets()
    known_arches = set(_REGISTRY.keys()) | {m.arch.lower() for m, _ in bundled}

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
        for arch, spec in _REGISTRY.items():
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
        for arch, spec in _REGISTRY.items():
            if pname in spec.pipeline_classes:
                return arch
        for meta, _ in bundled:
            if pname in meta.pipeline_classes:
                return meta.arch.lower()

    return None


def _detect_from_filename(path_str: str) -> str | None:
    bundled = _iter_bundled_presets()
    bundled_by_arch = {meta.arch.lower(): meta for meta, _ in bundled}
    candidates: list[tuple[int, str, tuple[str, ...], tuple[str, ...]]] = []
    seen: set[str] = set()
    for arch, spec in _REGISTRY.items():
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


def _detect_from_safetensors_header(path: Path) -> str | None:
    try:
        hdr = sniff_safetensors_header(path)
    except (OSError, ValueError, RecursionError):
        return None
    bundled = _iter_bundled_presets()
    bundled_by_arch = {preset.arch.lower(): preset for preset, _ in bundled}
    keys = [k for k in hdr if k != "__metadata__"]

    def _accept_meta_hit(cand: str | None) -> str | None:
        if cand is None:
            return None
        preset = bundled_by_arch.get(cand.lower())
        if preset is not None and preset.require_header_check:
            return cand.lower() if _preset_matches_tensor_keys(preset, keys) else None
        return cand

    meta_dict = hdr.get("__metadata__")
    if isinstance(meta_dict, dict):
        hit = _accept_meta_hit(_detect_from_mapping(meta_dict))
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
                    hit = _accept_meta_hit(_detect_from_mapping(meta_cfg))
                    if hit is not None:
                        return hit
                    nested_xfm = meta_cfg.get("transformer")
                    if isinstance(nested_xfm, Mapping):
                        hit = _accept_meta_hit(_detect_from_mapping(nested_xfm))
                        if hit is not None:
                            return hit
    for preset, _ in bundled:
        if _preset_matches_tensor_keys(preset, keys):
            return preset.arch.lower()
    return None


def _confirm_file_hit(path: Path, hit: str) -> str:
    if path.is_file() and path.suffix.lower() == ".safetensors":
        bundled_by_arch = {preset.arch.lower(): preset for preset, _ in _iter_bundled_presets()}
        preset = bundled_by_arch.get(hit.lower())
        if preset is not None and preset.require_header_check:
            hdr_hit = _detect_from_safetensors_header(path)
            if hdr_hit != hit.lower():
                raise ValueError(
                    f"Safetensors header at {str(path)!r} failed verification for architecture "
                    f"{hit!r} (header resolved to {hdr_hit!r})"
                )
    return hit


def detect_model_arch(path_or_config: str | os.PathLike[str] | Mapping[str, Any]) -> str:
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
        for rel in ("transformer/config.json", "config.json", "model_index.json"):
            cand = p / rel
            if cand.is_file():
                try:
                    with open(cand, encoding="utf-8") as fh:
                        doc = json.load(fh)
                    if isinstance(doc, dict):
                        hit = _detect_from_mapping(doc)
                        if hit is not None:
                            return hit
                except (OSError, ValueError):
                    pass
        for st_file in sorted(p.glob("*.safetensors")):
            fn_hit = _detect_from_filename(str(st_file))
            if fn_hit is not None:
                return _confirm_file_hit(st_file, fn_hit)
            hdr_hit = _detect_from_safetensors_header(st_file)
            if hdr_hit is not None:
                return hdr_hit
        raise ValueError(f"Unable to detect QuantFunc model architecture from directory {raw!r}")

    if p.is_file() and p.suffix.lower() == ".json":
        with open(p, encoding="utf-8") as fh:
            doc = json.load(fh)
        if isinstance(doc, dict):
            hit = _detect_from_mapping(doc)
            if hit is not None:
                return hit
        raise ValueError(f"Unable to detect QuantFunc model architecture from config file {raw!r}")

    hit = _detect_from_filename(raw)
    if hit is not None:
        return _confirm_file_hit(p, hit)

    if p.is_file() and p.suffix.lower() == ".safetensors":
        hit = _detect_from_safetensors_header(p)
        if hit is not None:
            return hit

    raise ValueError(f"Unable to detect QuantFunc model architecture from {raw!r}")


__all__ = [
    "ModelSpec",
    "register_model",
    "unregister_model",
    "get_model_spec",
    "get_model_class",
    "list_registered_models",
    "detect_model_arch",
]
