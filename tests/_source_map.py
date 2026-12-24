"""Shared fail-closed logical-source reader for decomposed QuantFunc SDK facades."""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any

LEGACY_TO_SUBMODULES: dict[str, tuple[str, ...]] = {
    "quantfunc/enhance.py": (
        "quantfunc/enhance.py",
        "quantfunc/_enhance/abi.py",
        "quantfunc/_enhance/detector.py",
        "quantfunc/_enhance/tracker.py",
        "quantfunc/_enhance/face_id.py",
        "quantfunc/_enhance/vlm_prompt.py",
        "quantfunc/_enhance/region_refine.py",
        "quantfunc/_enhance/progressive.py",
    ),
    "quantfunc/native/handle.py": (
        "quantfunc/native/handle.py",
        "quantfunc/native/_handle/introspection.py",
        "quantfunc/native/_handle/wire_transport.py",
        "quantfunc/native/_handle/xfm_handle.py",
        "quantfunc/native/_handle/vae_audio_handle.py",
        "quantfunc/native/_handle/clip_handle.py",
        "quantfunc/native/_handle/vsr_upscaler_handle.py",
    ),
    "quantfunc/native/installer.py": (
        "quantfunc/native/installer.py",
        "quantfunc/native/_installer/manifest.py",
        "quantfunc/native/_installer/binary_inspect.py",
        "quantfunc/native/_installer/atomic_store.py",
        "quantfunc/native/_installer/download.py",
    ),
    "quantfunc/native/loader.py": (
        "quantfunc/native/loader.py",
        "quantfunc/native/dll_hygiene.py",
    ),
    "quantfunc/models/base.py": (
        "quantfunc/models/base.py",
        "quantfunc/models/_base/locking.py",
        "quantfunc/models/_base/refine_policy.py",
        "quantfunc/models/_base/cond_select_mixin.py",
        "quantfunc/models/_base/session_mixin.py",
    ),
    "quantfunc/models/vae.py": (
        "quantfunc/models/vae.py",
        "quantfunc/core/vae_tile_algebra.py",
    ),
    "quantfunc/models/minimax_h3_vae.py": (
        "quantfunc/models/minimax_h3_vae.py",
        "quantfunc/models/_h3_vae/header_probe.py",
        "quantfunc/models/_h3_vae/image_vae.py",
        "quantfunc/models/_h3_vae/audio_vae.py",
        "quantfunc/models/_h3_vae/video_vae.py",
    ),
    "quantfunc/core/cond_select_providers.py": (
        "quantfunc/core/cond_select_providers.py",
        "quantfunc/core/_cond_select/ycbcra_dct.py",
        "quantfunc/core/_cond_select/motion_mb.py",
        "quantfunc/core/_cond_select/spatial_anchor.py",
        "quantfunc/core/_cond_select/audio_provider.py",
    ),
    "quantfunc/cli.py": (
        "quantfunc/cli.py",
        "quantfunc/_cli/engine_cmds.py",
        "quantfunc/_cli/convert_cmds.py",
        "quantfunc/_cli/diag_cmds.py",
        "quantfunc/_cli/serve_cmds.py",
    ),
    "quantfunc/pipelines/h3_upscaler.py": (
        "quantfunc/pipelines/h3_upscaler.py",
        "quantfunc/models/upscalers/h3_latent_upscaler.py",
    ),
    "quantfunc/accelerate/hooks.py": (
        "quantfunc/accelerate/hooks.py",
        "quantfunc/core/_pipe_hooks.py",
    ),
    "quantfunc/accelerate/serving.py": (
        "quantfunc/accelerate/serving.py",
        "quantfunc/core/_pipe_serving.py",
    ),
}

_SHORT_ALIASES: dict[str, str] = {
    "enhance.py": "quantfunc/enhance.py",
    "handle.py": "quantfunc/native/handle.py",
    "installer.py": "quantfunc/native/installer.py",
    "loader.py": "quantfunc/native/loader.py",
    "base.py": "quantfunc/models/base.py",
    "vae.py": "quantfunc/models/vae.py",
    "minimax_h3_vae.py": "quantfunc/models/minimax_h3_vae.py",
    "cond_select_providers.py": "quantfunc/core/cond_select_providers.py",
    "cli.py": "quantfunc/cli.py",
    "h3_upscaler.py": "quantfunc/pipelines/h3_upscaler.py",
    "hooks.py": "quantfunc/accelerate/hooks.py",
    "serving.py": "quantfunc/accelerate/serving.py",
}

_MIN_EXPECTED_LOC: dict[str, int] = {
    "quantfunc/enhance.py": 5000,
    "quantfunc/native/handle.py": 2500,
    "quantfunc/native/installer.py": 2500,
    "quantfunc/native/loader.py": 1000,
    "quantfunc/models/base.py": 2000,
    "quantfunc/models/vae.py": 2000,
    "quantfunc/models/minimax_h3_vae.py": 3500,
    "quantfunc/core/cond_select_providers.py": 2000,
    "quantfunc/cli.py": 2500,
    "quantfunc/pipelines/h3_upscaler.py": 1200,
    "quantfunc/accelerate/hooks.py": 500,
    "quantfunc/accelerate/serving.py": 700,
}

_FUTURE_IMPORT_RE = re.compile(r"^\s*from\s+__future__\s+import\s+(.+?)\s*$")


def _canonical_key(legacy_rel_path: str) -> str:
    norm = str(legacy_rel_path).replace("\\", "/").lstrip("./")
    if norm in LEGACY_TO_SUBMODULES:
        return norm
    if norm in _SHORT_ALIASES:
        return _SHORT_ALIASES[norm]
    return norm


def resolve_logical_paths(root: Path, legacy_rel_path: str) -> tuple[Path, ...]:
    """Return concrete file paths backing *legacy_rel_path*."""
    key = _canonical_key(legacy_rel_path)
    rels = LEGACY_TO_SUBMODULES.get(key, (key,))
    return tuple(root / r for r in rels)


def read_logical_source(root: Path, legacy_rel_path: str) -> str:
    """Concatenate facade + internal submodules with deduplicated top-level ``__future__`` imports."""
    key = _canonical_key(legacy_rel_path)
    paths = resolve_logical_paths(root, key)
    future_features: list[str] = []
    chunks: list[str] = []
    total_lines = 0
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(f"Logical source member missing for {key!r}: {p}")
        text = p.read_text(encoding="utf-8")
        kept: list[str] = []
        for line in text.splitlines(keepends=True):
            m = _FUTURE_IMPORT_RE.match(line.strip())
            if m:
                for tok in m.group(1).split(","):
                    feat = tok.strip()
                    if feat and feat not in future_features:
                        future_features.append(feat)
                continue
            kept.append(line)
        total_lines += len(kept)
        chunks.append(f"# --- {p.relative_to(root).as_posix()} ---\n" + "".join(kept))

    min_loc = _MIN_EXPECTED_LOC.get(key, 1)
    if total_lines < min_loc:
        raise AssertionError(
            f"read_logical_source({key!r}) returned only {total_lines} lines (< {min_loc}); "
            f"check LEGACY_TO_SUBMODULES completeness."
        )
    header = (
        f"from __future__ import {', '.join(future_features)}\n\n"
        if future_features
        else "from __future__ import annotations\n\n"
    )
    return header + "\n\n".join(chunks) + "\n"


def parse_logical_ast(root: Path, legacy_rel_path: str) -> ast.Module:
    """Parse ``read_logical_source(root, legacy_rel_path)`` into a single ``ast.Module``."""
    return ast.parse(read_logical_source(root, legacy_rel_path), filename=str(legacy_rel_path))


def logical_module_dict(mod: Any) -> dict[str, Any]:
    """Return a materialized dict view of a facade or regular module."""
    return dict(mod.__dict__)


__all__ = [
    "LEGACY_TO_SUBMODULES",
    "logical_module_dict",
    "parse_logical_ast",
    "read_logical_source",
    "resolve_logical_paths",
]
