#!/usr/bin/env python3
"""Reproducible generator for ``tests/sdk_public_api_lock_v0111.json`` from a frozen git ref.

Extracts positional & keyword-only parameter prefixes for every exported QuantFunc SDK callable
and critical public method (e.g. ``QuantFuncLTX25Transformer3DModel.forward``,
``QuantFuncVAE.decode``, ``QuantFuncVAE.enable_tiling``, ``load_*_pipeline``) directly via AST
from ``git show <ref>:<path>`` so baseline lock files are 100% deterministic and auditable.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent

# Canonical (symbol_id, module_path_in_ref, class_name_or_None, func_name) lock targets
LOCK_TARGETS: tuple[tuple[str, str, str | None, str], ...] = (
    ("QuantFuncBaseTransformer.__init__", "quantfunc/models/base.py", "QuantFuncBaseTransformer", "__init__"),
    ("QuantFuncBaseTransformer.from_pretrained", "quantfunc/models/base.py", "QuantFuncBaseTransformer", "from_pretrained"),
    ("QuantFuncBaseTransformer.from_single_file", "quantfunc/models/base.py", "QuantFuncBaseTransformer", "from_single_file"),
    ("QuantFuncBaseTransformer.unload_vram", "quantfunc/models/base.py", "QuantFuncBaseTransformer", "unload_vram"),
    ("QuantFuncLTX25Transformer3DModel.forward", "quantfunc/models/ltx25.py", "QuantFuncLTX25Transformer3DModel", "forward"),
    ("QuantFuncQwenImage21Transformer2DModel.forward", "quantfunc/models/qwenimage21.py", "QuantFuncQwenImage21Transformer2DModel", "forward"),
    ("QuantFuncMiniMaxH3Transformer3DModel.forward", "quantfunc/models/minimax_h3.py", "QuantFuncMiniMaxH3Transformer3DModel", "forward"),
    ("QuantFuncMiniMaxH3ImageTransformer2DModel.forward", "quantfunc/models/minimax_h3_image.py", "QuantFuncMiniMaxH3ImageTransformer2DModel", "forward"),
    ("QuantFuncVAE.__init__", "quantfunc/models/vae.py", "QuantFuncVAE", "__init__"),
    ("QuantFuncVAE.decode", "quantfunc/models/vae.py", "QuantFuncVAE", "decode"),
    ("QuantFuncVAE.decode_tiled", "quantfunc/models/vae.py", "QuantFuncVAE", "decode_tiled"),
    ("QuantFuncVAE.encode", "quantfunc/models/vae.py", "QuantFuncVAE", "encode"),
    ("QuantFuncVAE.encode_tiled", "quantfunc/models/vae.py", "QuantFuncVAE", "encode_tiled"),
    ("QuantFuncVAE.enable_tiling", "quantfunc/models/vae.py", "QuantFuncVAE", "enable_tiling"),
    ("QuantFuncVAE.enable_slicing", "quantfunc/models/vae.py", "QuantFuncVAE", "enable_slicing"),
    ("load_vae", "quantfunc/models/vae.py", None, "load_vae"),
    ("QuantFuncMiniMaxH3VideoVAE.from_pretrained", "quantfunc/models/minimax_h3_vae.py", "QuantFuncMiniMaxH3VideoVAE", "from_pretrained"),
    ("FastClipEncoder.__init__", "quantfunc/models/clip.py", "FastClipEncoder", "__init__"),
    ("FastClipEncoder.probe", "quantfunc/models/clip.py", "FastClipEncoder", "probe"),
    ("FastClipEncoder.encode", "quantfunc/models/clip.py", "FastClipEncoder", "encode"),
    ("FastClipEncoder.set_runtime_options", "quantfunc/models/clip.py", "FastClipEncoder", "set_runtime_options"),
    ("load_fast_clip", "quantfunc/models/clip.py", None, "load_fast_clip"),
    ("load_minimax_h3_pipeline", "quantfunc/pipelines/minimax_h3.py", None, "load_minimax_h3_pipeline"),
    ("load_minimax_h3_image_pipeline", "quantfunc/pipelines/minimax_h3_image.py", None, "load_minimax_h3_image_pipeline"),
    ("load_ltx25_pipeline", "quantfunc/pipelines/ltx25.py", None, "load_ltx25_pipeline"),
    ("load_qwenimage21_pipeline", "quantfunc/pipelines/qwenimage21.py", None, "load_qwenimage21_pipeline"),
    ("load_qwen_image_pipeline", "quantfunc/pipelines/qwen_image.py", None, "load_qwen_image_pipeline"),
    ("load_flux2_pipeline", "quantfunc/pipelines/flux2.py", None, "load_flux2_pipeline"),
    ("load_flux3_pipeline", "quantfunc/pipelines/flux3.py", None, "load_flux3_pipeline"),
    ("load_moss_image_pipeline", "quantfunc/pipelines/moss_image.py", None, "load_moss_image_pipeline"),
    ("load_wan_pipeline", "quantfunc/pipelines/wan.py", None, "load_wan_pipeline"),
    ("load_fibo2_pipeline", "quantfunc/pipelines/fibo2.py", None, "load_fibo2_pipeline"),
    ("load_ideogram46_pipeline", "quantfunc/pipelines/ideogram46.py", None, "load_ideogram46_pipeline"),
    ("load_zimage_pipeline", "quantfunc/pipelines/zimage.py", None, "load_zimage_pipeline"),
    ("load_krea2_pipeline", "quantfunc/pipelines/krea2.py", None, "load_krea2_pipeline"),
    ("load_pssr_pipeline", "quantfunc/pipelines/pssr.py", None, "load_pssr_pipeline"),
    ("load_openh3_regenerate_pipeline", "quantfunc/pipelines/openh3_regenerate.py", None, "load_openh3_regenerate_pipeline"),
    ("refine_regions", "quantfunc/enhance.py", None, "refine_regions"),
    ("detect_face_tracks", "quantfunc/enhance.py", None, "detect_face_tracks"),
    ("flow_lock_regions", "quantfunc/enhance.py", None, "flow_lock_regions"),
    ("progressive_handoff_av", "quantfunc/enhance.py", None, "progressive_handoff_av"),
    ("solve_progressive_sigmas", "quantfunc/enhance.py", None, "solve_progressive_sigmas"),
)


def _git_show(repo_root: Path, git_ref: str, rel_path: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo_root), "show", f"{git_ref}:{rel_path}"],
        text=True,
        encoding="utf-8",
    )


def _extract_func_signature(src: str, class_name: str | None, func_name: str) -> dict[str, Any]:
    tree = ast.parse(src)
    target_fn: ast.FunctionDef | None = None
    if class_name is None:
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == func_name:
                target_fn = node
                break
    else:
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == class_name:
                for ch in node.body:
                    if isinstance(ch, ast.FunctionDef) and ch.name == func_name:
                        target_fn = ch
                        break
    if target_fn is None:
        raise KeyError(f"Could not find {class_name}.{func_name}" if class_name else func_name)

    args = target_fn.args
    pos_all = [a.arg for a in args.posonlyargs] + [a.arg for a in args.args]
    kwonly = [a.arg for a in args.kwonlyargs]
    has_vararg = args.vararg is not None
    has_kwarg = args.kwarg is not None

    # Extract simple literal defaults for key parameters
    defaults: dict[str, Any] = {}
    pos_defaults_offset = len(pos_all) - len(args.defaults)
    for idx, dnode in enumerate(args.defaults):
        pname = pos_all[pos_defaults_offset + idx]
        if isinstance(dnode, ast.Constant):
            defaults[pname] = dnode.value
    for a, dnode in zip(args.kwonlyargs, args.kw_defaults, strict=True):
        if isinstance(dnode, ast.Constant):
            defaults[a.arg] = dnode.value

    return {
        "positional": pos_all,
        "kwonly": kwonly,
        "has_vararg": has_vararg,
        "has_kwarg": has_kwarg,
        "literal_defaults": defaults,
    }


def _extract_top_level_exports(repo_root: Path, git_ref: str) -> list[str]:
    src = _git_show(repo_root, git_ref, "quantfunc/__init__.py")
    tree = ast.parse(src)
    lazy_keys: list[str] = []
    for node in tree.body:
        target_name: str | None = None
        val_node: ast.AST | None = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            target_name = node.targets[0].id
            val_node = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            target_name = node.target.id
            val_node = node.value
        if target_name == "_LAZY_EXPORTS" and isinstance(val_node, ast.Dict):
            for k in val_node.keys:
                if isinstance(k, ast.Constant) and isinstance(k.value, str):
                    lazy_keys.append(k.value)

    exports: set[str] = set()
    for node in tree.body:
        val_node = None
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "__all__":
                    val_node = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "__all__":
            val_node = node.value
        if isinstance(val_node, ast.List | ast.Tuple):
            for elt in val_node.elts:
                if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                    exports.add(elt.value)
                elif isinstance(elt, ast.Starred) and "_LAZY_EXPORTS" in ast.unparse(elt.value):
                    exports.update(lazy_keys)
            return sorted(exports)
    return sorted(exports)


def build_lock_payload(repo_root: Path, git_ref: str) -> dict[str, Any]:
    cache: dict[str, str] = {}
    callables: dict[str, Any] = {}
    for sym_id, rel_path, cls_name, fn_name in LOCK_TARGETS:
        if rel_path not in cache:
            cache[rel_path] = _git_show(repo_root, git_ref, rel_path)
        callables[sym_id] = _extract_func_signature(cache[rel_path], cls_name, fn_name)

    exports = _extract_top_level_exports(repo_root, git_ref)
    payload: dict[str, Any] = {
        "schema_version": 1,
        "baseline_git_ref": git_ref,
        "baseline_sdk_version": "0.1.11",
        "top_level_exports": exports,
        "callables": callables,
        "http_override_aliases_preserved": ["fbcache", "stepcache"],
    }
    canonical_bytes = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["sha256"] = hashlib.sha256(canonical_bytes).hexdigest()
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate frozen SDK public API append-only lock JSON.")
    parser.add_argument("--git-ref", default="e5a00e0", help="Frozen git ref to extract baseline from.")
    parser.add_argument(
        "--out",
        default=str(REPO_ROOT / "tests" / "sdk_public_api_lock_v0111.json"),
        help="Destination lock JSON path.",
    )
    args = parser.parse_args(argv)
    payload = build_lock_payload(REPO_ROOT, args.git_ref)
    out_path = Path(args.out)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({len(payload['callables'])} callables, sha256={payload['sha256']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
