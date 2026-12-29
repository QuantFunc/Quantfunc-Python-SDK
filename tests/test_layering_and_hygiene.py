"""Self-contained static architecture, layering, hygiene, examples, and M6 mutation gates.

This test module is 100% self-contained and never references private paths,
external term lists, or real API credentials.
"""

from __future__ import annotations

import ast
import hashlib
import io
import os
import re
import shutil
import subprocess
import sys
import tokenize
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

_LAYER_RANK: dict[str, int] = {
    "native": 0,
    "core": 1,
    "models": 2,
    "accelerate": 3,
    "sampling": 3,
    "enhance": 3,
    "tools": 3,
    "pipelines": 4,
    "cli": 4,
}

_MODEL_AGNOSTIC_SUBPKGS: frozenset[str] = frozenset({"core", "sampling", "accelerate", "enhance"})

_MODEL_NAME_PATTERN = re.compile(
    r"(?:krea2|krea_2|qwenimage|qwen_image|qwen3_vl|ltx25|ltx2|minimax_h3|minimax|h3_stage2|"
    r"moss_?image|moss-image|moss_?img|flux2|flux_2|flux-2|flux3|flux_3|flux-3|"
    r"wan22|wan_22|wan2\.2|ideogram46|ideogram_46|ideogram-4\.6|zimage|z_image|z-image|"
    r"fibo2|fibo_2|fibo-2|scail2|kandinsky|pssr|seedvr2|relayvsr|flashvsr)",
    re.IGNORECASE,
)

# Real key pattern (constructed dynamically to avoid embedding key-like literals)
_API_KEY_PATTERN = re.compile(r"\b" + "qf_" + r"[0-9a-f]{64}\b")

_EXPECTED_EXAMPLES: tuple[str, ...] = (
    "krea2_t2i.py",
    "krea2_t2i_two_stage.py",
    "qwen_image21_t2i.py",
    "qwen_image21_transparent.py",
    "qwen_image21_edit.py",
    "ltx25_t2v_two_stage.py",
    "minimax_h3_fl2va.py",
    "minimax_h3_fl2va_two_stage.py",
    "minimax_h3_ref2va.py",
    "minimax_h3_ref2va_two_stage.py",
    "minimax_h3_image_t2i.py",
    "moss_image_t2i.py",
    "ideogram46_t2i.py",
    "zimage_t2i.py",
    "fibo2_t2i.py",
    "fibo2_edit_turbo.py",
    "pssr_video_upscale.py",
    "openh3_regenerate_4k.py",
    "kandinsky_imagesr_4k.py",
    "kandinsky_vsr_video_upscale.py",
    "scail2_animate.py",
    "custom_multi_stage.py",
    "12_http_fastapi_server.py",
)

# Numeric constants forbidden in arithmetic/shape geometry inside quantfunc/models/*.py
# (ABI/rank constants 0..5, -1..-2, and standard timestep scale 1000.0 are permitted).
_SUSPECT_GEOMETRY_INTS: frozenset[int] = frozenset(
    {8, 16, 32, 64, 128, 192, 256, 512, 768, 1024, 1536, 2048, 3072, 4096}
)


_CANONICAL_SUBPKG_MAP: dict[str, str] = {
    "_native": "native",
    "_native.py": "native",
    "_enhance": "enhance",
    "enhance.py": "enhance",
    "_cli": "cli",
    "cli.py": "cli",
}


def _canonical_subpkg(token: str) -> str:
    return _CANONICAL_SUBPKG_MAP.get(token, token)


def _subpkg_of(rel_path: Path) -> str | None:
    parts = rel_path.parts
    if len(parts) < 2 or parts[0] != "quantfunc":
        return None
    if parts[1] == "__init__.py":
        return None
    return _canonical_subpkg(parts[1])


def _resolve_import_target(node: ast.AST, current_module: str) -> list[str]:
    targets: list[str] = []
    if isinstance(node, ast.Import):
        for alias in node.names:
            targets.append(alias.name)
    elif isinstance(node, ast.ImportFrom):
        if node.level == 0:
            if node.module:
                targets.append(node.module)
                for alias in node.names:
                    targets.append(f"{node.module}.{alias.name}")
        else:
            cur_parts = current_module.split(".")
            base_parts = cur_parts[: max(0, len(cur_parts) - node.level)]
            if node.module:
                base_parts.extend(node.module.split("."))
            base = ".".join(base_parts)
            if base:
                targets.append(base)
                for alias in node.names:
                    targets.append(f"{base}.{alias.name}")
    return targets


def check_layering_dag(repo_root: Path) -> list[str]:
    """Verify strict 5-layer unidirectional DAG (incl. local imports) + model-agnostic L1/L3."""
    errors: list[str] = []
    pkg_root = repo_root / "quantfunc"
    if not pkg_root.is_dir():
        return [f"Missing package directory: {pkg_root}"]

    subpkg_edges: dict[str, set[str]] = {k: set() for k in _LAYER_RANK}

    for py_file in sorted(pkg_root.rglob("*.py")):
        rel = py_file.relative_to(repo_root)
        src_subpkg = _subpkg_of(rel)
        if src_subpkg is None or src_subpkg not in _LAYER_RANK:
            continue
        src_rank = _LAYER_RANK[src_subpkg]

        source = py_file.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(rel))
        mod_parts = list(rel.with_suffix("").parts)
        if mod_parts[-1] == "__init__":
            mod_parts = mod_parts[:-1]
        current_module = ".".join(mod_parts)

        # Visit ALL nodes (including imports nested inside functions/classes)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import | ast.ImportFrom):
                for target in _resolve_import_target(node, current_module):
                    if not target.startswith("quantfunc."):
                        continue
                    parts = target.split(".")
                    if len(parts) < 2:
                        continue
                    dst_subpkg = _canonical_subpkg(parts[1])
                    if dst_subpkg not in _LAYER_RANK:
                        continue
                    dst_rank = _LAYER_RANK[dst_subpkg]
                    if dst_rank > src_rank:
                        errors.append(
                            f"Upward import violation in {rel}:{node.lineno}: "
                            f"{src_subpkg}(L{src_rank}) -> {dst_subpkg}(L{dst_rank}) via '{target}'"
                        )
                    if dst_subpkg != src_subpkg:
                        subpkg_edges[src_subpkg].add(dst_subpkg)
            elif isinstance(node, ast.Call):
                callee = node.func
                is_dyn_import = (
                    (isinstance(callee, ast.Attribute) and callee.attr == "import_module")
                    or (isinstance(callee, ast.Name) and callee.id in ("import_module", "__import__"))
                )
                if is_dyn_import:
                    name_node: ast.AST | None = node.args[0] if node.args else None
                    pkg_node: ast.AST | None = node.args[1] if len(node.args) >= 2 else None
                    for kw in node.keywords:
                        if kw.arg == "name" and name_node is None:
                            name_node = kw.value
                        elif kw.arg == "package" and pkg_node is None:
                            pkg_node = kw.value
                    if isinstance(name_node, ast.Constant) and isinstance(name_node.value, str):
                        raw_target = name_node.value
                        target = raw_target
                        if raw_target.startswith("."):
                            pkg_str: str | None = None
                            if isinstance(pkg_node, ast.Constant) and isinstance(pkg_node.value, str):
                                pkg_str = pkg_node.value
                            else:
                                pkg_str = ".".join(current_module.split(".")[:-1])
                            if pkg_str:
                                dots = len(raw_target) - len(raw_target.lstrip("."))
                                suffix = raw_target[dots:]
                                pkg_parts = pkg_str.split(".")
                                base_parts = pkg_parts[: len(pkg_parts) - (dots - 1)] if dots > 1 else pkg_parts
                                target = ".".join([*base_parts, suffix]) if suffix else ".".join(base_parts)
                        if target.startswith("quantfunc."):
                            parts = target.split(".")
                            if len(parts) >= 2:
                                dst_subpkg = _canonical_subpkg(parts[1])
                                if dst_subpkg in _LAYER_RANK:
                                    dst_rank = _LAYER_RANK[dst_subpkg]
                                    if dst_rank > src_rank:
                                        errors.append(
                                            f"Upward dynamic import violation in {rel}:{node.lineno}: "
                                            f"{src_subpkg}(L{src_rank}) -> {dst_subpkg}(L{dst_rank}) via '{target}'"
                                        )
                                    if dst_subpkg != src_subpkg:
                                        subpkg_edges[src_subpkg].add(dst_subpkg)

            # Enforce zero model names inside model-agnostic layers (L1 core, L3 sampling/accelerate)
            if src_subpkg in _MODEL_AGNOSTIC_SUBPKGS:
                if isinstance(node, ast.Name) and _MODEL_NAME_PATTERN.search(node.id):
                    errors.append(
                        f"Model-name leak in model-agnostic {rel}:{node.lineno}: identifier {node.id!r}"
                    )
                elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                    if _MODEL_NAME_PATTERN.search(node.value):
                        errors.append(
                            f"Model-name leak in model-agnostic {rel}:{node.lineno}: literal {node.value!r}"
                        )
                elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                    if _MODEL_NAME_PATTERN.search(node.name):
                        errors.append(
                            f"Model-name leak in model-agnostic {rel}:{node.lineno}: def {node.name!r}"
                        )

    # Detect cycles in subpackage import graph via DFS
    visiting: set[str] = set()
    visited: set[str] = set()

    def _dfs(node_name: str, trail: list[str]) -> None:
        visiting.add(node_name)
        for nxt in sorted(subpkg_edges.get(node_name, ())):
            if nxt in visiting:
                errors.append(f"Subpackage import cycle detected: {' -> '.join([*trail, nxt])}")
            elif nxt not in visited:
                _dfs(nxt, [*trail, nxt])
        visiting.remove(node_name)
        visited.add(node_name)

    for sub in sorted(subpkg_edges):
        if sub not in visited:
            _dfs(sub, [sub])

    return errors


def check_no_hardcoded_model_geometry(repo_root: Path) -> list[str]:
    """Scan quantfunc/models/**/*.py and quantfunc/pipelines/kandinsky_sr.py for hardcoded geometry ints."""
    errors: list[str] = []
    models_dir = repo_root / "quantfunc" / "models"
    if not models_dir.is_dir():
        return [f"Missing models directory: {models_dir}"]

    scan_files: list[Path] = []
    for py_file in sorted(models_dir.rglob("*.py")):
        rel_m = py_file.relative_to(models_dir)
        if rel_m.name in ("__init__.py", "base.py", "auto.py") or rel_m.parts[0] == "_base":
            continue
        scan_files.append(py_file)

    ksr_pipe = repo_root / "quantfunc" / "pipelines" / "kandinsky_sr.py"
    if ksr_pipe.is_file():
        scan_files.append(ksr_pipe)

    for py_file in scan_files:
        rel = py_file.relative_to(repo_root)
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(rel))

        for node in ast.walk(tree):
            if isinstance(node, ast.BinOp) and isinstance(
                node.op, ast.Mult | ast.FloorDiv | ast.Div | ast.Mod
            ):
                for side in (node.left, node.right):
                    if (
                        isinstance(side, ast.Constant)
                        and type(side.value) is int
                        and side.value in _SUSPECT_GEOMETRY_INTS
                    ):
                        errors.append(
                            f"Hardcoded geometry constant {side.value} in arithmetic at {rel}:{node.lineno}"
                        )
    return errors


def check_no_real_api_keys(repo_root: Path) -> list[str]:
    """Verify no tracked source, example, test, or doc file contains a real API key."""
    errors: list[str] = []
    scan_roots = [
        repo_root / "quantfunc",
        repo_root / "examples",
        repo_root / "tests",
        repo_root / "docs",
        repo_root / "skills",
    ]
    single_files = [
        repo_root / "README.md",
        repo_root / "README_zh.md",
        repo_root / "CHANGELOG.md",
        repo_root / "SECURITY.md",
        repo_root / "THIRD_PARTY_NOTICES.md",
        repo_root / "pyproject.toml",
    ]

    candidates: list[Path] = []
    for root in scan_roots:
        if root.is_dir():
            candidates.extend(sorted(p for p in root.rglob("*") if p.is_file()))
    for sf in single_files:
        if sf.is_file():
            candidates.append(sf)

    for path in candidates:
        if "__pycache__" in path.parts or path.suffix in (".pyc", ".pyo", ".so", ".dll", ".whl"):
            continue
        data = path.read_bytes()
        if b"\x00" in data:
            continue
        text = data.decode("utf-8", errors="replace")
        if _API_KEY_PATTERN.search(text):
            rel = path.relative_to(repo_root)
            errors.append(f"API key literal detected in {rel}")
    return errors


def _extract_top_level_exports(repo_root: Path) -> set[str]:
    init_path = repo_root / "quantfunc" / "__init__.py"
    tree = ast.parse(init_path.read_text(encoding="utf-8"), filename=str(init_path))
    exports: set[str] = {"__version__"}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "_LAZY_EXPORTS":
                    if isinstance(node.value, ast.Dict):
                        for k in node.value.keys:
                            if isinstance(k, ast.Constant) and isinstance(k.value, str):
                                exports.add(k.value)
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id == "_LAZY_EXPORTS":
                if isinstance(node.value, ast.Dict):
                    for k in node.value.keys:
                        if isinstance(k, ast.Constant) and isinstance(k.value, str):
                            exports.add(k.value)
    return exports


def check_examples_ast_and_exports(repo_root: Path) -> list[str]:
    """Verify all expected examples exist, parse cleanly with AST, and reference real SDK exports."""
    errors: list[str] = []
    examples_dir = repo_root / "examples"
    if not examples_dir.is_dir():
        return [f"Missing examples directory: {examples_dir}"]

    actual_files = {p.name for p in examples_dir.glob("*.py")}
    missing = set(_EXPECTED_EXAMPLES) - actual_files
    if missing:
        errors.append(f"Missing expected example scripts: {sorted(missing)}")

    top_exports = _extract_top_level_exports(repo_root)

    for name in _EXPECTED_EXAMPLES:
        path = examples_dir / name
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        try:
            tree = ast.parse(text, filename=str(path))
        except SyntaxError as exc:
            errors.append(f"SyntaxError in examples/{name}: {exc}")
            continue

        has_quantfunc_import = False
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "quantfunc":
                has_quantfunc_import = True
                for alias in node.names:
                    if alias.name not in top_exports:
                        errors.append(
                            f"examples/{name}:{node.lineno} imports unknown symbol "
                            f"quantfunc.{alias.name}"
                        )
            elif isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("quantfunc."):
                has_quantfunc_import = True

        if not has_quantfunc_import:
            errors.append(f"examples/{name} does not import from quantfunc")
    return errors


def _dec(hex_str: str) -> str:
    return bytes.fromhex(hex_str).decode("utf-8")


@lru_cache(maxsize=65536)
def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


_LEGACY_QUANT_TERM_HASH: str = "cb52babcb5840ff564069421e29bd6322850f6c42f345adcff112ac1a83a93fb"

_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_UNDERSCORE_EM_RE = re.compile(r"(?<![A-Za-z0-9_])_{1,3}|_{1,3}(?![A-Za-z0-9_])")
_PUB_ST_RANK_RE = re.compile(
    r"(?<=[_-])r(?:" + "128" + "|" + "32" + r")(?=(?:[_-][a-z0-9]+)*\.safetensors\b)",
    re.IGNORECASE,
)
_PUB_ST_FMT_RE = re.compile(
    r"(?<!as" + "ym[_-])(?<=[_-])" + "w4" + "a8" + r"(?=(?:[_-][a-z0-9]+)*\.safetensors\b)",
    re.IGNORECASE,
)
_WIDE_ST_MASK_RE = re.compile(r"[a-z0-9_.-]+\.safetensors\b", re.IGNORECASE)
_IDENT_RE = re.compile(r"\.?[a-z0-9][a-z0-9_.-]*[a-z0-9]|[a-z0-9]+")
_SPLIT_WORD_RE = re.compile(r"[a-z0-9]+")
_KEEP_UNDERSCORE_WORD_RE = re.compile(r"[a-z0-9_]+")
_CJK_RUN_RE = re.compile(r"[\u3400-\u9fff]+")
_BACKTICK_PY_RE = re.compile(r"`([A-Za-z0-9_./-]+\.py)`")
_FORBIDDEN_COMMERCIAL_LINK_RE = re.compile(
    r"(?:quantfunc\.com/(?:pricing|playground)\b|\]\(/(?:pricing|playground)\b|href=[\"'][^\"']*/(?:pricing|playground)\b)",
    re.IGNORECASE,
)

# Tier 1 structural patterns (concatenated so test source never self-matches)
_T1_PERSONAL_PATH_RE = re.compile(
    r"(?:/" + r"(?:home|Users|media|mnt)/|/root/q" + r"f-|[A-Za-z]:[\\/]+Us" + r"ers[\\/]+)"
)
_T1_PRIVATE_SRC_EXT_RE = re.compile(
    r"\b[A-Za-z0-9_/-]+\.(?:" + "c" + r"pp|cc|cxx|cu|cuh|hpp|go)\b"
)
_T1_DRAFT_RE = re.compile(
    r"PENDING\s+" + r"MAINTAINER\s+" + r"CONFIRMATION",
    re.IGNORECASE,
)
_T1_PRIVATE_GH_RE = re.compile(
    r"(?:https?://github\.com/|git@github\.com:)QuantFunc/(?!ComfyUI-QuantFunc\b|Quantfunc-Python-SDK\b)[A-Za-z0-9_.-]+",
    re.IGNORECASE,
)

# Channel 5 structural patterns (Tier 2 & Tier 3)
_NON_CPP_RE = re.compile(
    r"(?:\bnon-" + "c" + r"\+\+|(?<![A-Za-z0-9_])" + "c" + r"\+\+\s+connector\b|非\s*" + "c" + r"\+\+|(?<![A-Za-z0-9_])" + "c" + r"\+\+\s*路径连接器)",
    re.IGNORECASE,
)
_CAS_DEFAULT_DOC_RE = re.compile(
    r"(?:\b" + "cas" + r"\b[^.\n]{0,35}0[.,]12|" + "cas" + r"[-_ ]strength[^.\n]{0,16}0[.,]12|apply_image_" + "cas" + r"\([^)\n]*0[.,]12)",
    re.IGNORECASE,
)

# Strictly separated allowlists: Tier 2 public docs vs Tier 3 Python code/docstrings/raises
_T2_ALLOW_UNDERSCORE_TOKENS: frozenset[str] = frozenset(
    {
        "apply_image_cas",
        "apply_sol_on_pipe",
        "cas_strength",
        "sol_config",
        "solconfig",
    }
)
_T3_ALLOW_UNDERSCORE_TOKENS: frozenset[str] = _T2_ALLOW_UNDERSCORE_TOKENS | frozenset(
    {
        _dec("617564696f5f63726f73735f617474656e74696f6e5f64696d"),
        _dec("5f656e67696e655f737570706f7274735f747261636b365f6176"),
        _dec("737570706f7274735f747261636b36"),
        _dec("747261636b365f656e67696e65"),
        _dec("6d696e696d61785f68335f747261636b36"),
        _dec("736f6c5f616c69676e6564"),
        _dec("736f6c5f766165"),
        _dec("6477645f706978656c5f726566696e6572"),
        _dec("6477645f6c6567616c5f6f757465725f7772617070657273"),
    }
)
_T3_RAISE_ERROR_NAMES: frozenset[str] = frozenset(
    {
        "ValueError",
        "RuntimeError",
        "UnsupportedFormatError",
        "DataIntegrityError",
        "UsageError",
        "NotImplementedError",
    }
)

# SHA-256 digest tables (zero plaintext secrets or internal terms in public test source)
_T1_IDENTS: frozenset[str] = frozenset(
    {
        "098b546754277425a59560b4db41c0201fafc6ffe5c1e2e1631c33d260e03b1d",
        "0ef0969ec9a3407b355d1c109b5a87bf1b38162cd5c5e0063136b512f6314bd4",
        "0ff696151b289b31463cbfb341c5a7256833f5cb11ba8f1aa0f72718fa16272f",
        "12119fae6d588d58d4aabbc8bb331e91ff81c06f52387dd1f13966c1d985e80c",
        "218abb7d994046322b68c2e9b990d0212530f06cb64b1e8104a1813113458c0f",
        "259f15b6632dc19300e92a4cbe258c8addaa9b17d1dc981e0f3649d7927b2045",
        "30cf8a3372a12e9ff33e1e585eb52e7eb7730069c2c246a0695f44318ba61c92",
        "3df3a8ff18237f04f2262ebf3ea8c8dd14340591720e1ca4847617408da8e4f4",
        "3f5e03687e420d02c5f01d0ba48a71eda1783f6dcecb88a9f40734973814c456",
        "478f9ac0b54eaa5ece73640e7d0295fd6f4e4e61a0bc7fd2696ea08b984e063d",
        "54e8ad25797e3897b688a7be93bb3fb9f393326fbf02766e0b8d884befa2f826",
        "609a4acc4deadf28cf4d1febadaf6f80c5677cd4556e799a74109b0fd3268b4f",
        "628612b803c647a7de70f0306c6bbc489d8b75e6ffef150b70a1553a5a7abbeb",
        "6d42265e972027170263fed83fdc1cdb94d4d21e82de98f85ab9a424c3e55ea3",
        "86428b22de5ebf41bea7fc9c9165e1fa008001e9e9792511d2c65935ccbebb8d",
        "8e06fd02c01b37feb254b42adeee1c05caacc0eeb8de44116c410cba6c0ad1ef",
        "99e1ea0dc21155f199005f8c0bebdfaab72da093e94882e313aa2e92048cb36e",
        "9ab6eedf5b4dc9611998282ea7839c43300d9a85fc08abc51d278d23b1238a33",
        "ac03c4104fc26943e79f2e86aecc1b94a3aa59a0e9f97003d4cf65fcd69ff966",
        "b09712244e784538c7cc23ff43c0fbf4e3257bfd86ee7fe99c5117b6707f1e04",
        "b345b7ee005cb7b51404832b40541792dedbb37a01a892a2086a2205f07ba430",
        "b733a316346377f4a3211f758ec4d5f89f9b617d6cb4b39ab0a6cf93f45ffed2",
        "c4ea68822dbc6b64e41f464cc0ddcb4d2ac7327e542f1b7fc53c150f3af2c14f",
        "d9121033e6f6e27a8907f99080076da779ad7fc3916d17280ed234ad2fc3332b",
        "de53fff8f4331bab20f3ae9d185b0dfd528bfbc7ef6607fe1b0d7a4e895109b3",
    }
)
_T1_NGRAMS: frozenset[str] = frozenset(
    {
        "06394f870e867275a9396ebbbaa54ee0494a12d3d29acdd46e231441c0dd12e8",
        "217768b4c8f5b763a489663dca2c15a4d86a3917a03f7d7c132c3863045dd276",
        "4363428c5f5590a68309131b813561e3dc43a4338f917a661ab21abcd84dc731",
        "8b4d2cdf997a6b3b27dc36cb0c7079035b06c385f7af81ee025edd73541cec98",
        "a66da16e9e83604f964dd1a05f426da634b780e0e058298a9af72a9a37bd286f",
        "b68938c33eaa0340d824a7f19d06fd902a8e2602bdc202fc24d3f773364e6a94",
        "ea13730b0b9b3b714a1f7535e5e015e4ea5f8be3b37c31d52d05879242a142b1",
    }
)
_T1_CJK: frozenset[str] = frozenset(
    {
        "7ba00927dde9122f96860ec7221e00a828ad0c5bdcbf991373d7e0a9aa4a9279",
    }
)
_T2_IDENTS: frozenset[str] = frozenset(
    {
        "029a00824aff3f56fc751946a670b262aa95885e33af6cca15973fa087e12949",
        "06269721b3d395fb79d0338485d7e4509843c7657d7df1d31b639814a2bdc6aa",
        "069b658b0326763216a40c84d8dfc9b0ed825c91eb844f609ff60454b00bc55c",
        "06bd2e58dd7c96b1cccea05b2c83ec15c41698ecb477c092fb098446ad2ede7e",
        "098b546754277425a59560b4db41c0201fafc6ffe5c1e2e1631c33d260e03b1d",
        "0af600277a6ea71f7e16f50e842fac013392d33d7d20334862ae67d6efdc9eb3",
        "0b42409fb0f058058df973535777d5ab5861142e6bef7ecfe378936c9b420f45",
        "0dd35a397dbd0cf7c6d56cf7fca60063f0352064005c09d2e41b75db49ca402f",
        "0e8501e7304489e95548844cc398f456c489ad6d93dc32e65bd5ff8be8f2e829",
        "0ef0969ec9a3407b355d1c109b5a87bf1b38162cd5c5e0063136b512f6314bd4",
        "0ff696151b289b31463cbfb341c5a7256833f5cb11ba8f1aa0f72718fa16272f",
        "101dfd46b498c067a3da88e2ba49ea04818838ed7ae2a8fdb3d12ce4f765ed33",
        "12119fae6d588d58d4aabbc8bb331e91ff81c06f52387dd1f13966c1d985e80c",
        "1487590274a9115ecf9b2db0375fc9f96ccdf98e1d5cba1ebae48f454955a50c",
        "15cbc6ce0423eec1c532b1c2e0ce209870742076d82ac4cb65f8f5f738f6589c",
        "1a913581748f4525cd9e95cb0c8b8be947f0706e695f9aa7a59526c175785301",
        "1af58b189f8e6c0b36b6f974805707f25e48aabd5faee403007408f64e28dc9d",
        "1cfbd7ad23ba6eedcc6907f9faa6ac41039c05d5695a02d5c2ffc03a8d7d80a0",
        "1d944677ba1ee5bd215725759798786d68142f9342a0fef6955473bd4a04527c",
        "20cb29728d922417a764787cf91832cfa8bbcfc0152a6220244869e89c766b4c",
        "217dff5561e2781337cca89f268490d5c86113042f7fb050d612c5378739ff6c",
        "218abb7d994046322b68c2e9b990d0212530f06cb64b1e8104a1813113458c0f",
        "259f15b6632dc19300e92a4cbe258c8addaa9b17d1dc981e0f3649d7927b2045",
        "275c44eb35f6d6239879471e0718085f0311384bf98d450dc1383d0bec57e80c",
        "2acf857b8d782f76be273fa5b053bdc96ef70c87ccbc4c43f4b517d0823fc141",
        "2bc8b681f42a32fb46b08f8817670d4691bc437a9979728483fb629741885ec7",
        "2f4fd1be015dcbcf24aba2fb99057c06101215896ef11448c9a55d5c64963c07",
        "30cf8a3372a12e9ff33e1e585eb52e7eb7730069c2c246a0695f44318ba61c92",
        "31de72fa580dee1861d6e719d636bb9781c516bbec853455b9b8ce6b4ade4416",
        "31fc85d2393a405cd73611240f448097c99df522f7557c315435b61a4b2fb0c9",
        "33cf664958be8b2221f2f608e6befb14ac42949d2870e0fce7471b3b05e72752",
        "33d8ce420e65b03cd89a4de87decd82e0c0358e10e96a31738ee16f0c41059b6",
        "368935e3a8a345089c38547e51e0af2d49b625c8c287bff2f515c408c492c66e",
        "3914f758cf7f1f4b05a004cdb4786c9603ed65c3bbdbbb056980f6f0b34e28d3",
        "3d95cd82d448c58fff35c3a3cbf124ce4e385adb3de5222cf3e776fd29e21bf9",
        "3df3a8ff18237f04f2262ebf3ea8c8dd14340591720e1ca4847617408da8e4f4",
        "3e7572d78adbc32b21c34d8d78bb2e86e1880c9b4dc4d498aeee95b022ae8e09",
        "3edbd67a4e33cd9d9d30d7e8e2e915f1557deb987a1e3f5b4dc29fffc67a2a09",
        "3f5e03687e420d02c5f01d0ba48a71eda1783f6dcecb88a9f40734973814c456",
        "456477e4cbab7113c4bfef8693f6b6579f06ee5df0f7ca76456b0f73dd4a2d56",
        "45a156b1935379c11a6cbd5696a78361621e267a11174d6d0784fd6ba674c608",
        "467f4e75096067722f9e559c4f0a96a150cfa21572f3411d9eda66f3decf5255",
        "478f9ac0b54eaa5ece73640e7d0295fd6f4e4e61a0bc7fd2696ea08b984e063d",
        "47dd447011e938525bc3f4cc14c79651c429b30013f5369c23655217769f31e6",
        "499a97ccced1afbc3a262a969058d354a6347353c36c951f4fc4631596dbb3e4",
        "4c3b07f1986f0bb6e070b3e9f583fac807ea884d3fc8a2a5e3b3e9d538e0e05c",
        "4e41bafdce36e630a1fa4033a9ea8bb33cdcf33d761639368f8ad423571bacdd",
        "4e8ea16e6482b6735dc3e96093212cf57758e7e3b373e42defe376e9a2d80b1f",
        "5027b881254f8dd50a2fd7940af1f096747d8ada65203736f4076e836300df62",
        "515f3f510efacd0b0a709746b30f5674b298a6fbed90b150d930a11755031b58",
        "534465ea914d71988279f999e1b8ac04b1445803a092de172709f03109bbfca4",
        "54e8ad25797e3897b688a7be93bb3fb9f393326fbf02766e0b8d884befa2f826",
        "58dbd792f1fa2a8ae107ffee3d2f146466695ad81cc5f2a5cb8087eb8f0f3495",
        "593a671afe423b12669aab5a34149ec51f6ad4cd88a5021b93ae7b6f90bcd5c7",
        "59f350bb802b1abe28c325f1845d145c7b1185335c32d9dd433f172bf46dc321",
        "5a1c29bac810eae8fe54d144099ca8a817832d7d4920ab43067a660fc65c131d",
        "609a4acc4deadf28cf4d1febadaf6f80c5677cd4556e799a74109b0fd3268b4f",
        "616a167bfc14894714ba17fbc3457e06d0c8e7bd484f523de51d683467f75e90",
        "6210ea4efd9356786c1346d66106dc378445d7e792a8e20d8cc82f53820d63a7",
        "628612b803c647a7de70f0306c6bbc489d8b75e6ffef150b70a1553a5a7abbeb",
        "6330bf97c2e8fdae92bd47b45ae4ce7812550d8c67c007bf337a567d2d78564a",
        "659fac591e713b37b0c93434e195aa36aca0499ed224706c447e2e17ddc4a757",
        "69b7c7c5771013e93babfbe522b6b696c6d1fc9422cc324f4c2461ec14b5e22d",
        "6a406152d00694615f91b8b047dc939d75c834790e521ff3997e3734111518e6",
        "6c98d71b59f181dca6e99e7a56b80d95d73aa0b1be9687da225b2cd478d983d9",
        "6cbbb54d4652c7050f36cdd909badcc948efa0473a7931d51d1068e420e835f2",
        "6d42265e972027170263fed83fdc1cdb94d4d21e82de98f85ab9a424c3e55ea3",
        "6d5b77ef420890cbffc1012c3434f16ae63bc69bfb075f792c71791b71c685d4",
        "6dadb3c2db037b7efe8c248e05ef039d0d78899544d7e82dfd6d8aa0aec3bc37",
        "6eeed045dcb241007ca397dafae9c3eb21ed7e13f757c971f8d21442f4dfe5ad",
        "750b43de8575782cdab310794ff471f270a01c4115fd62f9e68fedf805bf7263",
        "7530a433da60e8cb624567e0fa28943f14d3d1ff2795970895523c3432fb233e",
        "765b1a43f2f3e353f37fb47f2682bb3152ebe4bbff9947fedae30c609c3ccb30",
        "7a4a8eda84a4afcd252809e325a5ab8baaba3de92a632061c7239f997926db1a",
        "7cb46650fe3fe01d1d7053c90f5eabf77eab0833df4d72ec17ce7ae62e309e2a",
        "7e9ef9f7d01ca5bc8797c8054eb91543c911d65195145385285d853b7911875a",
        "7fb779beea1f6d50aa6f8f9a9ed12d2ef27caa3f6a5f35fb71979b5b634f0667",
        "8094895940c5a1ff53f26b63ca60dbea4711642163c4589aa5933335495696e6",
        "8247182523b25424c2f612fbdc9ba5d7b0127da371b559c38915ded95af9960a",
        "8437f70e17dc7d5bba82cc4d80da22a49872cbad7617e10bc7125841f873f698",
        "86428b22de5ebf41bea7fc9c9165e1fa008001e9e9792511d2c65935ccbebb8d",
        "868f4639d49d3c0a6fc78aa09eb0c5fe072d406d973be71b441c837aa7cfc407",
        "8723df10a201ef4a7352537a24379c500c507611729bcfb337b48022327e769f",
        "874e5e9eed5c955c658e18e78f9fbb817ebfa60aeaf6e6aa562eb529d81d163c",
        "89538c7c53703d4fc70680b501db857dda85dea748e9af25afe1e136f130b237",
        "8c632dbf0400e74f40010874f75075986037afa20533fa8e80846bcffaddbd70",
        "8e06fd02c01b37feb254b42adeee1c05caacc0eeb8de44116c410cba6c0ad1ef",
        "8fafe9554e6bb27ec13e66c41832be3eda1e16459d6e154a6f2ae9b0cf2b5fa3",
        "905644e45358970f02da4e431962ff933cec3b5ee2ced9f24e884071b208c768",
        "90e998a9b4e0886edf537345449bb3a03da93b8758b09a7c39b846e5fd0ef50b",
        "91717453347c77114287fc2752f57c7c0cf970fcef5c30637a35e5cac9504c60",
        "938bfdc3ca5e24059b20e3da655a34e0a9907f365499ca3c68a95a65cc6a848a",
        "95736af9feef2e31c9bfe4b91610014f69f9bbfc2c2cc86c863cfd2944579819",
        "97702b16a76a25e794bce2071c6155e09fb754c96c6d61da83637724da2c9256",
        "98748d57796a9cb1485c11845b18dff280f98624492f1810ed09aac9411a9f41",
        "99e1ea0dc21155f199005f8c0bebdfaab72da093e94882e313aa2e92048cb36e",
        "9ab6eedf5b4dc9611998282ea7839c43300d9a85fc08abc51d278d23b1238a33",
        "9b925f8c3166e0940d7d9f69e3d2468f032675e9582a46d5897e05f7377c7077",
        "9c2a61677ac1165387882bf0c963532783ba646b399ce10c3d8d1ed48db7af18",
        "9e61b39f3b3cee757d06f167681b9cb19fb30dcb2fd3008154342e49970b4b4b",
        "9fa6b973c6e8e9bfe9ad3e022c8e1d69d4b5d604bea5373840a7dfc74fb6b30d",
        "a2d373a2107f5d075410986f5fcbb0504b288d18fbe98b901bf8b3e30ea2b490",
        "a31f8195b02d3c42ceb75621ad5d652056d73fe80c086d5b6d49d880f43d42b4",
        "a3525de5c5ea41594255056c7cea7a05a5b68945cf0c662a20e171de14139d6f",
        "a38d3c0eed2458f86c2829505812c69a63cb9b2479ee6ab4d9c60624c2053502",
        "a41c8f7ae14265077a7ea45c4d7ff6ea62ace47d2fe31c23ae220ea30370b1cd",
        "a4a4ebcfc1460be18489dfbe41d3f156c56bd0f97174e33611cfe4634aab790f",
        "a5b90a545593974c9c7954e209a02f7e648472412439c7ebe0409e2527ccbfcf",
        "a678fee05d135058a430b15407314d911028ab59df844da3fced1dc772297324",
        "a73dd49f58f4016366c5609de4361c114e8e9bfe83a63c4d182d49c9a5d853df",
        "a7fee42da3b323c5c59490bf8203c43788d852a2fe4429766f9c80b0dfb9bffa",
        "a8836a6a08a39150ed809ebf0df991cd02139bb796669222f712033e359db538",
        "a89193f3711edf9f829d074196f9847e73291b47a1054afa027e0cdc1a59b836",
        "ac03c4104fc26943e79f2e86aecc1b94a3aa59a0e9f97003d4cf65fcd69ff966",
        "ac38df7f01bf5187687ec9910e5c9bc785ba820f097a27ad7d05eb8f13fff30f",
        "aefc45b06b8160bc000d72b45d8f59098bb162fd60ac008f88df35bf1ec9dd0a",
        "b09712244e784538c7cc23ff43c0fbf4e3257bfd86ee7fe99c5117b6707f1e04",
        "b1c85c7db1cf59dc842ed5dd1991b4d5510212a07c629596bf0dd441d64c9fc6",
        "b345b7ee005cb7b51404832b40541792dedbb37a01a892a2086a2205f07ba430",
        "b494d2bbdd19ddc7ad1d0e23a29ef09510217e09565bcffddbbb78d8fab2f363",
        "b534977317e02c868751ad75661afd6f9ba777b775d794923fdcfb95eff603e6",
        "b5b6f245a91f79f2a6a5ade94513377b41c11afbc299d94432272c1bbd79ba3c",
        "b733a316346377f4a3211f758ec4d5f89f9b617d6cb4b39ab0a6cf93f45ffed2",
        "b899a596c6e0b8530a74e073f4b8c95532a52b5c2f57da7c4e0f9c56461d02be",
        "b8d96e993912d02fdc179e8107b09a10a31e2dd9c1d42b70e1b1d8572f60c5d3",
        "b8e95e32f53e281bb0a6c7da7c1b2366ab88808c3eff2ce5a580005566d2fea0",
        "bb45257bef8e5482cb5919418ba1f38fd3f7ff12e646c31cc15543d7f7fec3dd",
        "bc29a460637eb9f3a6ed2c7ba6fbe2aaf47d79e018df44dbc9f151c2cc69d336",
        "bc4cc1e13e348d4eff5c896efccd579e471accf9ea9ba35c5feedc2cb527f9ab",
        "be0a29f7760d9b94111209ca95984c2942d336df8003904bf1200dbaab318fee",
        "c47cdd89b7b71dae69d7d7e233668a4176709b0b059f3dfa714b999335281114",
        "c4ad9103687c22d8637cb2c8d51b2035148c35d951911647419e798ead711210",
        "c4ea68822dbc6b64e41f464cc0ddcb4d2ac7327e542f1b7fc53c150f3af2c14f",
        "c6b9bbe657ba9981d66bb298b20262f7b1751188cee94b8ba31ceb167070cb00",
        "c7e07b17bc7806e8e951af4fbfe110e537fe9e9f9298bb3f021c4ab204792c68",
        "caea815fb10dfa9a2d12fd29fff8edd828106817078c39ed960c73c692100ecf",
        "cb52babcb5840ff564069421e29bd6322850f6c42f345adcff112ac1a83a93fb",
        "cd55715056c3822f6ad1b7df23ed07ae8dd0b8787a7dabc7f2c3bfd93019347f",
        "cd63a587aed1d881d626b1e36840ab867d55283eefd21bb9def3f0a3298f3cfd",
        "ced83e3f1de6f309a7f31103e2cb37c542b61646af6522baac67823d344bc757",
        "cee068b0fc91f94a298d3105d7dbf6ff2e5113d9e34478aab397bca1afb82723",
        "d3ef2a5db87a473fed69bb194ca8d141b8fa6f0b4810a7493b28abe3c02ec567",
        "d49b5aee6a5ad4ea92478e82c8c3a1d2ed61ea25c9e6f11d0d217febf083488b",
        "d8d7278da44a5d110ddba9452492de2ee4578596d46910d8eb32705649f08598",
        "d9121033e6f6e27a8907f99080076da779ad7fc3916d17280ed234ad2fc3332b",
        "dacd1d396ab5027407e7a843d66fb72463086f1149e7eca4860c41da82a14f98",
        "dbd0cd13842c526698ea9ab0a028ec5567bbf8ad261bce41c8325923079c9c37",
        "de53fff8f4331bab20f3ae9d185b0dfd528bfbc7ef6607fe1b0d7a4e895109b3",
        "dfbda1ebab14a7fc20e558db1c7098bdf183a1c1d36fa834df0b65e047b847ff",
        "e5b9e75a3963191943d6606c6614f2886f9ca086ff56b0f9f18ee8ad9598548e",
        "e7cded230b2c6c0f6d13fafe963e624fbdcd459182557f5249f8025ce2ae573d",
        "e942cd37257bee708a1e33ed268ffba699332fb4a7ad20b47542e86192640259",
        "eaa39896ef3ba6feaf79d4e1fc02475ba4cb7cab92d9f51965cb30cbd2dbe750",
        "ef0ecc97a9e678e23ad77ea341fd81fb27bb2e63608a6556074ca2225ae69330",
        "f3b12862a15f88906530af32a6aa65d8373f3cddea5350f6b92e48c5e8b9b0db",
        "f5e4794acb25ead7631395950085f3871f0c5cb1f38b8cf3bcd5325bd5755136",
        "f8f9b73ba07bc5975d02bb647aaab157c4556320e94f32626668274a781a3592",
        "f97ddf1dce40967440cdb701d0de4cf7e516795788b02b327484299846a3c088",
        "fb9a865f145c4ed67caf7c51342183fb21d5c79e0490c8fe210b0ccd8e964df9",
    }
)
_T2_NGRAMS: frozenset[str] = frozenset(
    {
        "05abaf6fcf08966013f007b0f6ce98932f4dd8fa1192973a1069d3a19750b701",
        "05fd8cd4818452e56c5e672966a7fa85265a79bb3ca81f1a143eeeca8a6f4d61",
        "06394f870e867275a9396ebbbaa54ee0494a12d3d29acdd46e231441c0dd12e8",
        "09b7401ace9d8bb01113ec17e32560c10900d9307bbe99ed14fb769d67dd1870",
        "0e6d30b954c1ab147bbf1b00098711ce5e60cad335356ab73d2668d1ad853257",
        "165df3008fa83fab7516de1c22f3ff726f8f941757d4b03c7ee4a51e7664578b",
        "208abcfb11c4cf6e60f8e99441ebcfd18cc2224a762b8a5dc44a661062f2413d",
        "217768b4c8f5b763a489663dca2c15a4d86a3917a03f7d7c132c3863045dd276",
        "25fd8689be60edee438dd816795a81fe09150162bac78c834002d4c74e1a53cd",
        "294ca5a1d8901856d7515f43c32ff23c3c7a18867e58349458850e8817979b64",
        "2a01dd49ecae078c4c2bd05c4a78ddfe04db964ddd6b4ef480f77727296bf038",
        "2abc3036798967bc540da575f72f852360f9b9afdd8d380e184a43309031fef3",
        "2ebbca16c9855859c81aaae23dbb4c2332e046d17ca6c3186fbf50c825874e2c",
        "320787e89f1762df052c795331ff3edad703fe4c328c0631b31d3e0cc9b357ce",
        "32d716724dea1b072bf9a7d2180e01253e4be030edd665dee6959033d7b95923",
        "37407e0c564c798ad9d4292e4d85aad76550fb0913578f48eae8f3e3b3f4cabc",
        "3b30c6f8e8881639636aaee198aeb81e813f1fb7a22c5c607890c7f69786ffd6",
        "3b862684437efd6e980fa80a43ee5712c0b677d43013632bc70b184975df1dc2",
        "3e6dae5cf565157b4aa84bb936ecd0344d468a047b6598ba259149c7b87c107e",
        "4363428c5f5590a68309131b813561e3dc43a4338f917a661ab21abcd84dc731",
        "4792ddaa952d0a38cbcf92b60a167b0f61ad30aa288f2013b016e1ce981fcc65",
        "4f71a1b4ffdceb9d28b77b6a5b3a2de8969ee2b01edb80633d0108fd7ffa25f4",
        "518dd425381fc5b580f5cb3a2e11234b0fe5fc024c15aaf33f276233b384f7be",
        "58af34c503cb43a3200ebb0189404938fdd3a81c9190df8613252a192bc893c7",
        "5ca8713885c0e0a1959a47ccbb3b04acff716f0ff848aeb16fb1a31c67c0bb5f",
        "5ee969c22884105080353a744d69466e843b0691ce4ac7554264a8c374c67634",
        "5efe4e1d02f751eaac4590ac1ca71756f3b770a4522a416ce11ead3fa6c48192",
        "63dde4c6f10d370db12bc6ab80d9fff5b491e4650014dc2462c504f7cfaec330",
        "6ee95734e5f70f51f67cdc97d6f652d2188e61be02cd00806e6f78a5c50c04bb",
        "6f2ad0eeeffc18a3f012fc9b611c4f80cd4c24b480889817d5472e84df12caf3",
        "6f62e7091a5dd24594483a4c3288edf3b8edae9a6ded1ad7ba523fa27908f35f",
        "724abb5eb9005a7b22a7339890fb90af1e3a631f40f3e28915c15e572b508b0e",
        "7592c2fa69ea2ed65f5d7552a39827552b0e1f3d118dd6e61133fe3cae883cbd",
        "7759d1c709c3f512135bd00793f96db1f2c2d9dc2a8aa7c3d68bf5b5f8dd3501",
        "7976b72f434cd4bdfd093473a219a94c6f79b8a7b3823b1e53af1a5154afc5af",
        "7b8d6935a3db76fdc71a6d11f5474b5e1e617a6f598bf48c0bdde63870f474f7",
        "7cfc0fb6ec39184dd8ddd75618974f31c7c4d230079896769031fda436d718d5",
        "85884813bc1a5a793df298ba88c63871c529a6ba3f0b9fd88a1fbc737a3a8341",
        "8a6fac9d4f2f8c2b3acea6ccdde4df58c5bf09216d4d6f685f93d114f7a764ac",
        "8b4d2cdf997a6b3b27dc36cb0c7079035b06c385f7af81ee025edd73541cec98",
        "8bd8860d6c2fe78784bc3a20e8d28d6065dc8bc6240f6ce55ed0abc80374f79d",
        "8daf9b77b8c30f3ea87e6f1c21ac69ee9c096e0010bcc7a6d3e9fde929767303",
        "92c8c846f82364b709a28adfbaccc8650f2f85d16c154593f81f62d91023bece",
        "93b80a4666b28c66862bb022d26641d1498ad4bc934198ec27f9a62f52c83220",
        "97f447631cd363bc52f8b5442b51ce2f5a2a17a1ccc6f9f4e2d69c3ef932d966",
        "9f10df2b25e4b9d09f0ba203c5956b92007ae91f7aad5637d068b95c95bc6906",
        "a0e77c66a3573b80f7e9a1f433222d4c9a64477ae170fee22c36781b2eb09a08",
        "a286787f2c88669745536d4606e2e348935a4245f1f8556b29dc3cfc745c350c",
        "a66da16e9e83604f964dd1a05f426da634b780e0e058298a9af72a9a37bd286f",
        "a7e269a430e7612500a6045da3a0450d76f064aac355ef4a56015242ab79a22b",
        "b20fceee0fba40ceb02b28aa5c2c0ed5c1fd201dffb7dde023b2f7dd8ad2af0f",
        "b68938c33eaa0340d824a7f19d06fd902a8e2602bdc202fc24d3f773364e6a94",
        "b88b507d25fc1b7a048fbbba8b5a48ac05e3665da01029e1ed1320875d08a038",
        "b95f3e2299296c583121f8a5ea1ff18b4000100db34d9cec4ad549974e96fda6",
        "bab94a034fe0c3a783faae0ed6a32e003c222275d1f3e228d6cf4c3632a0bb13",
        "bc40a1faa6628d3802a6b85402de7e5893811e70fcfb8200116979cdac8f1d6d",
        "be4d7c62ffcb97fc7e199d0c624a21d318cf3c24b6a9b39427c405bfe5bc8536",
        "be84b9c358f0a2524043baf4bc53b77c22ad4520b8b43d903a2d09170692f638",
        "c01ae5a0e43b845d65ad714eca0491552eee1531a9b729850708b5252828f29b",
        "c75387dca986a52c125d96a68c24c5c9e3ab3ef5052e0f260a3d0b36737855e7",
        "c9d2ed84dea448725a46a1d342da3e58f39e01b8e90f5da3e4e0534f67ac012f",
        "ca9397413e4e2f19decd65fe7eccff440fbc67023efd71e38c46dae75d9f994f",
        "cb5ffd846ed6633e3de2c13b702b90954ea387e17b707d3001f491e524e26070",
        "d3a727191b6556e8fa6a041f9827754b604fe2a2c60852daf9dce42acca4331e",
        "d73622e4f29e6ff333c69d5fc9c182d3b9fbab8fcfe91497a878d958a440f728",
        "d885d4ff47b4f44a578779cf7e38afa478d58e6550018d7f4d29a5f0a17f9395",
        "d895c35c1adc452fde8b391367bf71ef8529e309d69a43b37f0fc99ee9e7c20d",
        "d971ceac90d743488296af6f3a8ef608e001d948331822f457ecb6dc0180d073",
        "df85e3641ae800743958e80ba97a08f94c44054f532c391bf4d98e1fde51f4fc",
        "e380bf3163cac27cecce5368f61799da8c4fe0199e9bb05344da9911f78c807c",
        "e5c4a309b740e506184def505f65857460e067478ac23670805b98779bf462d6",
        "ea13730b0b9b3b714a1f7535e5e015e4ea5f8be3b37c31d52d05879242a142b1",
        "eb298f01c5362a4f4965839bd613bd2f8361ed4eeecb0258eaf93b06300b1607",
        "ee316462dd878cd9e7c4eb90ff4d1d3833366e2d9f6fee7afeb0ac5084a671af",
        "ee6cf829f7463d2b12a2c8474ada8d9c854f4f8f0ba25018d45a70cc6b6b2152",
        "eeb1e6ca3efbe4222b4b72dbd82e6902446de5adf09cb09b4703dc1b40b1a6c2",
        "f605c32a288f27158279aca3f868c30434d22b4da3900d5a8bc040bafc10bf09",
        "f9ca8d9867d327683845b0646ad94e23bfdeb308001d33e693e73f501a1330c1",
    }
)
_T2_CJK: frozenset[str] = frozenset(
    {
        "005efafce26346c229c938109402b9249e8c5673656dba3012b667c8bf1c45eb",
        "03007c9cd66e98c0c785c6401007bca8f7b81a908299d6b9432f4aca2d2131ab",
        "0eabca905cc04e46b8ce3f237c160b668d02f01d483ccecd5cdf3a0f8e4b5a7c",
        "1c183e690a9a315e88a7108d5ddba851d404f1690ed9f72e7ebc7fcd7b70e5d7",
        "1f7240b01caa5b62ed54a4c65c99d4812588f163f1474639a102e8606e615ba7",
        "2225e892afa1afab9e8775e3bd3cd0782d20f618dcf32c078938215296aa1bde",
        "2bd74e636e2cfb65b12d5bdc2bd4e014d15daa754f44f3bc3b94ea21d733101b",
        "382960a6fb936f25087c3336121fd939385827247f33f1efe16d14c62aa4f586",
        "3fd4635543b85da407f070ebde6a72363256379be7b92455a6827cdb88a045cb",
        "4aaabc20f64066ace188ce4ff22d89076601d3fcd7a3b0034864d66b256b6319",
        "57bd66debbfd66425454af92274847fc686ad75e414cfaad39f5961479059871",
        "5ebc42ff187987fbaa5b0a22b07d2f92cd2a2a693125c8427559c6248479993a",
        "6387258b9e8f1ca566cdc9fc99a27d44e8d711ea44c5f55c3c310f0950981ee4",
        "79fe0ace3c52ae7e6d6bc1a95ee1c81d46bf468742eda3763b8529f6b7b2c902",
        "7ba00927dde9122f96860ec7221e00a828ad0c5bdcbf991373d7e0a9aa4a9279",
        "7eedc29d14dfc77c8c8704843d002d42488b7cd6c6a27a5c743727833620957f",
        "8ddd40218dfecfecf3cd7989f02ef4237d148826f580db0fab82d9a533df51ca",
        "cb52d5a847adbb19e1ffd6f5b0ee31832ad58059b7967b59c1746d0767aea555",
        "d9e82db8d69e8d44d18b47b602ac8276f16ea2911c27a28e6071f4c1e2be051d",
    }
)
_T2_SUBSTR_BY_LEN: dict[int, frozenset[str]] = {
    4: frozenset(
        {
            "cb52babcb5840ff564069421e29bd6322850f6c42f345adcff112ac1a83a93fb",
        }
    ),
    5: frozenset(
        {
            "2bc8b681f42a32fb46b08f8817670d4691bc437a9979728483fb629741885ec7",
            "4e8ea16e6482b6735dc3e96093212cf57758e7e3b373e42defe376e9a2d80b1f",
        }
    ),
    6: frozenset(
        {
            "101dfd46b498c067a3da88e2ba49ea04818838ed7ae2a8fdb3d12ce4f765ed33",
        }
    ),
    7: frozenset(
        {
            "15cbc6ce0423eec1c532b1c2e0ce209870742076d82ac4cb65f8f5f738f6589c",
            "5027b881254f8dd50a2fd7940af1f096747d8ada65203736f4076e836300df62",
            "a678fee05d135058a430b15407314d911028ab59df844da3fced1dc772297324",
            "a7fee42da3b323c5c59490bf8203c43788d852a2fe4429766f9c80b0dfb9bffa",
            "c47cdd89b7b71dae69d7d7e233668a4176709b0b059f3dfa714b999335281114",
        }
    ),
    8: frozenset(
        {
            "6210ea4efd9356786c1346d66106dc378445d7e792a8e20d8cc82f53820d63a7",
            "6330bf97c2e8fdae92bd47b45ae4ce7812550d8c67c007bf337a567d2d78564a",
            "eaa39896ef3ba6feaf79d4e1fc02475ba4cb7cab92d9f51965cb30cbd2dbe750",
        }
    ),
    9: frozenset(
        {
            "2acf857b8d782f76be273fa5b053bdc96ef70c87ccbc4c43f4b517d0823fc141",
            "6c98d71b59f181dca6e99e7a56b80d95d73aa0b1be9687da225b2cd478d983d9",
            "8fafe9554e6bb27ec13e66c41832be3eda1e16459d6e154a6f2ae9b0cf2b5fa3",
        }
    ),
    10: frozenset(
        {
            "0af600277a6ea71f7e16f50e842fac013392d33d7d20334862ae67d6efdc9eb3",
            "765b1a43f2f3e353f37fb47f2682bb3152ebe4bbff9947fedae30c609c3ccb30",
            "7e9ef9f7d01ca5bc8797c8054eb91543c911d65195145385285d853b7911875a",
        }
    ),
    11: frozenset(
        {
            "a41c8f7ae14265077a7ea45c4d7ff6ea62ace47d2fe31c23ae220ea30370b1cd",
        }
    ),
    12: frozenset(
        {
            "33cf664958be8b2221f2f608e6befb14ac42949d2870e0fce7471b3b05e72752",
            "659fac591e713b37b0c93434e195aa36aca0499ed224706c447e2e17ddc4a757",
            "9b925f8c3166e0940d7d9f69e3d2468f032675e9582a46d5897e05f7377c7077",
            "9c2a61677ac1165387882bf0c963532783ba646b399ce10c3d8d1ed48db7af18",
            "d8d7278da44a5d110ddba9452492de2ee4578596d46910d8eb32705649f08598",
        }
    ),
    15: frozenset(
        {
            "b494d2bbdd19ddc7ad1d0e23a29ef09510217e09565bcffddbbb78d8fab2f363",
        }
    ),
    17: frozenset(
        {
            "6eeed045dcb241007ca397dafae9c3eb21ed7e13f757c971f8d21442f4dfe5ad",
        }
    ),
}
_T3_IDENTS: frozenset[str] = frozenset(
    {
        "098b546754277425a59560b4db41c0201fafc6ffe5c1e2e1631c33d260e03b1d",
        "0af600277a6ea71f7e16f50e842fac013392d33d7d20334862ae67d6efdc9eb3",
        "0ef0969ec9a3407b355d1c109b5a87bf1b38162cd5c5e0063136b512f6314bd4",
        "0ff696151b289b31463cbfb341c5a7256833f5cb11ba8f1aa0f72718fa16272f",
        "101dfd46b498c067a3da88e2ba49ea04818838ed7ae2a8fdb3d12ce4f765ed33",
        "12119fae6d588d58d4aabbc8bb331e91ff81c06f52387dd1f13966c1d985e80c",
        "15cbc6ce0423eec1c532b1c2e0ce209870742076d82ac4cb65f8f5f738f6589c",
        "218abb7d994046322b68c2e9b990d0212530f06cb64b1e8104a1813113458c0f",
        "259f15b6632dc19300e92a4cbe258c8addaa9b17d1dc981e0f3649d7927b2045",
        "2acf857b8d782f76be273fa5b053bdc96ef70c87ccbc4c43f4b517d0823fc141",
        "2bc8b681f42a32fb46b08f8817670d4691bc437a9979728483fb629741885ec7",
        "30cf8a3372a12e9ff33e1e585eb52e7eb7730069c2c246a0695f44318ba61c92",
        "33cf664958be8b2221f2f608e6befb14ac42949d2870e0fce7471b3b05e72752",
        "3df3a8ff18237f04f2262ebf3ea8c8dd14340591720e1ca4847617408da8e4f4",
        "3f5e03687e420d02c5f01d0ba48a71eda1783f6dcecb88a9f40734973814c456",
        "478f9ac0b54eaa5ece73640e7d0295fd6f4e4e61a0bc7fd2696ea08b984e063d",
        "4e8ea16e6482b6735dc3e96093212cf57758e7e3b373e42defe376e9a2d80b1f",
        "5027b881254f8dd50a2fd7940af1f096747d8ada65203736f4076e836300df62",
        "54e8ad25797e3897b688a7be93bb3fb9f393326fbf02766e0b8d884befa2f826",
        "59f350bb802b1abe28c325f1845d145c7b1185335c32d9dd433f172bf46dc321",
        "609a4acc4deadf28cf4d1febadaf6f80c5677cd4556e799a74109b0fd3268b4f",
        "6210ea4efd9356786c1346d66106dc378445d7e792a8e20d8cc82f53820d63a7",
        "628612b803c647a7de70f0306c6bbc489d8b75e6ffef150b70a1553a5a7abbeb",
        "6330bf97c2e8fdae92bd47b45ae4ce7812550d8c67c007bf337a567d2d78564a",
        "659fac591e713b37b0c93434e195aa36aca0499ed224706c447e2e17ddc4a757",
        "6b0da323c1bce9eb2d99670670794a9c2f1662ba71171d3f746423fbf9d139f9",
        "6d42265e972027170263fed83fdc1cdb94d4d21e82de98f85ab9a424c3e55ea3",
        "765b1a43f2f3e353f37fb47f2682bb3152ebe4bbff9947fedae30c609c3ccb30",
        "7fb779beea1f6d50aa6f8f9a9ed12d2ef27caa3f6a5f35fb71979b5b634f0667",
        "8094895940c5a1ff53f26b63ca60dbea4711642163c4589aa5933335495696e6",
        "86428b22de5ebf41bea7fc9c9165e1fa008001e9e9792511d2c65935ccbebb8d",
        "8e06fd02c01b37feb254b42adeee1c05caacc0eeb8de44116c410cba6c0ad1ef",
        "99e1ea0dc21155f199005f8c0bebdfaab72da093e94882e313aa2e92048cb36e",
        "9ab6eedf5b4dc9611998282ea7839c43300d9a85fc08abc51d278d23b1238a33",
        "9b925f8c3166e0940d7d9f69e3d2468f032675e9582a46d5897e05f7377c7077",
        "a678fee05d135058a430b15407314d911028ab59df844da3fced1dc772297324",
        "a7fee42da3b323c5c59490bf8203c43788d852a2fe4429766f9c80b0dfb9bffa",
        "ac03c4104fc26943e79f2e86aecc1b94a3aa59a0e9f97003d4cf65fcd69ff966",
        "b09712244e784538c7cc23ff43c0fbf4e3257bfd86ee7fe99c5117b6707f1e04",
        "b1c85c7db1cf59dc842ed5dd1991b4d5510212a07c629596bf0dd441d64c9fc6",
        "b345b7ee005cb7b51404832b40541792dedbb37a01a892a2086a2205f07ba430",
        "b5b6f245a91f79f2a6a5ade94513377b41c11afbc299d94432272c1bbd79ba3c",
        "b733a316346377f4a3211f758ec4d5f89f9b617d6cb4b39ab0a6cf93f45ffed2",
        "c47cdd89b7b71dae69d7d7e233668a4176709b0b059f3dfa714b999335281114",
        "c4ea68822dbc6b64e41f464cc0ddcb4d2ac7327e542f1b7fc53c150f3af2c14f",
        "cb52babcb5840ff564069421e29bd6322850f6c42f345adcff112ac1a83a93fb",
        "d9121033e6f6e27a8907f99080076da779ad7fc3916d17280ed234ad2fc3332b",
        "de53fff8f4331bab20f3ae9d185b0dfd528bfbc7ef6607fe1b0d7a4e895109b3",
    }
)
_T3_NGRAMS: frozenset[str] = frozenset(
    {
        "05abaf6fcf08966013f007b0f6ce98932f4dd8fa1192973a1069d3a19750b701",
        "06394f870e867275a9396ebbbaa54ee0494a12d3d29acdd46e231441c0dd12e8",
        "0e6d30b954c1ab147bbf1b00098711ce5e60cad335356ab73d2668d1ad853257",
        "217768b4c8f5b763a489663dca2c15a4d86a3917a03f7d7c132c3863045dd276",
        "2abc3036798967bc540da575f72f852360f9b9afdd8d380e184a43309031fef3",
        "2ebbca16c9855859c81aaae23dbb4c2332e046d17ca6c3186fbf50c825874e2c",
        "4363428c5f5590a68309131b813561e3dc43a4338f917a661ab21abcd84dc731",
        "58af34c503cb43a3200ebb0189404938fdd3a81c9190df8613252a192bc893c7",
        "724abb5eb9005a7b22a7339890fb90af1e3a631f40f3e28915c15e572b508b0e",
        "7592c2fa69ea2ed65f5d7552a39827552b0e1f3d118dd6e61133fe3cae883cbd",
        "8a6fac9d4f2f8c2b3acea6ccdde4df58c5bf09216d4d6f685f93d114f7a764ac",
        "8b4d2cdf997a6b3b27dc36cb0c7079035b06c385f7af81ee025edd73541cec98",
        "a66da16e9e83604f964dd1a05f426da634b780e0e058298a9af72a9a37bd286f",
        "b68938c33eaa0340d824a7f19d06fd902a8e2602bdc202fc24d3f773364e6a94",
        "b88b507d25fc1b7a048fbbba8b5a48ac05e3665da01029e1ed1320875d08a038",
        "bc40a1faa6628d3802a6b85402de7e5893811e70fcfb8200116979cdac8f1d6d",
        "be4d7c62ffcb97fc7e199d0c624a21d318cf3c24b6a9b39427c405bfe5bc8536",
        "c75387dca986a52c125d96a68c24c5c9e3ab3ef5052e0f260a3d0b36737855e7",
        "cb5ffd846ed6633e3de2c13b702b90954ea387e17b707d3001f491e524e26070",
        "d885d4ff47b4f44a578779cf7e38afa478d58e6550018d7f4d29a5f0a17f9395",
        "df85e3641ae800743958e80ba97a08f94c44054f532c391bf4d98e1fde51f4fc",
        "ea13730b0b9b3b714a1f7535e5e015e4ea5f8be3b37c31d52d05879242a142b1",
        "ee316462dd878cd9e7c4eb90ff4d1d3833366e2d9f6fee7afeb0ac5084a671af",
    }
)
_T3_CJK: frozenset[str] = frozenset(
    {
        "005efafce26346c229c938109402b9249e8c5673656dba3012b667c8bf1c45eb",
        "2bd74e636e2cfb65b12d5bdc2bd4e014d15daa754f44f3bc3b94ea21d733101b",
        "382960a6fb936f25087c3336121fd939385827247f33f1efe16d14c62aa4f586",
        "3fd4635543b85da407f070ebde6a72363256379be7b92455a6827cdb88a045cb",
        "4aaabc20f64066ace188ce4ff22d89076601d3fcd7a3b0034864d66b256b6319",
        "5ebc42ff187987fbaa5b0a22b07d2f92cd2a2a693125c8427559c6248479993a",
        "6387258b9e8f1ca566cdc9fc99a27d44e8d711ea44c5f55c3c310f0950981ee4",
        "7ba00927dde9122f96860ec7221e00a828ad0c5bdcbf991373d7e0a9aa4a9279",
        "cb52d5a847adbb19e1ffd6f5b0ee31832ad58059b7967b59c1746d0767aea555",
    }
)
_T3_SUBSTR_BY_LEN: dict[int, frozenset[str]] = {
    4: frozenset(
        {
            "cb52babcb5840ff564069421e29bd6322850f6c42f345adcff112ac1a83a93fb",
        }
    ),
    5: frozenset(
        {
            "2bc8b681f42a32fb46b08f8817670d4691bc437a9979728483fb629741885ec7",
            "4e8ea16e6482b6735dc3e96093212cf57758e7e3b373e42defe376e9a2d80b1f",
        }
    ),
    6: frozenset(
        {
            "101dfd46b498c067a3da88e2ba49ea04818838ed7ae2a8fdb3d12ce4f765ed33",
        }
    ),
    7: frozenset(
        {
            "15cbc6ce0423eec1c532b1c2e0ce209870742076d82ac4cb65f8f5f738f6589c",
            "5027b881254f8dd50a2fd7940af1f096747d8ada65203736f4076e836300df62",
            "a678fee05d135058a430b15407314d911028ab59df844da3fced1dc772297324",
            "a7fee42da3b323c5c59490bf8203c43788d852a2fe4429766f9c80b0dfb9bffa",
            "c47cdd89b7b71dae69d7d7e233668a4176709b0b059f3dfa714b999335281114",
        }
    ),
    8: frozenset(
        {
            "6210ea4efd9356786c1346d66106dc378445d7e792a8e20d8cc82f53820d63a7",
            "6330bf97c2e8fdae92bd47b45ae4ce7812550d8c67c007bf337a567d2d78564a",
        }
    ),
    9: frozenset(
        {
            "2acf857b8d782f76be273fa5b053bdc96ef70c87ccbc4c43f4b517d0823fc141",
        }
    ),
    10: frozenset(
        {
            "0af600277a6ea71f7e16f50e842fac013392d33d7d20334862ae67d6efdc9eb3",
            "765b1a43f2f3e353f37fb47f2682bb3152ebe4bbff9947fedae30c609c3ccb30",
        }
    ),
    12: frozenset(
        {
            "33cf664958be8b2221f2f608e6befb14ac42949d2870e0fce7471b3b05e72752",
            "659fac591e713b37b0c93434e195aa36aca0499ed224706c447e2e17ddc4a757",
            "9b925f8c3166e0940d7d9f69e3d2468f032675e9582a46d5897e05f7377c7077",
        }
    ),
}

_SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        "build",
        "dist",
        ".venv",
        "venv",
    }
)
_BINARY_SUFFIXES: frozenset[str] = frozenset(
    {
        ".pyc",
        ".pyo",
        ".so",
        ".dll",
        ".dylib",
        ".whl",
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".gif",
        ".ico",
        ".mp4",
        ".wav",
        ".safetensors",
        ".pt",
        ".pth",
        ".bin",
    }
)


@dataclass(frozen=True)
class _HygieneScanPolicy:
    docs_glob_all: bool = True
    t2_allow: frozenset[str] = _T2_ALLOW_UNDERSCORE_TOKENS
    t3_allow: frozenset[str] = _T3_ALLOW_UNDERSCORE_TOKENS
    substr_min_len: int = 4
    substr_max_len: int = 24
    split_underscore_phrases: bool = True
    check_non_cpp: bool = True
    check_cas_default_doc: bool = True
    raise_error_names: frozenset[str] = _T3_RAISE_ERROR_NAMES
    check_cli_help: bool = True
    check_fstrings: bool = True
    fold_binop_add: bool = True
    wide_safetensors_mask: bool = False
    cjk_max_len: int = 8
    strip_html: bool = True
    check_legal_seo: bool = True


def _has_legacy_quant_term(text: str) -> bool:
    low = text.lower()
    for m in _IDENT_RE.finditer(low):
        bare = m.group(0).lstrip(".")
        if len(bare) < 4:
            continue
        for i in range(len(bare) - 3):
            if _sha256_hex(bare[i : i + 4]) == _LEGACY_QUANT_TERM_HASH:
                return True
    return False


def _normalize_views(
    text: str,
    *,
    mask_public_safetensors: bool,
    wide_safetensors_mask: bool,
    strip_html: bool,
) -> tuple[str, ...]:
    if strip_html:
        raw_views: tuple[str, ...] = (
            _HTML_TAG_RE.sub(" ", _HTML_COMMENT_RE.sub(" ", text)),
            _HTML_TAG_RE.sub("", _HTML_COMMENT_RE.sub("", text)),
        )
    else:
        raw_views = (text,)

    out: list[str] = []
    for view in raw_views:
        v = _UNDERSCORE_EM_RE.sub("", view.replace("`", "").replace("*", ""))
        if mask_public_safetensors:
            if wide_safetensors_mask:
                v = _WIDE_ST_MASK_RE.sub("pubfile", v)
            else:
                v = _PUB_ST_RANK_RE.sub("rpub", v)
                v = _PUB_ST_FMT_RE.sub("pubfmt", v)
        if not out or v != out[0]:
            out.append(v)
    return tuple(out)


def _scan_five_channels(
    text: str,
    *,
    ident_hashes: frozenset[str],
    substr_by_len: dict[int, frozenset[str]],
    ngram_hashes: frozenset[str],
    cjk_hashes: frozenset[str],
    allow_underscore: frozenset[str],
    mask_public_safetensors: bool,
    policy: _HygieneScanPolicy,
) -> list[str]:
    reasons: list[str] = []
    allow_re = (
        re.compile(
            r"(?<![a-z0-9_])(?:"
            + "|".join(re.escape(tok) for tok in sorted(allow_underscore, key=len, reverse=True))
            + r")(?![a-z0-9_])"
        )
        if allow_underscore
        else None
    )
    word_re = _SPLIT_WORD_RE if policy.split_underscore_phrases else _KEEP_UNDERSCORE_WORD_RE
    active_substr_items = tuple(
        (sub_len, hset)
        for sub_len, hset in substr_by_len.items()
        if policy.substr_min_len <= sub_len <= policy.substr_max_len
    )
    views = _normalize_views(
        text,
        mask_public_safetensors=mask_public_safetensors,
        wide_safetensors_mask=policy.wide_safetensors_mask,
        strip_html=policy.strip_html,
    )
    for view in views:
        vl = view.lower()
        # Channel 1 & Channel 2: dot/underscore identifiers + 4..24 substring anti-smuggling
        if ident_hashes or active_substr_items:
            seen_toks = set(_IDENT_RE.findall(vl))
            for tok in seen_toks:
                bare = tok.lstrip(".")
                if tok in allow_underscore or bare in allow_underscore:
                    continue
                if ident_hashes:
                    htok = _sha256_hex(tok)
                    if htok in ident_hashes:
                        reasons.append(f"ident:{htok[:12]}")
                    elif bare != tok:
                        hbare = _sha256_hex(bare)
                        if hbare in ident_hashes:
                            reasons.append(f"ident:{hbare[:12]}")
                if active_substr_items and len(bare) >= policy.substr_min_len:
                    for sub_len, hset in active_substr_items:
                        if sub_len > len(bare):
                            break
                        for i in range(len(bare) - sub_len + 1):
                            hsub = _sha256_hex(bare[i : i + sub_len])
                            if hsub in hset:
                                reasons.append(f"substr({sub_len}):{hsub[:12]}")

        # Channel 3: tier-isolated allowlist + underscore-splitting 1..3 word phrase n-grams
        if ngram_hashes:
            masked_l = allow_re.sub(" ", vl) if allow_re is not None else vl
            words = word_re.findall(masked_l)
            num_w = len(words)
            seen_grams: set[tuple[int, str]] = set()
            for n in (1, 2, 3):
                for i in range(num_w - n + 1):
                    gram = words[i] if n == 1 else " ".join(words[i : i + n])
                    key = (n, gram)
                    if key in seen_grams:
                        continue
                    seen_grams.add(key)
                    hgram = _sha256_hex(gram)
                    if hgram in ngram_hashes:
                        reasons.append(f"ngram({n}):{hgram[:12]}")

        # Channel 4: 2..cjk_max_len CJK sliding window
        if cjk_hashes and policy.cjk_max_len >= 2:
            seen_cjk: set[str] = set()
            for m in _CJK_RUN_RE.finditer(view):
                run = m.group(0)
                upper = min(policy.cjk_max_len, len(run))
                for n in range(2, upper + 1):
                    for i in range(len(run) - n + 1):
                        seg = run[i : i + n]
                        if seg in seen_cjk:
                            continue
                        seen_cjk.add(seg)
                        hcjk = _sha256_hex(seg)
                        if hcjk in cjk_hashes:
                            reasons.append(f"cjk({n}):{hcjk[:12]}")

        # Channel 5: structural native-connector & default sharpening doc checks
        if policy.check_non_cpp and _NON_CPP_RE.search(view):
            reasons.append("struct:non_native_connector_term")
        if policy.check_cas_default_doc and _CAS_DEFAULT_DOC_RE.search(view):
            reasons.append("struct:sharpening_default_copy")

    return list(dict.fromkeys(reasons))


def _iter_repo_text_files(repo_root: Path) -> Iterator[Path]:
    for dirpath, dirnames, filenames in os.walk(repo_root):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS and not d.endswith(".egg-info"))
        base = Path(dirpath)
        for fname in sorted(filenames):
            if fname == ".git":
                continue
            p = base / fname
            if p.suffix.lower() in _BINARY_SUFFIXES:
                continue
            yield p


def _fold_const_str(
    node: ast.AST,
    *,
    check_fstrings: bool,
    fold_binop_add: bool = True,
) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr) and check_fstrings:
        return "".join(
            val.value if isinstance(val, ast.Constant) and isinstance(val.value, str) else " "
            for val in node.values
        )
    if fold_binop_add and isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _fold_const_str(node.left, check_fstrings=check_fstrings, fold_binop_add=fold_binop_add)
        right = _fold_const_str(node.right, check_fstrings=check_fstrings, fold_binop_add=fold_binop_add)
        if left is not None and right is not None:
            return left + right
    return None


def _flatten_add_chain(node: ast.AST) -> list[ast.AST]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _flatten_add_chain(node.left) + _flatten_add_chain(node.right)
    return [node]


def _iter_exc_strings(
    node: ast.AST,
    *,
    check_fstrings: bool,
    fold_binop_add: bool = True,
) -> Iterator[tuple[int, str]]:
    if isinstance(node, ast.JoinedStr):
        if not check_fstrings:
            return
        merged = _fold_const_str(node, check_fstrings=True, fold_binop_add=fold_binop_add)
        if merged is not None:
            yield (node.lineno, merged)
        return
    if fold_binop_add and isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        folded = _fold_const_str(node, check_fstrings=check_fstrings, fold_binop_add=True)
        if folded is not None:
            yield (node.lineno, folded)
            return
        parts: list[str] = []
        extra_nodes: list[ast.AST] = []
        has_str = False
        for operand in _flatten_add_chain(node):
            if isinstance(operand, ast.Constant) and isinstance(operand.value, str):
                parts.append(operand.value)
                has_str = True
            elif isinstance(operand, ast.JoinedStr):
                if check_fstrings:
                    seg = _fold_const_str(operand, check_fstrings=True, fold_binop_add=True)
                    if seg is not None:
                        parts.append(seg)
                        has_str = True
                else:
                    parts.append(" ")
            else:
                parts.append(" ")
                extra_nodes.append(operand)
        if has_str:
            yield (node.lineno, "".join(parts))
        for extra in extra_nodes:
            yield from _iter_exc_strings(
                extra,
                check_fstrings=check_fstrings,
                fold_binop_add=True,
            )
        return
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        yield (node.lineno, node.value)
        return
    for child in ast.iter_child_nodes(node):
        yield from _iter_exc_strings(
            child,
            check_fstrings=check_fstrings,
            fold_binop_add=fold_binop_add,
        )


def _extract_help_str(
    node: ast.AST,
    *,
    check_fstrings: bool,
    fold_binop_add: bool = True,
) -> str | None:
    return _fold_const_str(node, check_fstrings=check_fstrings, fold_binop_add=fold_binop_add)


_REQUIRED_NETWORK_DOC_ENDPOINTS: tuple[str, ...] = (
    "https://releases.quantfunc.com",
    "https://service.quantfunc.com",
)
# Official NVIDIA wheel package/member names are strictly required inside the 3 runtime-dependency docs only.
_RUNTIME_DEPS_PACKAGING_DOCS: frozenset[str] = frozenset(
    {
        "docs/RUNTIME_DEPS_INSTALL.md",
        "skills/quantfunc_install/SKILL.md",
        "skills/quantfunc_update/SKILL.md",
    }
)
_RUNTIME_DEPS_ALLOWED_T2_IDENT_HASHES: frozenset[str] = frozenset(
    {
        "3d95cd82d448c58fff35c3a3cbf124ce4e385adb3de5222cf3e776fd29e21bf9",
    }
)
_RUNTIME_DEPS_ALLOWED_T2_SUBSTR_HASHES: frozenset[str] = frozenset(
    {
        "eaa39896ef3ba6feaf79d4e1fc02475ba4cb7cab92d9f51965cb30cbd2dbe750",
        "6c98d71b59f181dca6e99e7a56b80d95d73aa0b1be9687da225b2cd478d983d9",
    }
)


def _t2_tables_for_doc(rel: str) -> tuple[frozenset[str], dict[int, frozenset[str]]]:
    if rel not in _RUNTIME_DEPS_PACKAGING_DOCS:
        return _T2_IDENTS, _T2_SUBSTR_BY_LEN
    eff_idents = _T2_IDENTS - _RUNTIME_DEPS_ALLOWED_T2_IDENT_HASHES
    eff_substr: dict[int, frozenset[str]] = {}
    for sub_len, hset in _T2_SUBSTR_BY_LEN.items():
        filtered = hset - _RUNTIME_DEPS_ALLOWED_T2_SUBSTR_HASHES
        if filtered:
            eff_substr[sub_len] = filtered
    return eff_idents, eff_substr


def _check_public_opsec_ip_hygiene_with_policy(
    repo_root: Path,
    policy: _HygieneScanPolicy,
) -> list[str]:
    """Three-tier five-channel public OpSec, IP, legal, and SEO hygiene scanner."""
    errors: list[str] = []

    # ── Tier 1: All non-binary text files in repo (including this test file; zero exemptions) ──
    for path in _iter_repo_text_files(repo_root):
        raw = path.read_bytes()
        if b"\x00" in raw:
            continue
        text = raw.decode("utf-8", errors="replace")
        rel = path.relative_to(repo_root).as_posix()

        for lineno, line in enumerate(text.splitlines(), 1):
            if _T1_PERSONAL_PATH_RE.search(line):
                errors.append(f"Tier1 personal/local path in {rel}:{lineno}")
            if _T1_PRIVATE_SRC_EXT_RE.search(line):
                errors.append(f"Tier1 private source file reference in {rel}:{lineno}")
            if _T1_DRAFT_RE.search(line):
                errors.append(f"Tier1 unfinalized draft placeholder in {rel}:{lineno}")
            if _T1_PRIVATE_GH_RE.search(line):
                errors.append(f"Tier1 private GitHub URL in {rel}:{lineno}")

        t1_hits = _scan_five_channels(
            text,
            ident_hashes=_T1_IDENTS,
            substr_by_len={},
            ngram_hashes=_T1_NGRAMS,
            cjk_hashes=_T1_CJK,
            allow_underscore=frozenset(),
            mask_public_safetensors=False,
            policy=_HygieneScanPolicy(
                check_non_cpp=False,
                check_cas_default_doc=False,
                cjk_max_len=policy.cjk_max_len,
                strip_html=policy.strip_html,
                split_underscore_phrases=policy.split_underscore_phrases,
            ),
        )
        for reason in t1_hits:
            errors.append(f"Tier1 internal token ({reason}) in {rel}")

    # ── Tier 2: All public-facing docs, metadata, and skills ──
    public_files: list[Path] = []
    for single in (
        "README.md",
        "README_zh.md",
        "CHANGELOG.md",
        "SECURITY.md",
        "THIRD_PARTY_NOTICES.md",
        "LICENSE",
        "pyproject.toml",
        "requirements.txt",
        ".gitignore",
    ):
        cand = repo_root / single
        if cand.is_file():
            public_files.append(cand)

    docs_dir = repo_root / "docs"
    if docs_dir.is_dir():
        if policy.docs_glob_all:
            public_files.extend(sorted(p for p in docs_dir.rglob("*.md") if p.is_file()))
        else:
            net_only = docs_dir / "NETWORK.md"
            if net_only.is_file():
                public_files.append(net_only)

    skills_dir = repo_root / "skills"
    if skills_dir.is_dir():
        public_files.extend(sorted(p for p in skills_dir.rglob("*.md") if p.is_file()))

    for path in public_files:
        text = path.read_text(encoding="utf-8", errors="replace")
        rel = path.relative_to(repo_root).as_posix()
        eff_t2_idents, eff_t2_substr = _t2_tables_for_doc(rel)
        t2_hits = _scan_five_channels(
            text,
            ident_hashes=eff_t2_idents,
            substr_by_len=eff_t2_substr,
            ngram_hashes=_T2_NGRAMS,
            cjk_hashes=_T2_CJK,
            allow_underscore=policy.t2_allow,
            mask_public_safetensors=True,
            policy=policy,
        )
        for reason in t2_hits:
            errors.append(f"Tier2 public-surface violation ({reason}) in {rel}")

        if _FORBIDDEN_COMMERCIAL_LINK_RE.search(text):
            errors.append(f"Tier2 forbidden commercial promo link in {rel}")

        if rel in ("SECURITY.md", "docs/NETWORK.md"):
            for m in _BACKTICK_PY_RE.finditer(text):
                ref_py = m.group(1)
                if not (repo_root / ref_py).is_file():
                    errors.append(f"Tier2 nonexistent .py reference {ref_py!r} in {rel}")

    if policy.check_legal_seo:
        sec_path = repo_root / "SECURITY.md"
        if not sec_path.is_file():
            errors.append("Tier2 missing SECURITY.md")
        else:
            sec_text = sec_path.read_text(encoding="utf-8")
            for req in (
                "quantfunc@myndeer.net",
                "MYNDEER LLC",
                "https://www.quantfunc.com/terms",
                "https://www.quantfunc.com/privacy",
                "docs/NETWORK.md",
            ):
                if req not in sec_text:
                    errors.append(f"Tier2 SECURITY.md missing required legal/policy item {req!r}")
            legacy_email = _dec("7365637572697479407175616e7466756e632e636f6d")
            if legacy_email in sec_text.lower():
                errors.append("Tier2 SECURITY.md contains deprecated contact email")

        for readme_name in ("README.md", "README_zh.md"):
            rm_path = repo_root / readme_name
            if not rm_path.is_file():
                errors.append(f"Tier2 missing {readme_name}")
                continue
            rm_text = rm_path.read_text(encoding="utf-8")
            for req_url in (
                "https://www.quantfunc.com/",
                "https://www.quantfunc.com/docs/python-sdk",
                "https://www.quantfunc.com/methodology",
                "https://www.quantfunc.com/docs/comfyui",
                "https://www.quantfunc.com/terms",
                "https://www.quantfunc.com/privacy",
            ):
                if req_url not in rm_text:
                    errors.append(f"Tier2 {readme_name} missing canonical URL {req_url!r}")

        net_path = repo_root / "docs" / "NETWORK.md"
        if not net_path.is_file():
            errors.append("Tier2 missing docs/NETWORK.md")
        else:
            net_text = net_path.read_text(encoding="utf-8")
            for req in ("QF_AUTO_UPDATE=0", *_REQUIRED_NETWORK_DOC_ENDPOINTS):
                if req not in net_text:
                    errors.append(f"Tier2 docs/NETWORK.md missing required item {req!r}")

        if not (repo_root / "docs" / "checkpoint-convert.md").is_file():
            errors.append("Tier2 missing docs/checkpoint-convert.md")

        skill_path = repo_root / "skills" / "quantfunc" / "SKILL.md"
        if not skill_path.is_file():
            errors.append("Tier2 missing skills/quantfunc/SKILL.md")
        else:
            skill_text = skill_path.read_text(encoding="utf-8")
            for req in (
                "0.1.13",
                "QuantFunc INT4",
                "convert-checkpoint",
                "QF_AUTO_UPDATE=0",
                "QuantFuncMiniMaxH3VideoVAE",
                "SolConfig",
                "apply_image_cas",
                "export_av_mp4",
            ):
                if req not in skill_text:
                    errors.append(f"Tier2 skills/quantfunc/SKILL.md missing required token {req!r}")

        pyproject_path = repo_root / "pyproject.toml"
        if not pyproject_path.is_file():
            errors.append("Tier2 missing pyproject.toml")
        else:
            pyproj_text = pyproject_path.read_text(encoding="utf-8")
            if "https://www.quantfunc.com/docs/python-sdk" not in pyproj_text:
                errors.append("Tier2 pyproject.toml missing Documentation URL")

    # ── Tier 3: Python docstrings, comments, raise messages (incl. f-strings), and CLI help= ──
    for py_path in _iter_repo_text_files(repo_root):
        if py_path.suffix != ".py":
            continue
        rel = py_path.relative_to(repo_root).as_posix()
        source = py_path.read_text(encoding="utf-8", errors="replace")
        try:
            tree = ast.parse(source, filename=rel)
        except SyntaxError as exc:
            errors.append(f"Tier3 SyntaxError in {rel}: {exc}")
            continue

        segments: list[tuple[int, str, str]] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
                doc = ast.get_docstring(node, clean=False)
                if doc:
                    segments.append((getattr(node, "lineno", 1), "docstring", doc))
            if isinstance(node, ast.Raise) and node.exc is not None:
                exc_node = node.exc
                if isinstance(exc_node, ast.Call):
                    fn = exc_node.func
                    exc_name = (
                        fn.id
                        if isinstance(fn, ast.Name)
                        else (fn.attr if isinstance(fn, ast.Attribute) else "")
                    )
                    if exc_name in policy.raise_error_names:
                        for ln, txt in _iter_exc_strings(
                            exc_node,
                            check_fstrings=policy.check_fstrings,
                            fold_binop_add=policy.fold_binop_add,
                        ):
                            segments.append((ln, f"raise:{exc_name}", txt))
            if (
                policy.check_cli_help
                and isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "add_argument"
            ):
                for kw in node.keywords:
                    if kw.arg == "help":
                        help_str = _extract_help_str(
                            kw.value,
                            check_fstrings=policy.check_fstrings,
                            fold_binop_add=policy.fold_binop_add,
                        )
                        if help_str:
                            segments.append((kw.value.lineno, "cli_help", help_str))

        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type == tokenize.COMMENT:
                segments.append((tok.start[0], "comment", tok.string))

        for ln, kind, seg in segments:
            t3_hits = _scan_five_channels(
                seg,
                ident_hashes=_T3_IDENTS,
                substr_by_len=_T3_SUBSTR_BY_LEN,
                ngram_hashes=_T3_NGRAMS,
                cjk_hashes=_T3_CJK,
                allow_underscore=policy.t3_allow,
                mask_public_safetensors=False,
                policy=policy,
            )
            for reason in t3_hits:
                errors.append(f"Tier3 violation ({reason}) in {rel}:{ln} [{kind}]")

    return errors


# Hash-backed public CLI/log OpSec extension sets (zero plaintext tokens in test source).
_PUBLIC_OUTPUT_EXTRA_IDENTS: frozenset[str] = frozenset(
    {
        "07ae38b93d8054d84aac37039c71ad114a8685a3857084d568f260ce69f0737f",
        "0859f3136fb854231df5f7955e1bbafa2f436b8d379a1613eecfafe1ac98b156",
        "0d6bdaca8b2992d1b221e982677bc9e74ac3bbf110e1823e44cb280d238b704b",
        "0da2c04981a99a961379925e6e3fd95fa6583bece3f84c61c5ee8019e7db4b1b",
        "101dfd46b498c067a3da88e2ba49ea04818838ed7ae2a8fdb3d12ce4f765ed33",
        "18ee24150dcb1d96752a4d6dd0f20dfd8ba8c38527e40aa8509b7adecf78f9c6",
        "1ad321bd42eb719930fc02412b70fd0104f019746ce586e7a506bcd494d97fd8",
        "202168e9d855b3f28e80d9a04e96d209e08b05cae8b2518298b31529731e1d83",
        "24f2fe050d9ca65b0b182c735b4dbf78a5c6a7f5e8b9a3782253fbf769a69592",
        "26682caf0e3e1dea8b0cf063bfa199b1d27af8b6c2ce4d3e5619db0c7cfa452f",
        "3128f8ac2988e171a53782b144b98a5c2ee723489c8b220cece002916fbc71e2",
        "31de72fa580dee1861d6e719d636bb9781c516bbec853455b9b8ce6b4ade4416",
        "3d5f4f95cdb1cdfc71014efa1a669fd42599a0ce2000d914a409e48bccaed584",
        "3e7572d78adbc32b21c34d8d78bb2e86e1880c9b4dc4d498aeee95b022ae8e09",
        "4c503ca67761e5c4aaecfe996244c25d8c0b40902d1085c85b4468bd567548c6",
        "4ec76821fc2ef154f494d9337e628129dc8def2191f16b6480899c5fbe3cd36e",
        "53009c20073f1d96f75d46db1f6f25bc9b461cda906accc86792e189986ecb1f",
        "54889c25096612d2716d08a2e64020304408e7c225e5595cfdad6b2457c186db",
        "54a61c8f1ebd3c4fc53afefa5dc108109ac0762f99875d73c34d01ad7eb10017",
        "54c063452ebbae833f5cb0e3c09e26c4da10bb571575d990447e61e9260cbe93",
        "5d5b09f6dcb2d53a5fffc60c4ac0d55fabdf556069d6631545f42aa6e3500f2e",
        "5d6d97f8333b4bcd1eba2fd3c9b9c10a2f148f3211d76d968ca4f700a401b71b",
        "5f447d4e4ff7c0d3bcc772676ca9a8e96d4068797624de93438bf121e4f88817",
        "6b50f5ea100ced9fcb28135bb8ab62f8763648fe5b54140cbf254fba85788eed",
        "6c8b4535ccc87f19061c4646189e33d78f01c8b63dc4e3cb2f630b1796ee93b6",
        "7213a4f5ef6a91ee01fbc57296190bf116f5594d10253eb509a0eaed0291bfa3",
        "7c9b185f35cce03019b3c7cebdef327545fd0cfdeb1acdf7db7fd7d528c74538",
        "8d2e30b46004ba6e1f775084faaba10d1fe8b62baf09f7bcd6f974d56c0fe837",
        "9d49eca11a43c4bb204a96c103c145611062268b49aedf758afb5c902bb92445",
        "9fa8e6b1f4ecca1f3c97be1d70550fe69d8a80d892d9a731ed6de18ed41e7680",
        "a31e9c797072a0cb3366b23e4fae2cffc10fe9f505345a0263af17e2a5aed7ee",
        "a38d3c0eed2458f86c2829505812c69a63cb9b2479ee6ab4d9c60624c2053502",
        "a81ffb258bff4eddc4512f0935683e007c06fb4cc176864cb7b425d8b8ca1aae",
        "a88346febc36164c78f494112db40f489b12c25023a277cf9b75ed1d878d0012",
        "aeac4acfa6f911e00063549b4de4530385e5a5381576debd0fdea9c4be70f7e2",
        "b463f857860c3e370f97b65b6a37b6f0eab6b00d4ca1e8b6b374039642916e2b",
        "bad6989b01d252941afe6ea1ccecf4d9cc6a3140a74c2f60575432180a32f6ec",
        "c048264deeca0c17ac1dc2787bb1bfd76e2fea8067d2d2e648cadbbf282dc023",
        "c20d77a59fc6abfae8f206aa47dbac086b71a25a3a0f9ab7546aead8df479106",
        "c2b8fb0ee220e5aeb7f53553622d74236f4561128e5a47d39f387686f9ea925f",
        "d4c78e9f17ac4f6f5868e89bbd696873c823e3e8ee0e530efe4b2909823ab0ae",
        "d51bb67453164fe77b52ee1f0f446abc945d83d574259a38ab0559a087db6328",
        "ff30e3badec347675645f9c54039ecaa0804e3c63a36b07346870891aa6234c0",
    }
)

_PUBLIC_OUTPUT_EXTRA_NGRAMS: frozenset[str] = frozenset(
    {
        "04edc84e7563008cab74ab438accfe00b27af7ee6b361fb6732251b7f4ae7057",
        "058315e91affab7cf13917554d631152f2db9adb78cd4d8081fd965e9013c247",
        "07ae38b93d8054d84aac37039c71ad114a8685a3857084d568f260ce69f0737f",
        "0859f3136fb854231df5f7955e1bbafa2f436b8d379a1613eecfafe1ac98b156",
        "0d6bdaca8b2992d1b221e982677bc9e74ac3bbf110e1823e44cb280d238b704b",
        "101dfd46b498c067a3da88e2ba49ea04818838ed7ae2a8fdb3d12ce4f765ed33",
        "18ee24150dcb1d96752a4d6dd0f20dfd8ba8c38527e40aa8509b7adecf78f9c6",
        "1ad321bd42eb719930fc02412b70fd0104f019746ce586e7a506bcd494d97fd8",
        "31de72fa580dee1861d6e719d636bb9781c516bbec853455b9b8ce6b4ade4416",
        "38bc9054c041ca7f12681d67acff7981081b45ae0525efb408da8584b4e1eaa2",
        "3d5f4f95cdb1cdfc71014efa1a669fd42599a0ce2000d914a409e48bccaed584",
        "3e7572d78adbc32b21c34d8d78bb2e86e1880c9b4dc4d498aeee95b022ae8e09",
        "4416f4f7d1767a74a545039980f22da43679d85a9f9f8f50dddc79d4ac57f0fb",
        "4660645c73f48eb8f67e661ea54842f9fabb1ae261238e0538d1b952b00863f9",
        "4c503ca67761e5c4aaecfe996244c25d8c0b40902d1085c85b4468bd567548c6",
        "4ec76821fc2ef154f494d9337e628129dc8def2191f16b6480899c5fbe3cd36e",
        "53009c20073f1d96f75d46db1f6f25bc9b461cda906accc86792e189986ecb1f",
        "54a61c8f1ebd3c4fc53afefa5dc108109ac0762f99875d73c34d01ad7eb10017",
        "54c063452ebbae833f5cb0e3c09e26c4da10bb571575d990447e61e9260cbe93",
        "5d5b09f6dcb2d53a5fffc60c4ac0d55fabdf556069d6631545f42aa6e3500f2e",
        "5f447d4e4ff7c0d3bcc772676ca9a8e96d4068797624de93438bf121e4f88817",
        "6b50f5ea100ced9fcb28135bb8ab62f8763648fe5b54140cbf254fba85788eed",
        "6c8b4535ccc87f19061c4646189e33d78f01c8b63dc4e3cb2f630b1796ee93b6",
        "702882ade386372a46ea53874e36d06ecc8b84a19e408573e2c5010b573aae4a",
        "7c9b185f35cce03019b3c7cebdef327545fd0cfdeb1acdf7db7fd7d528c74538",
        "82399c7d14f46a679b718e47561d9f300b287fc418f2c800b86414cbc32b6012",
        "8755bb60f7ac191620002bc1c45e47f5389d29ee716c6e1a7ad9f7f1c7e18665",
        "8a74c5338f1ca6b4b751802e195c85cd48c6d54e5f38d19a4e5ea902baa60af7",
        "8cd83a5c21fd8f8692aae0d010a2dff36b408a7d78fa90543b5c67ab98d63f86",
        "8d2e30b46004ba6e1f775084faaba10d1fe8b62baf09f7bcd6f974d56c0fe837",
        "92b2cb6adeef0571b892cd3c1379ae02bb57a64b7eaae83fb9ca06cad9374586",
        "9fa8e6b1f4ecca1f3c97be1d70550fe69d8a80d892d9a731ed6de18ed41e7680",
        "a52d9ad61d1242597401fba823a8a705a0f3e08bedaa2bbc2e8441b694f476e1",
        "a81ffb258bff4eddc4512f0935683e007c06fb4cc176864cb7b425d8b8ca1aae",
        "b463f857860c3e370f97b65b6a37b6f0eab6b00d4ca1e8b6b374039642916e2b",
        "b86618f628ebc9c87ebf243fc7ed4c31806fd309d8ee00a628559a75d3abc6a8",
        "bad6989b01d252941afe6ea1ccecf4d9cc6a3140a74c2f60575432180a32f6ec",
        "c048264deeca0c17ac1dc2787bb1bfd76e2fea8067d2d2e648cadbbf282dc023",
        "c20d77a59fc6abfae8f206aa47dbac086b71a25a3a0f9ab7546aead8df479106",
        "c2b8fb0ee220e5aeb7f53553622d74236f4561128e5a47d39f387686f9ea925f",
        "d51bb67453164fe77b52ee1f0f446abc945d83d574259a38ab0559a087db6328",
        "e0a5b2ff3d88ff184803901abded9b65184fc156351f3624d350d9026a577770",
        "fd9f9a9bd9d348ab976c67f986935d461c4cf2166de5c1d1cb4e3f36a56f1897",
        "ff2df54096ee4d43390aaa8fcae987372f28175c731ee6d24ec85ef512f033a6",
        "ff30e3badec347675645f9c54039ecaa0804e3c63a36b07346870891aa6234c0",
    }
)


_PUBLIC_OUTPUT_EXTRA_SUBSTR_BY_LEN: dict[int, frozenset[str]] = {
    4: frozenset(
        {
            "4ec76821fc2ef154f494d9337e628129dc8def2191f16b6480899c5fbe3cd36e",
        }
    ),
    5: frozenset(
        {
            "9fa8e6b1f4ecca1f3c97be1d70550fe69d8a80d892d9a731ed6de18ed41e7680",
        }
    ),
    6: frozenset(
        {
            "5d5b09f6dcb2d53a5fffc60c4ac0d55fabdf556069d6631545f42aa6e3500f2e",
        }
    ),
    7: frozenset(
        {
            "0859f3136fb854231df5f7955e1bbafa2f436b8d379a1613eecfafe1ac98b156",
            "3128f8ac2988e171a53782b144b98a5c2ee723489c8b220cece002916fbc71e2",
            "3d5f4f95cdb1cdfc71014efa1a669fd42599a0ce2000d914a409e48bccaed584",
            "5d6d97f8333b4bcd1eba2fd3c9b9c10a2f148f3211d76d968ca4f700a401b71b",
        }
    ),
    8: frozenset(
        {
            "54889c25096612d2716d08a2e64020304408e7c225e5595cfdad6b2457c186db",
            "c048264deeca0c17ac1dc2787bb1bfd76e2fea8067d2d2e648cadbbf282dc023",
        }
    ),
    14: frozenset(
        {
            "26682caf0e3e1dea8b0cf063bfa199b1d27af8b6c2ce4d3e5619db0c7cfa452f",
        }
    ),
}

_PUBLIC_OUTPUT_SUBSTR_BY_LEN: dict[int, frozenset[str]] = {
    sub_len: (
        _T2_SUBSTR_BY_LEN.get(sub_len, frozenset())
        | _PUBLIC_OUTPUT_EXTRA_SUBSTR_BY_LEN.get(sub_len, frozenset())
    )
    for sub_len in sorted(set(_T2_SUBSTR_BY_LEN) | set(_PUBLIC_OUTPUT_EXTRA_SUBSTR_BY_LEN))
}


def scan_public_output_opsec(
    text: str,
    *,
    allow_underscore: tuple[str, ...] = (),
) -> list[str]:
    """Run five-channel hash-backed OpSec scan on public CLI/log/test output (zero plaintext lists)."""
    hits = _scan_five_channels(
        text,
        ident_hashes=_T1_IDENTS | _T2_IDENTS | _PUBLIC_OUTPUT_EXTRA_IDENTS,
        substr_by_len=_PUBLIC_OUTPUT_SUBSTR_BY_LEN,
        ngram_hashes=_T1_NGRAMS | _T2_NGRAMS | _PUBLIC_OUTPUT_EXTRA_NGRAMS,
        cjk_hashes=_T1_CJK | _T2_CJK,
        allow_underscore=_T2_ALLOW_UNDERSCORE_TOKENS | frozenset(allow_underscore),
        mask_public_safetensors=True,
        policy=_HygieneScanPolicy(check_non_cpp=True, check_cas_default_doc=False),
    )
    if _has_legacy_quant_term(text):
        hits.append("legacy_quant_term")
    return hits


def scan_test_source_opsec_self_leak(source_text: str) -> list[str]:
    """Verify a public test source file itself leaks zero plaintext internal tokens."""
    hits = _scan_five_channels(
        source_text,
        ident_hashes=_PUBLIC_OUTPUT_EXTRA_IDENTS,
        substr_by_len=_PUBLIC_OUTPUT_SUBSTR_BY_LEN,
        ngram_hashes=_PUBLIC_OUTPUT_EXTRA_NGRAMS,
        cjk_hashes=_T1_CJK,
        allow_underscore=_T2_ALLOW_UNDERSCORE_TOKENS,
        mask_public_safetensors=False,
        policy=_HygieneScanPolicy(check_non_cpp=False, check_cas_default_doc=False),
    )
    if _has_legacy_quant_term(source_text):
        hits.append("legacy_quant_term")
    return hits


def check_public_opsec_ip_hygiene(repo_root: Path) -> list[str]:
    """Run permanent three-tier five-channel public OpSec/IP/legal/SEO hygiene gates."""
    return _check_public_opsec_ip_hygiene_with_policy(repo_root, _HygieneScanPolicy())


_FORBIDDEN_SKILL_INTERNAL_PAT = re.compile(
    r"(?:email-otp|uid-scoped|qf-lic-v2|qf-machine-gpu-v1|pending_stage1_release|\.qf_license|soft refresh|hard offline|6-digit email)",
    re.IGNORECASE,
)


def check_docs_and_skill_hygiene(repo_root: Path) -> list[str]:
    """Enforce zero internal/out-of-scope terms across docs, skills, code, and examples."""
    errors: list[str] = []
    forbidden_everywhere = (
        ("QuantFuncCloudClient", re.compile(r"QuantFuncCloudClient")),
    )
    forbidden_docs_only = (
        ("SM80/SM90/SM100 marketing", re.compile(r"\bSM(?:80|90|100)\b", re.IGNORECASE)),
    )

    doc_roots = [repo_root / "docs", repo_root / "skills"]
    doc_singles = [
        repo_root / "README.md",
        repo_root / "README_zh.md",
        repo_root / "CHANGELOG.md",
        repo_root / "SECURITY.md",
        repo_root / "THIRD_PARTY_NOTICES.md",
    ]
    code_roots = [repo_root / "quantfunc", repo_root / "examples"]

    doc_files: list[Path] = [sf for sf in doc_singles if sf.is_file()]
    for root in doc_roots:
        if root.is_dir():
            doc_files.extend(sorted(p for p in root.rglob("*") if p.is_file()))

    code_files: list[Path] = []
    for root in code_roots:
        if root.is_dir():
            code_files.extend(sorted(p for p in root.rglob("*") if p.is_file()))

    for path in doc_files + code_files:
        if "__pycache__" in path.parts or path.suffix in (".pyc", ".pyo", ".so", ".dll", ".whl"):
            continue
        raw = path.read_bytes()
        if b"\x00" in raw:
            continue
        text = raw.decode("utf-8", errors="replace")
        rel = path.relative_to(repo_root)
        if _has_legacy_quant_term(text):
            errors.append(f"Forbidden legacy quant term detected in {rel}")
        for label, pat in forbidden_everywhere:
            if pat.search(text):
                errors.append(f"Forbidden term {label!r} found in {rel}")
        if path in doc_files:
            for label, pat in forbidden_docs_only:
                if pat.search(text):
                    errors.append(f"Out-of-scope term {label!r} found in {rel}")

    docs_dir = repo_root / "docs"
    if not docs_dir.is_dir():
        errors.append("Missing required docs/ directory")
    else:
        for req_doc in ("NETWORK.md", "checkpoint-convert.md"):
            if not (docs_dir / req_doc).is_file():
                errors.append(f"Missing required docs/{req_doc}")
        for doc_root in (docs_dir, repo_root / "skills"):
            if not doc_root.is_dir():
                continue
            for md_doc in sorted(doc_root.rglob("*.md")):
                rel_md = md_doc.relative_to(repo_root).as_posix()
                md_text = md_doc.read_text(encoding="utf-8", errors="replace")
                eff_md_idents, eff_md_substr = _t2_tables_for_doc(rel_md)
                md_hits = _scan_five_channels(
                    md_text,
                    ident_hashes=eff_md_idents,
                    substr_by_len=eff_md_substr,
                    ngram_hashes=_T2_NGRAMS,
                    cjk_hashes=_T2_CJK,
                    allow_underscore=_T2_ALLOW_UNDERSCORE_TOKENS,
                    mask_public_safetensors=True,
                    policy=_HygieneScanPolicy(),
                )
                for reason in md_hits:
                    errors.append(f"Doc hygiene violation ({reason}) in {rel_md}")
                if doc_root.name == "skills" and _FORBIDDEN_SKILL_INTERNAL_PAT.search(md_text):
                    errors.append(f"Internal auth/release token leaked in {rel_md}")

    network_doc = repo_root / "docs" / "NETWORK.md"
    if network_doc.is_file():
        net_text = network_doc.read_text(encoding="utf-8")
        for required_url in _REQUIRED_NETWORK_DOC_ENDPOINTS:
            if required_url not in net_text:
                errors.append(f"docs/NETWORK.md missing required endpoint {required_url!r}")

    skill_doc = repo_root / "skills" / "quantfunc" / "SKILL.md"
    if not skill_doc.is_file():
        errors.append("Missing required skills/quantfunc/SKILL.md")
    else:
        skill_text = skill_doc.read_text(encoding="utf-8")
        if "QuantFunc INT4" not in skill_text:
            errors.append("skills/quantfunc/SKILL.md missing 'QuantFunc INT4' terminology")

    return errors


# ── Test 35: Public static gates ────────────────────────────────────────────


def test_ast_five_layer_dag_and_model_agnostic_layers() -> None:
    errors = check_layering_dag(REPO_ROOT)
    assert errors == [], "\n".join(errors)


def test_models_zero_hardcoded_geometry() -> None:
    errors = check_no_hardcoded_model_geometry(REPO_ROOT)
    assert errors == [], "\n".join(errors)


def test_repo_zero_real_api_keys() -> None:
    errors = check_no_real_api_keys(REPO_ROOT)
    assert errors == [], "\n".join(errors)


def test_all_11_examples_ast_and_exported_symbols() -> None:
    errors = check_examples_ast_and_exports(REPO_ROOT)
    assert errors == [], "\n".join(errors)


def test_clean_import_quantfunc_without_optional_deps() -> None:
    script = """
import sys
import urllib.request

def _blocked_network(*_args, **_kwargs):
    raise AssertionError("Unexpected network call during quantfunc import")

urllib.request.urlopen = _blocked_network
urllib.request.build_opener = _blocked_network

BLOCKED = (
    "diffusers",
    "transformers",
    "accelerate",
    "huggingface_hub",
    "modelscope",
    "fastapi",
    "uvicorn",
    "pydantic",
    "av",
    "imageio_ffmpeg",
    "PIL",
    "numpy",
    "safetensors",
    "onnxruntime",
    "cv2",
    "ultralytics",
)
for mod in BLOCKED:
    sys.modules[mod] = None

import quantfunc
import quantfunc.native.installer
import quantfunc.native.loader

assert quantfunc.__version__ == "0.1.13"
assert quantfunc.SPARSE_PROFILES == ("off", "balanced", "quality", "fast")
assert callable(quantfunc.set_plugin_code)
assert callable(quantfunc.get_plugin_code)
for mod in BLOCKED:
    assert sys.modules.get(mod) is None, f"Optional dependency eagerly imported: {mod}"

cfg_img = quantfunc.build_refs_speedup_config()
assert (cfg_img.tau_m, cfg_img.tau_r, cfg_img.image_tau_r, cfg_img.schedule_mode, cfg_img.dense_tail_steps) == (
    5.0,
    1.5,
    1.5,
    "static",
    0,
)
sched_4 = quantfunc.resolve_refs_speedup_schedule(4)
assert (sched_4.mode, sched_4.dense_tail_steps) == ("prefix_sparse_tail_full", 1)
sched_s1 = quantfunc.resolve_refs_speedup_schedule(1, is_terminal_stage=False)
assert (sched_s1.mode, sched_s1.dense_tail_steps) == ("static", 0)
assert callable(quantfunc.set_load_progress_callback)
assert callable(quantfunc.has_load_progress_callback_api)
assert callable(quantfunc.has_native_enhance_api)
for enh_name in (
    "FaceDetectConfig",
    "RegionRefineConfig",
    "FaceRefineConfig",
    "RegionTrackBundle",
    "SdkRefineBackend",
    "CallbackRefineBackend",
    "detect_face_tracks",
    "refine_regions",
    "solve_progressive_sigmas",
    "progressive_handoff_av",
    "clear_detector_cache",
):
    assert hasattr(quantfunc, enh_name), f"Missing lazy export: {enh_name}"
import quantfunc.enhance as _qenh
for new_enh_sym in (
    "ShotSegment",
    "REGION_TRACK_SCHEMA_VERSION_V2",
    "plan_region_tracks_by_shots",
    "try_detect_single_face_crops",
    "DEFAULT_CHUNK_FRAMES",
    "LOW_VRAM_CHUNK_FRAMES",
    "DEFAULT_OVERLAP_FRAMES",
):
    assert hasattr(_qenh, new_enh_sym), f"Missing quantfunc.enhance export: {new_enh_sym}"
for mod in BLOCKED:
    assert sys.modules.get(mod) is None, f"Optional dependency imported by enhance exports: {mod}"

sol = quantfunc.SolConfig(enabled=True, min_sequence_length=4096)
assert sol.min_sequence_length == 4096
sol_prof = quantfunc.SolConfig.from_profile("balanced")
assert sol_prof.enabled is True and sol_prof.profile == "balanced"
ov = quantfunc.RuntimeOverrides.from_dict({"fbcache": 0.05, "sol": {"enabled": True, "tau": 1.3}})
assert ov.block_cache == 0.05 and ov.sol.enabled is True and ov.quality_enhance is quantfunc.UNSET
ov_prof = quantfunc.RuntimeOverrides.from_dict({"sol": "balanced"})
assert ov_prof.sol == sol_prof
for mod in BLOCKED:
    assert sys.modules.get(mod) is None, f"Optional dependency imported by L1 exports: {mod}"

# Accessing quantfunc.pipelines must NOT export GenerateRequest or import optional deps
import quantfunc.pipelines as qp
assert not hasattr(qp, "GenerateRequest"), "quantfunc.pipelines must not export GenerateRequest"
assert callable(qp.build_app) and callable(qp.build_stdlib_server) and callable(qp.export_av_mp4)
for mod in BLOCKED:
    assert sys.modules.get(mod) is None, f"Optional dependency imported by quantfunc.pipelines: {mod}"
"""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = str(REPO_ROOT) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


# ── Test 49: L1 overrides zero-torch, L3 no-cycle mutation & Example 12 hygiene ─


def test_l1_overrides_zero_torch_l3_no_cycle_and_example12_hygiene(tmp_path: Path) -> None:
    # (1) Pure-stdlib L1 RuntimeOverrides & SolConfig.from_dict with torch + all 7 optional deps blocked
    script = """
import sys

BLOCKED = (
    "diffusers",
    "transformers",
    "accelerate",
    "huggingface_hub",
    "modelscope",
    "fastapi",
    "uvicorn",
    "torch",
)
for mod in BLOCKED:
    sys.modules[mod] = None

from quantfunc.core.overrides import RuntimeOverrides, UNSET
from quantfunc.core.sol import SolConfig

ov = RuntimeOverrides.from_dict(
    {
        "fbcache": 0.05,
        "stepcache": 0.1,
        "sol": {"enabled": True, "tau": 1.3, "min_tokens": 4096},
        "loras": [{"name": "style", "scale": 0.8}],
    }
)
assert ov.block_cache == 0.05
assert ov.step_cache == 0.1
assert isinstance(ov.sol, SolConfig) and ov.sol.enabled is True and ov.sol.min_sequence_length == 4096
assert ov.quality_enhance is UNSET

try:
    RuntimeOverrides.from_dict({"fbcache": 0.05, "block_cache": 0.1})
    raise SystemExit("MUST FAIL on conflicting aliases")
except ValueError:
    pass

try:
    RuntimeOverrides.from_dict({"unknown_dial": 1})
    raise SystemExit("MUST FAIL on unknown key")
except ValueError:
    pass

for mod in BLOCKED:
    assert sys.modules.get(mod) is None, f"Blocked dependency imported by L1 core/overrides.py: {mod}"
"""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = str(REPO_ROOT) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    # (2) Model-agnostic check on L1/L3a accelerate/serving.py (+ L1 _pipe_serving.py) and L4a serving/http_server/media
    for rel_path in (
        "quantfunc/accelerate/serving.py",
        "quantfunc/core/_pipe_serving.py",
        "quantfunc/pipelines/serving.py",
        "quantfunc/pipelines/http_server.py",
        "quantfunc/pipelines/media.py",
    ):
        src = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel_path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                assert not _MODEL_NAME_PATTERN.search(node.id), f"Model name leak in {rel_path}: {node.id!r}"
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert not _MODEL_NAME_PATTERN.search(node.value), f"Model name leak in {rel_path}: {node.value!r}"
            elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                assert not _MODEL_NAME_PATTERN.search(node.name), f"Model name leak in {rel_path}: {node.name!r}"

    # Verify ZERO bidirectional cross-imports between L3 sampling and L3 accelerate
    for src_dir, forbidden_prefix in (
        ("accelerate", "quantfunc.sampling"),
        ("sampling", "quantfunc.accelerate"),
    ):
        for py_f in sorted((REPO_ROOT / "quantfunc" / src_dir).rglob("*.py")):
            rel_f = py_f.relative_to(REPO_ROOT)
            mod_name = ".".join(rel_f.with_suffix("").parts)
            t = ast.parse(py_f.read_text(encoding="utf-8"), filename=str(rel_f))
            for node in ast.walk(t):
                if isinstance(node, ast.Import | ast.ImportFrom):
                    for target in _resolve_import_target(node, mod_name):
                        assert not target.startswith(forbidden_prefix), (
                            f"Illegal bidirectional L3 cross-import in {rel_f}: {target}"
                        )

    # (3) Mutation arm: injecting sampling <-> accelerate cycle MUST turn RED!
    copy_root = tmp_path / "cycle_copy"
    shutil.copytree(REPO_ROOT / "quantfunc", copy_root / "quantfunc")
    assert check_layering_dag(copy_root) == []

    serving_copy = copy_root / "quantfunc" / "accelerate" / "serving.py"
    runner_copy = copy_root / "quantfunc" / "sampling" / "runner.py"
    orig_serving = serving_copy.read_text(encoding="utf-8")
    orig_runner = runner_copy.read_text(encoding="utf-8")
    serving_copy.write_text(
        orig_serving + "\ndef _bad_cycle():\n    from quantfunc.sampling.runner import MultiStageRunner\n    return MultiStageRunner\n",
        encoding="utf-8",
    )
    runner_copy.write_text(
        orig_runner + "\ndef _bad_cycle_back():\n    from quantfunc.accelerate.serving import request_scope\n    return request_scope\n",
        encoding="utf-8",
    )
    cycle_errs = check_layering_dag(copy_root)
    assert any("Subpackage import cycle detected" in e for e in cycle_errs), (
        f"Expected subpackage import cycle detection, got {cycle_errs}"
    )
    serving_copy.write_text(orig_serving, encoding="utf-8")
    runner_copy.write_text(orig_runner, encoding="utf-8")


# ── Mutation Arm M6: Every static gate MUST turn RED on injected violation ──


def test_mutation_m6_static_gates(tmp_path: Path) -> None:
    # Copy quantfunc/ and examples/ into an isolated temporary tree
    copy_root = tmp_path / "sdk_copy"
    shutil.copytree(REPO_ROOT / "quantfunc", copy_root / "quantfunc")
    shutil.copytree(REPO_ROOT / "examples", copy_root / "examples")
    (copy_root / "tests").mkdir()

    # Baseline on clean copy must pass all gates
    assert check_layering_dag(copy_root) == []
    assert check_no_hardcoded_model_geometry(copy_root) == []
    assert check_no_real_api_keys(copy_root) == []

    # (1) Inject L1 -> L2 upward import inside quantfunc/core/sol.py
    sol_path = copy_root / "quantfunc" / "core" / "sol.py"
    if not sol_path.exists():
        sol_path.parent.mkdir(parents=True, exist_ok=True)
        sol_path.write_text("", encoding="utf-8")
    orig_sol = sol_path.read_text(encoding="utf-8")
    sol_path.write_text(
        orig_sol + "\ndef _bad():\n    from quantfunc.models.base import QuantFuncBaseTransformer\n",
        encoding="utf-8",
    )
    l1_errs = check_layering_dag(copy_root)
    assert any("Upward import violation" in e for e in l1_errs), f"Expected L1->L2 failure, got {l1_errs}"
    sol_path.write_text(orig_sol, encoding="utf-8")

    # (1b) Inject L1 -> L3 (_enhance internal subpkg) upward import inside quantfunc/core/sol.py
    sol_path.write_text(
        orig_sol + "\ndef _bad_enh():\n    from quantfunc._enhance.region_refine import refine_regions\n    return refine_regions\n",
        encoding="utf-8",
    )
    l1_enh_errs = check_layering_dag(copy_root)
    assert any("Upward import violation" in e for e in l1_enh_errs), (
        f"Expected L1->L3(_enhance) failure, got {l1_enh_errs}"
    )
    sol_path.write_text(orig_sol, encoding="utf-8")

    # (1c) Inject dynamic upward imports (positional, name= kwarg, and package= relative) in quantfunc/core/sol.py
    for dyn_label, dyn_snippet in (
        ("positional", 'import importlib\ndef _d1(): return importlib.import_module("quantfunc.accelerate.serving")\n'),
        ("kwarg", 'import importlib\ndef _d2(): return importlib.import_module(name="quantfunc.accelerate.serving")\n'),
        ("relative", 'import importlib\ndef _d3(): return importlib.import_module(".accelerate.serving", package="quantfunc")\n'),
        ("dunder", 'def _d4(): return __import__("quantfunc.models.base")\n'),
    ):
        sol_path.write_text(orig_sol + "\n" + dyn_snippet, encoding="utf-8")
        dyn_errs = check_layering_dag(copy_root)
        assert any("Upward dynamic import violation" in e for e in dyn_errs), (
            f"Expected upward dynamic import ({dyn_label}) detection, got {dyn_errs}"
        )
    sol_path.write_text(orig_sol, encoding="utf-8")

    # (2) Inject model name inside L3 quantfunc/sampling/runner.py
    runner_path = copy_root / "quantfunc" / "sampling" / "runner.py"
    orig_runner = runner_path.read_text(encoding="utf-8")
    runner_path.write_text(
        orig_runner + "\n_LEAK = 'krea2'\n",
        encoding="utf-8",
    )
    leak_errs = check_layering_dag(copy_root)
    assert any("Model-name leak" in e for e in leak_errs), f"Expected model-name leak, got {leak_errs}"
    runner_path.write_text(orig_runner, encoding="utf-8")

    # (2b) S06: Inject L3->L4 upward import & model-name leak inside quantfunc/enhance.py & _enhance/region_refine.py
    enhance_path = copy_root / "quantfunc" / "enhance.py"
    orig_enhance = enhance_path.read_text(encoding="utf-8")
    enhance_path.write_text(
        orig_enhance + "\ndef _bad_up():\n    from quantfunc.pipelines import load_flux2_pipeline\n    return load_flux2_pipeline\n",
        encoding="utf-8",
    )
    enh_up_errs = check_layering_dag(copy_root)
    assert any("Upward import violation" in e and "enhance.py" in e for e in enh_up_errs), (
        f"Expected L3->L4 upward violation in enhance.py, got {enh_up_errs}"
    )
    enhance_path.write_text(orig_enhance + "\n_LEAK = 'minimax_h3'\n", encoding="utf-8")
    enh_leak_errs = check_layering_dag(copy_root)
    assert any("Model-name leak" in e and "enhance.py" in e for e in enh_leak_errs), (
        f"Expected model-name leak in enhance.py, got {enh_leak_errs}"
    )
    enhance_path.write_text(orig_enhance, encoding="utf-8")

    rr_path = copy_root / "quantfunc" / "_enhance" / "region_refine.py"
    orig_rr = rr_path.read_text(encoding="utf-8")
    rr_path.write_text(orig_rr + "\n_LEAK_RR = 'flux2'\n", encoding="utf-8")
    rr_leak_errs = check_layering_dag(copy_root)
    assert any("Model-name leak" in e and "region_refine.py" in e for e in rr_leak_errs), (
        f"Expected model-name leak in _enhance/region_refine.py, got {rr_leak_errs}"
    )
    rr_path.write_text(orig_rr, encoding="utf-8")

    # (3) Inject synthetic API key literal ("qf_" + "a" * 64)
    secret_file = copy_root / "examples" / "leaked_sample.py"
    secret_file.write_text(f'API_KEY = "{"qf_" + "a" * 64}"\n', encoding="utf-8")
    key_errs = check_no_real_api_keys(copy_root)
    assert any("leaked_sample.py" in e for e in key_errs), f"Expected key detection, got {key_errs}"
    secret_file.unlink()

    # (4) Inject hardcoded geometry `w = x.shape[-1] * 16` into quantfunc/models/krea2.py
    krea_path = copy_root / "quantfunc" / "models" / "krea2.py"
    if not krea_path.exists():
        krea_path.parent.mkdir(parents=True, exist_ok=True)
        krea_path.write_text("", encoding="utf-8")
    orig_krea = krea_path.read_text(encoding="utf-8")
    krea_path.write_text(
        orig_krea + "\ndef _bad_geom(x):\n    w = x.shape[-1] * 16\n    return w\n",
        encoding="utf-8",
    )
    geom_errs = check_no_hardcoded_model_geometry(copy_root)
    assert any("Hardcoded geometry constant 16" in e for e in geom_errs), (
        f"Expected geometry gate failure, got {geom_errs}"
    )
    krea_path.write_text(orig_krea, encoding="utf-8")

    # (5) M_SDK_9(a): Inject hardcoded geometry `w = x.shape[-1] * 16` into quantfunc/models/moss_image.py
    moss_path = copy_root / "quantfunc" / "models" / "moss_image.py"
    had_moss = moss_path.exists()
    orig_moss = moss_path.read_text(encoding="utf-8") if had_moss else ""
    if not had_moss:
        moss_path.parent.mkdir(parents=True, exist_ok=True)
    moss_path.write_text(
        orig_moss + "\ndef _bad_moss_geom(x):\n    w = x.shape[-1] * 16\n    return w\n",
        encoding="utf-8",
    )
    moss_geom_errs = check_no_hardcoded_model_geometry(copy_root)
    assert any("Hardcoded geometry constant 16" in e and "moss_image.py" in e for e in moss_geom_errs), (
        f"Expected MOSS-Image geometry gate failure, got {moss_geom_errs}"
    )
    if had_moss:
        moss_path.write_text(orig_moss, encoding="utf-8")
    else:
        moss_path.unlink()

    # (6) M_SDK_9(b): Inject MOSS model name leak `_LEAK = "MossImage"` into quantfunc/core/registry.py
    reg_path = copy_root / "quantfunc" / "core" / "registry.py"
    orig_reg = reg_path.read_text(encoding="utf-8")
    reg_path.write_text(
        orig_reg + '\n_LEAK = "MossImage"\n',
        encoding="utf-8",
    )
    moss_leak_errs = check_layering_dag(copy_root)
    assert any("Model-name leak" in e and "registry.py" in e for e in moss_leak_errs), (
        f"Expected MOSS-Image model-name leak, got {moss_leak_errs}"
    )
    reg_path.write_text(orig_reg, encoding="utf-8")

    # (7) M7: Inject model name leak into quantfunc/core/cond_select.py and forbidden token into CHANGELOG.md
    cs_path = copy_root / "quantfunc" / "core" / "cond_select.py"
    orig_cs = cs_path.read_text(encoding="utf-8")
    cs_path.write_text(orig_cs + '\n_LEAK = "minimax_h3"\n', encoding="utf-8")
    cs_leak_errs = check_layering_dag(copy_root)
    assert any("Model-name leak" in e and "cond_select.py" in e for e in cs_leak_errs), (
        f"Expected cond_select.py model-name leak, got {cs_leak_errs}"
    )
    cs_path.write_text(orig_cs, encoding="utf-8")

    changelog_copy = copy_root / "CHANGELOG.md"
    shutil.copy2(REPO_ROOT / "CHANGELOG.md", changelog_copy)
    orig_cl = changelog_copy.read_text(encoding="utf-8")
    changelog_copy.write_text(orig_cl + f"\n{_dec('6173796d5f77346138')}\n", encoding="utf-8")
    cl_errs = check_public_opsec_ip_hygiene(copy_root)
    assert any("CHANGELOG.md" in e for e in cl_errs), f"Expected CHANGELOG.md OpSec violation, got {cl_errs}"
    changelog_copy.unlink()

    notices_copy = copy_root / "THIRD_PARTY_NOTICES.md"
    shutil.copy2(REPO_ROOT / "THIRD_PARTY_NOTICES.md", notices_copy)
    orig_notices = notices_copy.read_text(encoding="utf-8")
    notices_copy.write_text(orig_notices + f'\nKEY = "{"qf_" + "a" * 64}"\n', encoding="utf-8")
    notices_key_errs = check_no_real_api_keys(copy_root)
    assert any("THIRD_PARTY_NOTICES.md" in e for e in notices_key_errs), (
        f"Expected THIRD_PARTY_NOTICES.md API key violation, got {notices_key_errs}"
    )
    notices_copy.write_text(orig_notices + f"\n{_dec('6173796d5f77346138')}\n", encoding="utf-8")
    notices_opsec_errs = check_public_opsec_ip_hygiene(copy_root)
    assert any("THIRD_PARTY_NOTICES.md" in e for e in notices_opsec_errs), (
        f"Expected THIRD_PARTY_NOTICES.md OpSec violation, got {notices_opsec_errs}"
    )
    notices_copy.unlink()


# ── Row 44-46 & Mutation M12: Version/Packaging Parity & Docs/Skill Hygiene ─


def test_version_and_packaging_metadata_parity() -> None:
    import quantfunc

    assert quantfunc.__version__ == "0.1.13"

    pyproject_text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    if sys.version_info >= (3, 11):
        import tomllib

        meta = tomllib.loads(pyproject_text)
        project = meta["project"]
        assert project["version"] == "0.1.13"
        assert "Programming Language :: Python :: 3.13" in project["classifiers"]
        opt = project["optional-dependencies"]
        for extra in ("serve", "video", "all"):
            assert extra in opt and len(opt[extra]) > 0
        assert set(opt["serve"]).issubset(set(opt["all"]))
        assert set(opt["video"]).issubset(set(opt["all"]))
    else:
        assert 'version = "0.1.13"' in pyproject_text
        assert "Programming Language :: Python :: 3.13" in pyproject_text
        for extra in ("serve =", "video =", "all ="):
            assert extra in pyproject_text

    req_text = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8")
    assert "0.1.13" in req_text
    assert "0.1.2" not in req_text
    assert "0.1.03" not in req_text

    for doc_name in ("README.md", "README_zh.md"):
        doc_text = (REPO_ROOT / doc_name).read_text(encoding="utf-8")
        assert "0.1.13" in doc_text
        assert "0.1.03" not in doc_text

    skill_text = (REPO_ROOT / "skills" / "quantfunc" / "SKILL.md").read_text(encoding="utf-8")
    assert "0.1.13" in skill_text
    assert "Engine 0.0.31" in skill_text
    assert "CREATE_CONFIG_ALLOWLIST=23" in skill_text
    assert "SESSION_OPTIONS_ALLOWLIST=50" in skill_text

    for extra_doc in (
        "skills/quantfunc_install/SKILL.md",
        "skills/quantfunc_update/SKILL.md",
        "docs/RUNTIME_DEPS_INSTALL.md",
    ):
        extra_text = (REPO_ROOT / extra_doc).read_text(encoding="utf-8")
        assert "0.1.13" in extra_text, f"{extra_doc} missing 0.1.13"
        assert "0.0.31" in extra_text, f"{extra_doc} missing 0.0.31"

    http_src = (REPO_ROOT / "quantfunc" / "pipelines" / "http_server.py").read_text(encoding="utf-8")
    assert '"0.1.2"' not in http_src
    assert '"0.1.3"' not in http_src
    assert "quantfunc.__version__" in http_src

    # Verify every registered top-level lazy export resolves cleanly
    for sym in sorted(_extract_top_level_exports(REPO_ROOT)):
        assert getattr(quantfunc, sym) is not None

    import quantfunc.native as qf_native

    assert callable(qf_native.set_load_progress_callback)
    assert callable(qf_native.has_load_progress_callback_api)
    assert quantfunc.set_load_progress_callback is qf_native.set_load_progress_callback
    assert quantfunc.has_load_progress_callback_api is qf_native.has_load_progress_callback_api


def test_docs_and_skill_hygiene_and_scope(tmp_path: Path) -> None:
    assert check_docs_and_skill_hygiene(REPO_ROOT) == []

    # Mutation M12: injecting forbidden terms or L3b docstring model names MUST turn RED!
    copy_root = tmp_path / "m12_copy"
    for sub in ("quantfunc", "examples", "docs", "skills"):
        shutil.copytree(REPO_ROOT / sub, copy_root / sub, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for sf in ("README.md", "README_zh.md", "CHANGELOG.md", "SECURITY.md", "THIRD_PARTY_NOTICES.md"):
        shutil.copy2(REPO_ROOT / sf, copy_root / sf)

    assert check_docs_and_skill_hygiene(copy_root) == []
    assert check_layering_dag(copy_root) == []

    # M12(a): Injecting legacy 4-bit acronym into skills/quantfunc/SKILL.md -> RED
    skill_copy = copy_root / "skills" / "quantfunc" / "SKILL.md"
    orig_skill = skill_copy.read_text(encoding="utf-8")
    legacy_canary = _dec("53564451")
    skill_copy.write_text(orig_skill + f"\nDo not use {legacy_canary}.\n", encoding="utf-8")
    errs_legacy = check_docs_and_skill_hygiene(copy_root)
    assert any("legacy quant term" in e for e in errs_legacy), f"Expected legacy quant rejection, got {errs_legacy}"
    skill_copy.write_text(orig_skill, encoding="utf-8")

    # M12(b): Injecting QuantFuncCloudClient into README.md -> RED
    readme_copy = copy_root / "README.md"
    orig_readme = readme_copy.read_text(encoding="utf-8")
    readme_copy.write_text(orig_readme + "\nSee QuantFuncCloudClient.\n", encoding="utf-8")
    errs_cloud = check_docs_and_skill_hygiene(copy_root)
    assert any("QuantFuncCloudClient" in e for e in errs_cloud), f"Expected cloud rejection, got {errs_cloud}"

    # M12(c): Injecting out-of-scope SM90 marketing copy into README.md -> RED
    readme_copy.write_text(orig_readme + "\nEnterprise SM90 benchmark.\n", encoding="utf-8")
    errs_sm = check_docs_and_skill_hygiene(copy_root)
    assert any("SM80/SM90/SM100" in e for e in errs_sm), f"Expected SM90 rejection, got {errs_sm}"
    readme_copy.write_text(orig_readme, encoding="utf-8")

    # M12(c2): Injecting out-of-scope SM90 marketing copy into THIRD_PARTY_NOTICES.md -> RED
    notices_m12 = copy_root / "THIRD_PARTY_NOTICES.md"
    orig_notices_m12 = notices_m12.read_text(encoding="utf-8")
    notices_m12.write_text(orig_notices_m12 + f"\nEnterprise {_dec('534d3930')} notice.\n", encoding="utf-8")
    errs_notices_sm = check_docs_and_skill_hygiene(copy_root)
    assert any("SM80/SM90/SM100" in e and "THIRD_PARTY_NOTICES.md" in e for e in errs_notices_sm), (
        f"Expected SM90 rejection in THIRD_PARTY_NOTICES.md, got {errs_notices_sm}"
    )
    notices_m12.write_text(orig_notices_m12, encoding="utf-8")

    # M12(d): Injecting model name inside L3b sampling docstring -> RED
    sigmas_copy = copy_root / "quantfunc" / "sampling" / "sigmas.py"
    orig_sigmas = sigmas_copy.read_text(encoding="utf-8")
    sigmas_copy.write_text(
        orig_sigmas + '\ndef _doc_leak():\n    """minimax_h3 helper."""\n    return 0\n',
        encoding="utf-8",
    )
    errs_leak = check_layering_dag(copy_root)
    assert any("Model-name leak" in e for e in errs_leak), f"Expected L3b docstring leak, got {errs_leak}"
    sigmas_copy.write_text(orig_sigmas, encoding="utf-8")


# ── R12 Permanent Three-Tier Five-Channel OpSec/IP/Legal/SEO Hygiene Gates ──


def _make_hygiene_copy(tmp_path: Path, name: str) -> Path:
    copy_root = tmp_path / name
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    for sub in ("docs", "skills"):
        shutil.copytree(REPO_ROOT / sub, copy_root / sub, ignore=ignore)
    for rel_py in (
        "quantfunc/core/sol.py",
        "examples/minimax_h3_fl2va.py",
    ):
        dst = copy_root / rel_py
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / rel_py, dst)
    for stub_py in ("quantfunc/core/config.py", "quantfunc/native/installer.py"):
        dst = copy_root / stub_py
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text('"""Stub module for isolated mutation copy."""\n', encoding="utf-8")
    ltx_dst = copy_root / "quantfunc" / "models" / "ltx25.py"
    ltx_dst.parent.mkdir(parents=True, exist_ok=True)
    aud_key = _dec("617564696f5f63726f73735f617474656e74696f6e5f64696d")
    ltx_dst.write_text(
        f'def _check(vc, ac):\n    raise ValueError(f"missing cross_attention_dim/{aud_key}: {{vc}} {{ac}}")\n',
        encoding="utf-8",
    )
    for sf in ("SECURITY.md", "THIRD_PARTY_NOTICES.md", "pyproject.toml", "requirements.txt", ".gitignore"):
        shutil.copy2(REPO_ROOT / sf, copy_root / sf)
    compact_readme = (
        "# QuantFunc Python SDK\n\n"
        "https://www.quantfunc.com/ "
        "https://www.quantfunc.com/docs/python-sdk "
        "https://www.quantfunc.com/methodology "
        "https://www.quantfunc.com/docs/comfyui "
        "https://www.quantfunc.com/terms "
        "https://www.quantfunc.com/privacy\n"
    )
    (copy_root / "README.md").write_text(compact_readme, encoding="utf-8")
    (copy_root / "README_zh.md").write_text(compact_readme, encoding="utf-8")
    (copy_root / "CHANGELOG.md").write_text("# Changelog\n", encoding="utf-8")
    (copy_root / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
    return copy_root


def test_public_opsec_ip_hygiene() -> None:
    """B01, B02, B03, B09, B10: Verify real repo passes all three tiers, contracts, and zero-self-leak."""
    # B01: Full three-tier five-channel scan on real repository (zero self-exemptions)
    errors = check_public_opsec_ip_hygiene(REPO_ROOT)
    assert errors == [], "\n".join(errors)

    # B02: SKILL.md (0.1.13) positive contract preserved
    skill_text = (REPO_ROOT / "skills" / "quantfunc" / "SKILL.md").read_text(encoding="utf-8")
    for tok in (
        "0.1.13",
        "QuantFunc INT4",
        "convert-checkpoint",
        "QF_AUTO_UPDATE=0",
        "QuantFuncMiniMaxH3VideoVAE",
        "SolConfig",
        "apply_image_cas",
        "export_av_mp4",
    ):
        assert tok in skill_text, f"SKILL.md missing required public token {tok!r}"

    # B03: Legal, offline, and canonical SEO/GEO contracts across public docs & pyproject.toml
    sec_text = (REPO_ROOT / "SECURITY.md").read_text(encoding="utf-8")
    for tok in (
        "quantfunc@myndeer.net",
        "MYNDEER LLC",
        "https://www.quantfunc.com/terms",
        "https://www.quantfunc.com/privacy",
        "docs/NETWORK.md",
    ):
        assert tok in sec_text, f"SECURITY.md missing {tok!r}"
    assert _dec("7365637572697479407175616e7466756e632e636f6d") not in sec_text.lower()

    for doc_name in ("README.md", "README_zh.md"):
        doc_text = (REPO_ROOT / doc_name).read_text(encoding="utf-8")
        for url in (
            "https://www.quantfunc.com/",
            "https://www.quantfunc.com/docs/python-sdk",
            "https://www.quantfunc.com/methodology",
            "https://www.quantfunc.com/docs/comfyui",
            "https://www.quantfunc.com/terms",
            "https://www.quantfunc.com/privacy",
        ):
            assert url in doc_text, f"{doc_name} missing canonical link {url!r}"
        assert _FORBIDDEN_COMMERCIAL_LINK_RE.search(doc_text) is None

    pyproj_text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'Documentation = "https://www.quantfunc.com/docs/python-sdk"' in pyproj_text

    # B09: Hash table completeness + zero plaintext self-leakage in this test file
    hex64_re = re.compile(r"^[0-9a-f]{64}$")
    for name, table in (
        ("_T1_IDENTS", _T1_IDENTS),
        ("_T1_NGRAMS", _T1_NGRAMS),
        ("_T1_CJK", _T1_CJK),
        ("_T2_IDENTS", _T2_IDENTS),
        ("_T2_NGRAMS", _T2_NGRAMS),
        ("_T2_CJK", _T2_CJK),
        ("_T3_IDENTS", _T3_IDENTS),
        ("_T3_NGRAMS", _T3_NGRAMS),
        ("_T3_CJK", _T3_CJK),
    ):
        assert len(table) > 0, f"{name} must be non-empty"
        for digest in table:
            assert hex64_re.fullmatch(digest), f"{name} contains non-sha256 entry {digest!r}"
    for name, by_len in (
        ("_T2_SUBSTR_BY_LEN", _T2_SUBSTR_BY_LEN),
        ("_T3_SUBSTR_BY_LEN", _T3_SUBSTR_BY_LEN),
        ("_PUBLIC_OUTPUT_EXTRA_SUBSTR_BY_LEN", _PUBLIC_OUTPUT_EXTRA_SUBSTR_BY_LEN),
    ):
        assert len(by_len) > 0, f"{name} must be non-empty"
        for sub_len, hset in by_len.items():
            assert 4 <= sub_len <= 24 and len(hset) > 0
            for digest in hset:
                assert hex64_re.fullmatch(digest), f"{name}[{sub_len}] contains non-sha256 entry {digest!r}"

    self_source = Path(__file__).resolve().read_text(encoding="utf-8")
    assert not _has_legacy_quant_term(self_source), "Test file itself leaked legacy quant acronym"
    self_substr_hits = _scan_five_channels(
        self_source,
        ident_hashes=frozenset(),
        substr_by_len=_T2_SUBSTR_BY_LEN,
        ngram_hashes=frozenset(),
        cjk_hashes=_T1_CJK,
        allow_underscore=_T2_ALLOW_UNDERSCORE_TOKENS,
        mask_public_safetensors=False,
        policy=_HygieneScanPolicy(check_non_cpp=False, check_cas_default_doc=False),
    )
    assert self_substr_hits == [], f"Test file itself leaked plaintext secret tokens: {self_substr_hits}"

    # B10: Runtime converter rejection messages contain zero scrubbed internal tokens
    from quantfunc.core import checkpoint_convert as qcc

    for bad_fmt in (_dec("6173796d5f77346138"), _dec("6173796d5f77346138") + "_int8"):
        try:
            qcc._parse_quant_descriptor({"format": bad_fmt}, "test.comfy_quant")
            raise AssertionError("Expected UnsupportedFormatError")
        except qcc.UnsupportedFormatError as exc:
            msg = str(exc)
            assert _dec("4173796d57344138") not in msg
            assert "A8W4" in msg


def test_mutation_opsec_ip_hygiene_gates(tmp_path: Path) -> None:
    """B04..B08: Full zero-plaintext negative controls, Class B 0-FP, and M-B1 mutation arms."""
    copy_root = _make_hygiene_copy(tmp_path, "opsec_copy")
    assert check_public_opsec_ip_hygiene(copy_root) == []

    # ── B04: Tier 1 negative controls (all dynamically decoded, zero plaintext) ──
    probe_note = copy_root / "docs" / "probe_t1.md"
    t1_neg_vectors = (
        ("linux_path", _dec("2f686f6d652f616c6963652f776f726b")),
        ("macos_path", _dec("2f55736572732f616c6963652f776f726b")),
        ("media_path", _dec("2f6d656469612f6469736b2f776f726b")),
        ("mnt_path", _dec("2f6d6e742f642f776f726b")),
        ("container_path", _dec("2f726f6f742f71662d636f6d66792f617070")),
        ("win_fwd_path", _dec("433a2f55736572732f616c6963652f436f6d66795549")),
        ("win_bs_path", _dec("433a5c55736572735c616c6963655c436f6d66795549")),
        ("win_dbs_path", _dec("433a5c5c55736572735c5c616c6963655c5c436f6d66795549")),
        ("cpp_ext", _dec("71665f636170692e637070")),
        ("go_ext", _dec("6d6f64656c732f6261722e676f")),
        ("cu_ext", _dec("6b65726e656c5f67656d6d2e6375")),
        ("hpp_ext", _dec("696e7465726e616c5f6f70732e687070")),
        ("draft_placeholder", _dec("50454e44494e47204d41494e5441494e455220434f4e4649524d4154494f4e")),
        ("priv_gh_https", _dec("68747470733a2f2f6769746875622e636f6d2f5155414e5446554e432f5365637265745265706f")),
        ("priv_gh_ssh", _dec("676974406769746875622e636f6d3a5175616e7446756e632f7175616e7466756e632d7365727665722e676974")),
        ("codename_w4", _dec("57342d33")),
        ("codename_r1cr", _dec("52312043522072656772657373696f6e")),
        ("codename_dcr", _dec("64656c74612d4352")),
        ("internal_sha", _dec("66356237356532")),
        ("cjk_remote", _dec("e8bf9ce7a88b2d6c696e7578")),
    )
    for label, payload in t1_neg_vectors:
        probe_note.write_text(f"Note: {payload}\n", encoding="utf-8")
        errs = check_public_opsec_ip_hygiene(copy_root)
        assert any("Tier1" in e and "probe_t1.md" in e for e in errs), (
            f"Tier1 missed {label}: {errs}"
        )
    # Tier 1 positive controls
    probe_note.write_text(
        "Public repos: https://github.com/QuantFunc/Quantfunc-Python-SDK and "
        "https://github.com/QuantFunc/ComfyUI-QuantFunc at /path/to/model.safetensors.\n",
        encoding="utf-8",
    )
    assert check_public_opsec_ip_hygiene(copy_root) == []
    probe_note.unlink()

    # ── B05: Tier 2 obfuscation, internal underscore idents, non-native connector, fake .py, promo links ──
    ckpt_doc = copy_root / "docs" / "checkpoint-convert.md"
    orig_ckpt_doc = ckpt_doc.read_text(encoding="utf-8")
    t2_neg_vectors = (
        ("html_comment_split", _dec("6b65793c212d2d2073706c6974202d2d3e6d6170")),
        ("html_tag_split", _dec("723c623e3132383c2f623e")),
        ("backtick_em", _dec("605f6b65792d6d61705f60")),
        ("us_phrase_1", _dec("32344c5f536f6c")),
        ("us_phrase_2", _dec("617564696f5f63726f73735f617474656e74696f6e")),
        ("us_ident_1", _dec("7068335f696d616765")),
        ("phrase_2gram_img", _dec("70683320696d616765")),
        ("us_ident_2", _dec("7068335f766974")),
        ("us_ident_3", _dec("71665f696d6167655f636173")),
        ("us_ident_4", _dec("6361735f6c756d615f636f72696e67")),
        ("us_ident_5", _dec("6477645f706978656c5f726566696e6572")),
        ("us_ident_6", _dec("617564696f5f63726f73735f617474656e74696f6e5f64696d")),
        ("us_ident_7", _dec("736f6c5f766165")),
        ("non_native_1", _dec("6e6f6e2d432b2b")),
        ("non_native_2", _dec("432b2b20636f6e6e6563746f72")),
        ("non_native_3", _dec("e99d9e20432b2b")),
        ("non_native_4", _dec("432b2b20e8b7afe5be84e8bf9ee68ea5e599a8")),
        ("multiline_3gram", _dec("494e543820617564696f0a63726f73732d617474656e74696f6e")),
        ("cjk_7char", _dec("e4bf9de68aa4e8afade99fb3e4baa4e58f89e6b3a8e6848fe58a9be7b2bee5baa6")),
        ("cjk_5char", _dec("e69cace59cb0e5bca0e9878fe5908de698a0e5b084e7bc93e5ad98")),
        ("dot_lock", _dec("2e6465765f6c69625f6c6f636b")),
        ("dot_pair", _dec("2e71665f706169725f6964")),
        ("asym_fmt", _dec("6173796d5f77346138")),
        ("user_lora_bank", _dec("557365724c6f524142616e6b")),
    )
    for label, payload in t2_neg_vectors:
        ckpt_doc.write_text(orig_ckpt_doc + f"\n{payload}\n", encoding="utf-8")
        errs = check_public_opsec_ip_hygiene(copy_root)
        assert any("Tier2" in e and "checkpoint-convert.md" in e for e in errs), (
            f"Tier2 missed {label}: {errs}"
        )
    # Tier 2 positive controls (0 false positives)
    ckpt_doc.write_text(
        orig_ckpt_doc
        + "\nSafe public API: apply_image_cas apply_sol_on_pipe cas_strength SolConfig "
        + "Native C++/CUDA Visual C++ Redistributable (A,B) 低秩对.\n",
        encoding="utf-8",
    )
    assert check_public_opsec_ip_hygiene(copy_root) == []
    ckpt_doc.write_text(orig_ckpt_doc, encoding="utf-8")

    # Fake .py reference in SECURITY.md & promo link in README.md
    sec_copy = copy_root / "SECURITY.md"
    orig_sec = sec_copy.read_text(encoding="utf-8")
    sec_copy.write_text(orig_sec + "\nSee `ghost_mod.py` for details.\n", encoding="utf-8")
    assert any("nonexistent .py" in e for e in check_public_opsec_ip_hygiene(copy_root))
    sec_copy.write_text(orig_sec, encoding="utf-8")

    rm_copy = copy_root / "README.md"
    orig_rm = rm_copy.read_text(encoding="utf-8")
    rm_copy.write_text(orig_rm + "\nVisit https://www.quantfunc.com/pricing today.\n", encoding="utf-8")
    assert any("commercial promo link" in e for e in check_public_opsec_ip_hygiene(copy_root))
    rm_copy.write_text(orig_rm.replace("https://www.quantfunc.com/docs/python-sdk", "https://example.com"), encoding="utf-8")
    assert any("missing canonical URL" in e for e in check_public_opsec_ip_hygiene(copy_root))
    rm_copy.write_text(orig_rm, encoding="utf-8")

    notices_hy = copy_root / "THIRD_PARTY_NOTICES.md"
    orig_notices_hy = notices_hy.read_text(encoding="utf-8")
    notices_hy.write_text(orig_notices_hy + f"\n{_dec('6173796d5f77346138')}\n", encoding="utf-8")
    assert any("Tier2" in e and "THIRD_PARTY_NOTICES.md" in e for e in check_public_opsec_ip_hygiene(copy_root))
    notices_hy.write_text(orig_notices_hy, encoding="utf-8")

    # Narrow 3-file packaging-doc scope anti-regression checks:
    # (i) Injecting the runtime package token into docs/NETWORK.md (outside the 3-file allowlist) MUST still fail Tier2.
    net_hy = copy_root / "docs" / "NETWORK.md"
    orig_net_hy = net_hy.read_text(encoding="utf-8")
    net_hy.write_text(orig_net_hy + f"\n{_dec('6375626c6173')} {_dec('6c69626375626c6173')}\n", encoding="utf-8")
    assert any("Tier2" in e and "docs/NETWORK.md" in e for e in check_public_opsec_ip_hygiene(copy_root))
    assert any("docs/NETWORK.md" in e for e in check_docs_and_skill_hygiene(copy_root))
    net_hy.write_text(orig_net_hy, encoding="utf-8")

    # (ii) Injecting any other Tier2 forbidden token into skills/quantfunc_install/SKILL.md MUST still fail Tier2.
    inst_skill_hy = copy_root / "skills" / "quantfunc_install" / "SKILL.md"
    orig_inst_skill_hy = inst_skill_hy.read_text(encoding="utf-8")
    inst_skill_hy.write_text(orig_inst_skill_hy + f"\n{_dec('6173796d5f77346138')}\n", encoding="utf-8")
    assert any("Tier2" in e and "skills/quantfunc_install/SKILL.md" in e for e in check_public_opsec_ip_hygiene(copy_root))
    assert any("skills/quantfunc_install/SKILL.md" in e for e in check_docs_and_skill_hygiene(copy_root))
    inst_skill_hy.write_text(orig_inst_skill_hy, encoding="utf-8")

    # ── B06: Narrow multi-suffix .safetensors mask positive & smuggling negative controls ──
    pos_st_names = (
        _dec("6c74782d322e352d3232622d64697374696c6c65642d7175616e7466756e632d696e74342d723132382d616c6c696e2d696e74382e7361666574656e736f7273"),
        _dec("6d696e696d61785f68335f666c3276615f7175616e7466756e635f696e74345f723132382d34737465702e7361666574656e736f7273"),
        _dec("6d696e696d61785f68335f696d6167655f7072756e65645f773461382e7361666574656e736f7273"),
        _dec("6b726561322d747572626f2d7175616e7466756e632d696e74342d7233322e7361666574656e736f7273"),
    )
    ckpt_doc.write_text(orig_ckpt_doc + "\n" + "\n".join(pos_st_names) + "\n", encoding="utf-8")
    assert check_public_opsec_ip_hygiene(copy_root) == []

    smuggle_vectors = (
        ("short_1", _dec("6d79737664715f723132382e7361666574656e736f7273")),
        ("short_2", _dec("6d795f737664715f723132382e7361666574656e736f7273")),
        ("short_3", _dec("6d7976697433645f723132382e7361666574656e736f7273")),
        ("short_4", _dec("6d795f76697433645f723132382e7361666574656e736f7273")),
        ("short_5", _dec("6d795f76697432645f7233322e7361666574656e736f7273")),
        ("long_1", _dec("6d79666964656c69747966785f723132382e7361666574656e736f7273")),
        ("long_2", _dec("666f6f5f6b65796d61705f7233322e7361666574656e736f7273")),
        ("img_us_smuggle", _dec("6d795f7068335f696d6167655f723132382e7361666574656e736f7273")),
        ("img_cat_smuggle", _dec("6d797068335f696d6167655f723132382e7361666574656e736f7273")),
        ("phrase_1", _dec("66616b655f32346c5f736f6c5f723132382e7361666574656e736f7273")),
        ("bare_1", _dec("5175616e7446756e6320494e54342072313238")),
        ("bare_2", _dec("736d616c6c657220723332")),
    )
    for label, payload in smuggle_vectors:
        ckpt_doc.write_text(orig_ckpt_doc + f"\nDownload {payload}\n", encoding="utf-8")
        errs = check_public_opsec_ip_hygiene(copy_root)
        assert any("Tier2" in e and "checkpoint-convert.md" in e for e in errs), (
            f"Tier2 missed smuggle {label}: {errs}"
        )
    ckpt_doc.write_text(orig_ckpt_doc, encoding="utf-8")

    # ── B07: Tier 3 AST/tokenize/f-string/DataIntegrityError/CLI help= vs Class B 0-FP ──
    sol_copy = copy_root / "quantfunc" / "core" / "sol.py"
    orig_sol = sol_copy.read_text(encoding="utf-8")
    # Class B runtime symbols in code expressions must produce 0 Tier 3 false positives
    class_b_code = (
        "\ndef _class_b_probe(cfg):\n"
        f'    keys = ({_dec("617564696f5f63726f73735f617474656e74696f6e5f64696d")!r}, '
        f'{_dec("5f656e67696e655f737570706f7274735f747261636b365f6176")!r}, '
        f'{_dec("66626361636865")!r}, {_dec("2e6465765f6c69625f6c6f636b")!r}, '
        f'{_dec("2e71665f706169725f6964")!r}, {_dec("7669743364")!r}, '
        f'{_dec("6477645f706978656c5f726566696e6572")!r}, "INT8 ConvRot")\n'
        "    return cfg, keys\n"
    )
    sol_copy.write_text(orig_sol + class_b_code, encoding="utf-8")
    assert check_public_opsec_ip_hygiene(copy_root) == []

    # Tier 3 negative controls: comment, docstring, DataIntegrityError f-string, UnsupportedFormatError, CLI help=
    t3_neg_snippets = (
        ("comment_asym", f"\n# {_dec('6173796d5f77346138')} note\n"),
        ("comment_us_1", f"\n# {_dec('32344c5f536f6c')} path\n"),
        ("comment_us_2", f"\n# {_dec('617564696f5f63726f73735f617474656e74696f6e')} guard\n"),
        ("doc_ql", f'\ndef _p():\n    """{_dec("5175616c6974794c6177")} helper."""\n    return 0\n'),
        ("doc_ffx", f'\ndef _p():\n    """{_dec("466964656c6974794658")} filter."""\n    return 0\n'),
        ("doc_t6", f'\ndef _p():\n    """{_dec("547261636b2d36")} API."""\n    return 0\n'),
        (
            "raise_di_non_native",
            f'\ndef _p(k):\n    raise DataIntegrityError(f"failed: {_dec("6e6f6e2d432b2b")} {{k}}")\n',
        ),
        (
            "raise_di_dwd",
            f'\ndef _p(k):\n    raise DataIntegrityError(f"illegal wrapper {{k}} {_dec("445744")} key")\n',
        ),
        (
            "raise_uf_asym",
            f'\ndef _p(src):\n    raise UnsupportedFormatError(f"{_dec("4173796d57344138")} {{src}}")\n',
        ),
        (
            "raise_uf_packed_scales",
            f'\ndef _p():\n    raise UnsupportedFormatError("bad {_dec("282e717765696768742f2e777363616c657329")}")\n',
        ),
        (
            "raise_val_binop_add",
            f'\ndef _p():\n    raise ValueError({_dec("417379")!r} + {_dec("6d57344138")!r})\n',
        ),
        (
            "raise_usage_err",
            f'\ndef _p(k):\n    raise UsageError(f"bad {_dec("4173796d57344138")} {{k}}")\n',
        ),
        (
            "raise_not_impl",
            f'\ndef _p():\n    raise NotImplementedError("{_dec("466964656c6974794658")} mode")\n',
        ),
        (
            "cli_help_cas",
            f'\ndef _p(parser):\n    parser.add_argument("--x", help={_dec("506f73742d6465636f646520434153207368617270656e696e6720737472656e67746820696e205b302c20315d202864656661756c743a20302e3132292e")!r})\n',
        ),
    )
    for label, snippet in t3_neg_snippets:
        sol_copy.write_text(orig_sol + snippet, encoding="utf-8")
        errs = check_public_opsec_ip_hygiene(copy_root)
        assert any("Tier3" in e and "sol.py" in e for e in errs), f"Tier3 missed {label}: {errs}"
    sol_copy.write_text(orig_sol, encoding="utf-8")

    # Root-level .py files are also covered by Tier 3 repo-wide enumeration
    root_probe_py = copy_root / "root_probe.py"
    root_probe_py.write_text(
        f'def _root_p():\n    raise UsageError({_dec("417379")!r} + {_dec("6d57344138")!r})\n',
        encoding="utf-8",
    )
    try:
        root_errs = check_public_opsec_ip_hygiene(copy_root)
        assert any("Tier3" in e and "root_probe.py" in e for e in root_errs), (
            f"Tier3 missed root-level .py file: {root_errs}"
        )
    finally:
        root_probe_py.unlink()

    # ── B08 (Mutation Arm M-B1): Weakening ANY single guardrail knob MUST fail its negative control ──
    def _assert_knob_load_bearing(
        target: Path,
        orig_text: str,
        injected_text: str,
        weak_policy: _HygieneScanPolicy,
        label: str,
    ) -> None:
        target.write_text(injected_text, encoding="utf-8")
        try:
            strict_errs = check_public_opsec_ip_hygiene(copy_root)
            assert strict_errs, f"M-B1({label}): strict gate failed to catch injected violation"
            weak_errs = _check_public_opsec_ip_hygiene_with_policy(copy_root, weak_policy)
            assert weak_errs == [], (
                f"M-B1({label}): expected weakened policy to miss violation, still got {weak_errs}"
            )
        finally:
            target.write_text(orig_text, encoding="utf-8")

    # 1. Hardcoding docs to NETWORK.md only (skipping docs/checkpoint-convert.md)
    _assert_knob_load_bearing(
        ckpt_doc,
        orig_ckpt_doc,
        orig_ckpt_doc + f"\n{_dec('6173796d5f77346138')}\n",
        _HygieneScanPolicy(docs_glob_all=False),
        "docs_glob_all",
    )
    # 2. Merging Tier 3 / internal underscore idents into T2_ALLOW_UNDERSCORE_TOKENS
    leaked_t2_ident = _dec("7068335f696d616765")
    _assert_knob_load_bearing(
        ckpt_doc,
        orig_ckpt_doc,
        orig_ckpt_doc + f"\n{leaked_t2_ident}\n",
        _HygieneScanPolicy(t2_allow=_T2_ALLOW_UNDERSCORE_TOKENS | {leaked_t2_ident}),
        "t2_allow_isolation_ident",
    )
    leaked_t3_ident = _dec("617564696f5f63726f73735f617474656e74696f6e5f64696d")
    _assert_knob_load_bearing(
        ckpt_doc,
        orig_ckpt_doc,
        orig_ckpt_doc + f"\n{leaked_t3_ident}\n",
        _HygieneScanPolicy(t2_allow=_T3_ALLOW_UNDERSCORE_TOKENS),
        "t2_allow_vs_t3_allow",
    )
    # 3. Narrowing substring guard from 4..24 back to 6..24 misses 4/5-char smuggling
    _assert_knob_load_bearing(
        ckpt_doc,
        orig_ckpt_doc,
        orig_ckpt_doc + f"\n{_dec('6d79737664715f723132382e7361666574656e736f7273')}\n",
        _HygieneScanPolicy(substr_min_len=6),
        "substr_min_len_4",
    )
    # 4. Disabling underscore-splitting phrase channel misses underscore-joined phrases
    _assert_knob_load_bearing(
        sol_copy,
        orig_sol,
        orig_sol + f"\n# {_dec('617564696f5f63726f73735f617474656e74696f6e')}\n",
        _HygieneScanPolicy(split_underscore_phrases=False),
        "split_underscore_phrases",
    )
    # 5. Removing NON_CPP_RE misses non-native connector wording
    _assert_knob_load_bearing(
        ckpt_doc,
        orig_ckpt_doc,
        orig_ckpt_doc + f"\n{_dec('6e6f6e2d432b2b')}\n",
        _HygieneScanPolicy(check_non_cpp=False),
        "check_non_cpp",
    )
    # 6. Removing DataIntegrityError from ast.Raise extractor
    _assert_knob_load_bearing(
        sol_copy,
        orig_sol,
        orig_sol + f'\ndef _p(k):\n    raise DataIntegrityError(f"failed: {_dec("6e6f6e2d432b2b")} {{k}}")\n',
        _HygieneScanPolicy(raise_error_names=_T3_RAISE_ERROR_NAMES - {"DataIntegrityError"}),
        "raise_data_integrity_error",
    )
    # 7. Skipping CLI help= extraction
    _assert_knob_load_bearing(
        sol_copy,
        orig_sol,
        orig_sol
        + f'\ndef _p(parser):\n    parser.add_argument("--x", help={_dec("506f73742d6465636f646520434153207368617270656e696e6720737472656e67746820696e205b302c20315d202864656661756c743a20302e3132292e")!r})\n',
        _HygieneScanPolicy(check_cli_help=False),
        "check_cli_help",
    )
    # 8. Skipping ast.JoinedStr f-string extraction
    _assert_knob_load_bearing(
        sol_copy,
        orig_sol,
        orig_sol + f'\ndef _p(src):\n    raise UnsupportedFormatError(f"{_dec("4173796d57344138")} {{src}}")\n',
        _HygieneScanPolicy(check_fstrings=False),
        "check_fstrings",
    )
    # 9. Widening .safetensors mask to whole filenames lets smuggling slip through
    _assert_knob_load_bearing(
        ckpt_doc,
        orig_ckpt_doc,
        orig_ckpt_doc + f"\n{_dec('6d79666964656c69747966785f723132382e7361666574656e736f7273')}\n",
        _HygieneScanPolicy(wide_safetensors_mask=True),
        "narrow_safetensors_mask",
    )
    # 10. Narrowing CJK sliding window to 4 chars misses 5-char and 7-char CJK phrases
    _assert_knob_load_bearing(
        ckpt_doc,
        orig_ckpt_doc,
        orig_ckpt_doc + f"\n{_dec('e4bf9de68aa4e8afade99fb3e4baa4e58f89e6b3a8e6848fe58a9be7b2bee5baa6')}\n",
        _HygieneScanPolicy(cjk_max_len=4),
        "cjk_max_len_8",
    )
    # 11. Disabling HTML stripping misses tag/comment splitting obfuscation
    _assert_knob_load_bearing(
        ckpt_doc,
        orig_ckpt_doc,
        orig_ckpt_doc + f"\n{_dec('6b65793c212d2d2073706c6974202d2d3e6d6170')}\n",
        _HygieneScanPolicy(strip_html=False),
        "strip_html",
    )
    # 12. Disabling legal/email checks misses deprecated contact email
    _assert_knob_load_bearing(
        sec_copy,
        orig_sec,
        orig_sec.replace("quantfunc@myndeer.net", _dec("7365637572697479407175616e7466756e632e636f6d")),
        _HygieneScanPolicy(check_legal_seo=False),
        "check_legal_seo",
    )
    # 13. Disabling BinOp(Add) folding in ast.Raise misses split-literal concatenation
    _assert_knob_load_bearing(
        sol_copy,
        orig_sol,
        orig_sol + f'\ndef _p():\n    raise ValueError({_dec("417379")!r} + {_dec("6d57344138")!r})\n',
        _HygieneScanPolicy(fold_binop_add=False),
        "fold_binop_add",
    )
    # 14. Removing UsageError from ast.Raise allowlist misses UsageError message leaks
    _assert_knob_load_bearing(
        sol_copy,
        orig_sol,
        orig_sol + f'\ndef _p(k):\n    raise UsageError(f"bad {_dec("4173796d57344138")} {{k}}")\n',
        _HygieneScanPolicy(raise_error_names=_T3_RAISE_ERROR_NAMES - {"UsageError"}),
        "raise_usage_error",
    )


def test_v23_layering_exports_cli_help_and_stdout_opsec_and_mutations(tmp_path: Path) -> None:
    """S05 & M-S2/M-S3: L0->L1 zero upward imports, exports, all CLI --help/stdout OpSec, and mutations."""
    import contextlib
    import json
    import unittest.mock

    import quantfunc
    import quantfunc.cli as qf_cli
    import quantfunc.core.config as qf_cfg
    import quantfunc.native as qf_native

    # 1. Layering DAG + zero L0->L1 imports inside quantfunc/native/
    assert check_layering_dag(REPO_ROOT) == []
    native_dir = REPO_ROOT / "quantfunc" / "native"
    for py_path in sorted(native_dir.rglob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        mod = ".".join(["quantfunc", "native", *py_path.relative_to(native_dir).with_suffix("").parts])
        if mod.endswith(".__init__"):
            mod = mod[: -len(".__init__")]
        for node in ast.walk(tree):
            if isinstance(node, ast.Import | ast.ImportFrom):
                for target in _resolve_import_target(node, mod):
                    assert not target.startswith(
                        ("quantfunc.core", "quantfunc.models", "quantfunc.enhance", "quantfunc.pipelines", "quantfunc.cli")
                    ), f"Upward import in {py_path}: {target}"

    # 2. L0 native/__init__.py & top-level quantfunc/__init__.py exports parity
    expected_l0 = (
        "AuthGuidance",
        "QuantFuncAuthError",
        "is_allowed_guidance_url",
        "parse_auth_guidance",
        "configure_native_auth",
        "probe_multigpu_entitlement",
    )
    for sym in expected_l0:
        assert sym in qf_native.__all__, f"Missing L0 export {sym}"
        assert getattr(quantfunc, sym) is getattr(qf_native, sym)
    for sym in ("sync_native_auth_config", "enforce_multigpu_entitlement"):
        assert hasattr(qf_cfg, sym)
        assert getattr(quantfunc, sym) is getattr(qf_cfg, sym)

    # 3. M-S2(1) mutation guard: delayed local L0->L1 import in native/handle.py must fail DAG gate
    ms2_root = tmp_path / "ms2_layer_copy"
    shutil.copytree(
        REPO_ROOT / "quantfunc",
        ms2_root / "quantfunc",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    handle_copy = ms2_root / "quantfunc" / "native" / "handle.py"
    handle_copy.write_text(
        handle_copy.read_text(encoding="utf-8")
        + "\ndef _delayed_upward_leak():\n    from quantfunc.core.config import sync_native_auth_config\n    return sync_native_auth_config\n",
        encoding="utf-8",
    )
    ms2_errs = check_layering_dag(ms2_root)
    assert any("native(L0) -> core(L1)" in err for err in ms2_errs), f"Expected M-S2 L0->L1 failure, got {ms2_errs}"

    # 4. S05 CLI OpSec: all subcommand --help, docstrings, error text & non-JSON status/refresh stdout
    banned_cli_pat = re.compile(
        r"(?:qf-lic-v2|qf-machine-gpu-v1|\.qf_license|uid-scoped|account uid|"
        r"6-digit|epoch\s*/\s*seq|lease_seq=|/api/v1/license/)",
        re.IGNORECASE,
    )
    assert not banned_cli_pat.search(qf_cli.compute_machine_gpu_uuid.__doc__ or "")

    parser = qf_cli.build_parser()
    for cmd in (
        [],
        ["doctor"],
        ["serve"],
        ["render"],
        ["license"],
        ["license", "status"],
        ["license", "activate"],
        ["license", "refresh"],
    ):
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                parser.parse_args([*cmd, "--help"])
            raise AssertionError(f"Expected SystemExit(0) for --help on {cmd}")
        except SystemExit as exc:
            assert exc.code == 0
        help_text = buf.getvalue()
        assert not banned_cli_pat.search(help_text), f"OpSec leak in `--help` for {cmd}: {help_text}"

    # 5. Non-JSON license status/refresh omit internal tokens while --json preserves machine schema
    lic_file = tmp_path / "lic_dir" / "machine_entitlement.json"
    lic_file.parent.mkdir(parents=True, exist_ok=True)
    lic_doc = {
        "version": 2,
        "key_id": "k1",
        "payload": {
            "tier": "vip",
            "mode": "offline_file",
            "license_id": "lic_abc",
            "machine_gpu_uuid": "3a0e1295-7e34-5cb3-b44a-2f1e391e5be1",
            "gpu_count_bound": 2,
            "binding_epoch": 2,
            "lease_seq": 7,
        },
        "sig_ed25519": "ab" * 64,
    }
    lic_file.write_text(json.dumps(lic_doc), encoding="utf-8")

    st_buf = io.StringIO()
    with contextlib.redirect_stdout(st_buf):
        assert qf_cli.main(["license", "status", "--license-path", str(lic_file)]) == 0
    st_plain = st_buf.getvalue()
    assert not banned_cli_pat.search(st_plain), f"OpSec leak in non-JSON license status: {st_plain}"
    assert "bound to account)" in st_plain

    st_json_buf = io.StringIO()
    with contextlib.redirect_stdout(st_json_buf):
        assert qf_cli.main(["license", "status", "--license-path", str(lic_file), "--json"]) == 0
    st_json = json.loads(st_json_buf.getvalue())
    assert st_json["binding_scope"] == "uid"
    assert st_json["binding_epoch"] == 2
    assert st_json["lease_seq"] == 7

    refreshed_doc = json.loads(json.dumps(lic_doc))
    refreshed_doc["payload"]["lease_seq"] = 8
    cfg_empty = tmp_path / "empty_cfg.json"
    with unittest.mock.patch.object(qf_cli, "_post_license_json", return_value=(200, refreshed_doc)):
        ref_buf = io.StringIO()
        with contextlib.redirect_stdout(ref_buf):
            assert (
                qf_cli.main(
                    ["license", "refresh", "--license-path", str(lic_file), "--keyfile", str(cfg_empty)]
                )
                == 0
            )
        ref_plain = ref_buf.getvalue()
        assert not banned_cli_pat.search(ref_plain), f"OpSec leak in non-JSON refresh: {ref_plain}"
        assert f"Refreshed vip license lic_abc -> {lic_file}" in ref_plain

        ref_json_buf = io.StringIO()
        with contextlib.redirect_stdout(ref_json_buf):
            assert (
                qf_cli.main(
                    ["license", "refresh", "--license-path", str(lic_file), "--keyfile", str(cfg_empty), "--json"]
                )
                == 0
            )
        assert json.loads(ref_json_buf.getvalue())["lease_seq"] == 8

    # Error strings also zero OpSec leaks + M-S3 mutation sanity check
    err_409 = qf_cli._format_license_http_error(
        409, {"code": "MACHINE_LIMIT_REACHED", "tier": "vip", "slots_used": 2, "slots_limit": 2}
    )
    assert not banned_cli_pat.search(err_409)
    try:
        qf_cli._extract_signed_license_doc({})
        raise AssertionError("Expected ValueError on empty doc")
    except ValueError as exc:
        assert not banned_cli_pat.search(str(exc))

    # M-S3 negative control: restoring banned strings trips banned_cli_pat
    for canary in ("Epoch / Seq", "lease_seq=7", "QF-MACHINE-GPU-V1", "QF-LIC-V2", ".qf_license", "account uid"):
        assert banned_cli_pat.search(canary) is not None


# ── Track 3 v2.2 Permanent Static AST Arms (L-PIPE-NO-LIB / L-GC-NONBLOCKING / L-NO-DUP-VAE-HANDLE) ──

_ALLOWED_DEL_CALLS: frozenset[str] = frozenset(
    {
        "getattr",
        "globals",
        "is_finalizing",
        "get",
        "destroy_nonblocking",
        "_run_destroy_scope",
    }
)


def check_pipeline_no_lib_or_ctypes(repo_root: Path) -> list[str]:
    """Arm L-PIPE-NO-LIB: zero ``import ctypes``, zero ``._lib``, and zero ``nn.Module`` in L4 pipelines."""
    errors: list[str] = []
    pipe_dir = repo_root / "quantfunc" / "pipelines"
    if not pipe_dir.is_dir():
        return [f"Missing pipelines directory: {pipe_dir}"]
    for py_file in sorted(pipe_dir.rglob("*.py")):
        rel = py_file.relative_to(repo_root)
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(rel))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import) and any(a.name == "ctypes" for a in node.names):
                errors.append(f"L-PIPE-NO-LIB: import ctypes in {rel}:{node.lineno}")
            elif isinstance(node, ast.ImportFrom) and node.module == "ctypes":
                errors.append(f"L-PIPE-NO-LIB: from ctypes import in {rel}:{node.lineno}")
            elif isinstance(node, ast.Attribute) and node.attr == "_lib":
                errors.append(f"L-PIPE-NO-LIB: direct ._lib access in {rel}:{node.lineno}")
            elif isinstance(node, ast.ClassDef) and any("Module" in ast.unparse(b) for b in node.bases):
                errors.append(f"L-PIPE-NO-LIB: nn.Module subclass {node.name} in {rel}:{node.lineno}")
    return errors


def check_gc_del_nonblocking(repo_root: Path) -> list[str]:
    """Arm L-GC-NONBLOCKING: every ``def __del__`` checks ``is_finalizing`` and uses whitelisted calls only."""
    errors: list[str] = []
    pkg_dir = repo_root / "quantfunc"
    for py_file in sorted(pkg_dir.rglob("*.py")):
        rel = py_file.relative_to(repo_root)
        src = py_file.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(rel))
        for node in ast.walk(tree):
            if not (isinstance(node, ast.FunctionDef) and node.name == "__del__"):
                continue
            seg = ast.get_source_segment(src, node) or ""
            if "is_finalizing" not in seg:
                errors.append(f"L-GC-NONBLOCKING: __del__ missing is_finalizing guard in {rel}:{node.lineno}")
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call):
                    if isinstance(sub.func, ast.Name):
                        cname = sub.func.id
                    elif isinstance(sub.func, ast.Attribute):
                        cname = sub.func.attr
                    else:
                        errors.append(
                            f"L-GC-NONBLOCKING: non-whitelisted indirect call in __del__ at {rel}:{sub.lineno}"
                        )
                        continue
                    if cname not in _ALLOWED_DEL_CALLS:
                        errors.append(
                            f"L-GC-NONBLOCKING: forbidden call {cname!r} in __del__ at {rel}:{sub.lineno}"
                        )
                    elif cname == "_run_destroy_scope":
                        has_nb = any(
                            kw.arg == "nonblocking"
                            and isinstance(kw.value, ast.Constant)
                            and kw.value.value is True
                            for kw in sub.keywords
                        )
                        if not has_nb:
                            errors.append(
                                f"L-GC-NONBLOCKING: _run_destroy_scope missing nonblocking=True at {rel}:{sub.lineno}"
                            )
    return errors


def check_no_duplicate_vae_handle(repo_root: Path) -> list[str]:
    """Arm L-NO-DUP-VAE-HANDLE: zero duplicate ``class _NativeVaeHandle`` / ``_LazyNativeVaeHandle`` defs."""
    errors: list[str] = []
    targets: list[Path] = [repo_root / "quantfunc" / "models" / "minimax_h3_vae.py"]
    h3_pkg = repo_root / "quantfunc" / "models" / "_h3_vae"
    if h3_pkg.is_dir():
        targets.extend(sorted(h3_pkg.rglob("*.py")))
    for py_file in targets:
        if not py_file.is_file():
            continue
        rel = py_file.relative_to(repo_root)
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(rel))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name in ("_NativeVaeHandle", "_LazyNativeVaeHandle"):
                errors.append(f"L-NO-DUP-VAE-HANDLE: duplicate class {node.name} in {rel}:{node.lineno}")
    return errors


def test_v030_static_ast_arms_and_mutations(tmp_path: Path) -> None:
    """Verify Arm L-PIPE-NO-LIB, Arm L-GC-NONBLOCKING, Arm L-NO-DUP-VAE-HANDLE + RED mutation probes."""
    assert check_pipeline_no_lib_or_ctypes(REPO_ROOT) == []
    assert check_gc_del_nonblocking(REPO_ROOT) == []
    assert check_no_duplicate_vae_handle(REPO_ROOT) == []

    # Mutation probes on isolated copy MUST all turn RED!
    copy_root = tmp_path / "ast_arms_copy"
    shutil.copytree(REPO_ROOT / "quantfunc", copy_root / "quantfunc")

    # (1) L-PIPE-NO-LIB mutation: inject ._lib and import ctypes into a pipeline file
    p_vsr = copy_root / "quantfunc" / "pipelines" / "vsr.py"
    orig_vsr = p_vsr.read_text(encoding="utf-8")
    p_vsr.write_text(orig_vsr + "\nimport ctypes\ndef _bad(x):\n    return x._lib\n", encoding="utf-8")
    pipe_errs = check_pipeline_no_lib_or_ctypes(copy_root)
    assert any("import ctypes" in e for e in pipe_errs) and any("._lib" in e for e in pipe_errs), pipe_errs
    p_vsr.write_text(orig_vsr, encoding="utf-8")

    # (2) L-GC-NONBLOCKING mutation: inject blocking nh.destroy() into QuantFuncVAE.__del__
    p_vae = copy_root / "quantfunc" / "models" / "vae.py"
    orig_vae = p_vae.read_text(encoding="utf-8")
    p_vae.write_text(orig_vae.replace("nh.destroy_nonblocking()", "nh.destroy()", 1), encoding="utf-8")
    gc_errs = check_gc_del_nonblocking(copy_root)
    assert any("forbidden call 'destroy'" in e for e in gc_errs), gc_errs
    p_vae.write_text(orig_vae, encoding="utf-8")

    # (3) L-NO-DUP-VAE-HANDLE mutation: re-inject duplicate class _NativeVaeHandle in _h3_vae/audio_vae.py
    p_h3a = copy_root / "quantfunc" / "models" / "_h3_vae" / "audio_vae.py"
    orig_h3a = p_h3a.read_text(encoding="utf-8")
    p_h3a.write_text(orig_h3a + "\nclass _NativeVaeHandle:\n    pass\n", encoding="utf-8")
    dup_errs = check_no_duplicate_vae_handle(copy_root)
    assert any("L-NO-DUP-VAE-HANDLE" in e for e in dup_errs), dup_errs
    p_h3a.write_text(orig_h3a, encoding="utf-8")

    # (4) Dynamic upward import mutation: inject importlib.import_module("quantfunc.accelerate.serving") into L1 protocols.py
    p_proto = copy_root / "quantfunc" / "core" / "protocols.py"
    orig_proto = p_proto.read_text(encoding="utf-8")
    p_proto.write_text(
        orig_proto + '\nimport importlib\ndef _bad_dyn():\n    return importlib.import_module("quantfunc.accelerate.serving")\n',
        encoding="utf-8",
    )
    dyn_errs = check_layering_dag(copy_root)
    assert any("Upward dynamic import violation" in e for e in dyn_errs), dyn_errs
    p_proto.write_text(orig_proto, encoding="utf-8")


def test_source_map_logical_sources_compile_cleanly() -> None:
    """Every logical legacy module aggregated by tests/_source_map.py must compile with __future__ intact."""
    import sys

    tests_dir = str(Path(__file__).resolve().parent)
    if tests_dir not in sys.path:
        sys.path.insert(0, tests_dir)
    import _source_map

    assert len(_source_map.LEGACY_TO_SUBMODULES) >= 6
    for logical_rel in sorted(_source_map.LEGACY_TO_SUBMODULES):
        merged = _source_map.read_logical_source(REPO_ROOT, logical_rel)
        assert merged.strip(), f"Empty logical source for {logical_rel}"
        compile(merged, logical_rel, "exec")


def test_cold_import_dual_block_torch_and_diffusers_m15() -> None:
    """M15: Single clean subprocess simultaneously blocking torch & diffusers via sys.meta_path."""
    script = """
import sys

BLOCKED = ("torch", "diffusers")
attempted = []

class _DualBlocker:
    def find_spec(self, fullname, path, target=None):
        if fullname in BLOCKED or fullname.startswith(("torch.", "diffusers.")):
            attempted.append(fullname)
            raise ModuleNotFoundError(f"Blocked optional dep: {fullname}")
        return None

sys.meta_path.insert(0, _DualBlocker())

import quantfunc
import quantfunc.core
import quantfunc.pipelines
import quantfunc.pipelines._tile_blend as _tb
assert _tb.axis_tile_intervals(68, 32, 4) == [(0, 32), (18, 50), (36, 68)]
assert _tb.axis_tile_intervals(120, 32, 4) == [(0, 32), (22, 54), (44, 76), (66, 98), (88, 120)]

assert attempted == [], f"Unexpected import attempt during cold import: {attempted}"
for mod in BLOCKED:
    assert mod not in sys.modules, f"Heavy dependency loaded into sys.modules: {mod}"

# Self-check (mutation proof): attempting lazy import inside try/except MUST be captured.
for probe in BLOCKED:
    try:
        __import__(probe)
    except ModuleNotFoundError:
        pass
assert "torch" in attempted and "diffusers" in attempted, f"Blocker self-check failed: {attempted}"
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"STDOUT={proc.stdout}\nSTDERR={proc.stderr}"


