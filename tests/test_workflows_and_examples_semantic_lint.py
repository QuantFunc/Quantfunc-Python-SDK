"""Gate 3: Semantic lint across all 20 SDK examples + docs/skills OpSec hygiene."""

from __future__ import annotations

import ast
import importlib.util
import re
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = REPO_ROOT / "examples"

_DIT_AUTO_ATTN_EXAMPLES: tuple[str, ...] = (
    "qwen_image21_transparent.py",
    "qwen_image21_t2i.py",
    "qwen_image21_edit.py",
    "ltx25_t2v_two_stage.py",
)

_OPSEC_CLEAN_DOCS: tuple[str, ...] = (
    "docs/RUNTIME_DEPS_INSTALL.md",
    "skills/quantfunc_install/SKILL.md",
    "skills/quantfunc_update/SKILL.md",
)


def _load_example_module(filename: str) -> Any:
    path = EXAMPLES_DIR / filename
    spec = importlib.util.spec_from_file_location(f"_qf_example_{path.stem}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _check_sidecar_opsec(texts: dict[str, str]) -> list[str]:
    errs: list[str] = []
    for rel, content in texts.items():
        if re.search(r"\bsidecars?\b", content, re.IGNORECASE):
            errs.append(f"Forbidden term 'sidecar' found in {rel}")
    return errs


def _discover_examples_with_attention_backend() -> list[tuple[str, str]]:
    """AST-scan ALL examples/*.py defining --attention-backend and return (filename, default)."""
    found: list[tuple[str, str]] = []
    for p in sorted(EXAMPLES_DIR.glob("*.py")):
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "add_argument"
            ):
                arg_strs = [
                    a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)
                ]
                if "--attention-backend" in arg_strs:
                    default_val = ""
                    for kw in node.keywords:
                        if kw.arg == "default" and isinstance(kw.value, ast.Constant):
                            default_val = str(kw.value.value)
                    found.append((p.name, default_val))
    return found


def test_all_20_examples_parse_and_preserve_dit_auto_attention_backend() -> None:
    """Every example parses cleanly; ALL DiT examples defining --attention-backend keep default == 'auto'."""
    py_files = sorted(EXAMPLES_DIR.glob("*.py"))
    assert len(py_files) >= 20
    for p in py_files:
        ast.parse(p.read_text(encoding="utf-8"), filename=str(p))

    discovered = _discover_examples_with_attention_backend()
    assert len(discovered) >= 12, f"Expected >= 12 examples with --attention-backend, found {len(discovered)}"
    for fname, default_val in discovered:
        assert default_val == "auto", (
            f"{fname}: DiT --attention-backend default must stay 'auto' (4-bit i4xi8), got {default_val!r}"
        )

    for fname in _DIT_AUTO_ATTN_EXAMPLES:
        mod = _load_example_module(fname)
        argv = ["--transformer", "/tmp/model.safetensors"]
        if fname == "qwen_image21_edit.py":
            argv.extend(["--ref-image", "/tmp/ref.png"])
        elif fname == "ltx25_t2v_two_stage.py":
            argv.extend(["--upscaler-id", "/tmp/up.safetensors"])
        args = mod.parse_args(argv)
        assert args.attention_backend == "auto", (
            f"{fname}: DiT --attention-backend default must stay 'auto' (4-bit i4xi8), got {args.attention_backend!r}"
        )


def test_qwen21_and_ltx25_example_semantics() -> None:
    """Verify Qwen-Image-2.1 transparent/edit/t2i and LTX-2.5 distilled/step-cache defaults."""
    # (1) qwen_image21_transparent.py: steps=4, guidance_scale=1.0, BooleanOptionalAction, fail-closed RGBA
    mod_tr = _load_example_module("qwen_image21_transparent.py")
    args_tr = mod_tr.parse_args(["--transformer", "/tmp/q21.safetensors"])
    assert args_tr.steps == 4
    assert args_tr.guidance_scale == pytest.approx(1.0)
    assert args_tr.quality_enhance is True
    assert args_tr.vae is None
    args_tr_off = mod_tr.parse_args(["--transformer", "/tmp/q21.safetensors", "--no-quality-enhance", "--vae", "/tmp/v.st"])
    assert args_tr_off.quality_enhance is False
    assert args_tr_off.vae == "/tmp/v.st"
    src_tr = (EXAMPLES_DIR / "qwen_image21_transparent.py").read_text(encoding="utf-8")
    assert '.convert("RGBA")' not in src_tr, "qwen_image21_transparent.py must fail closed instead of faking RGBA"
    assert "raise RuntimeError" in src_tr

    # (2) qwen_image21_edit.py: preserves RGBA alpha, BooleanOptionalAction, steps=6
    mod_ed = _load_example_module("qwen_image21_edit.py")
    args_ed = mod_ed.parse_args(["--transformer", "/tmp/q21.safetensors", "--ref-image", "/tmp/r.png"])
    assert args_ed.steps == 6 and args_ed.quality_enhance is True
    args_ed_off = mod_ed.parse_args(
        ["--transformer", "/tmp/q21.safetensors", "--ref-image", "/tmp/r.png", "--no-quality-enhance"]
    )
    assert args_ed_off.quality_enhance is False
    src_ed = (EXAMPLES_DIR / "qwen_image21_edit.py").read_text(encoding="utf-8")
    assert 'img.convert("RGBA")' in src_ed

    # (3) qwen_image21_t2i.py: BooleanOptionalAction
    mod_t2i = _load_example_module("qwen_image21_t2i.py")
    assert mod_t2i.parse_args(["--transformer", "/tmp/q21.safetensors"]).quality_enhance is True
    assert mod_t2i.parse_args(["--transformer", "/tmp/q21.safetensors", "--no-quality-enhance"]).quality_enhance is False

    # (4) ltx25_t2v_two_stage.py: step_cache=0.0, distilled normalized to strict bool in parse_args()
    mod_ltx = _load_example_module("ltx25_t2v_two_stage.py")
    a_base = mod_ltx.parse_args(["--transformer", "/tmp/ltx25_base.safetensors", "--upscaler-id", "/tmp/u.st"])
    assert a_base.step_cache == pytest.approx(0.0)
    assert type(a_base.distilled) is bool and a_base.distilled is False

    a_dist = mod_ltx.parse_args(["--transformer", "/tmp/ltx-2.5-22b-distilled.safetensors", "--upscaler-id", "/tmp/u.st"])
    assert type(a_dist.distilled) is bool and a_dist.distilled is True

    a_no_dist = mod_ltx.parse_args(
        ["--transformer", "/tmp/ltx-2.5-22b-distilled.safetensors", "--upscaler-id", "/tmp/u.st", "--no-distilled"]
    )
    assert type(a_no_dist.distilled) is bool and a_no_dist.distilled is False


def test_docs_skills_and_examples_opsec_zero_sidecar_and_mutation() -> None:
    """Zero 'sidecar' in docs/skills/examples and zero '516T'/'lms_v1.0_r64' across examples & quantfunc/."""
    texts = {rel: (REPO_ROOT / rel).read_text(encoding="utf-8") for rel in _OPSEC_CLEAN_DOCS}
    for p in sorted(EXAMPLES_DIR.glob("*.py")):
        texts[f"examples/{p.name}"] = p.read_text(encoding="utf-8")
    assert _check_sidecar_opsec(texts) == []

    for p in sorted(EXAMPLES_DIR.glob("*.py")) + sorted((REPO_ROOT / "quantfunc").rglob("*.py")):
        src = p.read_text(encoding="utf-8")
        rel = p.relative_to(REPO_ROOT).as_posix()
        assert "516T" not in src and "lms_v1.0_r64" not in src, f"Forbidden OpSec token in {rel}"

    # Mutation control: re-introducing 'CUDA sidecar' MUST turn RED
    mut = dict(texts)
    mut["docs/RUNTIME_DEPS_INSTALL.md"] += "\nRemove CUDA sidecar files.\n"
    assert _check_sidecar_opsec(mut), "Mutation failed to trip OpSec sidecar scanner"
