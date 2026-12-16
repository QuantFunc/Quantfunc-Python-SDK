"""PyPI OIDC Trusted Publishing, zero-network import, AST security, and wheel audit tests."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "publish-pypi.yml"
MANIFEST_PATH = REPO_ROOT / "quantfunc" / "native" / "engine_manifest.json"
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"
_FORBIDDEN_WHEEL_EXTS = (".so", ".dll", ".dylib", ".pyd", ".exe")


def audit_wheel_archive(wheel_path: Path) -> list[str]:
    """Verify wheel contains quantfunc/native/engine_manifest.json and zero native binaries."""
    errors: list[str] = []
    if not wheel_path.is_file():
        return [f"Missing wheel archive: {wheel_path}"]
    with zipfile.ZipFile(wheel_path, "r") as zf:
        names = zf.namelist()
    if "quantfunc/native/engine_manifest.json" not in names:
        errors.append(f"{wheel_path.name}: missing quantfunc/native/engine_manifest.json")
    for name in names:
        low = name.lower()
        if any(low.endswith(ext) for ext in _FORBIDDEN_WHEEL_EXTS):
            errors.append(f"{wheel_path.name}: forbidden binary inside wheel: {name}")
    return errors


def audit_publish_pypi_workflow(text: str) -> list[str]:
    """Validate publish-pypi.yml OIDC publishing, zero static secrets, CI test deps, and opt-in gate."""
    errors: list[str] = []
    active_lines = [line.strip() for line in text.splitlines() if line.strip() and not line.strip().startswith("#")]
    active = "\n".join(active_lines)
    if "pypa/gh-action-pypi-publish@release/v1" not in active:
        errors.append("missing pypa/gh-action-pypi-publish@release/v1")
    if "id-token: write" not in active:
        errors.append("missing id-token: write")
    if "TWINE_PASSWORD" in text or "PYPI_API_TOKEN" in text:
        errors.append("forbidden static PyPI secret reference")
    if "api.github.com" in text.lower():
        errors.append("forbidden api.github.com reference")
    if "test_pypi_compliance.py" not in active:
        errors.append("missing test_pypi_compliance.py gate")
    if not any("--index-url https://download.pytorch.org/whl/cpu" in ln and "torch>=2.4" in ln for ln in active_lines):
        errors.append("missing CPU torch>=2.4 install in build-and-audit")
    if not any("safetensors>=0.4.0" in ln for ln in active_lines):
        errors.append("missing safetensors>=0.4.0 install in build-and-audit")
    if not any("numpy" in ln and "pip install" in ln for ln in active_lines):
        errors.append("missing numpy install for safetensors.torch in build-and-audit")
    if not any(
        ln.startswith("if:") and "startsWith(github.ref, 'refs/tags/v') && vars.ENABLE_PYPI_PUBLISH == 'true'" in ln
        for ln in active_lines
    ):
        errors.append("missing exact fail-closed publish-pypi if-gate (&& vars.ENABLE_PYPI_PUBLISH == 'true')")
    return errors


def test_publish_pypi_workflow_oidc_and_zero_static_secrets() -> None:
    assert WORKFLOW_PATH.is_file(), f"Missing PyPI workflow: {WORKFLOW_PATH}"
    text = WORKFLOW_PATH.read_text(encoding="utf-8")
    assert audit_publish_pypi_workflow(text) == []

    # Mutation 1: weakening && to || on ENABLE_PYPI_PUBLISH must fail
    mut_or = text.replace("&& vars.ENABLE_PYPI_PUBLISH == 'true'", "|| vars.ENABLE_PYPI_PUBLISH == 'true'")
    assert mut_or != text
    assert any("if-gate" in e for e in audit_publish_pypi_workflow(mut_or))

    # Mutation 2: dropping safetensors>=0.4.0 must fail
    mut_no_st = text.replace('"safetensors>=0.4.0"', "")
    assert any("safetensors>=0.4.0" in e for e in audit_publish_pypi_workflow(mut_no_st))

    # Mutation 3: dropping numpy must fail
    mut_no_np = text.replace(" numpy ", " ")
    assert any("numpy" in e for e in audit_publish_pypi_workflow(mut_no_np))

    # Mutation 4: commenting out CPU torch>=2.4 must fail
    mut_no_torch = text.replace(
        'python3 -m pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.4"',
        '# python3 -m pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.4"',
    )
    assert any("torch>=2.4" in e for e in audit_publish_pypi_workflow(mut_no_torch))


def test_clean_import_zero_network_and_zero_disk_writes(tmp_path: Path) -> None:
    script = """
import builtins
import socket
import urllib.request

def _fail_net(*_a, **_kw):
    raise AssertionError("Unexpected network socket/HTTP call on import quantfunc")

socket.socket = _fail_net
socket.create_connection = _fail_net
urllib.request.urlopen = _fail_net

real_open = builtins.open
def _guarded_open(file, mode="r", *args, **kwargs):
    if any(m in mode for m in ("w", "a", "x", "+")):
        raise AssertionError(f"Unexpected file write during import quantfunc: {file!r} mode={mode!r}")
    return real_open(file, mode, *args, **kwargs)

builtins.open = _guarded_open
import quantfunc
assert quantfunc.__version__
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["HOME"] = str(tmp_path)
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_sdk_ast_no_eval_exec_powershell_or_runtime_pip() -> None:
    pkg_dir = REPO_ROOT / "quantfunc"
    for py_file in sorted(pkg_dir.rglob("*.py")):
        rel = py_file.relative_to(REPO_ROOT).as_posix()
        src = py_file.read_text(encoding="utf-8")
        assert "powershell" not in src.lower(), f"PowerShell reference in {rel}"
        assert "api.github.com" not in src.lower(), f"api.github.com reference in {rel}"
        tree = ast.parse(src, filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in ("eval", "exec"), f"Forbidden {node.func.id}() in {rel}:{node.lineno}"
            if rel != "quantfunc/cli.py" and isinstance(node, ast.Call):
                fn = node.func
                if isinstance(fn, ast.Attribute) and fn.attr in ("Popen", "run", "call", "check_call", "check_output"):
                    seg = (ast.get_source_segment(src, node) or "").lower()
                    assert not ("pip" in seg and "install" in seg), f"Runtime pip install in {rel}:{node.lineno}"


def test_wheel_manifest_compliance_and_mutation(tmp_path: Path) -> None:
    assert MANIFEST_PATH.is_file()
    pyproj_txt = PYPROJECT_PATH.read_text(encoding="utf-8")
    # Once Phase 2 bumps pyproject.toml to 0.1.9, package-data must ship native/engine_manifest.json
    if 'version = "0.1.9"' in pyproj_txt:
        assert "native/engine_manifest.json" in pyproj_txt

    # Positive synthetic wheel
    good_whl = tmp_path / "quantfunc-0.1.9-py3-none-any.whl"
    with zipfile.ZipFile(good_whl, "w") as zf:
        zf.writestr("quantfunc/__init__.py", "__version__ = '0.1.9'\n")
        zf.write(MANIFEST_PATH, "quantfunc/native/engine_manifest.json")
    assert audit_wheel_archive(good_whl) == []

    # Negative mutation 1: missing engine_manifest.json -> RED
    missing_whl = tmp_path / "quantfunc-missing-py3-none-any.whl"
    with zipfile.ZipFile(missing_whl, "w") as zf:
        zf.writestr("quantfunc/__init__.py", "__version__ = '0.1.9'\n")
    errs_missing = audit_wheel_archive(missing_whl)
    assert any("missing quantfunc/native/engine_manifest.json" in e for e in errs_missing), errs_missing

    # Negative mutation 2: leaked native binary -> RED
    bin_whl = tmp_path / "quantfunc-bin-py3-none-any.whl"
    with zipfile.ZipFile(bin_whl, "w") as zf:
        zf.write(MANIFEST_PATH, "quantfunc/native/engine_manifest.json")
        zf.writestr("quantfunc/native/libquantfunc.so", b"\x7fELF")
    errs_bin = audit_wheel_archive(bin_whl)
    assert any("forbidden binary" in e for e in errs_bin), errs_bin

    # Optional real CI wheel directory check (when QF_AUDIT_WHEEL_DIR is populated by python -m build)
    wheel_dir_raw = os.environ.get("QF_AUDIT_WHEEL_DIR", "").strip()
    if wheel_dir_raw:
        wheels = sorted(Path(wheel_dir_raw).glob("*.whl"))
        assert wheels, f"No wheels found in QF_AUDIT_WHEEL_DIR={wheel_dir_raw!r}"
        for whl in wheels:
            assert audit_wheel_archive(whl) == []
