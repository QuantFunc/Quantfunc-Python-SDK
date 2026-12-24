"""Unit, parity, security, zero-rebuild, and mutation tests for SDK GPU combo selection (v0.1.12 / R16)."""

from __future__ import annotations

import inspect
import os
import re
import subprocess
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

import quantfunc
from quantfunc.core import _gpu_combos as gc
from quantfunc.core.config import ParallelConfig, normalize_parallel_config
from quantfunc.models import pssr as mpssr
from quantfunc.models import vsr as mvsr
from quantfunc.pipelines import openh3_regenerate as poh3
from quantfunc.pipelines import pssr as ppssr
from quantfunc.pipelines import vsr as pvsr

REPO_ROOT = Path(__file__).resolve().parent.parent
_GIB = 1 << 30
_MIB = 1 << 20


def _write_mini_st(path: Path) -> Path:
    import json

    hdr = json.dumps({"t.weight": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]}}).encode("utf-8")
    path.write_bytes(len(hdr).to_bytes(8, "little") + hdr + (b"\x00" * 16))
    return path


def _write_pssr_st(path: Path) -> Path:
    import json

    hdr = json.dumps({"patch_embedding.weight": {"dtype": "BF16", "shape": [1536, 32, 1, 2, 2], "data_offsets": [0, 0]}}).encode("utf-8")
    path.write_bytes(len(hdr).to_bytes(8, "little") + hdr)
    return path


def _write_empty_st(path: Path) -> Path:
    import json

    hdr = json.dumps({}).encode("utf-8")
    path.write_bytes(len(hdr).to_bytes(8, "little") + hdr)
    return path


def _patch_inventory(monkeypatch: pytest.MonkeyPatch, inv: list[gc.GpuInfo]) -> list[int]:
    calls: list[int] = []

    def _probe(*, gpu_probe: Any = None) -> tuple[gc.GpuInfo, ...]:
        calls.append(1)
        if gpu_probe is not None:
            return tuple(gpu_probe())
        return tuple(sorted(inv, key=lambda g: g.index))

    monkeypatch.setattr(gc, "probe_gpu_inventory", _probe)
    return calls


# ── U17a: Cross-repo golden parity vectors (clustering, prefix strip, 4-Pass disambiguation) ──


def test_gpu_combo_golden_parity_vectors() -> None:
    assert gc.list_gpu_combinations([]) == []

    single = [gc.GpuInfo(0, "NVIDIA GeForce RTX 5060 Ti", 120, 16 * _GIB)]
    assert [c.label for c in gc.list_gpu_combinations(single)] == ["1x RTX 5060 Ti (0)"]

    four_5090 = [gc.GpuInfo(i, "NVIDIA GeForce RTX 5090", 120, 32 * _GIB) for i in range(4)]
    assert [c.label for c in gc.list_gpu_combinations(four_5090)] == [
        "4x RTX 5090 (0,1,2,3)",
        "3x RTX 5090 (0,1,2)",
        "2x RTX 5090 (0,1)",
        "1x RTX 5090 (0)",
        "1x RTX 5090 (1)",
        "1x RTX 5090 (2)",
        "1x RTX 5090 (3)",
    ]

    # Cap at max_world=8 even with 10 homogeneous GPUs
    ten_h100 = [gc.GpuInfo(i, "NVIDIA H100 80GB HBM3", 90, 80 * _GIB) for i in range(10)]
    h100_labels = [c.label for c in gc.list_gpu_combinations(ten_h100)]
    assert h100_labels[0] == "8x H100 80GB HBM3 (0,1,2,3,4,5,6,7)"
    assert not any(lbl.startswith(("9x ", "10x ")) for lbl in h100_labels)
    assert len([lbl for lbl in h100_labels if lbl.startswith("1x ")]) == 10

    # Mixed 3x RTX 5090 + 2x RTX 3060 (exact golden order, zero cross-group combos)
    mixed = [
        gc.GpuInfo(0, "NVIDIA GeForce RTX 5090", 120, 32 * _GIB),
        gc.GpuInfo(1, "NVIDIA RTX 5090", 120, 32 * _GIB),
        gc.GpuInfo(2, "GeForce RTX 5090", 120, 32 * _GIB),
        gc.GpuInfo(3, "NVIDIA GeForce RTX 3060", 86, 12 * _GIB),
        gc.GpuInfo(4, "RTX 3060", 86, 12 * _GIB),
    ]
    assert [c.label for c in gc.list_gpu_combinations(mixed)] == [
        "3x RTX 5090 (0,1,2)",
        "2x RTX 5090 (0,1)",
        "2x RTX 3060 (3,4)",
        "1x RTX 5090 (0)",
        "1x RTX 5090 (1)",
        "1x RTX 5090 (2)",
        "1x RTX 3060 (3)",
        "1x RTX 3060 (4)",
    ]

    # Heterogeneous SM and same-SM different model yield single-GPU entries only
    heterog = [
        gc.GpuInfo(0, "NVIDIA GeForce RTX 4090", 89, 24 * _GIB),
        gc.GpuInfo(1, "NVIDIA GeForce RTX 3060", 86, 12 * _GIB),
    ]
    assert [c.label for c in gc.list_gpu_combinations(heterog)] == [
        "1x RTX 4090 (0)",
        "1x RTX 3060 (1)",
    ]
    same_sm_diff = [
        gc.GpuInfo(0, "NVIDIA GeForce RTX 4090", 89, 24 * _GIB),
        gc.GpuInfo(1, "NVIDIA GeForce RTX 4060 Ti", 89, 16 * _GIB),
    ]
    assert [c.label for c in gc.list_gpu_combinations(same_sm_diff)] == [
        "1x RTX 4090 (0)",
        "1x RTX 4060 Ti (1)",
    ]


def test_gpu_combo_vram_clustering_disambiguation_and_permutation_invariance() -> None:
    import itertools

    # 3060 12GB vs 8GB split & disambiguated
    diff_vram = [
        gc.GpuInfo(0, "RTX 3060", 86, 12 * _GIB),
        gc.GpuInfo(1, "RTX 3060", 86, 8 * _GIB),
    ]
    assert [c.label for c in gc.list_gpu_combinations(diff_vram)] == [
        "1x RTX 3060 12GB (0)",
        "1x RTX 3060 8GB (1)",
    ]

    # WDDM 23.52 GiB vs 24.00 GiB (2% <= 10%) merge
    wddm_pair = [
        gc.GpuInfo(0, "RTX 4090", 89, int(23.52 * _GIB)),
        gc.GpuInfo(1, "RTX 4090", 89, 24 * _GIB),
    ]
    wddm_labels = [c.label for c in gc.list_gpu_combinations(wddm_pair)]
    assert wddm_labels[0] == "2x RTX 4090 (0,1)"

    # VRAM=0 is NEVER a wildcard: (12GB, 0, 8GB) MUST produce 3 distinct groups
    with_zero = [
        gc.GpuInfo(0, "RTX 3060", 86, 12 * _GIB),
        gc.GpuInfo(1, "RTX 3060", 86, 0),
        gc.GpuInfo(2, "RTX 3060", 86, 8 * _GIB),
    ]
    zero_labels = [c.label for c in gc.list_gpu_combinations(with_zero)]
    assert zero_labels == [
        "1x RTX 3060 12GB (0)",
        "1x RTX 3060 8GB (2)",
        "1x RTX 3060 0GB (1)",
    ]
    assert len({lbl.casefold() for lbl in zero_labels}) == 3

    # <5 GiB fine disambiguation (4.0 GiB vs 4.49 GiB -> 4.0GB vs 4.5GB)
    small_vram = [
        gc.GpuInfo(0, "SmallGPU", 75, 4 * _GIB),
        gc.GpuInfo(1, "SmallGPU", 75, int(4.49 * _GIB)),
    ]
    assert [c.label for c in gc.list_gpu_combinations(small_vram)] == [
        "1x SmallGPU 4.5GB (1)",
        "1x SmallGPU 4.0GB (0)",
    ]

    # Pass 3b MiB disambiguation when rounded .1f GB still collides
    tiny_vram = [
        gc.GpuInfo(0, "TinyGPU", 75, 0),
        gc.GpuInfo(1, "TinyGPU", 75, 10 * _MIB),
    ]
    assert [c.label for c in gc.list_gpu_combinations(tiny_vram)] == [
        "1x TinyGPU 10MiB (1)",
        "1x TinyGPU 0MiB (0)",
    ]

    # Same name, different SM -> SM8.6 / SM8.9 disambiguation
    diff_sm = [
        gc.GpuInfo(0, "OEM GPU", 86, 24 * _GIB),
        gc.GpuInfo(1, "OEM GPU", 89, 24 * _GIB),
    ]
    assert [c.label for c in gc.list_gpu_combinations(diff_sm)] == [
        "1x OEM GPU SM8.9 (1)",
        "1x OEM GPU SM8.6 (0)",
    ]

    # Permutation invariance for [100, 91, 82] GiB chain (strict max-min <= max // 10)
    vrams = (100 * _GIB, 91 * _GIB, 82 * _GIB)
    for perm in itertools.permutations(vrams):
        inv = [gc.GpuInfo(i, "Card", 90, v) for i, v in enumerate(perm)]
        combos = gc.list_gpu_combinations(inv)
        multi = [c for c in combos if len(c.devices) > 1]
        assert len(multi) == 1
        pair_vrams = [perm[d] for d in multi[0].devices]
        assert sorted(pair_vrams) == [91 * _GIB, 100 * _GIB]
        assert (max(pair_vrams) - min(pair_vrams)) <= max(pair_vrams) // 10


def test_gpu_display_name_sanitization_and_round_trip() -> None:
    assert gc.normalize_gpu_display_name("NVIDIA GeForce RTX 5090", sm=120) == "RTX 5090"
    assert gc.normalize_gpu_display_name("NVIDIA RTX 5090", sm=120) == "RTX 5090"
    assert gc.normalize_gpu_display_name("  nvidia\t\x1b[31m  geforce  RTX (5090)\x00 ", sm=120) == "RTX 5090"
    assert gc.normalize_gpu_display_name("nvidia\tgeforce\nrtx 3060", sm=86) == "rtx 3060"
    assert gc.normalize_gpu_display_name("", sm=89) == "GPU SM8.9"
    assert gc.normalize_gpu_display_name("NVIDIA GeForce", sm=0) == "GPU"
    long_name = "A" * 160
    cleaned = gc.normalize_gpu_display_name(long_name, sm=120)
    assert len(cleaned) <= 126
    inv = [
        gc.GpuInfo(0, long_name, 120, 32 * _GIB),
        gc.GpuInfo(1, long_name, 89, 24 * _GIB),
    ]
    for combo in gc.list_gpu_combinations(inv):
        parsed = gc.parse_gpu_combo_syntax(combo.label)
        assert parsed is not None
        assert parsed[2] == combo.devices


# ── U17b: Zero heavy imports, zero CUDA context, Windows winmode=0x00000800 & 7 driver symbols ──


def test_cold_import_zero_heavy_imports_and_zero_cuda_init() -> None:
    script = """
import sys
for blocked in ("torch", "diffusers", "transformers", "accelerate", "huggingface_hub"):
    sys.modules[blocked] = None

import quantfunc
from quantfunc.core import _gpu_combos as gc

assert gc.normalize_gpu_display_name("NVIDIA GeForce RTX 5090", sm=120) == "RTX 5090"
inv = gc.probe_gpu_inventory()
assert isinstance(inv, tuple)
for blocked in ("torch", "diffusers", "transformers", "accelerate", "huggingface_hub"):
    assert sys.modules.get(blocked) is None, f"Heavy dep imported: {blocked}"
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"STDOUT={proc.stdout}\nSTDERR={proc.stderr}"

    # Verify probe_gpu_inventory does not initialize torch.cuda when already loaded
    script_torch = """
import os, sys, torch
from quantfunc.core import _gpu_combos as gc
os.environ.pop("CUDA_VISIBLE_DEVICES", None)
if not torch.cuda.is_initialized():
    _ = gc.probe_gpu_inventory()
    assert torch.cuda.is_initialized() is False, "probe_gpu_inventory initialized CUDA context!"
"""
    env2 = dict(os.environ)
    env2["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env2["PYTHONPATH"] if env2.get("PYTHONPATH") else "")
    proc2 = subprocess.run([sys.executable, "-c", script_torch], env=env2, capture_output=True, text=True, check=False)
    assert proc2.returncode == 0, f"STDOUT={proc2.stdout}\nSTDERR={proc2.stderr}"


def test_probe_four_tiers_winmode_and_7_driver_symbols(monkeypatch: pytest.MonkeyPatch) -> None:
    import ctypes

    win_calls: list[tuple[str, dict[str, Any]]] = []
    symbol_meta: dict[str, tuple[Any, Any]] = {}

    def _make_drv(*, has_v2: bool = True, init_rc: int = 0) -> Any:
        class _Fn:
            def __init__(self, nm: str, impl: Any) -> None:
                self._nm = nm
                self._impl = impl
                self.argtypes: Any = None
                self.restype: Any = None

            def __call__(self, *args: Any) -> Any:
                symbol_meta[self._nm] = (self.argtypes, self.restype)
                return self._impl(*args)

        drv = SimpleNamespace(
            cuInit=_Fn("cuInit", lambda _f: init_rc),
            cuDeviceGetCount=_Fn("cuDeviceGetCount", lambda p: (setattr(p._obj, "value", 1), 0)[1]),
            cuDeviceGet=_Fn("cuDeviceGet", lambda p, idx: (setattr(p._obj, "value", idx), 0)[1]),
            cuDeviceGetName=_Fn(
                "cuDeviceGetName",
                lambda buf, _n, _d: (setattr(buf, "value", b"NVIDIA GeForce RTX 5090\x07"), 0)[1],
            ),
            cuDeviceGetAttribute=_Fn(
                "cuDeviceGetAttribute",
                lambda p, attr, _d: (setattr(p._obj, "value", 12 if attr == 75 else 0), 0)[1],
            ),
            cuDeviceTotalMem=_Fn("cuDeviceTotalMem", lambda p, _d: (setattr(p._obj, "value", 32 * _GIB), 0)[1]),
        )
        if has_v2:
            drv.cuDeviceTotalMem_v2 = _Fn(
                "cuDeviceTotalMem_v2", lambda p, _d: (setattr(p._obj, "value", 32 * _GIB), 0)[1]
            )
        return drv

    fake_nt_drv = _make_drv(has_v2=True)

    def _fake_windll(name: str, **kw: Any) -> Any:
        win_calls.append((name, kw))
        return fake_nt_drv

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(gc.os, "name", "nt")
    monkeypatch.setattr(ctypes, "WinDLL", _fake_windll, raising=False)

    # Clear torch from sys.modules locally via dict patch so Tier 3 runs
    fake_torch_uninit = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_initialized=lambda: False, is_available=lambda: False)
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch_uninit)

    inv = gc.probe_gpu_inventory()
    assert len(inv) == 1 and inv[0].display_name == "RTX 5090" and inv[0].sm == 120
    assert win_calls == [("nvcuda.dll", {"winmode": 0x00000800})]
    for sym in (
        "cuInit",
        "cuDeviceGetCount",
        "cuDeviceGet",
        "cuDeviceGetName",
        "cuDeviceGetAttribute",
        "cuDeviceTotalMem_v2",
    ):
        assert sym in symbol_meta and symbol_meta[sym][0] is not None and symbol_meta[sym][1] is not None
    assert fake_nt_drv.cuDeviceTotalMem.argtypes is not None and fake_nt_drv.cuDeviceTotalMem.restype is not None

    # Fallback to cuDeviceTotalMem (v1) when _v2 is absent
    symbol_meta.clear()
    fake_nt_drv = _make_drv(has_v2=False)
    inv_v1 = gc.probe_gpu_inventory()
    assert len(inv_v1) == 1 and inv_v1[0].total_vram_bytes == 32 * _GIB
    assert "cuDeviceTotalMem" in symbol_meta

    # M09: omitting winmode=0x00000800 must fail the Windows DLL-hijacking guard assertion
    def _strict_windll(name: str, **kw: Any) -> Any:
        if kw.get("winmode") != 0x00000800:
            raise AssertionError("MISSING winmode=0x00000800")
        return fake_nt_drv

    monkeypatch.setattr(ctypes, "WinDLL", _strict_windll, raising=False)
    assert len(gc.probe_gpu_inventory()) == 1
    with pytest.raises(AssertionError, match="winmode"):
        _strict_windll("nvcuda.dll")

    # Tier 1: CUDA_VISIBLE_DEVICES="" returns ()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert gc.probe_gpu_inventory() == ()
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    # Tier 2: loaded torch with is_initialized() == True
    fake_torch_init = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            is_initialized=lambda: True,
            is_available=lambda: True,
            device_count=lambda: 1,
            get_device_properties=lambda _i: SimpleNamespace(name="NVIDIA RTX 4090", major=8, minor=9, total_memory=24 * _GIB),
        )
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch_init)
    inv_t2 = gc.probe_gpu_inventory()
    assert len(inv_t2) == 1 and inv_t2[0].sm == 89

    # Tier 4: driver unavailable, fake CPU torch is_available() == True
    fake_nt_drv = _make_drv(init_rc=100)
    fake_torch_t4 = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            is_initialized=lambda: False,
            is_available=lambda: True,
            device_count=lambda: 1,
            get_device_properties=lambda _i: SimpleNamespace(name="RTX 3090", major=8, minor=6, total_memory=24 * _GIB),
        )
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch_t4)
    inv_t4 = gc.probe_gpu_inventory()
    assert len(inv_t4) == 1 and inv_t4[0].display_name == "RTX 3090"

    # Duplicate GPU index in probe rejected
    with pytest.raises(ValueError, match="Duplicate"):
        gc.probe_gpu_inventory(gpu_probe=lambda: [gc.GpuInfo(0, "A", 89, _GIB), gc.GpuInfo(0, "B", 89, _GIB)])


# ── U17c & M07: Strict ASCII .fullmatch(), anti-ReDoS, empty-string & sanitized errors ──


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "   ",
        None,
        123,
        b"0,1",
        "bogus",
        "0,1",
        "2x RTX 5090 (0,1)\n",
        "2x RTX 5090 (0,1)\t",
        "2x RTX 5090 (0,1)\x1b[31m",
        "\n2x RTX 5090 (0,1)",
        "auto\n",
        " auto ",
        "2x " + ("A" * 260) + " (0,1)",
        "2x RTX 5090 (0," + ("1" * 5001) + ")",
        "２x RTX 5090 (0,1)",
        "2x RTX 5090 (00,1)",
        "2x RTX 5090 (0,01)",
        "2x RTX 5090 ((0,1))",
        "2x RTX 5090 (0,0)",
        "2x RTX 5090 (0,1,2)",
        "9x RTX 5090 (0,1,2,3,4,5,6,7,8)",
        "1x RTX 5090 (-1)",
        "1x RTX 5090 (2147483648)",
    ],
)
def test_parse_gpu_combo_syntax_adversarial_fail_closed(bad: Any) -> None:
    with pytest.raises(ValueError) as excinfo:
        gc.parse_gpu_combo_syntax(bad)
    msg = str(excinfo.value)
    assert "\x1b" not in msg and "\n" not in msg


def test_sdk_index_csv_bounds_fullmatch_and_redos_timing() -> None:
    for bad_csv in (
        "",
        "   ",
        "0,1\n",
        "0,1" + ",2" * 130,  # len > 256
        "00,1",
        "0,01",
        "0,0",
        "０,１",
        "0,1,2,3,4,5,6,7,8",  # > 8 GPUs
        "-1",
        "2147483648",
    ):
        with pytest.raises(ValueError):
            gc.resolve_gpu_devices_spec(bad_csv)

    # M07 contrast: .match() would accept trailing \n, .fullmatch() MUST reject it
    assert gc._SDK_INDEX_CSV_RE.match("0,1\n") is not None
    assert gc._SDK_INDEX_CSV_RE.fullmatch("0,1\n") is None
    assert gc._GPU_COMBO_RE.match("2x RTX 5090 (0,1)\n") is not None
    assert gc._GPU_COMBO_RE.fullmatch("2x RTX 5090 (0,1)\n") is None

    # Anti-ReDoS linear-time guard (< 50 ms)
    for evil in (" " * 10_000, "1x " + "a " * 5_000, "0," * 5_000):
        t0 = time.perf_counter()
        with pytest.raises(ValueError):
            gc.resolve_gpu_devices_spec(evil)
        assert (time.perf_counter() - t0) < 0.05


# ── U17d & M12: ParallelConfig.from_gpu_combo, normalize_parallel_config & mutual exclusion ──


def test_parallel_config_from_gpu_combo_and_normalize_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    mixed = [
        gc.GpuInfo(0, "NVIDIA GeForce RTX 5090", 120, 32 * _GIB),
        gc.GpuInfo(1, "NVIDIA GeForce RTX 5090", 120, 32 * _GIB),
        gc.GpuInfo(2, "NVIDIA GeForce RTX 5090", 120, 32 * _GIB),
        gc.GpuInfo(3, "NVIDIA GeForce RTX 3060", 86, 12 * _GIB),
        gc.GpuInfo(4, "NVIDIA GeForce RTX 3060", 86, 12 * _GIB),
    ]
    _patch_inventory(monkeypatch, mixed)

    # Existing contract: ParallelConfig(devices="0,1") MUST still raise ValueError
    with pytest.raises(ValueError):
        ParallelConfig(devices="0,1")  # type: ignore[arg-type]

    assert ParallelConfig.from_gpu_combo("auto").devices == ()
    assert ParallelConfig.from_gpu_combo("auto_homogeneous").devices == (0, 1, 2)
    assert ParallelConfig.from_gpu_combo("3x RTX 5090 (0,1,2)").devices == (0, 1, 2)
    assert ParallelConfig.from_gpu_combo("0,1,2").devices == (0, 1, 2)
    assert ParallelConfig.from_gpu_combo(3).devices == (3,)
    assert ParallelConfig.from_gpu_combo([3, 4]).devices == (3, 4)

    # Cross-group heterogeneous rejection
    with pytest.raises(ValueError, match="PAR_HETEROG_SM"):
        ParallelConfig.from_gpu_combo("0,3")

    # Foreign combo: default allow_fallback=False fails closed; allow_fallback=True returns empty
    with pytest.raises(ValueError, match="not available"):
        ParallelConfig.from_gpu_combo("4x RTX 5090 (0,1,2,3)")
    assert ParallelConfig.from_gpu_combo("4x RTX 5090 (0,1,2,3)", allow_fallback=True).devices == ()

    # Largest group wins for auto_homogeneous
    _patch_inventory(
        monkeypatch,
        [gc.GpuInfo(i, "RTX 5090", 120, 32 * _GIB) for i in range(2)]
        + [gc.GpuInfo(i, "RTX 3060", 86, 12 * _GIB) for i in range(2, 6)],
    )
    assert gc.resolve_gpu_devices_spec("auto_homogeneous") == (2, 3, 4, 5)

    # Single-GPU host: auto_homogeneous -> () -> normalize_parallel_config returns None
    _patch_inventory(monkeypatch, [gc.GpuInfo(0, "RTX 5060 Ti", 120, 16 * _GIB)])
    assert normalize_parallel_config(gpu_devices="auto_homogeneous") is None
    assert normalize_parallel_config(gpu_devices="auto") is None
    assert normalize_parallel_config(parallel={"devices": "auto"}) is None

    # Single non-zero GPU routing
    _patch_inventory(monkeypatch, mixed)
    p1 = normalize_parallel_config(gpu_devices="1x RTX 3060 (3)")
    assert p1 is not None and p1.devices == (3,) and p1.primary_device == 3 and p1.to_wire_dict() is None
    p_map = normalize_parallel_config(parallel={"devices": "2x RTX 3060 (3,4)"})
    assert p_map is not None and p_map.devices == (3, 4)

    # Strict mutual exclusion
    for bad_kw in (
        {"gpu_devices": "auto", "devices": [0, 1]},
        {"gpu_devices": "auto", "parallel": {"devices": [0, 1]}},
        {"gpu_devices": "auto", "parallel": {}},
        {"gpu_devices": "auto", "parallel_config": ParallelConfig(devices=(0, 1))},
    ):
        with pytest.raises(ValueError, match="at most one"):
            normalize_parallel_config(**bad_kw)  # type: ignore[arg-type]


# ── U17e & M04: H3 odd/non-pow2 stage_split, missing config world=6, single GPU, ZERO inference rebuild ──


def test_h3_stage_split_missing_config_world6_and_zero_inference_rebuild(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from quantfunc.models.flux2 import QuantFuncFlux2Transformer2DModel
    from quantfunc.models.minimax_h3 import QuantFuncMiniMaxH3Transformer3DModel
    from quantfunc.models.minimax_h3_image import QuantFuncMiniMaxH3ImageTransformer2DModel
    from quantfunc.native import handle as handle_mod

    ckpt = _write_mini_st(tmp_path / "m.safetensors")
    eight_5090 = [gc.GpuInfo(i, "RTX 5090", 120, 32 * _GIB) for i in range(8)]
    _patch_inventory(monkeypatch, eight_5090)

    created_configs: list[tuple[int, dict[str, Any]]] = []

    class _FakeLib:
        def qf_version_string(self) -> bytes:
            return b"0.0.30"

        def qf_xfm_create(self, *_a: Any, **_kw: Any) -> int:
            return 1

    class _FakeHandle:
        def __init__(self, dev: int, cfg: dict[str, Any]) -> None:
            self.device_id = dev
            self.config = cfg
            self.lib = _FakeLib()
            self.xfm = object()
            self.closed = False

        def is_closed(self) -> bool:
            return self.closed

        def close(self) -> None:
            self.closed = True

    def _spy_create(_lib: Any, *, weights_path: str, device_id: int = 0, config_json: dict[str, Any], **_kw: Any) -> Any:
        created_configs.append((device_id, dict(config_json)))
        return _FakeHandle(device_id, dict(config_json))

    monkeypatch.setattr(handle_mod.QFEngineHandle, "create", staticmethod(_spy_create))
    monkeypatch.setattr(
        "quantfunc.models.base.resolve_effective_engine_version",
        lambda _lib: (0, 0, 30),
    )
    monkeypatch.setattr("quantfunc.models.base.sync_native_auth_config", lambda *_a, **_kw: None)

    # With num_attention_heads=56: 2,4,7,8 -> auto; 3,5,6 -> stage_split
    for world, expected_strat in (
        (2, "auto"),
        (3, "stage_split"),
        (4, "auto"),
        (5, "stage_split"),
        (6, "stage_split"),
        (7, "auto"),
        (8, "auto"),
    ):
        created_configs.clear()
        combo = f"{world}x RTX 5090 ({','.join(str(i) for i in range(world))})"
        m = QuantFuncMiniMaxH3Transformer3DModel.from_pretrained(
            ckpt,
            config={"num_attention_heads": 56, "num_layers": 50},
            gpu_devices=combo,
            lib=_FakeLib(),
        )
        assert len(created_configs) == 1
        assert created_configs[0][1]["parallel"]["strategy"] == expected_strat, world
        assert m._engine_config.parallel.strategy == expected_strat

    # Missing config head count: world in {3,5,6,7} -> stage_split; {2,4,8} -> auto (H3 & H3-Image)
    h3i_no_heads_cfg = {"in_channels": 16, "text_dim": 64, "patch_size": [1, 2, 2]}
    for model_cls, min_cfg in (
        (QuantFuncMiniMaxH3Transformer3DModel, {}),
        (QuantFuncMiniMaxH3ImageTransformer2DModel, h3i_no_heads_cfg),
    ):
        for world, expected_strat in (
            (2, "auto"),
            (3, "stage_split"),
            (4, "auto"),
            (5, "stage_split"),
            (6, "stage_split"),
            (7, "stage_split"),
            (8, "auto"),
        ):
            created_configs.clear()
            combo = f"{world}x RTX 5090 ({','.join(str(i) for i in range(world))})"
            model_cls.from_pretrained(ckpt, config=min_cfg, gpu_devices=combo, lib=_FakeLib())
            assert created_configs[0][1]["parallel"]["strategy"] == expected_strat, (model_cls.__name__, world)

    # M04: disabling _supports_stage_split_odd_world keeps world=6 on auto
    monkeypatch.setattr(QuantFuncMiniMaxH3Transformer3DModel, "_supports_stage_split_odd_world", False)
    created_configs.clear()
    QuantFuncMiniMaxH3Transformer3DModel.from_pretrained(
        ckpt, config={}, gpu_devices="6x RTX 5090 (0,1,2,3,4,5)", lib=_FakeLib()
    )
    assert created_configs[0][1]["parallel"]["strategy"] == "auto"
    monkeypatch.setattr(QuantFuncMiniMaxH3Transformer3DModel, "_supports_stage_split_odd_world", True)

    # Non-H3 DiT keeps strategy="auto" for world=3
    monkeypatch.setattr("quantfunc.models.flux2.validate_flux2_checkpoint", lambda *_a, **_kw: {})
    monkeypatch.setattr(
        QuantFuncFlux2Transformer2DModel,
        "_build_extra_create_config",
        classmethod(lambda *_a, **_kw: {}),
    )
    created_configs.clear()
    QuantFuncFlux2Transformer2DModel.from_pretrained(
        ckpt,
        config={"in_channels": 64, "context_in_dim": 64, "num_attention_heads": 24},
        gpu_devices="3x RTX 5090 (0,1,2)",
        lib=_FakeLib(),
    )
    assert created_configs[0][1]["parallel"]["strategy"] == "auto"

    # Single non-zero GPU -> device_id=3, no parallel wire dict
    created_configs.clear()
    m_single = QuantFuncMiniMaxH3Transformer3DModel.from_pretrained(
        ckpt, config={}, gpu_devices="1x RTX 5090 (3)", lib=_FakeLib()
    )
    assert created_configs[0][0] == 3 and "parallel" not in created_configs[0][1]
    assert m_single._device_id == 3

    # Repeated 3x inference calls trigger ZERO model object reconstructions (qf_xfm_create called once)
    created_configs.clear()
    m_reuse = QuantFuncMiniMaxH3Transformer3DModel.from_pretrained(
        ckpt, config={"num_attention_heads": 56}, gpu_devices="2x RTX 5090 (0,1)", lib=_FakeLib()
    )
    step_calls: list[int] = []
    monkeypatch.setattr(
        m_reuse,
        "forward",
        lambda *_a, **_kw: (step_calls.append(1), torch.zeros(1, 2))[1],
    )
    for _ in range(3):
        _ = m_reuse(torch.zeros(1, 2))
    assert len(step_calls) == 3
    assert len(created_configs) == 1


# ── U18: All 18 pipeline signatures + multi-component forwarding zero self-conflict ──


def test_all_18_pipelines_expose_devices_and_gpu_devices_and_no_self_conflict(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from quantfunc.models import minimax_h3 as h3_mod
    from quantfunc.models import minimax_h3_image as h3i_mod
    from quantfunc.models import minimax_h3_vae as h3_vae_mod
    from quantfunc.models import vae as vae_mod
    from quantfunc.pipelines import (
        fibo2,
        flux2,
        flux3,
        ideogram46,
        krea2,
        ltx25,
        minimax_h3,
        minimax_h3_image,
        moss_image,
        qwen_image,
        qwenimage21,
        wan,
        zimage,
    )

    all_15_loaders = [
        fibo2.load_fibo2_pipeline,
        flux2.load_flux2_pipeline,
        flux3.load_flux3_pipeline,
        ideogram46.load_ideogram46_pipeline,
        krea2.load_krea2_pipeline,
        ltx25.load_ltx25_pipeline,
        minimax_h3.load_minimax_h3_pipeline,
        minimax_h3_image.load_minimax_h3_image_pipeline,
        moss_image.load_moss_image_pipeline,
        poh3.load_openh3_regenerate_pipeline,
        ppssr.load_pssr_pipeline,
        qwen_image.load_qwen_image_pipeline,
        qwenimage21.load_qwenimage21_pipeline,
        wan.load_wan_pipeline,
        zimage.load_zimage_pipeline,
    ]
    for fn in all_15_loaders:
        sig = inspect.signature(fn)
        assert "devices" in sig.parameters, fn.__name__
        assert "gpu_devices" in sig.parameters, fn.__name__
        assert sig.parameters["gpu_devices"].kind is inspect.Parameter.KEYWORD_ONLY, fn.__name__
        assert sig.parameters["gpu_devices"].default is None, fn.__name__

    for vsr_cls in (pvsr.QuantFuncSeedVR2Pipeline, pvsr.QuantFuncRelayVSRPipeline, pvsr.QuantFuncFlashVSRPipeline):
        sig = inspect.signature(vsr_cls.from_pretrained)
        assert "devices" in sig.parameters and "gpu_devices" in sig.parameters
        assert sig.parameters["devices"].kind is inspect.Parameter.KEYWORD_ONLY
        assert sig.parameters["gpu_devices"].kind is inspect.Parameter.KEYWORD_ONLY

    # Early-return guards in models/pssr.py & pipelines/openh3_regenerate.py MUST NOT drop gpu_devices
    two_5090 = [gc.GpuInfo(0, "RTX 5090", 120, 32 * _GIB), gc.GpuInfo(1, "RTX 5090", 120, 32 * _GIB)]
    _patch_inventory(monkeypatch, two_5090)

    pssr_par = mpssr._normalize_pssr_parallel_obj(None, devices=None, gpu_devices="2x RTX 5090 (0,1)")
    assert pssr_par is not None and pssr_par.devices == (0, 1)
    with pytest.raises(ValueError, match="at most one"):
        mpssr._normalize_pssr_parallel_obj({}, devices=None, gpu_devices="2x RTX 5090 (0,1)")

    regen_par = poh3._normalize_regen_parallel_obj(None, devices=None, gpu_devices="2x RTX 5090 (0,1)")
    assert regen_par is not None and regen_par.devices == (0, 1)
    with pytest.raises(ValueError, match="at most one"):
        poh3._normalize_regen_parallel_obj({}, devices=None, gpu_devices="2x RTX 5090 (0,1)")

    # load_pssr_pipeline Step 2 receives parallel=resolved_par, devices=None, gpu_devices=None (zero self-conflict)
    ckpt = _write_pssr_st(tmp_path / "pssr.safetensors")
    pssr_pipe = ppssr.load_pssr_pipeline(
        ckpt,
        gpu_devices="2x RTX 5090 (0,1)",
        _runner=lambda **_kw: torch.zeros(1, 2, 2, 3),
    )
    assert pssr_pipe.parallel is not None and pssr_pipe.parallel["devices"] == [0, 1]
    with pytest.raises(ValueError, match="at most one"):
        ppssr.load_pssr_pipeline(ckpt, devices=[0, 1], gpu_devices="auto", _runner=lambda **_kw: torch.zeros(1))

    # load_openh3_regenerate_pipeline accepts gpu_devices cleanly
    oh3_pipe = poh3.load_openh3_regenerate_pipeline(gpu_devices="2x RTX 5090 (0,1)", _runner=lambda **_kw: {})
    assert oh3_pipe._parallel_obj is not None and oh3_pipe._parallel_obj.devices == (0, 1)

    # load_minimax_h3_pipeline Step 2 receives parallel=resolved_par, devices=None, gpu_devices=None
    h3_xfm_calls: list[dict[str, Any]] = []
    h3_vae_calls: list[dict[str, Any]] = []
    h3_te_calls: list[int] = []

    class _FakePipe:
        @classmethod
        def from_pretrained(cls, model_id: Any, **kw: Any) -> Any:
            return SimpleNamespace(model_id=model_id, **kw)

    monkeypatch.setattr(
        h3_mod.QuantFuncMiniMaxH3Transformer3DModel,
        "from_pretrained",
        classmethod(lambda _c, _p, **kw: (h3_xfm_calls.append(dict(kw)), SimpleNamespace(config=SimpleNamespace(), dtype=torch.float32))[1]),
    )
    monkeypatch.setattr(
        h3_vae_mod.QuantFuncMiniMaxH3VideoVAE,
        "from_pretrained",
        classmethod(lambda _c, _p, **kw: (h3_vae_calls.append(dict(kw)), SimpleNamespace())[1]),
    )
    monkeypatch.setattr(
        minimax_h3,
        "_load_h3_fast_clip_adapter",
        lambda _p, **kw: (h3_te_calls.append(kw["device_id"]), SimpleNamespace())[1],
    )
    minimax_h3.load_minimax_h3_pipeline(
        "dummy/h3",
        vae_path=str(ckpt),
        text_encoder_path=str(ckpt),
        gpu_devices="2x RTX 5090 (0,1)",
        pipeline_cls=_FakePipe,
        attach_hooks=False,
        scheduler=None,
    )
    assert isinstance(h3_xfm_calls[-1]["parallel"], ParallelConfig)
    assert h3_xfm_calls[-1]["parallel"].devices == (0, 1)
    assert h3_xfm_calls[-1]["devices"] is None and h3_xfm_calls[-1]["gpu_devices"] is None
    assert h3_vae_calls[-1]["parallel"].devices == (0, 1)
    assert h3_vae_calls[-1]["devices"] is None and h3_vae_calls[-1]["gpu_devices"] is None
    assert h3_te_calls[-1] == 0

    # H3 text_encoder_path with devices="1,2" resolves primary device 1
    _patch_inventory(monkeypatch, [gc.GpuInfo(i, "RTX 5090", 120, 32 * _GIB) for i in range(3)])
    h3_te_calls.clear()
    minimax_h3.load_minimax_h3_pipeline(
        "dummy/h3",
        text_encoder_path=str(ckpt),
        devices="1,2",
        pipeline_cls=_FakePipe,
        attach_hooks=False,
        scheduler=None,
    )
    assert h3_te_calls[-1] == 1

    # Also verify H3-Image, Qwen-Image, Wan, and LTX-2.5 with gpu_devices (zero conflict)
    _patch_inventory(monkeypatch, two_5090)
    monkeypatch.setattr(
        h3i_mod.QuantFuncMiniMaxH3ImageTransformer2DModel,
        "from_pretrained",
        classmethod(lambda _c, _p, **kw: SimpleNamespace(config=SimpleNamespace(), dtype=torch.float32, kw=kw)),
    )
    monkeypatch.setattr(
        minimax_h3_image,
        "_load_h3_fast_clip_adapter",
        lambda _p, **_kw: SimpleNamespace(),
    )
    monkeypatch.setattr(
        minimax_h3_image,
        "_resolve_h3_image_tokenizer",
        lambda *_a, **_kw: SimpleNamespace(),
    )
    h3i_pipe = minimax_h3_image.load_minimax_h3_image_pipeline(
        "dummy/h3i",
        vae_path=str(ckpt),
        text_encoder_path=str(ckpt),
        gpu_devices="2x RTX 5090 (0,1)",
        pipeline_cls=_FakePipe,
        attach_hooks=False,
        scheduler="keep",
    )
    assert h3i_pipe.transformer.kw["parallel"].devices == (0, 1) and h3i_pipe.transformer.kw["devices"] is None

    seen_vae_par: list[Any] = []
    monkeypatch.setattr(
        vae_mod,
        "load_vae",
        lambda _p, **kw: (seen_vae_par.append(kw.get("parallel")), SimpleNamespace())[1],
    )
    from quantfunc.models.ltx25 import QuantFuncLTX25Transformer3DModel
    from quantfunc.models.qwen_image import QuantFuncQwenImageTransformer2DModel
    from quantfunc.models.wan import QuantFuncWanTransformer3DModel

    for mcls, loader in (
        (QuantFuncLTX25Transformer3DModel, ltx25.load_ltx25_pipeline),
        (QuantFuncQwenImageTransformer2DModel, qwen_image.load_qwen_image_pipeline),
        (QuantFuncWanTransformer3DModel, wan.load_wan_pipeline),
    ):
        seen_xfm_kw: list[dict[str, Any]] = []
        monkeypatch.setattr(
            mcls,
            "from_pretrained",
            classmethod(lambda _c, _p, _sink=seen_xfm_kw, **kw: (_sink.append(dict(kw)), SimpleNamespace(config=SimpleNamespace(), dtype=torch.float32, kw=kw))[1]),
        )
        seen_vae_par.clear()
        loader("dummy", vae_path=str(ckpt), gpu_devices="2x RTX 5090 (0,1)", pipeline_cls=_FakePipe, attach_hooks=False, scheduler="keep")
        assert isinstance(seen_vae_par[-1], ParallelConfig) and seen_vae_par[-1].devices == (0, 1)
        assert seen_xfm_kw[-1]["parallel"].devices == (0, 1)
        assert seen_xfm_kw[-1]["devices"] is None

    # All 8 single-component DiT pipelines enforce upfront mutual-exclusion & malformed gpu_devices even with transformer=obj
    for loader in (
        fibo2.load_fibo2_pipeline,
        flux2.load_flux2_pipeline,
        flux3.load_flux3_pipeline,
        ideogram46.load_ideogram46_pipeline,
        krea2.load_krea2_pipeline,
        moss_image.load_moss_image_pipeline,
        qwenimage21.load_qwenimage21_pipeline,
        zimage.load_zimage_pipeline,
    ):
        with pytest.raises(ValueError, match="at most one"):
            loader(
                "dummy",
                transformer=SimpleNamespace(),
                devices=[0],
                gpu_devices="auto",
                pipeline_cls=_FakePipe,
                attach_hooks=False,
                scheduler="keep",
            )
        with pytest.raises(ValueError):
            loader(
                "dummy",
                transformer=SimpleNamespace(),
                gpu_devices="bogus",
                pipeline_cls=_FakePipe,
                attach_hooks=False,
                scheduler="keep",
            )


# ── U19 & M13: VSR models par is None guard + all 3 VSR pipelines ──


def test_sdk_vsr_models_par_none_guard_and_3_pipelines_gpu_devices(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    one_5060 = [gc.GpuInfo(0, "RTX 5060 Ti", 120, 16 * _GIB)]
    _patch_inventory(monkeypatch, one_5060)

    # par is None guard: zero AttributeError on "auto" and single-GPU "auto_homogeneous"
    assert mvsr.normalize_vsr_parallel_config({"devices": "auto"}) is None
    assert mvsr.normalize_vsr_parallel_config({"devices": "auto", "strategy": "auto"}) is None
    assert mvsr.normalize_vsr_parallel_config({"devices": "auto_homogeneous"}) is None
    assert mvsr.normalize_vsr_parallel_config({"devices": "auto_homogeneous", "strategy": "auto"}) is None

    # Invalid strategy MUST fail closed even when devices is "auto" / "auto_homogeneous"
    with pytest.raises(ValueError, match="Unsupported VSR parallel strategy"):
        mvsr.normalize_vsr_parallel_config({"devices": "auto", "strategy": "stage_split"})
    with pytest.raises(ValueError, match="Unsupported VSR parallel strategy"):
        mvsr.normalize_vsr_parallel_config({"devices": "auto_homogeneous", "strategy": "cfg_parallel"})
    with pytest.raises(ValueError, match="VSR_PAR_ULYSSES_UNSUP"):
        mvsr.normalize_vsr_parallel_config({"devices": "auto", "strategy": "ulysses_sp"})

    # Empty list & ParallelConfig(devices=()) still fail closed; ulysses_sp still rejected
    with pytest.raises(ValueError):
        mvsr.normalize_vsr_parallel_config({"devices": []})
    with pytest.raises(ValueError):
        mvsr.normalize_vsr_parallel_config(ParallelConfig(devices=()))
    with pytest.raises(ValueError, match="VSR_PAR_ULYSSES_UNSUP"):
        mvsr.normalize_vsr_parallel_config({"devices": "0,1", "strategy": "ulysses_sp"})

    # All 3 VSR pipelines accept devices & kw-only gpu_devices with strict mutual exclusion
    two_5090 = [gc.GpuInfo(0, "RTX 5090", 120, 32 * _GIB), gc.GpuInfo(1, "RTX 5090", 120, 32 * _GIB)]
    _patch_inventory(monkeypatch, two_5090)
    dit = _write_empty_st(tmp_path / "vsr_dit.safetensors")
    vae = _write_empty_st(tmp_path / "vsr_vae.safetensors")
    runner = lambda **_kw: torch.zeros(1, 4, 4, 3)

    for pipe_cls in (pvsr.QuantFuncSeedVR2Pipeline, pvsr.QuantFuncRelayVSRPipeline, pvsr.QuantFuncFlashVSRPipeline):
        p_combo = pipe_cls.from_pretrained(dit, vae, gpu_devices="2x RTX 5090 (0,1)", runner=runner)
        assert p_combo.transformer.parallel_config is not None
        assert p_combo.transformer.parallel_config["devices"] == [0, 1]

        p_csv = pipe_cls.from_pretrained(dit, vae, devices="0,1", runner=runner)
        assert p_csv.transformer.parallel_config is not None
        assert p_csv.transformer.parallel_config["devices"] == [0, 1]

        p_single = pipe_cls.from_pretrained(dit, vae, devices=1, runner=runner)
        assert p_single.transformer.parallel_config is None
        assert p_single.transformer._primary_device == 1

        p_auto = pipe_cls.from_pretrained(dit, vae, gpu_devices="auto", runner=runner)
        assert p_auto.transformer.parallel_config is None

        # SimpleNamespace backward-compat on parallel_config when devices/gpu_devices are omitted
        p_ns = pipe_cls.from_pretrained(
            dit,
            vae,
            parallel_config=SimpleNamespace(devices=[0, 1], strategy="auto", vae_strategy="auto"),
            runner=runner,
        )
        assert p_ns.transformer.parallel_config is not None and p_ns.transformer.parallel_config["devices"] == [0, 1]

        # Mutual exclusion
        with pytest.raises(ValueError, match="at most one"):
            pipe_cls.from_pretrained(dit, vae, parallel_config={"devices": [0, 1]}, gpu_devices="auto", runner=runner)
        with pytest.raises(ValueError, match="at most one"):
            pipe_cls.from_pretrained(dit, vae, devices="0,1", gpu_devices="0,1", runner=runner)
        with pytest.raises(ValueError, match="at most one"):
            pipe_cls.from_pretrained(
                dit,
                vae,
                parallel_config=SimpleNamespace(devices=[0, 1], strategy="auto"),
                gpu_devices="auto",
                runner=runner,
            )


def test_symmetric_inventory_validation_and_l2_vae_upscaler_wrappers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Symmetric heterog/OOB checks on devices/parallel/minimax_h3 + direct VAE/H3VAE/load_vae/Upscaler checks."""
    from quantfunc.models import minimax_h3_vae as h3_vae_mod
    from quantfunc.models import vae as vae_mod
    from quantfunc.models.upscalers import h3_latent_upscaler as ups_mod
    from quantfunc.pipelines import minimax_h3

    heterog = [
        gc.GpuInfo(0, "NVIDIA GeForce RTX 4090", 89, 24 * _GIB),
        gc.GpuInfo(1, "NVIDIA GeForce RTX 3060", 86, 12 * _GIB),
    ]
    _patch_inventory(monkeypatch, heterog)

    # Symmetric heterogeneous & OOB rejection across devices=, parallel={"devices": ...}, and minimax_h3
    with pytest.raises(ValueError, match="PAR_HETEROG_SM"):
        normalize_parallel_config(devices=[0, 1])
    with pytest.raises(ValueError, match="PAR_HETEROG_SM"):
        normalize_parallel_config(parallel={"devices": [0, 1]})
    with pytest.raises(ValueError, match="unavailable"):
        normalize_parallel_config(devices=5)
    with pytest.raises(ValueError, match="unavailable"):
        normalize_parallel_config(parallel={"devices": "1,2"})
    with pytest.raises(ValueError, match="unavailable"):
        minimax_h3.load_minimax_h3_pipeline(
            "dummy/h3",
            parallel={"devices": "1,2"},
            text_encoder_path=str(tmp_path / "te.safetensors"),
            attach_hooks=False,
            scheduler=None,
        )
    with pytest.raises(ValueError, match="unavailable"):
        minimax_h3._resolve_h3_text_encoder_device_id(parallel={"devices": "1,2"})
    with pytest.raises(ValueError, match="PAR_HETEROG_SM"):
        minimax_h3._resolve_h3_text_encoder_device_id(parallel={"devices": [0, 1]})

    # Direct checks: QuantFuncVAE.from_pretrained, load_vae (incl. ltx25_audio non-leak),
    # QuantFuncMiniMaxH3VideoVAE.from_pretrained, and H3LatentUpscaler.__init__
    two_5090 = [gc.GpuInfo(0, "RTX 5090", 120, 32 * _GIB), gc.GpuInfo(1, "RTX 5090", 120, 32 * _GIB)]
    _patch_inventory(monkeypatch, two_5090)
    fake_ckpt = _write_empty_st(tmp_path / "vae.safetensors")

    ups = ups_mod.QuantFuncH3LatentUpscalerModel(str(fake_ckpt), gpu_devices="2x RTX 5090 (0,1)")
    assert ups.parallel_config is not None and ups.parallel_config.devices == (0, 1)
    with pytest.raises(ValueError, match="at most one"):
        ups_mod.QuantFuncH3LatentUpscalerModel(str(fake_ckpt), devices=[0, 1], gpu_devices="auto")

    # Mutually exclusive gpu_devices + devices fails before any file/hub I/O in VAE & H3VAE
    with pytest.raises(ValueError, match="at most one"):
        vae_mod.QuantFuncVAE.from_pretrained(str(fake_ckpt), devices=[0, 1], gpu_devices="auto")
    with pytest.raises(ValueError, match="at most one"):
        h3_vae_mod.QuantFuncMiniMaxH3VideoVAE.from_pretrained(str(fake_ckpt), devices=[0, 1], gpu_devices="auto")

    # load_vae forwards gpu_devices to h3 and standard VAE, NEVER to ltx25_audio
    h3_vae_seen: list[dict[str, Any]] = []
    std_vae_seen: list[dict[str, Any]] = []
    aud_vae_seen: list[dict[str, Any]] = []
    monkeypatch.setattr(
        h3_vae_mod.QuantFuncMiniMaxH3VideoVAE,
        "from_pretrained",
        classmethod(lambda _c, _p, **kw: (h3_vae_seen.append(dict(kw)), SimpleNamespace())[1]),
    )
    monkeypatch.setattr(
        vae_mod.QuantFuncVAE,
        "from_pretrained",
        classmethod(lambda _c, _p, **kw: (std_vae_seen.append(dict(kw)), SimpleNamespace())[1]),
    )
    monkeypatch.setattr(
        vae_mod.QuantFuncAudioVAE,
        "from_pretrained",
        classmethod(lambda _c, _p, **kw: (aud_vae_seen.append(dict(kw)), SimpleNamespace())[1]),
    )
    for fam, sink, expect_gpu_key in (
        ("h3", h3_vae_seen, True),
        ("std", std_vae_seen, True),
        ("ltx25_audio", aud_vae_seen, False),
    ):
        monkeypatch.setattr(vae_mod, "detect_fast_vae_checkpoint", lambda _p, _f=fam: SimpleNamespace(family=_f))
        vae_mod.load_vae(str(fake_ckpt), gpu_devices="2x RTX 5090 (0,1)")
        if expect_gpu_key:
            assert sink[-1]["gpu_devices"] == "2x RTX 5090 (0,1)"
        else:
            assert "gpu_devices" not in sink[-1] and "parallel" not in sink[-1] and "devices" not in sink[-1]


def test_mutation_sdk_gpu_combo_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Explicit real-source mutation probes proving M04, M07, M09, M12, and M13 fail when rules are broken."""
    from quantfunc.models import base as base_mod

    # M12: mutating load_pssr_pipeline Step 2 to forward gpu_devices alongside parallel MUST raise ValueError
    two_5090 = [gc.GpuInfo(0, "RTX 5090", 120, 32 * _GIB), gc.GpuInfo(1, "RTX 5090", 120, 32 * _GIB)]
    _patch_inventory(monkeypatch, two_5090)
    pssr_ckpt = _write_pssr_st(tmp_path / "pssr_mut.safetensors")
    pssr_xfm = mpssr.QuantFuncPSSRTransformer3DModel.from_single_file(
        pssr_ckpt, gpu_devices="2x RTX 5090 (0,1)", _auto_load_lib=False
    )
    with pytest.raises(ValueError, match="at most one"):
        ppssr.QuantFuncPSSRPipeline(
            transformer=pssr_xfm,
            parallel=pssr_xfm._parallel_obj or pssr_xfm._parallel,
            devices=None,
            gpu_devices="2x RTX 5090 (0,1)",
            _runner=lambda **_kw: torch.zeros(1),
        )

    # M13: dropping the `if par is None:` guard in models/vsr.py causes AttributeError on {"devices": "auto"}
    vsr_src = Path(mvsr.__file__).read_text(encoding="utf-8")
    assert "if par is None:\n            return None" in vsr_src
    par_none: Any = normalize_parallel_config({"devices": "auto"})
    assert par_none is None
    with pytest.raises(AttributeError):
        _ = par_none.devices

    # M04 (real source mutation): mutating base.py's `(world & (world - 1)) != 0` -> `world % 2 == 1` misses world=6
    base_src = Path(base_mod.__file__).read_text(encoding="utf-8")
    m04_target = "elif world >= 3 and (world & (world - 1)) != 0:"
    assert base_src.count(m04_target) == 1
    mut_base_src = base_src.replace(m04_target, "elif world >= 3 and (world % 2 == 1):", 1)
    mut_base_name = base_mod.__name__ + "_mut_m04"
    mut_base_mod = types.ModuleType(mut_base_name)
    monkeypatch.setitem(sys.modules, mut_base_name, mut_base_mod)
    exec(compile(mut_base_src, "<base_mut_m04>", "exec"), mut_base_mod.__dict__)
    mut_cls = mut_base_mod.__dict__["QuantFuncBaseTransformer"]
    mut_cls.model_arch = "mut_h3"
    mut_cls._supports_stage_split_odd_world = True
    mut_cls._build_extra_create_config = classmethod(lambda *_a, **_kw: {})
    eight_5090 = [gc.GpuInfo(i, "RTX 5090", 120, 32 * _GIB) for i in range(8)]
    _patch_inventory(monkeypatch, eight_5090)
    mut_created: list[dict[str, Any]] = []
    mut_base_mod.__dict__["resolve_effective_engine_version"] = lambda _lib: (0, 0, 30)
    mut_base_mod.__dict__["sync_native_auth_config"] = lambda *_a, **_kw: None
    mut_base_mod.__dict__["QFEngineHandle"] = SimpleNamespace(
        create=staticmethod(
            lambda _lib, *, config_json, **_kw: (
                mut_created.append(dict(config_json)),
                SimpleNamespace(device_id=0, config=config_json, lib=_lib, xfm=object(), is_closed=lambda: False, close=lambda: None),
            )[1]
        )
    )
    mut_ckpt = _write_mini_st(tmp_path / "m04.safetensors")
    mut_cls.from_pretrained(mut_ckpt, config={}, gpu_devices="6x RTX 5090 (0,1,2,3,4,5)", lib=SimpleNamespace(qf_version_string=lambda: b"0.0.30"))
    # Mutated rule FAILS to select stage_split on world=6!
    assert mut_created[-1]["parallel"]["strategy"] == "auto"

    # M07 (real source mutation): mutating _gpu_combos.py `.fullmatch(` -> `.match(` falsely accepts trailing '\n'
    gc_src = Path(gc.__file__).read_text(encoding="utf-8")
    assert gc_src.count("_GPU_COMBO_RE.fullmatch(raw)") == 1
    assert gc_src.count("_SDK_INDEX_CSV_RE.fullmatch(raw)") == 1
    mut_gc_src = gc_src.replace(".fullmatch(raw)", ".match(raw)")
    mut_gc_name = gc.__name__ + "_mut_m07"
    mut_gc_mod = types.ModuleType(mut_gc_name)
    monkeypatch.setitem(sys.modules, mut_gc_name, mut_gc_mod)
    exec(compile(mut_gc_src, "<gc_mut_m07>", "exec"), mut_gc_mod.__dict__)
    assert mut_gc_mod.__dict__["resolve_gpu_devices_spec"]("0,1\n") == (0, 1)
    assert mut_gc_mod.__dict__["parse_gpu_combo_syntax"]("2x RTX 5090 (0,1)\n") == (2, "RTX 5090", (0, 1))
    with pytest.raises(ValueError):
        gc.resolve_gpu_devices_spec("0,1\n")
    with pytest.raises(ValueError):
        gc.parse_gpu_combo_syntax("2x RTX 5090 (0,1)\n")

    # Vendor-only normalization & word boundary check
    assert gc.normalize_gpu_display_name("NVIDIA GeForce", sm=0) == "GPU"
    assert gc.normalize_gpu_display_name("NVIDIAFoo", sm=0) == "NVIDIAFoo"
    assert gc.normalize_gpu_display_name("nvidia\tgeforce\nrtx 3060", sm=86) == "rtx 3060"


def test_public_exports_present() -> None:
    for sym in (
        "GpuInfo",
        "GpuCombo",
        "probe_gpu_inventory",
        "list_gpu_combinations",
        "resolve_gpu_combo",
        "resolve_gpu_devices_spec",
        "normalize_parallel_config",
    ):
        assert hasattr(quantfunc, sym) and callable(getattr(quantfunc, sym)) or isinstance(getattr(quantfunc, sym), type)
