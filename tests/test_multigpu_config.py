"""Pure-CPU contract, readiness, mutation, and Phase 2 integration tests for SDK ParallelConfig.

Structured into three independent layers so Phase 1 executes cleanly before Phase 2
merges ``ParallelConfig`` and multi-GPU wiring into shared SDK modules:
  1. Standalone ``ParallelConfigContract`` & CFG dispatch planning contract tests
     (automatically binds to ``quantfunc.core.config.ParallelConfig`` once Phase 2 lands).
  2. Live current-SDK readiness & non-zero primary device compatibility tests.
  3. Phase 2 live integration tests (honestly skipped until ``ParallelConfig`` is merged).
"""

from __future__ import annotations

import ast
import importlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from conftest import FakeQFLib

import quantfunc.core.config as qf_config
import quantfunc.native.handle as qf_handle
import quantfunc.native.loader as qf_loader
from quantfunc.core.config import EngineConfig, _validate_finite_range
from quantfunc.native.capi import QFXfmCreateParams

REPO_ROOT = Path(__file__).resolve().parent.parent

_HAS_PHASE2_PARALLEL: bool = hasattr(qf_config, "ParallelConfig") and "parallel" in qf_handle.CREATE_CONFIG_ALLOWLIST

_MAX_PARALLEL_WORLD: int = 8
_INT32_MAX: int = (1 << 31) - 1
_MIN_TIMEOUT_MS: int = 1000
_MAX_TIMEOUT_MS: int = 86_400_000
_DEFAULT_TIMEOUT_MS: int = 120_000
_MIN_ENGINE_VERSION_FOR_MULTIGPU: tuple[int, int, int] = (0, 0, 28)

_DIT_STRATEGIES: tuple[str, ...] = ("auto", "ulysses_sp", "stage_split", "cfg_parallel", "hybrid_cfg_sp")
_DIT_STRATEGY_ALIASES: dict[str, str] = {"pipeline_split": "stage_split"}
_VAE_STRATEGIES: tuple[str, ...] = ("auto", "vae_spatial_tile", "vae_temporal", "vae_batch", "single")
_TRANSPORTS: tuple[str, ...] = ("auto", "p2p", "host_staging", "nccl")
_WIRE_DTYPES: tuple[str, ...] = ("auto", "native", "int8_g64")
_BALANCE_MODES: tuple[str, ...] = ("auto", "static", "dynamic_ema")


# ── Standalone Phase 2 Planning Contract Model ───────────────────────────────


@dataclass(frozen=True)
class ParallelConfigContract:
    """Reference contract matching the planned ``quantfunc.core.config.ParallelConfig`` schema."""

    devices: tuple[int, ...] = ()
    strategy: str = "auto"
    vae_strategy: str = "auto"
    transport: str = "auto"
    wire_dtype: str = "auto"
    balance_mode: str = "auto"
    timeout_ms: int = _DEFAULT_TIMEOUT_MS
    prefix_guard: bool = True
    vram_weights: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        devs = _normalize_devices(self.devices)
        object.__setattr__(self, "devices", devs)

        strat = _normalize_dit_strategy(self.strategy, world_size=len(devs))
        object.__setattr__(self, "strategy", strat)

        vae_strat = _normalize_choice(self.vae_strategy, _VAE_STRATEGIES, "vae_strategy")
        object.__setattr__(self, "vae_strategy", vae_strat)

        transport = _normalize_choice(self.transport, _TRANSPORTS, "transport")
        object.__setattr__(self, "transport", transport)

        wire_dtype = _normalize_choice(self.wire_dtype, _WIRE_DTYPES, "wire_dtype")
        object.__setattr__(self, "wire_dtype", wire_dtype)

        balance_mode = _normalize_choice(self.balance_mode, _BALANCE_MODES, "balance_mode")
        object.__setattr__(self, "balance_mode", balance_mode)

        if isinstance(self.timeout_ms, bool) or not isinstance(self.timeout_ms, int):
            raise ValueError(f"timeout_ms must be an integer (not bool), got {self.timeout_ms!r}")
        if not (_MIN_TIMEOUT_MS <= self.timeout_ms <= _MAX_TIMEOUT_MS):
            raise ValueError(
                f"timeout_ms must be within [{_MIN_TIMEOUT_MS}, {_MAX_TIMEOUT_MS}], got {self.timeout_ms}"
            )

        if not isinstance(self.prefix_guard, bool):
            raise ValueError(f"prefix_guard must be bool, got {self.prefix_guard!r}")

        weights = _normalize_vram_weights(self.vram_weights, world_size=len(devs))
        object.__setattr__(self, "vram_weights", weights)

    @property
    def is_distributed(self) -> bool:
        return len(self.devices) > 1

    @property
    def primary_device(self) -> int:
        return self.devices[0] if self.devices else 0

    def to_wire_dict(self, *, role: str = "transformer") -> dict[str, Any] | None:
        if role not in ("transformer", "vae"):
            raise ValueError(f"role must be 'transformer' or 'vae', got {role!r}")
        if not self.is_distributed:
            return None
        if role == "vae":
            if self.vae_strategy == "single":
                return None
            selected_strategy = self.vae_strategy
        else:
            selected_strategy = self.strategy
        return {
            "devices": list(self.devices),
            "strategy": selected_strategy,
            "transport": self.transport,
            "wire_dtype": self.wire_dtype,
            "balance_mode": self.balance_mode,
            "timeout_ms": self.timeout_ms,
            "prefix_guard": self.prefix_guard,
            "vram_weights": list(self.vram_weights),
        }


def _normalize_devices(raw: Sequence[int] | None) -> tuple[int, ...]:
    if raw is None:
        return ()
    if isinstance(raw, str | bytes | bytearray) or not isinstance(raw, Sequence):
        raise ValueError(f"devices must be a sequence of integers, got {type(raw).__name__}")
    if len(raw) > _MAX_PARALLEL_WORLD:
        raise ValueError(f"devices length must be <= {_MAX_PARALLEL_WORLD}, got {len(raw)}")
    out: list[int] = []
    seen: set[int] = set()
    for dev in raw:
        if isinstance(dev, bool) or not isinstance(dev, int):
            raise ValueError(f"device index must be an int (not bool), got {dev!r}")
        if dev < 0 or dev > _INT32_MAX:
            raise ValueError(f"device index out of int32 range: {dev}")
        if dev in seen:
            raise ValueError(f"duplicate device index {dev}")
        seen.add(dev)
        out.append(int(dev))
    return tuple(out)


def _normalize_dit_strategy(value: Any, *, world_size: int) -> str:
    if not isinstance(value, str):
        raise ValueError(f"strategy must be a string, got {type(value).__name__}")
    norm = _DIT_STRATEGY_ALIASES.get(value.strip().lower(), value.strip().lower())
    if norm not in _DIT_STRATEGIES:
        raise ValueError(f"strategy must be one of {_DIT_STRATEGIES}, got {value!r}")
    if world_size > 1:
        if norm == "cfg_parallel" and world_size != 2:
            raise ValueError(f"cfg_parallel requires 2 devices, got {world_size}")
        if norm == "hybrid_cfg_sp" and (world_size < 4 or world_size % 2 != 0):
            raise ValueError(f"hybrid_cfg_sp requires an even number >= 4 devices, got {world_size}")
    return norm


def _normalize_choice(value: Any, allowed: tuple[str, ...], name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string, got {type(value).__name__}")
    norm = value.strip().lower()
    if norm not in allowed:
        raise ValueError(f"{name} must be one of {allowed}, got {value!r}")
    return norm


def _normalize_vram_weights(raw: Sequence[float] | None, *, world_size: int) -> tuple[float, ...]:
    if not raw:
        return ()
    if isinstance(raw, str | bytes | bytearray) or not isinstance(raw, Sequence):
        raise ValueError(f"vram_weights must be a sequence of numbers, got {type(raw).__name__}")
    out: list[float] = []
    for w in raw:
        if isinstance(w, bool) or not isinstance(w, int | float):
            raise ValueError(f"vram_weights entries must be numbers (not bool), got {w!r}")
        wf = float(w)
        if not math.isfinite(wf) or wf <= 0.0:
            raise ValueError(f"vram_weights entries must be finite and > 0, got {w!r}")
        out.append(wf)
    try:
        total = math.fsum(out)
    except OverflowError as exc:
        raise ValueError("vram_weights sum overflows IEEE-754 double") from exc
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError("vram_weights sum must be finite and > 0")
    if world_size > 0 and len(out) != world_size:
        raise ValueError(f"vram_weights length ({len(out)}) must match devices length ({world_size})")
    return tuple(out)


def _merge_create_config_contract(
    base_create_dict: Mapping[str, Any],
    parallel_cfg: ParallelConfigContract | None,
    *,
    engine_version: tuple[int, int, int],
    role: str = "transformer",
    default_device_id: int = 0,
) -> tuple[int, dict[str, Any]]:
    out = dict(base_create_dict)
    if parallel_cfg is None:
        return default_device_id, out
    primary = parallel_cfg.devices[0] if parallel_cfg.devices else default_device_id
    payload = parallel_cfg.to_wire_dict(role=role)
    if payload is not None:
        if engine_version < _MIN_ENGINE_VERSION_FOR_MULTIGPU:
            raise RuntimeError(
                f"Multi-GPU requires QuantFunc Engine >= {_MIN_ENGINE_VERSION_FOR_MULTIGPU}, "
                f"found {engine_version}"
            )
        out["parallel"] = payload
    return primary, out


def _plan_cfg_dispatch_contract(
    cond_signature: Mapping[str, Any],
    uncond_signature: Mapping[str, Any],
    *,
    parallel_cfg: ParallelConfigContract | None,
    enforce_symmetry: bool = True,
) -> dict[str, Any]:
    """Contract planner deciding symmetric batched B=2 vs serialized B=1 fallback."""
    if parallel_cfg is None or parallel_cfg.strategy not in ("cfg_parallel", "hybrid_cfg_sp"):
        return {"batch_size": 1, "calls": 2, "symmetric": False}
    if not parallel_cfg.is_distributed:
        return {"batch_size": 1, "calls": 2, "symmetric": False}
    is_symmetric = dict(cond_signature) == dict(uncond_signature)
    if enforce_symmetry and not is_symmetric:
        return {"batch_size": 1, "calls": 2, "symmetric": False}
    return {"batch_size": 2, "calls": 1, "symmetric": is_symmetric}


def _active_parallel_config_cls() -> type[Any]:
    return getattr(qf_config, "ParallelConfig", ParallelConfigContract)


# ── Section 1: Planned ParallelConfig & CFG Dispatch Contract Tests ──────────


def test_parallel_config_single_gpu_and_omission_contract() -> None:
    cls = _active_parallel_config_cls()

    for devs in ((), (0,), (1,)):
        cfg = cls(devices=devs)
        assert cfg.is_distributed is False
        assert cfg.primary_device == (devs[0] if devs else 0)
        assert cfg.to_wire_dict(role="transformer") is None
        assert cfg.to_wire_dict(role="vae") is None

        prim, create_dict = _merge_create_config_contract(
            EngineConfig(device_id=prim_dev if devs else 0).to_create_dict() if (prim_dev := (devs[0] if devs else 0)) >= 0 else {},
            ParallelConfigContract(devices=devs),
            engine_version=(0, 0, 27),
        )
        assert prim == (devs[0] if devs else 0)
        assert "parallel" not in create_dict


def test_parallel_config_all_fields_alias_and_dual_role_contract() -> None:
    cls = _active_parallel_config_cls()

    cfg = cls(
        devices=(0, 1),
        strategy="pipeline_split",
        vae_strategy="vae_spatial_tile",
        transport="host_staging",
        wire_dtype="int8_g64",
        balance_mode="dynamic_ema",
        timeout_ms=60_000,
        prefix_guard=False,
        vram_weights=(1.0, 2.0),
    )
    assert cfg.is_distributed is True
    assert cfg.primary_device == 0
    assert cfg.strategy == "stage_split"

    xfm_wire = cfg.to_wire_dict(role="transformer")
    assert xfm_wire == {
        "devices": [0, 1],
        "strategy": "stage_split",
        "transport": "host_staging",
        "wire_dtype": "int8_g64",
        "balance_mode": "dynamic_ema",
        "timeout_ms": 60_000,
        "prefix_guard": False,
        "vram_weights": [1.0, 2.0],
    }
    assert "vae_strategy" not in xfm_wire

    vae_wire = cfg.to_wire_dict(role="vae")
    assert vae_wire == {
        **xfm_wire,
        "strategy": "vae_spatial_tile",
    }

    cfg_vae_single = cls(devices=(0, 1), strategy="ulysses_sp", vae_strategy="single")
    assert cfg_vae_single.to_wire_dict(role="transformer")["strategy"] == "ulysses_sp"
    assert cfg_vae_single.to_wire_dict(role="vae") is None


def test_parallel_config_validation_boundaries_and_mutations() -> None:
    cls = _active_parallel_config_cls()

    # Exact timeout boundaries
    assert cls(devices=(0, 1), timeout_ms=1000).timeout_ms == 1000
    assert cls(devices=(0, 1), timeout_ms=86_400_000).timeout_ms == 86_400_000

    # Double summation keeps [3e38, 3e38] finite while rejecting [1e308, 1e308]
    cfg_3e38 = cls(devices=(0, 1), vram_weights=(3e38, 3e38))
    assert cfg_3e38.vram_weights == (3e38, 3e38)

    invalid_kwargs_cases: list[dict[str, Any]] = [
        {"devices": (0, 0)},
        {"devices": (-1, 0)},
        {"devices": (True, False)},
        {"devices": tuple(range(9))},
        {"devices": (0, 1 << 31)},
        {"devices": (0, 1), "strategy": "vae_batch"},
        {"devices": (0, 1), "strategy": "hybrid_cfg_sp"},
        {"devices": (0, 1, 2), "strategy": "cfg_parallel"},
        {"devices": (0, 1, 2, 3, 4), "strategy": "hybrid_cfg_sp"},
        {"devices": (0, 1), "vae_strategy": "ulysses_sp"},
        {"devices": (0, 1), "transport": "rdma"},
        {"devices": (0, 1), "wire_dtype": "fp8"},
        {"devices": (0, 1), "balance_mode": "adaptive"},
        {"devices": (0, 1), "timeout_ms": 999},
        {"devices": (0, 1), "timeout_ms": 86_400_001},
        {"devices": (0, 1), "timeout_ms": True},
        {"devices": (0, 1), "prefix_guard": 1},
        {"devices": (0, 1), "vram_weights": (0.0, 1.0)},
        {"devices": (0, 1), "vram_weights": (-1.0, 1.0)},
        {"devices": (0, 1), "vram_weights": (math.nan, 1.0)},
        {"devices": (0, 1), "vram_weights": (math.inf, 1.0)},
        {"devices": (0, 1), "vram_weights": (True, 1.0)},
        {"devices": (0, 1), "vram_weights": (1e308, 1e308)},
        {"devices": (0, 1), "vram_weights": (1.0, 2.0, 3.0)},
    ]
    for bad in invalid_kwargs_cases:
        with pytest.raises(ValueError):
            cls(**bad)


def test_parallel_create_merge_version_gate_and_nonzero_primary_contract() -> None:
    cfg_12 = ParallelConfigContract(devices=(1, 2), strategy="ulysses_sp")
    base = EngineConfig(model_arch="auto", device_id=1).to_create_dict()

    # Old engine 0.0.27 must fail closed (never silently fall back to single-GPU)
    with pytest.raises(RuntimeError, match="0, 0, 28"):
        _merge_create_config_contract(base, cfg_12, engine_version=(0, 0, 27), default_device_id=0)

    prim, merged = _merge_create_config_contract(
        base,
        cfg_12,
        engine_version=(0, 0, 28),
        default_device_id=0,
    )
    assert prim == 1
    assert merged["parallel"]["devices"] == [1, 2]
    assert merged["parallel"]["strategy"] == "ulysses_sp"
    assert "parallel" not in base  # caller dict unchanged


def test_cfg_parallel_symmetric_and_asymmetric_fallback_contract_with_mutation() -> None:
    cfg = ParallelConfigContract(devices=(0, 1), strategy="cfg_parallel")
    cond_sig = {"text_len": 77, "audio_ref_active": True, "ref_count": 2}
    uncond_same = {"text_len": 77, "audio_ref_active": True, "ref_count": 2}
    uncond_diff_text = {"text_len": 16, "audio_ref_active": True, "ref_count": 2}
    uncond_no_audio = {"text_len": 77, "audio_ref_active": False, "ref_count": 2}

    sym_plan = _plan_cfg_dispatch_contract(cond_sig, uncond_same, parallel_cfg=cfg)
    assert sym_plan == {"batch_size": 2, "calls": 1, "symmetric": True}

    for asym in (uncond_diff_text, uncond_no_audio):
        fallback_plan = _plan_cfg_dispatch_contract(cond_sig, asym, parallel_cfg=cfg)
        assert fallback_plan == {"batch_size": 1, "calls": 2, "symmetric": False}

    # Mutation arm: disabling symmetry guard wrongly batches asymmetric CFG into B=2
    mutated = _plan_cfg_dispatch_contract(
        cond_sig,
        uncond_no_audio,
        parallel_cfg=cfg,
        enforce_symmetry=False,
    )
    assert mutated["batch_size"] == 2 and mutated["symmetric"] is False


# ── Section 2: Current SDK Readiness & Compatibility Tests ───────────────────


def test_live_sdk_readiness_version_parsing_finite_range_and_nonzero_device_handle(
    fake_qf_lib: FakeQFLib,
) -> None:
    # Existing version parsing cleanly orders 0.0.27 < 0.0.28
    assert qf_loader.parse_engine_version_string("0.0.27") == (0, 0, 27)
    assert qf_loader.parse_engine_version_string("0.0.28") == (0, 0, 28)
    assert qf_loader.parse_engine_version_string("0.0.27") < _MIN_ENGINE_VERSION_FOR_MULTIGPU
    assert qf_loader.parse_engine_version_string("0.0.28") >= _MIN_ENGINE_VERSION_FOR_MULTIGPU
    assert qf_loader.resolve_effective_engine_version(fake_qf_lib) is not None

    # Shared L1 finite-range validator rejects bool / nan / inf / out-of-bounds
    assert _validate_finite_range(1.5, "weight", 0.0, 10.0, strict_lo=True) == 1.5
    for bad_val in (True, False, 0.0, -1.0, math.nan, math.inf):
        with pytest.raises(ValueError):
            _validate_finite_range(bad_val, "weight", 0.0, 10.0, strict_lo=True)

    # EngineConfig preserves device_id=1 and strict CREATE_CONFIG_ALLOWLIST filtering
    ec = EngineConfig(model_arch="auto", device_id=1)
    assert ec.device_id == 1
    assert set(ec.to_create_dict()).issubset(qf_handle.CREATE_CONFIG_ALLOWLIST)

    # FakeQFLib supports non-zero device_id=1 create/destroy lifecycle
    params = QFXfmCreateParams(
        struct_size=0,
        weights_path=b"/virtual/model.safetensors",
        device_id=1,
        config_json=b"{}",
    )
    assert params.device_id == 1
    assert fake_qf_lib is not None

    # Model-agnostic config module holds zero model-family names
    cfg_src = (REPO_ROOT / "quantfunc" / "core" / "config.py").read_text(encoding="utf-8")
    tree = ast.parse(cfg_src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            low = node.value.lower()
            for model_tok in ("minimax", "ltx25", "wan22", "krea2"):
                assert model_tok not in low


# ── Section 3: Phase 2 Live Integration Gate (Skipped Until Merge) ───────────


@pytest.mark.skipif(
    not _HAS_PHASE2_PARALLEL,
    reason="Phase 2 ParallelConfig and CREATE_CONFIG_ALLOWLIST update not yet merged",
)
def test_phase2_live_parallel_config_and_allowlist_integration() -> None:
    parallel_cls = qf_config.ParallelConfig  # type: ignore[attr-defined]
    assert "parallel" in qf_handle.CREATE_CONFIG_ALLOWLIST
    assert qf_handle.MIN_ENGINE_VERSION_FOR_MULTIGPU == (0, 0, 28)  # type: ignore[attr-defined]

    p_cfg = parallel_cls(devices=(1, 2), strategy="ulysses_sp")
    eng_cfg = EngineConfig(model_arch="auto", device_id=1, parallel=p_cfg)
    wire = eng_cfg.to_create_dict()
    assert wire["parallel"]["devices"] == [1, 2]
    assert wire["parallel"]["strategy"] == "ulysses_sp"


def test_phase2_multigpu_model_lifecycle_rank_pin_and_cfg_parallel(
    tmp_path: Path, fake_qf_lib: FakeQFLib, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify (0,0,28) multi-GPU gate, devices=[1,2] routing, create_rank_pinned_view isolation, and B=2 vs B=1 CfgParallel."""
    import json
    import struct

    import torch

    from quantfunc.core.config import ParallelConfig
    from quantfunc.models.ltx25 import QuantFuncLTX25Transformer3DModel
    from quantfunc.models.minimax_h3 import QuantFuncMiniMaxH3Transformer3DModel
    from quantfunc.native.errors import UnsupportedError

    # 1. Negative ParallelConfig validation guards
    with pytest.raises(ValueError, match="duplicate"):
        ParallelConfig(devices=(0, 0))
    with pytest.raises(ValueError, match="int"):
        ParallelConfig(devices=(True,))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cfg_parallel requires 2"):
        ParallelConfig(devices=(0, 1, 2), strategy="cfg_parallel")
    with pytest.raises(ValueError, match="hybrid_cfg_sp"):
        ParallelConfig(devices=(0, 1), strategy="hybrid_cfg_sp")

    # Tiny dummy safetensors file
    ckpt_path = tmp_path / "h3-tiny.safetensors"
    hdr = json.dumps({"t.weight": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]}}).encode("utf-8")
    ckpt_path.write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\x00" * 16)

    # 2. Fail-closed (0, 0, 28) gate for multi-GPU
    old_lib = FakeQFLib(engine_version=(0, 0, 27))
    with pytest.raises(UnsupportedError, match="0.0.28"):
        QuantFuncMiniMaxH3Transformer3DModel.from_pretrained(
            ckpt_path, lib=old_lib, torch_dtype=torch.float32, devices=(0, 1)
        )

    # 3. Successful load with devices=[1, 2] routes primary device_id=1 and serializes parallel wire payload
    xfm = QuantFuncMiniMaxH3Transformer3DModel.from_pretrained(
        ckpt_path,
        lib=fake_qf_lib,
        torch_dtype=torch.float32,
        parallel={"devices": [1, 2], "strategy": "cfg_parallel"},
    )
    try:
        assert xfm._device_id == 1
        assert xfm.parallel_config is not None
        assert xfm.parallel_config.devices == (1, 2)
        assert xfm.supports_cfg_parallel() is True
        assert fake_qf_lib.created_configs[-1]["device_id"] == 1
        assert fake_qf_lib.created_configs[-1]["config"]["parallel"]["devices"] == [1, 2]

        # Packed/per-branch B=2 max_context_dims_for always keeps first dim == 1
        b2_dims = xfm._max_context_dims_for(torch.zeros((2, 16, 64), dtype=torch.float32))
        assert b2_dims == (1, qf_config.DEFAULT_MAX_CONTEXT_SEQ, 64)

        # Rank-pinned view isolates _handle, session tracker, device anchor, and _av_cond_branches
        view0 = xfm.create_rank_pinned_view(0)
        view1 = xfm.create_rank_pinned_view(1)
        assert view0 is not xfm and view1 is not xfm
        assert view1._parallel_rank_pin == 1
        assert view1._cuda_target_device == torch.device("cuda", 2)
        assert view0._session_tracker is not view1._session_tracker
        view0._av_cond_branches = ["b0"]
        assert xfm._av_cond_branches is None and view1._av_cond_branches is None
        view0.close()
        view1.close()
        assert xfm._handle is not None and xfm._handle.xfm is not None
    finally:
        xfm.close()

    # CR #10: BF16 parent preserves view.dtype == bfloat16, _qf_device_anchor is nn.Parameter, and safe on 1-GPU hosts
    xfm_bf16 = QuantFuncMiniMaxH3Transformer3DModel.from_pretrained(
        ckpt_path,
        lib=fake_qf_lib,
        torch_dtype=torch.bfloat16,
        parallel={"devices": [0, 1], "strategy": "cfg_parallel"},
    )
    try:
        bf_view0 = xfm_bf16.create_rank_pinned_view(0)
        bf_view1 = xfm_bf16.create_rank_pinned_view(1)
        assert bf_view0.dtype == torch.bfloat16
        assert bf_view1.dtype == torch.bfloat16
        assert isinstance(bf_view0._qf_device_anchor, torch.nn.Parameter)
        assert isinstance(bf_view1._qf_device_anchor, torch.nn.Parameter)
        assert bf_view1._cuda_target_device == torch.device("cuda", 1)
        bf_view0.close()
        bf_view1.close()
    finally:
        xfm_bf16.close()

    # 4. LTX-2.5 symmetric B=2 CfgParallel vs asymmetric B=1 fallback
    ltx_xfm = QuantFuncLTX25Transformer3DModel.from_pretrained(
        ckpt_path,
        lib=fake_qf_lib,
        torch_dtype=torch.float32,
        parallel=ParallelConfig(devices=(0, 1), strategy="cfg_parallel"),
    )
    try:
        assert ltx_xfm.supports_cfg_parallel() is True
        ctx_pos = torch.ones((1, 8, 32), dtype=torch.float32)
        ctx_neg = torch.zeros((1, 8, 32), dtype=torch.float32)
        assert ltx_xfm._max_context_dims_for(torch.cat([ctx_pos, ctx_neg], dim=0)) == (
            1,
            qf_config.DEFAULT_MAX_CONTEXT_SEQ,
            32,
        )
        assert ltx_xfm._max_context_dims_for(ctx_pos) == (1, qf_config.DEFAULT_MAX_CONTEXT_SEQ, 32)
    finally:
        ltx_xfm.close()


def _write_mini_st(
    path: Path,
    tensors: dict[str, tuple[str, list[int]]],
    *,
    u8_bytes: int = 0,
    nonzero_f32: bool = False,
) -> Path:
    import json
    import struct

    header: dict[str, Any] = {}
    blobs = bytearray()
    offset = 0
    for name, (dtype, shape) in tensors.items():
        if nonzero_f32 and dtype == "F32":
            raw = struct.pack("<2f", 1.0, 2.0)
            nbytes = len(raw)
            blobs.extend(raw)
        elif dtype == "U8" and u8_bytes > 0:
            nbytes = u8_bytes
            blobs.extend(b"\x00" * nbytes)
        else:
            nbytes = 0
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    raw_hdr = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(raw_hdr)) + raw_hdr + bytes(blobs))
    return path


def _make_all_image_test_ckpts(tmp_path: Path) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    paths["wan"] = _write_mini_st(
        tmp_path / "s_wan.safetensors",
        {
            "patch_embedding.weight": ("F32", [3072, 48, 1, 2, 2]),
            "head.modulation": ("BF16", [1, 2, 3072]),
            "head.head.weight": ("BF16", [192, 3072]),
            "blocks.0.self_attn.q.weight": ("I8", [3072, 3072]),
            "blocks.0.ffn.0.weight": ("I8", [14336, 3072]),
        },
    )
    paths["qwen_image"] = _write_mini_st(
        tmp_path / "s_qwen_image.safetensors",
        {
            "img_in.weight": ("BF16", [3072, 64]),
            "txt_norm.weight": ("BF16", [3584]),
            "txt_in.weight": ("BF16", [3072, 3584]),
            "transformer_blocks.0.img_mod.1.weight": ("I8", [18432, 3072]),
            "transformer_blocks.0.attn.to_q.weight": ("I8", [3072, 3072]),
            "norm_out.linear.weight": ("BF16", [6144, 3072]),
            "proj_out.weight": ("BF16", [64, 3072]),
        },
    )
    paths["flux2"] = _write_mini_st(
        tmp_path / "s_flux2.safetensors",
        {
            "img_in.weight": ("BF16", [3072, 128]),
            "txt_in.weight": ("BF16", [3072, 7680]),
            "time_in.in_layer.weight": ("BF16", [3072, 256]),
            "double_stream_modulation_img.lin.weight": ("BF16", [18432, 3072]),
            "double_stream_modulation_txt.lin.weight": ("BF16", [18432, 3072]),
            "single_stream_modulation.lin.weight": ("BF16", [9216, 3072]),
            "double_blocks.0.img_attn.qkv.weight": ("I8", [9216, 3072]),
            "single_blocks.0.linear1.weight": ("I8", [27648, 3072]),
        },
    )
    paths["flux3"] = _write_mini_st(
        tmp_path / "s_flux3.safetensors",
        {
            "img_in.weight": ("BF16", [3072, 128]),
            "txt_in.weight": ("BF16", [3072, 20480]),
            "time_in.in_layer.weight": ("BF16", [3072, 256]),
            "content_mode_blocks.image.0.mlp.w1.weight": ("I8", [9216, 3072]),
            "content_mode_blocks.image_cond.0.mlp.w1.weight": ("I8", [9216, 3072]),
            "txt_mode_blocks.0.mlp.w1.weight": ("I8", [9216, 3072]),
            "single_stream_modulations.txt.lin.weight": ("BF16", [9216, 3072]),
            "single_blocks.0.mlp.w1.weight": ("I8", [9216, 3072]),
            "content_mode_blocks.image.0.attn.q_proj.weight": ("I8", [3072, 3072]),
            "content_mode_blocks.image.0.attn.k_proj.weight": ("I8", [3072, 3072]),
            "content_mode_blocks.image.0.attn.v_proj.weight": ("I8", [3072, 3072]),
            "single_blocks.0.attn.q_proj.weight": ("I8", [3072, 3072]),
        },
    )
    paths["zimage"] = _write_mini_st(
        tmp_path / "s_zimage.safetensors",
        {
            "cap_pad_token": ("F32", [1, 3840]),
            "x_pad_token": ("F32", [1, 3840]),
            "cap_embedder.1.weight": ("F32", [3840, 2560]),
            "t_embedder.mlp.0.weight": ("F32", [1024, 256]),
            "noise_refiner.0.attention.qkv.weight": ("I8", [11520, 3840]),
            "context_refiner.0.attention.qkv.weight": ("I8", [11520, 3840]),
            "layers.0.attention.qkv.weight": ("I8", [11520, 3840]),
        },
    )
    fibo_t: dict[str, tuple[str, list[int]]] = {
        "perceiver.latent_queries": ("BF16", [512, 3584]),
        "x_embedder.weight": ("BF16", [3584, 128]),
        "t_embedder.mlp.0.weight": ("BF16", [1024, 256]),
        "layers.0.attention.qkv.weight": ("I8", [10752, 3584]),
        "layers.0.feed_forward.w13.weight": ("I8", [19456, 3584]),
        "layers.0.feed_forward.w2.weight": ("I8", [3584, 9728]),
        "final_layer.linear.weight": ("BF16", [128, 3584]),
    }
    for idx in range(40):
        fibo_t[f"layers.{idx}.attention.comfy_attention.config"] = ("U8", [32])
    paths["fibo2"] = _write_mini_st(tmp_path / "s_fibo2.safetensors", fibo_t, u8_bytes=32)
    paths["ideogram46"] = _write_mini_st(
        tmp_path / "s_ideogram46.safetensors",
        {
            "ref_latent_proj.weight": ("BF16", [4608, 512]),
            "reference_latent_indicator.weight": ("BF16", [2, 4608]),
            "embed_image_indicator.weight": ("BF16", [2, 4608]),
            "input_proj.weight": ("BF16", [4608, 128]),
        },
    )
    paths["moss_image"] = _write_mini_st(
        tmp_path / "s_moss_image.safetensors",
        {
            "video_embedder.weight": ("F32", [16, 128]),
            "final_linear_video.weight": ("F32", [128, 16]),
            "text_embedder.linear_1.weight": ("F32", [8, 4096]),
            "shared_block_modulation.weight": ("F32", [8, 8]),
            "video_head_modulation.weight": ("F32", [8, 8]),
        },
    )
    paths["qwenimage21"] = _write_mini_st(
        tmp_path / "s_qwenimage21.safetensors",
        {"transformer_blocks.0.attn.to_q.weight": ("F32", [1, 2])},
        nonzero_f32=True,
    )
    paths["krea2"] = _write_mini_st(
        tmp_path / "s_krea2.safetensors",
        {"transformer_blocks.0.attn.to_q.weight": ("F32", [1, 2])},
        nonzero_f32=True,
    )
    paths["minimax_h3_image"] = _write_mini_st(
        tmp_path / "s_h3_image.safetensors",
        {"final_layer.video_out.weight": ("F32", [96, 128]), "video_patch_proj.weight": ("F32", [128, 96])},
        nonzero_f32=True,
    )
    return paths


def test_sdk_base_cfg_parallel_pack_helper(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """S05 (P/N/M + TB-2): 44-key cfg_context_pairs, _max_context_dims_for[0]==1, lifecycle & FakeQFLib parity."""
    import ctypes

    import torch

    import quantfunc.models.base as base_mod
    from quantfunc.core.session import SamplingSession, StagedSchedule
    from quantfunc.models.minimax_h3 import QuantFuncMiniMaxH3Transformer3DModel
    from quantfunc.models.moss_image import QuantFuncMOSSImageTransformer2DModel
    from quantfunc.native.capi import QF_DTYPE_FP32, QFStepParams
    from quantfunc.native.errors import InvalidArgError, UnsupportedError

    assert len(qf_handle.SESSION_OPTIONS_ALLOWLIST) == 50
    assert "cfg_context_pairs" in qf_handle.SESSION_OPTIONS_ALLOWLIST

    ckpt = _write_mini_st(tmp_path / "s05_h3.safetensors", {"t.weight": ("F32", [2, 2])}, nonzero_f32=True)
    moss_ckpt = _write_mini_st(
        tmp_path / "s05_moss.safetensors",
        {
            "video_embedder.weight": ("F32", [16, 128]),
            "final_linear_video.weight": ("F32", [128, 16]),
            "text_embedder.linear_1.weight": ("F32", [8, 4096]),
            "shared_block_modulation.weight": ("F32", [8, 8]),
            "video_head_modulation.weight": ("F32", [8, 8]),
        },
    )
    lib30 = FakeQFLib(engine_version=(0, 0, 30))
    xfm_auto = QuantFuncMOSSImageTransformer2DModel.from_pretrained(
        moss_ckpt,
        lib=lib30,
        torch_dtype=torch.float32,
        parallel={"devices": [0, 1], "strategy": "auto"},
    )
    try:
        # S05-P: auto 2-GPU supports_cfg_parallel, world=4 hybrid_cfg_sp, TB-2 max_context_dims[0]==1
        assert xfm_auto.supports_cfg_parallel() is True
        assert xfm_auto._max_context_dims_for(torch.zeros((2, 64, 1024))) == (
            1,
            max(64, qf_config.DEFAULT_MAX_CONTEXT_SEQ),
            1024,
        )
        c0 = torch.ones((1, 50, 64), dtype=torch.float32)
        c1 = torch.full((1, 12, 64), 2.0, dtype=torch.float32)
        opts: dict[str, Any] = {}
        pack = xfm_auto._pack_cfg_parallel_b2(
            c0=c0,
            c1=c1,
            sig0_id=("p0", 50),
            sig1_id=("p1", 12),
            sigma=0.8,
            opts=opts,
            geometry_key=("g", 64),
            bias0=([0.0] * 50, b"b0"),
            bias1=([-1.0] * 12, b"b1"),
        )
        assert pack is not None
        packed_ctx, max_dims, _pair_sig, _sync = pack
        assert tuple(packed_ctx.shape) == (1, 62, 64)
        assert max_dims == (1, qf_config.DEFAULT_MAX_CONTEXT_SEQ, 64)
        assert len(opts["cfg_context_pairs"]) == 1
        pair = opts["cfg_context_pairs"][0]
        assert (pair["seq0"], pair["seq1"]) == (50, 12)
        assert pair["key_b0"] != pair["key_b1"]
        assert len(opts["context_attention_biases"]) == 2
        # Dim 5 #1: packed_ctx must NOT be pinned inside _session_ctx_keepalive
        assert packed_ctx.data_ptr() not in xfm_auto._session_ctx_keepalive
        assert xfm_auto._session_ctx_keepalive == {}

        # Dim 1 #8 + Dim 6 #1: cold-open Step 0 -> Step 1 (new pair B) preserves pair A + all 4 biases; Step 2 (pair A) does not reopen
        lib30.sessions.clear()
        opts_s0: dict[str, Any] = {}
        p0 = xfm_auto._pack_cfg_parallel_b2(
            c0=c0,
            c1=c1,
            sig0_id=("lc_p0", 50),
            sig1_id=("lc_p1", 12),
            sigma=0.9,
            opts=opts_s0,
            geometry_key=("lc_g", 64),
            bias0=([0.0] * 50, b"lcb0a"),
            bias1=([-1.0] * 12, b"lcb1a"),
        )
        assert p0 is not None
        packed0, mcd0, psig0, sync0 = p0
        xfm_auto._ensure_session_step(
            width=64,
            height=64,
            sigma=0.9,
            max_context_dims=mcd0,
            cond_dtype=QF_DTYPE_FP32,
            options=opts_s0,
            geometry_key=("lc_g", 64),
            ctx_identity=psig0,
            preserve_ctx_state_on_options_rotate=True,
            after_begin=sync0,
        )
        assert len(xfm_auto._active_cfg_context_pairs) == 1
        assert len(xfm_auto._active_cfg_biases) == 2

        opts_s1: dict[str, Any] = {}
        p1 = xfm_auto._pack_cfg_parallel_b2(
            c0=torch.full((1, 40, 64), 3.0),
            c1=torch.full((1, 10, 64), 4.0),
            sig0_id=("lc_p2", 40),
            sig1_id=("lc_p3", 10),
            sigma=0.7,
            opts=opts_s1,
            geometry_key=("lc_g", 64),
            bias0=([0.5] * 40, b"lcb0b"),
            bias1=([-0.5] * 10, b"lcb1b"),
        )
        assert p1 is not None
        assert len(opts_s1["cfg_context_pairs"]) == 2
        assert len(opts_s1["context_attention_biases"]) == 4
        _packed1, mcd1, psig1, sync1 = p1
        xfm_auto._ensure_session_step(
            width=64,
            height=64,
            sigma=0.7,
            max_context_dims=mcd1,
            cond_dtype=QF_DTYPE_FP32,
            options=opts_s1,
            geometry_key=("lc_g", 64),
            ctx_identity=psig1,
            preserve_ctx_state_on_options_rotate=True,
            after_begin=sync1,
        )
        sessions_after_s1 = len(lib30.sessions)
        assert len(lib30.sessions[-1]["options"]["cfg_context_pairs"]) == 2
        assert len(lib30.sessions[-1]["options"]["context_attention_biases"]) == 4

        opts_s2: dict[str, Any] = {}
        p2 = xfm_auto._pack_cfg_parallel_b2(
            c0=c0,
            c1=c1,
            sig0_id=("lc_p0", 50),
            sig1_id=("lc_p1", 12),
            sigma=0.5,
            opts=opts_s2,
            geometry_key=("lc_g", 64),
            bias0=([0.0] * 50, b"lcb0a"),
            bias1=([-1.0] * 12, b"lcb1a"),
        )
        assert p2 is not None
        _packed2, mcd2, psig2, sync2 = p2
        xfm_auto._ensure_session_step(
            width=64,
            height=64,
            sigma=0.5,
            max_context_dims=mcd2,
            cond_dtype=QF_DTYPE_FP32,
            options=opts_s2,
            geometry_key=("lc_g", 64),
            ctx_identity=psig2,
            preserve_ctx_state_on_options_rotate=True,
            after_begin=sync2,
        )
        assert len(lib30.sessions) == sessions_after_s1  # zero reopen on alternating back to pair A

        # Dim 6 #2: atomic MAX_CONTEXT_BIAS_ENTRIES overflow preserves session and caches
        saved_pairs = dict(xfm_auto._active_cfg_context_pairs)
        saved_assigner = xfm_auto._session_tracker._ctx_assigner.snapshot()
        saved_sess_obj = xfm_auto._handle.current_session
        with monkeypatch.context() as mp:
            mp.setattr(base_mod, "MAX_CONTEXT_BIAS_ENTRIES", len(xfm_auto._active_cfg_biases))
            with pytest.raises(InvalidArgError, match="context_attention_biases"):
                xfm_auto._pack_cfg_parallel_b2(
                    c0=torch.ones((1, 12, 64)),
                    c1=torch.ones((1, 8, 64)),
                    sig0_id=("ov_p0", 12),
                    sig1_id=("ov_p1", 8),
                    sigma=0.4,
                    opts={},
                    geometry_key=("lc_g", 64),
                    bias0=([1.0] * 12, b"ov_b0"),
                )
        assert xfm_auto._handle.current_session is saved_sess_obj
        assert xfm_auto._active_cfg_context_pairs == saved_pairs
        assert xfm_auto._session_tracker._ctx_assigner.snapshot() == saved_assigner

        # Dim 6 #3: 64-pair eviction reclaims orphan bias keys while preserving shared keys
        xfm_auto._end_session_if_open()
        opts_ev0: dict[str, Any] = {}
        pe0 = xfm_auto._pack_cfg_parallel_b2(
            c0=torch.ones((1, 4, 64)),
            c1=torch.ones((1, 4, 64)),
            sig0_id=("ev_a", 0),
            sig1_id=("ev_b", 0),
            sigma=0.9,
            opts=opts_ev0,
            geometry_key=("ev_g", 64),
            bias0=([0.0] * 4, b"ev0a"),
            bias1=([1.0] * 4, b"ev0b"),
        )
        assert pe0 is not None
        _, mcd_e0, psig_e0, sync_e0 = pe0
        xfm_auto._ensure_session_step(
            width=64,
            height=64,
            sigma=0.9,
            max_context_dims=mcd_e0,
            cond_dtype=QF_DTYPE_FP32,
            options=opts_ev0,
            geometry_key=("ev_g", 64),
            ctx_identity=psig_e0,
            preserve_ctx_state_on_options_rotate=True,
            after_begin=sync_e0,
        )
        first_pair_key = next(iter(xfm_auto._active_cfg_context_pairs))
        first_entry = xfm_auto._active_cfg_context_pairs[first_pair_key]
        first_bkeys = (int(first_entry["key_b0"]), int(first_entry["key_b1"]))
        # Pair 1 shares key_b0 with Pair 0 (must survive eviction); Pairs 2..64 carry no biases
        # so active bias count stays <= MAX_CONTEXT_BIAS_ENTRIES (16) while triggering 64-pair eviction.
        for idx_p in range(1, qf_handle.MAX_CFG_CONTEXT_PAIRS + 1):
            is_shared_pair = idx_p == 1
            pe = xfm_auto._pack_cfg_parallel_b2(
                c0=torch.ones((1, 4, 64)),
                c1=torch.ones((1, 4, 64)),
                sig0_id=("ev_a", 0 if is_shared_pair else idx_p),
                sig1_id=("ev_b", idx_p),
                sigma=0.9,
                opts={},
                geometry_key=("ev_g", 64),
                bias0=([0.0] * 4, b"ev0a") if is_shared_pair else None,
                bias1=None,
            )
            assert pe is not None
        assert len(xfm_auto._active_cfg_context_pairs) == qf_handle.MAX_CFG_CONTEXT_PAIRS
        assert first_pair_key not in xfm_auto._active_cfg_context_pairs
        assert first_bkeys[0] in xfm_auto._active_cfg_biases
        assert first_bkeys[1] not in xfm_auto._active_cfg_biases

        # Dim 6 #4: mid-run reopen for larger bound_seq preserves StagedSchedule _step_cursor
        xfm_auto.set_staged_schedule(
            StagedSchedule(sigmas=(0.9, 0.7, 0.5, 0.0), num_steps=3, use_cursor_indexing=True)
        )
        xfm_auto._session_tracker._step_cursor = 2
        big_seq = qf_config.DEFAULT_MAX_CONTEXT_SEQ + 16
        pe_big = xfm_auto._pack_cfg_parallel_b2(
            c0=torch.ones((1, big_seq, 64)),
            c1=torch.ones((1, 4, 64)),
            sig0_id=("big_0", big_seq),
            sig1_id=("big_1", 4),
            sigma=0.5,
            opts={},
            geometry_key=("ev_g", 64),
        )
        assert pe_big is not None
        assert xfm_auto._session_tracker._step_cursor == 2
        xfm_auto.set_staged_schedule(None)
        xfm_auto._end_session_if_open()

        # Round 2 regression (Dim 4 #1 / Dim 6 #1): _can_attempt_cfg_parallel_b2 takes sigmas sequence
        # and returns False for batch==1 or len(sigmas)<2 without IndexError.
        assert xfm_auto._can_attempt_cfg_parallel_b2(batch=1, sigmas=[0.5]) is False
        assert xfm_auto._can_attempt_cfg_parallel_b2(batch=2, sigmas=[0.5]) is False
        assert xfm_auto._can_attempt_cfg_parallel_b2(batch=2, sigmas=[0.5, 0.5]) is True
        assert xfm_auto._can_attempt_cfg_parallel_b2(batch=2, sigmas=[0.5, 0.9]) is False

        # Round 2 regression (Dim 1 #2): schedule is not None + steps_exhausted / sigma_upjump + Pair A->B->C->A
        # preserves full assigner_snap so pk_a2 == pk_a1 and never collides with pk_b or pk_c.
        xfm_auto.set_staged_schedule(
            StagedSchedule(sigmas=(0.9, 0.7, 0.5, 0.0), num_steps=3, use_cursor_indexing=True)
        )
        opts_sa: dict[str, Any] = {}
        pa1 = xfm_auto._pack_cfg_parallel_b2(
            c0=torch.ones((1, 8, 64)),
            c1=torch.ones((1, 6, 64)),
            sig0_id=("sa0", 8),
            sig1_id=("sa1", 6),
            sigma=0.5,
            opts=opts_sa,
            geometry_key=("sched_col_g", 64),
        )
        assert pa1 is not None
        _, mcd_sa, psig_sa, sync_sa = pa1
        xfm_auto._session_tracker._step_cursor = 2
        xfm_auto._ensure_session_step(
            width=64,
            height=64,
            sigma=0.5,
            max_context_dims=mcd_sa,
            cond_dtype=QF_DTYPE_FP32,
            options=opts_sa,
            geometry_key=("sched_col_g", 64),
            ctx_identity=psig_sa,
            preserve_ctx_state_on_options_rotate=True,
            after_begin=sync_sa,
        )
        pk_a1 = opts_sa["cfg_context_pairs"][0]["pair_key"]
        # Trigger steps_exhausted=True (step_index=2, 2+1 >= 3, abs(0.3-0.5)>eps) with new Pair B
        opts_sb: dict[str, Any] = {}
        pb = xfm_auto._pack_cfg_parallel_b2(
            c0=torch.ones((1, 7, 64)),
            c1=torch.ones((1, 5, 64)),
            sig0_id=("sb0", 7),
            sig1_id=("sb1", 5),
            sigma=0.3,
            opts=opts_sb,
            geometry_key=("sched_col_g", 64),
        )
        assert pb is not None
        _, mcd_sb, psig_sb, sync_sb = pb
        xfm_auto._ensure_session_step(
            width=64,
            height=64,
            sigma=0.3,
            max_context_dims=mcd_sb,
            cond_dtype=QF_DTYPE_FP32,
            options=opts_sb,
            geometry_key=("sched_col_g", 64),
            ctx_identity=psig_sb,
            preserve_ctx_state_on_options_rotate=True,
            after_begin=sync_sb,
        )
        pk_b = next(k for k in xfm_auto._active_cfg_context_pairs if k != pk_a1)
        # Trigger sigma_upjump=True (0.8 > 0.3+eps) with new Pair C
        opts_sc: dict[str, Any] = {}
        pc = xfm_auto._pack_cfg_parallel_b2(
            c0=torch.ones((1, 9, 64)),
            c1=torch.ones((1, 4, 64)),
            sig0_id=("sc0", 9),
            sig1_id=("sc1", 4),
            sigma=0.8,
            opts=opts_sc,
            geometry_key=("sched_col_g", 64),
        )
        assert pc is not None
        _, mcd_sc, psig_sc, sync_sc = pc
        xfm_auto._ensure_session_step(
            width=64,
            height=64,
            sigma=0.8,
            max_context_dims=mcd_sc,
            cond_dtype=QF_DTYPE_FP32,
            options=opts_sc,
            geometry_key=("sched_col_g", 64),
            ctx_identity=psig_sc,
            preserve_ctx_state_on_options_rotate=True,
            after_begin=sync_sc,
        )
        pk_c = next(k for k in xfm_auto._active_cfg_context_pairs if k not in {pk_a1, pk_b})
        # Return to Pair A: pk_a2 must equal pk_a1 and never collide with pk_b or pk_c
        opts_sa2: dict[str, Any] = {}
        pa2 = xfm_auto._pack_cfg_parallel_b2(
            c0=torch.ones((1, 8, 64)),
            c1=torch.ones((1, 6, 64)),
            sig0_id=("sa0", 8),
            sig1_id=("sa1", 6),
            sigma=0.2,
            opts=opts_sa2,
            geometry_key=("sched_col_g", 64),
        )
        assert pa2 is not None
        assert len(opts_sa2["cfg_context_pairs"]) == 3
        snap_after = xfm_auto._session_tracker._ctx_assigner.snapshot()
        pk_a2 = snap_after[psig_sa]
        assert pk_a2 == pk_a1
        assert pk_a2 not in {pk_b, pk_c}
        # Also verify _after_begin_sync restores the complete assigner map after a full reset
        xfm_auto._session_tracker._reset_session_tracking()
        sync_sc()
        snap_resync = xfm_auto._session_tracker._ctx_assigner.snapshot()
        assert snap_resync[psig_sa] == pk_a1
        assert snap_resync[psig_sb] == pk_b
        assert snap_resync[psig_sc] == pk_c
        xfm_auto.set_staged_schedule(None)
        xfm_auto._end_session_if_open()

        # Dim 1 #7 + Dim 4 #3 + Dim 5 #3(b): pre-opened explicit_sess with cfg_context_pairs allows registered & refuses new pair
        pair_a_sig = ("b2_cfg", ("exp_p0", 16), ("exp_p1", 8), 16, 8)
        exp_sess = xfm_auto.sampling_session(
            width=64,
            height=64,
            num_steps=4,
            max_context_dims=(1, 64, 64),
            options={
                "cfg_context_pairs": [
                    {"pair_key": 1, "seq0": 16, "seq1": 8, "key_b0": 2, "key_b1": 3}
                ]
            },
        )
        with exp_sess:
            assert xfm_auto._session_tracker.assign_ctx_key(pair_a_sig) == 1
            assert xfm_auto._session_tracker.assign_ctx_key(("branch", ("exp_p0", 16))) == 2
            assert xfm_auto._session_tracker.assign_ctx_key(("branch", ("exp_p1", 8))) == 3
            ok_exp = xfm_auto._pack_cfg_parallel_b2(
                c0=torch.ones((1, 16, 64)),
                c1=torch.ones((1, 8, 64)),
                sig0_id=("exp_p0", 16),
                sig1_id=("exp_p1", 8),
                sigma=0.8,
                opts={},
                geometry_key=("g", 64),
            )
            assert ok_exp is not None
            assert xfm_auto._active_cfg_context_pairs == {}
            refused_exp = xfm_auto._pack_cfg_parallel_b2(
                c0=torch.ones((1, 20, 64)),
                c1=torch.ones((1, 6, 64)),
                sig0_id=("exp_other0", 20),
                sig1_id=("exp_other1", 6),
                sigma=0.6,
                opts={},
                geometry_key=("g", 64),
            )
            assert refused_exp is None
            # FakeQFLib parity: sending unregistered pair_key=999 on B=2 packed context fails closed
            lat_buf = torch.zeros((2, 128, 4, 4), dtype=torch.float32)
            out_buf = torch.zeros_like(lat_buf)
            ctx_buf = torch.zeros((1, 26, 64), dtype=torch.float32)
            sp = QFStepParams(struct_size=ctypes.sizeof(QFStepParams))
            sp.sigma = 0.6
            sp.step_index = 0
            sp.total_steps = 4
            sp.dtype = QF_DTYPE_FP32
            sp.latent_in = lat_buf.data_ptr()
            sp.velocity_out = out_buf.data_ptr()
            sp.velocity_out_capacity = out_buf.numel() * out_buf.element_size()
            sp.context = ctx_buf.data_ptr()
            sp.context_dtype = QF_DTYPE_FP32
            sp.cfg_context_key = 999
            for i_d, d_v in enumerate(lat_buf.shape):
                sp.dims[i_d] = int(d_v)
            for i_c, c_v in enumerate(ctx_buf.shape):
                sp.context_dims[i_c] = int(c_v)
            _, bad_st, bad_err = lib30._validate_base_step(lib30.sessions[-1], sp)
            assert bad_st != 0 and "unregistered cfg_context_key" in bad_err

        # Dim 5 #3(a): FakeQFLib rejects dims[0]==2 on non-distributed session for non-fibo2/wan arches
        fake_non_dist = FakeQFLib(engine_version=(0, 0, 30))
        fake_non_dist._live_xfms[777] = {"model_arch": "flux2", "config": {}}
        fake_sess_nd = {
            "xfm": 777,
            "num_steps": 4,
            "max_context_dims": [1, 64, 64],
            "cond_dtype": QF_DTYPE_FP32,
            "cfg_context_pairs": {},
            "context_biases": {},
        }
        lat_nd = torch.zeros((2, 64, 4, 4), dtype=torch.float32)
        out_nd = torch.zeros_like(lat_nd)
        ctx_nd = torch.zeros((1, 16, 64), dtype=torch.float32)
        sp_nd = QFStepParams(struct_size=ctypes.sizeof(QFStepParams))
        sp_nd.sigma = 0.5
        sp_nd.step_index = 0
        sp_nd.total_steps = 4
        sp_nd.dtype = QF_DTYPE_FP32
        sp_nd.latent_in = lat_nd.data_ptr()
        sp_nd.velocity_out = out_nd.data_ptr()
        sp_nd.velocity_out_capacity = out_nd.numel() * out_nd.element_size()
        sp_nd.context = ctx_nd.data_ptr()
        sp_nd.context_dtype = QF_DTYPE_FP32
        for i_d, d_v in enumerate(lat_nd.shape):
            sp_nd.dims[i_d] = int(d_v)
        for i_c, c_v in enumerate(ctx_nd.shape):
            sp_nd.context_dims[i_c] = int(c_v)
        _, nd_st, nd_err = fake_non_dist._validate_base_step(fake_sess_nd, sp_nd)
        assert nd_st != 0 and "batch 2 not allowed" in nd_err

        # S05-N (TB-2): explicit SamplingSession with max_context_dims[1] < S0+S1 -> refuses pack (returns None)
        small_sess = SamplingSession(xfm_auto._handle, num_steps=4, width=64, height=64, max_context_dims=(1, 64, 64))
        xfm_auto._session_tracker.enter_explicit_session(small_sess)
        try:
            refused = xfm_auto._pack_cfg_parallel_b2(
                c0=torch.ones((1, 50, 64), dtype=torch.float32),
                c1=torch.ones((1, 30, 64), dtype=torch.float32),
                sig0_id=("sp0", 50),
                sig1_id=("sp1", 30),
                sigma=0.8,
                opts={},
                geometry_key=("g", 64),
            )
            assert refused is None
        finally:
            xfm_auto._session_tracker.exit_explicit_session()
    finally:
        xfm_auto.close()

    # S05-N: Engine 0.0.29 rejects cfg_context_pairs and _pack_cfg_parallel_b2 returns None
    with pytest.raises(UnsupportedError, match="0.0.30"):
        qf_handle.validate_session_options(
            {"cfg_context_pairs": [{"pair_key": 1, "seq0": 4, "seq1": 3, "key_b0": 2, "key_b1": 3}]},
            engine_version=(0, 0, 29),
        )
    lib29 = FakeQFLib(engine_version=(0, 0, 29))
    parsed_29, st_29, _ = lib29._validate_session_json(
        '{"cfg_context_pairs":[{"pair_key":1,"seq0":4,"seq1":3,"key_b0":2,"key_b1":3}]}',
        "minimax_h3",
    )
    assert parsed_29 is None and st_29 != 0
    xfm_29 = QuantFuncMiniMaxH3Transformer3DModel.from_pretrained(
        ckpt,
        lib=lib29,
        torch_dtype=torch.float32,
        parallel={"devices": [0, 1], "strategy": "auto"},
    )
    try:
        assert (
            xfm_29._pack_cfg_parallel_b2(
                c0=torch.ones((1, 10, 64)),
                c1=torch.ones((1, 4, 64)),
                sig0_id="a",
                sig1_id="b",
                sigma=0.8,
                opts={},
                geometry_key="g",
            )
            is None
        )
    finally:
        xfm_29.close()

    # S05-N: odd 3-GPU world rejects cfg_parallel
    xfm_3gpu = QuantFuncMiniMaxH3Transformer3DModel.from_pretrained(
        ckpt,
        lib=lib30,
        torch_dtype=torch.float32,
        parallel={"devices": [0, 1, 2], "strategy": "auto"},
    )
    try:
        assert xfm_3gpu.supports_cfg_parallel() is False
    finally:
        xfm_3gpu.close()

    # S05-M: mutation checks against old first-dim=2 or missing auto strategy
    assert "auto" in base_mod._CFG_PARALLEL_STRATEGIES
    xfm_mut_chk = QuantFuncMiniMaxH3Transformer3DModel.from_pretrained(
        ckpt,
        lib=lib30,
        torch_dtype=torch.float32,
        parallel={"devices": [0, 1], "strategy": "auto"},
    )
    try:
        assert xfm_mut_chk.supports_cfg_parallel() is True
        with monkeypatch.context() as mp:
            mp.setattr(
                base_mod,
                "_CFG_PARALLEL_STRATEGIES",
                tuple(s for s in base_mod._CFG_PARALLEL_STRATEGIES if s != "auto"),
            )
            assert xfm_mut_chk.supports_cfg_parallel() is False
        assert xfm_mut_chk._max_context_dims_for(torch.zeros((2, 64, 1024)))[0] == 1
    finally:
        xfm_mut_chk.close()


def test_sdk_video_cfg_parallel_and_dual_batch_ctx_identity(tmp_path: Path) -> None:
    """S06 (P/N/M): Wan2.2 / MiniMax-H3 / LTX-2.5 varlen B=2 cfg_parallel & dual-batch ctx_identity."""
    import torch

    import quantfunc.models.ltx25 as ltx_mod
    import quantfunc.models.minimax_h3 as h3_mod
    from quantfunc.models.wan import QuantFuncWanTransformer3DModel

    ckpts = _make_all_image_test_ckpts(tmp_path)
    h3_ckpt = _write_mini_st(tmp_path / "s06_h3.safetensors", {"t.weight": ("F32", [2, 2])}, nonzero_f32=True)
    ltx_ckpt = _write_mini_st(tmp_path / "s06_ltx.safetensors", {"t.weight": ("F32", [2, 2])}, nonzero_f32=True)
    h3_cfg = {
        "in_channels": 24,
        "audio_in_channels": 16,
        "audio_channels": 2,
        "patch_size": [1, 2, 2],
        "text_dim": 64,
        "spatial_compression": 16,
        "temporal_compression": 4,
        "default_fps": 16.0,
        "default_video_sigma_shift": 3.0,
        "default_audio_sigma_shift": 2.0,
        "frame_grid": {"base_frames": 5, "frame_stride": 17, "base_latent_t": 2, "latent_t_stride": 5},
    }
    ltx_cfg = {
        "in_channels": 128,
        "audio_in_channels": 128,
        "audio_mel_bins": 16,
        "cross_attention_dim": 64,
        "audio_cross_attention_dim": 64,
        "spatial_compression": 32,
        "temporal_compression": 8,
    }

    # S06-P (1): Engine 0.0.30 unequal-length B=2 single-step across Wan 2.2, MiniMax-H3, and LTX-2.5
    lib30 = FakeQFLib(engine_version=(0, 0, 30))
    wan_m = QuantFuncWanTransformer3DModel.from_pretrained(
        ckpts["wan"],
        lib=lib30,
        torch_dtype=torch.bfloat16,
        parallel={"devices": [0, 1], "strategy": "auto"},
    )
    try:
        lib30.steps.clear()
        c_wan = torch.zeros((2, 24, 4096), dtype=torch.bfloat16)
        c_wan[0, :20] = 1.0
        c_wan[1, :7] = 2.0
        wan_m(torch.randn(2, 48, 3, 8, 10, dtype=torch.bfloat16), encoder_hidden_states=c_wan, timestep=0.8)
        assert len(lib30.steps) == 1
        assert lib30.steps[0]["dims"][0] == 2
        assert lib30.steps[0]["context_dims"] == [1, 27, 4096]
        assert "cfg_context_pairs" in lib30.sessions[-1]["options"]
        wan_pair_a = lib30.sessions[-1]["options"]["cfg_context_pairs"][-1]
        # Same tensor data_ptr with changed mask length rotates pair_key & key_b1 (Dim 1 #9)
        m_wan_1 = torch.zeros((2, 24), dtype=torch.bool)
        m_wan_1[0, :20] = True
        m_wan_1[1, :7] = True
        wan_m(
            torch.randn(2, 48, 3, 8, 10, dtype=torch.bfloat16),
            encoder_hidden_states=c_wan,
            attention_mask=m_wan_1,
            timestep=0.7,
        )
        wan_pair_m1 = lib30.sessions[-1]["options"]["cfg_context_pairs"][-1]
        wan_sessions_m1 = len(lib30.sessions)
        wan_m(
            torch.randn(2, 48, 3, 8, 10, dtype=torch.bfloat16),
            encoder_hidden_states=c_wan,
            attention_mask=m_wan_1,
            timestep=0.6,
        )
        assert len(lib30.sessions) == wan_sessions_m1
        m_wan_2 = torch.zeros((2, 24), dtype=torch.bool)
        m_wan_2[0, :20] = True
        m_wan_2[1, :5] = True
        wan_m(
            torch.randn(2, 48, 3, 8, 10, dtype=torch.bfloat16),
            encoder_hidden_states=c_wan,
            attention_mask=m_wan_2,
            timestep=0.5,
        )
        wan_pair_m2 = lib30.sessions[-1]["options"]["cfg_context_pairs"][-1]
        assert wan_pair_m1["pair_key"] != wan_pair_a["pair_key"]
        assert wan_pair_m2["pair_key"] != wan_pair_m1["pair_key"]
        assert wan_pair_m2["key_b1"] != wan_pair_m1["key_b1"]

        # S06-N: cb==1 broadcast context executes cleanly without IndexError
        lib30.steps.clear()
        wan_m(
            torch.randn(2, 48, 3, 8, 10, dtype=torch.bfloat16),
            encoder_hidden_states=torch.ones((1, 16, 4096), dtype=torch.bfloat16),
            timestep=0.8,
        )
        assert len(lib30.steps) == 1
    finally:
        wan_m.close()

    h3_m30 = h3_mod.QuantFuncMiniMaxH3Transformer3DModel.from_pretrained(
        h3_ckpt,
        lib=lib30,
        config=h3_cfg,
        torch_dtype=torch.float32,
        parallel={"devices": [0, 1], "strategy": "auto"},
    )
    try:
        lib30.steps.clear()
        c_h3 = torch.zeros((2, 28, 64), dtype=torch.float32)
        c_h3[0, :25] = 1.5
        c_h3[1, :8] = 2.5
        h3_m30(torch.randn(2, 24, 2, 4, 4, dtype=torch.float32), encoder_hidden_states=c_h3, timestep=0.2)
        assert len(lib30.steps) == 1
        assert lib30.steps[0]["dims"][0] == 2
        assert lib30.steps[0]["context_dims"] == [1, 33, 64]
        assert "cfg_context_pairs" in lib30.sessions[-1]["options"]
        # Dim 1 #9: same tensor data_ptr with changed mask length rotates pair_key & key_b1 on H3
        m_h3_1 = torch.zeros((2, 28), dtype=torch.bool)
        m_h3_1[0, :25] = True
        m_h3_1[1, :8] = True
        h3_m30(torch.randn(2, 24, 2, 4, 4, dtype=torch.float32), encoder_hidden_states=c_h3, attention_mask=m_h3_1, timestep=0.3)
        h3_p1 = lib30.sessions[-1]["options"]["cfg_context_pairs"][-1]
        m_h3_2 = torch.zeros((2, 28), dtype=torch.bool)
        m_h3_2[0, :25] = True
        m_h3_2[1, :4] = True
        h3_m30(torch.randn(2, 24, 2, 4, 4, dtype=torch.float32), encoder_hidden_states=c_h3, attention_mask=m_h3_2, timestep=0.4)
        h3_p2 = lib30.sessions[-1]["options"]["cfg_context_pairs"][-1]
        assert h3_p2["pair_key"] != h3_p1["pair_key"] and h3_p2["key_b1"] != h3_p1["key_b1"]
        # S06-M (behavioral): ignoring batch_idx in _context_fingerprint collapses key_b0 == key_b1
        orig_fp_h3 = h3_m30._context_fingerprint
        h3_m30._context_fingerprint = lambda item, _idx: orig_fp_h3(item, 0)  # type: ignore[method-assign]
        try:
            c_h3_mut = torch.zeros((2, 28, 64), dtype=torch.float32)
            c_h3_mut[0, :12] = 1.0
            c_h3_mut[1, :12] = 5.0
            h3_m30(torch.randn(2, 24, 2, 4, 4, dtype=torch.float32), encoder_hidden_states=c_h3_mut, timestep=0.5)
            h3_pm = lib30.sessions[-1]["options"]["cfg_context_pairs"][-1]
            assert h3_pm["key_b0"] == h3_pm["key_b1"]
        finally:
            h3_m30._context_fingerprint = orig_fp_h3  # type: ignore[method-assign]
        # Restored: different batch 1 yields key_b0 != key_b1
        c_h3_eq = torch.zeros((2, 28, 64), dtype=torch.float32)
        c_h3_eq[0, :12] = 1.0
        c_h3_eq[1, :12] = 5.0
        h3_m30(torch.randn(2, 24, 2, 4, 4, dtype=torch.float32), encoder_hidden_states=c_h3_eq, timestep=0.6)
        h3_pr = lib30.sessions[-1]["options"]["cfg_context_pairs"][-1]
        assert h3_pr["key_b0"] != h3_pr["key_b1"]
    finally:
        h3_m30.close()

    ltx_m30 = ltx_mod.QuantFuncLTX25Transformer3DModel.from_pretrained(
        ltx_ckpt,
        lib=lib30,
        config=ltx_cfg,
        torch_dtype=torch.float32,
        parallel={"devices": [0, 1], "strategy": "auto"},
    )
    try:
        lib30.steps.clear()
        c_ltx = torch.zeros((2, 26, 64), dtype=torch.float32)
        c_ltx[0, :22] = 1.25
        c_ltx[1, :9] = 2.25
        ltx_m30(
            torch.randn(2, 128, 2, 4, 4, dtype=torch.float32),
            encoder_hidden_states=c_ltx,
            timestep=0.8,
            av_unprocessed_ctx=False,
        )
        assert len(lib30.steps) == 1
        assert lib30.steps[0]["dims"][0] == 2
        assert lib30.steps[0]["context_dims"] == [1, 31, 64]
        assert "cfg_context_pairs" in lib30.sessions[-1]["options"]
        # Dim 1 #9: same tensor data_ptr with changed mask length rotates pair_key & key_b1 on LTX-2.5
        m_ltx_1 = torch.zeros((2, 26), dtype=torch.bool)
        m_ltx_1[0, :22] = True
        m_ltx_1[1, :9] = True
        ltx_m30(
            torch.randn(2, 128, 2, 4, 4, dtype=torch.float32),
            encoder_hidden_states=c_ltx,
            attention_mask=m_ltx_1,
            timestep=0.7,
            av_unprocessed_ctx=False,
        )
        ltx_p1 = lib30.sessions[-1]["options"]["cfg_context_pairs"][-1]
        m_ltx_2 = torch.zeros((2, 26), dtype=torch.bool)
        m_ltx_2[0, :22] = True
        m_ltx_2[1, :5] = True
        ltx_m30(
            torch.randn(2, 128, 2, 4, 4, dtype=torch.float32),
            encoder_hidden_states=c_ltx,
            attention_mask=m_ltx_2,
            timestep=0.6,
            av_unprocessed_ctx=False,
        )
        ltx_p2 = lib30.sessions[-1]["options"]["cfg_context_pairs"][-1]
        assert ltx_p2["pair_key"] != ltx_p1["pair_key"] and ltx_p2["key_b1"] != ltx_p1["key_b1"]
    finally:
        ltx_m30.close()

    # Dim 1 #9: FIBO 2.0 same tensor data_ptr with changed encoder_attention_mask rotates pair_key & key_b1
    from quantfunc.models.fibo2 import QuantFuncFibo2Transformer

    fibo_m30 = QuantFuncFibo2Transformer.from_pretrained(
        ckpts["fibo2"],
        lib=lib30,
        torch_dtype=torch.bfloat16,
        parallel={"devices": [0, 1], "strategy": "auto"},
    )
    try:
        c_fb = torch.randn(2, 16, 46080, dtype=torch.bfloat16)
        m_fb1 = torch.tensor([[1] * 12 + [0] * 4, [1] * 6 + [0] * 10])
        m_fb2 = torch.tensor([[1] * 12 + [0] * 4, [1] * 3 + [0] * 13])
        fibo_m30(torch.randn(2, 128, 4, 4, dtype=torch.bfloat16), encoder_hidden_states=c_fb, encoder_attention_mask=m_fb1, timestep=0.8)
        fb_p1 = lib30.sessions[-1]["options"]["cfg_context_pairs"][-1]
        fibo_m30(torch.randn(2, 128, 4, 4, dtype=torch.bfloat16), encoder_hidden_states=c_fb, encoder_attention_mask=m_fb2, timestep=0.7)
        fb_p2 = lib30.sessions[-1]["options"]["cfg_context_pairs"][-1]
        assert fb_p2["pair_key"] != fb_p1["pair_key"] and fb_p2["key_b1"] != fb_p1["key_b1"]
    finally:
        fibo_m30.close()

    # S06-P (2) & S06-N: On 0.0.29 legacy equal-length B=2, modifying ONLY batch 1 (neg) MUST change ctx_key!
    lib29 = FakeQFLib(engine_version=(0, 0, 29))
    pos_64 = torch.ones((1, 16, 64), dtype=torch.float32)
    neg_a = torch.full((1, 16, 64), 1.0, dtype=torch.float32)
    neg_b = torch.full((1, 16, 64), 3.0, dtype=torch.float32)

    h3_m29 = h3_mod.QuantFuncMiniMaxH3Transformer3DModel.from_pretrained(
        h3_ckpt,
        lib=lib29,
        config=h3_cfg,
        torch_dtype=torch.float32,
        parallel={"devices": [0, 1], "strategy": "auto"},
    )
    try:
        ctx_h3_same = torch.cat([pos_64, neg_a], dim=0)
        h3_m29(torch.randn(2, 24, 2, 4, 4), encoder_hidden_states=ctx_h3_same, timestep=0.1)
        key_before = lib29.steps[-1]["cfg_context_key"]
        h3_m29(torch.randn(2, 24, 2, 4, 4), encoder_hidden_states=ctx_h3_same, timestep=0.3)
        key_repeat = lib29.steps[-1]["cfg_context_key"]
        assert key_repeat == key_before  # S06-N: identical pos+neg keeps stable key
        h3_m29(torch.randn(2, 24, 2, 4, 4), encoder_hidden_states=torch.cat([pos_64, neg_b], dim=0), timestep=0.5)
        key_after = lib29.steps[-1]["cfg_context_key"]
        assert key_after != key_before
    finally:
        h3_m29.close()

    ltx_m29 = ltx_mod.QuantFuncLTX25Transformer3DModel.from_pretrained(
        ltx_ckpt,
        lib=lib29,
        config=ltx_cfg,
        torch_dtype=torch.float32,
        parallel={"devices": [0, 1], "strategy": "auto"},
    )
    try:
        ltx_m29(
            torch.randn(2, 128, 2, 4, 4),
            encoder_hidden_states=torch.cat([pos_64, neg_a], dim=0),
            timestep=0.9,
            av_unprocessed_ctx=False,
        )
        ltx_key_before = lib29.steps[-1]["cfg_context_key"]
        ltx_m29(
            torch.randn(2, 128, 2, 4, 4),
            encoder_hidden_states=torch.cat([pos_64, neg_b], dim=0),
            timestep=0.7,
            av_unprocessed_ctx=False,
        )
        ltx_key_after = lib29.steps[-1]["cfg_context_key"]
        assert ltx_key_after != ltx_key_before
    finally:
        ltx_m29.close()

    # S06-M (LTX-2.5): changing batch 1 (neg) on 0.0.30 with equal lengths rotates pair_key/key_b0/key_b1 under 0-sync ABA-safe fingerprinting
    lib30_ltx_m = FakeQFLib(engine_version=(0, 0, 30))
    ltx_m30_b = ltx_mod.QuantFuncLTX25Transformer3DModel.from_pretrained(
        ltx_ckpt,
        lib=lib30_ltx_m,
        config=ltx_cfg,
        torch_dtype=torch.float32,
        parallel={"devices": [0, 1], "strategy": "auto"},
    )
    try:
        ltx_m30_b(
            torch.randn(2, 128, 2, 4, 4),
            encoder_hidden_states=torch.cat([pos_64, neg_a], dim=0),
            timestep=0.9,
            av_unprocessed_ctx=False,
        )
        lp_a = lib30_ltx_m.sessions[-1]["options"]["cfg_context_pairs"][-1]
        ltx_m30_b(
            torch.randn(2, 128, 2, 4, 4),
            encoder_hidden_states=torch.cat([pos_64, neg_b], dim=0),
            timestep=0.7,
            av_unprocessed_ctx=False,
        )
        lp_b = lib30_ltx_m.sessions[-1]["options"]["cfg_context_pairs"][-1]
        # Under 0-sync whole-tensor (data_ptr, _version) fingerprinting with preserved keepalive,
        # a new torch.cat([pos_64, neg_b]) avoids ABA reuse so key_b0, key_b1, and pair_key all rotate.
        assert lp_b["key_b0"] != lp_a["key_b0"]
        assert lp_b["key_b1"] != lp_a["key_b1"]
        assert lp_b["pair_key"] != lp_a["pair_key"]
    finally:
        ltx_m30_b.close()


def test_all_10_sdk_image_models_cfg_parallel_b2(tmp_path: Path) -> None:
    """S07 (P/N/M): All 10 SDK image models (incl. Z-Image list+tensor) support 2-GPU B=2 cfg_parallel."""
    import torch

    import quantfunc.models.krea2 as krea2_mod
    from quantfunc.models.fibo2 import QuantFuncFibo2Transformer
    from quantfunc.models.flux2 import QuantFuncFlux2Transformer2DModel
    from quantfunc.models.flux3 import QuantFuncFlux3Transformer2DModel
    from quantfunc.models.ideogram46 import QuantFuncIdeogram46Transformer2DModel
    from quantfunc.models.minimax_h3_image import QuantFuncMiniMaxH3ImageTransformer2DModel
    from quantfunc.models.moss_image import QuantFuncMOSSImageTransformer2DModel
    from quantfunc.models.qwen_image import QuantFuncQwenImageTransformer2DModel
    from quantfunc.models.qwenimage21 import QuantFuncQwenImage21Transformer2DModel
    from quantfunc.models.zimage import QuantFuncZImageTransformer2DModel

    ckpts = _make_all_image_test_ckpts(tmp_path)
    par_cfg = {"devices": [0, 1], "strategy": "auto"}

    def _run_varlen_b2(name: str) -> None:
        lib = FakeQFLib(engine_version=(0, 0, 30))
        if name == "fibo2":
            m = QuantFuncFibo2Transformer.from_pretrained(ckpts[name], lib=lib, torch_dtype=torch.bfloat16, parallel=par_cfg)
            kw: dict[str, Any] = {
                "encoder_hidden_states": torch.randn(2, 16, 46080, dtype=torch.bfloat16),
                "encoder_attention_mask": torch.tensor([[1] * 12 + [0] * 4, [1] * 5 + [0] * 11]),
                "timestep": 0.8,
                "ref_latents": [torch.randn(1, 128, 4, 4, dtype=torch.bfloat16)],
            }
            x_arg: Any = torch.randn(2, 128, 4, 4, dtype=torch.bfloat16)
        elif name == "moss_image":
            m = QuantFuncMOSSImageTransformer2DModel.from_pretrained(ckpts[name], lib=lib, torch_dtype=torch.float32, parallel=par_cfg)
            kw = {
                "encoder_hidden_states": torch.randn(2, 10, 4096, dtype=torch.float32),
                "encoder_attention_mask": torch.tensor([[1] * 8 + [0] * 2, [1] * 4 + [0] * 6]),
                "context_attention_bias": torch.zeros(2, 10, dtype=torch.float32),
                "ref_latents": [torch.randn(2, 128, 8, 8, dtype=torch.float32)],
                "timestep": 0.8,
            }
            x_arg = torch.randn(2, 128, 8, 8, dtype=torch.float32)
        elif name == "flux2":
            m = QuantFuncFlux2Transformer2DModel.from_pretrained(ckpts[name], lib=lib, torch_dtype=torch.bfloat16, parallel=par_cfg)
            kw = {
                "encoder_hidden_states": torch.randn(2, 12, 7680, dtype=torch.bfloat16),
                "encoder_attention_mask": torch.tensor([[1] * 10 + [0] * 2, [1] * 4 + [0] * 8]),
                "ref_latents": [torch.randn(1, 128, 4, 4, dtype=torch.bfloat16)],
                "timestep": 0.8,
            }
            x_arg = torch.randn(2, 128, 4, 4, dtype=torch.bfloat16)
        elif name == "flux3":
            m = QuantFuncFlux3Transformer2DModel.from_pretrained(ckpts[name], lib=lib, torch_dtype=torch.bfloat16, parallel=par_cfg)
            kw = {
                "encoder_hidden_states": torch.randn(2, 12, 20480, dtype=torch.bfloat16),
                "encoder_attention_mask": torch.tensor([[1] * 9 + [0] * 3, [1] * 5 + [0] * 7]),
                "ref_latents": [torch.randn(1, 128, 4, 4, dtype=torch.bfloat16)],
                "timestep": 0.8,
            }
            x_arg = torch.randn(2, 128, 4, 4, dtype=torch.bfloat16)
        elif name == "ideogram46":
            m = QuantFuncIdeogram46Transformer2DModel.from_pretrained(ckpts[name], lib=lib, torch_dtype=torch.bfloat16, parallel=par_cfg)
            kw = {
                "encoder_hidden_states": torch.randn(2, 10, 53248, dtype=torch.bfloat16),
                "encoder_attention_mask": torch.tensor([[1] * 8 + [0] * 2, [1] * 4 + [0] * 6]),
                "ref_latents": [torch.randn(1, 128, 4, 4, dtype=torch.bfloat16)],
                "timestep": 0.8,
            }
            x_arg = torch.randn(2, 128, 4, 4, dtype=torch.bfloat16)
        elif name == "zimage_tensor":
            m = QuantFuncZImageTransformer2DModel.from_pretrained(ckpts["zimage"], lib=lib, torch_dtype=torch.bfloat16, parallel=par_cfg)
            c_zt = torch.zeros((2, 12, 2560), dtype=torch.bfloat16)
            c_zt[0, :10] = 1.0
            c_zt[1, :4] = 2.0
            kw = {"encoder_hidden_states": c_zt, "ref_latents": [torch.randn(1, 16, 8, 8, dtype=torch.bfloat16)], "timestep": 0.8}
            x_arg = torch.randn(2, 16, 8, 8, dtype=torch.bfloat16)
        elif name == "zimage_list":
            m = QuantFuncZImageTransformer2DModel.from_pretrained(ckpts["zimage"], lib=lib, torch_dtype=torch.bfloat16, parallel=par_cfg)
            kw = {
                "timestep": torch.tensor([0.8, 0.8]),
                "cap_feats": [torch.ones(11, 2560, dtype=torch.bfloat16), torch.ones(5, 2560, dtype=torch.bfloat16)],
                "ref_latents": [torch.randn(1, 16, 8, 8, dtype=torch.bfloat16)],
            }
            x_arg = [torch.randn(16, 1, 8, 8, dtype=torch.bfloat16), torch.randn(16, 1, 8, 8, dtype=torch.bfloat16)]
        elif name == "qwen_image":
            m = QuantFuncQwenImageTransformer2DModel.from_pretrained(ckpts[name], lib=lib, torch_dtype=torch.bfloat16, parallel=par_cfg)
            c_qi = torch.zeros((2, 10, 3584), dtype=torch.bfloat16)
            c_qi[0, :8] = 1.0
            c_qi[1, :4] = 2.0
            kw = {
                "encoder_hidden_states": c_qi,
                "ref_latents": [torch.randn(1, 16, 1, 12, 12, dtype=torch.bfloat16)],
                "timestep": 0.8,
            }
            x_arg = torch.randn(2, 16, 16, 16, dtype=torch.bfloat16)
        elif name == "qwenimage21":
            m = QuantFuncQwenImage21Transformer2DModel.from_pretrained(
                ckpts[name],
                lib=lib,
                config={"in_channels": 16, "context_in_dim": 64, "spatial_compression": 16},
                torch_dtype=torch.float32,
                parallel=par_cfg,
            )
            c_q21 = torch.zeros((2, 12, 64), dtype=torch.float32)
            c_q21[0, :9] = 1.0
            c_q21[1, :5] = 2.0
            kw = {
                "encoder_hidden_states": c_q21,
                "ref_latents": [torch.randn(1, 16, 4, 4, dtype=torch.float32)],
                "image_slots": [4],
                "timestep": 0.8,
            }
            x_arg = torch.randn(2, 16, 4, 4, dtype=torch.float32)
        elif name == "krea2":
            m = krea2_mod.QuantFuncKrea2Transformer2DModel.from_pretrained(
                ckpts[name],
                lib=lib,
                config={"in_channels": 64, "patch_size": 2, "num_text_layers": 2, "text_hidden_dim": 32, "spatial_compression": 8},
                torch_dtype=torch.float32,
                parallel=par_cfg,
            )
            kw = {
                "encoder_hidden_states": torch.randn(2, 5, 2, 32, dtype=torch.float32),
                "encoder_attention_mask": torch.tensor([[1, 1, 1, 1, 0], [1, 0, 0, 0, 0]]),
                "timestep": 0.8,
            }
            x_arg = torch.randn(2, 16, 4, 4, dtype=torch.float32)
        else:
            assert name == "minimax_h3_image"
            m = QuantFuncMiniMaxH3ImageTransformer2DModel.from_pretrained(
                ckpts[name],
                lib=lib,
                config={"in_channels": 24, "text_dim": 64, "patch_size": [1, 2, 2], "spatial_compression": 16, "pdd_steps": 1, "pdd_sigmas": [1.0, 0.0]},
                torch_dtype=torch.float32,
                parallel=par_cfg,
            )
            c_h3i = torch.zeros((2, 10, 64), dtype=torch.float32)
            c_h3i[0, :8] = 1.0
            c_h3i[1, :3] = 2.0
            kw = {"encoder_hidden_states": c_h3i, "timestep": 0.8}
            x_arg = torch.randn(2, 24, 1, 4, 4, dtype=torch.float32)

        try:
            m(x_arg, **kw)
            assert len(lib.steps) == 1, f"{name} expected 1 batched step, got {len(lib.steps)}"
            assert lib.steps[0]["dims"][0] == 2, name
            assert "cfg_context_pairs" in lib.sessions[-1]["options"], name
            if name == "moss_image":
                assert len(lib.sessions[-1]["options"].get("context_attention_biases") or []) == 2
        finally:
            m.close()

    # S07-P: All 10 image models (+ Z-Image list & tensor) emit single B=2 step with cfg_context_pairs
    for model_case in (
        "fibo2",
        "moss_image",
        "flux2",
        "flux3",
        "ideogram46",
        "zimage_tensor",
        "zimage_list",
        "qwen_image",
        "qwenimage21",
        "krea2",
        "minimax_h3_image",
    ):
        _run_varlen_b2(model_case)

    # S07-N: single-GPU minimax_h3_image rejects B=2; single-GPU krea2 rejects unequal mask; diff sigma -> 2 steps
    lib_1gpu = FakeQFLib(engine_version=(0, 0, 30))
    m_h3i_1 = QuantFuncMiniMaxH3ImageTransformer2DModel.from_pretrained(
        ckpts["minimax_h3_image"],
        lib=lib_1gpu,
        config={"in_channels": 24, "text_dim": 64, "patch_size": [1, 2, 2], "spatial_compression": 16, "pdd_steps": 1, "pdd_sigmas": [1.0, 0.0]},
        torch_dtype=torch.float32,
    )
    try:
        with pytest.raises(ValueError, match="batch"):
            m_h3i_1(torch.randn(2, 24, 1, 4, 4), encoder_hidden_states=torch.ones(2, 6, 64), timestep=0.8)
    finally:
        m_h3i_1.close()

    m_krea_1 = krea2_mod.QuantFuncKrea2Transformer2DModel.from_pretrained(
        ckpts["krea2"],
        lib=lib_1gpu,
        config={"in_channels": 64, "patch_size": 2, "num_text_layers": 2, "text_hidden_dim": 32, "spatial_compression": 8},
        torch_dtype=torch.float32,
    )
    try:
        with pytest.raises(ValueError, match="unequal valid"):
            m_krea_1(
                torch.randn(2, 16, 4, 4),
                encoder_hidden_states=torch.randn(2, 3, 2, 32),
                encoder_attention_mask=torch.tensor([[1, 1, 0], [1, 0, 0]]),
                timestep=0.8,
            )
    finally:
        m_krea_1.close()

    lib_sig = FakeQFLib(engine_version=(0, 0, 30))
    m_krea_2 = krea2_mod.QuantFuncKrea2Transformer2DModel.from_pretrained(
        ckpts["krea2"],
        lib=lib_sig,
        config={"in_channels": 64, "patch_size": 2, "num_text_layers": 2, "text_hidden_dim": 32, "spatial_compression": 8},
        torch_dtype=torch.float32,
        parallel=par_cfg,
    )
    try:
        m_krea_2(
            torch.randn(2, 16, 4, 4),
            encoder_hidden_states=torch.randn(2, 3, 2, 32),
            timestep=torch.tensor([0.9, 0.2]),
        )
        assert len(lib_sig.steps) == 2  # different sigmas fall back cleanly to B=1x2
    finally:
        m_krea_2.close()

    # S07-M (behavioral): disabling cfg_context_pairs or supports_cfg_parallel turns unequal/B=2 paths off across image models
    lib_km = FakeQFLib(engine_version=(0, 0, 30))
    m_krea_mut = krea2_mod.QuantFuncKrea2Transformer2DModel.from_pretrained(
        ckpts["krea2"],
        lib=lib_km,
        config={"in_channels": 64, "patch_size": 2, "num_text_layers": 2, "text_hidden_dim": 32, "spatial_compression": 8},
        torch_dtype=torch.float32,
        parallel=par_cfg,
    )
    try:
        m_krea_mut._engine_supports_cfg_context_pairs = lambda: False  # type: ignore[method-assign]
        with pytest.raises(ValueError, match="unequal valid"):
            m_krea_mut(
                torch.randn(2, 16, 4, 4),
                encoder_hidden_states=torch.randn(2, 3, 2, 32),
                encoder_attention_mask=torch.tensor([[1, 1, 0], [1, 0, 0]]),
                timestep=0.8,
            )
    finally:
        m_krea_mut.close()

    # Representative mutation: flipping supports_cfg_parallel -> False falls back to serial B=1x2 (or raises on H3-Image)
    for mut_case in ("flux2", "flux3", "ideogram46", "moss_image", "qwen_image", "qwenimage21", "zimage_tensor"):
        lib_m = FakeQFLib(engine_version=(0, 0, 30))
        if mut_case == "flux2":
            mm = QuantFuncFlux2Transformer2DModel.from_pretrained(ckpts[mut_case], lib=lib_m, torch_dtype=torch.bfloat16, parallel=par_cfg)
            mx = torch.randn(2, 128, 4, 4, dtype=torch.bfloat16)
            mkw: dict[str, Any] = {"encoder_hidden_states": torch.randn(2, 8, 7680, dtype=torch.bfloat16), "timestep": 0.8}
        elif mut_case == "flux3":
            mm = QuantFuncFlux3Transformer2DModel.from_pretrained(ckpts[mut_case], lib=lib_m, torch_dtype=torch.bfloat16, parallel=par_cfg)
            mx = torch.randn(2, 128, 4, 4, dtype=torch.bfloat16)
            mkw = {"encoder_hidden_states": torch.randn(2, 8, 20480, dtype=torch.bfloat16), "timestep": 0.8}
        elif mut_case == "ideogram46":
            mm = QuantFuncIdeogram46Transformer2DModel.from_pretrained(ckpts[mut_case], lib=lib_m, torch_dtype=torch.bfloat16, parallel=par_cfg)
            mx = torch.randn(2, 128, 4, 4, dtype=torch.bfloat16)
            mkw = {"encoder_hidden_states": torch.randn(2, 8, 53248, dtype=torch.bfloat16), "timestep": 0.8}
        elif mut_case == "moss_image":
            mm = QuantFuncMOSSImageTransformer2DModel.from_pretrained(ckpts[mut_case], lib=lib_m, torch_dtype=torch.float32, parallel=par_cfg)
            mx = torch.randn(2, 128, 8, 8, dtype=torch.float32)
            mkw = {"encoder_hidden_states": torch.randn(2, 8, 4096, dtype=torch.float32), "timestep": 0.8}
        elif mut_case == "qwen_image":
            mm = QuantFuncQwenImageTransformer2DModel.from_pretrained(ckpts[mut_case], lib=lib_m, torch_dtype=torch.bfloat16, parallel=par_cfg)
            mx = torch.randn(2, 16, 16, 16, dtype=torch.bfloat16)
            mkw = {"encoder_hidden_states": torch.randn(2, 8, 3584, dtype=torch.bfloat16), "timestep": 0.8}
        elif mut_case == "qwenimage21":
            mm = QuantFuncQwenImage21Transformer2DModel.from_pretrained(
                ckpts[mut_case],
                lib=lib_m,
                config={"in_channels": 16, "context_in_dim": 64, "spatial_compression": 16},
                torch_dtype=torch.float32,
                parallel=par_cfg,
            )
            mx = torch.randn(2, 16, 4, 4, dtype=torch.float32)
            mkw = {"encoder_hidden_states": torch.ones(2, 8, 64, dtype=torch.float32), "timestep": 0.8}
        else:
            mm = QuantFuncZImageTransformer2DModel.from_pretrained(ckpts["zimage"], lib=lib_m, torch_dtype=torch.bfloat16, parallel=par_cfg)
            mx = torch.randn(2, 16, 8, 8, dtype=torch.bfloat16)
            mkw = {"encoder_hidden_states": torch.ones(2, 8, 2560, dtype=torch.bfloat16), "timestep": 0.8}
        try:
            mm.supports_cfg_parallel = lambda: False  # type: ignore[method-assign]
            mm(mx, **mkw)
            assert len(lib_m.steps) == 2 and all(s["dims"][0] == 1 for s in lib_m.steps), mut_case
        finally:
            mm.close()

    # Dim 4 #2: qwenimage21 fallback when sliced context < max(slots) keeps non-empty c1 ([1, S, D])
    lib_q21_s = FakeQFLib(engine_version=(0, 0, 30))
    m_q21_s = QuantFuncQwenImage21Transformer2DModel.from_pretrained(
        ckpts["qwenimage21"],
        lib=lib_q21_s,
        config={"in_channels": 16, "context_in_dim": 64, "spatial_compression": 16},
        torch_dtype=torch.float32,
        parallel=par_cfg,
    )
    try:
        c_short = torch.zeros((2, 12, 64), dtype=torch.float32)
        c_short[0, :3] = 1.0
        c_short[1, :3] = 2.0
        m_q21_s(
            torch.randn(2, 16, 4, 4, dtype=torch.float32),
            encoder_hidden_states=c_short,
            ref_latents=[torch.randn(1, 16, 4, 4, dtype=torch.float32)],
            image_slots=[10],
            timestep=0.8,
        )
        assert len(lib_q21_s.steps) == 1 and lib_q21_s.steps[0]["context_dims"] == [2, 12, 64]
        # Verify defensive cb==1 guard in qwenimage21 source (public forward enforces cb==batch at :303)
        q21_src = Path(__import__("quantfunc.models.qwenimage21", fromlist=[""]).__file__).read_text(encoding="utf-8")
        assert "idx1_ctx = 1 if int(ctx_in.shape[0]) > 1 else 0" in q21_src
    finally:
        m_q21_s.close()


def test_all_10_sdk_image_pipelines_exact_vae_forwarding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """S08 (P/N/M): Exact parallel/devices/license_path routing across all 10 SDK image pipeline loaders."""
    import torch

    import quantfunc.models.minimax_h3_vae as h3_vae_mod
    import quantfunc.models.vae as vae_mod
    from quantfunc.models.fibo2 import QuantFuncFibo2Transformer
    from quantfunc.models.flux2 import QuantFuncFlux2Transformer2DModel
    from quantfunc.models.flux3 import QuantFuncFlux3Transformer2DModel
    from quantfunc.models.ideogram46 import QuantFuncIdeogram46Transformer2DModel
    from quantfunc.models.krea2 import QuantFuncKrea2Transformer2DModel
    from quantfunc.models.minimax_h3_image import QuantFuncMiniMaxH3ImageTransformer2DModel
    from quantfunc.models.moss_image import QuantFuncMOSSImageTransformer2DModel
    from quantfunc.models.qwen_image import QuantFuncQwenImageTransformer2DModel
    from quantfunc.models.qwenimage21 import QuantFuncQwenImage21Transformer2DModel
    from quantfunc.models.zimage import QuantFuncZImageTransformer2DModel
    from quantfunc.pipelines import fibo2 as fibo2_pipe
    from quantfunc.pipelines import flux2 as flux2_pipe
    from quantfunc.pipelines import flux3 as flux3_pipe
    from quantfunc.pipelines import ideogram46 as ideo_pipe
    from quantfunc.pipelines import krea2 as krea2_pipe
    from quantfunc.pipelines import minimax_h3_image as h3_img_pipe
    from quantfunc.pipelines import moss_image as moss_pipe
    from quantfunc.pipelines import qwen_image as qimg_pipe
    from quantfunc.pipelines import qwenimage21 as qi21_pipe
    from quantfunc.pipelines import zimage as zimg_pipe

    class _FakePipe:
        @classmethod
        def from_pretrained(cls, model_id: Any, **kw: Any) -> Any:
            return SimpleNamespace(model_id=model_id, **kw)

        def __init__(self, **kw: Any) -> None:
            for k, v in kw.items():
                setattr(self, k, v)

    dummy_ckpt = tmp_path / "m.safetensors"
    dummy_vae = tmp_path / "vae.safetensors"
    dummy_ckpt.write_bytes(b"x")
    dummy_vae.write_bytes(b"v")
    par_in = {"devices": [0, 1], "strategy": "auto"}
    lic_path = "/tmp/test_sdk.lic"

    # Strict signature helpers WITHOUT **kwargs: leaking parallel/devices/license_path throws TypeError immediately!
    diffusers_vae_calls: list[dict[str, Any]] = []

    def _strict_load_optional_vae(
        vae_path: Any,
        *,
        torch_dtype: Any = None,
        prefer_flux2: bool = True,
        label: str = "VAE",
        single_file_config_overrides: Any = None,
        parallel: Any = None,
        devices: Any = None,
        license_path: Any = None,
        vram_budget_mb: int = 0,
    ) -> Any:
        _ = single_file_config_overrides
        diffusers_vae_calls.append(
            {
                "path": str(vae_path),
                "label": label,
                "torch_dtype": torch_dtype,
                "parallel": parallel,
                "devices": devices,
                "license_path": license_path,
                "vram_budget_mb": vram_budget_mb,
            }
        )
        return SimpleNamespace(kind="diffusers_vae")

    def _strict_moss_optional_vae(
        vae_path: Any,
        *,
        torch_dtype: Any = None,
        parallel: Any = None,
        devices: Any = None,
        license_path: Any = None,
        vram_budget_mb: int = 0,
    ) -> Any:
        diffusers_vae_calls.append(
            {
                "path": str(vae_path),
                "label": "moss",
                "torch_dtype": torch_dtype,
                "parallel": parallel,
                "devices": devices,
                "license_path": license_path,
                "vram_budget_mb": vram_budget_mb,
            }
        )
        return SimpleNamespace(kind="moss_diffusers_vae")

    monkeypatch.setattr(moss_pipe, "_load_optional_vae", _strict_moss_optional_vae)
    for mod in (fibo2_pipe, flux2_pipe, flux3_pipe, ideo_pipe, zimg_pipe, krea2_pipe, qi21_pipe):
        monkeypatch.setattr(mod, "load_optional_vae", _strict_load_optional_vae)

    specs: list[tuple[str, Any, Any, str]] = [
        ("moss_image", moss_pipe.load_moss_image_pipeline, QuantFuncMOSSImageTransformer2DModel, "diffusers_vae"),
        ("fibo2", fibo2_pipe.load_fibo2_pipeline, QuantFuncFibo2Transformer, "diffusers_vae"),
        ("flux2", flux2_pipe.load_flux2_pipeline, QuantFuncFlux2Transformer2DModel, "diffusers_vae"),
        ("flux3", flux3_pipe.load_flux3_pipeline, QuantFuncFlux3Transformer2DModel, "diffusers_vae"),
        ("ideogram46", ideo_pipe.load_ideogram46_pipeline, QuantFuncIdeogram46Transformer2DModel, "diffusers_vae"),
        ("zimage", zimg_pipe.load_zimage_pipeline, QuantFuncZImageTransformer2DModel, "diffusers_vae"),
        ("qwen_image", qimg_pipe.load_qwen_image_pipeline, QuantFuncQwenImageTransformer2DModel, "native_load_vae"),
        ("qwenimage21", qi21_pipe.load_qwenimage21_pipeline, QuantFuncQwenImage21Transformer2DModel, "dit_only"),
        ("krea2", krea2_pipe.load_krea2_pipeline, QuantFuncKrea2Transformer2DModel, "dit_only"),
        ("minimax_h3_image", h3_img_pipe.load_minimax_h3_image_pipeline, QuantFuncMiniMaxH3ImageTransformer2DModel, "native_h3_vae"),
    ]

    for arch, loader_fn, model_cls, vae_mode in specs:
        xfm_calls: list[dict[str, Any]] = []
        native_vae_calls: list[dict[str, Any]] = []
        diffusers_vae_calls.clear()

        def _cap_xfm(_cls: Any, _path: Any, *, _sink: list[dict[str, Any]] = xfm_calls, **kw: Any) -> Any:
            _sink.append(dict(kw))
            return SimpleNamespace(
                _is_quantfunc_transformer=True,
                device=torch.device("cpu"),
                dtype=torch.float32,
                config=SimpleNamespace(),
            )

        monkeypatch.setattr(model_cls, "from_pretrained", classmethod(_cap_xfm))
        monkeypatch.setattr(
            vae_mod,
            "load_vae",
            lambda vp, *, _sink=native_vae_calls, **kw: (_sink.append({"path": str(vp), **kw}), SimpleNamespace())[1],
        )
        monkeypatch.setattr(
            h3_vae_mod.QuantFuncMiniMaxH3VideoVAE,
            "from_pretrained",
            classmethod(
                lambda _c, vp, *, _sink=native_vae_calls, **kw: (_sink.append({"path": str(vp), **kw}), SimpleNamespace())[1]
            ),
        )

        # S08-P: forward parallel/devices/license_path per exact VAE matrix
        extra_kw: dict[str, Any] = {"attach_hooks": False, "scheduler": "keep"}
        if vae_mode == "diffusers_vae":
            extra_kw.update(
                {
                    "vae_path": str(dummy_vae),
                    "text_encoder": SimpleNamespace(),
                    "tokenizer": SimpleNamespace(),
                }
            )
        elif vae_mode in ("native_load_vae", "native_h3_vae"):
            extra_kw.update({"vae_path": str(dummy_vae), "pipeline_cls": _FakePipe})
        else:
            extra_kw["pipeline_cls"] = _FakePipe

        loader_fn(
            str(dummy_ckpt),
            parallel=par_in,
            devices=[0, 1],
            license_path=lic_path,
            **extra_kw,
        )
        assert xfm_calls[-1]["parallel"] == par_in, arch
        assert xfm_calls[-1]["devices"] == [0, 1], arch
        assert xfm_calls[-1]["license_path"] == lic_path, arch

        if vae_mode == "diffusers_vae":
            assert len(diffusers_vae_calls) == 1, arch
            assert diffusers_vae_calls[0]["parallel"] == par_in, arch
            assert diffusers_vae_calls[0]["devices"] == [0, 1], arch
            assert diffusers_vae_calls[0]["license_path"] == lic_path, arch
            assert native_vae_calls == [], arch
        elif vae_mode in ("native_load_vae", "native_h3_vae"):
            assert len(native_vae_calls) == 1, arch
            assert native_vae_calls[0]["parallel"] == par_in, arch
            assert native_vae_calls[0]["devices"] == [0, 1], arch
            assert native_vae_calls[0]["license_path"] == lic_path, arch

        # S08-N: defaults remain None cleanly across all 10 loaders
        xfm_calls.clear()
        native_vae_calls.clear()
        loader_fn(str(dummy_ckpt), **extra_kw)
        assert xfm_calls[-1]["parallel"] is None and xfm_calls[-1]["devices"] is None and xfm_calls[-1]["license_path"] is None

    # S08-M: real production load_optional_vae forwards parallel/devices/license_path ONLY to native load_vae,
    # and NEVER leaks them into Diffusers AutoencoderKL.from_single_file / from_pretrained on fallback!
    from quantfunc.native.errors import UnsupportedError as _UnsupportedError
    from quantfunc.pipelines._common import load_optional_vae as prod_load_optional_vae

    seen_native: list[dict[str, Any]] = []
    seen_diffusers: list[dict[str, Any]] = []

    def _fake_load_vae(vp: Any, **kw: Any) -> Any:
        seen_native.append({"path": str(vp), **kw})
        raise _UnsupportedError("fallback to diffusers")

    class _FakeAutoKL:
        @classmethod
        def from_single_file(cls, vp: Any, **kw: Any) -> Any:
            seen_diffusers.append({"method": "from_single_file", "path": str(vp), **kw})
            return SimpleNamespace(kind="diffusers_fallback")

        @classmethod
        def from_pretrained(cls, vp: Any, **kw: Any) -> Any:
            seen_diffusers.append({"method": "from_pretrained", "path": str(vp), **kw})
            return SimpleNamespace(kind="diffusers_fallback")

    monkeypatch.setattr(vae_mod, "load_vae", _fake_load_vae)
    monkeypatch.setattr(
        importlib,
        "import_module",
        lambda name, _orig=importlib.import_module: (
            SimpleNamespace(AutoencoderKL=_FakeAutoKL, AutoencoderKLFlux2=_FakeAutoKL)
            if name == "diffusers"
            else _orig(name)
        ),
    )
    out = prod_load_optional_vae(
        str(dummy_vae),
        torch_dtype=None,
        parallel=par_in,
        devices=[0, 1],
        license_path=lic_path,
        vram_budget_mb=4096,
    )
    assert out.kind == "diffusers_fallback"
    assert seen_native[-1]["parallel"] == par_in
    assert seen_native[-1]["devices"] == [0, 1]
    assert seen_native[-1]["license_path"] == lic_path
    assert seen_native[-1]["vram_budget_mb"] == 4096
    for forbidden_k in ("parallel", "devices", "license_path", "vram_budget_mb"):
        assert forbidden_k not in seen_diffusers[-1]


def test_ltx25_and_wan_pipeline_vae_license_path_forward(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """S09 (P/N/M): LTX-2.5 (video+audio load_vae) & Wan 2.2 load_vae forward license_path cleanly."""
    import torch

    import quantfunc.models.vae as vae_mod
    from quantfunc.models.ltx25 import QuantFuncLTX25Transformer3DModel
    from quantfunc.models.wan import QuantFuncWanTransformer3DModel
    from quantfunc.pipelines import ltx25 as ltx25_pipe
    from quantfunc.pipelines import wan as wan_pipe

    class _FakeVidPipe:
        @classmethod
        def from_pretrained(cls, model_id: Any, **kw: Any) -> Any:
            return SimpleNamespace(model_id=model_id, **kw)

    seen_vae_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        vae_mod,
        "load_vae",
        lambda path, **kw: (seen_vae_calls.append({"path": str(path), **kw}), SimpleNamespace())[1],
    )
    monkeypatch.setattr(
        QuantFuncLTX25Transformer3DModel,
        "from_pretrained",
        classmethod(lambda _cls, *_a, **_kw: SimpleNamespace(config=SimpleNamespace(), dtype=torch.float32)),
    )
    monkeypatch.setattr(
        QuantFuncWanTransformer3DModel,
        "from_pretrained",
        classmethod(lambda _cls, *_a, **_kw: SimpleNamespace(config=SimpleNamespace(), dtype=torch.float32)),
    )

    ckpt = tmp_path / "vid.safetensors"
    ckpt.write_bytes(b"v")
    lic = "/path/to/key.lic"
    par = {"devices": [0, 1], "strategy": "auto"}

    # S09-P & S09-N: LTX-2.5 passes license_path to video & audio load_vae, and keeps parallel/devices off audio_vae
    seen_vae_calls.clear()
    ltx25_pipe.load_ltx25_pipeline(
        str(ckpt),
        vae_path=str(tmp_path / "v_vae.safetensors"),
        audio_vae_path=str(tmp_path / "a_vae.safetensors"),
        parallel=par,
        devices=[0, 1],
        license_path=lic,
        pipeline_cls=_FakeVidPipe,
        attach_hooks=False,
        scheduler="keep",
    )
    assert len(seen_vae_calls) == 2
    vid_call, aud_call = seen_vae_calls
    assert vid_call["license_path"] == lic and vid_call["parallel"] == par and vid_call["devices"] == [0, 1]
    assert aud_call["license_path"] == lic
    assert "parallel" not in aud_call and "devices" not in aud_call  # S09-N

    # S09-P: Wan 2.2 forwards license_path to load_vae
    seen_vae_calls.clear()
    wan_pipe.load_wan_pipeline(
        str(ckpt),
        vae_path=str(tmp_path / "wan_vae.safetensors"),
        parallel=par,
        devices=[0, 1],
        license_path=lic,
        pipeline_cls=_FakeVidPipe,
        attach_hooks=False,
        scheduler="keep",
    )
    assert len(seen_vae_calls) == 1
    assert seen_vae_calls[0]["license_path"] == lic
    assert seen_vae_calls[0]["parallel"] == par and seen_vae_calls[0]["devices"] == [0, 1]

    # S09-M (behavioral): dropping license_path at caller turns forwarded license_path to None; audio VAE stays free of parallel/devices
    seen_vae_calls.clear()
    ltx25_pipe.load_ltx25_pipeline(
        str(ckpt),
        vae_path=str(tmp_path / "v_vae.safetensors"),
        audio_vae_path=str(tmp_path / "a_vae.safetensors"),
        parallel=par,
        devices=[0, 1],
        license_path=None,
        pipeline_cls=_FakeVidPipe,
        attach_hooks=False,
        scheduler="keep",
    )
    assert all(c["license_path"] is None for c in seen_vae_calls)
    assert "parallel" not in seen_vae_calls[1] and "devices" not in seen_vae_calls[1]

    seen_vae_calls.clear()
    wan_pipe.load_wan_pipeline(
        str(ckpt),
        vae_path=str(tmp_path / "wan_vae.safetensors"),
        parallel=par,
        devices=[0, 1],
        license_path=None,
        pipeline_cls=_FakeVidPipe,
        attach_hooks=False,
        scheduler="keep",
    )
    assert len(seen_vae_calls) == 1 and seen_vae_calls[0]["license_path"] is None


def test_cr_ci_fixes_base_keepalive_moss_zimage_and_preserve_cursor(tmp_path: Path) -> None:
    """Package 5 CR fixes: base keepalive eviction/'val'/multi-ptr, MOSS bias bounds, Z-Image list-call guards, 4-subclass preserve_cursor."""
    import torch

    from quantfunc.models import ltx25 as ltx_mod
    from quantfunc.models import minimax_h3 as h3_mod
    from quantfunc.models import minimax_h3_image as h3i_mod
    from quantfunc.models import moss_image as moss_mod
    from quantfunc.models import qwenimage21 as qi21_mod
    from quantfunc.models import zimage as zimg_mod

    # 1. base.py _session_ctx_keepalive: will_reopen=True evicts stale ptrs, keeps active ptrs, 'val' clears, multi-ptr keeps all
    ckpts = _make_all_image_test_ckpts(tmp_path)
    ltx_ckpt = _write_mini_st(tmp_path / "ltx_ka.safetensors", {"t.weight": ("F32", [2, 2])}, nonzero_f32=True)
    ltx_cfg = {
        "in_channels": 128,
        "audio_in_channels": 128,
        "audio_mel_bins": 16,
        "cross_attention_dim": 64,
        "audio_cross_attention_dim": 64,
        "spatial_compression": 32,
        "temporal_compression": 8,
    }
    h3_cfg = {
        "in_channels": 24,
        "audio_in_channels": 16,
        "audio_channels": 2,
        "patch_size": [1, 2, 2],
        "text_dim": 64,
        "spatial_compression": 16,
        "temporal_compression": 4,
        "default_fps": 16.0,
        "default_video_sigma_shift": 3.0,
        "default_audio_sigma_shift": 2.0,
        "frame_grid": {"base_frames": 5, "frame_stride": 17, "base_latent_t": 2, "latent_t_stride": 5},
    }
    lib_ka = FakeQFLib(engine_version=(0, 0, 30))
    xfm = ltx_mod.QuantFuncLTX25Transformer3DModel.from_pretrained(
        ltx_ckpt,
        lib=lib_ka,
        config=ltx_cfg,
        torch_dtype=torch.float32,
        parallel={"devices": [0, 1], "strategy": "auto"},
    )
    try:
        pos = torch.randn(1, 6, 64)
        neg_a = torch.randn(1, 6, 64)
        neg_b = torch.randn(1, 6, 64)
        cat_a = torch.cat([pos, neg_a], dim=0)
        cat_b = torch.cat([pos, neg_b], dim=0)
        # Step 1 opens session with cat_a at sigma=0.5
        xfm(
            torch.randn(2, 128, 2, 4, 4),
            encoder_hidden_states=cat_a,
            timestep=0.5,
            av_unprocessed_ctx=False,
        )
        ptr_a = int(cat_a.data_ptr())
        assert ptr_a in xfm._session_ctx_keepalive

        # Step 2 with new cat_b & sigma upjump (0.9 > 0.5) triggers will_reopen=True -> evicts stale ptr_a, retains ptr_b
        xfm(
            torch.randn(2, 128, 2, 4, 4),
            encoder_hidden_states=cat_b,
            timestep=0.9,
            av_unprocessed_ctx=False,
        )
        ptr_b = int(cat_b.data_ptr())
        assert ptr_b in xfm._session_ctx_keepalive
        assert ptr_a not in xfm._session_ctx_keepalive

        # Multi-tensor ("ptr", ((p1,...),(p2,...)), idx) keepalive retention on will_reopen=True
        t1 = torch.randn(1, 4, 64)
        t2 = torch.randn(1, 4, 64)
        stale_t = torch.randn(1, 4, 64)
        p1, p2, p_stale = int(t1.data_ptr()), int(t2.data_ptr()), int(stale_t.data_ptr())
        xfm._session_ctx_keepalive = {p1: t1, p2: t2, p_stale: stale_t}
        opts_multi: dict[str, Any] = {}
        xfm._pack_cfg_parallel_b2(
            c0=t1,
            c1=t2,
            sig0_id=("ptr", ((p1, 0, (1, 4, 64), "f32"),), 0),
            sig1_id=("ptr", ((p2, 0, (1, 4, 64), "f32"),), 1),
            sigma=0.99,
            opts=opts_multi,
            geometry_key=("changed_geom_1",),
        )
        assert p1 in xfm._session_ctx_keepalive
        assert p2 in xfm._session_ctx_keepalive
        assert p_stale not in xfm._session_ctx_keepalive

        # "val" fallback clears stale keepalive on will_reopen=True
        xfm._session_ctx_keepalive = {p1: t1, p_stale: stale_t}
        opts_val: dict[str, Any] = {}
        xfm._pack_cfg_parallel_b2(
            c0=t1,
            c1=t2,
            sig0_id=("val", b"aaa"),
            sig1_id=("val", b"bbb"),
            sigma=0.99,
            opts=opts_val,
            geometry_key=("changed_geom_2",),
        )
        assert xfm._session_ctx_keepalive == {}
    finally:
        xfm.close()

    # 2. moss_image.py _normalize_step_bias_tensor: exact non-zero cropped [8, 4] + 5 negative checks
    raw_bias = torch.arange(1, 21, dtype=torch.float32).reshape(2, 10) * 0.25
    normed = moss_mod._normalize_step_bias_tensor(
        raw_bias,
        seq_lens=[8, 4],
        batch=2,
        padded_seq_len=10,
    )
    assert len(normed) == 2
    assert len(normed[0][0]) == 8 and normed[0][0] == pytest.approx(raw_bias[0, :8].tolist())
    assert len(normed[1][0]) == 4 and normed[1][0] == pytest.approx(raw_bias[1, :4].tolist())

    # Negative: padded_seq_len=None (no encoder_attention_mask) with s_len != txt_len -> ValueError
    with pytest.raises(ValueError, match="length"):
        moss_mod._normalize_step_bias_tensor(raw_bias, seq_lens=[8, 4], batch=2, padded_seq_len=None)
    # Negative: padded_seq_len mismatch (s_len=10 != padded_seq_len=12) -> ValueError
    with pytest.raises(ValueError, match="length"):
        moss_mod._normalize_step_bias_tensor(raw_bias, seq_lens=[8, 4], batch=2, padded_seq_len=12)
    # Negative: txt_len > s_len ([12, 4] with padded_seq_len=10) -> ValueError
    with pytest.raises(ValueError, match="length"):
        moss_mod._normalize_step_bias_tensor(raw_bias, seq_lens=[12, 4], batch=2, padded_seq_len=10)
    # Negative: txt_len < 1 ([0, 4] with padded_seq_len=10) -> ValueError
    with pytest.raises(ValueError, match="length"):
        moss_mod._normalize_step_bias_tensor(raw_bias, seq_lens=[0, 4], batch=2, padded_seq_len=10)
    # Negative: masked tail containing NaN or Inf -> ValueError
    for bad_tail in (float("nan"), float("inf")):
        bad_b = raw_bias.clone()
        bad_b[1, 9] = bad_tail
        with pytest.raises(ValueError, match="NaN or Inf"):
            moss_mod._normalize_step_bias_tensor(bad_b, seq_lens=[8, 4], batch=2, padded_seq_len=10)

    # 3. zimage.py: (x_list, None, cap_list) & missing args raise ValueError (NOT TypeError), plus boundary with both
    lib_z = FakeQFLib(engine_version=(0, 0, 30))
    zm = zimg_mod.QuantFuncZImageTransformer2DModel.from_pretrained(
        ckpts["zimage"], lib=lib_z, torch_dtype=torch.float32
    )
    try:
        x_list = [torch.randn(16, 1, 4, 4)]
        cap_list = [torch.randn(5, 2560)]
        t_ok = torch.tensor([0.5])

        with pytest.raises(ValueError, match="requires \\(x_list, t, cap_feats\\)"):
            zm(x_list, None, cap_list)
        with pytest.raises(ValueError, match="requires \\(x_list, t, cap_feats\\)"):
            zm(x_list, cap_feats=cap_list)
        with pytest.raises(ValueError, match="requires \\(x_list, t, cap_feats\\)"):
            zm(x_list, t_ok)

        # Boundary: both positional encoder_hidden_states (t) and timestep supplied alongside cap_feats -> succeeds cleanly
        out_z = zm(x_list, t_ok, timestep=torch.tensor([0.25]), cap_feats=cap_list, return_dict=False)
        assert isinstance(out_z, tuple) and len(out_z[0]) == 1
    finally:
        zm.close()

    # 4. All 4 subclasses preserve_cursor=True keeps non-zero tracker.step_cursor, preserve_cursor=False resets to 0
    h3_ckpt = _write_mini_st(tmp_path / "h3_pc.safetensors", {"t.weight": ("F32", [2, 2])}, nonzero_f32=True)
    subclass_models = [
        h3_mod.QuantFuncMiniMaxH3Transformer3DModel.from_pretrained(
            h3_ckpt, lib=FakeQFLib(engine_version=(0, 0, 30)), config=h3_cfg, torch_dtype=torch.float32
        ),
        h3i_mod.QuantFuncMiniMaxH3ImageTransformer2DModel.from_pretrained(
            ckpts["minimax_h3_image"],
            lib=FakeQFLib(engine_version=(0, 0, 30)),
            config={
                "in_channels": 24,
                "text_dim": 64,
                "patch_size": [1, 2, 2],
                "spatial_compression": 16,
                "pdd_steps": 1,
                "pdd_sigmas": [1.0, 0.0],
            },
            torch_dtype=torch.float32,
        ),
        ltx_mod.QuantFuncLTX25Transformer3DModel.from_pretrained(
            ltx_ckpt, lib=FakeQFLib(engine_version=(0, 0, 30)), config=ltx_cfg, torch_dtype=torch.float32
        ),
        qi21_mod.QuantFuncQwenImage21Transformer2DModel.from_pretrained(
            ckpts["qwenimage21"], lib=FakeQFLib(engine_version=(0, 0, 30)), torch_dtype=torch.float32
        ),
    ]
    try:
        for mdl in subclass_models:
            mdl._handle.session_begin(64, 64, 4, (1, 16, 64), 0)
            mdl._session_tracker._session_open = True
            mdl._session_tracker.set_step_cursor(5)
            was_open, ok = mdl._end_session_if_open(preserve_cursor=True)
            assert was_open is True and ok is True
            assert mdl._session_tracker.step_cursor == 5

            mdl._handle.session_begin(64, 64, 4, (1, 16, 64), 0)
            mdl._session_tracker._session_open = True
            mdl._session_tracker.set_step_cursor(5)
            was_open2, ok2 = mdl._end_session_if_open(preserve_cursor=False)
            assert was_open2 is True and ok2 is True
            assert mdl._session_tracker.step_cursor == 0
    finally:
        for mdl in subclass_models:
            mdl.close()


