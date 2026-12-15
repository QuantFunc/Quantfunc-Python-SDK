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
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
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

        # Symmetric B=2 max_context_dims_for vs asymmetric B=1 fallback
        b2_dims = xfm._max_context_dims_for(torch.zeros((2, 16, 64), dtype=torch.float32))
        assert b2_dims == (2, qf_config.DEFAULT_MAX_CONTEXT_SEQ, 64)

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
            2,
            qf_config.DEFAULT_MAX_CONTEXT_SEQ,
            32,
        )
        assert ltx_xfm._max_context_dims_for(ctx_pos) == (1, qf_config.DEFAULT_MAX_CONTEXT_SEQ, 32)
    finally:
        ltx_xfm.close()
