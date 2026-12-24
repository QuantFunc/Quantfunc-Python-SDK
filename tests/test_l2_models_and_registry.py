"""L2 model adapter, registry/Auto factory, accelerate offload, and M3 mutation tests (Tests 19-25).

Pure-CPU only (CUDA_VISIBLE_DEVICES=""); exercises FakeQFLib end-to-end across all 4 models.
"""

from __future__ import annotations

import ctypes
import gc
import inspect
import json
import logging
import struct
import warnings
from pathlib import Path
from typing import Any

import pytest
import torch
from conftest import FakeQFLib

from quantfunc.core import checkpoint
from quantfunc.core.config import WIRE_QUALITY_RATIO_KEY
from quantfunc.core.registry import register_model, unregister_model
from quantfunc.core.session import StagedSchedule
from quantfunc.core.sol import SolConfig
from quantfunc.models import (
    AutoQuantFuncTransformer,
    QuantFuncBaseTransformer,
    QuantFuncKrea2Transformer2DModel,
    QuantFuncLTX25Transformer3DModel,
    QuantFuncMiniMaxH3Transformer3DModel,
    QuantFuncQwenImage21Transformer2DModel,
    Transformer2DModelOutput,
    restore_frozen_audio,
)
from quantfunc.native.capi import QF_MAX_STEP_REF_AREA, QF_MAX_STEP_REFS, QF_UINT64_MAX
from quantfunc.native.errors import InvalidArgError, OutOfMemoryError, UnsupportedError


def _write_safetensors(path: Path, tensors: dict[str, tuple[list[int], str, bytes]], metadata: dict[str, str] | None = None) -> Path:
    """Write a minimal valid safetensors file using stdlib only."""
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = dict(metadata)
    payload = bytearray()
    offset = 0
    for name, (shape, dtype, raw) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(raw)]}
        payload.extend(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        fh.write(bytes(payload))
    return path


def _make_dummy_lora(path: Path) -> Path:
    raw = struct.pack("<4f", 0.1, 0.2, 0.3, 0.4)
    return _write_safetensors(
        path,
        {
            "transformer_blocks.0.attn.to_q.lora_A.weight": ([2, 2], "F32", raw),
            "transformer_blocks.0.attn.to_q.lora_B.weight": ([2, 2], "F32", raw),
        },
    )


def _make_dummy_checkpoint(path: Path, *, tensor_keys: list[str] | None = None, metadata: dict[str, str] | None = None) -> Path:
    keys = tensor_keys or ["transformer_blocks.0.attn.to_q.weight"]
    raw = struct.pack("<2f", 1.0, 2.0)
    return _write_safetensors(path, {k: ([1, 2], "F32", raw) for k in keys}, metadata=metadata)


# ── Test 19: QuantFuncBaseTransformer lifecycle, meta dtype-only, cross-GPU & Auto ──


def test_base_transformer_lifecycle_meta_dtype_and_cross_gpu(tmp_path: Path) -> None:
    lib = FakeQFLib()
    ckpt = _make_dummy_checkpoint(tmp_path / "krea2-quantfunc-int4.safetensors")
    lora_file = _make_dummy_lora(tmp_path / "style-lora.safetensors")

    m = QuantFuncKrea2Transformer2DModel.from_pretrained(ckpt, lib=lib, torch_dtype=torch.float32)
    m_single = QuantFuncKrea2Transformer2DModel.from_single_file(ckpt, lib=lib, torch_dtype=torch.float32)
    try:
        # 0-byte parameter anchor
        params = list(m.parameters())
        assert len(params) == 1
        assert params[0].numel() == 0
        assert m.dtype == torch.float32
        assert m_single.config.in_channels == m.config.in_channels

        # set_default_steps propagation & validation
        m.set_default_steps(16)
        assert m._session_tracker.default_steps == 16
        with pytest.raises(ValueError):
            m.set_default_steps(0)
        with pytest.raises(ValueError):
            m.set_default_steps(-4)
        with pytest.raises(ValueError):
            m.set_default_steps(True)  # type: ignore[arg-type]

        # estimate_vram & resident_vram_bytes
        est = m.estimate_vram()
        assert est.resident_weight_bytes == lib.estimate_resident_bytes
        assert m.resident_vram_bytes() == lib.initial_resident_bytes

        # load_lora_adapter must fail with clear NotImplementedError pointing to load_lora
        with pytest.raises(NotImplementedError, match="load_lora"):
            m.load_lora_adapter("some/repo")

        # Load a LoRA and verify step uses set_default_steps(16)
        m.load_lora(lora_file, scale=0.75)
        assert len(lib.loras_history) == 1
        assert lib.loras_history[-1][0]["scale"] == pytest.approx(0.75)

        x = torch.randn(1, 64, 2, 2, dtype=torch.float32)
        ctx = torch.randn(1, 4, 2560, dtype=torch.float32)
        out = m(x, encoder_hidden_states=ctx, timestep=0.5)
        assert isinstance(out, Transformer2DModelOutput)
        assert lib.sessions[-1]["num_steps"] == 16
        assert not lib.sessions[-1]["ended"]

        # to("cpu") closes active session and calls unload_vram(QF_UINT64_MAX)
        m.to("cpu")
        assert lib.sessions[-1]["ended"] is True
        assert lib.unloads[-1] == QF_UINT64_MAX

        # to("cuda:1") destroys old handle and recreates on device_id=1 while re-applying active LoRAs
        old_hid = lib.created_configs[0]["handle_id"]
        m.to("cuda:1")
        assert old_hid in lib.destroyed
        assert lib.created_configs[-1]["device_id"] == 1
        assert len(lib.loras_history) >= 2
        assert lib.loras_history[-1][0]["scale"] == pytest.approx(0.75)
        assert m.device == torch.device("cuda:1")

        # Meta anchor + _hf_hook(execution_device="cuda:0"): dtype-only .to(torch.bfloat16) keeps meta
        class _FakeHook:
            execution_device = "cuda:0"

        m.to("meta")
        m._hf_hook = _FakeHook()
        assert m._qf_device_anchor.device.type == "meta"
        assert m.device == torch.device("cuda:0")

        m.to(torch.bfloat16)
        assert m._qf_device_anchor.device.type == "meta"
        assert m.dtype == torch.bfloat16
        assert m.device == torch.device("cuda:0")

        # AutoQuantFuncTransformer resolves built-in model + 5th user-registered custom model
        auto_krea = AutoQuantFuncTransformer.from_single_file(ckpt, lib=lib)
        assert isinstance(auto_krea, QuantFuncKrea2Transformer2DModel)
        auto_krea.close()

        custom_cfg_path = tmp_path / "custom_v5_config.json"
        custom_cfg_path.write_text(json.dumps({"in_channels": 32, "_class_name": "CustomV5Transformer"}), encoding="utf-8")
        custom_ckpt = _make_dummy_checkpoint(tmp_path / "custom_v5_model.safetensors")

        @register_model(
            arch="custom_v5",
            transformer_classes=("CustomV5Transformer",),
            file_hints=("*custom_v5*",),
            default_config_path=custom_cfg_path,
            engine_arch="auto",
        )
        class _CustomV5Transformer(QuantFuncBaseTransformer):
            model_arch = "custom_v5"

        try:
            custom_inst = AutoQuantFuncTransformer.from_pretrained(custom_ckpt, lib=lib)
            assert isinstance(custom_inst, _CustomV5Transformer)
            assert custom_inst.config.in_channels == 32
            assert lib.created_configs[-1]["model_arch"] == "auto"
            custom_inst.close()
        finally:
            unregister_model("custom_v5")
    finally:
        m.close()
        m_single.close()


def test_from_pretrained_default_auto_install_false(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Track D5 S04 + M-S1: All model classes default to auto_install=False; explicit True warns."""
    import importlib
    import pkgutil
    import warnings

    import quantfunc.models as models_pkg
    import quantfunc.models.base as base_mod
    from quantfunc.core import registry as reg_mod
    from quantfunc.models.auto import _ensure_builtin_models_registered

    _ensure_builtin_models_registered()

    # Check QuantFuncBaseTransformer + all registered model classes + every module in quantfunc.models
    sig = inspect.signature(QuantFuncBaseTransformer.from_pretrained)
    assert sig.parameters["auto_install"].default is False

    checked_classes: set[type[Any]] = set()
    for arch in reg_mod.list_registered_models():
        cls = reg_mod.get_model_class(arch)
        checked_classes.add(cls)
        for meth_name in ("from_pretrained", "from_single_file"):
            meth = getattr(cls, meth_name, None)
            if meth is not None:
                msig = inspect.signature(meth)
                if "auto_install" in msig.parameters:
                    assert msig.parameters["auto_install"].default is False, (
                        f"{cls.__name__}.{meth_name} default auto_install must be False"
                    )
    assert len(checked_classes) >= 13

    for mod_info in pkgutil.iter_modules(models_pkg.__path__):
        mod = importlib.import_module(f"quantfunc.models.{mod_info.name}")
        for attr_name in dir(mod):
            obj = getattr(mod, attr_name)
            if isinstance(obj, type):
                for meth_name in ("from_pretrained", "from_single_file"):
                    meth = getattr(obj, meth_name, None)
                    if callable(meth):
                        try:
                            msig = inspect.signature(meth)
                        except (TypeError, ValueError):
                            continue
                        if "auto_install" in msig.parameters:
                            assert msig.parameters["auto_install"].default is False, (
                                f"{mod_info.name}.{obj.__name__}.{meth_name} default auto_install must be False"
                            )
            elif callable(obj) and getattr(obj, "__module__", "") == mod.__name__:
                try:
                    fsig = inspect.signature(obj)
                except (TypeError, ValueError):
                    continue
                if "auto_install" in fsig.parameters:
                    assert fsig.parameters["auto_install"].default is False, (
                        f"{mod_info.name}.{attr_name} default auto_install must be False"
                    )

    # Also verify QwenImagePipeline routes to qwen_image, while QwenImage21Pipeline routes to qwenimage21
    assert reg_mod.get_model_class("qwen_image").__name__ == "QuantFuncQwenImageTransformer2DModel"
    assert reg_mod.get_model_class("qwenimage21").__name__ == "QuantFuncQwenImage21Transformer2DModel"
    qwen_dir = tmp_path / "qwen_60l_route"
    qwen_dir.mkdir()
    (qwen_dir / "model_index.json").write_text(json.dumps({"_class_name": "QwenImagePipeline"}), encoding="utf-8")
    assert reg_mod.detect_model_arch(qwen_dir) == "qwen_image"
    qwen21_dir = tmp_path / "qwen21_route"
    qwen21_dir.mkdir()
    (qwen21_dir / "model_index.json").write_text(json.dumps({"_class_name": "QwenImage21Pipeline"}), encoding="utf-8")
    assert reg_mod.detect_model_arch(qwen21_dir) == "qwenimage21"

    lib = FakeQFLib()
    calls: list[dict[str, Any]] = []

    def _spy_load_lib(*, device_id: int = 0, so_path: str | None = None, auto_install: bool = False) -> FakeQFLib:
        calls.append({"device_id": device_id, "so_path": so_path, "auto_install": auto_install})
        return lib

    monkeypatch.setattr(base_mod, "load_lib", _spy_load_lib)
    ckpt = _make_dummy_checkpoint(tmp_path / "krea2-quantfunc-int4.safetensors")

    m_default = QuantFuncKrea2Transformer2DModel.from_pretrained(ckpt, torch_dtype=torch.float32)
    m_single = QuantFuncKrea2Transformer2DModel.from_single_file(ckpt, torch_dtype=torch.float32)
    with warnings.catch_warnings(record=True):
        m_opt_in = QuantFuncKrea2Transformer2DModel.from_pretrained(ckpt, auto_install=True, torch_dtype=torch.float32)
    try:
        assert [c["auto_install"] for c in calls] == [False, False, True]
    finally:
        m_default.close()
        m_single.close()
        m_opt_in.close()


def test_timestep_normalization_flowmatch_cursor_and_minimax_scale(tmp_path: Path) -> None:
    # 1. FlowMatchEulerDiscreteScheduler 4-step [1000.0, 667.0, 334.0, 1.0] -> [1.0, 0.667, 0.334, 0.001]
    #    with step_index = [0, 1, 2, 3] in BOTH Tier 1 and Tier 2, plus 2-step & single-step!
    lib = FakeQFLib()
    ckpt = _make_dummy_checkpoint(tmp_path / "krea2-quantfunc-int4.safetensors")
    mk = QuantFuncKrea2Transformer2DModel.from_pretrained(ckpt, lib=lib, torch_dtype=torch.float32)
    try:
        x = torch.randn(1, 64, 2, 2, dtype=torch.float32)
        ctx = torch.randn(1, 4, 2560, dtype=torch.float32)

        # Tier 1: FlowMatch 4-step schedule
        mk.set_staged_schedule(
            StagedSchedule(
                sigmas=(1.0, 0.667, 0.334, 0.001, 0.0),
                num_steps=4,
                timestep_scale=1000.0,
                use_cursor_indexing=False,
            )
        )
        for t_val in (1000.0, 667.0, 334.0, 1.0):
            mk(x, encoder_hidden_states=ctx, timestep=t_val)
        assert len(lib.sessions) == 1
        assert [s["sigma"] for s in lib.steps] == pytest.approx([1.0, 0.667, 0.334, 0.001])
        assert [s["step_index"] for s in lib.steps] == [0, 1, 2, 3]

        # Tier 1 single-step timestep=1.0 with sched_scale=1000.0 -> 0.001
        mk.end_session_if_open()
        lib.steps.clear()
        mk.set_staged_schedule(
            StagedSchedule(sigmas=(0.001, 0.0), num_steps=1, timestep_scale=1000.0)
        )
        mk(x, encoder_hidden_states=ctx, timestep=1.0)
        assert lib.steps[-1]["sigma"] == pytest.approx(0.001)
        assert lib.steps[-1]["step_index"] == 0

        # Tier 2 (no staged schedule): 4-step [1000.0, 667.0, 334.0, 1.0] & 2-step [1000.0, 1.0]
        mk.set_staged_schedule(None)
        mk.end_session_if_open()
        lib.sessions.clear()
        lib.steps.clear()
        for t_val in (1000.0, 667.0, 334.0, 1.0):
            mk(x, encoder_hidden_states=ctx, timestep=t_val)
        assert len(lib.sessions) == 1
        assert [s["sigma"] for s in lib.steps] == pytest.approx([1.0, 0.667, 0.334, 0.001])
        assert [s["step_index"] for s in lib.steps] == [0, 1, 2, 3]

        mk.end_session_if_open()
        lib.sessions.clear()
        lib.steps.clear()
        for t_val in (1000.0, 1.0):
            mk(x, encoder_hidden_states=ctx, timestep=t_val)
        assert len(lib.sessions) == 1
        assert [s["sigma"] for s in lib.steps] == pytest.approx([1.0, 0.001])
        assert [s["step_index"] for s in lib.steps] == [0, 1]

        # Tier 1 set_hook_step_cursor delegation for DDIM (empty sigmas) & Heun (EDM sigmas)
        mk.end_session_if_open()
        lib.sessions.clear()
        lib.steps.clear()
        mk.set_staged_schedule(
            StagedSchedule(
                sigmas=(25.146, 4.496, 4.496, 1.214, 1.214, 0.029, 0.029, 0.0),
                num_steps=7,
                timestep_scale=1000.0,
                use_cursor_indexing=True,
            )
        )
        for idx, t_val in enumerate((999.0, 666.0, 666.0, 333.0, 333.0, 0.0, 0.0)):
            mk.set_hook_step_cursor(idx)
            mk(x, encoder_hidden_states=ctx, timestep=t_val)
        assert len(lib.sessions) == 1
        assert [s["step_index"] for s in lib.steps] == [0, 1, 2, 3, 4, 5, 6]

        # Tier-3 SamplingSession exit resets scaled-timestep tracking for subsequent [0, 1] calls
        mk.set_staged_schedule(None)
        mk.end_session_if_open()
        lib.steps.clear()
        with mk.sampling_session(width=256, height=256, num_steps=2, max_context_dims=(1, 64, 2560)):
            mk(x, encoder_hidden_states=ctx, timestep=1000.0)
            mk(x, encoder_hidden_states=ctx, timestep=1.0)
        assert [s["sigma"] for s in lib.steps] == pytest.approx([1.0, 0.001])
        # After SamplingSession closes, fresh [0, 1] scale call with timestep=1.0 MUST stay 1.0
        lib.steps.clear()
        mk(x, encoder_hidden_states=ctx, timestep=1.0)
        assert lib.steps[-1]["sigma"] == pytest.approx(1.0)

        # Negative / non-finite sigma still rejected
        for bad_t in (-0.1, float("nan"), float("inf")):
            with pytest.raises(ValueError):
                mk(x, encoder_hidden_states=ctx, timestep=bad_t)
    finally:
        mk.close()

    # 2. MiniMax-H3 [0, 1] timestep scale: t=1.0 MUST stay 1.0 (never divided to 0.001)!
    lib_h3 = FakeQFLib(echo_scale=1.0)
    ckpt_h3 = _make_dummy_checkpoint(tmp_path / "minimax-h3-scale.safetensors")
    mh = QuantFuncMiniMaxH3Transformer3DModel.from_pretrained(ckpt_h3, lib=lib_h3, torch_dtype=torch.float32)
    try:
        vh = torch.ones(1, 24, 2, 4, 4, dtype=torch.float32)
        ch = torch.randn(1, 4, 5120, dtype=torch.float32)

        # Tier 2: data_direction=True -> t=1.0 stays 1.0 so engine sigma = 1.0 - 1.0 = 0.0
        mh(vh, encoder_hidden_states=ch, timestep=1.0)
        assert lib_h3.steps[-1]["sigma"] == pytest.approx(0.0)
        mh.end_session_if_open()

        # data_direction=False + StagedSchedule(timestep_scale=1.0): [1.0, 0.75, 0.5, 0.0] stays exact
        mh.set_staged_schedule(
            StagedSchedule(sigmas=(1.0, 0.75, 0.5, 0.0), num_steps=4, timestep_scale=1.0)
        )
        lib_h3.steps.clear()
        for tv in (1.0, 0.75, 0.5, 0.0):
            mh(vh, encoder_hidden_states=ch, timestep=tv, data_direction=False)
        assert [s["sigma"] for s in lib_h3.steps] == pytest.approx([1.0, 0.75, 0.5, 0.0])
        assert [s["step_index"] for s in lib_h3.steps] == [0, 1, 2, 3]
    finally:
        mh.close()


# ── Test 20: Real accelerate SequentialHook + AlignDevicesHook + meta .to() ──


def test_accelerate_sequential_offload_and_meta_to(tmp_path: Path) -> None:
    accelerate_hooks = pytest.importorskip("accelerate.hooks")
    SequentialHook = accelerate_hooks.SequentialHook
    AlignDevicesHook = accelerate_hooks.AlignDevicesHook
    add_hook_to_module = accelerate_hooks.add_hook_to_module

    lib = FakeQFLib()
    ckpt = _make_dummy_checkpoint(tmp_path / "krea2-quantfunc-int4.safetensors")
    m = QuantFuncKrea2Transformer2DModel.from_pretrained(ckpt, lib=lib, torch_dtype=torch.bfloat16)
    try:
        seq_hook = SequentialHook(AlignDevicesHook(execution_device="cuda:0", offload=True))
        add_hook_to_module(m, seq_hook)

        # Anchor was moved to meta by AlignDevicesHook(offload=True), yet m.device resolves cuda:0
        assert m._qf_device_anchor.device.type == "meta"
        assert m.device == torch.device("cuda:0")

        # Pure dtype cast on meta keeps anchor on meta and avoids NotImplementedError
        m.to(torch.float16)
        assert m._qf_device_anchor.device.type == "meta"
        assert m.dtype == torch.float16
        assert m.device == torch.device("cuda:0")

        # Cycle-guard check on recursive hook traversal
        class _CyclicHook:
            def __init__(self) -> None:
                self.hooks: list[Any] = [self]

        orig_hook = m._hf_hook
        m._hf_hook = _CyclicHook()
        assert m.device.type != "meta"
        m._hf_hook = orig_hook

        # Transition from meta -> cpu -> cuda:0 without raising "Cannot copy out of meta tensor"
        m.to("cpu")
        assert m._qf_device_anchor.device.type == "cpu"
        assert m.device == torch.device("cpu")

        m.to("cuda:0")
        assert m.device == torch.device("cuda:0")
    finally:
        m.close()


# ── Test 21: Krea-2 4D RoPE, middle-padded mask compression & dynamic config ──


def test_krea2_4d_rope_middle_pad_mask_and_dynamic_config(tmp_path: Path) -> None:
    lib = FakeQFLib()
    captured_ctx_values: list[torch.Tensor] = []
    orig_step = lib.qf_xfm_step._fn

    def _spy_step(session: Any, params_ptr: Any) -> int:
        params = params_ptr._obj if hasattr(params_ptr, "_obj") else params_ptr.contents
        c_dims = [int(params.context_dims[i]) for i in range(3)]
        n_elems = c_dims[0] * c_dims[1] * c_dims[2]
        raw = ctypes.string_at(int(params.context), n_elems * 4)
        vals = torch.tensor(struct.unpack(f"<{n_elems}f", raw), dtype=torch.float32).reshape(*c_dims)
        captured_ctx_values.append(vals)
        return orig_step(session, params_ptr)

    lib.qf_xfm_step._fn = _spy_step

    ckpt = _make_dummy_checkpoint(tmp_path / "krea2-quantfunc-int4.safetensors")
    m = QuantFuncKrea2Transformer2DModel.from_pretrained(ckpt, lib=lib, torch_dtype=torch.float32)
    try:
        # 1. 3D [1, N=6, 64] + position_ids (grid 2x3, permuted) -> FakeQFLib MUST see 4D [1, 64, 2, 3]
        x3d = torch.arange(1 * 6 * 64, dtype=torch.float32).reshape(1, 6, 64)
        pos_ids = torch.tensor(
            [[0, 0, 0], [0, 0, 2], [0, 0, 1], [0, 1, 0], [0, 1, 1], [0, 1, 2]],
            dtype=torch.long,
        )
        # 4D multi-tap context [1, S=5, L=12, D=2560] with middle-padded mask [1, 1, 0, 0, 1]
        ctx_4d = torch.zeros(1, 5, 12, 2560, dtype=torch.float32)
        for tok_idx in range(5):
            ctx_4d[:, tok_idx, :, :] = float(tok_idx + 10)
        mask = torch.tensor([[1, 1, 0, 0, 1]], dtype=torch.long)

        out_3d = m(
            x3d,
            encoder_hidden_states=ctx_4d,
            encoder_attention_mask=mask,
            position_ids=pos_ids,
            timestep=750.0,
        )
        assert isinstance(out_3d, Transformer2DModelOutput)
        assert tuple(out_3d.sample.shape) == (1, 6, 64)
        assert torch.allclose(out_3d.sample, x3d)

        last_step = lib.steps[-1]
        assert last_step["dims"] == [1, 64, 2, 3]  # Strictly 4D, never 3D
        assert last_step["context_dims"] == [1, 3, 12 * 2560]  # Compressed S_valid == 3
        assert last_step["sigma"] == pytest.approx(0.75)  # Normalized from 750.0
        assert lib.sessions[-1]["options"][WIRE_QUALITY_RATIO_KEY] == pytest.approx(0.80)

        # Verify exact preserved tokens [0, 1, 4] (values 10.0, 11.0, 14.0)
        sent_ctx = captured_ctx_values[-1]
        assert tuple(sent_ctx.shape) == (1, 3, 12 * 2560)
        assert sent_ctx[0, 0, 0].item() == pytest.approx(10.0)
        assert sent_ctx[0, 1, 0].item() == pytest.approx(11.0)
        assert sent_ctx[0, 2, 0].item() == pytest.approx(14.0)

        # 2. 4D unpatched [1, 16, 4, 6] passthrough + quality_enhance=True -> 1.0
        m.set_quality_enhance(True)
        x4d_unpatched = torch.randn(1, 16, 4, 6, dtype=torch.float32)
        out_unpatched = m(x4d_unpatched, encoder_hidden_states=ctx_4d[:, :3], timestep=0.5, return_dict=False)
        assert isinstance(out_unpatched, tuple) and tuple(out_unpatched[0].shape) == (1, 16, 4, 6)
        assert lib.steps[-1]["dims"] == [1, 16, 4, 6]
        assert lib.sessions[-1]["options"][WIRE_QUALITY_RATIO_KEY] == pytest.approx(1.0)

        # 3. Negative masks: all-zero mask & unequal batch valid counts fail closed
        with pytest.raises(ValueError, match="zero valid"):
            m(x4d_unpatched, encoder_hidden_states=ctx_4d[:, :3], encoder_attention_mask=torch.zeros(1, 3), timestep=0.5)

        x_b2 = torch.randn(2, 16, 4, 4, dtype=torch.float32)
        ctx_b2 = torch.randn(2, 3, 12, 2560, dtype=torch.float32)
        bad_b2_mask = torch.tensor([[1, 1, 0], [1, 0, 0]], dtype=torch.long)
        with pytest.raises(ValueError, match="unequal valid"):
            m(x_b2, encoder_hidden_states=ctx_b2, encoder_attention_mask=bad_b2_mask, timestep=0.5)

        # 4. Reject audio/refs/ControlNet cleanly
        with pytest.raises(ValueError, match="audio_hidden_states"):
            m(x4d_unpatched, encoder_hidden_states=ctx_4d[:, :3], timestep=0.5, audio_hidden_states=torch.zeros(1, 2, 8))
        with pytest.raises(ValueError, match="ref_latents"):
            m(x4d_unpatched, encoder_hidden_states=ctx_4d[:, :3], timestep=0.5, ref_latents=[x4d_unpatched])
        with pytest.raises(ValueError, match="controlnet_block_samples"):
            m(x4d_unpatched, encoder_hidden_states=ctx_4d[:, :3], timestep=0.5, controlnet_block_samples=[x4d_unpatched])
    finally:
        m.close()

    # 5. Custom non-standard config geometry dynamically followed (zero hardcoded geometry)
    custom_cfg = {
        "in_channels": 32,
        "patch_size": 4,
        "num_text_layers": 4,
        "text_hidden_dim": 128,
    }
    m_dyn = QuantFuncKrea2Transformer2DModel.from_pretrained(
        ckpt, lib=lib, config=custom_cfg, torch_dtype=torch.float32
    )
    try:
        # unpatched channels = 32 // (4*4) = 2; 4D [1, 2, 8, 8]
        x_dyn = torch.randn(1, 2, 8, 8, dtype=torch.float32)
        ctx_dyn = torch.randn(1, 5, 4, 128, dtype=torch.float32)
        out_dyn = m_dyn(x_dyn, encoder_hidden_states=ctx_dyn, timestep=0.4)
        assert tuple(out_dyn.sample.shape) == (1, 2, 8, 8)
        assert lib.steps[-1]["dims"] == [1, 2, 8, 8]
        assert lib.steps[-1]["context_dims"] == [1, 5, 512]
    finally:
        m_dyn.close()


# ── Test 22: Qwen-Image-2.1 T2I + step_refs + full-quality guard + split-CFG reopen ──


def test_qwenimage21_refs_quality_law_and_split_cfg_reopen(tmp_path: Path) -> None:
    lib = FakeQFLib()
    ckpt = _make_dummy_checkpoint(tmp_path / "qwen-image-2.1-quantfunc-int4.safetensors")
    m = QuantFuncQwenImage21Transformer2DModel.from_pretrained(ckpt, lib=lib, torch_dtype=torch.float32)
    try:
        x = torch.randn(1, 64, 4, 4, dtype=torch.float32)
        ctx_pos = torch.ones(1, 8, 4096, dtype=torch.float32)
        ctx_neg = torch.full((1, 8, 4096), 2.0, dtype=torch.float32)

        # 1. Single-pass T2I (Tier 2) emits 0.85
        m(x, encoder_hidden_states=ctx_pos, timestep=1.0)
        assert lib.sessions[-1]["options"][WIRE_QUALITY_RATIO_KEY] == pytest.approx(0.85)
        assert lib.steps[-1]["kind"] == "step"
        sess_1_id = lib.sessions[-1]["session_id"]

        # 2. Tier-2 sequential split-CFG: second branch at same sigma closes 0.85 session & reopens at 1.0!
        m(x, encoder_hidden_states=ctx_neg, timestep=1.0)
        assert len(lib.sessions) == 2
        assert lib.sessions[0]["session_id"] == sess_1_id
        assert lib.sessions[0]["ended"] is True
        assert lib.sessions[1]["options"][WIRE_QUALITY_RATIO_KEY] == pytest.approx(1.0)

        # Next denoising step stays on the 1.0 session without reopening
        m(x, encoder_hidden_states=ctx_pos, timestep=0.5)
        assert len(lib.sessions) == 2
        assert lib.sessions[1]["options"][WIRE_QUALITY_RATIO_KEY] == pytest.approx(1.0)
        m.end_session_if_open()

        # 3. Tier-1 StagedSchedule(do_cfg=True) emits 1.0 immediately on first session_begin
        m.set_staged_schedule(StagedSchedule(sigmas=(1.0, 0.5, 0.0), num_steps=2, guidance_scale=4.0, do_cfg=True))
        m(x, encoder_hidden_states=ctx_pos, timestep=1.0)
        assert lib.sessions[-1]["options"][WIRE_QUALITY_RATIO_KEY] == pytest.approx(1.0)
        m.set_staged_schedule(None)
        m.end_session_if_open()

        # 4. batch > 1 emits 1.0 even with quality_enhance=False
        x_b2 = torch.randn(2, 64, 4, 4, dtype=torch.float32)
        ctx_b2 = torch.randn(2, 8, 4096, dtype=torch.float32)
        m(x_b2, encoder_hidden_states=ctx_b2, timestep=0.8)
        assert lib.sessions[-1]["options"][WIRE_QUALITY_RATIO_KEY] == pytest.approx(1.0)
        m.end_session_if_open()

        # 5. Explicit ref_latents + image_slots -> qf_xfm_step_refs & ratio 1.0
        ref1 = torch.randn(1, 64, 2, 3, dtype=torch.float32)
        ref2 = torch.randn(1, 64, 3, 2, dtype=torch.float32)
        out_edit = m(x, encoder_hidden_states=ctx_pos, timestep=0.9, ref_latents=[ref1, ref2], image_slots=[2, 6])
        assert tuple(out_edit.sample.shape) == (1, 64, 4, 4)
        assert lib.sessions[-1]["options"][WIRE_QUALITY_RATIO_KEY] == pytest.approx(1.0)
        assert lib.steps[-1]["kind"] == "step_refs"
        assert lib.steps[-1]["num_refs"] == 2
        assert lib.steps[-1]["ref_dims"] == [[1, 64, 2, 3], [1, 64, 3, 2]]
        assert lib.steps[-1]["image_slots"] == [2, 6]
        m.end_session_if_open()

        # 6. QwenImageEditPipeline concatenated 3D hidden_states + img_shapes
        target_3d = torch.randn(1, 16, 64, dtype=torch.float32)
        ref_3d = torch.randn(1, 6, 64, dtype=torch.float32)
        concat_in = torch.cat([target_3d, ref_3d], dim=1)
        out_concat = m(
            concat_in,
            encoder_hidden_states=ctx_pos,
            timestep=0.7,
            img_shapes=[[(1, 4, 4), (1, 2, 3)]],
        )
        assert tuple(out_concat.sample.shape) == (1, 22, 64)
        assert torch.allclose(out_concat.sample[:, :16, :], target_3d)
        assert torch.all(out_concat.sample[:, 16:, :] == 0)
        assert lib.steps[-1]["kind"] == "step_refs"
        assert lib.steps[-1]["ref_dims"] == [[1, 64, 2, 3]]
        assert lib.sessions[-1]["options"][WIRE_QUALITY_RATIO_KEY] == pytest.approx(1.0)

        # 7. Fail-closed validations: >16 refs, area > 2^24, slot length mismatch, decreasing slots
        too_many_refs = [ref1] * (QF_MAX_STEP_REFS + 1)
        with pytest.raises(ValueError, match=str(QF_MAX_STEP_REFS)):
            m(x, encoder_hidden_states=ctx_pos, timestep=0.5, ref_latents=too_many_refs)

        # Zero-RAM strided view exceeding QF_MAX_STEP_REF_AREA (4097 * 4097 > 2^24)
        huge_ref = torch.zeros((1, 1, 1, 1), dtype=torch.float32).expand(1, 64, 4097, 4097)
        assert 4097 * 4097 > QF_MAX_STEP_REF_AREA
        with pytest.raises(ValueError, match="area"):
            m(x, encoder_hidden_states=ctx_pos, timestep=0.5, ref_latents=[huge_ref])

        with pytest.raises(ValueError, match="image_slots length"):
            m(x, encoder_hidden_states=ctx_pos, timestep=0.5, ref_latents=[ref1, ref2], image_slots=[1])

        with pytest.raises(ValueError, match="non-decreasing"):
            m(x, encoder_hidden_states=ctx_pos, timestep=0.5, ref_latents=[ref1, ref2], image_slots=[5, 2])
    finally:
        m.close()


# ── Test 23: LTX-2.5 connectors, dual ctx, sigma/t norm, I2V, ref_audio, frozen audio, STG ──


def test_ltx25_contracts_stg_guard_and_frozen_audio(tmp_path: Path) -> None:
    lib = FakeQFLib()

    # 1. Connectors auto-discovery: sibling *connector*.safetensors, missing & video-only fail-closed
    bare_dir = tmp_path / "bare"
    bare_ckpt = _make_dummy_checkpoint(bare_dir / "ltx25-quantfunc.safetensors")
    with pytest.raises(RuntimeError, match="connectors_path"):
        QuantFuncLTX25Transformer3DModel.from_pretrained(bare_ckpt, lib=lib, av_unprocessed_ctx=True)

    vid_only_dir = tmp_path / "vid_only"
    vid_only_ckpt = _make_dummy_checkpoint(
        vid_only_dir / "ltx25-quantfunc.safetensors",
        tensor_keys=["model.diffusion_model.video_embeddings_connector.weight"],
    )
    with pytest.raises(RuntimeError, match="audio connector"):
        QuantFuncLTX25Transformer3DModel.from_pretrained(vid_only_ckpt, lib=lib, av_unprocessed_ctx=True)

    sib_dir = tmp_path / "with_sib"
    sib_ckpt = _make_dummy_checkpoint(sib_dir / "ltx25-quantfunc.safetensors")
    sib_conn = _make_dummy_checkpoint(
        sib_dir / "ltx25_embeddings_connector.safetensors",
        tensor_keys=[
            "model.diffusion_model.video_embeddings_connector.proj.weight",
            "model.diffusion_model.audio_embeddings_connector.proj.weight",
        ],
    )
    m = QuantFuncLTX25Transformer3DModel.from_pretrained(sib_ckpt, lib=lib, torch_dtype=torch.float32)
    try:
        assert Path(lib.created_configs[-1]["config"]["connectors_path"]) == sib_conn.resolve()

        # 2. Zero-weight .rope / .audio_rope stubs & CacheMixin compatibility
        assert hasattr(m, "rope") and hasattr(m, "audio_rope")
        assert list(m.rope.parameters()) == []
        assert list(m.audio_rope.parameters()) == []
        assert len(list(m.parameters())) == 1 and next(m.parameters()).numel() == 0
        with m.cache_context("cond"):
            assert m._active_cache_context == "cond"
        assert m._active_cache_context is None

        # 3. Dual av_unprocessed_ctx=False concatenates video + audio embeddings; sigma=750 -> 0.75; ratio=1.0 (ComfyUI parity)
        vid_5d = torch.randn(1, 128, 3, 2, 2, dtype=torch.float32)  # F=3, H=2, W=2 -> N_vid=12
        aud_4d = torch.randn(1, 8, 5, 16, dtype=torch.float32)  # La=5
        v_ctx = torch.randn(1, 6, 4096, dtype=torch.float32)
        a_ctx = torch.randn(1, 6, 2048, dtype=torch.float32)

        v_out, a_out = m(
            vid_5d,
            audio_hidden_states=aud_4d,
            encoder_hidden_states=v_ctx,
            audio_encoder_hidden_states=a_ctx,
            sigma=750.0,
            av_unprocessed_ctx=False,
        )
        assert tuple(v_out.shape) == (1, 128, 3, 2, 2)
        assert tuple(a_out.shape) == (1, 8, 5, 16)
        assert lib.steps[-1]["kind"] == "step_av"
        assert lib.steps[-1]["sigma"] == pytest.approx(0.75)
        assert lib.steps[-1]["context_dims"] == [1, 6, 4096 + 2048]
        assert lib.sessions[-1]["options"]["av_unprocessed_ctx"] is False
        assert lib.sessions[-1]["options"][WIRE_QUALITY_RATIO_KEY] == pytest.approx(1.0)

        # Dual av_unprocessed_ctx=True passes single stream
        m.end_session_if_open()
        raw_ctx = torch.randn(1, 6, 4096, dtype=torch.float32)
        m(
            vid_5d,
            audio_hidden_states=aud_4d,
            encoder_hidden_states=raw_ctx,
            timestep=500.0,
            av_unprocessed_ctx=True,
        )
        assert lib.steps[-1]["sigma"] == pytest.approx(0.50)
        assert lib.steps[-1]["context_dims"] == [1, 6, 4096]
        assert lib.sessions[-1]["options"]["av_unprocessed_ctx"] is True
        m.end_session_if_open()

        # 4. 2D video_timestep -> frame_t_scales & 2D audio_timestep -> audio_frame_t_scales + variance refusals
        vid_t = torch.tensor([[0.0] * 4 + [1000.0] * 4 + [500.0] * 4], dtype=torch.float32)
        aud_t = torch.tensor([[0.0, 0.0, 1000.0, 1000.0, 500.0]], dtype=torch.float32)
        m(
            vid_5d,
            audio_hidden_states=aud_4d,
            encoder_hidden_states=v_ctx,
            audio_encoder_hidden_states=a_ctx,
            timestep=vid_t,
            audio_timestep=aud_t,
        )
        assert lib.sessions[-1]["options"]["frame_t_scales"] == pytest.approx([0.0, 1.0, 0.5])
        assert lib.sessions[-1]["options"]["audio_frame_t_scales"] == pytest.approx([0.0, 0.0, 1.0, 1.0, 0.5])

        # Intra-frame video variance > 1e-4 rejected
        bad_vid_t = torch.tensor([[0.0, 500.0, 0.0, 0.0] + [1000.0] * 8], dtype=torch.float32)
        with pytest.raises(ValueError, match="within latent frame"):
            m(
                vid_5d,
                audio_hidden_states=aud_4d,
                encoder_hidden_states=v_ctx,
                audio_encoder_hidden_states=a_ctx,
                timestep=bad_vid_t,
            )

        # Intra-row audio variance > 1e-4 rejected
        bad_aud_t = torch.ones(1, 5, 4, dtype=torch.float32)
        bad_aud_t[0, 2, 0] = 0.0
        with pytest.raises(ValueError, match="within audio row"):
            m(
                vid_5d,
                audio_hidden_states=aud_4d,
                encoder_hidden_states=v_ctx,
                audio_encoder_hidden_states=a_ctx,
                timestep=0.5,
                audio_timestep=bad_aud_t,
            )

        # 5. ref_audio binding + mid-session mutation fail-closed
        m.end_session_if_open()
        ref_tok = torch.randn(1, 4, 128, dtype=torch.float32)
        m.set_reference_audio(ref_tok)
        m(
            vid_5d,
            audio_hidden_states=aud_4d,
            encoder_hidden_states=v_ctx,
            audio_encoder_hidden_states=a_ctx,
            timestep=0.8,
        )
        assert lib.sessions[-1]["options"]["av_conds"][0]["kind"] == "audio"
        assert lib.steps[-1]["audio_reference_active"] == 1
        assert m._handle.reference_audio_pending() is False

        # Mid-session ref_audio change fails closed via both setter and kwarg
        other_ref = torch.randn(1, 4, 128, dtype=torch.float32)
        with pytest.raises(RuntimeError, match="ref_audio"):
            m.set_reference_audio(other_ref)
        with pytest.raises(RuntimeError, match="ref_audio"):
            m(
                vid_5d,
                audio_hidden_states=aud_4d,
                encoder_hidden_states=v_ctx,
                audio_encoder_hidden_states=a_ctx,
                timestep=0.6,
                ref_audio=other_ref,
            )
        m.end_session_if_open()
        m.set_reference_audio(None)

        # 6. restore_frozen_audio exact latent-level restoration (module fn + method)
        s1_aud = torch.full((1, 8, 5, 16), 3.25, dtype=torch.float32)
        s2_aud = torch.full((1, 8, 5, 16), -7.5, dtype=torch.float32)
        row_mask = torch.tensor([0.0, 0.0, 1.0, 1.0, 0.0], dtype=torch.float32)
        restored = restore_frozen_audio(s2_aud, s1_aud, row_mask)
        restored_method = m.restore_frozen_audio(s2_aud, s1_aud, row_mask)
        assert torch.equal(restored, restored_method)
        assert torch.all(restored[:, :, 0, :] == 3.25)
        assert torch.all(restored[:, :, 1, :] == 3.25)
        assert torch.all(restored[:, :, 2, :] == -7.5)
        assert torch.all(restored[:, :, 3, :] == -7.5)
        assert torch.all(restored[:, :, 4, :] == 3.25)

        # 7. STG / isolate_modalities mid-session guard (fail-closed default, safe reopen when opted in)
        m(
            vid_5d,
            audio_hidden_states=aud_4d,
            encoder_hidden_states=v_ctx,
            audio_encoder_hidden_states=a_ctx,
            timestep=0.9,
            spatio_temporal_guidance_blocks=[28],
        )
        assert lib.sessions[-1]["options"]["stg_blocks"] == [28]
        sessions_before = len(lib.sessions)

        with pytest.raises(RuntimeError, match="allow_stg_session_reset"):
            m(
                vid_5d,
                audio_hidden_states=aud_4d,
                encoder_hidden_states=v_ctx,
                audio_encoder_hidden_states=a_ctx,
                timestep=0.7,
                spatio_temporal_guidance_blocks=[29],
            )
        with pytest.raises(RuntimeError, match="allow_stg_session_reset"):
            m(
                vid_5d,
                audio_hidden_states=aud_4d,
                encoder_hidden_states=v_ctx,
                audio_encoder_hidden_states=a_ctx,
                timestep=0.7,
                spatio_temporal_guidance_blocks=[28],
                isolate_modalities=True,
            )

        m.allow_stg_session_reset = True
        m(
            vid_5d,
            audio_hidden_states=aud_4d,
            encoder_hidden_states=v_ctx,
            audio_encoder_hidden_states=a_ctx,
            timestep=0.7,
            spatio_temporal_guidance_blocks=[29],
            isolate_modalities=True,
        )
        assert len(lib.sessions) == sessions_before + 1
        assert lib.sessions[-2]["ended"] is True
        assert lib.sessions[-1]["options"]["stg_blocks"] == [29]
        assert lib.sessions[-1]["options"]["disable_av_cross_attn"] is True
    finally:
        m.close()


# ── Test 24: MiniMax-H3 1D t, packed rows, sign inversion, denoise_mask & audio_enhance ──


def test_minimax_h3_1d_t_packed_rows_sign_mask_and_conds(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    lib = FakeQFLib(echo_scale=1.0)
    ckpt = _make_dummy_checkpoint(tmp_path / "minimax-h3-quantfunc-int4.safetensors")
    m = QuantFuncMiniMaxH3Transformer3DModel.from_pretrained(ckpt, lib=lib, torch_dtype=torch.float32)
    try:
        # 1. Bind clean AV conditions (keyframes + refs + text_token_tags -> text_vision_row_ranges)
        kf_lat = torch.randn(1, 24, 1, 4, 4, dtype=torch.float32)
        ref_img = torch.randn(1, 24, 4, 4, dtype=torch.float32)
        ref_aud = torch.randn(1, 32, 2, 3, dtype=torch.float32)
        m.set_av_conditions(
            keyframes=[{"latent": kf_lat, "frame_index": 0}],
            refs=[{"kind": "image", "latent": ref_img}, {"kind": "audio", "audio_latent": ref_aud}],
            text_token_tags=[0, 0, 1, 1, 0, 1],
        )

        # 2. Packed (num_cond + num_gen) 3D video + 3D audio + 1D multi-value timestep
        # Frame grid: T_lat=2 -> num_frames=5; lat_h=4, lat_w=4, patch=(1,2,2) -> num_gen_vid = 2*2*2 = 8
        num_cond_vid = 4
        num_gen_vid = 8
        vid_cond = torch.full((1, num_cond_vid, 96), 9.0, dtype=torch.float32)
        vid_gen = torch.arange(1 * num_gen_vid * 96, dtype=torch.float32).reshape(1, num_gen_vid, 96) + 1.0
        vid_packed = torch.cat([vid_cond, vid_gen], dim=1)

        num_cond_aud = 2
        num_gen_aud = 6  # stereo=2 * audio_t=3
        aud_cond = torch.full((1, num_cond_aud, 32), 5.0, dtype=torch.float32)
        aud_gen = torch.arange(1 * num_gen_aud * 32, dtype=torch.float32).reshape(1, num_gen_aud, 32) + 2.0
        aud_packed = torch.cat([aud_cond, aud_gen], dim=1)

        ctx = torch.randn(1, 6, 5120, dtype=torch.float32)
        # 1D timestep slots: [0]=t_video=0.25, [1]=t_audio=0.40, [2]=t_cond=0.999, [3]=1.0
        timestep_1d = torch.tensor([0.25, 0.40, 0.999, 1.0], dtype=torch.float32)
        # Packed indices layout: [text(6), cond_v(4)->slot2, cond_a(2)->slot3, gen_a(6)->slot1, gen_v(8)->slot0]
        timestep_indices = torch.tensor([0] * 6 + [2] * 4 + [3] * 2 + [1] * 6 + [0] * 8, dtype=torch.long)
        video_indices = torch.tensor(list(range(6, 10)) + list(range(18, 26)), dtype=torch.long)
        audio_indices = torch.tensor(list(range(10, 12)) + list(range(12, 18)), dtype=torch.long)

        vel_v, vel_a = m(
            vid_packed,
            audio_hidden_states=aud_packed,
            encoder_hidden_states=ctx,
            timestep=timestep_1d,
            timestep_indices=timestep_indices,
            video_indices=video_indices,
            audio_indices=audio_indices,
            num_frames=5,
            height=4,
            width=4,
        )

        # FakeQFLib received stripped generation rows ONLY, sigma = 1 - 0.25 = 0.75, exact audio_dims & conds
        step_rec = lib.steps[-1]
        sess_opts = lib.sessions[-1]["options"]
        assert step_rec["kind"] == "step_av"
        assert step_rec["dims"] == [1, num_gen_vid, 96]
        assert step_rec["audio_dims"] == [1, num_gen_aud, 32]
        assert step_rec["sigma"] == pytest.approx(0.75)
        assert sess_opts["audio_dims"] == [1, 32, 2, 3]
        assert sess_opts["num_frames"] == 5
        assert sess_opts["text_vision_row_ranges"] == [[0, 2], [4, 1]]
        assert len(sess_opts["av_conds"]) == 3
        assert sess_opts[WIRE_QUALITY_RATIO_KEY] == pytest.approx(0.80)

        # Returned tensors zero-pad cond prefix and negate generation segment (data_direction=True)
        assert tuple(vel_v.shape) == (1, num_cond_vid + num_gen_vid, 96)
        assert tuple(vel_a.shape) == (1, num_cond_aud + num_gen_aud, 32)
        assert torch.all(vel_v[:, :num_cond_vid, :] == 0.0)
        assert torch.allclose(vel_v[:, num_cond_vid:, :], -vid_gen)
        assert torch.all(vel_a[:, :num_cond_aud, :] == 0.0)
        assert torch.allclose(vel_a[:, num_cond_aud:, :], -aud_gen)

        # 3. Fail-closed checks: av_sigma_shift <= 0, off-grid T, denoise_mask / inpaint_mask
        x5d = torch.randn(1, 24, 2, 4, 4, dtype=torch.float32)
        a4d = torch.randn(1, 32, 2, 3, dtype=torch.float32)

        with pytest.raises(ValueError, match="av_sigma_shift"):
            m(x5d, audio_hidden_states=a4d, encoder_hidden_states=ctx, timestep=0.5, av_sigma_shift_audio=0.0)
        with pytest.raises(ValueError, match="av_sigma_shift"):
            m(x5d, audio_hidden_states=a4d, encoder_hidden_states=ctx, timestep=0.5, av_sigma_shift_video=-1.0)
        with pytest.raises(ValueError, match="frame_grid"):
            m(torch.randn(1, 24, 3, 4, 4), audio_hidden_states=a4d, encoder_hidden_states=ctx, timestep=0.5)
        with pytest.raises(ValueError, match="denoise_mask"):
            m(x5d, audio_hidden_states=a4d, encoder_hidden_states=ctx, timestep=0.5, denoise_mask=torch.ones_like(x5d))

        # 4. Deprecated audio_enhance=True warns ONCE (DeprecationWarning + logger.warning) & NEVER enters options_json
        m.end_session_if_open()
        with caplog.at_level(logging.WARNING), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            m.set_audio_enhance(True)
            m.set_audio_enhance(True)  # Second call must NOT warn again
        dep_warnings = [w for w in caught if issubclass(w.category, DeprecationWarning)]
        assert len(dep_warnings) == 1
        assert sum("audio_enhance" in rec.message for rec in caplog.records) == 1

        m(x5d, audio_hidden_states=a4d, encoder_hidden_states=ctx, timestep=0.5)
        assert "audio_enhance" not in lib.sessions[-1]["options"]
    finally:
        m.close()


def test_minimax_h3_av_conds_ptr_stability_and_3d_geometry(tmp_path: Path) -> None:
    lib = FakeQFLib(echo_scale=1.0)
    ckpt = _make_dummy_checkpoint(tmp_path / "minimax-h3-stability.safetensors")
    m = QuantFuncMiniMaxH3Transformer3DModel.from_pretrained(ckpt, lib=lib, torch_dtype=torch.float32)
    try:
        # 1. Non-contiguous CPU keyframes + refs across 2 steps with intermediate allocation -> ZERO reopen!
        kf_noncontig = torch.randn(1, 24, 1, 4, 8, dtype=torch.float32)[..., ::2]
        ref_noncontig = torch.randn(1, 24, 4, 8, dtype=torch.float32)[..., ::2]
        aud_noncontig = torch.randn(1, 32, 2, 6, dtype=torch.float32)[..., ::2]
        assert not kf_noncontig.is_contiguous()
        assert not ref_noncontig.is_contiguous()
        assert not aud_noncontig.is_contiguous()

        m.set_av_conditions(
            keyframes=[{"latent": kf_noncontig, "frame_index": 0}],
            refs=[{"kind": "video_audio", "latent": ref_noncontig, "audio_latent": aud_noncontig}],
        )

        x5d = torch.ones(1, 24, 2, 4, 4, dtype=torch.float32)
        a4d = torch.ones(1, 32, 2, 3, dtype=torch.float32)
        ctx = torch.randn(1, 6, 5120, dtype=torch.float32)

        conds_step0, _ = m._serialize_av_conditions(x5d.device)
        m(x5d, audio_hidden_states=a4d, encoder_hidden_states=ctx, timestep=0.1)
        # Hold freshly allocated buffers alive across steps to expose unstable temporary buffer pointers
        churn_hold = [torch.empty(1, 24, 1, 4, 4, dtype=torch.float32) for _ in range(8)]
        gc.collect()
        conds_step1, _ = m._serialize_av_conditions(x5d.device)
        m(x5d, audio_hidden_states=a4d, encoder_hidden_states=ctx, timestep=0.5)
        del churn_hold

        assert len(lib.sessions) == 1
        assert len(lib.steps) == 2
        assert conds_step0[0]["latent_ptr"] == conds_step1[0]["latent_ptr"]
        assert conds_step0[1]["latent_ptr"] == conds_step1[1]["latent_ptr"]
        assert conds_step0[1]["audio_latent_ptr"] == conds_step1[1]["audio_latent_ptr"]
        assert len(m._av_cond_device_cache) == 1

        # Updating av_conds clears cache and triggers clean reopen; to("cpu") clears cache
        m.set_av_conditions(keyframes=[{"latent": kf_noncontig.clone(), "frame_index": 0}])
        assert m._av_cond_device_cache == {}
        m(x5d, audio_hidden_states=a4d, encoder_hidden_states=ctx, timestep=0.6)
        assert len(lib.sessions) == 2
        assert len(m._av_cond_device_cache) == 1
        m.to("cpu")
        assert m._av_cond_device_cache == {}
        m.clear_av_conditions()

        # 2. 3D hidden_states [1, 512, 96] with latent dims num_frames=5, height=32, width=32
        #    MUST resolve to dims=[1, 512, 96], width=512, height=512 and non-zero output!
        lib.sessions.clear()
        lib.steps.clear()
        x3d_512 = torch.arange(1 * 512 * 96, dtype=torch.float32).reshape(1, 512, 96) + 1.0
        out_3d = m(
            x3d_512,
            encoder_hidden_states=ctx,
            timestep=0.25,
            num_frames=5,
            height=32,
            width=32,
        )
        assert isinstance(out_3d, Transformer2DModelOutput)
        assert lib.steps[-1]["dims"] == [1, 512, 96]
        assert lib.sessions[-1]["width"] == 512
        assert lib.sessions[-1]["height"] == 512
        assert torch.all(out_3d.sample != 0.0)
        assert torch.allclose(out_3d.sample, -x3d_512)

        # Pixel dims height=512, width=512 on the exact same [1, 512, 96] latent also resolves cleanly
        out_3d_px = m(
            x3d_512,
            encoder_hidden_states=ctx,
            timestep=0.5,
            num_frames=5,
            height=512,
            width=512,
        )
        assert lib.steps[-1]["dims"] == [1, 512, 96]
        assert lib.sessions[-1]["width"] == 512
        assert lib.sessions[-1]["height"] == 512
        assert torch.allclose(out_3d_px.sample, -x3d_512)

        # Latent dims height=16, width=16 (256x256 video) also disambiguates cleanly instead of dividing to (1, 1)
        x3d_128 = torch.ones(1, 128, 96, dtype=torch.float32) * 3.0
        out_3d_256 = m(
            x3d_128,
            encoder_hidden_states=ctx,
            timestep=0.55,
            num_frames=5,
            height=16,
            width=16,
        )
        assert lib.steps[-1]["dims"] == [1, 128, 96]
        assert lib.sessions[-1]["width"] == 256
        assert lib.sessions[-1]["height"] == 256
        assert torch.allclose(out_3d_256.sample, -x3d_128)

        # Explicit cond_prefix_len=8 with latent dims (32, 32) strips 8 prefix rows -> [1, 512, 96]
        x3d_520 = torch.cat([torch.full((1, 8, 96), 7.0), x3d_512], dim=1)
        out_pref = m(
            x3d_520,
            encoder_hidden_states=ctx,
            timestep=0.6,
            num_frames=5,
            height=32,
            width=32,
            cond_prefix_len=8,
        )
        assert lib.steps[-1]["dims"] == [1, 512, 96]
        assert torch.all(out_pref.sample[:, :8, :] == 0.0)
        assert torch.allclose(out_pref.sample[:, 8:, :], -x3d_512)

        # 3. Fail-closed negative check: mismatched 3D row count WITHOUT cond_prefix_len or av_conds -> ValueError!
        with pytest.raises(ValueError, match="cond_prefix_len|set_av_conditions"):
            m(
                x3d_520,
                encoder_hidden_states=ctx,
                timestep=0.7,
                num_frames=5,
                height=32,
                width=32,
            )
        with pytest.raises(ValueError, match="cond_prefix_len|set_av_conditions"):
            m(
                torch.ones(1, 100, 96, dtype=torch.float32),
                encoder_hidden_states=ctx,
                timestep=0.7,
                num_frames=5,
                height=4,
                width=4,
            )

        # When av_conds ARE bound, packed conditioning prefix inference succeeds
        m.set_av_conditions(keyframes=[{"latent": kf_noncontig, "frame_index": 0}])
        out_bound = m(
            x3d_520,
            encoder_hidden_states=ctx,
            timestep=0.7,
            num_frames=5,
            height=32,
            width=32,
        )
        assert lib.steps[-1]["dims"] == [1, 512, 96]
        assert torch.all(out_bound.sample[:, :8, :] == 0.0)
        assert torch.allclose(out_bound.sample[:, 8:, :], -x3d_512)
    finally:
        m.close()
        assert m._av_cond_device_cache == {}


# ── Test 25: Mutation Arm M3 (all 4 models must turn RED when production rules break) ──


def test_mutation_all_4_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # (a) Krea-2 mutations: (a1) passing 3D instead of 4D; (a2) rejecting middle-padded mask
    lib_k = FakeQFLib()
    ckpt_k = _make_dummy_checkpoint(tmp_path / "m3_krea2.safetensors")
    mk = QuantFuncKrea2Transformer2DModel.from_pretrained(ckpt_k, lib=lib_k, torch_dtype=torch.float32)
    try:
        x3d = torch.randn(1, 4, 64, dtype=torch.float32)
        pos = torch.tensor([[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1]], dtype=torch.long)
        ctx = torch.randn(1, 5, 12, 2560, dtype=torch.float32)
        mid_mask = torch.tensor([[1, 1, 0, 0, 1]], dtype=torch.long)

        # (a1) Broken _prepare_latent returning 3D instead of 4D -> 4D dims contract MUST fail
        monkeypatch.setattr(
            mk,
            "_prepare_latent",
            lambda hs, **kw: (hs.contiguous(), False, None, 1, int(hs.shape[1]), False),
        )
        mk(x3d, encoder_hidden_states=ctx, position_ids=pos, timestep=0.5)
        with pytest.raises(AssertionError):
            assert len(lib_k.steps[-1]["dims"]) == 4

        # (a2) Broken mask handler rejecting middle-padded mask -> positive contract MUST fail
        monkeypatch.undo()
        import quantfunc.models.krea2 as krea2_mod

        def _broken_mask(c: torch.Tensor, m_arg: torch.Tensor | None) -> torch.Tensor:
            if m_arg is not None:
                raise ValueError("mutated: middle-padded mask rejected")
            return c

        monkeypatch.setattr(krea2_mod, "_compress_middle_padded_context", _broken_mask)
        with pytest.raises(ValueError, match="mutated"):
            mk(x3d, encoder_hidden_states=ctx, encoder_attention_mask=mid_mask, position_ids=pos, timestep=0.5)
        monkeypatch.undo()
    finally:
        mk.close()

    # (b) Qwen-Image-2.1 mutations: (b1) Edit mis-emitting 0.85; (b2) split-CFG failing to reopen
    lib_q = FakeQFLib()
    ckpt_q = _make_dummy_checkpoint(tmp_path / "m3_qi21.safetensors")
    mq = QuantFuncQwenImage21Transformer2DModel.from_pretrained(ckpt_q, lib=lib_q, torch_dtype=torch.float32)
    try:
        xq = torch.randn(1, 64, 4, 4, dtype=torch.float32)
        refq = torch.randn(1, 64, 2, 2, dtype=torch.float32)
        c1 = torch.ones(1, 6, 4096, dtype=torch.float32)
        c2 = torch.full((1, 6, 4096), 3.0, dtype=torch.float32)

        # (b1) Broken _effective_quality_ratio ignoring has_refs -> Edit contract MUST fail
        monkeypatch.setattr(mq, "_effective_quality_ratio", lambda **kw: 0.85)
        mq(xq, encoder_hidden_states=c1, timestep=0.8, ref_latents=[refq])
        with pytest.raises(AssertionError):
            assert lib_q.sessions[-1]["options"][WIRE_QUALITY_RATIO_KEY] == pytest.approx(1.0)
        mq.end_session_if_open()
        monkeypatch.undo()

        # (b2) Broken split-CFG reopen (disable reopen threshold guard) -> split-CFG contract MUST fail
        import quantfunc.models.qwenimage21 as qi21_mod

        lib_q.sessions.clear()
        mq(xq, encoder_hidden_states=c1, timestep=1.0)
        assert lib_q.sessions[-1]["options"][WIRE_QUALITY_RATIO_KEY] == pytest.approx(0.85)
        monkeypatch.setattr(qi21_mod, "_QUALITY_FULL_EPS", 0.0)
        mq(xq, encoder_hidden_states=c2, timestep=1.0)
        with pytest.raises(AssertionError):
            assert len(lib_q.sessions) == 2 and lib_q.sessions[-1]["options"][WIRE_QUALITY_RATIO_KEY] == pytest.approx(1.0)
        monkeypatch.undo()
    finally:
        mq.close()

    # (c) LTX-2.5 mutations: (c1) skipping sigma > 1.0 normalization; (c2) silently allowing STG drift
    lib_l = FakeQFLib()
    ckpt_l = _make_dummy_checkpoint(
        tmp_path / "m3_ltx25.safetensors",
        tensor_keys=[
            "model.diffusion_model.video_embeddings_connector.w",
            "model.diffusion_model.audio_embeddings_connector.w",
        ],
    )
    ml = QuantFuncLTX25Transformer3DModel.from_pretrained(ckpt_l, lib=lib_l, torch_dtype=torch.float32)
    try:
        vl = torch.randn(1, 128, 2, 2, 2, dtype=torch.float32)
        al = torch.randn(1, 8, 4, 16, dtype=torch.float32)
        vc = torch.randn(1, 4, 4096, dtype=torch.float32)
        ac = torch.randn(1, 4, 2048, dtype=torch.float32)

        # (c1) Broken sigma normalization passes raw 750.0 -> FakeQFLib rejects sigma > 100!
        monkeypatch.setattr(ml, "_normalize_scalar_sigma", lambda v: float(v))
        with pytest.raises(InvalidArgError):
            ml(vl, audio_hidden_states=al, encoder_hidden_states=vc, audio_encoder_hidden_states=ac, sigma=750.0)
        monkeypatch.undo()

        # (c2) Mutated STG guard (allow_stg_session_reset flipped to True) -> fail-closed guard MUST fail
        ml(
            vl,
            audio_hidden_states=al,
            encoder_hidden_states=vc,
            audio_encoder_hidden_states=ac,
            timestep=0.8,
            spatio_temporal_guidance_blocks=[28],
        )
        monkeypatch.setattr(ml, "allow_stg_session_reset", True)
        with pytest.raises(AssertionError):
            try:
                ml(
                    vl,
                    audio_hidden_states=al,
                    encoder_hidden_states=vc,
                    audio_encoder_hidden_states=ac,
                    timestep=0.6,
                    spatio_temporal_guidance_blocks=[29],
                )
                raised = False
            except RuntimeError:
                raised = True
            assert raised, "STG mid-session drift must fail closed by default"
        monkeypatch.undo()
    finally:
        ml.close()

    # (d) MiniMax-H3 mutations: (d1) omitting velocity negation; (d2) injecting audio_enhance into options_json
    lib_h = FakeQFLib(echo_scale=1.0)
    ckpt_h = _make_dummy_checkpoint(tmp_path / "m3_h3.safetensors")
    mh = QuantFuncMiniMaxH3Transformer3DModel.from_pretrained(ckpt_h, lib=lib_h, torch_dtype=torch.float32)
    try:
        vh = torch.ones(1, 24, 2, 4, 4, dtype=torch.float32)
        ah = torch.ones(1, 32, 2, 3, dtype=torch.float32)
        ch = torch.randn(1, 4, 5120, dtype=torch.float32)

        # (d1) Broken sign inversion (data_direction disabled) -> data-direction negation assertion MUST fail
        monkeypatch.setattr(mh, "_data_direction", False)
        out_v, out_a = mh(vh, audio_hidden_states=ah, encoder_hidden_states=ch, timestep=0.3)
        with pytest.raises(AssertionError):
            assert torch.allclose(out_v, -vh) and torch.allclose(out_a, -ah)
        mh.end_session_if_open()
        monkeypatch.undo()

        # (d2) Injecting "audio_enhance" into session options -> L0/FakeQFLib allowlist MUST reject it!
        orig_build_opts = mh._build_base_session_options

        def _mutated_opts(**kw: Any) -> dict[str, Any]:
            d = orig_build_opts(**kw)
            d["audio_enhance"] = True
            return d

        monkeypatch.setattr(mh, "_build_base_session_options", _mutated_opts)
        with pytest.raises(InvalidArgError, match="audio_enhance"):
            mh(vh, audio_hidden_states=ah, encoder_hidden_states=ch, timestep=0.3)
        monkeypatch.undo()

        # (d3) Breaking _normalize_scalar_sigma back to fval > 1.0 only MUST break FlowMatch final-step 1.0 -> 0.001
        monkeypatch.setattr(
            mh,
            "_normalize_scalar_sigma",
            lambda v: float(v) / 1000.0 if float(v) > 1.0 else float(v),
        )
        mut_sigmas = [mh._normalize_scalar_sigma(t) for t in (1000.0, 667.0, 334.0, 1.0)]
        with pytest.raises(AssertionError):
            assert mut_sigmas == pytest.approx([1.0, 0.667, 0.334, 0.001])
        monkeypatch.undo()

        # (d4) Breaking _has_bound_av_conds to always True MUST break mismatched-row fail-closed ValueError
        mh.clear_av_conditions()
        monkeypatch.setattr(mh, "_has_bound_av_conds", lambda: True)
        with pytest.raises((AssertionError, pytest.fail.Exception)):
            with pytest.raises(ValueError):
                mh(
                    torch.ones(1, 520, 96, dtype=torch.float32),
                    encoder_hidden_states=ch,
                    timestep=0.3,
                    num_frames=5,
                    height=32,
                    width=32,
                )
        monkeypatch.undo()

        # (d5) Clearing _av_cond_device_cache between steps (old uncached behavior) MUST break single-session ptr stability
        mh.end_session_if_open()
        lib_h.sessions.clear()
        kf_nc = torch.randn(1, 24, 1, 4, 8, dtype=torch.float32)[..., ::2]
        assert not kf_nc.is_contiguous()
        mh.set_av_conditions(keyframes=[{"latent": kf_nc, "frame_index": 0}])
        mh(vh, audio_hidden_states=ah, encoder_hidden_states=ch, timestep=0.1)
        # Simulate old behavior: drop cached device buffer and allocate churn at freed address
        mh._av_cond_device_cache.clear()
        hold = [torch.empty(1, 24, 1, 4, 4, dtype=torch.float32) for _ in range(16)]
        mh(vh, audio_hidden_states=ah, encoder_hidden_states=ch, timestep=0.5)
        del hold
        with pytest.raises(AssertionError):
            assert len(lib_h.sessions) == 1
    finally:
        mh.close()


# ── Test 41: L2 reset_request_state() across all 4 models + O(1) LoRA & cross-GPU policy ──


def test_l2_reset_request_state_and_lora_policy_preservation(tmp_path: Path) -> None:
    lora_root = tmp_path / "allowed_loras"
    lora_root.mkdir()
    outside_dir = tmp_path / "outside_loras"
    outside_dir.mkdir()
    style_lora = _make_dummy_lora(lora_root / "style.safetensors")
    outside_lora = _make_dummy_lora(outside_dir / "escape.safetensors")

    # 1. Base / Krea-2: O(1) LoRA preserves active session, to("cuda:1") preserves policy & force-rebinds,
    #    and reset_request_state() clears transient state while preserving base weights, LoRAs & dials.
    lib_k = FakeQFLib()
    ckpt_k = _make_dummy_checkpoint(tmp_path / "krea2-r4.safetensors")
    mk = QuantFuncKrea2Transformer2DModel.from_pretrained(ckpt_k, lib=lib_k, torch_dtype=torch.float32)
    try:
        mk.configure_lora_policy(
            lora_registry={"style": style_lora},
            allowed_lora_roots=[lora_root],
            strict_registry=True,
        )
        with pytest.raises(PermissionError):
            mk.set_loras([outside_lora])
        with pytest.raises(PermissionError):
            mk.set_loras([style_lora])  # unregistered raw path refused under strict_registry=True

        mk.set_loras([{"name": "style", "scale": 0.75}])
        assert len(lib_k.loras_history) == 1
        assert len(mk.active_loras) == 1

        mk.set_quality_enhance(True)
        mk.set_cache(block_cache=0.05)
        mk.set_staged_schedule(StagedSchedule(sigmas=(1.0, 0.5, 0.0), num_steps=2))
        mk._active_cache_context = "cond"

        xk = torch.randn(1, 64, 2, 2, dtype=torch.float32)
        ck = torch.randn(1, 4, 2560, dtype=torch.float32)
        mk(xk, encoder_hidden_states=ck, timestep=0.5)
        assert mk._session_is_open() is True
        assert lib_k.sessions[-1]["ended"] is False

        # O(1) LoRA no-op MUST keep active session open and avoid qf_xfm_set_loras
        mk.set_loras([{"name": "style", "scale": 0.75}])
        assert mk._session_is_open() is True
        assert lib_k.sessions[-1]["ended"] is False
        assert len(lib_k.loras_history) == 1

        # Cross-GPU to("cuda:1") preserves lora_registry/allowed_lora_roots/strict_registry & force-rebinds
        mk.to("cuda:1")
        assert lib_k.created_configs[-1]["device_id"] == 1
        assert len(lib_k.loras_history) == 2
        assert lib_k.loras_history[-1][0]["scale"] == pytest.approx(0.75)
        with pytest.raises(PermissionError):
            mk.set_loras([outside_lora])
        with pytest.raises(PermissionError):
            mk.set_loras([style_lora])
        mk.set_loras([{"name": "style", "scale": 0.75}])  # still O(1) hit via preserved registry
        assert len(lib_k.loras_history) == 2

        # reset_request_state() clears session, schedule, sigmas, cache_context, scratch; keeps VRAM, LoRAs, dials
        mk(xk, encoder_hidden_states=ck, timestep=0.5)
        assert mk._session_is_open() is True
        assert len(mk._scratch) > 0
        vram_before_k = mk.resident_vram_bytes()
        loras_before_k = list(mk.active_loras)
        mk.reset_request_state()
        assert mk._session_is_open() is False
        assert mk._staged_schedule is None
        assert mk._sol_sigmas is None
        assert mk._active_cache_context is None
        assert mk._scratch == {}
        assert mk.resident_vram_bytes() == vram_before_k
        assert mk.active_loras == loras_before_k
        assert mk.quality_enhance is True
        assert mk.block_cache == pytest.approx(0.05)
    finally:
        mk.close()

    # 2. LTX-2.5: ref_audio + STG + isolate_modalities isolation + pending ref_audio OOM self-heal
    lib_l = FakeQFLib()
    ckpt_l = _make_dummy_checkpoint(
        tmp_path / "ltx25-r4.safetensors",
        tensor_keys=[
            "model.diffusion_model.video_embeddings_connector.w",
            "model.diffusion_model.audio_embeddings_connector.w",
        ],
    )
    ml = QuantFuncLTX25Transformer3DModel.from_pretrained(ckpt_l, lib=lib_l, torch_dtype=torch.float32)
    try:
        vl = torch.randn(1, 128, 2, 2, 2, dtype=torch.float32)
        al = torch.randn(1, 8, 4, 16, dtype=torch.float32)
        vc = torch.randn(1, 4, 4096, dtype=torch.float32)
        ac = torch.randn(1, 4, 2048, dtype=torch.float32)
        ref_a1 = torch.randn(1, 4, 128, dtype=torch.float32)

        ml(
            vl,
            audio_hidden_states=al,
            encoder_hidden_states=vc,
            audio_encoder_hidden_states=ac,
            timestep=0.8,
            ref_audio=ref_a1,
            spatio_temporal_guidance_blocks=[28],
            isolate_modalities=True,
        )
        assert "av_conds" in lib_l.sessions[-1]["options"]
        assert lib_l.steps[-1]["audio_reference_active"] == 1
        assert lib_l.sessions[-1]["options"]["stg_blocks"] == [28]
        assert lib_l.sessions[-1]["options"]["disable_av_cross_attn"] is True

        vram_before_l = ml.resident_vram_bytes()
        ml.reset_request_state()
        assert ml._ref_audio_state is None
        assert ml._ref_audio_bound is False
        assert ml._bound_stg_blocks == ()
        assert ml._bound_disable_av_cross_attn is False
        assert ml.resident_vram_bytes() == vram_before_l

        # Request 2 without ref_audio / STG sees zero leakage
        ml(
            vl,
            audio_hidden_states=al,
            encoder_hidden_states=vc,
            audio_encoder_hidden_states=ac,
            timestep=0.8,
        )
        assert "av_conds" not in lib_l.sessions[-1]["options"]
        assert "stg_blocks" not in lib_l.sessions[-1]["options"]
        assert "disable_av_cross_attn" not in lib_l.sessions[-1]["options"]
        assert lib_l.steps[-1]["audio_reference_active"] == 0
        ml.reset_request_state()

        # Simulate session_begin failing with OutOfMemoryError AFTER retain_reference_audio -> stuck pending borrow
        orig_begin = ml._handle.session_begin

        def _boom_begin(*args: Any, **kwargs: Any) -> Any:
            raise OutOfMemoryError("simulated OOM during session_begin")

        ml._handle.session_begin = _boom_begin  # type: ignore[method-assign]
        ref_a2 = torch.randn(1, 4, 128, dtype=torch.float32)
        with pytest.raises(OutOfMemoryError, match="simulated OOM"):
            ml(
                vl,
                audio_hidden_states=al,
                encoder_hidden_states=vc,
                audio_encoder_hidden_states=ac,
                timestep=0.9,
                ref_audio=ref_a2,
            )
        assert ml._handle.reference_audio_pending() is True
        ml._handle.session_begin = orig_begin  # type: ignore[method-assign]

        # reset_request_state() self-heals via unload_sync() without freeing resident model weights
        unloads_before = len(lib_l.unloads)
        ml.reset_request_state()
        assert len(lib_l.unloads) == unloads_before + 1
        assert lib_l.unloads[-1] == 0
        assert ml._handle.reference_audio_pending() is False
        assert ml.resident_vram_bytes() == vram_before_l

        # Subsequent request works cleanly (no permanent pending-copy lockup)
        ml(
            vl,
            audio_hidden_states=al,
            encoder_hidden_states=vc,
            audio_encoder_hidden_states=ac,
            timestep=0.7,
        )
        assert lib_l.steps[-1]["audio_reference_active"] == 0
        assert "av_conds" not in lib_l.sessions[-1]["options"]
    finally:
        ml.close()

    # 3. MiniMax-H3: reset_request_state() clears _av_conditions & _av_cond_device_cache
    lib_h = FakeQFLib(echo_scale=1.0)
    ckpt_h = _make_dummy_checkpoint(tmp_path / "minimax-h3-r4.safetensors")
    mh = QuantFuncMiniMaxH3Transformer3DModel.from_pretrained(ckpt_h, lib=lib_h, torch_dtype=torch.float32)
    try:
        kf = torch.randn(1, 24, 1, 4, 4, dtype=torch.float32)
        vh = torch.ones(1, 24, 2, 4, 4, dtype=torch.float32)
        ah = torch.ones(1, 32, 2, 3, dtype=torch.float32)
        ch = torch.randn(1, 4, 5120, dtype=torch.float32)
        mh.set_av_conditions(keyframes=[{"latent": kf, "frame_index": 0}], text_token_tags=[0, 1, 0])
        mh(vh, audio_hidden_states=ah, encoder_hidden_states=ch, timestep=0.25)
        assert "av_conds" in lib_h.sessions[-1]["options"]
        assert len(mh._av_cond_device_cache) == 1

        vram_before_h = mh.resident_vram_bytes()
        mh.reset_request_state()
        assert mh._av_conditions is None
        assert mh._av_cond_device_cache == {}
        assert mh._session_is_open() is False
        assert mh.resident_vram_bytes() == vram_before_h

        # Request 2 has zero av_conds leakage
        mh(vh, audio_hidden_states=ah, encoder_hidden_states=ch, timestep=0.25)
        assert "av_conds" not in lib_h.sessions[-1]["options"]
        assert "text_vision_row_ranges" not in lib_h.sessions[-1]["options"]
    finally:
        mh.close()

    # 4. Qwen-Image-2.1: reset_request_state() clears _staged_schedule/_sol_sigmas/_split_cfg_forced_full
    lib_q = FakeQFLib()
    ckpt_q = _make_dummy_checkpoint(tmp_path / "qwen-image-2.1-r4.safetensors")
    mq = QuantFuncQwenImage21Transformer2DModel.from_pretrained(ckpt_q, lib=lib_q, torch_dtype=torch.float32)
    try:
        mq.set_loras([style_lora])
        xq = torch.randn(1, 64, 4, 4, dtype=torch.float32)
        cq1 = torch.ones(1, 6, 4096, dtype=torch.float32)
        cq2 = torch.full((1, 6, 4096), 2.0, dtype=torch.float32)
        # Trigger split-CFG escalation to ratio 1.0
        mq(xq, encoder_hidden_states=cq1, timestep=1.0)
        mq(xq, encoder_hidden_states=cq2, timestep=1.0)
        assert mq._split_cfg_forced_full is True
        mq.set_sol_sigmas([1.0, 0.5, 0.0])

        vram_before_q = mq.resident_vram_bytes()
        loras_before_q = list(mq.active_loras)
        mq.reset_request_state()
        assert mq._session_is_open() is False
        assert mq._staged_schedule is None
        assert mq._sol_sigmas is None
        assert mq._split_cfg_forced_full is False
        assert mq._session_opened_ratio is None
        assert mq._last_sigma is None
        assert mq._scratch == {}
        assert mq.resident_vram_bytes() == vram_before_q
        assert mq.active_loras == loras_before_q

        # Request 2 single-pass T2I starts fresh at 0.85 (no leaked split-CFG escalation)
        mq(xq, encoder_hidden_states=cq1, timestep=1.0)
        assert lib_q.sessions[-1]["options"][WIRE_QUALITY_RATIO_KEY] == pytest.approx(0.85)
    finally:
        mq.close()


# ── Test 42 (Mutation Arm M8): Breaking LTX-2.5 / MiniMax-H3 request isolation turns RED ──


def test_mutation_m8_l2_request_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # (a) LTX-2.5 mutations: (a1) skipping set_reference_audio(None); (a2) skipping unload_sync()
    lib_l = FakeQFLib()
    ckpt_l = _make_dummy_checkpoint(
        tmp_path / "m8_ltx25.safetensors",
        tensor_keys=[
            "model.diffusion_model.video_embeddings_connector.w",
            "model.diffusion_model.audio_embeddings_connector.w",
        ],
    )
    ml = QuantFuncLTX25Transformer3DModel.from_pretrained(ckpt_l, lib=lib_l, torch_dtype=torch.float32)
    try:
        vl = torch.randn(1, 128, 2, 2, 2, dtype=torch.float32)
        al = torch.randn(1, 8, 4, 16, dtype=torch.float32)
        vc = torch.randn(1, 4, 4096, dtype=torch.float32)
        ac = torch.randn(1, 4, 2048, dtype=torch.float32)
        ref_a = torch.randn(1, 4, 128, dtype=torch.float32)

        # (a1) Skip set_reference_audio(None) -> Request 2 leaks audio_reference_active == 1
        ml(vl, audio_hidden_states=al, encoder_hidden_states=vc, audio_encoder_hidden_states=ac, timestep=0.8, ref_audio=ref_a)
        monkeypatch.setattr(ml, "set_reference_audio", lambda x: None)
        ml.reset_request_state()
        monkeypatch.undo()
        ml(vl, audio_hidden_states=al, encoder_hidden_states=vc, audio_encoder_hidden_states=ac, timestep=0.8)
        with pytest.raises(AssertionError):
            assert lib_l.steps[-1]["audio_reference_active"] == 0
        ml.reset_request_state()

        # (a2) Skip unload_sync() on pending ref_audio -> reset_request_state() fails self-heal!
        orig_begin = ml._handle.session_begin
        monkeypatch.setattr(
            ml._handle,
            "session_begin",
            lambda *a, **kw: (_ for _ in ()).throw(OutOfMemoryError("oom")),
        )
        with pytest.raises(OutOfMemoryError):
            ml(vl, audio_hidden_states=al, encoder_hidden_states=vc, audio_encoder_hidden_states=ac, timestep=0.9, ref_audio=ref_a)
        assert ml._handle.reference_audio_pending() is True
        monkeypatch.setattr(ml._handle, "session_begin", orig_begin)
        monkeypatch.setattr(ml._handle, "unload_sync", lambda: 0)
        with pytest.raises(RuntimeError, match="pending copy completion"):
            ml.reset_request_state()
        monkeypatch.undo()
        ml.reset_request_state()
        assert ml._handle.reference_audio_pending() is False
    finally:
        ml.close()

    # (b) MiniMax-H3 mutation: skipping clear_av_conditions() leaks av_conds & GPU cache
    lib_h = FakeQFLib(echo_scale=1.0)
    ckpt_h = _make_dummy_checkpoint(tmp_path / "m8_h3.safetensors")
    mh = QuantFuncMiniMaxH3Transformer3DModel.from_pretrained(ckpt_h, lib=lib_h, torch_dtype=torch.float32)
    try:
        kf = torch.randn(1, 24, 1, 4, 4, dtype=torch.float32)
        vh = torch.ones(1, 24, 2, 4, 4, dtype=torch.float32)
        ah = torch.ones(1, 32, 2, 3, dtype=torch.float32)
        ch = torch.randn(1, 4, 5120, dtype=torch.float32)
        mh.set_av_conditions(keyframes=[{"latent": kf, "frame_index": 0}])
        mh(vh, audio_hidden_states=ah, encoder_hidden_states=ch, timestep=0.25)

        monkeypatch.setattr(mh, "clear_av_conditions", lambda: None)
        mh.reset_request_state()
        monkeypatch.undo()
        with pytest.raises(AssertionError):
            assert mh._av_cond_device_cache == {}
        mh(vh, audio_hidden_states=ah, encoder_hidden_states=ch, timestep=0.25)
        with pytest.raises(AssertionError):
            assert "av_conds" not in lib_h.sessions[-1]["options"]
    finally:
        mh.close()


# ── Test 43 (U-C01): All 4 models 0-sync _context_fingerprint, in-place, >16 ABA fallback ──


def test_context_fingerprint_zero_sync_all_models(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_item = torch.Tensor.item
    item_calls = {"n": 0}

    def _forbid_item(self: torch.Tensor) -> Any:
        item_calls["n"] += 1
        raise AssertionError("Tensor.item() must NOT be called on the 0-sync _context_fingerprint fast path")

    # Build all 4 models with torch_dtype=bfloat16 while passing float32 caller contexts
    # to force internal .to(dtype=act_dtype) allocations on every forward() call.
    lib_k, lib_q, lib_l, lib_h = FakeQFLib(), FakeQFLib(), FakeQFLib(), FakeQFLib(echo_scale=1.0)
    ckpt_k = _make_dummy_checkpoint(tmp_path / "fp_krea2.safetensors")
    ckpt_q = _make_dummy_checkpoint(tmp_path / "fp_qi21.safetensors")
    ckpt_l = _make_dummy_checkpoint(
        tmp_path / "fp_ltx25.safetensors",
        tensor_keys=[
            "model.diffusion_model.video_embeddings_connector.w",
            "model.diffusion_model.audio_embeddings_connector.w",
        ],
    )
    ckpt_h = _make_dummy_checkpoint(tmp_path / "fp_h3.safetensors")

    mk = QuantFuncKrea2Transformer2DModel.from_pretrained(ckpt_k, lib=lib_k, torch_dtype=torch.bfloat16)
    mq = QuantFuncQwenImage21Transformer2DModel.from_pretrained(ckpt_q, lib=lib_q, torch_dtype=torch.bfloat16)
    ml = QuantFuncLTX25Transformer3DModel.from_pretrained(ckpt_l, lib=lib_l, torch_dtype=torch.bfloat16)
    mh = QuantFuncMiniMaxH3Transformer3DModel.from_pretrained(ckpt_h, lib=lib_h, torch_dtype=torch.bfloat16)
    try:
        # 1. Forbid Tensor.item() across all 4 models' steady-state + in-place mutation forward passes
        monkeypatch.setattr(torch.Tensor, "item", _forbid_item)

        # (a) Krea-2: FP32 -> BF16 cast + middle-padded encoder_attention_mask (triggers torch.stack every step)
        xk = torch.randn(1, 64, 2, 2, dtype=torch.bfloat16)
        ck = torch.randn(1, 5, 12, 2560, dtype=torch.float32)
        mask_k = torch.tensor([[1, 1, 0, 0, 1]], dtype=torch.long)
        mk(xk, encoder_hidden_states=ck, encoder_attention_mask=mask_k, timestep=0.9)
        mk(xk, encoder_hidden_states=ck, encoder_attention_mask=mask_k, timestep=0.5)
        assert [s["cfg_context_key"] for s in lib_k.steps[-2:]] == [1, 1]
        # In-place mutation bumps _version -> MUST rotate cfg_context_key without calling .item()
        ck.mul_(2.0)
        mk(xk, encoder_hidden_states=ck, encoder_attention_mask=mask_k, timestep=0.4)
        assert lib_k.steps[-1]["cfg_context_key"] == 2
        # In-place mutation on encoder_attention_mask also rotates key
        mask_k.copy_(torch.tensor([[1, 0, 1, 0, 1]], dtype=torch.long))
        mk(xk, encoder_hidden_states=ck, encoder_attention_mask=mask_k, timestep=0.3)
        assert lib_k.steps[-1]["cfg_context_key"] == 3

        # (b) Qwen-Image-2.1: FP32 -> BF16 cast stable key + in-place rotation
        xq = torch.randn(1, 64, 4, 4, dtype=torch.bfloat16)
        cq = torch.randn(1, 6, 4096, dtype=torch.float32)
        mq(xq, encoder_hidden_states=cq, timestep=0.9)
        mq(xq, encoder_hidden_states=cq, timestep=0.5)
        assert [s["cfg_context_key"] for s in lib_q.steps[-2:]] == [1, 1]
        cq.mul_(3.0)
        mq(xq, encoder_hidden_states=cq, timestep=0.5)
        # Note: split-CFG guard reopens session at ratio 1.0 when a 2nd key appears, proving key rotated!
        assert len(lib_q.sessions) == 2

        # (c) LTX-2.5: FP32 -> BF16 + (v_ctx, a_ctx) torch.cat every step -> stable key 1, in-place rotates!
        vl = torch.randn(1, 128, 2, 2, 2, dtype=torch.bfloat16)
        al = torch.randn(1, 8, 4, 16, dtype=torch.float32)
        vc = torch.randn(1, 4, 4096, dtype=torch.float32)
        ac = torch.randn(1, 4, 2048, dtype=torch.float32)
        ml(vl, audio_hidden_states=al, encoder_hidden_states=vc, audio_encoder_hidden_states=ac, timestep=0.9)
        ml(vl, audio_hidden_states=al, encoder_hidden_states=vc, audio_encoder_hidden_states=ac, timestep=0.5)
        assert [s["cfg_context_key"] for s in lib_l.steps[-2:]] == [1, 1]
        ac.mul_(2.0)
        ml(vl, audio_hidden_states=al, encoder_hidden_states=vc, audio_encoder_hidden_states=ac, timestep=0.4)
        assert lib_l.steps[-1]["cfg_context_key"] == 2
        vc.mul_(0.5)
        ml(vl, audio_hidden_states=al, encoder_hidden_states=vc, audio_encoder_hidden_states=ac, timestep=0.3)
        assert lib_l.steps[-1]["cfg_context_key"] == 3

        # (d) MiniMax-H3: FP32 -> BF16 stable key + in-place rotation
        vh = torch.ones(1, 24, 2, 4, 4, dtype=torch.bfloat16)
        ah = torch.ones(1, 32, 2, 3, dtype=torch.float32)
        ch = torch.randn(1, 4, 5120, dtype=torch.float32)
        mh(vh, audio_hidden_states=ah, encoder_hidden_states=ch, timestep=0.2)
        mh(vh, audio_hidden_states=ah, encoder_hidden_states=ch, timestep=0.5)
        assert [s["cfg_context_key"] for s in lib_h.steps[-2:]] == [1, 1]
        ch.mul_(2.0)
        mh(vh, audio_hidden_states=ah, encoder_hidden_states=ch, timestep=0.6)
        assert lib_h.steps[-1]["cfg_context_key"] == 2

        # (e) cache_context override stays 0-sync
        with mk.cache_context("explicit_cond"):
            assert mk._context_fingerprint(ck, 0) == ("explicit_cond", 0)

        assert item_calls["n"] == 0

        # 2. end_session_if_open() clears _session_ctx_keepalive on all 4 models
        for model in (mk, mq, ml, mh):
            assert len(model._session_ctx_keepalive) > 0
            model.end_session_if_open()
            assert model._session_ctx_keepalive == {}

        # 3. Overflow (>16 distinct data_ptr) falls back to 3-scalar ("val", ...) WITHOUT evicting keepalive
        monkeypatch.undo()
        counted_items = {"n": 0}
        sum_calls = {"n": 0}
        real_sum = torch.Tensor.sum

        def _count_item(self: torch.Tensor) -> Any:
            counted_items["n"] += 1
            return real_item(self)

        def _count_sum(self: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
            sum_calls["n"] += 1
            return real_sum(self, *args, **kwargs)

        monkeypatch.setattr(torch.Tensor, "item", _count_item)
        monkeypatch.setattr(torch.Tensor, "sum", _count_sum)

        first_16 = [torch.full((1, 4, 16), float(idx + 1), dtype=torch.float32) for idx in range(16)]
        fps_16 = [mk._context_fingerprint(t, 0) for t in first_16]
        assert counted_items["n"] == 0
        assert sum_calls["n"] == 0
        assert len(mk._session_ctx_keepalive) == 16
        assert len(set(fps_16)) == 16
        assert all(fp[0] == "ptr" for fp in fps_16)
        kept_ptrs = set(mk._session_ctx_keepalive.keys())

        # 17th and 18th distinct tensors overflow -> no eviction, no ABA collision, 3 scalar items each, 0 sum()
        t17 = torch.tensor([[[100.0, 200.0, 300.0]]], dtype=torch.float32)
        t18 = torch.tensor([[[100.0, 250.0, 300.0]]], dtype=torch.float32)
        fp17 = mk._context_fingerprint(t17, 0)
        assert counted_items["n"] == 3
        assert sum_calls["n"] == 0
        assert fp17[0] == "val"
        assert set(mk._session_ctx_keepalive.keys()) == kept_ptrs  # zero eviction!
        assert fp17 not in set(fps_16)

        fp18 = mk._context_fingerprint(t18, 0)
        assert counted_items["n"] == 6
        assert sum_calls["n"] == 0
        assert fp18[0] == "val"
        assert fp18 != fp17  # mid element distinguishes them
        assert set(mk._session_ctx_keepalive.keys()) == kept_ptrs

        # Re-querying one of the first 16 still hits 0-sync "ptr" fast path with identical key
        assert mk._context_fingerprint(first_16[0], 0) == fps_16[0]
        assert counted_items["n"] == 6

        # _release_scratch() also clears keepalive
        mk._release_scratch()
        assert mk._session_ctx_keepalive == {}
    finally:
        mk.close()
        mq.close()
        ml.close()
        mh.close()


# ── Test 43b: torch.inference_mode() 0-sync _context_fingerprint across all 4 models ──


def test_context_fingerprint_inference_mode_all_models(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify 0-sync _context_fingerprint across all 4 models under torch.inference_mode()."""
    item_calls = {"n": 0}

    def _forbid_item(self: torch.Tensor) -> Any:
        item_calls["n"] += 1
        raise AssertionError("Tensor.item() must NOT be called on the 0-sync _context_fingerprint fast path")

    lib_k, lib_q, lib_l, lib_h = FakeQFLib(), FakeQFLib(), FakeQFLib(), FakeQFLib(echo_scale=1.0)
    ckpt_k = _make_dummy_checkpoint(tmp_path / "inf_krea2.safetensors")
    ckpt_q = _make_dummy_checkpoint(tmp_path / "inf_qi21.safetensors")
    ckpt_l = _make_dummy_checkpoint(
        tmp_path / "inf_ltx25.safetensors",
        tensor_keys=[
            "model.diffusion_model.video_embeddings_connector.w",
            "model.diffusion_model.audio_embeddings_connector.w",
        ],
    )
    ckpt_h = _make_dummy_checkpoint(tmp_path / "inf_h3.safetensors")

    mk = QuantFuncKrea2Transformer2DModel.from_pretrained(ckpt_k, lib=lib_k, torch_dtype=torch.bfloat16)
    mq = QuantFuncQwenImage21Transformer2DModel.from_pretrained(ckpt_q, lib=lib_q, torch_dtype=torch.bfloat16)
    ml = QuantFuncLTX25Transformer3DModel.from_pretrained(ckpt_l, lib=lib_l, torch_dtype=torch.bfloat16)
    mh = QuantFuncMiniMaxH3Transformer3DModel.from_pretrained(ckpt_h, lib=lib_h, torch_dtype=torch.bfloat16)
    try:
        monkeypatch.setattr(torch.Tensor, "item", _forbid_item)

        with torch.inference_mode():
            # (a) Krea-2: inference_mode encoder_hidden_states + encoder_attention_mask
            xk = torch.randn(1, 64, 2, 2, dtype=torch.bfloat16)
            ck1 = torch.randn(1, 5, 12, 2560, dtype=torch.float32)
            ck2 = torch.randn(1, 5, 12, 2560, dtype=torch.float32)
            mask_k1 = torch.tensor([[1, 1, 0, 0, 1]], dtype=torch.long)
            mask_k2 = torch.tensor([[1, 0, 1, 0, 1]], dtype=torch.long)
            assert ck1.is_inference() and mask_k1.is_inference()
            mk(xk, encoder_hidden_states=ck1, encoder_attention_mask=mask_k1, timestep=0.9)
            mk(xk, encoder_hidden_states=ck1, encoder_attention_mask=mask_k1, timestep=0.5)
            assert [s["cfg_context_key"] for s in lib_k.steps[-2:]] == [1, 1]
            mk(xk, encoder_hidden_states=ck2, encoder_attention_mask=mask_k1, timestep=0.4)
            assert lib_k.steps[-1]["cfg_context_key"] == 2
            mk(xk, encoder_hidden_states=ck2, encoder_attention_mask=mask_k2, timestep=0.3)
            assert lib_k.steps[-1]["cfg_context_key"] == 3

            # (b) Qwen-Image-2.1: inference_mode encoder_hidden_states + split-CFG reopen + rotation
            xq = torch.randn(1, 64, 4, 4, dtype=torch.bfloat16)
            cq1 = torch.randn(1, 6, 4096, dtype=torch.float32)
            cq2 = torch.randn(1, 6, 4096, dtype=torch.float32)
            assert cq1.is_inference()
            mq(xq, encoder_hidden_states=cq1, timestep=0.9)
            mq(xq, encoder_hidden_states=cq1, timestep=0.5)
            assert [s["cfg_context_key"] for s in lib_q.steps[-2:]] == [1, 1]
            mq(xq, encoder_hidden_states=cq2, timestep=0.4)
            assert len(lib_q.sessions) == 2
            mq(xq, encoder_hidden_states=cq1, timestep=0.3)
            assert lib_q.steps[-1]["cfg_context_key"] == 2

            # (c) LTX-2.5: inference_mode encoder_hidden_states + audio_encoder_hidden_states
            vl = torch.randn(1, 128, 2, 2, 2, dtype=torch.bfloat16)
            al = torch.randn(1, 8, 4, 16, dtype=torch.float32)
            vc1 = torch.randn(1, 4, 4096, dtype=torch.float32)
            vc2 = torch.randn(1, 4, 4096, dtype=torch.float32)
            ac1 = torch.randn(1, 4, 2048, dtype=torch.float32)
            ac2 = torch.randn(1, 4, 2048, dtype=torch.float32)
            assert vc1.is_inference() and ac1.is_inference()
            ml(vl, audio_hidden_states=al, encoder_hidden_states=vc1, audio_encoder_hidden_states=ac1, timestep=0.9)
            ml(vl, audio_hidden_states=al, encoder_hidden_states=vc1, audio_encoder_hidden_states=ac1, timestep=0.5)
            assert [s["cfg_context_key"] for s in lib_l.steps[-2:]] == [1, 1]
            ml(vl, audio_hidden_states=al, encoder_hidden_states=vc1, audio_encoder_hidden_states=ac2, timestep=0.4)
            assert lib_l.steps[-1]["cfg_context_key"] == 2
            ml(vl, audio_hidden_states=al, encoder_hidden_states=vc2, audio_encoder_hidden_states=ac2, timestep=0.3)
            assert lib_l.steps[-1]["cfg_context_key"] == 3

            # (d) MiniMax-H3: inference_mode encoder_hidden_states
            vh = torch.ones(1, 24, 2, 4, 4, dtype=torch.bfloat16)
            ah = torch.ones(1, 32, 2, 3, dtype=torch.float32)
            ch1 = torch.randn(1, 4, 5120, dtype=torch.float32)
            ch2 = torch.randn(1, 4, 5120, dtype=torch.float32)
            assert ch1.is_inference()
            mh(vh, audio_hidden_states=ah, encoder_hidden_states=ch1, timestep=0.2)
            mh(vh, audio_hidden_states=ah, encoder_hidden_states=ch1, timestep=0.5)
            assert [s["cfg_context_key"] for s in lib_h.steps[-2:]] == [1, 1]
            mh(vh, audio_hidden_states=ah, encoder_hidden_states=ch2, timestep=0.6)
            assert lib_h.steps[-1]["cfg_context_key"] == 2

        # (e) Inference tensors passed into forward() outside torch.inference_mode() (TextEncoder -> caller pattern)
        mk(torch.randn(1, 64, 2, 2, dtype=torch.bfloat16), encoder_hidden_states=ck1, encoder_attention_mask=mask_k1, timestep=0.2)
        assert lib_k.steps[-1]["cfg_context_key"] == 1

        # (f) Explicit cache_context remains 0-sync for inference tensors
        with mk.cache_context("explicit_inf"):
            assert mk._context_fingerprint(ck1, 0) == ("explicit_inf", 0)

        # (g) Distinguish inference tensor (ver == -1) vs normal tensor (ver >= 0) at same data_ptr & shape
        shared_buf = bytearray(1 * 4 * 2560 * 4)
        t_norm = torch.frombuffer(shared_buf, dtype=torch.float32).reshape(1, 4, 2560)
        with torch.inference_mode():
            t_inf = torch.frombuffer(shared_buf, dtype=torch.float32).reshape(1, 4, 2560)
        assert t_norm.data_ptr() == t_inf.data_ptr()
        assert t_norm.shape == t_inf.shape
        assert t_norm.stride() == t_inf.stride()
        assert not t_norm.is_inference()
        assert t_inf.is_inference()

        mk.end_session_if_open()
        fp_norm = mk._context_fingerprint(t_norm, 0)
        fp_inf = mk._context_fingerprint(t_inf, 0)
        assert fp_norm[0] == "ptr" and fp_inf[0] == "ptr"
        assert fp_norm[1][0][1] >= 0
        assert fp_inf[1][0][1] == -1
        assert fp_norm != fp_inf

        # End-to-end forward() rotation between same-address/same-shape normal vs inference tensor
        mk.end_session_if_open()
        xk_shared = torch.randn(1, 64, 2, 2, dtype=torch.bfloat16)
        mk(xk_shared, encoder_hidden_states=t_norm, timestep=0.9)
        mk(xk_shared, encoder_hidden_states=t_inf, timestep=0.5)
        assert [s["cfg_context_key"] for s in lib_k.steps[-2:]] == [1, 2]
        assert item_calls["n"] == 0

        # (h) Overflow fallback (>16 distinct data_ptr) works cleanly on inference tensors
        monkeypatch.undo()
        mk.end_session_if_open()
        for idx in range(16):
            mk._context_fingerprint(torch.full((1, 2, 4), float(idx + 1)), 0)
        with torch.inference_mode():
            t_inf_overflow = torch.tensor([[[10.0, 20.0, 30.0]]], dtype=torch.float32)
        fp_overflow = mk._context_fingerprint(t_inf_overflow, 0)
        assert fp_overflow == ("val", (((1, 1, 3), torch.float32, (10.0, 20.0, 30.0)),), 0)
    finally:
        mk.close()
        mq.close()
        ml.close()
        mh.close()


# ── Test 44 (U-C04): Vectorized LTX-2.5 video & audio timestep validation (<=1 D2H) ──


def test_ltx25_timestep_vectorized_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lib = FakeQFLib()
    ckpt = _make_dummy_checkpoint(
        tmp_path / "ltx25_vec_ts.safetensors",
        tensor_keys=[
            "model.diffusion_model.video_embeddings_connector.w",
            "model.diffusion_model.audio_embeddings_connector.w",
        ],
    )
    ml = QuantFuncLTX25Transformer3DModel.from_pretrained(ckpt, lib=lib, torch_dtype=torch.float32)

    real_tolist = torch.Tensor.tolist
    tolist_calls = {"n": 0}

    def _forbid_item(self: torch.Tensor) -> Any:
        raise AssertionError("Tensor.item() must NOT be called in vectorized LTX-2.5 timestep validation")

    def _spy_tolist(self: torch.Tensor) -> Any:
        tolist_calls["n"] += 1
        return real_tolist(self)

    monkeypatch.setattr(torch.Tensor, "item", _forbid_item)
    monkeypatch.setattr(torch.Tensor, "tolist", _spy_tolist)

    try:
        # 1. 0D & 1D video/audio timesteps: <=1 tolist D2H, 0 .item()
        tolist_calls["n"] = 0
        s0, sc0 = ml._extract_video_sigma_and_frame_scales(torch.tensor(500.0), None, batch=1, ppf=16, pph=2, ppw=2)
        assert tolist_calls["n"] <= 1
        assert s0 == pytest.approx([0.5]) and sc0 is None

        tolist_calls["n"] = 0
        s1, sc1 = ml._extract_video_sigma_and_frame_scales(
            torch.tensor([800.0, 400.0]), None, batch=2, ppf=16, pph=2, ppw=2
        )
        assert tolist_calls["n"] <= 1
        assert s1 == pytest.approx([0.8, 0.4]) and sc1 is None

        tolist_calls["n"] = 0
        a1 = ml._extract_audio_frame_scales(torch.tensor([0.5]), [0.5], batch=1, audio_rows=16)
        assert tolist_calls["n"] <= 1
        assert a1 is None

        # 2. Multi-dim I2V video (F=16, H=2, W=2) & audio (La=16): STRICTLY 1 D2H each, 0 .item()
        f_count = 16
        expected_vid_scales = [round(i / (f_count - 1), 4) for i in range(f_count)]
        vid_t_2d = torch.tensor(
            [[sc * 1000.0 for sc in expected_vid_scales for _ in range(4)]],
            dtype=torch.float32,
        )
        tolist_calls["n"] = 0
        sv, vid_scales = ml._extract_video_sigma_and_frame_scales(
            vid_t_2d, None, batch=1, ppf=f_count, pph=2, ppw=2
        )
        assert tolist_calls["n"] == 1
        assert sv == pytest.approx([1.0])
        assert vid_scales == pytest.approx(expected_vid_scales, abs=1e-4)

        # 5D video timestep [B=1, C=1, F=16, H=2, W=2]
        vid_t_5d = vid_t_2d.reshape(1, 1, f_count, 2, 2)
        tolist_calls["n"] = 0
        sv5, vid_scales5 = ml._extract_video_sigma_and_frame_scales(
            vid_t_5d, None, batch=1, ppf=f_count, pph=2, ppw=2
        )
        assert tolist_calls["n"] == 1
        assert sv5 == pytest.approx([1.0])
        assert vid_scales5 == pytest.approx(expected_vid_scales, abs=1e-4)

        # Multi-dim audio timestep [B=1, La=16, 4] & 4D [B=1, 8, La=16, 16]
        expected_aud_scales = [0.0 if i < 4 else 1.0 if i >= 12 else 0.5 for i in range(f_count)]
        aud_t_3d = torch.tensor(
            [[[sc * 1000.0] * 4 for sc in expected_aud_scales]],
            dtype=torch.float32,
        )
        tolist_calls["n"] = 0
        aud_scales = ml._extract_audio_frame_scales(aud_t_3d, [1.0], batch=1, audio_rows=f_count)
        assert tolist_calls["n"] == 1
        assert aud_scales == pytest.approx(expected_aud_scales)

        aud_t_4d = torch.zeros(1, 8, f_count, 16, dtype=torch.float32)
        for r, sc in enumerate(expected_aud_scales):
            aud_t_4d[:, :, r, :] = sc * 1000.0
        tolist_calls["n"] = 0
        aud_scales4 = ml._extract_audio_frame_scales(aud_t_4d, [1.0], batch=1, audio_rows=f_count)
        assert tolist_calls["n"] == 1
        assert aud_scales4 == pytest.approx(expected_aud_scales)

        # 3. All 5 negative categories on BOTH video and audio (NaN, +Inf, -Inf mixed, negative, intra-frame variance, batch mismatch)
        # (a) NaN
        bad_nan_v = vid_t_2d.clone()
        bad_nan_v[0, 5] = float("nan")
        with pytest.raises(ValueError, match="finite"):
            ml._extract_video_sigma_and_frame_scales(bad_nan_v, None, batch=1, ppf=f_count, pph=2, ppw=2)

        bad_nan_a = aud_t_3d.clone()
        bad_nan_a[0, 3, 2] = float("nan")
        with pytest.raises(ValueError, match="finite"):
            ml._extract_audio_frame_scales(bad_nan_a, [1.0], batch=1, audio_rows=f_count)

        # (b) +Inf and -Inf mixed with positive (lo=-inf, hi=positive specifically kills missing isfinite(lo) check!)
        bad_pinf_v = vid_t_2d.clone()
        bad_pinf_v[0, 4] = float("inf")
        with pytest.raises(ValueError, match="finite"):
            ml._extract_video_sigma_and_frame_scales(bad_pinf_v, None, batch=1, ppf=f_count, pph=2, ppw=2)

        bad_ninf_v = torch.ones(1, f_count * 4, dtype=torch.float32)
        bad_ninf_v[0, 4] = float("-inf")
        with pytest.raises(ValueError, match="finite"):
            ml._extract_video_sigma_and_frame_scales(bad_ninf_v, None, batch=1, ppf=f_count, pph=2, ppw=2)

        bad_pinf_a = aud_t_3d.clone()
        bad_pinf_a[0, 1, 0] = float("inf")
        with pytest.raises(ValueError, match="finite"):
            ml._extract_audio_frame_scales(bad_pinf_a, [1.0], batch=1, audio_rows=f_count)

        bad_ninf_a = torch.ones(1, f_count, 4, dtype=torch.float32)
        bad_ninf_a[0, 2, 1] = float("-inf")
        with pytest.raises(ValueError, match="finite"):
            ml._extract_audio_frame_scales(bad_ninf_a, [1.0], batch=1, audio_rows=f_count)

        # 1D NaN / Inf / negative
        with pytest.raises(ValueError, match="finite"):
            ml._extract_video_sigma_and_frame_scales(torch.tensor([float("nan")]), None, batch=1, ppf=4, pph=2, ppw=2)
        with pytest.raises(ValueError, match="non-negative"):
            ml._extract_video_sigma_and_frame_scales(torch.tensor([-0.1]), None, batch=1, ppf=4, pph=2, ppw=2)
        with pytest.raises(ValueError, match="finite"):
            ml._extract_audio_frame_scales(torch.tensor([float("inf")]), [0.5], batch=1, audio_rows=4)
        with pytest.raises(ValueError, match="non-negative"):
            ml._extract_audio_frame_scales(torch.tensor([-0.1]), [0.5], batch=1, audio_rows=4)

        # (c) Negative finite value
        bad_neg_v = vid_t_2d.clone()
        bad_neg_v[0, 0] = -0.25
        with pytest.raises(ValueError, match="non-negative"):
            ml._extract_video_sigma_and_frame_scales(bad_neg_v, None, batch=1, ppf=f_count, pph=2, ppw=2)

        bad_neg_a = aud_t_3d.clone()
        bad_neg_a[0, 0, 0] = -0.25
        with pytest.raises(ValueError, match="non-negative"):
            ml._extract_audio_frame_scales(bad_neg_a, [1.0], batch=1, audio_rows=f_count)

        # (d) Intra-frame / intra-row variance > 1e-4
        bad_var_v = vid_t_2d.clone()
        bad_var_v[0, 4] += 10.0  # frame 1 element 0 diverges from elements 1..3
        with pytest.raises(ValueError, match="within latent frame"):
            ml._extract_video_sigma_and_frame_scales(bad_var_v, None, batch=1, ppf=f_count, pph=2, ppw=2)

        bad_var_a = aud_t_3d.clone()
        bad_var_a[0, 5, 0] = 0.0  # row 5 diverges
        with pytest.raises(ValueError, match="within audio row"):
            ml._extract_audio_frame_scales(bad_var_a, [1.0], batch=1, audio_rows=f_count)

        # (e) Batch scale mismatch (batch=2)
        b2_vid = torch.cat([vid_t_2d, torch.ones_like(vid_t_2d) * 1000.0], dim=0)
        with pytest.raises(ValueError, match="must match across batch"):
            ml._extract_video_sigma_and_frame_scales(b2_vid, None, batch=2, ppf=f_count, pph=2, ppw=2)

        b2_aud = torch.cat([aud_t_3d, torch.ones_like(aud_t_3d) * 1000.0], dim=0)
        with pytest.raises(ValueError, match="must match across batch"):
            ml._extract_audio_frame_scales(b2_aud, [1.0, 1.0], batch=2, audio_rows=f_count)

        # 4. Additional branch coverage: 1D + sigma_override, empty 1D, 1D len < batch, 2D [B, F],
        #    multi-dim + tensor/scalar sigma_override, invalid 5D / non-5D, scalar audio, audio shapes,
        #    all-zero denom == 0.0, and full-denoise >= 0.9999 -> None.
        sv_ov1, sc_ov1 = ml._extract_video_sigma_and_frame_scales(
            torch.tensor([500.0]), torch.tensor([250.0]), batch=1, ppf=f_count, pph=2, ppw=2
        )
        assert sv_ov1 == pytest.approx([0.25]) and sc_ov1 is None

        with pytest.raises(ValueError, match="non-empty"):
            ml._extract_video_sigma_and_frame_scales(torch.tensor([]), None, batch=1, ppf=f_count, pph=2, ppw=2)
        with pytest.raises(ValueError, match="does not match batch size"):
            ml._extract_video_sigma_and_frame_scales(
                torch.tensor([500.0, 400.0]), None, batch=3, ppf=f_count, pph=2, ppw=2
            )
        with pytest.raises(ValueError, match="multi-dim video_timestep batch"):
            ml._extract_video_sigma_and_frame_scales(
                torch.ones(2, f_count * 4), None, batch=1, ppf=f_count, pph=2, ppw=2
            )
        with pytest.raises(ValueError, match="per-item shape"):
            ml._extract_video_sigma_and_frame_scales(
                torch.ones(1, 1, 3, 2, 2), None, batch=1, ppf=5, pph=2, ppw=2
            )
        with pytest.raises(ValueError, match="per-item shape"):
            ml._extract_video_sigma_and_frame_scales(
                torch.ones(1, 3), None, batch=1, ppf=f_count, pph=2, ppw=2
            )

        # 2D [B, F] + scalar sigma_override and batch=2 tensor sigma_override
        vid_bf = torch.tensor([[sc * 1000.0 for sc in expected_vid_scales]], dtype=torch.float32)
        sv_bf, sc_bf = ml._extract_video_sigma_and_frame_scales(
            vid_bf, 800.0, batch=1, ppf=f_count, pph=2, ppw=2
        )
        assert sv_bf == pytest.approx([0.8])
        assert sc_bf == pytest.approx([min(1.0, (sc * 1000.0) / 800.0) for sc in expected_vid_scales], abs=1e-4)

        vid_bf_b2 = vid_bf.repeat(2, 1)
        sv_bf_b2, sc_bf_b2 = ml._extract_video_sigma_and_frame_scales(
            vid_bf_b2, torch.tensor([1000.0, 1000.0]), batch=2, ppf=f_count, pph=2, ppw=2
        )
        assert sv_bf_b2 == pytest.approx([1.0, 1.0])
        assert sc_bf_b2 == pytest.approx(expected_vid_scales, abs=1e-4)

        # Video all-zero (denom == 0.0 -> 1.0 scales -> None) & near-1.0 (>= 0.9999 -> None)
        sv_zero, sc_zero = ml._extract_video_sigma_and_frame_scales(
            torch.zeros(1, f_count), None, batch=1, ppf=f_count, pph=2, ppw=2
        )
        assert sv_zero == pytest.approx([0.0]) and sc_zero is None
        vid_full = torch.full((1, f_count), 1000.0, dtype=torch.float32)
        vid_full[0, 0] = 999.95
        sv_full, sc_full = ml._extract_video_sigma_and_frame_scales(
            vid_full, None, batch=1, ppf=f_count, pph=2, ppw=2
        )
        assert sv_full == pytest.approx([1.0]) and sc_full is None

        # Audio: scalar Python float, batch mismatch, [B, audio_rows], non-canonical % audio_rows == 0,
        # invalid shape, all-zero denom == 0.0, and full denoise >= 0.9999 -> None
        assert ml._extract_audio_frame_scales(0.5, [0.5], batch=1, audio_rows=f_count) is None
        with pytest.raises(ValueError, match="audio_timestep batch"):
            ml._extract_audio_frame_scales(aud_t_3d.repeat(2, 1, 1), [1.0], batch=1, audio_rows=f_count)
        assert ml._extract_audio_frame_scales(
            torch.tensor([[sc * 1000.0 for sc in expected_aud_scales]]), [1.0], batch=1, audio_rows=f_count
        ) == pytest.approx(expected_aud_scales)
        aud_noncanon = torch.tensor(
            [[sc * 1000.0 for sc in expected_aud_scales for _ in range(4)]],
            dtype=torch.float32,
        ).reshape(1, f_count, 2, 2)
        assert ml._extract_audio_frame_scales(aud_noncanon, [1.0], batch=1, audio_rows=f_count) == pytest.approx(
            expected_aud_scales
        )
        with pytest.raises(ValueError, match="does not align with audio_rows"):
            ml._extract_audio_frame_scales(torch.ones(1, 3), [1.0], batch=1, audio_rows=f_count)
        assert ml._extract_audio_frame_scales(
            torch.zeros(1, f_count, 4), [0.0], batch=1, audio_rows=f_count
        ) is None
        aud_full = torch.full((1, f_count, 4), 1000.0, dtype=torch.float32)
        aud_full[0, 0, :] = 999.95
        assert ml._extract_audio_frame_scales(aud_full, [1.0], batch=1, audio_rows=f_count) is None
    finally:
        ml.close()


# ── Test 45: Keepalive lifecycle (Tier-2 18-round, Tier-3, OOM/pre-step, meta), stride & batch=2 ──


def test_context_fingerprint_lifecycle_stride_and_error_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lib_k, lib_q, lib_l, lib_h = FakeQFLib(), FakeQFLib(), FakeQFLib(), FakeQFLib(echo_scale=1.0)
    ckpt_k = _make_dummy_checkpoint(tmp_path / "lc_krea2.safetensors")
    ckpt_q = _make_dummy_checkpoint(tmp_path / "lc_qi21.safetensors")
    ckpt_l = _make_dummy_checkpoint(
        tmp_path / "lc_ltx25.safetensors",
        tensor_keys=[
            "model.diffusion_model.video_embeddings_connector.w",
            "model.diffusion_model.audio_embeddings_connector.w",
        ],
    )
    ckpt_h = _make_dummy_checkpoint(tmp_path / "lc_h3.safetensors")

    mk = QuantFuncKrea2Transformer2DModel.from_pretrained(ckpt_k, lib=lib_k, torch_dtype=torch.float32)
    mq = QuantFuncQwenImage21Transformer2DModel.from_pretrained(ckpt_q, lib=lib_q, torch_dtype=torch.float32)
    ml = QuantFuncLTX25Transformer3DModel.from_pretrained(ckpt_l, lib=lib_l, torch_dtype=torch.float32)
    mh = QuantFuncMiniMaxH3Transformer3DModel.from_pretrained(ckpt_h, lib=lib_h, torch_dtype=torch.float32)
    try:
        # 1. _extract_batch_sigmas: empty, batch > 1, len < batch
        with pytest.raises(ValueError, match="non-empty"):
            mk._extract_batch_sigmas(torch.tensor([]), 1)
        assert mk._extract_batch_sigmas(torch.tensor([0.9, 0.5]), 2) == pytest.approx([0.9, 0.5])
        with pytest.raises(ValueError, match="does not match batch size"):
            mk._extract_batch_sigmas(torch.tensor([0.9, 0.5]), 3)

        # 2. Overflow n == 0 empty tensor in _context_fingerprint
        for idx in range(16):
            mk._context_fingerprint(torch.full((1, 2, 4), float(idx + 1)), 0)
        assert mk._context_fingerprint(torch.empty(0, dtype=torch.float32), 0) == (
            "val",
            (((0,), torch.float32, (0.0, 0.0, 0.0)),),
            0,
        )
        mk._session_ctx_keepalive.clear()

        # 3. Transposed view m1 vs m1.t() non-collision (same data_ptr, _version, shape, dtype, device; diff stride!)
        m1 = torch.arange(16, dtype=torch.float32).reshape(4, 4)
        m2 = m1.t()
        assert m1.data_ptr() == m2.data_ptr()
        assert m1.shape == m2.shape
        assert m1.stride() != m2.stride()
        assert mk._context_fingerprint(m1, 0) != mk._context_fingerprint(m2, 0)
        mk._session_ctx_keepalive.clear()

        # End-to-end square 4D Krea-2 transposed prompt rotates cfg_context_key from 1 -> 2
        xk_sq = torch.randn(1, 64, 2, 2, dtype=torch.float32)
        ck_sq = torch.arange(1 * 12 * 12 * 2560, dtype=torch.float32).reshape(1, 12, 12, 2560)
        ck_sq_t = ck_sq.transpose(1, 2)
        assert ck_sq.data_ptr() == ck_sq_t.data_ptr()
        assert ck_sq.shape == ck_sq_t.shape
        assert ck_sq.stride() != ck_sq_t.stride()
        mk(xk_sq, encoder_hidden_states=ck_sq, timestep=0.9)
        mk(xk_sq, encoder_hidden_states=ck_sq_t, timestep=0.9)
        assert [s["cfg_context_key"] for s in lib_k.steps[-2:]] == [1, 2]
        mk.end_session_if_open()
        lib_k.sessions.clear()
        lib_k.steps.clear()

        # 4. batch=2 0-sync across all 4 models + optional second ctx None on krea2/ltx25
        item_calls = {"n": 0}

        def _forbid_item(self: torch.Tensor) -> Any:
            item_calls["n"] += 1
            raise AssertionError("Tensor.item() forbidden in 0-sync forward path")

        monkeypatch.setattr(torch.Tensor, "item", _forbid_item)

        # Krea-2 batch=2, encoder_attention_mask=None
        out_k2 = mk(
            torch.randn(2, 64, 2, 2),
            encoder_hidden_states=torch.randn(2, 4, 2560),
            encoder_attention_mask=None,
            timestep=torch.tensor([0.9, 0.8]),
        ).sample
        assert out_k2.shape == (2, 64, 2, 2)

        # Qwen-Image-2.1 batch=2
        out_q2 = mq(
            torch.randn(2, 64, 4, 4),
            encoder_hidden_states=torch.randn(2, 4, 4096),
            timestep=torch.tensor([0.9, 0.8]),
        ).sample
        assert out_q2.shape == (2, 64, 4, 4)

        # LTX-2.5 batch=2, audio_encoder_hidden_states=None & video-only (audio_hidden_states=None)
        out_l2 = ml(
            torch.randn(2, 128, 2, 2, 2),
            audio_hidden_states=torch.randn(2, 8, 4, 16),
            encoder_hidden_states=torch.randn(2, 4, 4096),
            audio_encoder_hidden_states=None,
            timestep=torch.tensor([0.9, 0.8]),
        )
        assert out_l2[0].shape == (2, 128, 2, 2, 2)
        out_l_vid_only = ml(
            torch.randn(1, 128, 2, 2, 2),
            audio_hidden_states=None,
            encoder_hidden_states=torch.randn(1, 4, 4096),
            audio_encoder_hidden_states=None,
            timestep=0.9,
        ).sample
        assert out_l_vid_only.shape == (1, 128, 2, 2, 2)

        # MiniMax-H3 batch=2
        out_h2 = mh(
            torch.ones(2, 24, 2, 4, 4),
            audio_hidden_states=torch.ones(2, 32, 2, 3),
            encoder_hidden_states=torch.randn(2, 4, 5120),
            timestep=0.25,
        )
        assert out_h2[0].shape == (2, 24, 2, 4, 4)
        assert item_calls["n"] == 0

        # 5. Tier-2 18-round auto-reopen keepalive reset: 0 .item() on round 17/18, consistent cfg_context_key=1
        mk.end_session_if_open()
        lib_k.sessions.clear()
        lib_k.steps.clear()
        xk1 = torch.randn(1, 64, 2, 2)
        for _rnd in range(18):
            prompt_r = torch.randn(1, 4, 2560)
            mk(xk1, encoder_hidden_states=prompt_r, timestep=0.9)
            assert len(mk._session_ctx_keepalive) == 1
            assert lib_k.steps[-1]["cfg_context_key"] == 1
            mk(xk1, encoder_hidden_states=prompt_r, timestep=0.5)
            assert len(mk._session_ctx_keepalive) == 1
            assert lib_k.steps[-1]["cfg_context_key"] == 1
        assert len(lib_k.sessions) == 18
        assert item_calls["n"] == 0
        monkeypatch.undo()

        # 6. Tier-3 SamplingSession clears prior keepalive on __enter__ & clears on normal/error __exit__
        assert len(mk._session_ctx_keepalive) == 1
        with mk.sampling_session(width=16, height=16, num_steps=2, max_context_dims=(1, 64, 2560)):
            assert len(mk._session_ctx_keepalive) == 0
            mk(xk1, encoder_hidden_states=torch.randn(1, 4, 2560), timestep=0.9)
            assert len(mk._session_ctx_keepalive) == 1
        assert len(mk._session_ctx_keepalive) == 0

        with pytest.raises(RuntimeError, match="tier3 abort"):
            with mk.sampling_session(width=16, height=16, num_steps=2, max_context_dims=(1, 64, 2560)):
                mk(xk1, encoder_hidden_states=torch.randn(1, 4, 2560), timestep=0.9)
                assert len(mk._session_ctx_keepalive) == 1
                raise RuntimeError("tier3 abort")
        assert len(mk._session_ctx_keepalive) == 0

        # 7. End-to-end forward() producer_stream passthrough to session_begin AND step
        mk.end_session_if_open()
        custom_stream = 0xCAFEBABE
        monkeypatch.setattr(mk, "_resolve_producer_stream", lambda t: custom_stream)
        mk(xk1, encoder_hidden_states=torch.randn(1, 4, 2560), timestep=0.9)
        assert lib_k.sessions[-1]["producer_stream"] == custom_stream
        assert lib_k.steps[-1]["producer_stream"] == custom_stream
        monkeypatch.undo()

        # 8. Exception zero-retention: session_begin OOM, pre-step prep OOM (qwenimage21/ltx25/minimax_h3), to("meta")
        # (a) session_begin OOM with previously open session
        assert len(mk._session_ctx_keepalive) == 1
        orig_k_begin = mk._handle.session_begin

        def _oom_begin(*args: Any, **kwargs: Any) -> Any:
            raise OutOfMemoryError("oom session_begin")

        mk._handle.session_begin = _oom_begin  # type: ignore[method-assign]
        with pytest.raises(OutOfMemoryError, match="oom session_begin"):
            mk(xk1, encoder_hidden_states=torch.randn(1, 4, 2560), timestep=0.95)
        mk._handle.session_begin = orig_k_begin  # type: ignore[method-assign]
        assert len(mk._session_ctx_keepalive) == 0
        assert not mk._session_is_open()

        # (b) pre-step prep OOM after _ensure_session_step: qwenimage21 ref_i prep
        xq1 = torch.randn(1, 64, 4, 4)
        cq1 = torch.randn(1, 8, 4096)
        bad_ref = torch.randn(1, 64, 4, 4)

        class _BoomTensor:
            shape = bad_ref.shape

            def to(self, *args: Any, **kwargs: Any) -> Any:
                raise OutOfMemoryError("oom ref prep")

        mq._session_ctx_keepalive.clear()
        orig_validate = mq._validate_refs_and_slots
        monkeypatch.setattr(mq, "_validate_refs_and_slots", lambda refs, slots, txt_len, batch: [0])
        with pytest.raises(OutOfMemoryError, match="oom ref prep"):
            mq(
                xq1,
                encoder_hidden_states=cq1,
                timestep=0.9,
                ref_latents=[_BoomTensor()],  # type: ignore[list-item]
            )
        monkeypatch.setattr(mq, "_validate_refs_and_slots", orig_validate)
        assert len(mq._session_ctx_keepalive) == 0
        assert not mq._session_is_open()

        # (c) pre-step prep OOM after _ensure_session_step: ltx25 & minimax_h3 audio scratch
        orig_l_scratch = ml._ensure_scratch

        def _oom_l_aud(key: str, *args: Any, **kwargs: Any) -> torch.Tensor:
            if key == "ltx25_aud_out":
                raise OutOfMemoryError("oom ltx25 aud")
            return orig_l_scratch(key, *args, **kwargs)

        monkeypatch.setattr(ml, "_ensure_scratch", _oom_l_aud)
        with pytest.raises(OutOfMemoryError, match="oom ltx25 aud"):
            ml(
                torch.randn(1, 128, 2, 2, 2),
                audio_hidden_states=torch.randn(1, 8, 4, 16),
                encoder_hidden_states=torch.randn(1, 4, 4096),
                audio_encoder_hidden_states=torch.randn(1, 4, 2048),
                timestep=0.9,
            )
        monkeypatch.undo()
        assert len(ml._session_ctx_keepalive) == 0
        assert not ml._session_is_open()

        orig_h_scratch = mh._ensure_scratch

        def _oom_h_aud(key: str, *args: Any, **kwargs: Any) -> torch.Tensor:
            if key == "h3_aud_out":
                raise OutOfMemoryError("oom h3 aud")
            return orig_h_scratch(key, *args, **kwargs)

        monkeypatch.setattr(mh, "_ensure_scratch", _oom_h_aud)
        with pytest.raises(OutOfMemoryError, match="oom h3 aud"):
            mh(
                torch.ones(1, 24, 2, 4, 4),
                audio_hidden_states=torch.ones(1, 32, 2, 3),
                encoder_hidden_states=torch.randn(1, 4, 5120),
                timestep=0.25,
            )
        monkeypatch.undo()
        assert len(mh._session_ctx_keepalive) == 0
        assert not mh._session_is_open()

        # (d) to("meta") clears _session_ctx_keepalive (both cpu->meta and meta->meta)
        mk(xk1, encoder_hidden_states=torch.randn(1, 4, 2560), timestep=0.9)
        assert len(mk._session_ctx_keepalive) == 1
        mk.to("meta")
        assert len(mk._session_ctx_keepalive) == 0
        mk._session_ctx_keepalive[999] = xk1
        mk.to("meta")
        assert len(mk._session_ctx_keepalive) == 0
    finally:
        mk.close()
        mq.close()
        ml.close()
        mh.close()


def test_base_transformer_sol_profile_shorthand_and_wire_session(tmp_path: Path) -> None:
    ckpt = _write_safetensors(
        tmp_path / "krea2-sol-prof.safetensors",
        {"dummy.weight": ([2], "F32", struct.pack("<2f", 1.0, 2.0))},
    )
    lib = FakeQFLib()
    xfm = QuantFuncKrea2Transformer2DModel.from_pretrained(
        ckpt,
        lib=lib,
        torch_dtype=torch.float32,
        sol_config="balanced",
    )
    try:
        assert xfm.sol_config == SolConfig.from_profile("balanced")
        opts = xfm._build_base_session_options()
        assert opts["sparse"] == {
            "enabled": True,
            "profile": "balanced",
            "min_tokens": 0,
            "sink_conditioning": "exact_kv_and_rows",
            "window": None,
            "first_steps_dense": 1,
            "last_steps_dense": 1,
        }
        # End-to-end forward triggers QFEngineHandle.session_begin through SPARSE_SUBKEY_ALLOWLIST
        x = torch.randn(1, 64, 4, 4, dtype=torch.float32)
        ctx = torch.randn(1, 8, 2560, dtype=torch.float32)
        xfm(x, encoder_hidden_states=ctx, timestep=0.5)
        assert len(lib.sessions) == 1
        assert lib.sessions[0]["options"]["sparse"]["profile"] == "balanced"
        assert lib.sessions[0]["options"]["sparse"]["last_steps_dense"] == 1

        xfm.sol_config = "off"
        assert xfm.sol_config == SolConfig.from_profile("off")
        assert "sparse" not in xfm._build_base_session_options()

        with pytest.raises(ValueError, match="Sol profile"):
            xfm.set_sol("unknown_profile")
        with pytest.raises(TypeError, match="sol_config"):
            xfm.set_sol({"profile": "balanced"})  # type: ignore[arg-type]
    finally:
        xfm.close()


# ── Parity Track A Tests: H3 preset keys (G4) & base.py total_steps (G8) ─────


def _assert_h3_preset_keys(cfg: Any) -> None:
    assert cfg["qf_adaln_fold_rank"] == 8
    assert cfg["qf_adaln_fold_dropped_resq"] == 50
    assert cfg["qf_refiner_a4w4"] is True


def test_minimax_h3_preset_contains_adaln_fold_and_refiner_keys(tmp_path: Path) -> None:
    preset_path = (
        Path(__file__).resolve().parent.parent
        / "quantfunc"
        / "presets"
        / "minimax_h3"
        / "transformer"
        / "config.json"
    )
    raw = json.loads(preset_path.read_text(encoding="utf-8"))
    _assert_h3_preset_keys(raw)

    resolved_cfg, _ = checkpoint.resolve_transformer_config("minimax_h3")
    _assert_h3_preset_keys(resolved_cfg)

    ckpt = _make_dummy_checkpoint(tmp_path / "minimax_h3_preset_test.safetensors")
    mh = QuantFuncMiniMaxH3Transformer3DModel.from_pretrained(ckpt, lib=FakeQFLib(), torch_dtype=torch.float32)
    try:
        _assert_h3_preset_keys(mh.config)
    finally:
        mh.close()

    # Mutation M4: deleting or altering any of the 3 preset keys turns assertions red
    for key, bad_val in (
        ("qf_adaln_fold_rank", 4),
        ("qf_adaln_fold_dropped_resq", 25),
        ("qf_refiner_a4w4", False),
    ):
        mut_deleted = dict(raw)
        del mut_deleted[key]
        with pytest.raises((AssertionError, KeyError)):
            _assert_h3_preset_keys(mut_deleted)

        mut_wrong = dict(raw)
        mut_wrong[key] = bad_val
        with pytest.raises(AssertionError):
            _assert_h3_preset_keys(mut_wrong)


def test_base_transformer_passes_total_steps_to_sol(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ckpt = _write_safetensors(
        tmp_path / "krea2-sol-steps.safetensors",
        {"dummy.weight": ([2], "F32", struct.pack("<2f", 1.0, 2.0))},
    )
    lib = FakeQFLib()
    xfm = QuantFuncKrea2Transformer2DModel.from_pretrained(
        ckpt,
        lib=lib,
        torch_dtype=torch.float32,
        sol_config="balanced",
    )
    try:
        # 5. Fallback None when _default_steps == DEFAULT_AUTO_SESSION_MAX_STEPS (256)
        opts_default = xfm._build_base_session_options()
        assert opts_default["sparse"]["first_steps_dense"] == 1
        assert opts_default["sparse"]["last_steps_dense"] == 1
        assert "plan_interval" not in opts_default["sparse"]

        # 4. Non-default _default_steps (5) -> recovers tail 1, plan_interval=1; tiny (2) -> tail 0
        xfm.set_default_steps(5)
        opts_ds5 = xfm._build_base_session_options()
        assert opts_ds5["sparse"]["last_steps_dense"] == 1
        assert opts_ds5["sparse"]["plan_interval"] == 1

        # End-to-end forward uses non-default _default_steps for sparse options
        x = torch.randn(1, 64, 4, 4, dtype=torch.float32)
        ctx = torch.randn(1, 8, 2560, dtype=torch.float32)
        xfm(x, encoder_hidden_states=ctx, timestep=0.5)
        assert lib.sessions[-1]["options"]["sparse"]["plan_interval"] == 1
        assert lib.sessions[-1]["options"]["sparse"]["last_steps_dense"] == 1
        xfm.end_session_if_open()

        # Tiny schedule (2 steps) clamps tail to 0 while keeping plan_interval=1
        xfm.set_default_steps(2)
        opts_ds2 = xfm._build_base_session_options()
        assert opts_ds2["sparse"]["last_steps_dense"] == 0
        assert opts_ds2["sparse"]["plan_interval"] == 1

        # 3. eff_sigmas overrides non-default _default_steps (both trailing 0.0 and active-only forms)
        xfm.set_sol_sigmas([1.0, 0.85, 0.7, 0.55, 0.4, 0.25, 0.1, 0.0])  # 7 steps
        opts_sig7 = xfm._build_base_session_options()
        assert opts_sig7["sparse"]["last_steps_dense"] == 1
        assert "plan_interval" not in opts_sig7["sparse"]

        # Active-only 2 sigmas overrides _default_steps=10 -> 2 steps -> tail 0, plan_interval=1
        xfm.set_default_steps(10)
        xfm.set_sol_sigmas([1.0, 0.5])
        opts_sig2_active = xfm._build_base_session_options()
        assert opts_sig2_active["sparse"]["last_steps_dense"] == 0
        assert opts_sig2_active["sparse"]["plan_interval"] == 1

        # Active-only 3 sigmas overrides _default_steps=10 -> 3 steps -> F5 tail 1, plan_interval=1
        xfm.set_sol_sigmas([1.0, 0.6, 0.2])
        opts_sig3_active = xfm._build_base_session_options()
        assert opts_sig3_active["sparse"]["last_steps_dense"] == 1
        assert opts_sig3_active["sparse"]["plan_interval"] == 1

        # Explicit sigmas arg overrides _sol_sigmas
        opts_explicit_sig = xfm._build_base_session_options(
            sigmas=[1.0, 0.85, 0.7, 0.55, 0.4, 0.25, 0.1, 0.0]
        )
        assert opts_explicit_sig["sparse"]["last_steps_dense"] == 1
        assert "plan_interval" not in opts_explicit_sig["sparse"]

        # 2. _staged_schedule.num_steps overrides eff_sigmas and _default_steps
        xfm.set_staged_schedule(
            StagedSchedule(sigmas=(1.0, 0.85, 0.7, 0.55, 0.4, 0.25, 0.1, 0.0), num_steps=2)
        )
        opts_sched2 = xfm._build_base_session_options()
        assert opts_sched2["sparse"]["last_steps_dense"] == 0
        assert opts_sched2["sparse"]["plan_interval"] == 1

        # 1. Explicit total_steps overrides _staged_schedule.num_steps, eff_sigmas, and _default_steps
        opts_explicit_steps = xfm._build_base_session_options(total_steps=7)
        assert opts_explicit_steps["sparse"]["last_steps_dense"] == 1
        assert "plan_interval" not in opts_explicit_steps["sparse"]

        # sampling_session forwards total_steps=int(num_steps) across 2, 3, 5, and 8 steps
        xfm.set_staged_schedule(None)
        xfm.set_sol_sigmas(None)
        with xfm.sampling_session(width=256, height=256, num_steps=2, max_context_dims=(1, 64, 2560)):
            assert lib.sessions[-1]["options"]["sparse"]["plan_interval"] == 1
            assert lib.sessions[-1]["options"]["sparse"]["last_steps_dense"] == 0

        with xfm.sampling_session(width=256, height=256, num_steps=3, max_context_dims=(1, 64, 2560)):
            assert lib.sessions[-1]["options"]["sparse"]["plan_interval"] == 1
            assert lib.sessions[-1]["options"]["sparse"]["last_steps_dense"] == 1

        with xfm.sampling_session(width=256, height=256, num_steps=8, max_context_dims=(1, 64, 2560)):
            assert lib.sessions[-1]["options"]["sparse"]["last_steps_dense"] == 1
            assert "plan_interval" not in lib.sessions[-1]["options"]["sparse"]

        # fast profile through transformer preserves last_steps_dense=0 and short plan_interval=1
        xfm.set_sol("fast")
        assert xfm._build_base_session_options(total_steps=20)["sparse"]["last_steps_dense"] == 0
        fast_6 = xfm._build_base_session_options(total_steps=6)["sparse"]
        assert fast_6["last_steps_dense"] == 0 and fast_6["plan_interval"] == 1

        # Negative / bool total_steps fail closed
        for bad_steps in (-1, True):
            with pytest.raises(ValueError):
                xfm._build_base_session_options(total_steps=bad_steps)  # type: ignore[arg-type]

        # Mutation M8 (base.py): dropping total_steps forwarding to to_native breaks sampling_session short-step sparse wire
        xfm.set_sol("balanced")
        orig_to_native = SolConfig.to_native
        monkeypatch.setattr(
            SolConfig,
            "to_native",
            lambda self, sigmas=None, percent_to_sigma_fn=None, *, total_steps=None: orig_to_native(
                self, sigmas=sigmas, percent_to_sigma_fn=percent_to_sigma_fn
            ),
        )
        with xfm.sampling_session(width=256, height=256, num_steps=2, max_context_dims=(1, 64, 2560)):
            mut_sparse = lib.sessions[-1]["options"]["sparse"]
        with pytest.raises(AssertionError):
            assert mut_sparse["last_steps_dense"] == 0 and mut_sparse.get("plan_interval") == 1
    finally:
        xfm.close()


# ── F1 + F2d + F4c (L2): Audio ref gating, noise_aug, LoRA preflight ─────────


def test_minimax_h3_f1_audio_ref_step_gating_and_f2d_noise_aug(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ckpt = _write_safetensors(
        tmp_path / "minimax-h3-track6.safetensors",
        {"dummy.weight": ([2], "F32", struct.pack("<2f", 1.0, 2.0))},
    )
    img_ref = torch.randn(1, 24, 4, 4, dtype=torch.float32)
    aud_ref = torch.randn(1, 32, 2, 3, dtype=torch.float32)
    kf_lat = torch.randn(1, 24, 1, 4, 4, dtype=torch.float32)
    vid_1 = torch.randn(1, 24, 2, 4, 4, dtype=torch.float32)
    aud_1 = torch.randn(1, 32, 2, 3, dtype=torch.float32)
    ctx_1 = torch.randn(1, 6, 5120, dtype=torch.float32)

    neg_spec = {"keyframes": [{"latent": kf_lat, "frame_index": 0}], "refs": [{"kind": "image", "latent": img_ref}]}
    pos_spec = {
        "keyframes": [{"latent": kf_lat, "frame_index": 0}],
        "refs": [{"kind": "image", "latent": img_ref}, {"kind": "audio", "audio_latent": aud_ref}],
    }
    va_spec = {
        "keyframes": [{"latent": kf_lat, "frame_index": 0}],
        "refs": [{"kind": "video_audio", "latent": img_ref.unsqueeze(2), "audio_latent": aud_ref}],
    }
    neg_va_spec = {
        "keyframes": [{"latent": kf_lat, "frame_index": 0}],
        "refs": [{"kind": "video", "latent": img_ref.unsqueeze(2)}],
    }

    # ── (1) Engine with qf_set_host_oom_reclaim_cb present ─────────────────────
    lib_new = FakeQFLib(echo_scale=1.0)
    lib_new.qf_set_host_oom_reclaim_cb = lambda _cb, _ud: 0  # type: ignore[attr-defined]
    m_new = QuantFuncMiniMaxH3Transformer3DModel.from_pretrained(ckpt, lib=lib_new, torch_dtype=torch.float32)
    try:
        # Batch=2 CFG negative-branch-first freezes canonical audio superset + emits 0 then 1 in ONE session
        vid_2 = torch.cat([vid_1, vid_1], dim=0)
        aud_2 = torch.cat([aud_1, aud_1], dim=0)
        ctx_2 = torch.cat([ctx_1, ctx_1], dim=0)
        m_new(
            vid_2,
            audio_hidden_states=aud_2,
            encoder_hidden_states=ctx_2,
            timestep=0.5,
            av_conditions=[neg_spec, pos_spec],
        )
        assert len(lib_new.sessions) == 1
        s0_opts = lib_new.sessions[0]["options"]
        assert s0_opts["audio_ref_step_gating"] is True
        assert "audio_cond_noise_aug" not in s0_opts  # default 1.0 omitted!
        assert [c["kind"] for c in s0_opts["av_conds"]] == ["keyframe", "image", "audio"]
        assert [st["audio_reference_active"] for st in lib_new.steps[-2:]] == [0, 1]

        # Sequential CFG negative-branch-first via set_av_condition_branches + video_audio coupled ref order
        m_new.end_session_if_open()
        m_new.set_av_condition_branches([neg_va_spec, va_spec])
        m_new(vid_1, audio_hidden_states=aud_1, encoder_hidden_states=ctx_1, timestep=0.8, av_conditions=neg_va_spec)
        m_new(vid_1, audio_hidden_states=aud_1, encoder_hidden_states=ctx_1, timestep=0.8, av_conditions=va_spec)
        assert len(lib_new.sessions) == 2  # single session for both branches (ZERO reopen!)
        assert [c["kind"] for c in lib_new.sessions[-1]["options"]["av_conds"]] == ["keyframe", "video_audio"]
        assert [st["audio_reference_active"] for st in lib_new.steps[-2:]] == [0, 1]

        # audio_cond_noise_aug = 0.0 and 0.45 forwarded, including 0-D tensor scalar; reset restores 1.0
        m_new.end_session_if_open()
        m_new.set_av_conditions(refs=[{"kind": "audio", "audio_latent": aud_ref}], audio_cond_noise_aug=torch.tensor(0.0))
        m_new(vid_1, audio_hidden_states=aud_1, encoder_hidden_states=ctx_1, timestep=0.5)
        assert lib_new.sessions[-1]["options"]["audio_cond_noise_aug"] == pytest.approx(0.0)
        assert lib_new.steps[-1]["audio_reference_active"] == 1

        # Changing audio_cond_noise_aug mid-session fails closed
        with pytest.raises(ValueError, match="audio_cond_noise_aug binds session-wide"):
            m_new(vid_1, audio_hidden_states=aud_1, encoder_hidden_states=ctx_1, timestep=0.4, audio_cond_noise_aug=0.5)

        m_new.reset_request_state()
        assert m_new.audio_cond_noise_aug == pytest.approx(1.0)
        m_new(vid_1, audio_hidden_states=aud_1, encoder_hidden_states=ctx_1, timestep=0.5, audio_cond_noise_aug=0.35)
        assert lib_new.sessions[-1]["options"]["audio_cond_noise_aug"] == pytest.approx(0.35)
        assert lib_new.steps[-1]["audio_reference_active"] == 0  # no bound audio refs!

        # Mid-session visual mismatch or late audio addition after audio-free session open fails closed
        m_new.end_session_if_open()
        m_new.set_av_conditions(refs=[{"kind": "image", "latent": img_ref}])
        m_new(vid_1, audio_hidden_states=aud_1, encoder_hidden_states=ctx_1, timestep=0.5)
        with pytest.raises(ValueError, match="mismatched audio|audio refs"):
            m_new(
                vid_1,
                audio_hidden_states=aud_1,
                encoder_hidden_states=ctx_1,
                timestep=0.5,
                av_conditions={"refs": [{"kind": "image", "latent": img_ref}, {"kind": "audio", "audio_latent": aud_ref}]},
            )
        with pytest.raises(ValueError, match="mismatched visual"):
            m_new(vid_1, audio_hidden_states=aud_1, encoder_hidden_states=ctx_1, timestep=0.5, av_conditions=neg_va_spec)

        # Fail-closed invalid audio_cond_noise_aug domain checks (bool, multi-elem tensor, nan/inf/oob/overflow/str)
        for bad_aug in (
            True,
            False,
            torch.tensor(True),
            torch.tensor([0.5]),
            torch.empty(0),
            float("nan"),
            float("inf"),
            -0.01,
            1.01,
            "0.5",
            10**400,
        ):
            with pytest.raises(ValueError, match="audio_cond_noise_aug"):
                m_new.set_audio_cond_noise_aug(bad_aug)  # type: ignore[arg-type]

        # Mutation M_F1: breaking engine capability probe causes audio_ref_step_gating omission & audio_reference_active=0 -> RED
        m_new.end_session_if_open()
        m_new.clear_av_conditions()
        m_new.set_av_conditions(refs=[{"kind": "audio", "audio_latent": aud_ref}])
        with monkeypatch.context() as mp:
            mp.setattr(m_new, "_engine_supports_track6_av", lambda: False)
            m_new(vid_1, audio_hidden_states=aud_1, encoder_hidden_states=ctx_1, timestep=0.5)
        with pytest.raises(AssertionError):
            assert lib_new.sessions[-1]["options"].get("audio_ref_step_gating") is True
            assert lib_new.steps[-1]["audio_reference_active"] == 1
    finally:
        m_new.close()

    # ── (2) Legacy v0.0.24 25-symbol FakeQFLib (no qf_set_host_oom_reclaim_cb) ──
    lib_old = FakeQFLib(echo_scale=1.0)
    m_old = QuantFuncMiniMaxH3Transformer3DModel.from_pretrained(ckpt, lib=lib_old, torch_dtype=torch.float32)
    try:
        # Uniform bound audio works cleanly on 25-symbol engine without new session keys
        m_old.set_av_conditions(refs=[{"kind": "audio", "audio_latent": aud_ref}])
        m_old(vid_1, audio_hidden_states=aud_1, encoder_hidden_states=ctx_1, timestep=0.5)
        assert "audio_ref_step_gating" not in lib_old.sessions[-1]["options"]
        assert "audio_cond_noise_aug" not in lib_old.sessions[-1]["options"]
        assert lib_old.steps[-1]["audio_reference_active"] == 0

        # Non-default audio_cond_noise_aug != 1.0 fails closed on old engine
        m_old.end_session_if_open()
        with pytest.raises(UnsupportedError, match="audio_cond_noise_aug"):
            m_old(vid_1, audio_hidden_states=aud_1, encoder_hidden_states=ctx_1, timestep=0.5, audio_cond_noise_aug=0.5)
        assert len(lib_old.sessions) == 1  # never opened invalid session!

        # Audio split across CFG branches fails closed on old engine
        with pytest.raises(UnsupportedError, match="audio_ref_step_gating"):
            m_old(
                torch.cat([vid_1, vid_1], dim=0),
                audio_hidden_states=torch.cat([aud_1, aud_1], dim=0),
                encoder_hidden_states=torch.cat([ctx_1, ctx_1], dim=0),
                timestep=0.5,
                av_conditions=[neg_spec, pos_spec],
            )
    finally:
        m_old.close()

    # ── (3) CR #1 + CR #6 closures: non-contiguous multi-step reuse, zero cross-request ABA, and full branch validation ──
    from quantfunc.models.minimax_h3 import _MAX_AV_COND_EXPLICIT_CACHE, _normalize_audio_ref_active_flags

    lib_aba = FakeQFLib(echo_scale=1.0)
    lib_aba.qf_set_host_oom_reclaim_cb = lambda _cb, _ud: 0  # type: ignore[attr-defined]
    m_aba = QuantFuncMiniMaxH3Transformer3DModel.from_pretrained(ckpt, lib=lib_aba, torch_dtype=torch.float32)
    try:
        # 3a. 4-step CFG loop with non-contiguous CPU source tensors & fresh per-step wrapper dicts -> 1 session & stable cache len 1
        m_aba.set_default_steps(4)
        nc_kf = torch.randn(1, 24, 1, 4, 8)[..., ::2]
        nc_aud = torch.randn(1, 32, 2, 6)[..., ::2]
        assert not nc_kf.is_contiguous() and not nc_aud.is_contiguous()
        for step_idx in range(4):
            t_step = 0.2 + 0.2 * step_idx  # data_direction=True -> engine sigma decreases 0.8 -> 0.6 -> 0.4 -> 0.2
            step_neg = {"keyframes": [{"latent": nc_kf, "frame_index": 0}]}
            step_pos = {
                "keyframes": [{"latent": nc_kf, "frame_index": 0}],
                "refs": [{"kind": "audio", "audio_latent": nc_aud}],
            }
            m_aba(
                torch.cat([vid_1, vid_1], dim=0),
                audio_hidden_states=torch.cat([aud_1, aud_1], dim=0),
                encoder_hidden_states=torch.cat([ctx_1, ctx_1], dim=0),
                timestep=t_step,
                av_conditions=[step_neg, step_pos],
            )
        assert len(lib_aba.sessions) == 1
        assert len(m_aba._av_cond_device_cache) == 1
        assert [s["audio_reference_active"] for s in lib_aba.steps] == [0, 1] * 4

        # 3b. Cross-request ABA immunity: 30 requests allocating fresh tensors (deleting previous each iter) never hit stale ptrs
        m_aba.end_session_if_open()
        assert len(m_aba._av_cond_device_cache) == 0
        for req_i in range(30):
            req_kf = torch.randn(1, 24, 1, 4, 4, dtype=torch.float32)
            req_aud = torch.randn(1, 32, 2, 3, dtype=torch.float32)
            exp_kf_ptr = hex(req_kf.data_ptr())
            exp_aud_ptr = hex(req_aud.data_ptr())
            req_neg = {"keyframes": [{"latent": req_kf, "frame_index": 0}]}
            req_pos = {
                "keyframes": [{"latent": req_kf, "frame_index": 0}],
                "refs": [{"kind": "audio", "audio_latent": req_aud}],
            }
            m_aba(
                torch.cat([vid_1, vid_1], dim=0),
                audio_hidden_states=torch.cat([aud_1, aud_1], dim=0),
                encoder_hidden_states=torch.cat([ctx_1, ctx_1], dim=0),
                timestep=0.5,
                av_conditions=[req_neg, req_pos],
            )
            av_conds_sent = lib_aba.sessions[-1]["options"]["av_conds"]
            assert av_conds_sent[0]["latent_ptr"] == exp_kf_ptr, f"req {req_i} keyframe ABA pointer mismatch"
            assert av_conds_sent[1]["audio_latent_ptr"] == exp_aud_ptr, f"req {req_i} audio ABA pointer mismatch"
            explicit_count = sum(1 for k in m_aba._av_cond_device_cache if len(k) >= 2 and k[1] == "explicit")
            assert explicit_count <= _MAX_AV_COND_EXPLICIT_CACHE
            del req_neg, req_pos, req_kf, req_aud
            if req_i % 10 == 9:
                m_aba.end_session_if_open()
                assert len(m_aba._av_cond_device_cache) == 0
            else:
                gc.collect()
        m_aba.end_session_if_open()

        # 3c. Explicit audio_reference_active forwarding & _normalize_audio_ref_active_flags edge validation
        assert _normalize_audio_ref_active_flags(None, 2) is None
        assert _normalize_audio_ref_active_flags(1, 2) == [True, True]
        assert _normalize_audio_ref_active_flags([0, True], 2) == [False, True]
        for bad_flag, b_size in ((2, 1), (-1, 1), ("1", 1), ([True], 2)):
            with pytest.raises(ValueError, match="audio_reference_active"):
                _normalize_audio_ref_active_flags(bad_flag, b_size)

        lib_aba.steps.clear()
        m_aba.clear_av_conditions()
        m_aba.set_av_conditions(keyframes=[{"latent": kf_lat, "frame_index": 0}], refs=[{"kind": "audio", "audio_latent": aud_ref}])
        m_aba(
            torch.cat([vid_1, vid_1], dim=0),
            audio_hidden_states=torch.cat([aud_1, aud_1], dim=0),
            encoder_hidden_states=torch.cat([ctx_1, ctx_1], dim=0),
            timestep=0.5,
            audio_reference_active=[False, True],
        )
        assert [s["audio_reference_active"] for s in lib_aba.steps] == [0, 1]
        m_aba.end_session_if_open()

        m_aba.clear_av_conditions()
        m_aba.set_av_conditions(keyframes=[{"latent": kf_lat, "frame_index": 0}])
        with pytest.raises(ValueError, match="requires bound audio"):
            m_aba(vid_1, audio_hidden_states=aud_1, encoder_hidden_states=ctx_1, timestep=0.5, audio_reference_active=True)

        # 3d. Branch helper validation: empty, mismatched aug/audio, positive-first ordering, batch mismatch, session_open=False merge
        with pytest.raises(ValueError, match="non-empty"):
            m_aba.set_av_condition_branches([])
        with pytest.raises(ValueError, match="audio_cond_noise_aug differs"):
            m_aba.set_av_condition_branches(
                [
                    {**neg_spec, "audio_cond_noise_aug": 0.2},
                    {**pos_spec, "audio_cond_noise_aug": 0.5},
                ]
            )
        aud_alt = torch.randn(1, 32, 2, 5, dtype=torch.float32)
        with pytest.raises(ValueError, match="mismatched audio"):
            m_aba.set_av_condition_branches(
                [
                    pos_spec,
                    {"keyframes": [{"latent": kf_lat, "frame_index": 0}], "refs": [{"kind": "image", "latent": img_ref}, {"kind": "audio", "audio_latent": aud_alt}]},
                ]
            )
        tmpl, _specs, has_aud_list, split_flag, b_aug = m_aba._freeze_av_branch_specs([pos_spec, neg_spec])
        assert tmpl is not None and any(r.get("kind") == "audio" for r in tmpl["refs"])
        assert has_aud_list == [True, False] and split_flag is True and b_aug is None

        with pytest.raises(ValueError, match="must match batch"):
            m_aba(vid_1, audio_hidden_states=aud_1, encoder_hidden_states=ctx_1, timestep=0.5, av_conditions=[neg_spec, pos_spec])

        # session_open=False sequential visual-bound -> audio forward merge, and audio-bound -> neg forward merge
        m_aba.clear_av_conditions()
        m_aba.set_av_conditions(**neg_spec)
        lib_aba.sessions.clear()
        lib_aba.steps.clear()
        m_aba(vid_1, audio_hidden_states=aud_1, encoder_hidden_states=ctx_1, timestep=0.5, av_conditions=pos_spec)
        assert lib_aba.sessions[-1]["options"].get("audio_ref_step_gating") is True
        assert any(c.get("kind") == "audio" for c in lib_aba.sessions[-1]["options"]["av_conds"])
        assert lib_aba.steps[-1]["audio_reference_active"] == 1

        m_aba.end_session_if_open()
        m_aba.clear_av_conditions()
        m_aba.set_av_conditions(**pos_spec)
        lib_aba.sessions.clear()
        lib_aba.steps.clear()
        m_aba(vid_1, audio_hidden_states=aud_1, encoder_hidden_states=ctx_1, timestep=0.5, av_conditions=neg_spec)
        assert any(c.get("kind") == "audio" for c in lib_aba.sessions[-1]["options"]["av_conds"])
        assert lib_aba.steps[-1]["audio_reference_active"] == 0
    finally:
        m_aba.close()

    # 3e. Legacy v0.0.24 positive-first then same-session negative forward raises UnsupportedError("audio_ref_step_gating")
    lib_old_seq = FakeQFLib(echo_scale=1.0)
    m_old_seq = QuantFuncMiniMaxH3Transformer3DModel.from_pretrained(ckpt, lib=lib_old_seq, torch_dtype=torch.float32)
    try:
        m_old_seq.set_av_conditions(**pos_spec)
        m_old_seq(vid_1, audio_hidden_states=aud_1, encoder_hidden_states=ctx_1, timestep=0.5, av_conditions=pos_spec)
        with pytest.raises(UnsupportedError, match="audio_ref_step_gating"):
            m_old_seq(vid_1, audio_hidden_states=aud_1, encoder_hidden_states=ctx_1, timestep=0.5, av_conditions=neg_spec)
    finally:
        m_old_seq.close()


def test_f4c_base_transformer_lora_preflight_family_and_trunk_warnings(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    lib = FakeQFLib()
    raw = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
    lora_tensors = {
        "transformer_blocks.0.attn.to_q.lora_A.weight": ([2, 2], "F32", raw),
        "transformer_blocks.0.attn.to_q.lora_B.weight": ([2, 2], "F32", raw),
    }

    ckpt_fl2va = _write_safetensors(tmp_path / "minimax-h3-fl2va-bf16.safetensors", {"dummy.weight": ([2], "F32", raw[:8])})
    ckpt_ref2va = _write_safetensors(tmp_path / "minimax-h3-ref2va-r128-4step.safetensors", {"dummy.weight": ([2], "F32", raw[:8])})

    lora_ref2va = _write_safetensors(tmp_path / "style_ref2va.safetensors", lora_tensors, metadata={"ss_h3_training_mode": "ref2va"})
    lora_fl2va = _write_safetensors(tmp_path / "style_fl2va.safetensors", lora_tensors, metadata={"ss_h3_training_mode": "fl2va"})
    lora_flex = _write_safetensors(tmp_path / "style_flex.safetensors", lora_tensors, metadata={"qf_lora_trunk": "flex_ref2va"})
    lora_ltx = _write_safetensors(tmp_path / "style_ltx.safetensors", lora_tensors, metadata={"base_model": "ltx-2.5"})

    m_fl = QuantFuncMiniMaxH3Transformer3DModel.from_pretrained(ckpt_fl2va, lib=lib, torch_dtype=torch.float32)
    m_ref = QuantFuncMiniMaxH3Transformer3DModel.from_pretrained(ckpt_ref2va, lib=lib, torch_dtype=torch.float32)
    try:
        with caplog.at_level(logging.WARNING):
            caplog.clear()
            m_fl.load_lora(lora_ref2va, scale=0.8)
            assert any("Ref2VA trunk" in r.message and "FL2VA" in r.message for r in caplog.records)

            caplog.clear()
            m_fl.load_lora(lora_ltx, scale=0.5)
            assert any("family mismatch" in r.message and "ltx25" in r.message for r in caplog.records)

            caplog.clear()
            m_fl.load_lora(lora_fl2va, scale=0.8)
            assert not any("mismatch" in r.message for r in caplog.records)

            caplog.clear()
            m_ref.load_lora(lora_fl2va, scale=0.8)
            assert any("FL2VA trunk" in r.message and "Ref2VA" in r.message for r in caplog.records)

            caplog.clear()
            m_ref.load_lora(lora_flex, scale=0.7)
            assert any("Flex LoRA" in r.message and "distilled" in r.message for r in caplog.records)

            # Malformed / truncated / dangling-symlink LoRA safe preflight never crashes
            dangling = tmp_path / "dangling.safetensors"
            dangling.symlink_to(tmp_path / "missing.safetensors")
            bad_trunc = tmp_path / "bad_trunc.safetensors"
            bad_trunc.write_bytes(struct.pack("<Q", 4096) + b'{"x": 1}')
            assert any("skipped" in w for w in m_fl.preflight_lora(dangling))
            assert any("skipped" in w for w in m_fl.preflight_lora(bad_trunc))
    finally:
        m_fl.close()
        m_ref.close()


def test_h3_ref2v_lora_trunk_preflight_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """U16 + M6: ref2v_ LoRA trunk preflight alignment (filename precedence over copy-pasted fl2va base_model)."""
    from quantfunc.core import lora as lora_mod

    lib = FakeQFLib()
    raw = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
    lora_tensors = {
        "transformer_blocks.0.attn.to_q.lora_A.weight": ([2, 2], "F32", raw),
        "transformer_blocks.0.attn.to_q.lora_B.weight": ([2, 2], "F32", raw),
    }

    ckpt_fl2va = _write_safetensors(
        tmp_path / "minimax-h3-fl2va-bf16.safetensors", {"dummy.weight": ([2], "F32", raw[:8])}
    )
    ckpt_ref2va = _write_safetensors(
        tmp_path / "minimax-h3-ref2va-r128-4step.safetensors", {"dummy.weight": ([2], "F32", raw[:8])}
    )

    # (a) Real LightX2V ref2v_ filename carrying copy-pasted upstream fl2va base_model metadata
    lora_ref2v_copy_meta = _write_safetensors(
        tmp_path / "minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors",
        lora_tensors,
        metadata={"base_model": "MiniMaxAI/MiniMax-H3-fl2va"},
    )
    # (b) Clean ref2v_ filename without misleading metadata
    lora_ref2v_clean = _write_safetensors(
        tmp_path / "minimax_h3_ref2v_custom.safetensors",
        lora_tensors,
        metadata={},
    )
    # (c) Neutral filename falls back to metadata trunk identification
    lora_neutral_fl2va = _write_safetensors(
        tmp_path / "custom_style_adapter.safetensors",
        lora_tensors,
        metadata={"base_model": "MiniMaxAI/MiniMax-H3-fl2va"},
    )
    # (d) Ambiguous filename containing both fl2va and ref2va must not false-positive
    lora_ambiguous = _write_safetensors(
        tmp_path / "minimax_h3_fl2va_ref2va_hybrid.safetensors",
        lora_tensors,
        metadata={"base_model": "MiniMaxAI/MiniMax-H3-fl2va"},
    )

    m_fl = QuantFuncMiniMaxH3Transformer3DModel.from_pretrained(ckpt_fl2va, lib=lib, torch_dtype=torch.float32)
    m_ref = QuantFuncMiniMaxH3Transformer3DModel.from_pretrained(ckpt_ref2va, lib=lib, torch_dtype=torch.float32)
    try:
        # (a) ref2v_ with fl2va metadata: 0 warnings on ref2va base, 1 trunk mismatch warning on fl2va base
        assert m_ref.preflight_lora(lora_ref2v_copy_meta) == []
        warns_fl = m_fl.preflight_lora(lora_ref2v_copy_meta)
        assert len(warns_fl) == 1 and "trunk mismatch" in warns_fl[0]

        # (b) Clean ref2v_ symmetric behavior
        assert m_ref.preflight_lora(lora_ref2v_clean) == []
        warns_fl_clean = m_fl.preflight_lora(lora_ref2v_clean)
        assert len(warns_fl_clean) == 1 and "trunk mismatch" in warns_fl_clean[0]

        # (c) Neutral filename falls back to metadata
        assert m_fl.preflight_lora(lora_neutral_fl2va) == []
        warns_ref_neutral = m_ref.preflight_lora(lora_neutral_fl2va)
        assert len(warns_ref_neutral) == 1 and "trunk mismatch" in warns_ref_neutral[0]

        # (d) Ambiguous filename containing both sides yields 0 false positives
        assert m_fl.preflight_lora(lora_ambiguous) == []
        assert m_ref.preflight_lora(lora_ambiguous) == []

        # Mutation M6: stripping filename-precedence rule (evaluating trunk_fields directly) drops fl2va warning to 0 -> RED
        mut_policy = m_fl._lora_manager._compatibility_policy
        assert mut_policy is not None
        rule0 = mut_policy.trunk_rules[0]
        trunk_fields = f"{'MiniMaxAI/MiniMax-H3-fl2va'} {lora_ref2v_copy_meta.name}".lower()
        naive_match = any(tok.lower() in trunk_fields for tok in rule0.lora_tokens)
        naive_excluded = any(tok.lower() in trunk_fields for tok in rule0.exclude_lora_tokens)
        assert naive_match and naive_excluded, "Both sides match trunk_fields without filename precedence"
        # Removing "ref2v_" from rule0.lora_tokens also turns the fl2va mismatch warning to 0
        no_ref2v_rules = tuple(
            lora_mod.LoRATrunkMismatchRule(
                lora_tokens=tuple(t for t in r.lora_tokens if t != "ref2v_"),
                exclude_lora_tokens=tuple(t for t in r.exclude_lora_tokens if t != "ref2v_"),
                base_tokens=r.base_tokens,
                exclude_base_tokens=r.exclude_base_tokens,
                warning_detail=r.warning_detail,
            )
            for r in mut_policy.trunk_rules
        )
        mut_pol_no_tok = lora_mod.LoRACompatibilityPolicy(
            model_family=mut_policy.model_family,
            model_name=mut_policy.model_name,
            family_aliases=mut_policy.family_aliases,
            family_exclude_aliases=mut_policy.family_exclude_aliases,
            trunk_meta_keys=mut_policy.trunk_meta_keys,
            trunk_target_family=mut_policy.trunk_target_family,
            trunk_family_match_tokens=mut_policy.trunk_family_match_tokens,
            trunk_rules=no_ref2v_rules,
        )
        assert lora_mod.preflight_lora_compatibility(lora_ref2v_copy_meta, policy=mut_pol_no_tok) == []
    finally:
        m_fl.close()
        m_ref.close()


def test_minimax_h3_forward_stages_cpu_inputs_to_cuda_and_returns_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify MiniMax-H3 forward stages CPU inputs to cuda:0 on CUDA models/engines (prevents QF:K_RT_15)."""
    from types import SimpleNamespace

    from quantfunc.core.checkpoint import PresetMetadata
    from quantfunc.core.config import EngineConfig
    from quantfunc.native.handle import QFEngineHandle

    class _FakeCudaTensor(torch.Tensor):
        _fake_device: torch.device = torch.device("cuda:0")

        @staticmethod
        def _wrap(t: torch.Tensor) -> _FakeCudaTensor:
            raw = t.as_subclass(torch.Tensor) if isinstance(t, _FakeCudaTensor) else t
            return raw.as_subclass(_FakeCudaTensor)

        @property
        def device(self) -> torch.device:  # type: ignore[override]
            return self._fake_device

        @property
        def is_cuda(self) -> bool:  # type: ignore[override]
            return True

    orig_to = torch.Tensor.to
    orig_empty = torch.empty
    orig_zeros = torch.zeros

    def _parse_to(args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[torch.device | None, torch.dtype | None]:
        t_dev = kwargs.get("device")
        t_dt = kwargs.get("dtype")
        if isinstance(t_dev, str):
            t_dev = torch.device(t_dev)
        for arg in args:
            if isinstance(arg, torch.device | str):
                t_dev = torch.device(arg)
            elif isinstance(arg, torch.dtype):
                t_dt = arg
            elif torch.is_tensor(arg):
                t_dev = arg.device
                t_dt = arg.dtype
        return t_dev, t_dt

    def _patched_to(self: Any, *args: Any, **kwargs: Any) -> Any:
        t_dev, t_dt = _parse_to(args, kwargs)
        raw = self.as_subclass(torch.Tensor) if isinstance(self, _FakeCudaTensor) else self
        if t_dev is not None and t_dev.type == "cuda":
            res = orig_to(raw, device="cpu", dtype=t_dt) if t_dt is not None else orig_to(raw, device="cpu")
            return _FakeCudaTensor._wrap(res)
        if t_dev is not None and t_dev.type == "cpu":
            return orig_to(raw, device="cpu", dtype=t_dt) if t_dt is not None else orig_to(raw, device="cpu")
        res = orig_to(raw, *args, **kwargs)
        return _FakeCudaTensor._wrap(res) if isinstance(self, _FakeCudaTensor) else res

    def _patched_empty(*args: Any, **kwargs: Any) -> Any:
        kw = dict(kwargs)
        d = kw.get("device")
        d_obj = torch.device(d) if isinstance(d, str | torch.device) else None
        if d_obj is not None and d_obj.type == "cuda":
            kw["device"] = "cpu"
            return _FakeCudaTensor._wrap(orig_empty(*args, **kw))
        return orig_empty(*args, **kwargs)

    def _patched_zeros(*args: Any, **kwargs: Any) -> Any:
        kw = dict(kwargs)
        d = kw.get("device")
        d_obj = torch.device(d) if isinstance(d, str | torch.device) else None
        if d_obj is not None and d_obj.type == "cuda":
            kw["device"] = "cpu"
            return _FakeCudaTensor._wrap(orig_zeros(*args, **kw))
        return orig_zeros(*args, **kwargs)

    _FakeCudaTensor.to = _patched_to  # type: ignore[method-assign]

    h3_ckpt = _make_dummy_checkpoint(tmp_path / "minimax-h3-device-test.safetensors")
    h3_cfg = {
        "in_channels": 24,
        "patch_size": [1, 2, 2],
        "text_dim": 64,
        "default_fps": 24.0,
        "default_video_sigma_shift": 12.0,
        "default_audio_sigma_shift": 3.0,
        "audio_in_channels": 32,
        "audio_channels": 2,
        "frame_grid": {"base_frames": 5, "frame_stride": 17, "base_latent_t": 2, "latent_t_stride": 5},
    }
    h3_preset = PresetMetadata.from_file(checkpoint.bundled_preset_dir("minimax_h3") / "preset.json")

    lib = FakeQFLib(echo_scale=1.0)
    handle = QFEngineHandle.create(
        lib,
        weights_path=str(h3_ckpt),
        device_id=0,
        create_cfg={"model_arch": "minimax_h3"},
    )
    xfm = QuantFuncMiniMaxH3Transformer3DModel(
        handle=handle,
        config=h3_cfg,
        preset=h3_preset,
        engine_config=EngineConfig(model_arch="minimax_h3"),
        torch_dtype=torch.float32,
    )
    try:
        # Simulate model placed on cuda:0 safely on 0-GPU or multi-GPU hosts without real VRAM allocation
        with monkeypatch.context() as mp_to:
            mp_to.setattr(torch.cuda, "is_available", lambda: False)
            xfm.to("cuda:0")
        assert xfm.device == torch.device("cuda:0")

        step_param_devs: list[dict[str, Any]] = []
        av_param_devs: list[dict[str, Any]] = []
        c_step_checks: list[dict[str, Any]] = []
        orig_build = QuantFuncBaseTransformer._build_step_params
        orig_run_av = xfm._run_step_av
        orig_qf_step = lib.qf_xfm_step._fn
        orig_qf_step_av = lib.qf_xfm_step_av._fn

        def _spy_build(**kw: Any) -> Any:
            ctx_t = kw.get("context")
            rec = {
                "latent_in_dev": kw["latent_in"].device,
                "latent_in_ptr": int(kw["latent_in"].data_ptr()),
                "velocity_out_dev": kw["velocity_out"].device,
                "velocity_out_ptr": int(kw["velocity_out"].data_ptr()),
                "context_dev": ctx_t.device if ctx_t is not None else None,
                "context_ptr": int(ctx_t.data_ptr()) if ctx_t is not None else 0,
            }
            step_param_devs.append(rec)
            return orig_build(**kw)

        def _spy_run_av(**kw: Any) -> None:
            av_param_devs.append(
                {
                    "audio_in_dev": kw["audio_latent_in"].device,
                    "audio_out_dev": kw["audio_velocity_out"].device,
                }
            )
            orig_run_av(**kw)

        def _spy_qf_step(sess: Any, params_ptr: Any) -> int:
            p = params_ptr._obj if hasattr(params_ptr, "_obj") else params_ptr.contents
            rec = step_param_devs[-1]
            assert int(p.latent_in) == rec["latent_in_ptr"]
            assert int(p.velocity_out) == rec["velocity_out_ptr"]
            assert int(p.context) == rec["context_ptr"]
            c_step_checks.append(
                {
                    "latent_in_dev": rec["latent_in_dev"],
                    "velocity_out_dev": rec["velocity_out_dev"],
                    "context_dev": rec["context_dev"],
                    "producer_stream": int(p.producer_stream),
                }
            )
            return orig_qf_step(sess, params_ptr)

        def _spy_qf_step_av(sess: Any, av_ptr: Any) -> int:
            av = av_ptr._obj if hasattr(av_ptr, "_obj") else av_ptr.contents
            rec = step_param_devs[-1]
            av_rec = av_param_devs[-1]
            assert int(av.base.latent_in) == rec["latent_in_ptr"]
            assert int(av.base.velocity_out) == rec["velocity_out_ptr"]
            assert int(av.base.context) == rec["context_ptr"]
            c_step_checks.append(
                {
                    "latent_in_dev": rec["latent_in_dev"],
                    "velocity_out_dev": rec["velocity_out_dev"],
                    "context_dev": rec["context_dev"],
                    "audio_in_dev": av_rec["audio_in_dev"],
                    "audio_out_dev": av_rec["audio_out_dev"],
                    "producer_stream": int(av.base.producer_stream),
                }
            )
            return orig_qf_step_av(sess, av_ptr)

        cpu_x = torch.ones((1, 24, 2, 4, 4), dtype=torch.float32)
        cpu_ctx = torch.ones((1, 2, 64), dtype=torch.float32)
        cpu_aud = torch.full((1, 32, 2, 4), 2.0, dtype=torch.float32)

        with monkeypatch.context() as mp:
            mp.setattr(torch.cuda, "is_available", lambda: True)
            mp.setattr(torch.cuda, "current_stream", lambda _d=None: SimpleNamespace(cuda_stream=0))
            mp.setattr(torch.Tensor, "to", _patched_to)
            mp.setattr(torch, "empty", _patched_empty)
            mp.setattr(torch, "zeros", _patched_zeros)
            mp.setattr(QuantFuncBaseTransformer, "_build_step_params", staticmethod(_spy_build))
            mp.setattr(xfm, "_run_step_av", _spy_run_av)
            mp.setattr(lib.qf_xfm_step, "_fn", _spy_qf_step)
            mp.setattr(lib.qf_xfm_step_av, "_fn", _spy_qf_step_av)

            # 1) Video-only qf_xfm_step with CPU hidden_states & CPU encoder_hidden_states
            out_vid = xfm(cpu_x, encoder_hidden_states=cpu_ctx, timestep=0.5)
            assert isinstance(out_vid, Transformer2DModelOutput)
            assert out_vid.sample.device == torch.device("cpu")
            assert torch.allclose(out_vid.sample, -cpu_x)
            assert c_step_checks[-1] == {
                "latent_in_dev": torch.device("cuda:0"),
                "velocity_out_dev": torch.device("cuda:0"),
                "context_dev": torch.device("cuda:0"),
                "producer_stream": 1,
            }

            # 2) Joint AV qf_xfm_step_av with CPU audio_hidden_states as well
            vid_out, aud_out = xfm(
                cpu_x,
                audio_hidden_states=cpu_aud,
                encoder_hidden_states=cpu_ctx,
                timestep=0.5,
            )
            assert vid_out.device == torch.device("cpu")
            assert aud_out.device == torch.device("cpu")
            assert c_step_checks[-1] == {
                "latent_in_dev": torch.device("cuda:0"),
                "velocity_out_dev": torch.device("cuda:0"),
                "context_dev": torch.device("cuda:0"),
                "audio_in_dev": torch.device("cuda:0"),
                "audio_out_dev": torch.device("cuda:0"),
                "producer_stream": 1,
            }

            # 3) Fresh model with device==cpu + _qf_requires_device_ptrs=True stages to cuda:0
            lib_cdll = FakeQFLib(echo_scale=1.0)
            lib_cdll._qf_requires_device_ptrs = True  # type: ignore[attr-defined]
            h_cdll = QFEngineHandle.create(
                lib_cdll,
                weights_path=str(h3_ckpt),
                device_id=0,
                create_cfg={"model_arch": "minimax_h3"},
            )
            xfm_cdll = QuantFuncMiniMaxH3Transformer3DModel(
                handle=h_cdll,
                config=h3_cfg,
                preset=h3_preset,
                engine_config=EngineConfig(model_arch="minimax_h3"),
                torch_dtype=torch.float32,
            )
            try:
                assert xfm_cdll.device == torch.device("cpu")
                cdll_devs: list[tuple[torch.device, torch.device, torch.device | None]] = []
                orig_cdll_step = lib_cdll.qf_xfm_step._fn
                mp.setattr(
                    lib_cdll.qf_xfm_step,
                    "_fn",
                    lambda sess, pp: (
                        cdll_devs.append(
                            (
                                step_param_devs[-1]["latent_in_dev"],
                                step_param_devs[-1]["velocity_out_dev"],
                                step_param_devs[-1]["context_dev"],
                            )
                        ),
                        orig_cdll_step(sess, pp),
                    )[1],
                )
                out_cdll = xfm_cdll(cpu_x, encoder_hidden_states=cpu_ctx, timestep=0.5)
                assert out_cdll.sample.device == torch.device("cpu")
                assert cdll_devs == [
                    (torch.device("cuda:0"), torch.device("cuda:0"), torch.device("cuda:0"))
                ]

                # 4) Mutation check: reverting _resolve_forward_device to hidden_states.device leaks CPU ptrs
                mp.setattr(xfm_cdll, "_resolve_forward_device", lambda hs: hs.device)
                cdll_devs.clear()
                _ = xfm_cdll(cpu_x, encoder_hidden_states=cpu_ctx, timestep=0.5)
                assert cdll_devs == [(torch.device("cpu"), torch.device("cpu"), torch.device("cpu"))]
            finally:
                xfm_cdll.close()

        # 5) Negative/Control: when torch.cuda.is_available() is False, stay safely on CPU without crashing
        step_param_devs.clear()
        with monkeypatch.context() as mp_nocuda:
            mp_nocuda.setattr(torch.cuda, "is_available", lambda: False)
            mp_nocuda.setattr(QuantFuncBaseTransformer, "_build_step_params", staticmethod(_spy_build))
            out_nocuda = xfm(cpu_x, encoder_hidden_states=cpu_ctx, timestep=0.5)
            assert out_nocuda.sample.device == torch.device("cpu")
            assert step_param_devs[-1]["latent_in_dev"] == torch.device("cpu")
            assert step_param_devs[-1]["velocity_out_dev"] == torch.device("cpu")
            assert step_param_devs[-1]["context_dev"] == torch.device("cpu")
    finally:
        xfm.close()
