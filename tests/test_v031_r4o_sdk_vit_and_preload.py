"""Unit and mutation test suite for Python SDK v0.0.31 R4o (Track B1+B2 Phase 1):
- U10: Frozen V1 QFClipEncodeParams (136 B) untouched + V2 QFClipEncodeParamsV2 (200 B) ABI
- U22/U23/U24 (M8): SDK 4-tier deepstack_visual_indexes plumb (clip.py + minimax_h3.py),
  #95 3-state vision capability classification, native V2 encode_vision (K_req 0..3, host/dev,
  FP32/BF16/FP16) & Auth/Busy/Unsupported error isolation
- U27/U28 (M10): Pre-loop Stage-2 demand calc + Stage-1 Step-2 / non-graph Step-1 observable
  background Upscaler preload + unload epoch late-result discard + Step-1 capture mutation
- U30 (M12): Continuous proportional co_residency.py (0 GB cliffs), WDDM DXGI min(cuda_free,
  dxgi_dedicated_avail), reuse of core/memory.py::_read_host_ram_readonly() effective_available_bytes,
  valid 32G (12,0)/(0,12)/(0,0) counterexample, and static 0-GB-cliff gate.
"""

from __future__ import annotations

import ctypes
import inspect
import json
import struct
import textwrap
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest
import torch

from quantfunc.core import co_residency as _co_res
from quantfunc.core import memory as _memory
from quantfunc.models import clip as _clip_mod
from quantfunc.models.upscalers import h3_latent_upscaler as _h3up
from quantfunc.native import capi as _capi
from quantfunc.native import errors as _errors
from quantfunc.pipelines import minimax_h3 as _p_h3


def _compile_mutated_fn(fn, old_src: str, new_src: str, *, count: int = 1):
    src = textwrap.dedent(inspect.getsource(fn))
    assert old_src in src, f"mutation anchor not found in {fn.__name__}: {old_src!r}"
    mut_src = src.replace(old_src, new_src, count) if count >= 0 else src.replace(old_src, new_src)
    ns = dict(fn.__globals__)
    exec(compile(mut_src, f"<mutated:{fn.__name__}>", "exec"), ns)  # noqa: S102
    return ns[fn.__name__]


def _write_safetensors(
    path: Path,
    tensors: dict[str, tuple[str, list[int], bytes]],
    metadata: dict[str, str] | None = None,
) -> Path:
    header: dict[str, object] = {}
    if metadata is not None:
        header["__metadata__"] = metadata
    data = bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        start = len(data)
        data.extend(raw)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [start, len(data)]}
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + bytes(data))
    return path


# ── U10: Frozen V1 (136 B) + V2 QFClipEncodeParamsV2 (200 B) ABI ──


def test_u10_sdk_capi_v1_136b_untouched_and_v2_200b_exact_offsets() -> None:
    assert _capi.QF_CLIP_FLAG_VISION_ENCODE == (1 << 7)
    assert _capi.QF_CLIP_FLAG_KNOWN_MASK == 0xFF
    assert len(_capi._OPTIONAL_CLIP_CAPI_SIGNATURES) == 9
    assert len(_capi.QFClipEncodeParams._fields_) == 21
    assert ctypes.sizeof(_capi.QFClipEncodeParams) == 136
    assert ctypes.sizeof(_capi.QFClipEncodeParamsV2) == 200
    assert "QF_CLIP_FLAG_VISION_ENCODE" in _capi.__all__
    assert "QFClipEncodeParamsV2" in _capi.__all__

    expected_offsets = {
        "base": 0,
        "vision_patches_ptr": 136,
        "vision_patches_bytes": 144,
        "vision_patches_count": 152,
        "vision_patches_dtype": 156,
        "vision_patches_is_host": 160,
        "num_vision_grids": 164,
        "vision_grid_thw_host": 168,
        "vision_out_deepstack_dev": 176,
        "vision_out_deepstack_bytes_each": 184,
        "vision_out_num_deepstack": 192,
        "vision_flags": 196,
    }
    for fname, off in expected_offsets.items():
        assert getattr(_capi.QFClipEncodeParamsV2, fname).offset == off

    v2 = _capi.QFClipEncodeParamsV2()
    v2.base.struct_size = ctypes.sizeof(_capi.QFClipEncodeParamsV2)
    v2.base.flags = _capi.QF_CLIP_FLAG_VISION_ENCODE
    v2.vision_patches_count = 64
    v2.vision_out_num_deepstack = 2
    assert ctypes.addressof(v2.base) == ctypes.addressof(v2)
    rt = ctypes.cast(ctypes.byref(v2.base), ctypes.POINTER(_capi.QFClipEncodeParamsV2)).contents
    assert rt.base.struct_size == 200 and rt.vision_patches_count == 64 and rt.vision_out_num_deepstack == 2


# ── U22 / U23 / U24 (M8): SDK 4-Tier deepstack Plumb, #95 3-State, Native V2 encode_vision ──


def test_u22_u23_u24_sdk_deepstack_plumb_hash95_three_state_and_encode_vision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("QF_NATIVE_VISION_TOWER", raising=False)

    # 1. 4-tier SDK deepstack_visual_indexes resolution:
    #    caller config_json > sibling config.json > explicit hf vision_config > MiniMax-H3 single-file fallback
    ckpt = _write_safetensors(
        tmp_path / "q3vl_h3.safetensors",
        {
            "visual.deepstack_merger_list.0.norm.weight": ("BF16", [4], b"\x00" * 8),
            "visual.deepstack_merger_list.1.norm.weight": ("BF16", [4], b"\x00" * 8),
            "visual.deepstack_merger_list.2.norm.weight": ("BF16", [4], b"\x00" * 8),
        },
    )
    # Tier 4 MiniMax-H3 single-file fallback
    ds4, src4 = _clip_mod._resolve_sdk_vision_deepstack_indexes(str(ckpt), allow_minimax_fallback=True)
    assert ds4 == (8, 16, 24) and src4 == "minimax_fallback"
    ds4_off, _ = _clip_mod._resolve_sdk_vision_deepstack_indexes(str(ckpt), allow_minimax_fallback=False)
    assert ds4_off is None

    # Tier 3 HF vision_config beats Tier 4
    ds3, src3 = _clip_mod._resolve_sdk_vision_deepstack_indexes(
        str(ckpt), vision_config={"deepstack_visual_indexes": [5, 11, 17]}, allow_minimax_fallback=True
    )
    assert ds3 == (5, 11, 17) and src3 == "hf_vision_config"

    # Tier 2 sibling config.json beats Tier 3 & Tier 4
    sib = tmp_path / "config.json"
    sib.write_text(json.dumps({"vision_config": {"deepstack_visual_indexes": [4, 10, 18]}}), encoding="utf-8")
    ds2, src2 = _clip_mod._resolve_sdk_vision_deepstack_indexes(
        str(ckpt), vision_config={"deepstack_visual_indexes": [5, 11, 17]}, allow_minimax_fallback=True
    )
    assert ds2 == (4, 10, 18) and src2 == "sibling_config"

    # Tier 1 caller config_json beats Tier 2, Tier 3, & Tier 4
    ds1, src1 = _clip_mod._resolve_sdk_vision_deepstack_indexes(
        str(ckpt),
        config_json={"vision_config": {"deepstack_visual_indexes": [2, 9, 20]}},
        vision_config={"deepstack_visual_indexes": [5, 11, 17]},
        allow_minimax_fallback=True,
    )
    assert ds1 == (2, 9, 20) and src1 == "caller_config_json"
    sib.unlink()

    # minimax_h3 _extract_hf_vision_config_from_source extracts from local HF text_encoder/config.json!
    hf_dir = tmp_path / "hf_pipe"
    (hf_dir / "text_encoder").mkdir(parents=True)
    (hf_dir / "text_encoder" / "config.json").write_text(
        json.dumps({"vision_config": {"deepstack_visual_indexes": [5, 11, 17]}}), encoding="utf-8"
    )
    assert _p_h3._extract_hf_vision_config_from_source(hf_dir) == {"deepstack_visual_indexes": [5, 11, 17]}

    # 2. #95 3-state static capability separation + Mutation M8
    assert _co_res.classify_torch_vision_warmup_action({"vision_tower_native_supported": True}) == "skip"
    assert (
        _co_res.classify_torch_vision_warmup_action(
            {"vision_tower_native_supported": False, "vision_tower_requires_config": True},
            has_caller_deepstack_indexes=True,
        )
        == "skip"
    )
    assert _co_res.classify_torch_vision_warmup_action({"vision_tower_native_supported": False}) == "run"
    assert _co_res.classify_torch_vision_warmup_action({}) == "defer"
    assert _co_res.classify_torch_vision_warmup_action(None) == "defer"
    mut_cls = _compile_mutated_fn(
        _co_res.classify_torch_vision_warmup_action,
        "if native is False and req_cfg is not True:",
        "if not native and req_cfg is not True:",
    )
    with pytest.raises(AssertionError):
        assert mut_cls({}) == "defer"

    # 3. Native V2 encode_vision through FastClipEncoder & _DiffusersFastClipAdapter
    seen_cfg_bytes: list[bytes | None] = []
    seen_calls: list[dict[str, Any]] = []
    next_status = [_capi.QF_OK]

    class _FakeClipLib:
        _qf_mock_cpu = True

        def qf_clip_probe(self, _p, _cfg, info_ptr):
            info_ptr._obj.hidden_size = 8
            info_ptr._obj.num_layers = 4
            info_ptr._obj.act_dtype = _capi.QF_DTYPE_FP32
            info_ptr._obj.has_vision_tower = 1
            info_ptr._obj.supports_current_sm = 1
            return _capi.QF_OK

        def qf_clip_create(self, _p, cfg_ptr, out_h):
            seen_cfg_bytes.append(cfg_ptr._obj.config_json_utf8)
            out_h._obj.value = 0x8100
            return _capi.QF_OK

        def qf_clip_destroy(self, _h):
            return None

        def qf_clip_get_info(self, _h, info_ptr):
            info_ptr._obj.hidden_size = 8
            info_ptr._obj.num_layers = 4
            info_ptr._obj.act_dtype = _capi.QF_DTYPE_FP32
            info_ptr._obj.has_vision_tower = 1
            info_ptr._obj.supports_current_sm = 1
            return _capi.QF_OK

        def qf_clip_get_stats(self, _h, buf, cap, out_len):
            payload = json.dumps(
                {
                    "vision_tower_native_supported": True,
                    "vision_spatial_merge_size": 2,
                    "vision_num_deepstack": 3,
                }
            ).encode("utf-8") + b"\x00"
            out_len._obj.value = len(payload)
            if buf and cap >= len(payload):
                ctypes.memmove(buf, payload, len(payload))
            return _capi.QF_OK

        def qf_clip_encode(self, _h, params_ptr):
            p_base = ctypes.cast(params_ptr, ctypes.POINTER(_capi.QFClipEncodeParams)).contents
            if int(p_base.struct_size) == 200:
                v2 = ctypes.cast(params_ptr, ctypes.POINTER(_capi.QFClipEncodeParamsV2)).contents
                seen_calls.append(
                    {
                        "struct_size": int(v2.base.struct_size),
                        "flags": int(v2.base.flags),
                        "count": int(v2.vision_patches_count),
                        "dtype": int(v2.vision_patches_dtype),
                        "is_host": int(v2.vision_patches_is_host),
                        "num_grids": int(v2.num_vision_grids),
                        "num_ds": int(v2.vision_out_num_deepstack),
                    }
                )
                if next_status[0] != _capi.QF_OK:
                    return next_status[0]
                n_tok = 4
                out_arr = (ctypes.c_float * (n_tok * 8)).from_address(int(v2.base.out_hidden_dev))
                for i in range(n_tok * 8):
                    out_arr[i] = 2.5
                for k in range(int(v2.vision_out_num_deepstack)):
                    ds_arr = (ctypes.c_float * (n_tok * 8)).from_address(int(v2.vision_out_deepstack_dev[k]))
                    for i in range(n_tok * 8):
                        ds_arr[i] = float(k + 1)
                return _capi.QF_OK
            seen_calls.append({"struct_size": int(p_base.struct_size), "flags": int(p_base.flags)})
            return next_status[0]

        def qf_clip_set_runtime_options(self, _h, _opts):
            return _capi.QF_OK

        def qf_clip_unload_vram(self, _h, out_f):
            out_f._obj.value = 0
            return _capi.QF_OK

        def qf_clip_resident_vram_bytes(self, _h, out_b):
            out_b._obj.value = 0
            return _capi.QF_OK

        def qf_last_error(self):
            return b"sdk_err_detail"

    fake_lib = _FakeClipLib()
    with (
        mock.patch.object(_clip_mod, "sync_native_auth_config"),
        mock.patch.object(_clip_mod.handle, "_maybe_emit_free_wm_notice"),
        mock.patch.object(_clip_mod.handle, "_refresh_cache_dir_best_effort"),
    ):
        enc = _clip_mod.FastClipEncoder(
            ckpt,
            attention_backend="auto",
            vision_config={"deepstack_visual_indexes": [5, 11, 17]},
            lib=fake_lib,
        )
    try:
        assert len(seen_cfg_bytes) == 1
        assert json.loads(seen_cfg_bytes[0].decode("utf-8")) == {
            "vision_config": {"deepstack_visual_indexes": [5, 11, 17]}
        }
        adapter = _p_h3._DiffusersFastClipAdapter(enc)
        patches = torch.randn((16, 48), dtype=torch.float32)
        grid = torch.tensor([[1, 4, 4]], dtype=torch.int32)
        # Positive: K_req in {0, 1, 2, 3}
        for k_req in (0, 1, 2, 3):
            out_h, ds_list = adapter.encode_vision(vision_patches=patches, grid_thw=grid, num_deepstack=k_req)
            assert tuple(out_h.shape) == (4, 8) and float(out_h.mean().item()) == pytest.approx(2.5)
            assert len(ds_list) == k_req
            assert seen_calls[-1]["struct_size"] == 200
            assert seen_calls[-1]["flags"] == _capi.QF_CLIP_FLAG_VISION_ENCODE
            assert seen_calls[-1]["is_host"] == 1
            assert seen_calls[-1]["num_ds"] == k_req

        # Text encode still uses V1 136 B!
        enc.encode(torch.tensor([[1, 2, 3]], dtype=torch.int32))
        assert seen_calls[-1]["struct_size"] == 136

        # Negative: Auth / Busy / Unsupported error mapping
        next_status[0] = _capi.QF_ERR_AUTH
        with pytest.raises(_errors.AuthError):
            adapter.encode_vision(vision_patches=patches, grid_thw=grid, num_deepstack=3)
        next_status[0] = _capi.QF_ERR_BUSY
        with pytest.raises(_errors.EngineBusyError):
            adapter.encode_vision(vision_patches=patches, grid_thw=grid, num_deepstack=3)
        next_status[0] = _capi.QF_ERR_UNSUPPORTED
        with pytest.raises(_errors.UnsupportedError):
            adapter.encode_vision(vision_patches=patches, grid_thw=grid, num_deepstack=3)
        next_status[0] = _capi.QF_OK

        # Negative: invalid grid & QF_NATIVE_VISION_TOWER=0
        with pytest.raises(ValueError):
            adapter.encode_vision(vision_patches=patches, grid_thw=torch.tensor([[1, 3, 4]], dtype=torch.int32))
        with pytest.raises(ValueError):
            adapter.encode_vision(vision_patches=patches[:8], grid_thw=grid)
        monkeypatch.setenv("QF_NATIVE_VISION_TOWER", "0")
        with pytest.raises(_errors.UnsupportedError):
            adapter.encode_vision(vision_patches=patches, grid_thw=grid)
    finally:
        enc.close()


# ── U27 / U28 (M10): SDK Pre-Loop Stage-2 Demand, Step-2 Upscaler Preload & Epoch Discard ──


def test_u27_u28_sdk_stage1_preloop_step2_preload_epoch_discard_and_m10(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("QF_ASYNC_PRELOAD", raising=False)
    monkeypatch.delenv("QF_BG_UPSCALER_PRELOAD", raising=False)
    monkeypatch.delenv("QF_UPSCALER_KEEP_RESIDENT", raising=False)
    monkeypatch.delenv("QF_WDDM_SIMULATE", raising=False)
    monkeypatch.delenv("QF_VRAM_BUDGET_MB", raising=False)

    t_nocap = SimpleNamespace(
        cuda=SimpleNamespace(is_initialized=lambda: True, is_current_stream_capturing=lambda: False)
    )
    t_cap = SimpleNamespace(
        cuda=SimpleNamespace(is_initialized=lambda: True, is_current_stream_capturing=lambda: True)
    )

    # Observable Step-2 / non-graph Step-1 gating
    assert _co_res.should_trigger_stage1_upscaler_preload(step_idx=0, total_steps=4, graph_mode="auto", torch_mod=t_nocap) is False
    assert _co_res.should_trigger_stage1_upscaler_preload(step_idx=1, total_steps=4, graph_mode="auto", torch_mod=t_nocap) is False
    assert _co_res.should_trigger_stage1_upscaler_preload(step_idx=2, total_steps=3, graph_mode="auto", torch_mod=t_nocap) is False
    assert _co_res.should_trigger_stage1_upscaler_preload(step_idx=2, total_steps=4, graph_mode="auto", torch_mod=t_nocap) is True
    assert _co_res.should_trigger_stage1_upscaler_preload(step_idx=2, total_steps=4, graph_mode="auto", torch_mod=t_cap) is False
    assert _co_res.should_trigger_stage1_upscaler_preload(step_idx=0, total_steps=2, graph_mode="off", torch_mod=t_nocap) is False
    assert _co_res.should_trigger_stage1_upscaler_preload(step_idx=1, total_steps=2, graph_mode="off", torch_mod=t_nocap) is True

    # Fail-closed capture exception & zero nonexistent #97 graph_capturing reads in co_residency.py
    t_cap_err = SimpleNamespace(
        cuda=SimpleNamespace(
            is_initialized=lambda: True,
            is_current_stream_capturing=lambda: (_ for _ in ()).throw(RuntimeError("cuda cap probe err")),
        )
    )
    assert _co_res.is_cuda_graph_capturing_observable(0, torch_mod=t_cap_err) is True
    assert _co_res.should_trigger_stage1_upscaler_preload(step_idx=2, total_steps=4, graph_mode="auto", torch_mod=t_cap_err) is False
    co_res_src = (Path(__file__).resolve().parent.parent / "quantfunc" / "core" / "co_residency.py").read_text(encoding="utf-8")
    assert '"graph_capturing"' not in co_res_src
    assert '"cuda_graph_capturing"' not in co_res_src

    # Mutation M10: triggering at step_idx == 1 under graph mode turns RED!
    mut_trig = _compile_mutated_fn(
        _co_res.should_trigger_stage1_upscaler_preload,
        "return int(total_steps) >= 4 and int(step_idx) >= 2",
        "return int(total_steps) >= 4 and int(step_idx) >= 1",
    )
    with pytest.raises(AssertionError):
        assert mut_trig(step_idx=1, total_steps=4, graph_mode="auto", torch_mod=t_nocap) is False

    # End-to-end make_minimax_h3_two_stage_stages: pre-loop Stage-2 demand computed BEFORE Stage-1 loop
    # and callback_on_step_end triggers start_bg_preload ONLY at step_idx >= 2!
    ckpt_up = tmp_path / "up3d_sdk.safetensors"
    ckpt_up.write_bytes(b"u" * 64)
    events: list[tuple[str, Any]] = []

    class _FakePipe:
        def __init__(self):
            self.transformer = SimpleNamespace(
                _handle=SimpleNamespace(
                    device_id=0,
                    capacity_bytes=16 << 30,
                    resident_vram_bytes=lambda: 12 << 30,
                    vram_need_bytes=lambda shp: (events.append(("vram_need", tuple(shp))) or (10 << 30)),
                ),
                cuda_graph_mode="auto",
                sol_config=None,
            )

        def __call__(self, **kw: Any) -> dict[str, Any]:
            cb = kw.get("callback_on_step_end")
            events.append(("stage1_loop_start", callable(cb)))
            if callable(cb):
                for s_i in range(3):
                    cb(self, s_i, None, {})
            return {"latents": torch.zeros((1, 24, 7, 24, 42))}

    stages = _p_h3.make_minimax_h3_two_stage_stages(
        width=672,
        height=384,
        scale_by=2.0,
        num_frames=22,
        total_steps=6,
        split_step=3,
        upscaler="neural",
        upscaler_model_path=str(ckpt_up),
    )
    up_inst = _p_h3._unwrap_neural_upscaler(stages[1].upscaler)
    assert up_inst is not None
    with (
        mock.patch.object(
            up_inst,
            "start_bg_preload",
            side_effect=lambda **kw: events.append(("bg_preload", kw)) or True,
        ),
        mock.patch.object(_co_res, "is_cuda_graph_capturing_observable", return_value=False),
    ):
        stages[0].stage_call_adapter(_FakePipe(), stages[0], None, {})

    kinds = [e[0] for e in events]
    assert kinds.index("vram_need") < kinds.index("stage1_loop_start"), "Stage-2 demand MUST be computed BEFORE Stage-1 loop!"
    bg_events = [e[1] for e in events if e[0] == "bg_preload"]
    assert len(bg_events) == 1
    assert bg_events[0]["known_active_reserve_bytes"] == 0, "must NOT double-count DiT deficit in known_active_reserve_bytes"
    assert bg_events[0]["next_stage_vram_need_bytes"] == (14 << 30)  # live 4G deficit + 10G act

    # Real can_admit_co_residency end-to-end checks across 32G half-resident, 48G cold-start, and 8G low-VRAM!
    monkeypatch.setattr(
        _memory,
        "_read_host_ram_readonly",
        lambda: {"total_bytes": 128 << 30, "effective_available_bytes": 96 << 30},
    )
    # (a) 32G half-resident (live_used=12G, cap=16G, res=12G -> deficit=4G, act=10G, cand=700M):
    #     12G + 0 + 14G + 0.68G = 26.68G <= 0.88*32G (28.16G) -> MUST ADMIT (old double-count 30.68G rejected!)
    t_32_half = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, mem_get_info=lambda _d=0: (20 << 30, 32 << 30)))
    assert _co_res.can_admit_co_residency(
        0,
        candidate_bytes=700 << 20,
        known_active_reserve_bytes=bg_events[0]["known_active_reserve_bytes"],
        next_stage_need_bytes=bg_events[0]["next_stage_vram_need_bytes"],
        unknown_next_stage=False,
        candidate_already_resident=False,
        torch_mod=t_32_half,
    ) is True

    # (b) 48G cold-start DiT: pre-loop resident==0 (stale deficit=16G), by Step 2 DiT loaded res_now==16G (live deficit=0):
    #     live_used=16G + 0 + (0 + 10G) + 0.68G = 26.68G <= 0.88*48G (42.24G) -> MUST ADMIT (old 3x count 58.68G rejected!)
    cold_res_box = [0]
    cold_bg_events: list[dict[str, Any]] = []

    class _ColdStartPipe:
        def __init__(self):
            self.transformer = SimpleNamespace(
                _handle=SimpleNamespace(
                    device_id=0,
                    capacity_bytes=16 << 30,
                    resident_vram_bytes=lambda: cold_res_box[0],
                    vram_need_bytes=lambda _shp: 10 << 30,
                ),
                cuda_graph_mode="auto",
                sol_config=None,
            )

        def __call__(self, **kw: Any) -> dict[str, Any]:
            cb = kw.get("callback_on_step_end")
            # Simulate DiT loading full 16G weights during Step 0 before Step 2 callback fires
            cold_res_box[0] = 16 << 30
            if callable(cb):
                for s_i in range(3):
                    cb(self, s_i, None, {})
            return {"latents": torch.zeros((1, 24, 7, 24, 42))}

    stages_cold = _p_h3.make_minimax_h3_two_stage_stages(
        width=672,
        height=384,
        scale_by=2.0,
        num_frames=22,
        total_steps=6,
        split_step=3,
        upscaler="neural",
        upscaler_model_path=str(ckpt_up),
    )
    up_cold = _p_h3._unwrap_neural_upscaler(stages_cold[1].upscaler)
    assert up_cold is not None
    with (
        mock.patch.object(
            up_cold,
            "start_bg_preload",
            side_effect=lambda **kw: cold_bg_events.append(kw) or True,
        ),
        mock.patch.object(_co_res, "is_cuda_graph_capturing_observable", return_value=False),
    ):
        stages_cold[0].stage_call_adapter(_ColdStartPipe(), stages_cold[0], None, {})
    assert len(cold_bg_events) == 1
    assert cold_bg_events[0]["known_active_reserve_bytes"] == 0
    assert cold_bg_events[0]["next_stage_vram_need_bytes"] == (10 << 30)  # live deficit 0 + 10G act!
    t_48_cold = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, mem_get_info=lambda _d=0: (32 << 30, 48 << 30)))
    assert _co_res.can_admit_co_residency(
        0,
        candidate_bytes=700 << 20,
        known_active_reserve_bytes=cold_bg_events[0]["known_active_reserve_bytes"],
        next_stage_need_bytes=cold_bg_events[0]["next_stage_vram_need_bytes"],
        unknown_next_stage=False,
        candidate_already_resident=False,
        torch_mod=t_48_cold,
    ) is True

    # (c) 8G low-VRAM card: MUST REJECT!
    t_8g = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, mem_get_info=lambda _d=0: (2 << 30, 8 << 30)))
    assert _co_res.can_admit_co_residency(
        0,
        candidate_bytes=700 << 20,
        known_active_reserve_bytes=0,
        next_stage_need_bytes=14 << 30,
        unknown_next_stage=False,
        candidate_already_resident=False,
        torch_mod=t_8g,
    ) is False

    # Unload epoch mid-create forces late-result discard & destroy!
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=0: (80 << 30, 96 << 30))
    monkeypatch.setattr(
        _memory,
        "_read_host_ram_readonly",
        lambda: {"total_bytes": 128 << 30, "effective_available_bytes": 96 << 30},
    )
    entered = threading.Event()
    release = threading.Event()
    destroyed = [0]

    class _LateHandle:
        def resident_vram_bytes(self) -> int:
            return 700 << 20

        def destroy(self) -> None:
            destroyed[0] += 1

    def _slow_create():
        entered.set()
        release.wait(timeout=5.0)
        return _LateHandle()

    assert up_inst.start_bg_preload(
        run_dev=torch.device("cuda", 0),
        next_stage_vram_need_bytes=14 << 30,
        _create_fn=_slow_create,
    ) is True
    assert entered.wait(timeout=5.0)
    t_c = threading.Thread(target=lambda: _h3up.cancel_bg_upscaler_preload(device_id=0, wait=True, timeout_s=5.0))
    t_c.start()
    time.sleep(0.03)
    release.set()
    t_c.join(timeout=5.0)
    assert destroyed[0] == 1, "late SDK upscaler preload handle MUST be destroyed when unload epoch advances"


# ── U30 / M12: SDK Continuous Proportional Co-Residency, 32G Counterexample, WDDM DXGI, 0 GB Cliffs ──


def test_u30_m12_sdk_co_residency_32g_counterexample_wddm_dxgi_and_zero_gb_cliffs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("QF_WDDM_SIMULATE", raising=False)
    monkeypatch.delenv("QF_VRAM_BUDGET_MB", raising=False)
    monkeypatch.delenv("QF_UPSCALER_KEEP_RESIDENT", raising=False)
    healthy_ram = {"total_bytes": 128 << 30, "effective_available_bytes": 96 << 30}
    monkeypatch.setattr(_memory, "_read_host_ram_readonly", lambda: healthy_ram)

    cand_700 = 700 << 20
    # 1. 6G..24G standalone 700 MiB -> False; 32G/48G/96G idle -> True
    for tier_g in (6, 8, 12, 16, 20, 24):
        fb = int(tier_g * 0.9 * (1 << 30))
        t_s = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, mem_get_info=lambda _d, f=fb, g=tier_g: (f, g << 30)))
        assert _co_res.can_admit_co_residency(0, candidate_bytes=cand_700, unknown_next_stage=True, torch_mod=t_s) is False
    for tier_g in (32, 48, 96):
        fb = int(tier_g * 0.875 * (1 << 30))
        t_s = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, mem_get_info=lambda _d, f=fb, g=tier_g: (f, g << 30)))
        assert _co_res.can_admit_co_residency(0, candidate_bytes=cand_700, unknown_next_stage=True, torch_mod=t_s) is True

    # 2. Exact U30 / M12 valid 32G counterexample: total=32G, free=28G, cand=700 MiB, unknown_next_stage=True
    t_32 = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, mem_get_info=lambda _d: (28 << 30, 32 << 30)))
    assert _co_res.can_admit_co_residency(
        0, candidate_bytes=cand_700, known_active_reserve_bytes=12 << 30, pending_inflight_reserve_bytes=0,
        unknown_next_stage=True, torch_mod=t_32
    ) is False
    assert _co_res.can_admit_co_residency(
        0, candidate_bytes=cand_700, known_active_reserve_bytes=0, pending_inflight_reserve_bytes=12 << 30,
        unknown_next_stage=True, torch_mod=t_32
    ) is False
    assert _co_res.can_admit_co_residency(
        0, candidate_bytes=cand_700, known_active_reserve_bytes=0, pending_inflight_reserve_bytes=0,
        unknown_next_stage=True, torch_mod=t_32
    ) is True

    # Mutation M12 (a) & (b): drop known_active or pending_inflight -> RED!
    mut_known = _compile_mutated_fn(
        _co_res.can_admit_co_residency,
        "known_active = max(0, int(known_active_reserve_bytes or 0))",
        "known_active = 0",
    )
    with pytest.raises(AssertionError):
        assert mut_known(
            0, candidate_bytes=cand_700, known_active_reserve_bytes=12 << 30, pending_inflight_reserve_bytes=0,
            unknown_next_stage=True, torch_mod=t_32
        ) is False

    mut_pend = _compile_mutated_fn(
        _co_res.can_admit_co_residency,
        "pending_inflight = max(0, int(pending_inflight_reserve_bytes or 0))",
        "pending_inflight = 0",
    )
    with pytest.raises(AssertionError):
        assert mut_pend(
            0, candidate_bytes=cand_700, known_active_reserve_bytes=0, pending_inflight_reserve_bytes=12 << 30,
            unknown_next_stage=True, torch_mod=t_32
        ) is False

    # 3. WDDM DXGI alignment via #97 telemetry + Mutation M12 (c)
    monkeypatch.setenv("QF_WDDM_SIMULATE", "1")
    fake_lib = object()
    with mock.patch.object(
        _memory,
        "get_vram_telemetry",
        return_value={"devices": [{"device_id": 0, "dxgi_dedicated_avail_bytes": 8 << 30, "is_wddm": True}]},
    ):
        ef, et = _co_res.query_effective_cuda_vram(0, t_32, lib=fake_lib)
        assert ef == (8 << 30) and et == (32 << 30)
        assert _co_res.can_admit_co_residency(
            0, candidate_bytes=cand_700, unknown_next_stage=True, torch_mod=t_32, lib=fake_lib
        ) is False

        mut_dxgi = _compile_mutated_fn(
            _co_res.query_effective_cuda_vram,
            "if dxgi_cap is not None:\n        phys_free_b = min(phys_free_b, dxgi_cap)",
            "if False:\n        pass",
        )
        with mock.patch.object(_co_res, "query_effective_cuda_vram", mut_dxgi):
            with pytest.raises(AssertionError):
                assert _co_res.can_admit_co_residency(
                    0, candidate_bytes=cand_700, unknown_next_stage=True, torch_mod=t_32, lib=fake_lib
                ) is False

    # 4. Host RAM effective_available_bytes reuse from quantfunc.core.memory._read_host_ram_readonly()
    monkeypatch.setattr(
        _memory,
        "_read_host_ram_readonly",
        lambda: {"total_bytes": 64 << 30, "available_bytes": 48 << 30, "effective_available_bytes": 6 << 30},
    )
    # WDDM rho_ram=0.15 -> 0.15*64G = 9.6G; effective_available_bytes=6G < 9.6G -> MUST reject despite available=48G!
    assert _co_res.check_host_ram_headroom(1 << 30, is_wddm=True) is False
    monkeypatch.delenv("QF_WDDM_SIMULATE", raising=False)

    # 5. Real loader.has_native_vram_telemetry_api wiring in co_residency._query_dxgi_dedicated_avail_bytes
    from quantfunc.native import loader as _loader

    assert hasattr(_loader, "has_native_vram_telemetry_api")
    assert not hasattr(_loader, "has_vram_telemetry_api")
    co_res_text = (Path(__file__).resolve().parent.parent / "quantfunc" / "core" / "co_residency.py").read_text(encoding="utf-8")
    assert "has_vram_telemetry_api" not in co_res_text
    assert "has_native_vram_telemetry_api" in co_res_text

    # With real loader._LIB lacking telemetry symbol -> returns None without invoking get_vram_telemetry!
    tel_calls = [0]
    lib_no_tel = SimpleNamespace()
    lib_with_tel = SimpleNamespace(_qf_has_vram_telemetry_api=True, qf_get_vram_telemetry_json=lambda *_a: 0)
    with (
        mock.patch.object(_loader, "_LIB", lib_no_tel),
        mock.patch.object(
            _memory,
            "get_vram_telemetry",
            side_effect=lambda *_a, **_kw: tel_calls.__setitem__(0, tel_calls[0] + 1) or {"devices": [{"device_id": 0, "dxgi_dedicated_avail_bytes": 7 << 30}]},
        ),
    ):
        assert _co_res._query_dxgi_dedicated_avail_bytes(0) is None
        assert tel_calls[0] == 0
    with (
        mock.patch.object(_loader, "_LIB", lib_with_tel),
        mock.patch.object(
            _memory,
            "get_vram_telemetry",
            side_effect=lambda *_a, **_kw: tel_calls.__setitem__(0, tel_calls[0] + 1) or {"devices": [{"device_id": 0, "dxgi_dedicated_avail_bytes": 7 << 30}]},
        ),
    ):
        assert _co_res._query_dxgi_dedicated_avail_bytes(0) == (7 << 30)
        assert tel_calls[0] == 1

    # 6. Static 0-GB-cliff check across Track B1+B2 SDK modules!
    sdk_root = Path(__file__).resolve().parent.parent
    for rel in (
        "quantfunc/core/co_residency.py",
        "quantfunc/models/upscalers/h3_latent_upscaler.py",
        "quantfunc/pipelines/minimax_h3.py",
    ):
        src_text = (sdk_root / rel).read_text(encoding="utf-8")
        for forbidden in ("30 << 30", "26 << 30", "48 << 30", "32 << 30", "16 << 30", "3 << 34", "1 << 35"):
            assert forbidden not in src_text, f"hardcoded GB cliff {forbidden!r} leaked in {rel}"


def test_final_cr_r1_preload_offline_per_device_cancel_effver_lib_and_clip_vision_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Final CR R1->R2 parity for h3_latent_upscaler.py, minimax_h3.py, and clip.py:
    - start_bg_preload shares path resolution (repo_id/cache_dir/local_files_only) with upscale_tensor
    - per-device cancel_bg_upscaler_preload(device_id=...) isolates epochs per device
    - eff_ver is None + parallel_config consistent between start_bg_preload and _try_run_native
    - _try_run_native passes lib=lib into _should_keep_native_upscaler_resident
    - minimax_h3 passes upscaler's own resolved target device to start_bg_preload & wait/cancel
    - FastClipEncoder.encode_vision aligns patches_t to out_device BEFORE computing patches_is_host,
      supports FP16/BF16/out_fp32=True, preserves exact DeepStack layer value & order (rejecting reversed)
    - clip.py #93 resident_vram_bytes updates handle telemetry cache + embed cache hit honors unload_after_encode=True.
    """
    monkeypatch.delenv("QF_ASYNC_PRELOAD", raising=False)
    monkeypatch.delenv("QF_BG_UPSCALER_PRELOAD", raising=False)
    monkeypatch.delenv("QF_UPSCALER_KEEP_RESIDENT", raising=False)
    monkeypatch.delenv("QF_NATIVE_VISION_TOWER", raising=False)

    ckpt_up = _write_safetensors(tmp_path / "h3_up.safetensors", {"conv_in.weight": ("BF16", [4], b"\x00" * 8)})
    custom_cache = tmp_path / "airgap_cache"

    # 1. start_bg_preload forwards repo_id, cache_dir, local_files_only identically to upscale_tensor
    seen_res_kw: list[dict[str, Any]] = []

    def _spy_resolve(model_path: Any, **kw: Any) -> Path:
        seen_res_kw.append({"model_path": model_path, **kw})
        return ckpt_up

    up_airgap = _h3up.QuantFuncH3LatentUpscalerModel(
        model_path=None,
        repo_id="custom/org-h3-up",
        subfolder="sub_up",
        filename="custom_up.safetensors",
        cache_dir=custom_cache,
        local_files_only=True,
    )
    with (
        mock.patch.object(_h3up, "_should_keep_native_upscaler_resident", return_value=True),
        mock.patch.object(_h3up, "resolve_h3_upscaler_path", side_effect=_spy_resolve),
    ):
        assert up_airgap.start_bg_preload(run_dev=torch.device("cuda", 0), _create_fn=lambda: SimpleNamespace(destroy=lambda: None)) is True
        _h3up.wait_bg_upscaler_preload(device_id=0, timeout_s=5.0)
    assert seen_res_kw == [
        {
            "model_path": None,
            "repo_id": "custom/org-h3-up",
            "subfolder": "sub_up",
            "filename": "custom_up.safetensors",
            "cache_dir": custom_cache,
            "local_files_only": True,
        }
    ]

    # Negative air-gap: when local_files_only=True and checkpoint missing -> returns False cleanly
    with (
        mock.patch.object(_h3up, "_should_keep_native_upscaler_resident", return_value=True),
        mock.patch.object(_h3up, "resolve_h3_upscaler_path", side_effect=FileNotFoundError("offline miss")),
    ):
        assert up_airgap.start_bg_preload(run_dev=torch.device("cuda", 0), _create_fn=lambda: None) is False

    # Mutation: dropping local_files_only in _resolve_ckpt_path breaks offline forwarding (RED!)
    mut_kw: list[dict[str, Any]] = []
    with mock.patch.object(_h3up, "resolve_h3_upscaler_path", side_effect=lambda mp, **kw: (mut_kw.append(kw), ckpt_up)[1]):
        mut_res = _compile_mutated_fn(
            _h3up.QuantFuncH3LatentUpscalerModel._resolve_ckpt_path,
            "local_files_only=self.local_files_only,",
            "",
        )
        mut_res(up_airgap)
    with pytest.raises(AssertionError):
        assert mut_kw[-1].get("local_files_only") is True

    # 2. Per-device cancel_bg_upscaler_preload(device_id=0) does NOT abort in-flight cuda:1 preload
    up_d0 = _h3up.QuantFuncH3LatentUpscalerModel(model_path=ckpt_up)
    up_d1 = _h3up.QuantFuncH3LatentUpscalerModel(model_path=ckpt_up)
    d0_entered, d1_entered = threading.Event(), threading.Event()
    d0_release, d1_release = threading.Event(), threading.Event()
    destroyed_ids: list[str] = []

    def _mk_handle(tag: str) -> Any:
        return SimpleNamespace(destroy=lambda _t=tag: destroyed_ids.append(_t), resident_vram_bytes=lambda: 0)

    def _create_d0() -> Any:
        d0_entered.set()
        d0_release.wait(timeout=5.0)
        return _mk_handle("dev0")

    def _create_d1() -> Any:
        d1_entered.set()
        d1_release.wait(timeout=5.0)
        return _mk_handle("dev1")

    with mock.patch.object(_h3up, "_should_keep_native_upscaler_resident", return_value=True):
        assert up_d0.start_bg_preload(run_dev=torch.device("cuda", 0), _create_fn=_create_d0) is True
        assert up_d1.start_bg_preload(run_dev=torch.device("cuda", 1), _create_fn=_create_d1) is True
        assert d0_entered.wait(timeout=5.0) and d1_entered.wait(timeout=5.0)

        with _h3up._BG_UPSCALER_PRELOAD_LOCK:
            fl0 = _h3up._BG_UPSCALER_FLIGHTS[(str(ckpt_up), 0)]
            fl1 = _h3up._BG_UPSCALER_FLIGHTS[(str(ckpt_up), 1)]

        # Cancel ONLY cuda:0 while cuda:1 stays in-flight
        d0_release.set()
        assert _h3up.cancel_bg_upscaler_preload(device_id=0, wait=True, timeout_s=5.0) is True
        assert fl0["discarded"] is True and fl0["completed"] is False and "dev0" in destroyed_ids

        # Release cuda:1 -> MUST complete undisturbed!
        d1_release.set()
        assert _h3up.wait_bg_upscaler_preload(device_id=1, timeout_s=5.0) is True
        assert fl1["completed"] is True and fl1["discarded"] is False and "dev1" not in destroyed_ids

        # Global cancel (device_id=None) DOES abort cuda:1 flight
        g1_entered, g1_release = threading.Event(), threading.Event()

        def _create_g1() -> Any:
            g1_entered.set()
            g1_release.wait(timeout=5.0)
            return _mk_handle("global1")

        assert up_d1.start_bg_preload(run_dev=torch.device("cuda", 1), _create_fn=_create_g1) is True
        assert g1_entered.wait(timeout=5.0)
        with _h3up._BG_UPSCALER_PRELOAD_LOCK:
            flg1 = _h3up._BG_UPSCALER_FLIGHTS[(str(ckpt_up), 1)]
        g1_release.set()
        assert _h3up.cancel_bg_upscaler_preload(device_id=None, wait=True, timeout_s=5.0) is True
        assert flg1["discarded"] is True and "global1" in destroyed_ids

        # Mutation: global epoch bump on per-device cancel falsely aborts cuda:1 flight (RED!)
        mut_cancel_src = textwrap.dedent(inspect.getsource(_h3up.cancel_bg_upscaler_preload))
        anchor_ep = (
            "if device_id is None:\n"
            "            _BG_UPSCALER_UNLOAD_EPOCH += 1\n"
            "        else:\n"
            "            dev_key = int(device_id)\n"
            "            _BG_UPSCALER_DEVICE_UNLOAD_EPOCHS[dev_key] = _BG_UPSCALER_DEVICE_UNLOAD_EPOCHS.get(dev_key, 0) + 1"
        )
        assert anchor_ep in mut_cancel_src
        mut_loc: dict[str, Any] = {}
        exec(compile(mut_cancel_src.replace(anchor_ep, "_BG_UPSCALER_UNLOAD_EPOCH += 1", 1), "<mut:cancel_bg_epoch>", "exec"), _h3up.__dict__, mut_loc)
        m1_entered, m1_release = threading.Event(), threading.Event()
        assert up_d1.start_bg_preload(
            run_dev=torch.device("cuda", 1),
            _create_fn=lambda: (m1_entered.set(), m1_release.wait(timeout=5.0), _mk_handle("mut_d1"))[2],
        ) is True
        assert m1_entered.wait(timeout=5.0)
        with _h3up._BG_UPSCALER_PRELOAD_LOCK:
            fl_mut1 = _h3up._BG_UPSCALER_FLIGHTS[(str(ckpt_up), 1)]
        mut_loc["cancel_bg_upscaler_preload"](device_id=0, wait=True, timeout_s=5.0)
        m1_release.set()
        assert _h3up.wait_bg_upscaler_preload(device_id=1, timeout_s=5.0) is True
        with pytest.raises(AssertionError):
            assert fl_mut1["completed"] is True and fl_mut1["discarded"] is False

    # 3. eff_ver is None + parallel_config aligned between start_bg_preload & _try_run_native, plus lib=lib passthrough
    from quantfunc.native import handle as _nat_handle
    from quantfunc.native import loader as _nat_loader

    class _FakeUpLib:
        def qf_upscaler_create(self, *_a: Any) -> int:
            return _capi.QF_OK

        def qf_upscaler_destroy(self, *_a: Any) -> None:
            return None

        def qf_upscaler_run(self, *_a: Any) -> int:
            return _capi.QF_OK

        def qf_upscaler_unload_vram(self, *_a: Any) -> int:
            return _capi.QF_OK

        def qf_upscaler_resident_vram_bytes(self, *_a: Any) -> int:
            return _capi.QF_OK

    fake_up_lib = _FakeUpLib()
    create_calls_bg: list[dict[str, Any]] = []

    def _spy_nat_create(_lib: Any, **kw: Any) -> Any:
        create_calls_bg.append(dict(kw))
        return SimpleNamespace(
            destroy=lambda: None,
            resident_vram_bytes=lambda: 0,
            release_borrow=lambda: None,
            acquire_borrow=lambda: True,
        )

    up_mgpu = _h3up.QuantFuncH3LatentUpscalerModel(
        model_path=ckpt_up,
        parallel={"devices": [0, 1]},
        _lib=fake_up_lib,
    )
    with (
        mock.patch.object(_h3up, "_should_keep_native_upscaler_resident", return_value=True),
        mock.patch.object(_h3up, "sync_native_auth_config", return_value=None),
        mock.patch.object(_nat_loader, "has_native_upscaler_api", return_value=True),
        mock.patch.object(_nat_loader, "resolve_effective_engine_version", return_value=None),
        mock.patch.object(_nat_handle.NativeUpscalerHandle, "create", side_effect=_spy_nat_create),
    ):
        assert up_mgpu.start_bg_preload(run_dev=torch.device("cuda", 0)) is True
        _h3up.wait_bg_upscaler_preload(device_id=0, timeout_s=5.0)
        assert create_calls_bg == [], "start_bg_preload must skip multi-GPU preload when eff_ver is None!"
        # _try_run_native also rejects eff_ver is None with UnsupportedError
        with pytest.raises(_errors.UnsupportedError):
            up_mgpu._try_run_native(
                torch.zeros((1, 24, 1, 2, 2), dtype=torch.float32),
                ckpt_path=ckpt_up,
                run_dev=torch.device("cuda", 0),
                target_hw=(4, 4),
                norm_stats=(torch.zeros((1, 24, 1, 1, 1)), torch.ones((1, 24, 1, 1, 1))),
            )

    # Positive: eff_ver=(0, 0, 31) admits multi-GPU preload with "parallel" config
    with (
        mock.patch.object(_h3up, "_should_keep_native_upscaler_resident", return_value=True),
        mock.patch.object(_h3up, "sync_native_auth_config", return_value=None),
        mock.patch.object(_nat_loader, "has_native_upscaler_api", return_value=True),
        mock.patch.object(_nat_loader, "resolve_effective_engine_version", return_value=(0, 0, 31)),
        mock.patch.object(_nat_handle.NativeUpscalerHandle, "create", side_effect=_spy_nat_create),
    ):
        assert up_mgpu.start_bg_preload(run_dev=torch.device("cuda", 0)) is True
        _h3up.wait_bg_upscaler_preload(device_id=0, timeout_s=5.0)
    assert len(create_calls_bg) == 1 and "parallel" in create_calls_bg[0]["config_json"]
    _h3up.clear_h3_upscaler_cache()

    # _try_run_native passes lib=lib into _should_keep_native_upscaler_resident
    seen_keep_libs: list[Any] = []
    up_single = _h3up.QuantFuncH3LatentUpscalerModel(model_path=ckpt_up, _lib=fake_up_lib)

    class _FakeNativeUpHandle:
        def __init__(self) -> None:
            self._destroy_lock = threading.Lock()
            self._retire_when_idle = False

        def acquire_borrow(self) -> bool:
            return True

        def release_borrow(self) -> None:
            pass

        def new_run_params(self) -> Any:
            return SimpleNamespace()

        def run(self, _p: Any) -> None:
            pass

        def resident_vram_bytes(self) -> int:
            return 1024

        def unload_vram(self, _req: int = 0) -> int:
            return 0

        def destroy(self) -> None:
            pass

    def _spy_keep(*_a: Any, **kw: Any) -> bool:
        seen_keep_libs.append(kw.get("lib"))
        return True

    fake_cuda_dev = torch.device("cuda", 0)
    orig_tensor_to = torch.Tensor.to

    def _cpu_safe_to(self: torch.Tensor, *a: Any, **kw: Any) -> torch.Tensor:
        if "device" in kw:
            kw = {k: v for k, v in kw.items() if k != "device"}
        return orig_tensor_to(self, *a, **kw)

    with (
        mock.patch.object(_h3up, "sync_native_auth_config", return_value=None),
        mock.patch.object(_h3up, "_should_keep_native_upscaler_resident", side_effect=_spy_keep),
        mock.patch.object(_nat_loader, "has_native_upscaler_api", return_value=True),
        mock.patch.object(_nat_loader, "resolve_effective_engine_version", return_value=(0, 0, 31)),
        mock.patch.object(_nat_handle.NativeUpscalerHandle, "create", return_value=_FakeNativeUpHandle()),
        mock.patch.object(torch.cuda, "is_available", return_value=False),
        mock.patch.object(torch, "empty", side_effect=lambda shape, **kw: torch.zeros(shape, dtype=kw.get("dtype", torch.float32))),
        monkeypatch.context() as mp_to,
    ):
        mp_to.setattr(torch.Tensor, "to", _cpu_safe_to)
        _out = up_single._try_run_native(
            torch.zeros((1, 24, 1, 2, 2), dtype=torch.float32),
            ckpt_path=ckpt_up,
            run_dev=fake_cuda_dev,
            target_hw=(4, 4),
            norm_stats=(torch.zeros((1, 24, 1, 1, 1)), torch.ones((1, 24, 1, 1, 1))),
            compute_dtype=torch.float32,
        )
    assert seen_keep_libs == [fake_up_lib], f"Expected lib=fake_up_lib passed into _should_keep_native_upscaler_resident, got {seen_keep_libs}"
    _h3up.clear_h3_upscaler_cache()

    # 4. minimax_h3.py passes upscaler's own resolved target device (not Stage-1 DiT's device) to start_bg_preload / wait / cancel
    from quantfunc.pipelines.h3_upscaler import MiniMaxH3NeuralLatentUpscaler

    assert _p_h3._resolve_upscaler_preload_device(MiniMaxH3NeuralLatentUpscaler(model_path=ckpt_up, device="cuda:1"), 0) == torch.device("cuda", 1)
    assert _p_h3._resolve_upscaler_preload_device(MiniMaxH3NeuralLatentUpscaler(model_path=ckpt_up, device="cpu"), 0) == torch.device("cpu")
    assert _p_h3._resolve_upscaler_preload_device(MiniMaxH3NeuralLatentUpscaler(model_path=ckpt_up, parallel={"devices": [1, 2]}), 0) == torch.device("cuda", 1)
    assert _p_h3._resolve_upscaler_preload_device(MiniMaxH3NeuralLatentUpscaler(model_path=ckpt_up), 2) == torch.device("cuda", 2)

    seen_bg_run_devs: list[torch.device] = []
    seen_wait_devs: list[int | None] = []
    seen_cancel_devs: list[int | None] = []
    up_dev1 = MiniMaxH3NeuralLatentUpscaler(model_path=ckpt_up, device="cuda:1")
    monkeypatch.setattr(
        up_dev1,
        "start_bg_preload",
        lambda *, run_dev=None, **_kw: (seen_bg_run_devs.append(run_dev), True)[1],
    )
    stages = _p_h3.make_minimax_h3_two_stage_stages(
        variant="fl2va", width=640, height=384, num_frames=5, total_steps=6, split_step=3, upscaler=up_dev1
    )
    fake_s1_xfm = SimpleNamespace(
        _handle=SimpleNamespace(device_id=0, cuda_graph_mode="off"),
        config=SimpleNamespace(in_channels=24),
        cuda_graph_mode="off",
    )

    class _FakeS1Pipe:
        transformer = fake_s1_xfm

        def __call__(self, *, callback_on_step_end: Any = None, **_kw: Any) -> Any:
            if callable(callback_on_step_end):
                callback_on_step_end(self, 1, None, {})
            return {"latents": torch.zeros((1, 24, 2, 12, 20))}

    with (
        mock.patch.object(_co_res, "should_trigger_stage1_upscaler_preload", return_value=True),
        mock.patch.object(_h3up, "wait_bg_upscaler_preload", side_effect=lambda *, device_id=None, **_kw: seen_wait_devs.append(device_id) or True),
        mock.patch.object(_h3up, "cancel_bg_upscaler_preload", side_effect=lambda *, device_id=None, **_kw: seen_cancel_devs.append(device_id) or True),
    ):
        stages[0].stage_call_adapter(_FakeS1Pipe(), stages[0], None, {})
    assert seen_bg_run_devs == [torch.device("cuda", 1)]
    assert seen_wait_devs == [1]

    class _FailS1Pipe(_FakeS1Pipe):
        def __call__(self, *, callback_on_step_end: Any = None, **_kw: Any) -> Any:
            if callable(callback_on_step_end):
                callback_on_step_end(self, 1, None, {})
            raise RuntimeError("stage1_boom")

    with (
        mock.patch.object(_co_res, "should_trigger_stage1_upscaler_preload", return_value=True),
        mock.patch.object(_h3up, "cancel_bg_upscaler_preload", side_effect=lambda *, device_id=None, **_kw: seen_cancel_devs.append(device_id) or True),
    ):
        with pytest.raises(RuntimeError, match="stage1_boom"):
            stages[0].stage_call_adapter(_FailS1Pipe(), stages[0], None, {})
    assert seen_cancel_devs == [1]

    # 5. FastClipEncoder.encode_vision: CUDA->CPU patches_is_host==1, CUDA->CUDA patches_is_host==0,
    #    FP16/BF16/out_fp32=True, exact DeepStack layer value/order check (rejecting reversed order!),
    #    plus #93 resident_vram_bytes telemetry cache update & cache hit unload_after_encode=True
    clip_ckpt = _write_safetensors(tmp_path / "clip_r1.safetensors", {"visual.deepstack_merger_list.0.norm.weight": ("BF16", [4], b"\x00" * 8)})
    v2_records: list[dict[str, Any]] = []
    unload_calls = [0]
    encode_calls = [0]
    res_bytes_val = [123456789]

    class _FakeClipR1Lib:
        _qf_mock_cpu = True

        def qf_clip_probe(self, _p, _cfg, info_ptr):
            info_ptr._obj.hidden_size = 8
            info_ptr._obj.num_layers = 4
            info_ptr._obj.act_dtype = _capi.QF_DTYPE_BF16
            info_ptr._obj.has_vision_tower = 1
            info_ptr._obj.supports_current_sm = 1
            return _capi.QF_OK

        def qf_clip_create(self, _p, _cfg, out_h):
            out_h._obj.value = 0x9100
            return _capi.QF_OK

        def qf_clip_destroy(self, _h):
            return None

        def qf_clip_get_info(self, _h, info_ptr):
            info_ptr._obj.hidden_size = 8
            info_ptr._obj.num_layers = 4
            info_ptr._obj.act_dtype = _capi.QF_DTYPE_BF16
            info_ptr._obj.has_vision_tower = 1
            info_ptr._obj.supports_current_sm = 1
            return _capi.QF_OK

        def qf_clip_get_stats(self, _h, buf, cap, out_len):
            payload = json.dumps(
                {
                    "vision_tower_native_supported": True,
                    "vision_spatial_merge_size": 2,
                    "vision_num_deepstack": 3,
                }
            ).encode("utf-8") + b"\x00"
            out_len._obj.value = len(payload)
            if buf and cap >= len(payload):
                ctypes.memmove(buf, payload, len(payload))
            return _capi.QF_OK

        def qf_clip_encode(self, _h, params_ptr):
            p_base = ctypes.cast(params_ptr, ctypes.POINTER(_capi.QFClipEncodeParams)).contents
            if int(p_base.struct_size) == 200:
                v2 = ctypes.cast(params_ptr, ctypes.POINTER(_capi.QFClipEncodeParamsV2)).contents
                v2_records.append(
                    {
                        "flags": int(v2.base.flags),
                        "dtype": int(v2.vision_patches_dtype),
                        "is_host": int(v2.vision_patches_is_host),
                        "num_ds": int(v2.vision_out_num_deepstack),
                        "out_bytes": int(v2.base.out_hidden_bytes),
                    }
                )
                is_fp32_out = bool(int(v2.base.flags) & _capi.QF_CLIP_FLAG_OUTPUT_FP32)
                if is_fp32_out:
                    n_el = 4 * 8
                    out_arr = (ctypes.c_float * n_el).from_address(int(v2.base.out_hidden_dev))
                    for i in range(n_el):
                        out_arr[i] = 7.5
                    for k in range(int(v2.vision_out_num_deepstack)):
                        ds_arr = (ctypes.c_float * n_el).from_address(int(v2.vision_out_deepstack_dev[k]))
                        val = float((k + 1) * 11.0)
                        for i in range(n_el):
                            ds_arr[i] = val
                return _capi.QF_OK
            encode_calls[0] += 1
            return _capi.QF_OK

        def qf_clip_set_runtime_options(self, *_a):
            return _capi.QF_OK

        def qf_clip_unload_vram(self, _h, out_f):
            unload_calls[0] += 1
            out_f._obj.value = res_bytes_val[0]
            return _capi.QF_OK

        def qf_clip_resident_vram_bytes(self, _h, out_b):
            out_b._obj.value = res_bytes_val[0]
            return _capi.QF_OK

        def qf_last_error(self):
            return b""

    # Fake tensor mimicking a CUDA device tensor without touching real GPU hardware
    class _FakeCudaPatches:
        def __init__(self, backing: torch.Tensor, dev: torch.device) -> None:
            self._backing = backing
            self.device = dev
            self.dtype = backing.dtype
            self.ndim = backing.ndim
            self.shape = backing.shape

        def detach(self) -> _FakeCudaPatches:
            return self

        def contiguous(self) -> _FakeCudaPatches:
            return _FakeCudaPatches(self._backing.contiguous(), self.device)

        def to(self, *, device: Any = None, dtype: Any = None) -> Any:
            target_dev = torch.device(device) if device is not None else self.device
            target_dt = dtype if dtype is not None else self.dtype
            new_b = self._backing.to(dtype=target_dt)
            if target_dev.type == "cpu":
                return new_b
            return _FakeCudaPatches(new_b, target_dev)

        def data_ptr(self) -> int:
            return int(self._backing.data_ptr())

        def numel(self) -> int:
            return int(self._backing.numel())

        def element_size(self) -> int:
            return int(self._backing.element_size())

    fake_r1_lib = _FakeClipR1Lib()
    with (
        mock.patch.object(_clip_mod, "sync_native_auth_config"),
        mock.patch.object(_clip_mod.handle, "_maybe_emit_free_wm_notice"),
        mock.patch.object(_clip_mod.handle, "_refresh_cache_dir_best_effort"),
    ):
        enc_r1 = _clip_mod.FastClipEncoder(
            clip_ckpt,
            attention_backend="auto",
            unload_after_encode=True,
            lib=fake_r1_lib,
        )
    try:
        grid = torch.tensor([[1, 4, 4]], dtype=torch.int32)
        # (a) CUDA->CPU: out_device=cpu, patches on cuda:0 -> MUST move to CPU and set patches_is_host == 1!
        cuda_p0 = _FakeCudaPatches(torch.randn((16, 48), dtype=torch.float32), torch.device("cuda", 0))
        out_h, ds_list = enc_r1.encode_vision(vision_patches=cuda_p0, grid_thw=grid, num_deepstack=3, out_fp32=True)
        assert v2_records[-1]["is_host"] == 1, "CUDA->CPU encode_vision passed patches_is_host=0!"
        assert v2_records[-1]["flags"] == (_capi.QF_CLIP_FLAG_VISION_ENCODE | _capi.QF_CLIP_FLAG_OUTPUT_FP32)
        assert out_h.dtype == torch.float32 and float(out_h.mean().item()) == pytest.approx(7.5)
        # Exact DeepStack layer values & strict ascending order [11.0, 22.0, 33.0] (rejects reversed order!)
        ds_means = [float(d.mean().item()) for d in ds_list]
        assert ds_means == pytest.approx([11.0, 22.0, 33.0])
        assert ds_means != pytest.approx([33.0, 22.0, 11.0])

        # (b) FP16 & BF16 patch dtypes + out_fp32=False (uses act_dtype=BF16)
        for pt_dt, exp_qf_dt in ((torch.float16, _capi.QF_DTYPE_FP16), (torch.bfloat16, _capi.QF_DTYPE_BF16)):
            p_dt = torch.zeros((16, 48), dtype=pt_dt)
            out_act, ds_act = enc_r1.encode_vision(vision_patches=p_dt, grid_thw=grid, num_deepstack=2, out_fp32=False)
            assert v2_records[-1]["dtype"] == exp_qf_dt
            assert v2_records[-1]["is_host"] == 1
            assert (v2_records[-1]["flags"] & _capi.QF_CLIP_FLAG_OUTPUT_FP32) == 0
            assert out_act.dtype == torch.bfloat16 and all(d.dtype == torch.bfloat16 for d in ds_act)

        # (c) CUDA->CUDA (same device cuda:0 AND cross-device cuda:1 -> cuda:0): patches_is_host == 0!
        #     CPU->CUDA: stays host -> patches_is_host == 1!
        class _FakeTorchCudaProxy:
            cuda = SimpleNamespace(
                is_available=lambda: True,
                device_count=lambda: 2,
                current_stream=lambda _dev: SimpleNamespace(cuda_stream=0xCAFE),
            )

            @staticmethod
            def empty(shape: Any, dtype: Any = torch.float32, device: Any = None) -> _FakeCudaPatches:
                return _FakeCudaPatches(
                    torch.zeros(shape, dtype=dtype),
                    torch.device(device) if device is not None else torch.device("cpu"),
                )

            def __getattr__(self, name: str) -> Any:
                return getattr(torch, name)

        fake_torch_cuda = _FakeTorchCudaProxy()
        with (
            mock.patch.object(_clip_mod, "_require_torch", return_value=fake_torch_cuda),
            mock.patch.object(enc_r1, "_resolve_output_device", return_value=torch.device("cuda", 0)),
        ):
            enc_r1.encode_vision(
                vision_patches=_FakeCudaPatches(torch.zeros((16, 48), dtype=torch.float16), torch.device("cuda", 0)),
                grid_thw=grid,
                num_deepstack=1,
            )
            assert v2_records[-1]["is_host"] == 0 and v2_records[-1]["dtype"] == _capi.QF_DTYPE_FP16

            enc_r1.encode_vision(
                vision_patches=_FakeCudaPatches(torch.zeros((16, 48), dtype=torch.bfloat16), torch.device("cuda", 1)),
                grid_thw=grid,
                num_deepstack=1,
            )
            assert v2_records[-1]["is_host"] == 0 and v2_records[-1]["dtype"] == _capi.QF_DTYPE_BF16

            enc_r1.encode_vision(vision_patches=torch.zeros((16, 48), dtype=torch.float32), grid_thw=grid, num_deepstack=1)
            assert v2_records[-1]["is_host"] == 1

        # (d) Mutation: old CUDA-before-align logic mislabels CUDA->CPU as patches_is_host == 0 (RED!)
        ev_src = textwrap.dedent(inspect.getsource(_clip_mod.FastClipEncoder.encode_vision))
        new_align = (
            'if getattr(out_device, "type", None) == "cuda":\n'
            '        if getattr(patches_t.device, "type", None) != "cpu" and patches_t.device != out_device:\n'
            "            patches_t = patches_t.to(device=out_device).contiguous()\n"
            '    elif getattr(patches_t.device, "type", None) != "cpu":\n'
            '        patches_t = patches_t.to(device="cpu").contiguous()\n'
            '    patches_is_host = 0 if getattr(patches_t.device, "type", None) == "cuda" else 1'
        )
        old_buggy = (
            'if getattr(patches_t.device, "type", None) == "cuda":\n'
            "        if patches_t.device != out_device:\n"
            "            patches_t = patches_t.to(device=out_device).contiguous()\n"
            "        patches_is_host = 0\n"
            "    else:\n"
            "        patches_is_host = 1"
        )
        assert new_align in ev_src
        mut_ev = _compile_mutated_fn(_clip_mod.FastClipEncoder.encode_vision, new_align, old_buggy)
        mut_ev(enc_r1, vision_patches=cuda_p0, grid_thw=grid, num_deepstack=1, out_fp32=True)
        with pytest.raises(AssertionError):
            assert v2_records[-1]["is_host"] == 1

        # (e) #93 resident_vram_bytes delegates through NativeClipHandle and updates _last_resident_vram_bytes
        assert enc_r1._clip_handle is not None
        assert enc_r1._clip_handle._last_resident_vram_bytes == 0
        assert enc_r1.resident_vram_bytes() == 123456789
        assert enc_r1._clip_handle._last_resident_vram_bytes == 123456789

        # (f) Embed cache HIT respects instance default unload_after_encode=True (and explicit False overrides)
        unload_calls[0] = 0
        encode_calls[0] = 0
        ids = torch.tensor([[1, 2, 3]], dtype=torch.int32)
        enc_r1.encode(ids)  # miss -> native encode + unload
        assert encode_calls[0] == 1 and unload_calls[0] == 1
        enc_r1.encode(ids)  # cache HIT with default unload_after_encode=None -> MUST still unload!
        assert encode_calls[0] == 1 and unload_calls[0] == 2
        enc_r1.encode(ids, unload_after_encode=False)  # explicit False -> MUST NOT unload!
        assert encode_calls[0] == 1 and unload_calls[0] == 2
    finally:
        enc_r1.close()

    # Closed handle still raises RuntimeError on resident_vram_bytes()
    with pytest.raises(RuntimeError):
        enc_r1.resident_vram_bytes()
