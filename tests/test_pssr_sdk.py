"""Pure-CPU unit, contract, layering, and mutation tests for QuantFunc PSSR SDK (L2 & L4)."""

from __future__ import annotations

import ast
import ctypes
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from quantfunc.core.registry import get_model_spec
from quantfunc.models import pssr as mpssr
from quantfunc.pipelines import pssr as ppssr


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int]]]) -> str:
    header: dict[str, Any] = {}
    offset = 0
    for name, (dtype, shape) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + 4]}
        offset += 4
    raw_hdr = json.dumps(header).encode("utf-8")
    path.write_bytes(len(raw_hdr).to_bytes(8, "little") + raw_hdr + (b"\x00" * offset))
    return str(path)


def test_pssr_registry_allowlists_and_l2_layering(tmp_path: Path) -> None:
    spec = get_model_spec("pssr")
    assert spec.engine_arch == "pssr"
    assert mpssr.PSSR_SPEC["vae_arch"] == "wan21_causal3d"
    assert len(mpssr.PSSR_CREATE_CONFIG_ALLOWLIST) == 23
    assert len(mpssr.PSSR_SESSION_OPTIONS_ALLOWLIST) == 48
    assert ctypes.sizeof(mpssr.QFEnhanceVsrPostprocessParams) > ctypes.sizeof(ctypes.c_size_t)
    assert ctypes.sizeof(mpssr.QFPssrTilePlanParams) > ctypes.sizeof(ctypes.c_size_t)

    # Verify L2 models/pssr.py obeys 5-layer DAG (zero L3/L4 imports) & zero suspect geometry BinOps
    src_path = Path(mpssr.__file__)
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    forbidden_hi = ("accelerate", "sampling", "enhance", "pipelines", "cli")
    suspect_ints = {8, 16, 32, 64, 128, 192, 256, 512, 768, 1024, 1536, 2048, 3072, 4096}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not any(alias.name.startswith(f"quantfunc.{h}") for h in forbidden_hi)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not any(node.module.startswith(f"quantfunc.{h}") for h in forbidden_hi)
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult | ast.FloorDiv | ast.Div | ast.Mod):
            for side in (node.left, node.right):
                if isinstance(side, ast.Constant) and type(side.value) is int:
                    assert side.value not in suspect_ints, f"Hardcoded geometry int {side.value} at line {node.lineno}"


def test_wan_legacy_21_rejected_and_mutation_m1(tmp_path: Path) -> None:
    base_good = _write_safetensors(
        tmp_path / "pssr_base_30l.safetensors",
        {"patch_embedding.weight": ("BF16", [1536, 32, 1, 2, 2])},
    )
    base_flat = _write_safetensors(
        tmp_path / "pssr_base_flat.safetensors",
        {"patch_embedding.weight": ("BF16", [1536, 128])},
    )
    wan21_5d = _write_safetensors(
        tmp_path / "wan21_1.3b.safetensors",
        {"patch_embedding.weight": ("BF16", [1536, 16, 1, 2, 2])},
    )
    wan21_2d = _write_safetensors(
        tmp_path / "wan21_flat.safetensors",
        {"patch_embedding.weight": ("BF16", [1536, 64])},
    )
    assert mpssr.validate_pssr_base_header(base_good)
    assert mpssr.validate_pssr_base_header(base_flat)

    for bad in (wan21_5d, wan21_2d):
        with pytest.raises(ValueError, match="WAN_LEGACY_21"):
            mpssr.validate_pssr_base_header(bad)

    # Mutation M1: relaxing in_dim==16 guard lets Wan 2.1 slip into PSSR validator
    src = Path(mpssr.__file__).read_text(encoding="utf-8")
    mutated = src.replace(
        "if (len(shape) == _RANK_5D and in_ch == wan21_in) or (len(shape) == _RANK_2D and in_ch == wan21_flat):",
        "if False:",
        1,
    )
    assert mutated != src
    ns: dict[str, Any] = {"__file__": str(mpssr.__file__)}
    exec(compile(mutated, str(mpssr.__file__), "exec"), ns)  # noqa: S102
    with pytest.raises(ValueError, match="Invalid PSSR Base"):
        # Without WAN_LEGACY_21 guard it stops raising WAN_LEGACY_21
        ns["validate_pssr_base_header"](wan21_5d)


def test_transformer_dual_mode_ctx_key_isolation_and_guards(tmp_path: Path) -> None:
    base = _write_safetensors(
        tmp_path / "pssr_base_30l.safetensors",
        {"patch_embedding.weight": ("BF16", [1536, 32, 1, 2, 2])},
    )
    draft = _write_safetensors(
        tmp_path / "pssr_draft_10l.safetensors",
        {"blocks.0.fusion_fc.weight": ("BF16", [1536, 1536])},
    )
    ctx_good = _write_safetensors(
        tmp_path / "empty_prompt_context.safetensors",
        {"context": ("BF16", [1, 512, 4096])},
    )
    ctx_bad = _write_safetensors(
        tmp_path / "bad_ctx.safetensors",
        {"context": ("BF16", [1, 512, 1024])},
    )
    with pytest.raises(ValueError, match="PSSR_NO_CTX"):
        mpssr.validate_pssr_empty_context(ctx_bad)

    calls: list[dict[str, Any]] = []

    def _step_runner(**kw: Any) -> torch.Tensor:
        calls.append(kw)
        b, _, t, h, w = kw["hidden_states"].shape
        return torch.zeros((b, 16, t, h, w))

    xfm = mpssr.QuantFuncPSSRTransformer3DModel.from_single_file(
        base,
        draft_model_path=draft,
        empty_context_path=ctx_good,
        attention_backend="int8",
        parallel={"devices": [0, 1], "strategy": "auto"},
        _step_runner=_step_runner,
        _sm_probe=lambda _idx: 89,
    )
    assert xfm.build_create_config()["model_arch"] == "pssr"
    assert "parallel" in xfm.build_create_config()

    # Fast mode: total_steps=1, nominal_time=699, fast+detail>0 rejected
    x = torch.randn((1, 32, 5, 16, 16))
    out_fast = xfm(x, step_index=0, total_steps=1, cfg_context_key=mpssr.make_pssr_chunk_ctx_key(0, 0))
    assert tuple(out_fast.sample.shape) == (1, 16, 5, 16, 16)
    assert calls[-1]["nominal_time"] == 699.0

    with pytest.raises(ValueError, match="PSSR_FAST_NO_DETAIL"):
        xfm(x, step_index=0, total_steps=1, detail_restore=0.4)
    with pytest.raises(ValueError, match="PSSR_BAD_STEPS"):
        xfm(x, step_index=0, total_steps=3)

    # Interleaved multi-tile cfg_context_key isolation (6 slots in same session)
    keys = [mpssr.make_pssr_chunk_ctx_key(t, w) for w in range(2) for t in range(3)]
    assert len(set(keys)) == 6 and all(k > 0 for k in keys)
    for k in keys:
        xfm(x, step_index=0, total_steps=4, cfg_context_key=k)
    for k in keys:
        xfm(x, step_index=1, total_steps=4, cfg_context_key=k)
        assert calls[-1]["nominal_time"] == 599.0
    assert len(xfm._slot_states) == 6
    xfm.end_session()
    assert len(xfm._slot_states) == 0


def test_pssr_pipeline_alpha_audio_windows_mutation_and_version_gate(tmp_path: Path) -> None:
    base = _write_safetensors(
        tmp_path / "pssr_base_30l.safetensors",
        {"patch_embedding.weight": ("BF16", [1536, 32, 1, 2, 2])},
    )
    draft = _write_safetensors(
        tmp_path / "pssr_draft_10l.safetensors",
        {"blocks.0.fusion_fc.weight": ("BF16", [1536, 1536])},
    )
    ctx_good = _write_safetensors(
        tmp_path / "empty_prompt_context.safetensors",
        {"context": ("BF16", [1, 512, 4096])},
    )

    # Multi-GPU heterogeneous SM & cfg_parallel rejected
    with pytest.raises(RuntimeError, match="PAR_HETEROG_SM"):
        ppssr.load_pssr_pipeline(
            base,
            empty_context_path=ctx_good,
            devices=[0, 1],
            _sm_probe=lambda idx: 75 if idx == 0 else 89,
        )
    with pytest.raises(ValueError, match="cfg_parallel"):
        ppssr.load_pssr_pipeline(
            base,
            empty_context_path=ctx_good,
            parallel={"devices": [0, 1], "strategy": "cfg_parallel"},
        )

    captured: list[dict[str, Any]] = []

    def _runner(*, rgb: torch.Tensor, spec: dict[str, Any], context_embeds: Any) -> torch.Tensor:
        captured.append(spec)
        return torch.full((int(rgb.shape[0]), spec["out_h"], spec["out_w"], 3), 0.25, dtype=rgb.dtype)

    pipe = ppssr.load_pssr_pipeline(
        base,
        draft_model_path=draft,
        empty_context_path=ctx_good,
        _runner=_runner,
    )
    rgba = torch.rand((5, 64, 96, 4), dtype=torch.float32)
    aud = {"waveform": torch.ones((1, 2, 320)), "sample_rate": 32000}

    with pytest.raises(ValueError, match="PSSR_FAST_NO_DETAIL"):
        pipe(rgba, mode="fast", detail_restore=0.5)
    with pytest.raises(ValueError, match="color_match"):
        pipe(rgba, mode="quality", color_match="cie_lab_reinhard")

    res = pipe(rgba, mode="quality", scale=1.5, detail_restore=0.4, audio=aud)
    assert tuple(res.frames.shape) == (5, 96, 144, 4)
    assert res.audio["sample_rate"] == 32000
    assert torch.equal(res.audio["waveform"], aud["waveform"])
    pipe.close()

    # U12 / U13 Mutation M4: skip_leading=1, full 4k+1 tail window backtrack, and 1000-entry FlowScheduler LUT
    wins_65 = ppssr.plan_pssr_temporal_windows(65, 33, 16)
    assert [w["start"] for w in wins_65] == [0, 17, 32]
    assert wins_65[1]["skip_leading"] == 1
    assert all(w["count"] == 33 for w in wins_65)
    assert ppssr.plan_pssr_temporal_windows(21, 17, 8) == [
        {"start": 0, "count": 17, "overlap_prev": 0, "skip_leading": 0},
        {"start": 4, "count": 17, "overlap_prev": 13, "skip_leading": 1},
    ]
    assert ppssr.plan_pssr_temporal_windows(1, 33, 16) == [{"start": 0, "count": 1, "overlap_prev": 0, "skip_leading": 0}]
    assert abs(ppssr.pssr_flow_sigma(0.5) - (2.5 / 3.0)) < 1e-9
    assert ppssr.lookup_pssr_flow_sigmas([699, 599, 499, 399]) == pytest.approx(
        [0.699824, 0.600312, 0.500600, 0.400815],
        abs=1e-6,
    )

    # U36 < 0.0.28 engine check & version clamping check (marker=(0,0,27) vs qf_version=b"0.0.28")
    with pytest.raises(RuntimeError, match="0.0.28"):
        mpssr.assert_pssr_engine_version(SimpleNamespace(qf_version=lambda: b"0.0.27"))
    with pytest.raises(RuntimeError, match="0.0.28"):
        mpssr.assert_pssr_engine_version(
            SimpleNamespace(_qf_engine_version=(0, 0, 27), qf_version=lambda: b"0.0.28")
        )


def test_pssr_native_execution_without_runner_license_and_version_clamping(tmp_path: Path) -> None:
    from conftest import FakeQFLib, _FakeSym

    from quantfunc.native import capi

    base = _write_safetensors(
        tmp_path / "pssr_base_30l.safetensors",
        {"patch_embedding.weight": ("BF16", [1536, 32, 1, 2, 2])},
    )
    draft = _write_safetensors(
        tmp_path / "pssr_draft_10l.safetensors",
        {"blocks.0.fusion_fc.weight": ("BF16", [1536, 1536])},
    )
    vae_file = _write_safetensors(
        tmp_path / "wan21_vae.safetensors",
        {"decoder.conv1.weight": ("BF16", [16, 16, 3, 3, 3])},
    )
    ctx_file = tmp_path / "empty_prompt_context.safetensors"
    ctx_hdr = json.dumps({"context": {"dtype": "F32", "shape": [1, 4, 4096], "data_offsets": [0, 4 * 4096 * 4]}}).encode("utf-8")
    ctx_file.write_bytes(len(ctx_hdr).to_bytes(8, "little") + ctx_hdr + b"\x00" * (4 * 4096 * 4))
    ctx_good = str(ctx_file)
    lic_file = tmp_path / "user.qf_license"
    lic_file.write_text("{}", encoding="utf-8")

    # 1. Fail closed when _runner is None and native engine / VAE is missing (never return zeros/bicubic!)
    from quantfunc.native import loader as _qf_loader

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(_qf_loader, "load_lib", lambda **_kw: (_ for _ in ()).throw(FileNotFoundError("no engine in test")))
        pipe_no_lib = ppssr.load_pssr_pipeline(base, vae_path=vae_file, empty_context_path=ctx_good)
        with pytest.raises(RuntimeError, match="native handle is required"):
            pipe_no_lib(torch.rand((2, 64, 96, 3)))

    # 2. Full native execution without _runner + strict Engine v0.0.28 C++ contract checks
    class _MockPssrLib(FakeQFLib):
        def __init__(self) -> None:
            super().__init__(engine_version=(0, 0, 28))
            self.post_ops: list[int] = []
            self.post_opts: list[dict[str, Any] | None] = []
            self.post_records: list[dict[str, Any]] = []
            self.vae_create_cfgs: list[dict[str, Any]] = []
            self.vae_decode_calls: list[dict[str, Any]] = []
            self.enc_streams: list[int] = []
            self.vae_decodes: int = 0
            self.tile_plans: int = 0
            self.step_latents: list[tuple[torch.Tensor, torch.Tensor]] = []
            self.last_lq_lat_ptr: int = 0
            self.expect_base_decode: bool = False
            self.win_draft_vals: list[torch.Tensor] | None = None
            self._qf_requires_device_ptrs: bool = False
            self.qf_default_vae_create_params = _FakeSym(lambda: capi.QFVaeCreateParams(struct_size=ctypes.sizeof(capi.QFVaeCreateParams)))
            self.qf_vae_estimate_vram = _FakeSym(lambda _p, _e: capi.QF_OK)
            self.qf_vae_create = _FakeSym(self._vae_create)
            self.qf_vae_destroy = _FakeSym(lambda _v: capi.QF_OK)
            self.qf_default_vae_decode_params = _FakeSym(lambda: capi.QFVaeDecodeParams(struct_size=ctypes.sizeof(capi.QFVaeDecodeParams)))
            self.qf_default_vae_decode_batch_params = _FakeSym(lambda: capi.QFVaeDecodeBatchParams(struct_size=ctypes.sizeof(capi.QFVaeDecodeBatchParams)))
            self.qf_vae_query_output_shape = _FakeSym(self._vae_query_dec_shape)
            self.qf_vae_decode = _FakeSym(self._vae_decode)
            self.qf_vae_decode_batch = _FakeSym(lambda _v, _p: capi.QF_OK)
            self.qf_vae_unload_vram = _FakeSym(lambda _v, _t, _f: capi.QF_OK)
            self.qf_vae_resident_vram_bytes = _FakeSym(lambda _v, _b: capi.QF_OK)
            self.qf_default_upscale_tile_plan_params = _FakeSym(lambda: capi.QFUpscaleTilePlanParams(struct_size=ctypes.sizeof(capi.QFUpscaleTilePlanParams)))
            self.qf_upscale_plan_tiles = _FakeSym(self._plan_tiles)
            self.qf_default_enhance_vsr_postprocess_params = _FakeSym(lambda: capi.QFEnhanceVsrPostprocessParams(struct_size=ctypes.sizeof(capi.QFEnhanceVsrPostprocessParams)))
            self.qf_enhance_vsr_postprocess = _FakeSym(self._postprocess)

        def _qf_vae_encode(self, vae: Any, params_ptr: Any) -> int:
            st = super()._qf_vae_encode(vae, params_ptr)
            if st != capi.QF_OK:
                return st
            p = params_ptr._obj
            # Strict Engine contract: PSSR Wan 2.1 encode MUST enable APPLY_LATENT_NORM
            assert int(p.flags) & capi.QF_VAE_ENC_FLAG_APPLY_LATENT_NORM, "qf_vae_encode missing APPLY_LATENT_NORM"
            self.enc_streams.append(int(getattr(p, "producer_stream", 0)))
            dims_arr = (ctypes.c_int32 * 5)()
            bytes_c = ctypes.c_uint64(0)
            self._qf_vae_query_encode_output_shape(vae, params_ptr, dims_arr, ctypes.byref(bytes_c))
            n_bytes = int(bytes_c.value or p.latent_out_capacity)
            self.last_lq_lat_ptr = int(p.latent_out)
            elem_sz = 4 if int(p.out_dtype) == capi.QF_DTYPE_FP32 else 2
            n_el = n_bytes // elem_sz
            if (int(p.flags) & capi.QF_VAE_ENC_FLAG_OUTPUT_IS_HOST) != 0:
                if int(p.out_dtype) == capi.QF_DTYPE_FP32:
                    buf = (ctypes.c_float * n_el).from_address(int(p.latent_out))
                    for i in range(n_el):
                        buf[i] = 1.0
                else:
                    raw_t = torch.full((n_el,), 1.0, dtype=torch.bfloat16 if int(p.out_dtype) == capi.QF_DTYPE_BF16 else torch.float16)
                    ctypes.memmove(int(p.latent_out), raw_t.data_ptr(), n_el * 2)
            return capi.QF_OK

        def _qf_xfm_step(self, session: Any, params_ptr: Any) -> int:
            p = params_ptr._obj
            dims = [int(p.dims[i]) for i in range(5)]
            assert dims[1] == 32, f"PSSR step expects 32ch concat [cur_lat, lq_lat], got {dims}"
            if self._qf_requires_device_ptrs:
                self.steps.append(
                    {
                        "kind": "step",
                        "dims": list(dims),
                        "dtype": int(p.dtype),
                        "sigma": float(p.sigma),
                        "step_index": int(p.step_index),
                        "total_steps": int(p.total_steps),
                        "context_dtype": int(p.context_dtype),
                        "producer_stream": int(getattr(p, "producer_stream", 0)),
                    }
                )
                return capi.QF_OK
            dt = torch.float32 if int(p.dtype) == capi.QF_DTYPE_FP32 else (torch.bfloat16 if int(p.dtype) == capi.QF_DTYPE_BF16 else torch.float16)
            elem_sz = 4 if dt == torch.float32 else 2
            n_half = (dims[0] * 16 * dims[2] * dims[3] * dims[4])
            raw_bytes = (ctypes.c_ubyte * (2 * n_half * elem_sz)).from_address(int(p.latent_in))
            snap = torch.frombuffer(bytearray(raw_bytes), dtype=dt).reshape(1, 32, dims[2], dims[3], dims[4]).clone()
            self.step_latents.append((snap[:, :16].float().clone(), snap[:, 16:].float().clone()))
            return super()._qf_xfm_step(session, params_ptr)

        def _vae_create(self, p_ptr: Any, out_ptr: Any) -> int:
            raw_cfg = p_ptr._obj.config_json
            assert raw_cfg, "wan21_causal3d VAE requires config_json with latents_mean/latents_std"
            cfg = json.loads(raw_cfg.decode("utf-8"))
            assert cfg.get("vae_arch") == "wan21_causal3d"
            assert isinstance(cfg.get("latents_mean"), list) and len(cfg["latents_mean"]) == 16
            assert isinstance(cfg.get("latents_std"), list) and len(cfg["latents_std"]) == 16
            self.vae_create_cfgs.append(cfg)
            out_ptr._obj.value = 0x7777
            return capi.QF_OK

        def _vae_query_dec_shape(self, _v: Any, p_ptr: Any, out_dims: Any, _out_bytes: Any) -> int:
            p = p_ptr._obj
            b, _c, t_lat, h_lat, w_lat = [int(p.dims[i]) for i in range(5)]
            od = [b, 3, 1 + (t_lat - 1) * 4, h_lat * 8, w_lat * 8]
            for i, d in enumerate(od):
                out_dims[i] = d
            return capi.QF_OK

        def _vae_decode(self, _v: Any, p_ptr: Any) -> int:
            self.vae_decodes += 1
            p = p_ptr._obj
            assert int(p.flags) & capi.QF_VAE_FLAG_APPLY_LATENT_DENORM, "qf_vae_decode missing APPLY_LATENT_DENORM"
            dims = [int(p.dims[i]) for i in range(5)]
            dt_t = torch.float32 if int(p.out_dtype) == capi.QF_DTYPE_FP32 else (torch.bfloat16 if int(p.out_dtype) == capi.QF_DTYPE_BF16 else torch.float16)
            elem_sz = 4 if dt_t == torch.float32 else 2
            lat_n = int(dims[0] * dims[1] * dims[2] * dims[3] * dims[4])
            if (int(p.flags) & capi.QF_VAE_FLAG_LATENT_IS_HOST) != 0:
                lat_raw = (ctypes.c_ubyte * (lat_n * elem_sz)).from_address(int(p.latent_in))
                lat_mean = float(torch.frombuffer(bytearray(lat_raw), dtype=dt_t).float().mean().item())
            else:
                lat_mean = 0.0
            # Distinct decode sentinels: draft decodes on odd calls per window (0.35), base decode on even calls when fusing (0.75)
            is_base_decode = (len(self.vae_decode_calls) % 2 == 1) and self.expect_base_decode
            dec_val = 0.75 if is_base_decode else 0.35
            self.vae_decode_calls.append(
                {
                    "dims": dims,
                    "latent_dtype": int(p.latent_dtype),
                    "out_dtype": int(p.out_dtype),
                    "flags": int(p.flags),
                    "latent_ptr": int(p.latent_in),
                    "latent_mean": lat_mean,
                    "val": dec_val,
                    "producer_stream": int(getattr(p, "producer_stream", 0)),
                }
            )
            n = int(p.pixels_out_capacity // elem_sz)
            call_idx = len(self.vae_decode_calls) - 1
            if self.win_draft_vals is not None and not is_base_decode and call_idx < len(self.win_draft_vals):
                val_t = self.win_draft_vals[call_idx].reshape(-1).to(dt_t).contiguous()
            else:
                val_t = torch.full((n,), dec_val, dtype=dt_t)
            if (int(p.flags) & capi.QF_VAE_FLAG_OUTPUT_IS_HOST) != 0:
                ctypes.memmove(int(p.pixels_out), val_t.data_ptr(), n * elem_sz)
            return capi.QF_OK

        def _plan_tiles(self, p_ptr: Any) -> int:
            self.tile_plans += 1
            p = p_ptr._obj
            assert int(p.bytes_per_out_px) > 0
            p.out_num_tiles[0] = 1
            p.out_eff_tile_h[0] = int(p.target_full_height)
            p.out_eff_tile_w[0] = int(p.target_full_width)
            return capi.QF_OK

        def _read_post_mean(self, ptr: int, nbytes: int, dt: int, flags: int, host_mask: int) -> float | None:
            if not ptr or (flags & host_mask) == 0:
                return None
            dt_t = torch.float32 if dt == capi.QF_DTYPE_FP32 else (torch.bfloat16 if dt == capi.QF_DTYPE_BF16 else torch.float16)
            raw = (ctypes.c_ubyte * nbytes).from_address(ptr)
            return float(torch.frombuffer(bytearray(raw), dtype=dt_t).float().mean().item())

        def _postprocess(self, p_ptr: Any) -> int:
            p = p_ptr._obj
            op = int(p.op_mode)
            da = [int(p.dims_a[i]) for i in range(5)]
            db = [int(p.dims_b[i]) for i in range(5)]
            fl = int(p.flags)
            raw_opt = p.options_json
            opts_dict = json.loads(raw_opt.decode("utf-8")) if raw_opt else None
            src_a_val = self._read_post_mean(
                int(p.src_a or 0), int(p.src_a_bytes), int(p.dtype), fl, ppssr.QF_VSR_POST_FLAG_INPUT_IS_HOST
            )
            src_b_val = (
                self._read_post_mean(
                    int(p.src_b or 0), int(p.src_b_bytes), int(p.dtype), fl, ppssr.QF_VSR_POST_FLAG_INPUT_IS_HOST
                )
                if int(p.src_b or 0)
                else None
            )

            in_head = None
            in_tail = None
            if op == ppssr.QF_VSR_POST_OP_LANCZOS4_RESIZE:
                # Native postprocess constructs dst bounds strictly from dims_b
                assert int(p.dtype) == capi.QF_DTYPE_FP32, "Lanczos4Resize requires FP32"
                assert any(v > 0 for v in db) and all(v > 0 for v in db), f"Lanczos4Resize dims_b invalid: {db}"
                assert da[:3] == db[:3] and int(p.dst or 0) != int(p.src_a or 0)
                if opts_dict is not None:
                    assert set(opts_dict.keys()) <= {"clamp_unit"}
                if (fl & ppssr.QF_VSR_POST_FLAG_INPUT_IS_HOST) != 0:
                    raw_in = (ctypes.c_ubyte * int(p.src_a_bytes)).from_address(int(p.src_a))
                    in_t = torch.frombuffer(bytearray(raw_in), dtype=torch.float32).reshape(*da)
                    in_head = float(in_t[0, 0, 0].mean().item())
                    in_tail = [float(in_t[0, 0, f].mean().item()) for f in range(da[2])]
                out_fill = 0.11
            elif op == ppssr.QF_VSR_POST_OP_STATIC_LATENT_STABILIZE:
                # P8 operates strictly on 16ch latent [B, 16, T_lat, H_lat, W_lat], non-overlapping dst != src_b
                assert da[1] == 16 and db == da, f"StaticLatentStabilize must operate on 16ch latent, got da={da}, db={db}"
                assert int(p.dst) != int(p.src_b) and int(p.dst) != int(p.src_a)
                assert isinstance(opts_dict, dict) and "strength" in opts_dict
                assert set(opts_dict.keys()) <= {"strength", "thresh_lo", "thresh_hi", "radius", "keep_first"}
                out_fill = 0.62
            elif op == ppssr.QF_VSR_POST_OP_TEMPORAL_BLEND_AFFINE:
                assert int(p.dtype) == capi.QF_DTYPE_FP32, "TemporalBlendAffine requires FP32"
                assert da[1] == 3 and db == da and int(p.src_b or 0) != 0
                assert int(p.dst) != int(p.src_a) and int(p.dst) != int(p.src_b)
                if opts_dict is not None:
                    assert set(opts_dict.keys()) <= {"skip_leading", "color_match", "max_gain_dev", "max_bias_dev", "quantize_u8"}
                assert src_a_val is None or abs(src_a_val - 0.11) > 1e-2, "TemporalBlendAffine must not eat LQ"
                assert src_b_val is None or abs(src_b_val - 0.11) > 1e-2, "TemporalBlendAffine must not eat LQ"
                out_fill = 0.5 * (src_a_val + src_b_val) if (src_a_val is not None and src_b_val is not None) else 0.42
            elif op == ppssr.QF_VSR_POST_OP_YUV_FFT_DETAIL_FUSE:
                assert int(p.dtype) == capi.QF_DTYPE_FP32, "YuvFftDetailFuse requires FP32"
                assert da[1] == 3 and db == da and int(p.src_b or 0) != 0
                assert int(p.dst) != int(p.src_a) and int(p.dst) != int(p.src_b)
                assert isinstance(opts_dict, dict)
                assert set(opts_dict.keys()) <= {
                    "alpha",
                    "cutoff",
                    "order",
                    "border",
                    "eps",
                    "fast_mode",
                    "chunk_frames",
                    "quantize_u8",
                }
                assert "alpha" in opts_dict and "detail_restore" not in opts_dict
                assert src_a_val is None or abs(src_a_val - 0.75) < 1e-2, f"YUV_FFT src_a must be Base SR, got {src_a_val}"
                assert src_b_val is None or abs(src_b_val - 0.35) < 1e-2, f"YUV_FFT src_b must be Draft SR, got {src_b_val}"
                out_fill = 0.85
            else:
                out_fill = 0.42

            self.post_ops.append(op)
            self.post_opts.append(opts_dict)
            self.post_records.append(
                {
                    "op": op,
                    "dtype": int(p.dtype),
                    "flags": fl,
                    "dims_a": da,
                    "dims_b": db,
                    "src_a": int(p.src_a or 0),
                    "src_b": int(p.src_b or 0),
                    "dst": int(p.dst or 0),
                    "src_a_val": src_a_val,
                    "src_b_val": src_b_val,
                    "in_head": in_head,
                    "in_tail": in_tail,
                    "opts": opts_dict,
                    "producer_stream": int(getattr(p, "producer_stream", 0)),
                }
            )
            dt_t = torch.float32 if int(p.dtype) == capi.QF_DTYPE_FP32 else (torch.bfloat16 if int(p.dtype) == capi.QF_DTYPE_BF16 else torch.float16)
            elem_sz = 4 if dt_t == torch.float32 else 2
            n = int(p.dst_capacity // elem_sz)
            val_t = torch.full((n,), out_fill, dtype=dt_t)
            if (fl & ppssr.QF_VSR_POST_FLAG_OUTPUT_IS_HOST) != 0:
                ctypes.memmove(int(p.dst), val_t.data_ptr(), n * elem_sz)
            return capi.QF_OK

    mock_lib = _MockPssrLib()
    pipe_missing_vae = ppssr.load_pssr_pipeline(base, empty_context_path=ctx_good, _lib=mock_lib)
    with pytest.raises(RuntimeError, match="vae_path"):
        pipe_missing_vae(torch.rand((5, 64, 96, 3)))
    pipe_missing_vae.close()

    pipe_native = ppssr.load_pssr_pipeline(
        base,
        draft_model_path=draft,
        vae_path=vae_file,
        empty_context_path=ctx_good,
        license_path=lic_file,
        _lib=mock_lib,
    )
    try:
        mock_lib.expect_base_decode = True
        assert pipe_native.transformer.build_create_config()["license_path"] == str(lic_file)
        rgba = torch.rand((5, 64, 96, 4), dtype=torch.float32)
        rgba[..., 3] = 0.73
        aud = {"waveform": torch.ones((1, 2, 160)), "sample_rate": 32000}
        res = pipe_native(rgba, mode="quality", scale=1.5, detail_restore=0.4, static_stabilize=0.3, audio=aud)
        assert tuple(res.frames.shape) == (5, 96, 144, 4)
        assert res.frames.dtype == torch.float32
        # Draft (0.35 in bf16) blended with Base+Draft YUV FFT (0.85) at detail_restore=0.4 -> ~0.55
        assert torch.allclose(res.frames[..., :3], torch.full((5, 96, 144, 3), 0.55), atol=1e-3)
        assert torch.allclose(res.frames[..., 3], torch.full((5, 96, 144), 0.73), atol=1e-4)
        assert torch.equal(res.audio["waveform"], aud["waveform"])
        assert mock_lib.tile_plans == 1
        assert len(mock_lib.vae_encode_calls) == 1
        assert mock_lib.vae_encode_calls[0]["pixels_dtype"] == capi.QF_DTYPE_BF16
        assert mock_lib.vae_encode_calls[0]["out_dtype"] == capi.QF_DTYPE_BF16
        assert mock_lib.vae_encode_calls[0]["flags"] & capi.QF_VAE_ENC_FLAG_APPLY_LATENT_NORM
        assert mock_lib.vae_decodes == 2  # Draft + Base for detail_restore > 0
        assert mock_lib.vae_decode_calls[0]["latent_dtype"] == capi.QF_DTYPE_BF16
        assert mock_lib.vae_decode_calls[0]["out_dtype"] == capi.QF_DTYPE_BF16
        assert mock_lib.vae_decode_calls[0]["flags"] & capi.QF_VAE_FLAG_APPLY_LATENT_DENORM
        assert len(mock_lib.steps) == 4
        assert all(s["dtype"] == capi.QF_DTYPE_BF16 and s["context_dtype"] == capi.QF_DTYPE_BF16 for s in mock_lib.steps)
        assert [s["sigma"] for s in mock_lib.steps] == pytest.approx([0.699, 0.599, 0.499, 0.399], abs=1e-5)

        # Verify FlowScheduler 1000-entry LUT Euler step + Base x0 preservation
        cur_s0, lq_s0 = mock_lib.step_latents[0]
        cur_s1, lq_s1 = mock_lib.step_latents[1]
        assert torch.allclose(cur_s0, torch.ones_like(cur_s0))
        assert torch.allclose(lq_s0, torch.ones_like(lq_s0))
        assert torch.allclose(lq_s1, torch.ones_like(lq_s1))
        lut_sigmas = res.spec["flow_sigmas"]
        assert lut_sigmas == pytest.approx([0.699824, 0.600312, 0.500600, 0.400815], abs=1e-6)
        dt0 = float(lut_sigmas[0]) - float(lut_sigmas[1])
        assert torch.allclose(cur_s1, torch.full_like(cur_s1, 1.0 - float(mock_lib.echo_scale) * dt0), atol=5e-3)

        # Single-window: NO TemporalBlendAffine against blurred LQ! Both cur_lat & base_x0 stabilized; FFT uses alpha=1.0
        assert mock_lib.post_ops == [
            ppssr.QF_VSR_POST_OP_LANCZOS4_RESIZE,
            ppssr.QF_VSR_POST_OP_STATIC_LATENT_STABILIZE,
            ppssr.QF_VSR_POST_OP_STATIC_LATENT_STABILIZE,
            ppssr.QF_VSR_POST_OP_YUV_FFT_DETAIL_FUSE,
        ]
        assert mock_lib.post_records[0]["dtype"] == capi.QF_DTYPE_FP32
        assert mock_lib.post_records[0]["dims_b"] == [1, 3, 5, 96, 144]
        assert mock_lib.post_records[0]["opts"] == {"clamp_unit": True}
        assert mock_lib.post_records[1]["dtype"] == capi.QF_DTYPE_BF16
        assert mock_lib.post_records[1]["dims_a"] == [1, 16, 2, 12, 18]
        assert mock_lib.post_records[1]["dims_b"] == [1, 16, 2, 12, 18]
        assert mock_lib.post_records[1]["src_b"] == mock_lib.last_lq_lat_ptr
        assert mock_lib.post_records[1]["opts"] == {
            "strength": pytest.approx(0.3),
            "thresh_lo": pytest.approx(0.04),
            "thresh_hi": pytest.approx(0.14),
            "radius": 2,
            "keep_first": True,
        }
        assert mock_lib.post_records[3]["dtype"] == capi.QF_DTYPE_FP32
        assert mock_lib.post_records[3]["src_a_val"] == pytest.approx(0.75, abs=1e-2)
        assert mock_lib.post_records[3]["src_b_val"] == pytest.approx(0.35, abs=1e-2)
        assert mock_lib.vae_create_cfgs[-1]["vae_arch"] == "wan21_causal3d"
        assert mock_lib.vae_create_cfgs[-1]["latents_mean"] == list(mpssr.PSSR_SPEC["vae_latents_mean"])
        assert mock_lib.vae_create_cfgs[-1]["latents_std"] == list(mpssr.PSSR_SPEC["vae_latents_std"])
        fft_idx = mock_lib.post_ops.index(ppssr.QF_VSR_POST_OP_YUV_FFT_DETAIL_FUSE)
        assert mock_lib.post_opts[fft_idx] == {"alpha": pytest.approx(1.0)}

        # Zero extra base_x0 VAE decode & zero FFT calls when detail_restore == 0.0
        mock_lib.expect_base_decode = False
        mock_lib.post_records.clear()
        mock_lib.post_ops.clear()
        mock_lib.post_opts.clear()
        mock_lib.vae_decodes = 0
        mock_lib.vae_decode_calls.clear()
        res_nodet = pipe_native(rgba, mode="quality", scale=1.5, detail_restore=0.0, static_stabilize=0.3)
        assert mock_lib.vae_decodes == 1
        assert ppssr.QF_VSR_POST_OP_YUV_FFT_DETAIL_FUSE not in mock_lib.post_ops
        assert ppssr.QF_VSR_POST_OP_TEMPORAL_BLEND_AFFINE not in mock_lib.post_ops
        assert torch.allclose(res_nodet.frames[..., :3], torch.full((5, 96, 144, 3), 0.35), atol=1e-3)

        # SM75 (SM < 80) resolves compute_dtype to FP16 across VAE/DiT/P8 while Lanczos/FFT & output stay FP32
        mock_lib.expect_base_decode = True
        mock_lib.post_records.clear()
        mock_lib.post_ops.clear()
        mock_lib.post_opts.clear()
        mock_lib.vae_encode_calls.clear()
        mock_lib.vae_decode_calls.clear()
        mock_lib.steps.clear()
        res_sm75 = pipe_native(
            rgba,
            mode="quality",
            scale=1.5,
            detail_restore=0.4,
            static_stabilize=0.3,
            _sm_probe=lambda _i: 75,
        )
        assert res_sm75.frames.dtype == torch.float32
        assert mock_lib.post_records[0]["dtype"] == capi.QF_DTYPE_FP32
        assert mock_lib.vae_encode_calls[-1]["pixels_dtype"] == capi.QF_DTYPE_FP16
        assert mock_lib.vae_encode_calls[-1]["out_dtype"] == capi.QF_DTYPE_FP16
        assert all(s["dtype"] == capi.QF_DTYPE_FP16 and s["context_dtype"] == capi.QF_DTYPE_FP16 for s in mock_lib.steps)
        assert mock_lib.post_records[1]["dtype"] == capi.QF_DTYPE_FP16
        assert mock_lib.vae_decode_calls[-1]["latent_dtype"] == capi.QF_DTYPE_FP16
        assert mock_lib.vae_decode_calls[-1]["out_dtype"] == capi.QF_DTYPE_FP16
        assert mock_lib.post_records[3]["dtype"] == capi.QF_DTYPE_FP32

        # Multi-window (21, 17, 8) -> [0..17) & [4..21): overlap TemporalBlendAffine uses prev_sr + cur_sr & skip_leading=1
        mock_lib.post_records.clear()
        mock_lib.post_ops.clear()
        mock_lib.post_opts.clear()
        mock_lib.vae_encode_calls.clear()
        mock_lib.vae_decode_calls.clear()
        mock_lib.vae_decodes = 0
        mock_lib.steps.clear()
        vid_21 = torch.rand((21, 64, 96, 3), dtype=torch.float32)
        res_21 = pipe_native(
            vid_21,
            mode="quality",
            scale=1.5,
            window_frames=17,
            window_overlap=8,
            detail_restore=0.4,
            static_stabilize=0.3,
        )
        assert tuple(res_21.frames.shape) == (21, 96, 144, 3)
        assert mock_lib.vae_decodes == 4  # 2 windows * (Draft + Base)
        assert len(mock_lib.steps) == 8
        assert all(enc["dims"] == [1, 3, 17, 96, 144] for enc in mock_lib.vae_encode_calls)
        tba_recs = [r for r in mock_lib.post_records if r["op"] == ppssr.QF_VSR_POST_OP_TEMPORAL_BLEND_AFFINE]
        assert len(tba_recs) == 2
        assert all(r["dims_a"] == [1, 3, 13, 96, 144] for r in tba_recs)
        assert all(r["opts"] == {"skip_leading": 1, "color_match": True} for r in tba_recs)
        assert tba_recs[0]["src_a_val"] == pytest.approx(0.35, abs=1e-2)
        assert tba_recs[0]["src_b_val"] == pytest.approx(0.35, abs=1e-2)
        assert tba_recs[1]["src_a_val"] == pytest.approx(0.75, abs=1e-2)
        assert tba_recs[1]["src_b_val"] == pytest.approx(0.75, abs=1e-2)

        # Temporal color affine continuation: clampColorAffine bounds & zero jump past overlap
        pat_ref = torch.linspace(0.2, 0.7, 1 * 3 * 17 * 96 * 144, dtype=torch.float32).reshape(1, 3, 17, 96, 144)
        # Window 1 matches Window 0 after inverse gain=1.05, bias=0.04 (within max_gain_dev=0.08, max_bias_dev=0.08)
        win1_shifted = torch.cat([pat_ref[:, :, 4:], (pat_ref[:, :, -4:] - 0.04) / 1.05], dim=2)
        win1_shifted[:, :, :13] = (pat_ref[:, :, 4:17] - 0.04) / 1.05
        g_fit, b_fit = ppssr._solve_temporal_color_affine(pat_ref[:, :, 4:17], win1_shifted[:, :, :13], skip_leading=1)
        assert torch.allclose(g_fit, torch.full_like(g_fit, 1.05), atol=5e-3)
        assert torch.allclose(b_fit, torch.full_like(b_fit, 0.04), atol=5e-3)
        # Clamp guard against extreme scale/offset
        g_clamped, b_clamped = ppssr._solve_temporal_color_affine(pat_ref * 2.0 + 0.5, pat_ref, skip_leading=0)
        assert float(g_clamped.max().item()) <= 1.08 + 1e-6 and float(g_clamped.min().item()) >= 0.92 - 1e-6
        assert float(b_clamped.max().item()) <= 0.08 + 1e-6 and float(b_clamped.min().item()) >= -0.08 - 1e-6

        mock_lib.expect_base_decode = False
        mock_lib.vae_decode_calls.clear()
        mock_lib.post_records.clear()
        mock_lib.win_draft_vals = [pat_ref, win1_shifted]
        try:
            res_aff = pipe_native(
                vid_21,
                mode="quality",
                scale=1.5,
                window_frames=17,
                window_overlap=8,
                detail_restore=0.0,
                static_stabilize=0.0,
            )
            # Tail frames [17:21] received exact (gc, bc) continuation matching pat_ref[:, :, -4:] (zero color jump!)
            tail_expected = pat_ref[0, :, -4:].permute(1, 2, 3, 0)
            assert torch.allclose(res_aff.frames[17:21], tail_expected, atol=5e-3)
        finally:
            mock_lib.win_draft_vals = None

        # Non-(4k+1) window padding (6 -> 9 via last-frame repeat) & post-decode crop back to 6
        mock_lib.expect_base_decode = False
        mock_lib.post_records.clear()
        mock_lib.vae_encode_calls.clear()
        vid_6 = torch.full((6, 64, 96, 3), 0.22, dtype=torch.float32)
        vid_6[5].fill_(0.88)
        res_6 = pipe_native(vid_6, mode="fast", scale=1.5, detail_restore=0.0, static_stabilize=0.0)
        assert tuple(res_6.frames.shape) == (6, 96, 144, 3)
        lanczos_6 = mock_lib.post_records[0]
        assert lanczos_6["dims_a"] == [1, 3, 9, 64, 96]
        assert lanczos_6["in_tail"][:5] == pytest.approx([0.22] * 5, abs=1e-4)
        assert lanczos_6["in_tail"][5:] == pytest.approx([0.88] * 4, abs=1e-4)
        assert mock_lib.vae_encode_calls[0]["dims"] == [1, 3, 9, 96, 144]

        # CPU-safe check: CUDA default stream (cuda_stream == 0) MUST map to legacy sentinel 1; CPU -> 0
        from types import SimpleNamespace

        assert ppssr._cuda_stream_ptr(torch.zeros((1, 3, 2, 8, 8), dtype=torch.float32)) == 0
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(torch.cuda, "current_stream", lambda _d=None: SimpleNamespace(cuda_stream=0))
            fake_cuda_t = SimpleNamespace(is_cuda=True, device=torch.device("cuda:0"))
            assert ppssr._cuda_stream_ptr(fake_cuda_t) == 1
            mp.setattr(torch.cuda, "current_stream", lambda _d=None: SimpleNamespace(cuda_stream=0xBEEF))
            assert ppssr._cuda_stream_ptr(fake_cuda_t) == 0xBEEF

        # When CUDA is available, StaticLatentStabilize keeps both cur_lat & lq_lat on device & sets producer_stream
        if torch.cuda.is_available():
            mock_lib.post_records.clear()
            mock_lib.vae_decode_calls.clear()
            mock_lib.enc_streams.clear()
            mock_lib._qf_requires_device_ptrs = True
            cuda_s = torch.cuda.Stream()
            try:
                with torch.cuda.stream(cuda_s):
                    vid_cuda = torch.rand((5, 64, 96, 3), dtype=torch.float32, device="cuda:0")
                    res_cuda = pipe_native(vid_cuda, mode="fast", scale=1.5, detail_restore=0.0, static_stabilize=0.3)
                assert tuple(res_cuda.frames.shape) == (5, 96, 144, 3)
                stab_cuda = next(r for r in mock_lib.post_records if r["op"] == ppssr.QF_VSR_POST_OP_STATIC_LATENT_STABILIZE)
                lanc_cuda = next(r for r in mock_lib.post_records if r["op"] == ppssr.QF_VSR_POST_OP_LANCZOS4_RESIZE)
                assert stab_cuda["flags"] == 0
                assert stab_cuda["src_a"] != stab_cuda["dst"] and stab_cuda["src_b"] != stab_cuda["dst"]
                assert stab_cuda["src_b"] != 0
                assert lanc_cuda["producer_stream"] == int(cuda_s.cuda_stream) != 0
                assert stab_cuda["producer_stream"] == int(cuda_s.cuda_stream) != 0
                assert mock_lib.enc_streams[-1] == int(cuda_s.cuda_stream) != 0
                assert mock_lib.sessions[-1]["producer_stream"] == int(cuda_s.cuda_stream) != 0
                assert mock_lib.steps[-1]["producer_stream"] == int(cuda_s.cuda_stream) != 0
                assert mock_lib.vae_decode_calls[-1]["producer_stream"] == int(cuda_s.cuda_stream) != 0

                # Real CUDA default stream (cuda_stream == 0) MUST map to legacy sentinel 1 across PSSR pipeline & model
                mock_lib.post_records.clear()
                mock_lib.vae_decode_calls.clear()
                mock_lib.enc_streams.clear()
                with torch.cuda.stream(torch.cuda.default_stream()):
                    vid_def = torch.rand((5, 64, 96, 3), dtype=torch.float32, device="cuda:0")
                    _ = pipe_native(vid_def, mode="fast", scale=1.5, detail_restore=0.0, static_stabilize=0.3)
                stab_def = next(r for r in mock_lib.post_records if r["op"] == ppssr.QF_VSR_POST_OP_STATIC_LATENT_STABILIZE)
                lanc_def = next(r for r in mock_lib.post_records if r["op"] == ppssr.QF_VSR_POST_OP_LANCZOS4_RESIZE)
                assert lanc_def["producer_stream"] == 1
                assert stab_def["producer_stream"] == 1
                assert mock_lib.enc_streams[-1] == 1
                assert mock_lib.sessions[-1]["producer_stream"] == 1
                assert mock_lib.steps[-1]["producer_stream"] == 1
                assert mock_lib.vae_decode_calls[-1]["producer_stream"] == 1
            finally:
                mock_lib._qf_requires_device_ptrs = False

        # qf_last_error() propagation on C-API failures (postprocess & step)
        mock_lib.expect_base_decode = True
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(mock_lib, "qf_last_error", lambda: b"VSR_PP_DT_ERR: mocked postprocess failure")
            mp.setattr(mock_lib, "qf_enhance_vsr_postprocess", lambda _p: capi.QF_ERR_INVALID_ARG)
            with pytest.raises(RuntimeError, match="VSR_PP_DT_ERR"):
                pipe_native(rgba, mode="quality", scale=1.5, detail_restore=0.4, static_stabilize=0.3)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(mock_lib, "qf_last_error", lambda: b"PSSR_DTI_MIS: mocked step dtype mismatch")
            mp.setattr(mock_lib, "qf_xfm_step", lambda _s, _p: capi.QF_ERR_INVALID_ARG)
            with pytest.raises(RuntimeError, match="PSSR_DTI_MIS"):
                pipe_native(rgba, mode="quality", scale=1.5, detail_restore=0.4, static_stabilize=0.3)

        # Negative guard: direct _postprocess call violating C++ dims_b=0 or pixel-domain P8 MUST be caught
        bad_lanczos = capi.QFEnhanceVsrPostprocessParams(
            struct_size=ctypes.sizeof(capi.QFEnhanceVsrPostprocessParams),
            op_mode=ppssr.QF_VSR_POST_OP_LANCZOS4_RESIZE,
            dtype=capi.QF_DTYPE_FP32,
        )
        bad_lanczos.dims_a = (ctypes.c_int32 * 5)(1, 3, 2, 16, 16)
        with pytest.raises(AssertionError, match="dims_b"):
            mock_lib._postprocess(ctypes.byref(bad_lanczos))
        bad_p8_pix = capi.QFEnhanceVsrPostprocessParams(
            struct_size=ctypes.sizeof(capi.QFEnhanceVsrPostprocessParams),
            op_mode=ppssr.QF_VSR_POST_OP_STATIC_LATENT_STABILIZE,
            dtype=capi.QF_DTYPE_FP32,
        )
        bad_p8_pix.dims_a = (ctypes.c_int32 * 5)(1, 3, 2, 16, 16)
        bad_p8_pix.dims_b = (ctypes.c_int32 * 5)(1, 3, 2, 16, 16)
        with pytest.raises(AssertionError, match="16ch latent"):
            mock_lib._postprocess(ctypes.byref(bad_p8_pix))
    finally:
        pipe_native.close()

    # 3. Auto-discovery via loader.load_lib() when _lib and _runner are omitted
    from quantfunc.native import loader

    with pytest.MonkeyPatch.context() as mp:
        load_hits: list[int] = []
        mp.setattr(loader, "load_lib", lambda **_kw: (load_hits.append(1), mock_lib)[1])
        xfm_auto = mpssr.QuantFuncPSSRTransformer3DModel.from_single_file(base, empty_context_path=ctx_good)
        try:
            assert xfm_auto._lib is mock_lib and xfm_auto._handle is not None
        finally:
            xfm_auto.close()
        pipe_auto = ppssr.load_pssr_pipeline(base, vae_path=vae_file, empty_context_path=ctx_good)
        try:
            assert pipe_auto._lib is mock_lib and pipe_auto.transformer._lib is mock_lib
            assert len(load_hits) >= 2
            res_auto = pipe_auto(torch.rand((5, 64, 96, 3)), mode="fast", scale=1.5)
            assert tuple(res_auto.frames.shape) == (5, 96, 144, 3)
        finally:
            pipe_auto.close()


def test_pssr_parallel_wire_dict_and_vae_forward(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """S02 (P/N/M): PSSR DiT/VAE wire dict via to_wire_dict + license_path forward & reject 4 strategies."""
    from conftest import FakeQFLib, _FakeSym

    from quantfunc.core.config import ENGINE_PARALLEL_WIRE_KEYS, normalize_parallel_config
    from quantfunc.native import capi

    base = _write_safetensors(
        tmp_path / "pssr_base_30l.safetensors",
        {"patch_embedding.weight": ("BF16", [1536, 32, 1, 2, 2])},
    )
    ctx_file = tmp_path / "empty_prompt_context.safetensors"
    ctx_hdr = json.dumps(
        {"context": {"dtype": "F32", "shape": [1, 4, 4096], "data_offsets": [0, 4 * 4096 * 4]}}
    ).encode("utf-8")
    ctx_file.write_bytes(len(ctx_hdr).to_bytes(8, "little") + ctx_hdr + b"\x00" * (4 * 4096 * 4))
    ctx_good = str(ctx_file)
    vae_file = tmp_path / "pssr_wan21_vae.safetensors"
    vae_file.write_bytes(b"vae")
    lic_file = tmp_path / "pssr.lic"
    lic_file.write_text("lic", encoding="utf-8")

    class _PssrWireStubLib(FakeQFLib):
        def __init__(self) -> None:
            super().__init__(engine_version=(0, 0, 28))
            self.qf_default_vae_create_params = _FakeSym(
                lambda: capi.QFVaeCreateParams(struct_size=ctypes.sizeof(capi.QFVaeCreateParams))
            )
            self.qf_vae_estimate_vram = _FakeSym(lambda _p, _e: capi.QF_OK)
            self.qf_vae_create = _FakeSym(lambda _p, _o: capi.QF_OK)
            self.qf_vae_destroy = _FakeSym(lambda _v: capi.QF_OK)
            self.qf_default_vae_decode_params = _FakeSym(
                lambda: capi.QFVaeDecodeParams(struct_size=ctypes.sizeof(capi.QFVaeDecodeParams))
            )
            self.qf_default_vae_decode_batch_params = _FakeSym(
                lambda: capi.QFVaeDecodeBatchParams(struct_size=ctypes.sizeof(capi.QFVaeDecodeBatchParams))
            )
            self.qf_vae_query_output_shape = _FakeSym(lambda *_a: capi.QF_OK)
            self.qf_vae_decode = _FakeSym(lambda *_a: capi.QF_OK)
            self.qf_vae_decode_batch = _FakeSym(lambda *_a: capi.QF_OK)
            self.qf_vae_unload_vram = _FakeSym(lambda *_a: capi.QF_OK)
            self.qf_vae_resident_vram_bytes = _FakeSym(lambda *_a: capi.QF_OK)
            self.qf_default_upscale_tile_plan_params = _FakeSym(
                lambda: capi.QFUpscaleTilePlanParams(struct_size=ctypes.sizeof(capi.QFUpscaleTilePlanParams))
            )
            self.qf_upscale_plan_tiles = _FakeSym(self._plan_tiles)
            self.qf_default_enhance_vsr_postprocess_params = _FakeSym(
                lambda: capi.QFEnhanceVsrPostprocessParams(struct_size=ctypes.sizeof(capi.QFEnhanceVsrPostprocessParams))
            )
            self.qf_enhance_vsr_postprocess = _FakeSym(lambda _p: capi.QF_OK)

        @staticmethod
        def _plan_tiles(plan_ptr: Any) -> int:
            plan_ptr._obj.out_num_tiles.contents.value = 1
            return capi.QF_OK

    # S02-P: auto strategy -> transformer & vae wire dicts + license_path forwarded to NativeVaeHandle.create
    par_in = {"devices": [0, 1], "strategy": "auto", "vae_strategy": "vae_spatial_tile"}
    par_obj = normalize_parallel_config(par_in)
    assert par_obj is not None
    pipe = ppssr.load_pssr_pipeline(
        base,
        vae_path=vae_file,
        empty_context_path=ctx_good,
        parallel=par_in,
        license_path=lic_file,
        _lib=_PssrWireStubLib(),
        _sm_probe=lambda _i: 89,
    )
    try:
        dit_cfg = pipe.transformer.build_create_config()
        assert dit_cfg["parallel"] == par_obj.to_wire_dict(role="transformer")
        assert set(dit_cfg["parallel"].keys()) <= set(ENGINE_PARALLEL_WIRE_KEYS)
        assert dit_cfg["license_path"] == str(lic_file)

        captured_vae: list[dict[str, Any]] = []

        class _StopAfterVaeCreate(RuntimeError):
            pass

        def _cap_vae_create(_lib: Any, *, weights_path: Any, device_id: int, config_json: Any) -> Any:
            captured_vae.append({"weights_path": str(weights_path), "device_id": device_id, "cfg": dict(config_json)})
            raise _StopAfterVaeCreate("captured")

        with monkeypatch.context() as mp:
            mp.setattr(ppssr._handle.NativeVaeHandle, "create", staticmethod(_cap_vae_create))
            mp.setattr(ppssr._loader, "resolve_native_compute_dtype", lambda *_a, **_kw: torch.bfloat16)
            mp.setattr(ppssr, "sync_native_auth_config", lambda *_a, **_kw: None)
            with pytest.raises(_StopAfterVaeCreate):
                pipe(torch.rand((5, 64, 96, 3)), mode="fast", scale=1.5)
        assert len(captured_vae) == 1
        assert captured_vae[0]["cfg"]["parallel"] == par_obj.to_wire_dict(role="vae")
        assert set(captured_vae[0]["cfg"]["parallel"].keys()) <= set(ENGINE_PARALLEL_WIRE_KEYS)
        assert captured_vae[0]["cfg"]["license_path"] == str(lic_file)
    finally:
        pipe.close()

    # S02-N: reject cfg_parallel, hybrid_cfg_sp, ulysses_sp, stage_split, pipeline_split
    for bad_strat in ("cfg_parallel", "hybrid_cfg_sp", "ulysses_sp", "stage_split", "pipeline_split"):
        with pytest.raises(ValueError, match="strategy|Unsupported"):
            mpssr.QuantFuncPSSRTransformer3DModel.from_single_file(
                base,
                empty_context_path=ctx_good,
                parallel={"devices": [0, 1], "strategy": bad_strat},
                _sm_probe=lambda _i: 89,
            )

    # S02-M: mutating both FORBIDDEN and VALID strategy sets breaks the guard without touching _REGISTRY!
    assert "stage_split" not in mpssr.VALID_PSSR_PARALLEL_STRATEGIES
    assert "ulysses_sp" not in mpssr.VALID_PSSR_PARALLEL_STRATEGIES
    assert "stage_split" in mpssr.FORBIDDEN_PSSR_PARALLEL_STRATEGIES
    with monkeypatch.context() as mp:
        mp.setattr(
            mpssr,
            "FORBIDDEN_PSSR_PARALLEL_STRATEGIES",
            mpssr.FORBIDDEN_PSSR_PARALLEL_STRATEGIES - {"stage_split"},
        )
        mp.setattr(
            mpssr,
            "VALID_PSSR_PARALLEL_STRATEGIES",
            (*mpssr.VALID_PSSR_PARALLEL_STRATEGIES, "stage_split"),
        )
        mut_res = mpssr.normalize_pssr_parallel_payload(
            {"devices": [0, 1], "strategy": "stage_split"},
            sm_probe=lambda _i: 89,
        )
        assert mut_res is not None and mut_res["strategy"] == "stage_split"
    with pytest.raises(ValueError, match="strategy|Unsupported"):
        mpssr.normalize_pssr_parallel_payload(
            {"devices": [0, 1], "strategy": "stage_split"},
            sm_probe=lambda _i: 89,
        )

