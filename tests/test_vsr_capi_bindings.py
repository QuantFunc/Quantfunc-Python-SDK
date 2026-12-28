"""Pure-CPU unit tests for VSR ABI v17 C-API bindings (#75..#82), presets, and L2 layering."""

from __future__ import annotations

import ast
import ctypes
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from quantfunc.models import vsr as mvsr
from quantfunc.native import capi


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int]]]) -> None:
    header: dict[str, Any] = {}
    offset = 0
    for name, (dtype, shape) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + 4]}
        offset += 4
    raw_hdr = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(len(raw_hdr).to_bytes(8, "little"))
        f.write(raw_hdr)
        f.write(b"\x00" * offset)


def test_abi17_vsr_struct_layouts_and_flags() -> None:
    # Field names, nesting, and sizes for structs #75..#82
    assert mvsr.QFUpscaleTileRect._fields_[0][0] == "in_x0"
    assert mvsr.QFUpscaleTileRect._fields_[-1][0] == "tile_index"
    assert ctypes.sizeof(mvsr.QFUpscaleTileRect) == 15 * ctypes.sizeof(ctypes.c_int32)

    assert mvsr.QFStepVsrParams.struct_size.offset == 0
    assert mvsr.QFStepVsrParams.base.offset >= ctypes.sizeof(ctypes.c_size_t)
    assert mvsr.QFVaeDecodeCondParams.struct_size.offset == 0
    assert mvsr.QFVaeDecodeCondParams.base.offset >= ctypes.sizeof(ctypes.c_size_t)
    assert ctypes.sizeof(mvsr.QFVsrColorFixParams) > ctypes.sizeof(ctypes.c_size_t)
    assert ctypes.sizeof(mvsr.QFUpscaleTilePlanParams) > ctypes.sizeof(ctypes.c_size_t)

    # Capability & flag bits
    assert mvsr.K_ATTN_CAP_WINDOW_2D3D == (1 << 13)
    assert mvsr.K_ATTN_CAP_FP16_COMPACT_SPARSE == (1 << 18)
    assert mvsr.QF_VSR_STEP_FLAG_FINAL_STREAM_CHUNK == (1 << 3)
    assert mvsr.QF_VSR_STEP_FLAGS_KNOWN_MASK == 0x0F
    assert mvsr.QF_VAE_COND_FLAGS_KNOWN_MASK == 0x07
    assert mvsr.QF_VSR_COLOR_FLAGS_KNOWN_MASK == 0x0F
    assert mvsr.QF_UPSCALE_TILE_FLAGS_KNOWN_MASK == 0x01

    # Color mode enum mapping + negative mutation
    assert [mvsr.color_mode_to_enum(m) for m in ("none", "wavelet", "lab", "oklab", "adain")] == [0, 1, 2, 3, 4]
    with pytest.raises(ValueError):
        mvsr.color_mode_to_enum("invalid_color")
    with pytest.raises(ValueError):
        mvsr.color_mode_to_enum(2)  # type: ignore[arg-type]


def test_abi17_allowlists_and_forbidden_key_guards() -> None:
    assert len(mvsr.VSR_CREATE_CONFIG_ALLOWLIST) == 23
    assert len(mvsr.VSR_SESSION_OPTIONS_ALLOWLIST) == 48

    ok_create = mvsr.validate_vsr_create_config(
        {
            "model_arch": "flashvsr",
            "attention_backend": "int8",
            "offload_mode": "auto",
            "vram_budget_mb": 4096,
            "aux_weights_path": "lq.safetensors",
            "prompt_weights_path": "prompt.safetensors",
            "upscale_factor": 4,
            "lq_proj_mode": "buffer",
            "parallel": {"devices": [0, 1], "strategy": "auto"},
        }
    )
    assert ok_create["lq_proj_mode"] == "buffer"

    for bad_key in ("cpu_offload", "sequential_offload", "vae_tiling", "block_cache", "unknown_knob"):
        with pytest.raises(ValueError):
            mvsr.validate_vsr_create_config({bad_key: True})

    ok_sess = mvsr.validate_vsr_session_options(
        {"vsr_lcsa": {"topk_ratio": 2.0, "kv_ratio": 3.0, "local_range": 9}, "vsr_tile_index": 0}
    )
    assert ok_sess["vsr_tile_index"] == 0

    with pytest.raises(ValueError):
        mvsr.validate_vsr_session_options({"vsr_lcsa": {"bad_subkey": 1}})
    with pytest.raises(ValueError):
        mvsr.validate_vsr_session_options({"unknown_session_opt": 1})


def test_presets_l2_layering_and_header_crosschecks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from quantfunc.native import loader

    monkeypatch.setattr(loader, "load_lib", lambda **_kw: (_ for _ in ()).throw(FileNotFoundError("no engine in test")))
    for arch in ("seedvr2", "relayvsr", "flashvsr"):
        meta, raw, vcfg = mvsr.load_vsr_preset(arch)
        assert meta.arch == arch
        assert meta.min_engine_version == "0.0.28"
        assert "allowed_geometries" in raw and len(raw["allowed_geometries"]) >= 1
        assert isinstance(vcfg, dict) and len(vcfg) >= 10

    # Ensure L2 models/vsr.py obeys 5-layer DAG (no L3/L4 imports)
    tree = ast.parse(Path(mvsr.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not any(alias.name.startswith(f"quantfunc.{hi}") for hi in ("accelerate", "sampling", "enhance", "pipelines", "cli"))
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not any(node.module.startswith(f"quantfunc.{hi}") for hi in ("accelerate", "sampling", "enhance", "pipelines", "cli"))

    # RelayVSR conv1_in_channels cross-check (192 vs 768)
    x4_dit = tmp_path / "relayvsr_x4.safetensors"
    vae = tmp_path / "relayvsr_flash_vae.safetensors"
    _write_safetensors(
        x4_dit,
        {
            "lq_proj_in.conv1.weight": ("BF16", [1536, 768, 1, 1]),
            "positive_conditioning": ("BF16", [1, 8, 64]),
        },
    )
    _write_safetensors(vae, {})
    m = mvsr.QuantFuncRelayVSRTransformer(dit_path=str(x4_dit), vae_path=str(vae), upscale_factor=4)
    assert m.upscale_factor == 4

    ambig_x4 = tmp_path / "relayvsr_model.safetensors"
    _write_safetensors(
        ambig_x4,
        {
            "lq_proj_in.conv1.weight": ("BF16", [1536, 768, 1, 1]),
            "positive_conditioning": ("BF16", [1, 8, 64]),
        },
    )
    with pytest.raises(ValueError, match="768"):
        mvsr.QuantFuncRelayVSRTransformer(dit_path=str(ambig_x4), vae_path=str(vae), upscale_factor=2)

    # Cross-family rejection
    with pytest.raises(ValueError):
        mvsr.QuantFuncSeedVR2Transformer(dit_path=str(x4_dit), vae_path=str(vae))


def test_native_capi_bind_version_gate_and_mock_step(tmp_path: Path) -> None:
    # Version < 0.0.28 fail-closed
    with pytest.raises(RuntimeError, match="0.0.28"):
        mvsr.assert_vsr_engine_version(SimpleNamespace(qf_version=lambda: b"0.0.27"))

    # Clamped _qf_engine_version=(0,0,27) with qf_version()=b"0.0.28" MUST still be rejected!
    with pytest.raises(RuntimeError, match="0.0.28"):
        mvsr.assert_vsr_engine_version(
            SimpleNamespace(_qf_engine_version=(0, 0, 27), qf_version=lambda: b"0.0.28")
        )

    # Version 0.0.28 missing VSR symbols fail-closed
    with pytest.raises(RuntimeError, match="missing VSR ABI v17"):
        mvsr.assert_vsr_engine_version(SimpleNamespace(_qf_engine_version=(0, 0, 28), qf_version=lambda: b"0.0.28"))

    calls = {
        "create_xfm": 0,
        "destroy_xfm": 0,
        "create_vae": 0,
        "destroy_vae": 0,
        "sess_begin": 0,
        "sess_end": 0,
        "step": 0,
        "encode": 0,
        "decode": 0,
        "decode_cond": 0,
        "color": 0,
        "plan": 0,
    }
    seen_step: dict[str, Any] = {}

    class _MockLib:
        _qf_engine_version = (0, 0, 28)

        def __init__(self) -> None:
            self.strict_arch: str = "seedvr2"
            self.expected_out_hw: tuple[int, int] = (64, 64)
            self.expected_relay_k: int = 1
            self._qf_requires_device_ptrs: bool = False
            self._expect_encoded_sentinel: bool = False

        def qf_version(self) -> bytes:
            return b"0.0.28"

        def qf_last_error(self) -> bytes:
            return b""

        def qf_default_xfm_create_params(self) -> capi.QFXfmCreateParams:
            return capi.QFXfmCreateParams(struct_size=ctypes.sizeof(capi.QFXfmCreateParams))

        def qf_xfm_create(self, _p_ptr: Any, out_ptr: Any) -> int:
            calls["create_xfm"] += 1
            out_ptr._obj.value = 0x1111
            return capi.QF_OK

        def qf_xfm_destroy(self, xfm: Any) -> int:
            assert (xfm.value if hasattr(xfm, "value") else int(xfm)) == 0x1111
            calls["destroy_xfm"] += 1
            return capi.QF_OK

        def qf_default_vae_create_params(self) -> capi.QFVaeCreateParams:
            return capi.QFVaeCreateParams(struct_size=ctypes.sizeof(capi.QFVaeCreateParams))

        def qf_vae_create(self, p_ptr: Any, out_ptr: Any) -> int:
            raw_vcfg = p_ptr._obj.config_json
            seen_step["last_vae_create_cfg"] = json.loads(raw_vcfg.decode("utf-8")) if raw_vcfg else {}
            calls["create_vae"] += 1
            out_ptr._obj.value = 0x2222
            return capi.QF_OK

        def qf_vae_destroy(self, vae: Any) -> int:
            assert (vae.value if hasattr(vae, "value") else int(vae)) == 0x2222
            calls["destroy_vae"] += 1
            return capi.QF_OK

        def qf_default_vae_decode_params(self) -> capi.QFVaeDecodeParams:
            return capi.QFVaeDecodeParams(struct_size=ctypes.sizeof(capi.QFVaeDecodeParams))

        def qf_default_vae_decode_batch_params(self) -> capi.QFVaeDecodeBatchParams:
            return capi.QFVaeDecodeBatchParams(struct_size=ctypes.sizeof(capi.QFVaeDecodeBatchParams))

        def qf_default_vae_encode_params(self) -> capi.QFVaeEncodeParams:
            return capi.QFVaeEncodeParams(struct_size=ctypes.sizeof(capi.QFVaeEncodeParams))

        def qf_vae_has_encoder(self, _v: Any, out_has: Any) -> int:
            out_has._obj.value = 1
            return capi.QF_OK

        def qf_vae_query_encode_output_shape(self, _v: Any, p_ptr: Any, out_dims: Any, out_bytes: Any) -> int:
            ep = p_ptr._obj
            b, _c, t, h, w = (int(ep.dims[i]) for i in range(5))
            t_lat = 1 if t == 1 else (1 + (t - 1 + 3) // 4)
            od = (b, 16, t_lat, max(1, h // 8), max(1, w // 8))
            for i, d in enumerate(od):
                out_dims[i] = d
            out_bytes._obj.value = od[0] * od[1] * od[2] * od[3] * od[4] * 4
            return capi.QF_OK

        def qf_vae_encode(self, vae: Any, p_ptr: Any) -> int:
            assert (vae.value if hasattr(vae, "value") else int(vae)) == 0x2222
            ep = p_ptr._obj
            assert ep.struct_size == ctypes.sizeof(capi.QFVaeEncodeParams)
            dims = tuple(int(ep.dims[i]) for i in range(5))
            assert dims[1] == 3 and dims[3:] == self.expected_out_hw
            assert ep.in_layout == capi.QF_VAE_LAYOUT_BCTHW
            assert ep.color_space == capi.QF_VAE_COLOR_RGB_01
            seen_step["encode_dims"] = dims
            seen_step["encode_flags"] = int(ep.flags)
            seen_step["encode_producer_stream"] = int(getattr(ep, "producer_stream", 0))
            if not self._qf_requires_device_ptrs:
                assert (ep.flags & capi.QF_VAE_ENC_FLAG_PIXELS_IS_HOST) != 0
                assert (ep.flags & capi.QF_VAE_ENC_FLAG_OUTPUT_IS_HOST) != 0
                dt_t = (
                    torch.float32
                    if int(ep.out_dtype) == capi.QF_DTYPE_FP32
                    else (torch.bfloat16 if int(ep.out_dtype) == capi.QF_DTYPE_BF16 else torch.float16)
                )
                elem_sz = 4 if dt_t == torch.float32 else 2
                n_out = int(ep.latent_out_capacity) // elem_sz
                sentinel = torch.full((n_out,), 0.25, dtype=dt_t)
                ctypes.memmove(int(ep.latent_out), sentinel.data_ptr(), n_out * elem_sz)
                self._expect_encoded_sentinel = True
            seen_step["encode_pixels_dtype"] = int(ep.pixels_dtype)
            seen_step["encode_out_dtype"] = int(ep.out_dtype)
            calls["encode"] += 1
            return capi.QF_OK

        def qf_vae_estimate_vram(self, _p_ptr: Any, _out_est: Any) -> int:
            return capi.QF_OK

        def qf_vae_query_output_shape(self, _v: Any, _p: Any, _dims: Any, _bytes: Any) -> int:
            return capi.QF_OK

        def qf_vae_decode(self, vae: Any, p_ptr: Any) -> int:
            assert self.strict_arch in ("seedvr2", "flashvsr_full"), (
                "only SeedVR2 and FlashVSR mode='full' use standard qf_vae_decode"
            )
            assert (vae.value if hasattr(vae, "value") else int(vae)) == 0x2222
            p = p_ptr._obj
            assert p.struct_size == ctypes.sizeof(capi.QFVaeDecodeParams)
            seen_step["decode_dims"] = tuple(int(p.dims[i]) for i in range(5))
            seen_step["decode_flags"] = int(p.flags)
            seen_step["decode_out_cap"] = int(p.pixels_out_capacity)
            seen_step["decode_latent_dtype"] = int(p.latent_dtype)
            seen_step["decode_out_dtype"] = int(p.out_dtype)
            seen_step["decode_producer_stream"] = int(getattr(p, "producer_stream", 0))
            if self.strict_arch == "seedvr2":
                assert (int(p.flags) & capi.QF_VAE_FLAG_APPLY_LATENT_DENORM) != 0
            else:
                assert (int(p.flags) & capi.QF_VAE_FLAG_APPLY_LATENT_DENORM) == 0
            if self._qf_requires_device_ptrs:
                assert (p.flags & (capi.QF_VAE_FLAG_LATENT_IS_HOST | capi.QF_VAE_FLAG_OUTPUT_IS_HOST)) == 0
            else:
                assert (p.flags & capi.QF_VAE_FLAG_LATENT_IS_HOST) != 0
                assert (p.flags & capi.QF_VAE_FLAG_OUTPUT_IS_HOST) != 0
                dt_t = (
                    torch.float32
                    if int(p.latent_dtype) == capi.QF_DTYPE_FP32
                    else (torch.bfloat16 if int(p.latent_dtype) == capi.QF_DTYPE_BF16 else torch.float16)
                )
                elem_sz = 4 if dt_t == torch.float32 else 2
                n_lat = 1
                for dim in seen_step["decode_dims"]:
                    n_lat *= dim
                raw_lat = (ctypes.c_ubyte * (n_lat * elem_sz)).from_address(int(p.latent_in))
                seen_step["decode_latent_tensor"] = torch.frombuffer(bytearray(raw_lat), dtype=dt_t).reshape(
                    seen_step["decode_dims"]
                ).clone()
            calls["decode"] += 1
            return capi.QF_OK

        def qf_vae_decode_batch(self, _v: Any, _p: Any) -> int:
            return capi.QF_OK

        def qf_vae_unload_vram(self, _v: Any, _t: int, _f: Any) -> int:
            return capi.QF_OK

        def qf_vae_resident_vram_bytes(self, _v: Any, _b: Any) -> int:
            return capi.QF_OK

        def qf_default_session_begin_params(self) -> capi.QFSessionBeginParams:
            return capi.QFSessionBeginParams(struct_size=ctypes.sizeof(capi.QFSessionBeginParams))

        def qf_xfm_session_begin(self, xfm: Any, sb_ptr: Any, out_sess_ptr: Any) -> int:
            assert (xfm.value if hasattr(xfm, "value") else int(xfm)) == 0x1111
            sb = sb_ptr._obj
            seen_step["max_context_dims"] = tuple(int(sb.max_context_dims[i]) for i in range(3))
            seen_step["sess_begin_producer_stream"] = int(getattr(sb, "producer_stream", 0))
            calls["sess_begin"] += 1
            out_sess_ptr._obj.value = 0x5555
            return capi.QF_OK

        def qf_xfm_session_end(self, sess: Any) -> int:
            assert (sess.value if hasattr(sess, "value") else int(sess)) == 0x5555
            calls["sess_end"] += 1
            return capi.QF_OK

        def qf_default_step_vsr_params(self) -> mvsr.QFStepVsrParams:
            return mvsr.QFStepVsrParams(struct_size=ctypes.sizeof(mvsr.QFStepVsrParams))

        def qf_default_vae_decode_cond_params(self) -> mvsr.QFVaeDecodeCondParams:
            return mvsr.QFVaeDecodeCondParams(struct_size=ctypes.sizeof(mvsr.QFVaeDecodeCondParams))

        def qf_default_vsr_color_fix_params(self) -> mvsr.QFVsrColorFixParams:
            return mvsr.QFVsrColorFixParams(struct_size=ctypes.sizeof(mvsr.QFVsrColorFixParams))

        def qf_default_upscale_tile_plan_params(self) -> mvsr.QFUpscaleTilePlanParams:
            return mvsr.QFUpscaleTilePlanParams(struct_size=ctypes.sizeof(mvsr.QFUpscaleTilePlanParams))

        def qf_xfm_step_vsr(self, session: Any, p_ptr: Any) -> int:
            sess_val = session.value if hasattr(session, "value") else int(session)
            assert sess_val == 0x5555 and sess_val != 0x1111, "qf_xfm_step_vsr MUST receive qf_session_t*, not qf_xfm_t*"
            p = p_ptr._obj
            assert p.struct_size == ctypes.sizeof(mvsr.QFStepVsrParams)
            raw_opts = json.loads(p.options_json.decode("utf-8")) if p.options_json else {}
            assert set(raw_opts.keys()) <= {"vsr_lcsa", "vsr_tile_index"}, f"CA_VSR_OKEY: unexpected keys {raw_opts}"
            seen_step["options_json"] = raw_opts
            lat_dims = tuple(int(p.base.dims[i]) for i in range(5))
            cnd_dims = tuple(int(p.cond_dims[i]) for i in range(5))
            seen_step["latent_dims"] = lat_dims
            seen_step["cond_dims"] = cnd_dims
            seen_step["step_dtype"] = int(p.base.dtype)
            seen_step["sigma"] = float(p.base.sigma)
            seen_step["context_ptr"] = int(p.base.context or 0)
            seen_step["context_dims"] = tuple(int(p.base.context_dims[i]) for i in range(3))
            seen_step["context_dtype"] = int(p.base.context_dtype)
            seen_step["cond_dtype"] = int(p.cond_dtype)
            seen_step["vsr_flags"] = int(p.vsr_flags)
            seen_step["upscale_factor"] = int(p.upscale_factor)
            seen_step["step_producer_stream"] = int(getattr(p.base, "producer_stream", 0))
            assert int(p.base.latent_in) != int(p.cond_tensor)
            assert int(p.base.velocity_out) != 0 and int(p.base.velocity_out_capacity) > 0
            if self._qf_requires_device_ptrs:
                assert (p.vsr_flags & mvsr.QF_VSR_STEP_FLAG_COND_IS_HOST) == 0
            else:
                assert (p.vsr_flags & mvsr.QF_VSR_STEP_FLAG_COND_IS_HOST) != 0
                dt_t = (
                    torch.float32
                    if int(p.base.dtype) == capi.QF_DTYPE_FP32
                    else (torch.bfloat16 if int(p.base.dtype) == capi.QF_DTYPE_BF16 else torch.float16)
                )
                elem_sz = 4 if dt_t == torch.float32 else 2
                n_lat = 1
                for dim in lat_dims:
                    n_lat *= dim
                raw_in = (ctypes.c_ubyte * (n_lat * elem_sz)).from_address(int(p.base.latent_in))
                seen_step["latent_in_tensor"] = torch.frombuffer(bytearray(raw_in), dtype=dt_t).reshape(lat_dims).clone()
                vel_fill = torch.full(lat_dims, 0.25, dtype=dt_t)
                ctypes.memmove(int(p.base.velocity_out), vel_fill.data_ptr(), n_lat * elem_sz)
                seen_step["velocity_out_tensor"] = vel_fill
                dt_c = (
                    torch.float32
                    if int(p.cond_dtype) == capi.QF_DTYPE_FP32
                    else (torch.bfloat16 if int(p.cond_dtype) == capi.QF_DTYPE_BF16 else torch.float16)
                )
                elem_c = 4 if dt_c == torch.float32 else 2
                n_cnd = 1
                for dim in cnd_dims:
                    n_cnd *= dim
                raw_cnd = (ctypes.c_ubyte * (n_cnd * elem_c)).from_address(int(p.cond_tensor))
                seen_step["cond_tensor"] = torch.frombuffer(bytearray(raw_cnd), dtype=dt_c).reshape(cnd_dims).clone()
                if seen_step["context_ptr"] != 0:
                    cb, cl, cd = seen_step["context_dims"]
                    raw_ctx = (ctypes.c_ubyte * (cb * cl * cd * elem_sz)).from_address(seen_step["context_ptr"])
                    seen_step["context_tensor"] = (
                        torch.frombuffer(bytearray(raw_ctx), dtype=dt_t).reshape(cb, cl, cd).clone()
                    )
                else:
                    seen_step["context_tensor"] = None
            if self.strict_arch == "seedvr2":
                assert 0.0 <= float(p.base.sigma) <= 1.0, f"QF:SVR2_ST_SIG violated: {p.base.sigma}"
                if cnd_dims[1] != 17 or (cnd_dims[0], cnd_dims[2], cnd_dims[3], cnd_dims[4]) != (lat_dims[0], lat_dims[2], lat_dims[3], lat_dims[4]):
                    return capi.QF_ERR_INVALID_ARG
                if not self._qf_requires_device_ptrs and self._expect_encoded_sentinel:
                    self._expect_encoded_sentinel = False
                    plane = lat_dims[2] * lat_dims[3] * lat_dims[4]
                    cond_view = seen_step["cond_tensor"].reshape(17, plane).float()
                    assert torch.allclose(cond_view[:16], torch.full((16, plane), 0.25), atol=1e-2)
                    assert torch.allclose(cond_view[16:], torch.ones((1, plane)), atol=1e-2)
            elif self.strict_arch == "relayvsr":
                assert lat_dims[1] == 48 and lat_dims[2] == self.expected_relay_k
                assert cnd_dims[1] == 3 and cnd_dims[2] == self.expected_relay_k
            elif self.strict_arch in ("flashvsr", "flashvsr_full"):
                assert lat_dims[1] == 16 and cnd_dims[1] == 3
                assert cnd_dims[3:] == self.expected_out_hw
            calls["step"] += 1
            return capi.QF_OK

        def qf_vae_decode_cond(self, vae: Any, p_ptr: Any) -> int:
            assert self.strict_arch != "seedvr2", "SeedVR2 causal VAE does not implement decodeCond"
            assert (vae.value if hasattr(vae, "value") else int(vae)) == 0x2222
            p = p_ptr._obj
            assert p.struct_size == ctypes.sizeof(mvsr.QFVaeDecodeCondParams)
            seen_step["decode_cond_base_dims"] = tuple(int(p.base.dims[i]) for i in range(5))
            seen_step["decode_cond_dims"] = tuple(int(p.cond_dims[i]) for i in range(5))
            seen_step["decode_cond_base_flags"] = int(p.base.flags)
            seen_step["decode_cond_flags"] = int(p.cond_flags)
            seen_step["decode_cond_latent_dtype"] = int(p.base.latent_dtype)
            seen_step["decode_cond_out_dtype"] = int(p.base.out_dtype)
            seen_step["decode_cond_dtype"] = int(p.cond_dtype)
            seen_step["decode_out_cap"] = int(p.base.pixels_out_capacity)
            seen_step["decode_cond_producer_stream"] = int(getattr(p.base, "producer_stream", 0))
            if self._qf_requires_device_ptrs:
                assert (p.base.flags & (capi.QF_VAE_FLAG_LATENT_IS_HOST | capi.QF_VAE_FLAG_OUTPUT_IS_HOST)) == 0
                assert (p.cond_flags & mvsr.QF_VAE_COND_FLAG_IS_HOST) == 0
            else:
                assert (p.base.flags & capi.QF_VAE_FLAG_LATENT_IS_HOST) != 0
                assert (p.base.flags & capi.QF_VAE_FLAG_OUTPUT_IS_HOST) != 0
                assert (p.cond_flags & mvsr.QF_VAE_COND_FLAG_IS_HOST) != 0
                dt_lat = (
                    torch.float32
                    if int(p.base.latent_dtype) == capi.QF_DTYPE_FP32
                    else (torch.bfloat16 if int(p.base.latent_dtype) == capi.QF_DTYPE_BF16 else torch.float16)
                )
                elem_lat = 4 if dt_lat == torch.float32 else 2
                n_lat = 1
                for dim in seen_step["decode_cond_base_dims"]:
                    n_lat *= dim
                raw_lat = (ctypes.c_ubyte * (n_lat * elem_lat)).from_address(int(p.base.latent_in))
                seen_step["decode_cond_latent_tensor"] = torch.frombuffer(bytearray(raw_lat), dtype=dt_lat).reshape(
                    seen_step["decode_cond_base_dims"]
                ).clone()
                dt_pix = (
                    torch.float32
                    if int(p.cond_dtype) == capi.QF_DTYPE_FP32
                    else (torch.bfloat16 if int(p.cond_dtype) == capi.QF_DTYPE_BF16 else torch.float16)
                )
                elem_pix = 4 if dt_pix == torch.float32 else 2
                n_pix = 1
                for dim in seen_step["decode_cond_dims"]:
                    n_pix *= dim
                raw_pix = (ctypes.c_ubyte * (n_pix * elem_pix)).from_address(int(p.cond_pixels))
                seen_step["decode_cond_pixels_tensor"] = torch.frombuffer(bytearray(raw_pix), dtype=dt_pix).reshape(
                    seen_step["decode_cond_dims"]
                ).clone()
            if self.strict_arch == "relayvsr":
                assert int(p.base.dims[2]) == self.expected_relay_k
            elif self.strict_arch == "flashvsr":
                assert tuple(int(p.cond_dims[i]) for i in (2, 3)) == self.expected_out_hw
            assert (int(p.base.flags) & capi.QF_VAE_FLAG_APPLY_LATENT_DENORM) == 0
            calls["decode_cond"] += 1
            return capi.QF_OK

        def qf_vsr_color_fix(self, p_ptr: Any) -> int:
            cf = p_ptr._obj
            assert cf.struct_size == ctypes.sizeof(mvsr.QFVsrColorFixParams)
            seen_step["color_fix_producer_stream"] = int(getattr(cf, "producer_stream", 0))
            calls["color"] += 1
            return capi.QF_OK

        def qf_upscale_plan_tiles(self, p_ptr: Any) -> int:
            calls["plan"] += 1
            p = p_ptr._obj
            p.out_num_tiles[0] = 1
            p.out_eff_tile_h[0] = 64
            p.out_eff_tile_w[0] = 64
            if p.out_tiles_cap >= 1:
                p.out_tiles[0].out_x1 = 64
                p.out_tiles[0].out_y1 = 64
            return capi.QF_OK

    lib = _MockLib()
    mvsr.assert_vsr_engine_version(lib)

    # 1) SeedVR2: qf_vae_encode -> 17ch [B,17,T_lat,H_lat,W_lat] -> qf_xfm_step_vsr -> standard qf_vae_decode (0 decode_cond)
    out = mvsr.execute_native_vsr_step(
        lib,
        xfm_ctx=ctypes.c_void_p(0x1111),
        vae_ctx=ctypes.c_void_p(0x2222),
        tile_rgb=torch.zeros((5, 16, 16, 3), dtype=torch.float32),
        out_h=64,
        out_w=64,
        sigma=1.0,
        seed=42,
        arch="seedvr2",
        upscale_factor=4,
    )
    assert tuple(out.shape) == (5, 64, 64, 3)
    assert calls["encode"] == 1 and calls["step"] == 1 and calls["decode"] == 1 and calls["decode_cond"] == 0
    assert seen_step["encode_dims"] == (1, 3, 5, 64, 64)
    assert seen_step["latent_dims"] == (1, 16, 2, 8, 8)
    assert seen_step["cond_dims"] == (1, 17, 2, 8, 8)
    assert seen_step["decode_dims"] == (1, 16, 2, 8, 8)
    assert (seen_step["decode_flags"] & (capi.QF_VAE_FLAG_LATENT_IS_HOST | capi.QF_VAE_FLAG_OUTPUT_IS_HOST)) == (
        capi.QF_VAE_FLAG_LATENT_IS_HOST | capi.QF_VAE_FLAG_OUTPUT_IS_HOST
    )
    assert (seen_step["decode_flags"] & capi.QF_VAE_FLAG_APPLY_LATENT_DENORM) != 0
    assert seen_step["max_context_dims"] == (1, 1, 1)
    assert seen_step["context_ptr"] == 0 and seen_step["context_dims"] == (0, 0, 0)
    assert seen_step["context_dtype"] == capi.QF_DTYPE_BF16
    assert seen_step["encode_pixels_dtype"] == capi.QF_DTYPE_BF16
    assert seen_step["encode_out_dtype"] == capi.QF_DTYPE_BF16
    assert seen_step["step_dtype"] == capi.QF_DTYPE_BF16
    assert seen_step["cond_dtype"] == capi.QF_DTYPE_BF16
    assert seen_step["decode_latent_dtype"] == capi.QF_DTYPE_BF16
    assert seen_step["decode_out_dtype"] == capi.QF_DTYPE_BF16
    assert out.dtype == torch.float32
    assert seen_step["decode_out_cap"] == 1 * 5 * 64 * 64 * 3 * 2

    # SeedVR2 SM75 (< 80) selects FP16 for compute & float32 output
    out_sm75 = mvsr.execute_native_vsr_step(
        lib,
        xfm_ctx=ctypes.c_void_p(0x1111),
        vae_ctx=ctypes.c_void_p(0x2222),
        tile_rgb=torch.zeros((5, 16, 16, 3), dtype=torch.float32),
        out_h=64,
        out_w=64,
        sigma=1.0,
        seed=42,
        arch="seedvr2",
        upscale_factor=4,
        sm_probe=lambda _idx: 75,
    )
    assert out_sm75.dtype == torch.float32
    assert seen_step["encode_pixels_dtype"] == capi.QF_DTYPE_FP16
    assert seen_step["step_dtype"] == capi.QF_DTYPE_FP16
    assert seen_step["decode_out_dtype"] == capi.QF_DTYPE_FP16

    # SeedVR2 pass-through 17ch cond_latent + negative 3ch rejection & missing qf_vae_encode rejection
    enc_before = calls["encode"]
    out_pt = mvsr.execute_native_vsr_step(
        lib,
        xfm_ctx=ctypes.c_void_p(0x1111),
        vae_ctx=ctypes.c_void_p(0x2222),
        tile_rgb=torch.zeros((5, 16, 16, 3), dtype=torch.float32),
        out_h=64,
        out_w=64,
        sigma=1.0,
        seed=42,
        arch="seedvr2",
        cond_latent=torch.ones((1, 17, 2, 8, 8), dtype=torch.float32),
    )
    assert tuple(out_pt.shape) == (5, 64, 64, 3) and calls["encode"] == enc_before
    with pytest.raises(ValueError, match="cond_latent"):
        mvsr.execute_native_vsr_step(
            lib,
            xfm_ctx=ctypes.c_void_p(0x1111),
            vae_ctx=ctypes.c_void_p(0x2222),
            tile_rgb=torch.zeros((5, 16, 16, 3), dtype=torch.float32),
            out_h=64,
            out_w=64,
            sigma=1.0,
            seed=42,
            arch="seedvr2",
            cond_latent=torch.ones((1, 3, 2, 8, 8), dtype=torch.float32),
        )
    with pytest.raises(RuntimeError, match="qf_vae_encode"):
        mvsr.execute_native_vsr_step(
            lib,
            xfm_ctx=ctypes.c_void_p(0x1111),
            vae_ctx=None,
            tile_rgb=torch.zeros((5, 16, 16, 3), dtype=torch.float32),
            out_h=64,
            out_w=64,
            sigma=1.0,
            seed=42,
            arch="seedvr2",
        )

    # 2) RelayVSR: zero KeyError('spatial_scale'), K=len(relayvsr_keyframes(t)), [-1,1] step_cond vs [0,1] dec_cond,
    #    seeded Gaussian noise & 1-step Flow Euler subtraction
    lib.strict_arch = "relayvsr"
    lib.expected_relay_k = 3  # relayvsr_keyframes(17) == [0, 15, 16]
    tile_r4 = torch.linspace(0.0, 1.0, 17 * 16 * 16 * 3, dtype=torch.float32).reshape(17, 16, 16, 3)
    out_r4 = mvsr.execute_native_vsr_step(
        lib,
        xfm_ctx=ctypes.c_void_p(0x1111),
        vae_ctx=ctypes.c_void_p(0x2222),
        tile_rgb=tile_r4,
        out_h=64,
        out_w=64,
        sigma=1.0,
        seed=42,
        arch="relayvsr",
        upscale_factor=4,
    )
    assert tuple(out_r4.shape) == (17, 64, 64, 3)
    assert seen_step["latent_dims"] == (1, 48, 3, 4, 4)
    assert seen_step["cond_dims"] == (1, 3, 3, 16, 16)
    assert seen_step["decode_cond_base_dims"] == (1, 48, 3, 4, 4)
    assert seen_step["decode_cond_dims"] == (1, 17, 16, 16, 3)
    assert seen_step["decode_cond_latent_dtype"] == capi.QF_DTYPE_BF16
    assert seen_step["decode_cond_out_dtype"] == capi.QF_DTYPE_BF16
    assert seen_step["decode_cond_dtype"] == capi.QF_DTYPE_BF16
    assert out_r4.dtype == torch.float32
    assert (seen_step["decode_cond_base_flags"] & (capi.QF_VAE_FLAG_LATENT_IS_HOST | capi.QF_VAE_FLAG_OUTPUT_IS_HOST)) == (
        capi.QF_VAE_FLAG_LATENT_IS_HOST | capi.QF_VAE_FLAG_OUTPUT_IS_HOST
    )
    gen_r4 = torch.Generator(device="cpu").manual_seed(42)
    exp_noise_r4 = torch.randn((1, 48, 3, 4, 4), generator=gen_r4, dtype=torch.float32).to(torch.bfloat16)
    assert torch.equal(seen_step["latent_in_tensor"], exp_noise_r4)
    exp_euler_r4 = (seen_step["latent_in_tensor"].float() - 1.0 * seen_step["velocity_out_tensor"].float()).to(torch.bfloat16)
    assert torch.equal(seen_step["decode_cond_latent_tensor"], exp_euler_r4)
    exp_kf_01 = tile_r4[[0, 15, 16]].permute(3, 0, 1, 2).unsqueeze(0).to(torch.bfloat16)
    exp_step_cnd_r4 = (exp_kf_01.float() * 2.0 - 1.0).to(torch.bfloat16)
    assert torch.allclose(seen_step["cond_tensor"].float(), exp_step_cnd_r4.float(), atol=2e-2)
    assert torch.allclose(seen_step["decode_cond_pixels_tensor"].float(), tile_r4.to(torch.bfloat16).float(), atol=2e-2)
    assert float(seen_step["decode_cond_pixels_tensor"].min().item()) >= 0.0
    out_r2 = mvsr.execute_native_vsr_step(
        lib,
        xfm_ctx=ctypes.c_void_p(0x1111),
        vae_ctx=ctypes.c_void_p(0x2222),
        tile_rgb=torch.zeros((17, 16, 16, 3), dtype=torch.float32),
        out_h=32,
        out_w=32,
        sigma=1.0,
        seed=42,
        arch="relayvsr",
        upscale_factor=2,
    )
    assert tuple(out_r2.shape) == (17, 32, 32, 3)
    assert seen_step["latent_dims"] == (1, 48, 3, 2, 2)

    # 3) FlashVSR: cond_tensor resized to [out_h, out_w] in [-1,1], cond_pixels in [0,1], Flow Euler + seeded noise
    lib.strict_arch = "flashvsr"
    lib.expected_out_hw = (64, 64)
    tile_f = torch.linspace(0.0, 1.0, 5 * 16 * 16 * 3, dtype=torch.float32).reshape(5, 16, 16, 3)
    out_f = mvsr.execute_native_vsr_step(
        lib,
        xfm_ctx=ctypes.c_void_p(0x1111),
        vae_ctx=ctypes.c_void_p(0x2222),
        tile_rgb=tile_f,
        out_h=64,
        out_w=64,
        sigma=0.75,
        seed=99,
        arch="flashvsr",
        upscale_factor=4,
    )
    assert tuple(out_f.shape) == (5, 64, 64, 3)
    assert seen_step["latent_dims"] == (1, 16, 2, 8, 8)
    assert seen_step["cond_dims"] == (1, 3, 5, 64, 64)
    assert seen_step["decode_cond_base_dims"] == (1, 16, 2, 8, 8)
    assert seen_step["decode_cond_dims"] == (1, 5, 64, 64, 3)
    assert seen_step["decode_cond_latent_dtype"] == capi.QF_DTYPE_BF16
    assert seen_step["decode_cond_out_dtype"] == capi.QF_DTYPE_BF16
    assert seen_step["decode_cond_dtype"] == capi.QF_DTYPE_BF16
    assert out_f.dtype == torch.float32
    gen_f = torch.Generator(device="cpu").manual_seed(99)
    exp_noise_f = torch.randn((1, 16, 2, 8, 8), generator=gen_f, dtype=torch.float32).to(torch.bfloat16)
    assert torch.equal(seen_step["latent_in_tensor"], exp_noise_f)
    exp_euler_f = (seen_step["latent_in_tensor"].float() - 0.75 * seen_step["velocity_out_tensor"].float()).to(torch.bfloat16)
    assert torch.equal(seen_step["decode_cond_latent_tensor"], exp_euler_f)
    assert float(seen_step["cond_tensor"].min().item()) < -0.5
    assert float(seen_step["decode_cond_pixels_tensor"].min().item()) >= 0.0
    assert torch.allclose(seen_step["cond_tensor"].float(), seen_step["decode_cond_pixels_tensor"].permute(0, 4, 1, 2, 3).float() * 2.0 - 1.0, atol=3e-2)
    assert seen_step["options_json"] == {}

    # Strict options_json allowlist: {"vsr_lcsa", "vsr_tile_index"} only; rejects unknown keys ("seed", "keyframes")
    _ = mvsr.execute_native_vsr_step(
        lib,
        xfm_ctx=ctypes.c_void_p(0x1111),
        vae_ctx=ctypes.c_void_p(0x2222),
        tile_rgb=tile_f,
        out_h=64,
        out_w=64,
        sigma=0.75,
        seed=99,
        arch="flashvsr",
        upscale_factor=4,
        step_extra_json={"vsr_tile_index": 2},
    )
    assert seen_step["options_json"] == {"vsr_tile_index": 2}
    for bad_extra in ({"seed": 42}, {"keyframes": [0]}):
        with pytest.raises(ValueError, match="options_json"):
            mvsr.execute_native_vsr_step(
                lib,
                xfm_ctx=ctypes.c_void_p(0x1111),
                vae_ctx=ctypes.c_void_p(0x2222),
                tile_rgb=tile_f,
                out_h=64,
                out_w=64,
                sigma=0.75,
                seed=99,
                arch="flashvsr",
                upscale_factor=4,
                step_extra_json=bad_extra,
            )

    # FlashVSR mode="full" uses wan21_causal3d VAE & qf_vae_decode (not decodeCond, not APPLY_LATENT_DENORM)
    lib.strict_arch = "flashvsr_full"
    dec_before_ff = calls["decode"]
    dec_cond_before_ff = calls["decode_cond"]
    out_ff = mvsr.execute_native_vsr_step(
        lib,
        xfm_ctx=ctypes.c_void_p(0x1111),
        vae_ctx=ctypes.c_void_p(0x2222),
        tile_rgb=tile_f,
        out_h=64,
        out_w=64,
        sigma=0.75,
        seed=99,
        arch="flashvsr",
        vae_arch="wan21_causal3d",
        upscale_factor=4,
    )
    assert tuple(out_ff.shape) == (5, 64, 64, 3) and out_ff.dtype == torch.float32
    assert calls["decode"] == dec_before_ff + 1
    assert calls["decode_cond"] == dec_cond_before_ff
    assert (seen_step["decode_flags"] & capi.QF_VAE_FLAG_APPLY_LATENT_DENORM) == 0
    lib.strict_arch = "flashvsr"

    # qf_last_error() propagation & mutually exclusive color_fix ctx guard
    seen_cf_ctxs: list[tuple[Any, Any]] = []
    orig_cf = lib.qf_vsr_color_fix

    def _spy_cf(p_ptr: Any) -> int:
        p = p_ptr._obj
        seen_cf_ctxs.append((p.vae_ctx, p.xfm_ctx))
        assert not (p.vae_ctx is not None and p.xfm_ctx is not None), "CA_VCF_CTX"
        return orig_cf(p_ptr)

    lib.qf_vsr_color_fix = _spy_cf
    mvsr.apply_vsr_color_fix_streaming(
        torch.rand((1, 8, 8, 3), dtype=torch.float32),
        torch.rand((1, 8, 8, 3), dtype=torch.float32),
        mode="lab",
        lib=lib,
        vae_ctx=ctypes.c_void_p(0x2222),
        xfm_ctx=ctypes.c_void_p(0x1111),
    )
    assert seen_cf_ctxs == [(0x2222, None)]

    orig_err = lib.qf_last_error
    orig_step = lib.qf_xfm_step_vsr
    lib.qf_last_error = lambda: b"VSR_DT_MIS: compute dtype check failed"
    lib.qf_xfm_step_vsr = lambda _s, _p: capi.QF_ERR_INVALID_ARG
    with pytest.raises(RuntimeError, match="VSR_DT_MIS"):
        mvsr.execute_native_vsr_step(
            lib,
            xfm_ctx=ctypes.c_void_p(0x1111),
            vae_ctx=ctypes.c_void_p(0x2222),
            tile_rgb=torch.zeros((5, 16, 16, 3), dtype=torch.float32),
            out_h=64,
            out_w=64,
            sigma=1.0,
            seed=42,
            arch="flashvsr",
            upscale_factor=4,
        )
    lib.qf_last_error = orig_err
    lib.qf_xfm_step_vsr = orig_step
    lib.qf_vsr_color_fix = orig_cf

    # 4) Device pointer staging & fail-closed CUDA absence check
    lib._qf_requires_device_ptrs = True
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: False)
        with pytest.raises(RuntimeError, match="CUDA device pointers"):
            mvsr.execute_native_vsr_step(
                lib,
                xfm_ctx=ctypes.c_void_p(0x1111),
                vae_ctx=ctypes.c_void_p(0x2222),
                tile_rgb=torch.zeros((5, 16, 16, 3), dtype=torch.float32),
                out_h=64,
                out_w=64,
                sigma=1.0,
                seed=42,
                arch="flashvsr",
                upscale_factor=4,
            )
    assert mvsr._current_cuda_stream_ptr(torch.device("cpu"), torch) == 0
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(torch.cuda, "current_stream", lambda _d=None: SimpleNamespace(cuda_stream=0))
        assert mvsr._current_cuda_stream_ptr(torch.device("cuda:0"), torch) == 1
        mp.setattr(torch.cuda, "current_stream", lambda _d=None: SimpleNamespace(cuda_stream=0xCAFE))
        assert mvsr._current_cuda_stream_ptr(torch.device("cuda:0"), torch) == 0xCAFE

    if torch.cuda.is_available():
        cuda_s = torch.cuda.Stream()
        with torch.cuda.stream(cuda_s):
            out_cuda_staged = mvsr.execute_native_vsr_step(
                lib,
                xfm_ctx=ctypes.c_void_p(0x1111),
                vae_ctx=ctypes.c_void_p(0x2222),
                tile_rgb=torch.zeros((5, 16, 16, 3), dtype=torch.float32),
                out_h=64,
                out_w=64,
                sigma=1.0,
                seed=42,
                arch="flashvsr",
                upscale_factor=4,
            )
            assert out_cuda_staged.device.type == "cpu"
            assert tuple(out_cuda_staged.shape) == (5, 64, 64, 3)
            assert seen_step["step_producer_stream"] == int(cuda_s.cuda_stream) != 0
            assert seen_step["decode_cond_producer_stream"] == int(cuda_s.cuda_stream) != 0

            lib.strict_arch = "seedvr2"
            out_cuda_seed = mvsr.execute_native_vsr_step(
                lib,
                xfm_ctx=ctypes.c_void_p(0x1111),
                vae_ctx=ctypes.c_void_p(0x2222),
                tile_rgb=torch.zeros((5, 16, 16, 3), dtype=torch.float32),
                out_h=64,
                out_w=64,
                sigma=1.0,
                seed=42,
                arch="seedvr2",
                upscale_factor=4,
            )
            assert tuple(out_cuda_seed.shape) == (5, 64, 64, 3)
            assert seen_step["encode_producer_stream"] == int(cuda_s.cuda_stream) != 0
            assert seen_step["sess_begin_producer_stream"] == int(cuda_s.cuda_stream) != 0
            assert seen_step["step_producer_stream"] == int(cuda_s.cuda_stream) != 0
            assert seen_step["decode_producer_stream"] == int(cuda_s.cuda_stream) != 0

            _ = mvsr.apply_vsr_color_fix_streaming(
                torch.rand((1, 8, 8, 3), dtype=torch.float32, device="cuda:0"),
                torch.rand((1, 8, 8, 3), dtype=torch.float32, device="cuda:0"),
                mode="lab",
                lib=lib,
            )
            assert seen_step["color_fix_producer_stream"] == int(cuda_s.cuda_stream) != 0

        # Real default CUDA stream (cuda_stream == 0) emits cudaStreamLegacy sentinel 1
        with torch.cuda.stream(torch.cuda.default_stream()):
            _ = mvsr.execute_native_vsr_step(
                lib,
                xfm_ctx=ctypes.c_void_p(0x1111),
                vae_ctx=ctypes.c_void_p(0x2222),
                tile_rgb=torch.zeros((5, 16, 16, 3), dtype=torch.float32),
                out_h=64,
                out_w=64,
                sigma=1.0,
                seed=42,
                arch="seedvr2",
                upscale_factor=4,
            )
            assert seen_step["encode_producer_stream"] == 1
            assert seen_step["sess_begin_producer_stream"] == 1
            assert seen_step["step_producer_stream"] == 1
            assert seen_step["decode_producer_stream"] == 1
            _ = mvsr.apply_vsr_color_fix_streaming(
                torch.rand((1, 8, 8, 3), dtype=torch.float32, device="cuda:0"),
                torch.rand((1, 8, 8, 3), dtype=torch.float32, device="cuda:0"),
                mode="lab",
                lib=lib,
            )
            assert seen_step["color_fix_producer_stream"] == 1
    lib._qf_requires_device_ptrs = False
    lib.strict_arch = "seedvr2"

    # Native lifecycle via transformer wrapper creates & destroys real xfm + vae handles
    dit = tmp_path / "seedvr2_dit_3b.safetensors"
    vae = tmp_path / "seedvr2_vae.safetensors"
    _write_safetensors(dit, {"vid_in.proj.weight": ("BF16", [1536, 1536])})
    _write_safetensors(vae, {"decoder.conv_in.weight": ("BF16", [16, 16, 3, 3, 3])})
    xfm_obj = mvsr.QuantFuncSeedVR2Transformer(dit_path=str(dit), vae_path=str(vae), lib=lib)
    assert calls["create_xfm"] == 1 and calls["create_vae"] == 1
    assert xfm_obj._xfm_ctx is not None and xfm_obj._vae_ctx is not None
    xfm_obj.close()
    assert calls["destroy_xfm"] == 1 and calls["destroy_vae"] == 1

    # Auto-discovery via loader.load_lib() when lib= is omitted
    from quantfunc.native import loader

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(loader, "load_lib", lambda **_kw: lib)
        xfm_auto = mvsr.QuantFuncSeedVR2Transformer(dit_path=str(dit), vae_path=str(vae))
        assert xfm_auto._lib is lib and calls["create_xfm"] == 2 and calls["create_vae"] == 2
        xfm_auto.close()
        assert calls["destroy_xfm"] == 2 and calls["destroy_vae"] == 2

    dit_f = tmp_path / "flashvsr_dit_full.safetensors"
    wan_v = tmp_path / "Wan2.1_VAE.safetensors"
    _write_safetensors(
        dit_f,
        {
            "patch_embedding.weight": ("BF16", [1536, 16, 1, 2, 2]),
            "positive_conditioning": ("BF16", [1, 8, 64]),
        },
    )
    _write_safetensors(wan_v, {"decoder.conv1.weight": ("BF16", [16, 16, 3, 3, 3])})
    from quantfunc.models import vae as _mvae

    with mvsr.QuantFuncFlashVSRTransformer(dit_path=str(dit_f), vae_path=str(wan_v), mode="full", lib=lib) as xfm_ff:
        assert xfm_ff.vae_arch == "wan21_causal3d"
        vcfg_ff = seen_step["last_vae_create_cfg"]
        assert vcfg_ff["vae_arch"] == "wan21_causal3d"
        assert "upscale_factor" not in vcfg_ff
        assert vcfg_ff["latents_mean"] == list(_mvae._WAN21_LATENTS_MEAN) and len(vcfg_ff["latents_mean"]) == 16
        assert vcfg_ff["latents_std"] == list(_mvae._WAN21_LATENTS_STD) and len(vcfg_ff["latents_std"]) == 16
    with mvsr.QuantFuncFlashVSRTransformer(dit_path=str(dit_f), vae_path=str(wan_v), mode="tiny", lib=lib) as xfm_ft:
        assert xfm_ft.vae_arch == "flashvsr_tcdecoder"
        assert seen_step["last_vae_create_cfg"]["vae_arch"] == "flashvsr_tcdecoder"

    _, _, rects = mvsr.plan_vsr_tiles(16, 16, scale_factor=4, lib=lib)
    assert len(rects) == 1 and calls["plan"] == 2

    color_before = calls["color"]
    src = torch.rand((3, 32, 32, 3), dtype=torch.float32)
    ref = torch.rand((3, 32, 32, 3), dtype=torch.float32)
    _ = mvsr.apply_vsr_color_fix_streaming(src, ref, mode="lab", lib=lib)
    assert calls["color"] - color_before == 3  # F_chunk=1 per assembled frame


def test_seedvr2_rf_euler_noise_sigma_denorm_and_context_emb(tmp_path: Any) -> None:
    """Verify SeedVR2 seeded Gaussian noise, 1-step RF Euler, APPLY_LATENT_DENORM, sigma clamp, and context_emb."""
    torch = pytest.importorskip("torch")
    from quantfunc.models import vsr as mvsr
    from quantfunc.native import capi

    seen: dict[str, Any] = {}

    class _SeedVr2MathMockLib:
        _qf_engine_version = (0, 0, 28)

        def qf_version(self) -> bytes:
            return b"0.0.28"

        def qf_last_error(self) -> bytes:
            return b""

        def qf_default_vae_encode_params(self) -> capi.QFVaeEncodeParams:
            return capi.QFVaeEncodeParams(struct_size=ctypes.sizeof(capi.QFVaeEncodeParams))

        def qf_default_vae_decode_params(self) -> capi.QFVaeDecodeParams:
            return capi.QFVaeDecodeParams(struct_size=ctypes.sizeof(capi.QFVaeDecodeParams))

        def qf_default_vae_decode_batch_params(self) -> capi.QFVaeDecodeBatchParams:
            return capi.QFVaeDecodeBatchParams(struct_size=ctypes.sizeof(capi.QFVaeDecodeBatchParams))

        def qf_vae_has_encoder(self, _v: Any, out_has: Any) -> int:
            out_has._obj.value = 1
            return capi.QF_OK

        def qf_vae_query_encode_output_shape(self, _v: Any, p_ptr: Any, out_dims: Any, out_bytes: Any) -> int:
            ep = p_ptr._obj
            b, _c, t, h, w = (int(ep.dims[i]) for i in range(5))
            od = (b, 16, 1 if t == 1 else (1 + (t - 1 + 3) // 4), max(1, h // 8), max(1, w // 8))
            for i, d in enumerate(od):
                out_dims[i] = d
            out_bytes._obj.value = od[0] * od[1] * od[2] * od[3] * od[4] * 2
            return capi.QF_OK

        def qf_vae_encode(self, _v: Any, _p: Any) -> int:
            return capi.QF_OK

        def qf_vae_decode(self, _v: Any, p_ptr: Any) -> int:
            p = p_ptr._obj
            seen["decode_flags"] = int(p.flags)
            assert (int(p.flags) & capi.QF_VAE_FLAG_APPLY_LATENT_DENORM) != 0
            dims = tuple(int(p.dims[i]) for i in range(5))
            n_lat = 1
            for d in dims:
                n_lat *= d
            raw_lat = (ctypes.c_ubyte * (n_lat * 2)).from_address(int(p.latent_in))
            seen["decode_latent"] = torch.frombuffer(bytearray(raw_lat), dtype=torch.bfloat16).reshape(dims).clone()
            return capi.QF_OK

        def qf_vae_decode_cond(self, *_a: Any) -> int:
            raise AssertionError("SeedVR2 must not invoke qf_vae_decode_cond")

        def qf_default_session_begin_params(self) -> capi.QFSessionBeginParams:
            return capi.QFSessionBeginParams(struct_size=ctypes.sizeof(capi.QFSessionBeginParams))

        def qf_xfm_session_begin(self, _x: Any, sb_ptr: Any, out_sess: Any) -> int:
            sb = sb_ptr._obj
            seen["max_context_dims"] = tuple(int(sb.max_context_dims[i]) for i in range(3))
            out_sess._obj.value = 0x7777
            return capi.QF_OK

        def qf_xfm_session_end(self, _s: Any) -> int:
            return capi.QF_OK

        def qf_default_step_vsr_params(self) -> mvsr.QFStepVsrParams:
            return mvsr.QFStepVsrParams(struct_size=ctypes.sizeof(mvsr.QFStepVsrParams))

        def qf_default_vae_decode_cond_params(self) -> mvsr.QFVaeDecodeCondParams:
            return mvsr.QFVaeDecodeCondParams(struct_size=ctypes.sizeof(mvsr.QFVaeDecodeCondParams))

        def qf_default_vsr_color_fix_params(self) -> mvsr.QFVsrColorFixParams:
            return mvsr.QFVsrColorFixParams(struct_size=ctypes.sizeof(mvsr.QFVsrColorFixParams))

        def qf_default_upscale_tile_plan_params(self) -> mvsr.QFUpscaleTilePlanParams:
            return mvsr.QFUpscaleTilePlanParams(struct_size=ctypes.sizeof(mvsr.QFUpscaleTilePlanParams))

        def qf_xfm_step_vsr(self, _s: Any, p_ptr: Any) -> int:
            p = p_ptr._obj
            assert 0.0 <= float(p.base.sigma) <= 1.0, f"QF:SVR2_ST_SIG violated: {p.base.sigma}"
            lat_dims = tuple(int(p.base.dims[i]) for i in range(5))
            seen["sigma"] = float(p.base.sigma)
            seen["context_ptr"] = int(p.base.context or 0)
            seen["context_dims"] = tuple(int(p.base.context_dims[i]) for i in range(3))
            seen["context_dtype"] = int(p.base.context_dtype)
            n_lat = 1
            for d in lat_dims:
                n_lat *= d
            raw_in = (ctypes.c_ubyte * (n_lat * 2)).from_address(int(p.base.latent_in))
            seen["latent_in"] = torch.frombuffer(bytearray(raw_in), dtype=torch.bfloat16).reshape(lat_dims).clone()
            vel = torch.linspace(-0.5, 0.5, n_lat, dtype=torch.float32).reshape(lat_dims).to(torch.bfloat16)
            ctypes.memmove(int(p.base.velocity_out), vel.data_ptr(), n_lat * 2)
            seen["velocity_out"] = vel
            if seen["context_ptr"] != 0:
                cb, cl, cd = seen["context_dims"]
                raw_ctx = (ctypes.c_ubyte * (cb * cl * cd * 2)).from_address(seen["context_ptr"])
                seen["context_tensor"] = (
                    torch.frombuffer(bytearray(raw_ctx), dtype=torch.bfloat16).reshape(cb, cl, cd).clone()
                )
            return capi.QF_OK

        def qf_vsr_color_fix(self, *_a: Any) -> int:
            return capi.QF_OK

        def qf_upscale_plan_tiles(self, *_a: Any) -> int:
            return capi.QF_OK

    lib = _SeedVr2MathMockLib()
    tile = torch.zeros((5, 16, 16, 3), dtype=torch.float32)

    # 1) Determinism + seeded Gaussian noise (non-zero) + exact 1-step RF Euler
    mvsr.execute_native_vsr_step(
        lib,
        xfm_ctx=ctypes.c_void_p(0x1111),
        vae_ctx=ctypes.c_void_p(0x2222),
        tile_rgb=tile,
        out_h=64,
        out_w=64,
        sigma=0.75,
        seed=123,
        arch="seedvr2",
        upscale_factor=4,
    )
    lat_123_a = seen["latent_in"]
    assert float(lat_123_a.float().abs().max()) > 0.1
    assert float(lat_123_a.float().std()) > 0.2
    expected_euler = (lat_123_a.float() - 0.75 * seen["velocity_out"].float()).to(torch.bfloat16)
    assert torch.equal(seen["decode_latent"], expected_euler)
    assert seen["sigma"] == 0.75

    mvsr.execute_native_vsr_step(
        lib,
        xfm_ctx=ctypes.c_void_p(0x1111),
        vae_ctx=ctypes.c_void_p(0x2222),
        tile_rgb=tile,
        out_h=64,
        out_w=64,
        sigma=0.75,
        seed=123,
        arch="seedvr2",
        upscale_factor=4,
    )
    assert torch.equal(seen["latent_in"], lat_123_a)

    # Different seed -> distinct noise; negative seed masked cleanly without OverflowError
    mvsr.execute_native_vsr_step(
        lib,
        xfm_ctx=ctypes.c_void_p(0x1111),
        vae_ctx=ctypes.c_void_p(0x2222),
        tile_rgb=tile,
        out_h=64,
        out_w=64,
        sigma=0.75,
        seed=456,
        arch="seedvr2",
        upscale_factor=4,
    )
    assert not torch.equal(seen["latent_in"], lat_123_a)
    mvsr.execute_native_vsr_step(
        lib,
        xfm_ctx=ctypes.c_void_p(0x1111),
        vae_ctx=ctypes.c_void_p(0x2222),
        tile_rgb=tile,
        out_h=64,
        out_w=64,
        sigma=0.75,
        seed=-1,
        arch="seedvr2",
        upscale_factor=4,
    )

    # 2) sigma in (1.0, 2.0] clamps sp.base.sigma to 1.0 (avoiding QF:SVR2_ST_SIG) & scales latent noise
    mvsr.execute_native_vsr_step(
        lib,
        xfm_ctx=ctypes.c_void_p(0x1111),
        vae_ctx=ctypes.c_void_p(0x2222),
        tile_rgb=tile,
        out_h=64,
        out_w=64,
        sigma=1.5,
        seed=123,
        arch="seedvr2",
        upscale_factor=4,
    )
    gen = torch.Generator(device="cpu").manual_seed(123)
    expected_scaled_noise = (torch.randn(lat_123_a.shape, generator=gen, dtype=torch.float32) * 1.5).to(torch.bfloat16)
    assert seen["sigma"] == 1.0
    assert torch.equal(seen["latent_in"], expected_scaled_noise)
    expected_euler_clamped = (seen["latent_in"].float() - 1.0 * seen["velocity_out"].float()).to(torch.bfloat16)
    assert torch.equal(seen["decode_latent"], expected_euler_clamped)

    for bad_sigma in (-0.1, 2.01, float("nan")):
        with pytest.raises(ValueError, match="sigma"):
            mvsr.execute_native_vsr_step(
                lib,
                xfm_ctx=ctypes.c_void_p(0x1111),
                vae_ctx=ctypes.c_void_p(0x2222),
                tile_rgb=tile,
                out_h=64,
                out_w=64,
                sigma=bad_sigma,
                seed=123,
                arch="seedvr2",
                upscale_factor=4,
            )

    # 3) Optional external context_emb [L, 5120] and [1, L, 5120] passthrough + fail-closed validation
    ctx_2d = torch.randn((12, 5120), dtype=torch.float32)
    mvsr.execute_native_vsr_step(
        lib,
        xfm_ctx=ctypes.c_void_p(0x1111),
        vae_ctx=ctypes.c_void_p(0x2222),
        tile_rgb=tile,
        out_h=64,
        out_w=64,
        sigma=1.0,
        seed=123,
        arch="seedvr2",
        upscale_factor=4,
        context_emb=ctx_2d,
    )
    assert seen["context_ptr"] != 0
    assert seen["context_dims"] == (1, 12, 5120)
    assert seen["max_context_dims"] == (1, 12, 5120)
    assert seen["context_dtype"] == capi.QF_DTYPE_BF16
    assert torch.equal(seen["context_tensor"], ctx_2d.unsqueeze(0).to(torch.bfloat16))

    ctx_3d = torch.randn((1, 8, 5120), dtype=torch.bfloat16)
    mvsr.execute_native_vsr_step(
        lib,
        xfm_ctx=ctypes.c_void_p(0x1111),
        vae_ctx=ctypes.c_void_p(0x2222),
        tile_rgb=tile,
        out_h=64,
        out_w=64,
        sigma=1.0,
        seed=123,
        arch="seedvr2",
        upscale_factor=4,
        context_emb=ctx_3d,
    )
    assert seen["context_dims"] == (1, 8, 5120)
    assert seen["max_context_dims"] == (1, 8, 5120)
    assert torch.equal(seen["context_tensor"], ctx_3d)

    for bad_ctx in (
        torch.randn((12, 4096), dtype=torch.float32),
        torch.randn((2, 12, 5120), dtype=torch.float32),
        torch.empty((0, 5120), dtype=torch.float32),
        torch.randn((5120,), dtype=torch.float32),
        torch.zeros((12, 5120), dtype=torch.int32),
        torch.full((4, 5120), float("nan"), dtype=torch.float32),
    ):
        with pytest.raises(ValueError, match="context_emb"):
            mvsr.execute_native_vsr_step(
                lib,
                xfm_ctx=ctypes.c_void_p(0x1111),
                vae_ctx=ctypes.c_void_p(0x2222),
                tile_rgb=tile,
                out_h=64,
                out_w=64,
                sigma=1.0,
                seed=123,
                arch="seedvr2",
                upscale_factor=4,
                context_emb=bad_ctx,
            )

    with pytest.raises(ValueError, match="context_emb is only supported"):
        mvsr.execute_native_vsr_step(
            lib,
            xfm_ctx=ctypes.c_void_p(0x1111),
            vae_ctx=ctypes.c_void_p(0x2222),
            tile_rgb=tile,
            out_h=64,
            out_w=64,
            sigma=1.0,
            seed=123,
            arch="relayvsr",
            upscale_factor=4,
            context_emb=ctx_2d,
        )


def test_seedvr2_cond_resize_uses_bicubic_and_flashvsr_keeps_bilinear() -> None:
    """SeedVR2 VAE conditioning upscale uses bicubic (with [0,1] clamp), while FlashVSR preserves bilinear."""
    seen: dict[str, Any] = {}

    class _MockResizeLib:
        _qf_engine_version = (0, 0, 28)

        def qf_version(self) -> bytes:
            return b"0.0.28"

        def qf_last_error(self) -> bytes:
            return b""

        def qf_default_vae_encode_params(self) -> capi.QFVaeEncodeParams:
            return capi.QFVaeEncodeParams(struct_size=ctypes.sizeof(capi.QFVaeEncodeParams))

        def qf_default_vae_decode_params(self) -> capi.QFVaeDecodeParams:
            return capi.QFVaeDecodeParams(struct_size=ctypes.sizeof(capi.QFVaeDecodeParams))

        def qf_default_vae_decode_batch_params(self) -> capi.QFVaeDecodeBatchParams:
            return capi.QFVaeDecodeBatchParams(struct_size=ctypes.sizeof(capi.QFVaeDecodeBatchParams))

        def qf_default_vae_decode_cond_params(self) -> mvsr.QFVaeDecodeCondParams:
            return mvsr.QFVaeDecodeCondParams(struct_size=ctypes.sizeof(mvsr.QFVaeDecodeCondParams))

        def qf_default_session_begin_params(self) -> capi.QFSessionBeginParams:
            return capi.QFSessionBeginParams(struct_size=ctypes.sizeof(capi.QFSessionBeginParams))

        def qf_default_step_vsr_params(self) -> mvsr.QFStepVsrParams:
            return mvsr.QFStepVsrParams(struct_size=ctypes.sizeof(mvsr.QFStepVsrParams))

        def qf_default_vsr_color_fix_params(self) -> mvsr.QFVsrColorFixParams:
            return mvsr.QFVsrColorFixParams(struct_size=ctypes.sizeof(mvsr.QFVsrColorFixParams))

        def qf_default_upscale_tile_plan_params(self) -> mvsr.QFUpscaleTilePlanParams:
            return mvsr.QFUpscaleTilePlanParams(struct_size=ctypes.sizeof(mvsr.QFUpscaleTilePlanParams))

        def qf_vae_has_encoder(self, _v: Any, out_has: Any) -> int:
            out_has._obj.value = 1
            return capi.QF_OK

        def qf_vae_query_encode_output_shape(self, _v: Any, p_ptr: Any, out_dims: Any, out_bytes: Any) -> int:
            ep = p_ptr._obj
            b, _c, t, h, w = (int(ep.dims[i]) for i in range(5))
            od = (b, 16, 1 if t == 1 else (1 + (t - 1 + 3) // 4), max(1, h // 8), max(1, w // 8))
            for i, d in enumerate(od):
                out_dims[i] = d
            out_bytes._obj.value = od[0] * od[1] * od[2] * od[3] * od[4] * 2
            return capi.QF_OK

        def qf_vae_encode(self, _v: Any, p_ptr: Any) -> int:
            ep = p_ptr._obj
            dims = tuple(int(ep.dims[i]) for i in range(5))
            n_px = 1
            for d in dims:
                n_px *= d
            raw_px = (ctypes.c_ubyte * (n_px * 2)).from_address(int(ep.pixels_in))
            seen["seedvr2_pixels_in"] = torch.frombuffer(bytearray(raw_px), dtype=torch.bfloat16).reshape(dims).clone()
            return capi.QF_OK

        def qf_vae_decode(self, *_a: Any) -> int:
            return capi.QF_OK

        def qf_vae_decode_cond(self, *_a: Any) -> int:
            return capi.QF_OK

        def qf_xfm_session_begin(self, _x: Any, _sb: Any, out_sess: Any) -> int:
            out_sess._obj.value = 0x7778
            return capi.QF_OK

        def qf_xfm_session_end(self, _s: Any) -> int:
            return capi.QF_OK

        def qf_xfm_step_vsr(self, _s: Any, p_ptr: Any) -> int:
            p = p_ptr._obj
            cnd_dims = tuple(int(p.cond_dims[i]) for i in range(5))
            n_cnd = 1
            for d in cnd_dims:
                n_cnd *= d
            raw_cnd = (ctypes.c_ubyte * (n_cnd * 2)).from_address(int(p.cond_tensor))
            seen["step_cond"] = torch.frombuffer(bytearray(raw_cnd), dtype=torch.bfloat16).reshape(cnd_dims).clone()
            return capi.QF_OK

        def qf_vsr_color_fix(self, *_a: Any) -> int:
            return capi.QF_OK

        def qf_upscale_plan_tiles(self, *_a: Any) -> int:
            return capi.QF_OK

    x = torch.linspace(0.0, 1.0, 16, dtype=torch.float32)
    quad = (x[:, None] * (1.0 - x[None, :]) + 0.35 * (x[:, None] ** 2)).clamp(0.0, 1.0)
    tile = quad.unsqueeze(0).unsqueeze(-1).repeat(1, 1, 1, 3).contiguous()
    bchw = tile.permute(0, 3, 1, 2).float()
    exp_bicubic = (
        torch.nn.functional.interpolate(bchw, size=(64, 64), mode="bicubic", align_corners=False)
        .clamp(0.0, 1.0)
        .unsqueeze(2)
        .to(torch.bfloat16)
    )
    exp_bilinear = (
        torch.nn.functional.interpolate(bchw, size=(64, 64), mode="bilinear", align_corners=False)
        .clamp(0.0, 1.0)
        .unsqueeze(2)
    )
    assert not torch.allclose(exp_bicubic.float(), exp_bilinear.to(torch.bfloat16).float(), atol=1e-3)

    lib = _MockResizeLib()
    mvsr.execute_native_vsr_step(
        lib,
        xfm_ctx=ctypes.c_void_p(0x1111),
        vae_ctx=ctypes.c_void_p(0x2222),
        tile_rgb=tile,
        out_h=64,
        out_w=64,
        sigma=1.0,
        seed=7,
        arch="seedvr2",
        upscale_factor=4,
    )
    assert torch.equal(seen["seedvr2_pixels_in"], exp_bicubic)

    mvsr.execute_native_vsr_step(
        lib,
        xfm_ctx=ctypes.c_void_p(0x1111),
        vae_ctx=ctypes.c_void_p(0x2222),
        tile_rgb=tile,
        out_h=64,
        out_w=64,
        sigma=1.0,
        seed=7,
        arch="flashvsr",
        upscale_factor=4,
    )
    assert torch.equal(seen["step_cond"], (exp_bilinear * 2.0 - 1.0).to(torch.bfloat16))

    with pytest.raises(ValueError, match="Unsupported interpolation mode"):
        mvsr._resize_bcthw_video(bchw.unsqueeze(2), 64, 64, torch, mode="nearest")
