"""Pure-CPU unit, contract, security, and mutation tests for Open-H3-Regenerate SDK."""

from __future__ import annotations

import ctypes
import json
import os
import struct
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from quantfunc.pipelines import openh3_regenerate as ohr


def _write_safetensors_raw(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> str:
    header: dict[str, Any] = {}
    blobs = bytearray()
    for name, (dtype, shape, data) in tensors.items():
        begin = len(blobs)
        blobs.extend(data)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [begin, len(blobs)]}
    raw_hdr = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw_hdr)) + raw_hdr + bytes(blobs))
    return str(path)


@pytest.fixture(autouse=True)
def _isolate_vram_budget_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep ambient QF_VRAM_BUDGET_MB and host CUDA VRAM from altering default auto-tile test assumptions."""
    monkeypatch.delenv("QF_VRAM_BUDGET_MB", raising=False)
    monkeypatch.setattr(ohr, "_query_device_vram_mb", lambda _d=0: None)


def test_openh3_regen_abi17_structs_sigmas_and_4k_padding() -> None:
    assert ctypes.sizeof(ohr.QFStepRoi) > ctypes.sizeof(ctypes.c_size_t)
    assert ctypes.sizeof(ohr.QFUpscalerCreateParams) > ctypes.sizeof(ctypes.c_size_t)
    assert ctypes.sizeof(ohr.QFUpscalerRunParams) > ctypes.sizeof(ctypes.c_size_t)
    assert ohr.QF_ENHANCE_CURVE_OPENH3_REGEN == 4
    assert ohr.QF_ENHANCE_CURVE_OPENH3_REGEN_IC == 5
    assert ohr.QF_ENHANCE_PROG_FLAG_FREEZE_AUDIO == (1 << 1)

    s3 = ohr.build_openh3_regen_sigmas("regenerate_2k", 3)
    assert len(s3) == 4 and abs(s3[0] - 0.909375) < 1e-6 and s3[-1] == 0.0
    with pytest.raises(ValueError, match="ENH_PR_H3S"):
        ohr.build_openh3_regen_sigmas("regenerate_2k", 4)

    ic3 = ohr.build_openh3_regen_sigmas("regenerate_2k_ic", 3)
    ic4 = ohr.build_openh3_regen_sigmas("regenerate_2k_ic", 4)
    ic8 = ohr.build_openh3_regen_sigmas("regenerate_2k_ic", 8)
    assert ic3 == (0.834942, 0.696852, 0.468753, 0.0)
    assert len(ic4) == 5 and len(ic8) == 9
    with pytest.raises(ValueError, match="ENH_PR_ICS"):
        ohr.build_openh3_regen_sigmas("regenerate_2k_ic", 6)

    # 3840x2160 odd latent height 135 -> pad_h=1 -> 68 patches
    pad = ohr.compute_latent_padding_4k(3840, 2160)
    assert (pad["lat_w"], pad["lat_h"], pad["pad_w"], pad["pad_h"]) == (240, 135, 0, 1)
    assert (pad["full_pw"], pad["full_ph"]) == (120, 68)


def test_sharp_split_routing_curve_bin_security_and_silence_audio(tmp_path: Path) -> None:
    s100 = tmp_path / "sharp_curve_branches.safetensors"
    _write_safetensors_raw(
        s100,
        {
            "transformer.transformer_blocks.0.adaln_proj.linear.curve_A.weight": ("F32", [1, 1], b"\x00" * 4),
            "transformer.transformer_blocks.0.adaln_proj.linear.curve_B.weight": ("F32", [1, 1], b"\x00" * 4),
        },
    )
    assert ohr.inspect_sharp_branches(s100)["format"] == "sharp_100t"

    s516 = tmp_path / "minimax_h3_lms_v1.0_r64.safetensors"
    _write_safetensors_raw(
        s516,
        {
            "diffusion_model.blocks.0.adaln_proj.linear.lora_A.weight": ("F16", [1, 1], b"\x00" * 2),
            "diffusion_model.blocks.0.attn.to_q.lora_A.weight": ("F16", [1, 1], b"\x00" * 2),
        },
    )
    r516 = ohr.inspect_sharp_branches(s516)
    assert r516["format"] == "lms_516t_split"
    assert r516["split_lora_exclude_prefix"] == "adaln_proj.linear"

    good_bin = tmp_path / "lms_curve.bin"
    good_bin.write_bytes(struct.pack("<16f", *[float(i) * 0.1 for i in range(16)]))
    rows, raw = ohr.validate_sharp_curve_bin(good_bin)
    assert rows == 2 and len(raw) == 64

    sym = tmp_path / "sym.bin"
    os.symlink(str(good_bin), str(sym))
    with pytest.raises(ValueError, match="SHARP_CURVE_BAD"):
        ohr.validate_sharp_curve_bin(sym)

    bad_size = tmp_path / "bad_size.bin"
    bad_size.write_bytes(b"\x00" * 48)
    with pytest.raises(ValueError, match="SHARP_CURVE_BAD"):
        ohr.validate_sharp_curve_bin(bad_size)

    nan_bin = tmp_path / "nan.bin"
    nan_bin.write_bytes(struct.pack("<8f", 1.0, float("nan"), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="SHARP_CURVE_BAD"):
        ohr.validate_sharp_curve_bin(nan_bin)

    # Silence audio missing guidance & framing (65f / 124f / 200f)
    with pytest.raises(FileNotFoundError, match="silence_audio_124f.safetensors"):
        ohr.load_silence_audio_124f(None, 124)

    sil = tmp_path / "silence_audio_124f.safetensors"
    arr = torch.arange(124 * 64, dtype=torch.bfloat16).reshape(1, 124, 64)
    _write_safetensors_raw(
        sil, {"audio_latent": ("BF16", [1, 124, 64], arr.view(torch.uint16).numpy().tobytes())}
    )
    s65 = ohr.load_silence_audio_124f(sil, 65)
    assert s65.dtype == torch.bfloat16 and tuple(s65.shape) == (1, 65, 64)
    s124 = ohr.load_silence_audio_124f(sil, 124)
    assert s124.dtype == torch.bfloat16 and tuple(s124.shape) == (1, 124, 64)
    p200 = ohr.load_silence_audio_124f(sil, 200)
    assert p200.dtype == torch.bfloat16 and tuple(p200.shape) == (1, 200, 64)
    assert torch.equal(p200[:, 123, :], p200[:, 199, :])


def test_openh3_regen_pipeline_fl2va_guard_mutation_m10_roi_and_multigpu(tmp_path: Path) -> None:
    sil = tmp_path / "silence_audio_124f.safetensors"
    _write_safetensors_raw(
        sil,
        {"audio_latent": ("F32", [1, 124, 64], torch.zeros((1, 124, 64), dtype=torch.float32).numpy().tobytes())},
    )

    with pytest.raises(RuntimeError, match="PAR_HETEROG_SM"):
        ohr.load_openh3_regenerate_pipeline(
            devices=[0, 1],
            _sm_probe=lambda idx: 75 if idx == 0 else 89,
        )

    roi_calls: list[Any] = []
    fake_lib = SimpleNamespace(
        qf_xfm_set_step_roi=lambda xfm, ptr: (roi_calls.append((xfm, ptr)), 0)[1],
    )
    pipe = ohr.load_openh3_regenerate_pipeline(
        transformer=SimpleNamespace(xfm=0x5678),
        variant="regenerate_2k",
        silence_audio_path=sil,
        parallel={"devices": [0, 1], "strategy": "ulysses_sp"},
        _lib=fake_lib,
        _sm_probe=lambda _idx: 89,
        _runner=lambda **kw: (kw["set_roi_fn"](ohr.QFStepRoi()), {"latents": kw["latents"]})[1],
    )
    lat = torch.zeros((1, 24, 37, 48, 84))

    # FL2VA rejects nearest-exact
    with pytest.raises(ValueError, match="nearest-exact"):
        pipe(lat, upscale_method="nearest-exact")

    # Happy 4K run resets step_roi cleanly
    res = pipe(lat, target_resolution="4k", upscale_method="bilinear", freeze_clean_audio=True)
    assert res.meta["target_px"] == (3840, 2160)
    assert res.meta["parallel"]["strategy"] == "ulysses_sp"
    assert res.meta["prog_flags"] == ohr.QF_ENHANCE_PROG_FLAG_FREEZE_AUDIO
    assert res.roi_reset_verified is True
    assert len(roi_calls) == 2 and roi_calls[-1][1] is None

    # Mutation M10: disabling FL2VA nearest-exact guard allows nearest-exact to slip through
    src = Path(ohr.__file__).read_text(encoding="utf-8")
    mutated = src.replace(
        'if upscale_method == "nearest-exact" and is_fl2va:',
        'if False and upscale_method == "nearest-exact" and is_fl2va:',
        1,
    )
    assert mutated != src
    ns: dict[str, Any] = {"__file__": str(ohr.__file__)}
    exec(compile(mutated, str(ohr.__file__), "exec"), ns)  # noqa: S102
    mut_pipe = ns["load_openh3_regenerate_pipeline"](
        variant="regenerate_2k",
        silence_audio_path=sil,
        _runner=lambda **kw: {"latents": kw["latents"]},
    )
    mut_pipe(lat, upscale_method="nearest-exact")

    # Engine < 0.0.28 & clamped version rejected cleanly
    with pytest.raises(RuntimeError, match="0.0.28"):
        ohr.assert_openh3_regen_engine_version(SimpleNamespace(qf_version=lambda: b"0.0.27"))
    with pytest.raises(RuntimeError, match="0.0.28"):
        ohr.assert_openh3_regen_engine_version(
            SimpleNamespace(_qf_engine_version=(0, 0, 27), qf_version=lambda: b"0.0.28")
        )


def test_openh3_regen_native_execution_without_runner_and_pssr_example_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import runpy

    sil = tmp_path / "silence_audio_124f.safetensors"
    _write_safetensors_raw(
        sil,
        {"audio_latent": ("F32", [1, 124, 64], torch.zeros((1, 124, 64), dtype=torch.float32).numpy().tobytes())},
    )
    up_weights = tmp_path / "h3_3d_upscaler.safetensors"
    _write_safetensors_raw(up_weights, {"conv.weight": ("F32", [1, 1], b"\x00" * 4)})
    lat = torch.ones((1, 24, 5, 16, 16), dtype=torch.float32)

    # 1. Fail closed when _runner is None and native _lib is absent (no silent None frames!)
    from quantfunc.native import loader as _qf_loader

    with monkeypatch.context() as mp:
        mp.setattr(_qf_loader, "load_lib", lambda **_kw: (_ for _ in ()).throw(FileNotFoundError("no engine in test")))
        pipe_missing_lib = ohr.load_openh3_regenerate_pipeline(
            variant="regenerate_2k",
            silence_audio_path=sil,
            upscale_model_path=up_weights,
        )
        with pytest.raises(RuntimeError, match="native handle is required"):
            pipe_missing_lib(lat)

    # 2. Full native _runner=None path produces decoded frames + resets ROI
    seen: dict[str, Any] = {"roi": [], "up_runs": 0, "xfm_steps": 0, "destroyed": 0}

    class _MockOhrLib:
        _qf_engine_version = (0, 0, 28)

        def qf_version(self) -> bytes:
            return b"0.0.28"

        def qf_last_error(self) -> bytes:
            return b""

        def qf_xfm_set_step_roi(self, xfm: Any, ptr: Any) -> int:
            seen["roi"].append((xfm, ptr))
            return 0

        def qf_xfm_set_sharp_branches(self, *_a: Any) -> int:
            return 0

        def qf_default_upscaler_create_params(self) -> ohr.QFUpscalerCreateParams:
            return ohr.QFUpscalerCreateParams(struct_size=ctypes.sizeof(ohr.QFUpscalerCreateParams))

        def qf_upscaler_create(self, _p: Any, out_ptr: Any) -> int:
            out_ptr._obj.value = 0x9001
            return 0

        def qf_default_upscaler_run_params(self) -> ohr.QFUpscalerRunParams:
            return ohr.QFUpscalerRunParams(struct_size=ctypes.sizeof(ohr.QFUpscalerRunParams))

        def qf_upscaler_run(self, _up: Any, rp_ptr: Any) -> int:
            seen["up_runs"] += 1
            rp = rp_ptr._obj
            n = 1 * 24 * int(rp.target_latent_t) * int(rp.target_latent_h) * int(rp.target_latent_w)
            buf = (ctypes.c_float * n).from_address(int(rp.latent_out))
            for i in range(n):
                buf[i] = 0.2
            return 0

        def qf_upscaler_destroy(self, _up: Any) -> int:
            seen["destroyed"] += 1
            return 0

        def qf_upscaler_estimate_vram(self, _p_ptr: Any, _out_est: Any) -> int:
            return 0

        def qf_upscaler_unload_vram(self, _up: Any, _tgt: int, out_freed: Any) -> int:
            if out_freed is not None:
                out_freed._obj.value = 0
            return 0

        def qf_upscaler_resident_vram_bytes(self, _up: Any, out_bytes: Any) -> int:
            if out_bytes is not None:
                out_bytes._obj.value = 0
            return 0

    class _FakeXfm:
        xfm = ctypes.c_void_p(0x5678)

        def _text_dim(self) -> int:
            return 64

        def __call__(
            self,
            x: torch.Tensor,
            *,
            encoder_hidden_states: torch.Tensor | None = None,
            timestep: float,
            return_dict: bool = False,
        ) -> tuple[torch.Tensor]:
            _ = timestep, return_dict
            assert encoder_hidden_states is not None, "Open-H3-Regenerate must forward encoder_hidden_states"
            seen.setdefault("enc_ctx_shapes", []).append(tuple(encoder_hidden_states.shape))
            seen["xfm_steps"] += 1
            return (torch.full_like(x, 0.1),)

    class _FakeVae:
        config = SimpleNamespace(pixel_norm_type="imagenet")

        def normalize_pixels(self, px_01: torch.Tensor) -> torch.Tensor:
            seen["norm_pixels_called"] = True
            return (px_01 - 0.5) / 0.25

        def encode(self, x_imnorm: torch.Tensor) -> SimpleNamespace:
            # Verify input entered ImageNet domain rather than raw [0,1] or [-1,1]
            assert float(x_imnorm.abs().max().item()) <= 3.0
            seen["encode_called"] = True
            return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: torch.ones((1, 24, 5, 16, 16))))

        def normalize_latents(self, z_raw: torch.Tensor) -> torch.Tensor:
            seen["norm_latents_called"] = True
            return (z_raw - 0.1) / 2.0

        def denormalize_latents(self, z_norm: torch.Tensor) -> torch.Tensor:
            seen["denorm_latents_called"] = True
            return z_norm * 2.0 + 0.1

        def decode(self, z_denorm: torch.Tensor, return_dict: bool = False) -> tuple[torch.Tensor]:
            _ = return_dict
            seen["decode_called"] = True
            seen["decode_z_in"] = z_denorm.detach().clone()
            return (torch.full((int(z_denorm.shape[0]), 3, int(z_denorm.shape[2]), 1080, 1920), 1.0, dtype=torch.float32),)

        def denormalize_pixels(self, sample_imnorm: torch.Tensor, *, clamp: bool = True) -> torch.Tensor:
            seen["denorm_pixels_called"] = True
            out = sample_imnorm * 0.25 + 0.5
            return out.clamp(0.0, 1.0) if clamp else out

    pipe_missing_models = ohr.load_openh3_regenerate_pipeline(
        variant="regenerate_2k",
        silence_audio_path=sil,
        upscale_model_path=up_weights,
        _lib=_MockOhrLib(),
    )
    with pytest.raises(RuntimeError, match="transformer and vae"):
        pipe_missing_models(lat)

    pipe_native = ohr.load_openh3_regenerate_pipeline(
        transformer=_FakeXfm(),
        vae=_FakeVae(),
        variant="regenerate_2k",
        silence_audio_path=sil,
        upscale_model_path=up_weights,
        _lib=_MockOhrLib(),
    )
    res_native = pipe_native(lat, target_resolution="1080p", refine_steps=3)
    assert res_native.frames is not None
    assert tuple(res_native.frames.shape) == (1, 3, 5, 1080, 1920)
    assert torch.allclose(res_native.frames, torch.full_like(res_native.frames, 0.75))
    assert seen["up_runs"] == 3 and seen["destroyed"] == 1 and seen["xfm_steps"] == 12  # 16->32->64->120 cascade
    assert seen["enc_ctx_shapes"] == [(1, 1, 64)] * 12
    assert seen.get("denorm_latents_called") and seen.get("denorm_pixels_called")
    assert torch.allclose(seen["decode_z_in"], res_native.latents * 2.0 + 0.1)
    assert res_native.roi_reset_verified is True and seen["roi"][-1][1] is None

    # Video-frames entry encodes with ImageNet VAE domain + forwards explicit prompt_embeds
    res_vf = pipe_native(
        video_frames=torch.full((5, 16, 16, 3), 0.75, dtype=torch.float32),
        prompt_embeds=torch.ones((1, 2, 64), dtype=torch.float32),
        target_resolution="1080p",
        refine_steps=2,
    )
    assert res_vf.frames is not None
    assert seen.get("norm_pixels_called") and seen.get("encode_called") and seen.get("norm_latents_called")
    assert seen["enc_ctx_shapes"][-8:] == [(1, 2, 64)] * 8

    # Auto-discovery: inherits transformer._lib first, else calls loader.load_lib()
    from quantfunc.native import loader

    mock_ohr_lib = _MockOhrLib()
    xfm_with_lib = _FakeXfm()
    xfm_with_lib._lib = mock_ohr_lib  # type: ignore[attr-defined]
    pipe_from_xfm = ohr.load_openh3_regenerate_pipeline(transformer=xfm_with_lib, vae=_FakeVae(), silence_audio_path=sil)
    assert pipe_from_xfm._lib is mock_ohr_lib

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(loader, "load_lib", lambda **_kw: mock_ohr_lib)
        pipe_auto = ohr.load_openh3_regenerate_pipeline(
            transformer=_FakeXfm(),
            vae=_FakeVae(),
            silence_audio_path=sil,
            upscale_model_path=up_weights,
        )
        assert pipe_auto._lib is mock_ohr_lib

    # 3. CR #4: examples/pssr_video_upscale.py calls export_av_mp4(result.frames, audio=None, output_path=..., fps=...)
    import quantfunc
    from quantfunc.pipelines import pssr as ppssr

    ex_calls: list[dict[str, Any]] = []
    out_mp4 = tmp_path / "pssr_example.mp4"

    class _MockExamplePipe:
        def __call__(self, frames: Any, **_c_kw: Any) -> SimpleNamespace:
            return SimpleNamespace(frames=frames, audio=None)

        def close(self) -> None:
            return None

    monkeypatch.setattr(ppssr, "load_pssr_pipeline", lambda *_a, **_kw: _MockExamplePipe())
    monkeypatch.setattr(
        quantfunc,
        "export_av_mp4",
        lambda frames, audio=None, output_path="out.mp4", **kw: ex_calls.append(
            {"frames": frames, "audio": audio, "output_path": output_path, **kw}
        ),
    )
    ex_path = Path(__file__).resolve().parent.parent / "examples" / "pssr_video_upscale.py"
    ex_ns = runpy.run_path(str(ex_path), run_name="test_pssr_example")
    ex_ns["main"](["--base-model", "base.safetensors", "--frames", "2", "--height", "64", "--width", "96", "--fps", "30", "--output", str(out_mp4)])
    assert len(ex_calls) == 1
    assert ex_calls[0]["audio"] is None
    assert ex_calls[0]["output_path"] == str(out_mp4)
    assert ex_calls[0]["fps"] == 30.0


def test_openh3_regen_real_h3_transformer_data_direction_and_bthwc_t4(tmp_path: Path) -> None:
    """Verify real QuantFuncMiniMaxH3Transformer3DModel gets data_direction=False and [B, 4, H, W, 3] is transposed."""
    from conftest import FakeQFLib, _FakeSym

    from quantfunc.core.checkpoint import PresetMetadata, bundled_preset_dir
    from quantfunc.core.config import EngineConfig
    from quantfunc.models.minimax_h3 import QuantFuncMiniMaxH3Transformer3DModel
    from quantfunc.native.handle import QFEngineHandle

    sil = tmp_path / "silence_audio_124f.safetensors"
    _write_safetensors_raw(
        sil,
        {"audio_latent": ("F32", [1, 124, 64], torch.zeros((1, 124, 64), dtype=torch.float32).numpy().tobytes())},
    )
    up_weights = tmp_path / "h3_3d_upscaler.safetensors"
    _write_safetensors_raw(up_weights, {"conv.weight": ("F32", [1, 1], b"\x00" * 4)})
    h3_weights = tmp_path / "h3_transformer.safetensors"
    _write_safetensors_raw(h3_weights, {"w": ("F32", [1, 1], b"\x00" * 4)})

    class _FakeH3OhrLib(FakeQFLib):
        def __init__(self) -> None:
            super().__init__(echo_scale=1.0, engine_version=(0, 0, 28))
            self.roi_calls: list[Any] = []
            self.qf_xfm_set_step_roi = _FakeSym(self._qf_xfm_set_step_roi)
            self.qf_xfm_set_sharp_branches = _FakeSym(lambda *_a: 0)
            self.qf_default_upscaler_create_params = _FakeSym(
                lambda: ohr.QFUpscalerCreateParams(struct_size=ctypes.sizeof(ohr.QFUpscalerCreateParams))
            )
            self.qf_upscaler_create = _FakeSym(self._qf_upscaler_create)
            self.qf_default_upscaler_run_params = _FakeSym(
                lambda: ohr.QFUpscalerRunParams(struct_size=ctypes.sizeof(ohr.QFUpscalerRunParams))
            )
            self.qf_upscaler_run = _FakeSym(self._qf_upscaler_run)
            self.qf_upscaler_destroy = _FakeSym(lambda _u: 0)
            self.qf_upscaler_estimate_vram = _FakeSym(lambda _p, _o: 0)
            self.qf_upscaler_unload_vram = _FakeSym(lambda _u, _t, _f: 0)
            self.qf_upscaler_resident_vram_bytes = _FakeSym(lambda _u, _o: 0)

        def qf_version(self) -> bytes:
            return b"0.0.28"

        def _qf_xfm_set_step_roi(self, xfm: Any, ptr: Any) -> int:
            self.roi_calls.append((xfm, ptr))
            return 0

        def _qf_upscaler_create(self, _p: Any, out_ptr: Any) -> int:
            out_ptr._obj.value = 0x9101
            return 0

        def _qf_upscaler_run(self, _up: Any, rp_ptr: Any) -> int:
            rp = rp_ptr._obj
            n = 1 * 24 * int(rp.target_latent_t) * int(rp.target_latent_h) * int(rp.target_latent_w)
            buf = (ctypes.c_float * n).from_address(int(rp.latent_out))
            for i in range(n):
                buf[i] = 1.0
            return 0

    fake_lib = _FakeH3OhrLib()
    handle = QFEngineHandle.create(
        fake_lib,
        weights_path=str(h3_weights),
        device_id=0,
        create_cfg={"model_arch": "minimax_h3"},
    )
    xfm = QuantFuncMiniMaxH3Transformer3DModel(
        handle=handle,
        config={
            "in_channels": 24,
            "patch_size": [1, 2, 2],
            "text_dim": 64,
            "default_fps": 24.0,
            "default_video_sigma_shift": 12.0,
            "default_audio_sigma_shift": 3.0,
            "audio_in_channels": 32,
            "audio_channels": 2,
            "frame_grid": {"base_frames": 5, "frame_stride": 17, "base_latent_t": 2, "latent_t_stride": 5},
        },
        preset=PresetMetadata.from_file(bundled_preset_dir("minimax_h3") / "preset.json"),
        engine_config=EngineConfig(model_arch="minimax_h3"),
        torch_dtype=torch.float32,
    )
    assert xfm._data_direction is True  # Default H3 model behavior must be overridden by data_direction=False

    encoded_shapes: list[tuple[int, ...]] = []

    class _CheckVae:
        config = SimpleNamespace(pixel_norm_type="imagenet")

        def normalize_pixels(self, px_01: torch.Tensor) -> torch.Tensor:
            encoded_shapes.append(tuple(px_01.shape))
            return px_01 * 2.0 - 1.0

        def encode(self, x: torch.Tensor) -> SimpleNamespace:
            encoded_shapes.append(tuple(x.shape))
            return SimpleNamespace(
                latent_dist=SimpleNamespace(mode=lambda: torch.ones((int(x.shape[0]), 24, 2, 16, 16)))
            )

        def normalize_latents(self, z: torch.Tensor) -> torch.Tensor:
            return z

        def denormalize_latents(self, z: torch.Tensor) -> torch.Tensor:
            return z

        def decode(self, z: torch.Tensor, return_dict: bool = False) -> tuple[torch.Tensor]:
            _ = return_dict
            return (torch.zeros((int(z.shape[0]), 3, int(z.shape[2]), 1080, 1920), dtype=torch.float32),)

        def denormalize_pixels(self, s: torch.Tensor, *, clamp: bool = True) -> torch.Tensor:
            _ = clamp
            return s

    pipe = ohr.load_openh3_regenerate_pipeline(
        transformer=xfm,
        vae=_CheckVae(),
        variant="regenerate_2k",
        silence_audio_path=sil,
        upscale_model_path=up_weights,
        _lib=fake_lib,
    )
    res = pipe(torch.ones((1, 24, 2, 16, 16), dtype=torch.float32), target_resolution="1080p", refine_steps=3)
    sigmas_seen = [float(step["sigma"]) for step in fake_lib.steps]
    assert len(sigmas_seen) == 12  # 3 steps x 4 uniform MultiDiffusion tiles on 1080p (34x60 patches)
    assert sigmas_seen == pytest.approx(
        [0.909375] * 4 + [6.0 / 7.0] * 4 + [2.0 / 3.0] * 4,
        rel=1e-6,
    )
    assert fake_lib.sessions[0]["num_steps"] == 3
    sess_opts = fake_lib.sessions[0]["options"]
    assert sess_opts["sample_sigmas"] == pytest.approx([0.909375, 6.0 / 7.0, 2.0 / 3.0, 0.0], rel=1e-6)
    assert sess_opts["sharp_strength"] == pytest.approx(1.0)
    assert sess_opts["video_cond_noise_aug"] == pytest.approx(0.999)
    assert sess_opts["hyperflow_endpoint_mode"] == "auto"
    assert sess_opts["freeze_clean_audio"] is True
    assert sess_opts["sparse"] == {"enabled": False}
    assert sess_opts["audio_dims"] == [1, 32, 2, 8]  # t_lat=2 -> 5f -> round(5/24*40)=8
    assert all(step["kind"] == "step_av" and step["audio_scale"] == pytest.approx(1.0) for step in fake_lib.steps)
    # Negative Euler integration step (s_next - s_cur < 0) shrinks unscaled upscaler mean
    from quantfunc.models.upscalers.h3_latent_upscaler import H3_LATENTS_MEAN, H3_LATENTS_STD

    expected_init_mean = float(
        (torch.tensor(H3_LATENTS_STD) + torch.tensor(H3_LATENTS_MEAN)).mean().item()
    )
    assert float(res.latents.mean().item()) < expected_init_mean
    assert res.frames is not None
    assert len(fake_lib.roi_calls) == 13  # 12 tile ROIs + final reset None
    assert fake_lib.roi_calls[0][0] == handle.xfm and fake_lib.roi_calls[-1][1] is None

    # Regression: 5D BTHWC with T=4 ([B=2, T=4, H=16, W=16, C=3]) MUST transpose to [2, 3, 4, 16, 16]
    encoded_shapes.clear()
    _ = pipe._encode_video_frames(torch.full((2, 4, 16, 16, 3), 0.5, dtype=torch.float32))
    assert encoded_shapes == [(2, 3, 4, 16, 16), (2, 3, 4, 16, 16)]

    # Control: 5D BCTHW with T=4 ([1, 3, 4, 16, 16]) stays [1, 3, 4, 16, 16]
    encoded_shapes.clear()
    _ = pipe._encode_video_frames(torch.full((1, 3, 4, 16, 16), 0.5, dtype=torch.float32))
    assert encoded_shapes == [(1, 3, 4, 16, 16), (1, 3, 4, 16, 16)]

    handle.destroy()


def test_openh3_regen_sigma0_noise_4k_odd_lat_and_last_error(tmp_path: Path) -> None:
    """Verify deterministic sigma_0 noising, 4K (135->136) session geometry with real H3 model, and qf_last_error()."""
    from conftest import FakeQFLib, _FakeSym

    from quantfunc.core.checkpoint import PresetMetadata, bundled_preset_dir
    from quantfunc.core.config import EngineConfig
    from quantfunc.models.minimax_h3 import QuantFuncMiniMaxH3Transformer3DModel
    from quantfunc.native.handle import QFEngineHandle

    sil = tmp_path / "silence_audio_124f.safetensors"
    _write_safetensors_raw(
        sil,
        {"audio_latent": ("F32", [1, 124, 64], torch.zeros((1, 124, 64), dtype=torch.float32).numpy().tobytes())},
    )
    up_weights = tmp_path / "h3_3d_upscaler.safetensors"
    _write_safetensors_raw(up_weights, {"conv.weight": ("F32", [1, 1], b"\x00" * 4)})
    h3_weights = tmp_path / "h3_transformer.safetensors"
    _write_safetensors_raw(h3_weights, {"w": ("F32", [1, 1], b"\x00" * 4)})
    sharp_weights = tmp_path / "sharp_100t.safetensors"
    _write_safetensors_raw(
        sharp_weights,
        {
            "transformer.transformer_blocks.0.adaln_proj.linear.curve_A.weight": ("F32", [1, 1], b"\x00" * 4),
            "transformer.transformer_blocks.0.adaln_proj.linear.curve_B.weight": ("F32", [1, 1], b"\x00" * 4),
        },
    )

    # 1. Deterministic sigma_0 noise scaling (cur_lat = (1 - s0) * up_lat + s0 * randn(seed))
    step_inputs: list[torch.Tensor] = []

    class _SigmaCaptureLib:
        _qf_engine_version = (0, 0, 28)

        def qf_version(self) -> bytes:
            return b"0.0.28"

        def qf_xfm_set_step_roi(self, _xfm: Any, _ptr: Any) -> int:
            return 0

        def qf_xfm_set_sharp_branches(self, *_a: Any) -> int:
            return 0

        def qf_default_upscaler_create_params(self) -> ohr.QFUpscalerCreateParams:
            return ohr.QFUpscalerCreateParams(struct_size=ctypes.sizeof(ohr.QFUpscalerCreateParams))

        def qf_upscaler_create(self, _p: Any, out_ptr: Any) -> int:
            out_ptr._obj.value = 0x9201
            return 0

        def qf_default_upscaler_run_params(self) -> ohr.QFUpscalerRunParams:
            return ohr.QFUpscalerRunParams(struct_size=ctypes.sizeof(ohr.QFUpscalerRunParams))

        def qf_upscaler_run(self, _up: Any, rp_ptr: Any) -> int:
            rp = rp_ptr._obj
            seen_upscaler_streams.append(int(rp.producer_stream))
            n = int(rp.in_dims[0]) * int(rp.in_dims[1]) * int(rp.target_latent_t) * int(rp.target_latent_h) * int(rp.target_latent_w)
            fill = torch.full((n,), 0.25, dtype=torch.float32)
            ctypes.memmove(int(rp.latent_out), int(fill.data_ptr()), n * 4)
            return 0

        def qf_upscaler_destroy(self, _up: Any) -> int:
            return 0

        def qf_upscaler_estimate_vram(self, _p: Any, _o: Any) -> int:
            return 0

        def qf_upscaler_unload_vram(self, _u: Any, _t: int, _f: Any) -> int:
            return 0

        def qf_upscaler_resident_vram_bytes(self, _u: Any, _o: Any) -> int:
            return 0

    class _CaptureXfm:
        xfm = ctypes.c_void_p(0x5555)

        def _text_dim(self) -> int:
            return 64

        def __call__(self, x: torch.Tensor, **kwargs: Any) -> tuple[torch.Tensor]:
            _ = kwargs
            step_inputs.append(x.detach().clone())
            return (torch.zeros_like(x),)

    class _SimpleVae:
        def denormalize_latents(self, z: torch.Tensor) -> torch.Tensor:
            return z

        def decode(self, z: torch.Tensor, return_dict: bool = False) -> tuple[torch.Tensor]:
            _ = return_dict
            return (torch.zeros((int(z.shape[0]), 3, int(z.shape[2]), 2176, 3840), dtype=torch.float32),)

        def denormalize_pixels(self, s: torch.Tensor, *, clamp: bool = True) -> torch.Tensor:
            return s.clamp(0.0, 1.0) if clamp else s

    seen_upscaler_streams: list[int] = []
    pipe_noise = ohr.load_openh3_regenerate_pipeline(
        transformer=_CaptureXfm(),
        vae=_SimpleVae(),
        variant="regenerate_2k",
        silence_audio_path=sil,
        upscale_model_path=up_weights,
        _lib=_SigmaCaptureLib(),
    )
    lat_1080 = torch.ones((1, 24, 2, 16, 16), dtype=torch.float32)
    pipe_noise(lat_1080, target_resolution="1080p", refine_steps=3, seed=42)
    assert seen_upscaler_streams[-1] == 0
    step0_seed42_a = step_inputs[0]
    step_inputs.clear()
    pipe_noise(lat_1080, target_resolution="1080p", refine_steps=3, seed=42)
    step0_seed42_b = step_inputs[0]
    step_inputs.clear()
    pipe_noise(lat_1080, target_resolution="1080p", refine_steps=3, seed=99)
    step0_seed99 = step_inputs[0]

    # CPU-safe CUDA default stream sentinel (cuda_stream == 0 -> 1) + real CUDA test when GPU present
    from types import SimpleNamespace

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: True)
        mp.setattr(torch.cuda, "current_stream", lambda _d=None: SimpleNamespace(cuda_stream=0))
        mp.setattr(torch.Tensor, "is_cuda", property(lambda _self: True))
        pipe_noise(lat_1080, target_resolution="1080p", refine_steps=3, seed=42)
    assert seen_upscaler_streams[-1] == 1
    if torch.cuda.is_available():
        with torch.cuda.stream(torch.cuda.default_stream()):
            orig_empty_d = torch.empty
            with pytest.MonkeyPatch.context() as mp:
                # Host-readable mock _SigmaCaptureLib memmove needs CPU-backed up_lat while testing CUDA input stream
                mp.setattr(
                    torch,
                    "empty",
                    lambda *a, **kw: orig_empty_d(
                        *a,
                        **{**kw, "device": torch.device("cpu")}
                        if isinstance(kw.get("device"), torch.device) and kw["device"].type == "cuda"
                        else kw,
                    ),
                )
                pipe_noise(lat_1080.to("cuda:0"), target_resolution="1080p", refine_steps=3, seed=42)
        assert seen_upscaler_streams[-1] == 1

    from quantfunc.models.upscalers.h3_latent_upscaler import H3_LATENTS_MEAN, H3_LATENTS_STD

    s0 = ohr.build_openh3_regen_sigmas("regenerate_2k", 3)[0]
    m_v = torch.tensor(H3_LATENTS_MEAN, dtype=torch.float32).view(1, 24, 1, 1, 1)
    s_v = torch.tensor(H3_LATENTS_STD, dtype=torch.float32).view(1, 24, 1, 1, 1)
    up_unscaled = 0.25 * s_v + m_v
    full_shape_1080 = (1, 24, 2, 68, 120)
    exp_noise_42 = torch.randn(full_shape_1080, generator=torch.Generator(device="cpu").manual_seed(42), dtype=torch.float32)[:, :, :, :64, :64]
    exp_cur0_42 = (1.0 - s0) * up_unscaled + s0 * exp_noise_42
    exp_noise_99 = torch.randn(full_shape_1080, generator=torch.Generator(device="cpu").manual_seed(99), dtype=torch.float32)[:, :, :, :64, :64]
    exp_cur0_99 = (1.0 - s0) * up_unscaled + s0 * exp_noise_99
    assert tuple(step0_seed42_a.shape) == (1, 24, 2, 64, 64)
    assert torch.allclose(step0_seed42_a, exp_cur0_42, atol=1e-6)
    assert torch.equal(step0_seed42_a, step0_seed42_b)
    assert torch.allclose(step0_seed99, exp_cur0_99, atol=1e-6)
    assert not torch.allclose(step0_seed42_a, step0_seed99)

    # 2. 4K (3840x2160 -> lat_h=135 odd -> pad_h=1 -> 136) session geometry via real QuantFuncMiniMaxH3Transformer3DModel
    class _Fake4KH3Lib(FakeQFLib):
        def __init__(self) -> None:
            super().__init__(echo_scale=1.0, engine_version=(0, 0, 28))
            self.roi_records: list[tuple[Any, tuple[int, int, int, int] | None]] = []
            self.qf_xfm_set_step_roi = _FakeSym(self._qf_xfm_set_step_roi)
            self.qf_xfm_set_sharp_branches = _FakeSym(lambda *_a: 0)
            self.qf_default_upscaler_create_params = _FakeSym(
                lambda: ohr.QFUpscalerCreateParams(struct_size=ctypes.sizeof(ohr.QFUpscalerCreateParams))
            )
            self.qf_upscaler_create = _FakeSym(self._qf_upscaler_create)
            self.qf_default_upscaler_run_params = _FakeSym(
                lambda: ohr.QFUpscalerRunParams(struct_size=ctypes.sizeof(ohr.QFUpscalerRunParams))
            )
            self.qf_upscaler_run = _FakeSym(self._qf_upscaler_run)
            self.qf_upscaler_destroy = _FakeSym(lambda _u: 0)
            self.qf_upscaler_estimate_vram = _FakeSym(lambda _p, _o: 0)
            self.qf_upscaler_unload_vram = _FakeSym(lambda _u, _t, _f: 0)
            self.qf_upscaler_resident_vram_bytes = _FakeSym(lambda _u, _o: 0)

        def qf_version(self) -> bytes:
            return b"0.0.28"

        def _qf_xfm_session_begin(self, xfm_p: Any, params_ptr: Any, out_sess_ptr: Any) -> int:
            params = params_ptr._obj
            if (int(params.height) // 16) % 2 != 0 or (int(params.width) // 16) % 2 != 0:
                return self._fail(1, "QF:MHP_PATCH odd latent geometry rejected")
            return super()._qf_xfm_session_begin(xfm_p, params_ptr, out_sess_ptr)

        def _qf_xfm_set_step_roi(self, xfm_p: Any, ptr: Any) -> int:
            if not ptr:
                self.roi_records.append((xfm_p, None))
            else:
                r = ptr._obj
                self.roi_records.append(
                    (xfm_p, (int(r.target_patch_y0), int(r.target_patch_x0), int(r.target_full_ph), int(r.target_full_pw)))
                )
            return 0

        def _qf_upscaler_create(self, _p: Any, out_ptr: Any) -> int:
            out_ptr._obj.value = 0x9301
            return 0

        def _qf_upscaler_run(self, _up: Any, rp_ptr: Any) -> int:
            rp = rp_ptr._obj
            n = 1 * 24 * int(rp.target_latent_t) * int(rp.target_latent_h) * int(rp.target_latent_w)
            fill = torch.full((n,), 0.25, dtype=torch.float32)
            ctypes.memmove(int(rp.latent_out), int(fill.data_ptr()), n * 4)
            return 0

    fake_4k_lib = _Fake4KH3Lib()
    handle_4k = QFEngineHandle.create(
        fake_4k_lib,
        weights_path=str(h3_weights),
        device_id=0,
        create_cfg={"model_arch": "minimax_h3"},
    )
    xfm_4k = QuantFuncMiniMaxH3Transformer3DModel(
        handle=handle_4k,
        config={
            "in_channels": 24,
            "patch_size": [1, 2, 2],
            "text_dim": 64,
            "default_fps": 24.0,
            "default_video_sigma_shift": 12.0,
            "default_audio_sigma_shift": 3.0,
            "audio_in_channels": 32,
            "audio_channels": 2,
            "frame_grid": {"base_frames": 5, "frame_stride": 17, "base_latent_t": 2, "latent_t_stride": 5},
        },
        preset=PresetMetadata.from_file(bundled_preset_dir("minimax_h3") / "preset.json"),
        engine_config=EngineConfig(model_arch="minimax_h3"),
        torch_dtype=torch.float32,
    )
    try:
        # Deliberately omit _lib to confirm fallback inheritance from transformer._handle.lib
        pipe_4k = ohr.load_openh3_regenerate_pipeline(
            transformer=xfm_4k,
            vae=_SimpleVae(),
            variant="regenerate_2k",
            silence_audio_path=sil,
            upscale_model_path=up_weights,
        )
        res_4k = pipe_4k(torch.ones((1, 24, 2, 16, 30), dtype=torch.float32), target_resolution="4k", refine_steps=3, seed=77)
        assert len(fake_4k_lib.sessions) == 1
        assert fake_4k_lib.sessions[0]["width"] == 1024
        assert fake_4k_lib.sessions[0]["height"] == 1024
        assert fake_4k_lib.sessions[0]["num_steps"] == 3
        expected_tile_rois = [
            (handle_4k.xfm, (py0, px0, 68, 120))
            for py0 in (0, 18, 36)
            for px0 in (0, 22, 44, 66, 88)
        ]
        assert len(fake_4k_lib.roi_records) == 46  # 3 steps x 15 tiles + final reset None
        assert fake_4k_lib.roi_records[:15] == expected_tile_rois
        assert fake_4k_lib.roi_records[-1] == (handle_4k.xfm, None)
        assert tuple(res_4k.latents.shape) == (1, 24, 2, 135, 240)
        assert tuple(res_4k.frames.shape) == (1, 3, 2, 2160, 3840)

        # tile_mode="full" uses single full padded canvas 3840x2176 (136*16, never unpadded 2160)
        fake_4k_lib.sessions.clear()
        fake_4k_lib.roi_records.clear()
        res_4k_full = pipe_4k(
            torch.ones((1, 24, 2, 16, 30), dtype=torch.float32),
            target_resolution="4k",
            refine_steps=3,
            tile_mode="full",
            seed=77,
        )
        assert len(fake_4k_lib.sessions) == 1
        assert fake_4k_lib.sessions[0]["width"] == 3840
        assert fake_4k_lib.sessions[0]["height"] == 2176
        assert fake_4k_lib.sessions[0]["num_steps"] == 3
        # Single-tile path clears ROI via set_roi(None) on each step + finally reset (matches ComfyUI).
        assert fake_4k_lib.roi_records == [
            (handle_4k.xfm, None),
            (handle_4k.xfm, None),
            (handle_4k.xfm, None),
            (handle_4k.xfm, None),
        ]
        assert tuple(res_4k_full.latents.shape) == (1, 24, 2, 135, 240)
    finally:
        handle_4k.destroy()

    # 3. qf_last_error() propagation on direct qf_xfm_set_step_roi & qf_xfm_set_sharp_branches + mock without qf_last_error
    class _FailRoiLib(_SigmaCaptureLib):
        def qf_last_error(self) -> bytes:
            return b"MH_ROI_OOB: bad tile bounds"

        def qf_xfm_set_step_roi(self, _xfm: Any, ptr: Any) -> int:
            return 1 if ptr is not None else 0

    pipe_roi_err = ohr.load_openh3_regenerate_pipeline(
        transformer=_CaptureXfm(),
        vae=_SimpleVae(),
        variant="regenerate_2k",
        silence_audio_path=sil,
        upscale_model_path=up_weights,
        _lib=_FailRoiLib(),
    )
    with pytest.raises(RuntimeError, match=r"qf_xfm_set_step_roi failed with status 1: MH_ROI_OOB: bad tile bounds"):
        pipe_roi_err(lat_1080, target_resolution="1080p", refine_steps=2)

    class _CleanNoErrLib(_SigmaCaptureLib):
        def qf_xfm_set_step_roi(self, _xfm: Any, ptr: Any) -> int:
            return 1 if ptr is not None else 0

    pipe_no_err = ohr.load_openh3_regenerate_pipeline(
        transformer=_CaptureXfm(),
        vae=_SimpleVae(),
        variant="regenerate_2k",
        silence_audio_path=sil,
        upscale_model_path=up_weights,
        _lib=_CleanNoErrLib(),
    )
    with pytest.raises(RuntimeError, match=r"^qf_xfm_set_step_roi failed with status 1$"):
        pipe_no_err(lat_1080, target_resolution="1080p", refine_steps=2)

    class _FailSharpLib(_SigmaCaptureLib):
        def qf_last_error(self) -> bytes:
            return b"SHARP_BAD: invalid curve"

        def qf_xfm_set_sharp_branches(self, *_a: Any) -> int:
            return 2

    pipe_sharp_err = ohr.load_openh3_regenerate_pipeline(
        transformer=_CaptureXfm(),
        vae=_SimpleVae(),
        variant="regenerate_2k",
        silence_audio_path=sil,
        upscale_model_path=up_weights,
        sharp_model_path=sharp_weights,
        _lib=_FailSharpLib(),
    )
    with pytest.raises(RuntimeError, match=r"qf_xfm_set_sharp_branches failed with status 2: SHARP_BAD: invalid curve"):
        pipe_sharp_err(lat_1080, target_resolution="1080p", refine_steps=2)


def test_engine_handle_set_sharp_branches_and_step_roi_require_live_xfm(tmp_path: Path) -> None:
    """Verify QFEngineHandle/RankPinnedEngineHandle forward live xfm to #72/#73 and fail closed when closed."""
    from conftest import FakeQFLib, _FakeSym

    from quantfunc.core.checkpoint import PresetMetadata, bundled_preset_dir
    from quantfunc.core.config import EngineConfig
    from quantfunc.models.minimax_h3 import QuantFuncMiniMaxH3Transformer3DModel
    from quantfunc.native.capi import QF_ERR_INVALID_ARG, QFStepRoi
    from quantfunc.native.errors import InvalidArgError, UnsupportedError
    from quantfunc.native.handle import QFEngineHandle, RankPinnedEngineHandle

    def _ptr_val(ptr: Any) -> int:
        if ptr is None:
            return 0
        return int(getattr(ptr, "value", ptr) or 0)

    sil = tmp_path / "silence_audio_124f.safetensors"
    _write_safetensors_raw(
        sil,
        {"audio_latent": ("F32", [1, 124, 64], torch.zeros((1, 124, 64), dtype=torch.float32).numpy().tobytes())},
    )
    up_weights = tmp_path / "h3_3d_upscaler.safetensors"
    _write_safetensors_raw(up_weights, {"conv.weight": ("F32", [1, 1], b"\x00" * 4)})
    h3_weights = tmp_path / "h3_transformer.safetensors"
    _write_safetensors_raw(h3_weights, {"w": ("F32", [1, 1], b"\x00" * 4)})
    sharp_weights = tmp_path / "sharp_100t.safetensors"
    _write_safetensors_raw(
        sharp_weights,
        {
            "transformer.transformer_blocks.0.adaln_proj.linear.curve_A.weight": ("F32", [1, 1], b"\x00" * 4),
            "transformer.transformer_blocks.0.adaln_proj.linear.curve_B.weight": ("F32", [1, 1], b"\x00" * 4),
        },
    )
    curve_bin = tmp_path / "lms_curve.bin"
    curve_bin.write_bytes(struct.pack("<16f", *[float(i) * 0.1 for i in range(16)]))

    class _StrictSharpRoiLib(FakeQFLib):
        def __init__(self) -> None:
            super().__init__(echo_scale=1.0, engine_version=(0, 0, 28))
            self.sharp_calls: list[dict[str, Any]] = []
            self.roi_calls: list[dict[str, Any]] = []
            self.fail_sharp: bool = False
            self.fail_roi: bool = False
            self.qf_xfm_set_sharp_branches = _FakeSym(self._qf_xfm_set_sharp_branches)
            self.qf_xfm_set_step_roi = _FakeSym(self._qf_xfm_set_step_roi)
            self.qf_default_upscaler_create_params = _FakeSym(
                lambda: ohr.QFUpscalerCreateParams(struct_size=ctypes.sizeof(ohr.QFUpscalerCreateParams))
            )
            self.qf_upscaler_create = _FakeSym(self._qf_upscaler_create)
            self.qf_default_upscaler_run_params = _FakeSym(
                lambda: ohr.QFUpscalerRunParams(struct_size=ctypes.sizeof(ohr.QFUpscalerRunParams))
            )
            self.qf_upscaler_run = _FakeSym(self._qf_upscaler_run)
            self.qf_upscaler_destroy = _FakeSym(lambda _u: 0)
            self.qf_upscaler_estimate_vram = _FakeSym(lambda _p, _o: 0)
            self.qf_upscaler_unload_vram = _FakeSym(lambda _u, _t, _f: 0)
            self.qf_upscaler_resident_vram_bytes = _FakeSym(lambda _u, _o: 0)

        def qf_version(self) -> bytes:
            return b"0.0.28"

        def _qf_xfm_set_sharp_branches(self, xfm: Any, sharp_p: Any, curve_p: Any, strength: Any) -> int:
            if _ptr_val(xfm) == 0:
                return self._fail(QF_ERR_INVALID_ARG, "QF:CA_SHRP_ARG: null xfm")
            if self.fail_sharp:
                return self._fail(QF_ERR_INVALID_ARG, "QF:CA_SHRP_ARG: injected failure")
            val = float(getattr(strength, "value", strength))
            self.sharp_calls.append(
                {
                    "xfm_raw": xfm,
                    "xfm_val": _ptr_val(xfm),
                    "sharp_path": sharp_p,
                    "curve_path": curve_p,
                    "strength": val,
                }
            )
            return self._ok()

        def _qf_xfm_set_step_roi(self, xfm: Any, ptr: Any) -> int:
            if _ptr_val(xfm) == 0:
                return self._fail(QF_ERR_INVALID_ARG, "QF:CA_ROI_ARG: null xfm")
            if self.fail_roi:
                return self._fail(QF_ERR_INVALID_ARG, "QF:CA_ROI_ARG: injected failure")
            roi_obj = ptr._obj if ptr else None
            self.roi_calls.append(
                {
                    "xfm_raw": xfm,
                    "xfm_val": _ptr_val(xfm),
                    "roi": (
                        int(roi_obj.target_patch_y0),
                        int(roi_obj.target_patch_x0),
                        int(roi_obj.target_full_ph),
                        int(roi_obj.target_full_pw),
                    )
                    if roi_obj is not None
                    else None,
                }
            )
            return self._ok()

        def _qf_upscaler_create(self, _p: Any, out_ptr: Any) -> int:
            out_ptr._obj.value = 0x9201
            return 0

        def _qf_upscaler_run(self, _up: Any, rp_ptr: Any) -> int:
            rp = rp_ptr._obj
            n = 1 * 24 * int(rp.target_latent_t) * int(rp.target_latent_h) * int(rp.target_latent_w)
            buf = (ctypes.c_float * n).from_address(int(rp.latent_out))
            for i in range(n):
                buf[i] = 1.0
            return 0

    strict_lib = _StrictSharpRoiLib()
    handle = QFEngineHandle.create(
        strict_lib,
        weights_path=str(h3_weights),
        device_id=0,
        create_cfg={"model_arch": "minimax_h3"},
    )
    live_xfm_val = _ptr_val(handle.xfm)
    assert live_xfm_val != 0

    # 1. Direct QFEngineHandle.set_sharp_branches & set_step_roi forward exact non-null live handle.xfm
    handle.set_sharp_branches(sharp_weights, curve_bin, 0.75)
    roi = QFStepRoi(target_patch_y0=1, target_patch_x0=2, target_full_ph=68, target_full_pw=120)
    handle.set_step_roi(roi)
    handle.set_step_roi(None)

    assert len(strict_lib.sharp_calls) == 1
    assert strict_lib.sharp_calls[0]["xfm_raw"] == handle.xfm
    assert strict_lib.sharp_calls[0]["xfm_val"] == live_xfm_val
    assert strict_lib.sharp_calls[0]["sharp_path"] == os.fsencode(sharp_weights)
    assert strict_lib.sharp_calls[0]["curve_path"] == os.fsencode(curve_bin)
    assert strict_lib.sharp_calls[0]["strength"] == pytest.approx(0.75)

    assert roi.struct_size == ctypes.sizeof(QFStepRoi)
    assert len(strict_lib.roi_calls) == 2
    assert strict_lib.roi_calls[0]["xfm_raw"] == handle.xfm
    assert strict_lib.roi_calls[0]["xfm_val"] == live_xfm_val
    assert strict_lib.roi_calls[0]["roi"] == (1, 2, 68, 120)
    assert strict_lib.roi_calls[1]["xfm_raw"] == handle.xfm
    assert strict_lib.roi_calls[1]["xfm_val"] == live_xfm_val
    assert strict_lib.roi_calls[1]["roi"] is None

    # Error propagation on non-zero C-API return status
    strict_lib.fail_sharp = True
    with pytest.raises(InvalidArgError, match=r"QF:CA_SHRP_ARG"):
        handle.set_sharp_branches(sharp_weights, None, 1.0)
    strict_lib.fail_sharp = False
    strict_lib.fail_roi = True
    with pytest.raises(InvalidArgError, match=r"QF:CA_ROI_ARG"):
        handle.set_step_roi(roi)
    strict_lib.fail_roi = False

    # 2. End-to-end pipeline with real QFEngineHandle + QuantFuncMiniMaxH3Transformer3DModel
    strict_lib.sharp_calls.clear()
    strict_lib.roi_calls.clear()

    class _SimpleRegenVae:
        config = SimpleNamespace(pixel_norm_type="imagenet")

        def normalize_pixels(self, px_01: torch.Tensor) -> torch.Tensor:
            return px_01 * 2.0 - 1.0

        def denormalize_latents(self, z: torch.Tensor) -> torch.Tensor:
            return z

        def decode(self, z: torch.Tensor, return_dict: bool = False) -> tuple[torch.Tensor]:
            _ = return_dict
            return (torch.zeros((int(z.shape[0]), 3, int(z.shape[2]), 1080, 1920), dtype=torch.float32),)

        def denormalize_pixels(self, s: torch.Tensor, *, clamp: bool = True) -> torch.Tensor:
            _ = clamp
            return s

    xfm = QuantFuncMiniMaxH3Transformer3DModel(
        handle=handle,
        config={
            "in_channels": 24,
            "patch_size": [1, 2, 2],
            "text_dim": 64,
            "default_fps": 24.0,
            "default_video_sigma_shift": 12.0,
            "default_audio_sigma_shift": 3.0,
            "audio_in_channels": 32,
            "audio_channels": 2,
            "frame_grid": {"base_frames": 5, "frame_stride": 17, "base_latent_t": 2, "latent_t_stride": 5},
        },
        preset=PresetMetadata.from_file(bundled_preset_dir("minimax_h3") / "preset.json"),
        engine_config=EngineConfig(model_arch="minimax_h3"),
        torch_dtype=torch.float32,
    )
    pipe = ohr.load_openh3_regenerate_pipeline(
        transformer=xfm,
        vae=_SimpleRegenVae(),
        variant="regenerate_2k",
        upscale_model_path=up_weights,
        sharp_model_path=sharp_weights,
        sharp_curve_path=curve_bin,
        silence_audio_path=sil,
        _lib=strict_lib,
    )
    res = pipe(
        torch.ones((1, 24, 2, 16, 16), dtype=torch.float32),
        target_resolution="1080p",
        refine_steps=3,
        sharp_strength=0.6,
    )
    assert res.frames is not None
    assert len(strict_lib.sharp_calls) == 2
    assert strict_lib.sharp_calls[0]["xfm_raw"] == handle.xfm
    assert strict_lib.sharp_calls[0]["xfm_val"] == live_xfm_val
    assert strict_lib.sharp_calls[0]["strength"] == pytest.approx(0.6)
    assert strict_lib.sharp_calls[1]["xfm_raw"] == handle.xfm
    assert strict_lib.sharp_calls[1]["sharp_path"] is None
    assert strict_lib.sharp_calls[1]["curve_path"] is None
    assert strict_lib.sharp_calls[1]["strength"] == pytest.approx(0.0)
    assert len(strict_lib.roi_calls) == 13  # 3 steps x 4 tiles + final reset None
    assert strict_lib.roi_calls[0]["xfm_raw"] == handle.xfm and strict_lib.roi_calls[0]["roi"] is not None
    assert strict_lib.roi_calls[-1]["xfm_raw"] == handle.xfm and strict_lib.roi_calls[-1]["roi"] is None

    # 2b. sharp_bank_ leak protection: sharp_model_path=None proactively clears; upscaler exception still clears
    strict_lib.sharp_calls.clear()
    pipe_no_sharp = ohr.load_openh3_regenerate_pipeline(
        transformer=xfm,
        vae=_SimpleRegenVae(),
        variant="regenerate_2k",
        upscale_model_path=up_weights,
        silence_audio_path=sil,
        _lib=strict_lib,
    )
    pipe_no_sharp(torch.ones((1, 24, 2, 16, 16), dtype=torch.float32), target_resolution="1080p", refine_steps=1, tile_mode="full")
    assert len(strict_lib.sharp_calls) == 1
    assert strict_lib.sharp_calls[0]["sharp_path"] is None
    assert strict_lib.sharp_calls[0]["curve_path"] is None
    assert strict_lib.sharp_calls[0]["strength"] == pytest.approx(0.0)

    strict_lib.sharp_calls.clear()
    orig_strict_up_run = strict_lib.qf_upscaler_run._fn

    def _boom_up_run(*_a: Any) -> int:
        raise RuntimeError("injected upscaler boom")

    strict_lib.qf_upscaler_run._fn = _boom_up_run
    try:
        with pytest.raises(RuntimeError, match="injected upscaler boom"):
            pipe(
                torch.ones((1, 24, 2, 16, 16), dtype=torch.float32),
                target_resolution="1080p",
                refine_steps=1,
                sharp_strength=0.6,
            )
    finally:
        strict_lib.qf_upscaler_run._fn = orig_strict_up_run
    assert len(strict_lib.sharp_calls) == 2
    assert strict_lib.sharp_calls[0]["strength"] == pytest.approx(0.6)
    assert strict_lib.sharp_calls[1]["sharp_path"] is None
    assert strict_lib.sharp_calls[1]["strength"] == pytest.approx(0.0)

    # 3. Closed QFEngineHandle fails closed on set_sharp_branches, set_step_roi, and pipeline sharp execution
    handle.destroy()
    assert handle.xfm is None
    with pytest.raises(RuntimeError, match="no live native transformer handle"):
        handle.set_sharp_branches(sharp_weights, None, 1.0)
    with pytest.raises(RuntimeError, match="no live native transformer handle"):
        handle.set_step_roi(roi)
    with pytest.raises(RuntimeError, match="no live native transformer handle"):
        handle.set_step_roi(None)
    with pytest.raises(RuntimeError, match="no live native transformer handle"):
        pipe(
            torch.ones((1, 24, 2, 16, 16), dtype=torch.float32),
            target_resolution="1080p",
            refine_steps=3,
        )

    # 4. Multi-GPU RankPinnedEngineHandle inherits _require_live returning live xfm and fails closed when closed
    xfm_mg = QuantFuncMiniMaxH3Transformer3DModel.from_pretrained(
        h3_weights,
        lib=strict_lib,
        torch_dtype=torch.float32,
        parallel={"devices": [0, 1], "strategy": "cfg_parallel"},
    )
    try:
        assert xfm_mg._handle is not None
        mg_xfm_val = _ptr_val(xfm_mg._handle.xfm)
        assert mg_xfm_val != 0
        view0 = xfm_mg.create_rank_pinned_view(0)
        view1 = xfm_mg.create_rank_pinned_view(1)
        assert isinstance(view0._handle, RankPinnedEngineHandle)
        assert isinstance(view1._handle, RankPinnedEngineHandle)
        strict_lib.sharp_calls.clear()
        strict_lib.roi_calls.clear()
        view0._handle.set_sharp_branches(sharp_weights, None, 0.5)
        view0._handle.set_step_roi(roi)
        assert strict_lib.sharp_calls[-1]["xfm_val"] == mg_xfm_val
        assert strict_lib.roi_calls[-1]["xfm_val"] == mg_xfm_val

        view0.close()
        with pytest.raises(RuntimeError, match="parent native transformer handle is closed"):
            view0._handle.set_sharp_branches(sharp_weights, None, 0.5)
        with pytest.raises(RuntimeError, match="parent native transformer handle is closed"):
            view0._handle.set_step_roi(roi)
    finally:
        xfm_mg.close()

    with pytest.raises(RuntimeError, match="parent native transformer handle is closed"):
        view1._handle.set_sharp_branches(sharp_weights, None, 0.5)
    with pytest.raises(RuntimeError, match="parent native transformer handle is closed"):
        view1._handle.set_step_roi(None)

    # 5. Missing #72 / #73 C-API symbols raise UnsupportedError on live QFEngineHandle
    no_ext_lib = FakeQFLib(engine_version=(0, 0, 28))
    h_no_ext = QFEngineHandle.create(
        no_ext_lib,
        weights_path=str(h3_weights),
        device_id=0,
        create_cfg={"model_arch": "minimax_h3"},
    )
    try:
        with pytest.raises(UnsupportedError, match="qf_xfm_set_sharp_branches"):
            h_no_ext.set_sharp_branches(sharp_weights, None, 1.0)
        with pytest.raises(UnsupportedError, match="qf_xfm_set_step_roi"):
            h_no_ext.set_step_roi(roi)
    finally:
        h_no_ext.destroy()


def test_openh3_regen_cpu_latents_stage_to_cuda_and_prevent_k_rt_15(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Open-H3-Regenerate stages CPU latents/prompts onto CUDA so qf_xfm_step sees cuda:0 pointers."""
    from conftest import FakeQFLib, _FakeSym

    from quantfunc.core.checkpoint import PresetMetadata, bundled_preset_dir
    from quantfunc.core.config import EngineConfig
    from quantfunc.models.base import QuantFuncBaseTransformer
    from quantfunc.models.minimax_h3 import QuantFuncMiniMaxH3Transformer3DModel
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

    def _patched_ones(*args: Any, **kwargs: Any) -> Any:
        kw = dict(kwargs)
        d = kw.get("device")
        d_obj = torch.device(d) if isinstance(d, str | torch.device) else None
        if d_obj is not None and d_obj.type == "cuda":
            kw["device"] = "cpu"
            return _FakeCudaTensor._wrap(orig_ones(*args, **kw))
        return orig_ones(*args, **kwargs)

    def _patched_arange(*args: Any, **kwargs: Any) -> Any:
        kw = dict(kwargs)
        d = kw.get("device")
        d_obj = torch.device(d) if isinstance(d, str | torch.device) else None
        if d_obj is not None and d_obj.type == "cuda":
            kw["device"] = "cpu"
            return _FakeCudaTensor._wrap(orig_arange(*args, **kw))
        return orig_arange(*args, **kwargs)

    def _patched_tensor(*args: Any, **kwargs: Any) -> Any:
        kw = dict(kwargs)
        d = kw.get("device")
        d_obj = torch.device(d) if isinstance(d, str | torch.device) else None
        if d_obj is not None and d_obj.type == "cuda":
            kw["device"] = "cpu"
            return _FakeCudaTensor._wrap(orig_tensor(*args, **kw))
        return orig_tensor(*args, **kwargs)

    orig_ones = torch.ones
    orig_arange = torch.arange
    orig_tensor = torch.tensor
    _FakeCudaTensor.to = _patched_to  # type: ignore[method-assign]

    sil = tmp_path / "silence_audio_124f.safetensors"
    _write_safetensors_raw(
        sil,
        {"audio_latent": ("F32", [1, 124, 64], torch.zeros((1, 124, 64), dtype=torch.float32).numpy().tobytes())},
    )
    up_weights = tmp_path / "h3_3d_upscaler.safetensors"
    _write_safetensors_raw(up_weights, {"conv.weight": ("F32", [1, 1], b"\x00" * 4)})
    h3_weights = tmp_path / "h3_transformer.safetensors"
    _write_safetensors_raw(h3_weights, {"w": ("F32", [1, 1], b"\x00" * 4)})

    class _CudaStageCaptureLib(FakeQFLib):
        def __init__(self) -> None:
            super().__init__(echo_scale=1.0, engine_version=(0, 0, 28))
            self.up_runs: list[dict[str, Any]] = []
            self.qf_xfm_set_step_roi = _FakeSym(lambda _x, _p: 0)
            self.qf_xfm_set_sharp_branches = _FakeSym(lambda *_a: 0)
            self.qf_default_upscaler_create_params = _FakeSym(
                lambda: ohr.QFUpscalerCreateParams(struct_size=ctypes.sizeof(ohr.QFUpscalerCreateParams))
            )
            self.qf_upscaler_create = _FakeSym(self._qf_upscaler_create)
            self.qf_default_upscaler_run_params = _FakeSym(
                lambda: ohr.QFUpscalerRunParams(struct_size=ctypes.sizeof(ohr.QFUpscalerRunParams))
            )
            self.qf_upscaler_run = _FakeSym(self._qf_upscaler_run)
            self.qf_upscaler_destroy = _FakeSym(lambda _u: 0)
            self.qf_upscaler_estimate_vram = _FakeSym(lambda _p, _o: 0)
            self.qf_upscaler_unload_vram = _FakeSym(lambda _u, _t, _f: 0)
            self.qf_upscaler_resident_vram_bytes = _FakeSym(lambda _u, _o: 0)

        def qf_version(self) -> bytes:
            return b"0.0.28"

        def _qf_upscaler_create(self, _p: Any, out_ptr: Any) -> int:
            out_ptr._obj.value = 0x9301
            return 0

        def _qf_upscaler_run(self, _up: Any, rp_ptr: Any) -> int:
            rp = rp_ptr._obj
            n = 1 * 24 * int(rp.target_latent_t) * int(rp.target_latent_h) * int(rp.target_latent_w)
            ctypes.memset(int(rp.latent_out), 0, n * 4)
            self.up_runs.append(
                {"flags": int(rp.flags), "producer_stream": int(rp.producer_stream)}
            )
            return 0

    class _RegenVae:
        config = SimpleNamespace(pixel_norm_type="imagenet")

        def normalize_pixels(self, px_01: torch.Tensor) -> torch.Tensor:
            return px_01 * 2.0 - 1.0

        def denormalize_latents(self, z: torch.Tensor) -> torch.Tensor:
            return z

        def decode(self, z: torch.Tensor, return_dict: bool = False) -> tuple[torch.Tensor]:
            _ = return_dict
            return (torch.zeros((int(z.shape[0]), 3, int(z.shape[2]), 1080, 1920), dtype=torch.float32),)

        def denormalize_pixels(self, s: torch.Tensor, *, clamp: bool = True) -> torch.Tensor:
            _ = clamp
            return s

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
    h3_preset = PresetMetadata.from_file(bundled_preset_dir("minimax_h3") / "preset.json")

    lib = _CudaStageCaptureLib()
    handle = QFEngineHandle.create(
        lib,
        weights_path=str(h3_weights),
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
        with monkeypatch.context() as mp_to:
            mp_to.setattr(torch.cuda, "is_available", lambda: False)
            xfm.to("cuda:0")
        assert xfm.device == torch.device("cuda:0")

        step_param_devs: list[dict[str, Any]] = []
        c_step_checks: list[dict[str, Any]] = []
        orig_build = QuantFuncBaseTransformer._build_step_params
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

        def _spy_qf_step_av(sess: Any, params_ptr: Any) -> int:
            p = params_ptr._obj if hasattr(params_ptr, "_obj") else params_ptr.contents
            b = p.base
            rec = step_param_devs[-1]
            assert int(b.latent_in) == rec["latent_in_ptr"]
            assert int(b.velocity_out) == rec["velocity_out_ptr"]
            assert int(b.context) == rec["context_ptr"]
            assert int(p.audio_latent_in) != 0 and int(p.audio_velocity_out) != 0
            assert [int(p.audio_dims[i]) for i in range(4)] == [1, 32, 2, 8]
            assert float(p.audio_scale) == pytest.approx(1.0)
            c_step_checks.append(
                {
                    "latent_in_dev": rec["latent_in_dev"],
                    "velocity_out_dev": rec["velocity_out_dev"],
                    "context_dev": rec["context_dev"],
                    "producer_stream": int(b.producer_stream),
                }
            )
            return orig_qf_step_av(sess, params_ptr)

        cpu_lat = torch.ones((1, 24, 2, 16, 16), dtype=torch.float32)
        cpu_pe = torch.zeros((1, 1, 64), dtype=torch.float32)

        pipe = ohr.load_openh3_regenerate_pipeline(
            transformer=xfm,
            vae=_RegenVae(),
            variant="regenerate_2k",
            upscale_model_path=up_weights,
            silence_audio_path=sil,
            _lib=lib,
        )

        with monkeypatch.context() as mp:
            mp.setattr(torch.cuda, "is_available", lambda: True)
            mp.setattr(torch.cuda, "current_stream", lambda _d=None: SimpleNamespace(cuda_stream=0))
            mp.setattr(torch.Tensor, "to", _patched_to)
            mp.setattr(torch, "empty", _patched_empty)
            mp.setattr(torch, "zeros", _patched_zeros)
            mp.setattr(torch, "ones", _patched_ones)
            mp.setattr(torch, "arange", _patched_arange)
            mp.setattr(torch, "tensor", _patched_tensor)
            mp.setattr(QuantFuncBaseTransformer, "_build_step_params", staticmethod(_spy_build))
            mp.setattr(lib.qf_xfm_step_av, "_fn", _spy_qf_step_av)

            # 1) Positive: transformer on cuda:0 + CPU latents/prompt_embeds -> upscaler & step_av run on cuda:0
            res_cuda = pipe(cpu_lat, prompt_embeds=cpu_pe, target_resolution="1080p", refine_steps=3)
            assert res_cuda.frames is not None
            assert res_cuda.latents.device == torch.device("cuda:0")
            assert lib.up_runs[-1] == {"flags": 0, "producer_stream": 1}
            assert len(c_step_checks) == 12
            assert all(
                rec
                == {
                    "latent_in_dev": torch.device("cuda:0"),
                    "velocity_out_dev": torch.device("cuda:0"),
                    "context_dev": torch.device("cuda:0"),
                    "producer_stream": 1,
                }
                for rec in c_step_checks
            )

            # 2) Positive: fresh transformer (device==cpu) + _qf_requires_device_ptrs=True stages to cuda:0
            lib_cdll = _CudaStageCaptureLib()
            lib_cdll._qf_requires_device_ptrs = True  # type: ignore[attr-defined]
            h_cdll = QFEngineHandle.create(
                lib_cdll,
                weights_path=str(h3_weights),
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
                cdll_checks: list[dict[str, Any]] = []
                orig_cdll_step_av = lib_cdll.qf_xfm_step_av._fn
                mp.setattr(
                    lib_cdll.qf_xfm_step_av,
                    "_fn",
                    lambda sess, pp: (
                        cdll_checks.append(
                            {
                                "latent_in_dev": step_param_devs[-1]["latent_in_dev"],
                                "velocity_out_dev": step_param_devs[-1]["velocity_out_dev"],
                                "context_dev": step_param_devs[-1]["context_dev"],
                                "producer_stream": int(
                                    (pp._obj if hasattr(pp, "_obj") else pp.contents).base.producer_stream
                                ),
                            }
                        ),
                        orig_cdll_step_av(sess, pp),
                    )[1],
                )
                pipe_cdll = ohr.load_openh3_regenerate_pipeline(
                    transformer=xfm_cdll,
                    vae=_RegenVae(),
                    variant="regenerate_2k",
                    upscale_model_path=up_weights,
                    silence_audio_path=sil,
                    _lib=lib_cdll,
                )
                res_cdll = pipe_cdll(cpu_lat, target_resolution="1080p", refine_steps=3)
                assert res_cdll.frames is not None
                assert lib_cdll.up_runs[-1] == {"flags": 0, "producer_stream": 1}
                assert len(cdll_checks) == 12
                assert all(
                    rec
                    == {
                        "latent_in_dev": torch.device("cuda:0"),
                        "velocity_out_dev": torch.device("cuda:0"),
                        "context_dev": torch.device("cuda:0"),
                        "producer_stream": 1,
                    }
                    for rec in cdll_checks
                )
            finally:
                xfm_cdll.close()

        # 3) Control/Negative: without CUDA available, host CPU mock runs cleanly with host flags
        lib_cpu = _CudaStageCaptureLib()
        h_cpu = QFEngineHandle.create(
            lib_cpu,
            weights_path=str(h3_weights),
            device_id=0,
            create_cfg={"model_arch": "minimax_h3"},
        )
        xfm_cpu = QuantFuncMiniMaxH3Transformer3DModel(
            handle=h_cpu,
            config=h3_cfg,
            preset=h3_preset,
            engine_config=EngineConfig(model_arch="minimax_h3"),
            torch_dtype=torch.float32,
        )
        try:
            pipe_cpu = ohr.load_openh3_regenerate_pipeline(
                transformer=xfm_cpu,
                vae=_RegenVae(),
                variant="regenerate_2k",
                upscale_model_path=up_weights,
                silence_audio_path=sil,
                _lib=lib_cpu,
            )
            with monkeypatch.context() as mp_nocuda:
                mp_nocuda.setattr(torch.cuda, "is_available", lambda: False)
                mp_nocuda.setattr(QuantFuncBaseTransformer, "_build_step_params", staticmethod(_spy_build))
                step_param_devs.clear()
                res_cpu = pipe_cpu(cpu_lat, prompt_embeds=cpu_pe, target_resolution="1080p", refine_steps=3)
                assert res_cpu.frames is not None
                assert res_cpu.latents.device == torch.device("cpu")
                assert lib_cpu.up_runs[-1] == {
                    "flags": ohr.QF_UPSCALER_FLAG_INPUT_IS_HOST | ohr.QF_UPSCALER_FLAG_OUTPUT_IS_HOST,
                    "producer_stream": 0,
                }
                assert step_param_devs[-1]["latent_in_dev"] == torch.device("cpu")
                assert step_param_devs[-1]["velocity_out_dev"] == torch.device("cpu")
                assert step_param_devs[-1]["context_dev"] == torch.device("cpu")
        finally:
            xfm_cpu.close()
    finally:
        xfm.close()


def test_openh3_regen_parallel_to_wire_dict(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """S03 (P/N/M): _normalize_regen_parallel & QuantFuncOpenH3RegeneratePipeline wire dict + license_path forwarding."""
    from conftest import FakeQFLib

    from quantfunc.core.config import ENGINE_PARALLEL_WIRE_KEYS, normalize_parallel_config

    # S03-P (1): transformer & vae wire dicts strictly <= ENGINE_PARALLEL_WIRE_KEYS
    par_in = {"devices": [0, 1], "strategy": "auto", "vae_strategy": "vae_batch"}
    par_obj = normalize_parallel_config(par_in)
    assert par_obj is not None
    w_dit = ohr._normalize_regen_parallel(par_in, sm_probe=lambda _i: 89, role="transformer")
    w_vae = ohr._normalize_regen_parallel(par_in, sm_probe=lambda _i: 89, role="vae")
    assert w_dit == par_obj.to_wire_dict(role="transformer")
    assert w_vae == par_obj.to_wire_dict(role="vae")
    assert w_dit is not None and set(w_dit.keys()) <= set(ENGINE_PARALLEL_WIRE_KEYS)
    assert w_vae is not None and set(w_vae.keys()) <= set(ENGINE_PARALLEL_WIRE_KEYS)
    assert "vae_strategy" not in w_dit and "primary_device" not in w_dit

    # S03-P (2): NativeUpscalerHandle.create receives role="vae" parallel + license_path
    up_w = tmp_path / "h3_up.safetensors"
    _write_safetensors_raw(up_w, {"conv.weight": ("F32", [1, 1], b"\x00" * 4)})
    lic_p = tmp_path / "regen.lic"
    lic_p.write_text("lic", encoding="utf-8")

    class _RegenCapLib(FakeQFLib):
        def __init__(self) -> None:
            super().__init__(engine_version=(0, 0, 28))
            for sym_name in (
                "qf_xfm_set_sharp_branches",
                "qf_xfm_set_step_roi",
                "qf_default_upscaler_create_params",
                "qf_upscaler_create",
                "qf_default_upscaler_run_params",
                "qf_upscaler_run",
                "qf_upscaler_destroy",
                "qf_upscaler_estimate_vram",
                "qf_upscaler_unload_vram",
                "qf_upscaler_resident_vram_bytes",
            ):
                setattr(self, sym_name, lambda *_a, **_kw: 0)

    captured_up_cfgs: list[dict[str, Any]] = []

    class _StopAfterUpscalerCreate(RuntimeError):
        pass

    def _cap_upscaler_create(_lib: Any, *, weights_path: Any, device_id: int, config_json: Any) -> Any:
        captured_up_cfgs.append({"weights_path": str(weights_path), "device_id": device_id, "cfg": dict(config_json)})
        raise _StopAfterUpscalerCreate("captured")

    par_sp_vae = {"devices": [0, 1], "strategy": "auto", "vae_strategy": "vae_spatial_tile"}
    par_sp_obj = normalize_parallel_config(par_sp_vae)
    assert par_sp_obj is not None
    pipe = ohr.QuantFuncOpenH3RegeneratePipeline(
        transformer=SimpleNamespace(_handle=None, _lib=None, _auth=None, _device_id=0),
        vae=SimpleNamespace(),
        upscale_model_path=str(up_w),
        parallel=par_sp_vae,
        license_path=lic_p,
        _lib=_RegenCapLib(),
        _sm_probe=lambda _i: 89,
    )
    with monkeypatch.context() as mp:
        mp.setattr(ohr._handle.NativeUpscalerHandle, "create", staticmethod(_cap_upscaler_create))
        mp.setattr(ohr, "sync_native_auth_config", lambda *_a, **_kw: None)
        with pytest.raises(_StopAfterUpscalerCreate):
            pipe(torch.zeros((1, 24, 2, 16, 16)), audio_latents=torch.zeros((1, 124, 64)))
    assert len(captured_up_cfgs) == 1
    assert captured_up_cfgs[0]["cfg"]["parallel"] == par_sp_obj.to_wire_dict(role="vae")
    assert set(captured_up_cfgs[0]["cfg"]["parallel"].keys()) <= set(ENGINE_PARALLEL_WIRE_KEYS)
    assert captured_up_cfgs[0]["cfg"]["license_path"] == str(lic_p)

    # S03-P (3) & S03-N: all declared strategies (plus pipeline_split alias) pass; bogus/rogue/heterog SM fail closed
    for ok_strat in ohr.VALID_REGEN_PARALLEL_STRATEGIES:
        devs = [0, 1, 2, 3] if ok_strat == "hybrid_cfg_sp" else [0, 1]
        w_ok = ohr._normalize_regen_parallel({"devices": devs, "strategy": ok_strat}, sm_probe=lambda _i: 89)
        assert w_ok is not None and w_ok["strategy"] == ok_strat
    w_alias = ohr._normalize_regen_parallel({"devices": [0, 1], "strategy": "pipeline_split"}, sm_probe=lambda _i: 89)
    assert w_alias is not None and w_alias["strategy"] == "stage_split"

    with pytest.raises(ValueError):
        ohr._normalize_regen_parallel({"devices": [0, 1], "rogue_key": 1}, sm_probe=lambda _i: 89)
    with pytest.raises(ValueError, match="strategy"):
        ohr._normalize_regen_parallel({"devices": [0, 1], "strategy": "bogus_strategy"}, sm_probe=lambda _i: 89)
    with pytest.raises(RuntimeError, match="PAR_HETEROG_SM"):
        ohr._normalize_regen_parallel(
            {"devices": [0, 1], "strategy": "auto"},
            sm_probe=lambda i: 89 if i == 0 else 86,
        )

    # S03-M: removing a strategy from VALID_REGEN_PARALLEL_STRATEGIES flips acceptance to ValueError -> RED!
    with monkeypatch.context() as mp:
        mp.setattr(
            ohr,
            "VALID_REGEN_PARALLEL_STRATEGIES",
            tuple(s for s in ohr.VALID_REGEN_PARALLEL_STRATEGIES if s != "cfg_parallel"),
        )
        with pytest.raises(ValueError, match="Unsupported parallel strategy"):
            ohr._normalize_regen_parallel({"devices": [0, 1], "strategy": "cfg_parallel"}, sm_probe=lambda _i: 89)
    w_restored = ohr._normalize_regen_parallel({"devices": [0, 1], "strategy": "cfg_parallel"}, sm_probe=lambda _i: 89)
    assert w_restored is not None and w_restored["strategy"] == "cfg_parallel"
    assert set(w_restored.keys()) == set(ENGINE_PARALLEL_WIRE_KEYS)


def test_openh3_upscaler_single_norm_paired_stats_and_tile_mode(tmp_path: Path) -> None:
    """Verify non-identity y=2*x+0.5 single normalization, paired per-level stats, and tile_mode mapping."""
    from quantfunc.models.openh3_sharp import QuantFuncOpenH3SharpRuntime
    from quantfunc.models.upscalers.h3_latent_upscaler import (
        H3_LATENTS_MEAN,
        H3_LATENTS_STD,
        resolve_h3_upscaler_norm_stats_cpu,
    )

    up_w = tmp_path / "h3_up.safetensors"
    _write_safetensors_raw(up_w, {"conv.weight": ("F32", [1, 1], b"\x00" * 4)})
    sil = tmp_path / "silence_audio_124f.safetensors"
    _write_safetensors_raw(
        sil,
        {"audio_latent": ("F32", [1, 124, 64], torch.zeros((1, 124, 64), dtype=torch.float32).numpy().tobytes())},
    )

    seen_tiles: list[tuple[int, int, int]] = []
    seen_x_in: list[torch.Tensor] = []
    mutate_vae_box: dict[str, Any] = {}

    class _NonIdUpLib:
        _qf_engine_version = (0, 0, 28)

        def qf_version(self) -> bytes:
            return b"0.0.28"

        def qf_last_error(self) -> bytes:
            return b""

        def qf_xfm_set_step_roi(self, _x: Any, _p: Any) -> int:
            return 0

        def qf_xfm_set_sharp_branches(self, *_a: Any) -> int:
            return 0

        def qf_default_upscaler_create_params(self) -> ohr.QFUpscalerCreateParams:
            return ohr.QFUpscalerCreateParams(struct_size=ctypes.sizeof(ohr.QFUpscalerCreateParams))

        def qf_upscaler_create(self, _p: Any, out_ptr: Any) -> int:
            out_ptr._obj.value = 0xA101
            return 0

        def qf_default_upscaler_run_params(self) -> ohr.QFUpscalerRunParams:
            return ohr.QFUpscalerRunParams(struct_size=ctypes.sizeof(ohr.QFUpscalerRunParams))

        def qf_upscaler_run(self, _up: Any, rp_ptr: Any) -> int:
            rp = rp_ptr._obj
            seen_tiles.append((int(rp.tile_h), int(rp.tile_w), int(rp.tile_overlap)))
            dims = [int(rp.in_dims[i]) for i in range(5)]
            n_in = int(torch.tensor(dims).prod().item())
            buf_in = (ctypes.c_float * n_in).from_address(int(rp.latent_in))
            x = torch.tensor(list(buf_in), dtype=torch.float32).reshape(*dims)
            seen_x_in.append(x.clone())
            # Mutate VAE stats mid-run to prove unscale reuses the SAME resolved pair!
            if "vae" in mutate_vae_box:
                mutate_vae_box["vae"].latents_mean = [99.0] * 24
                mutate_vae_box["vae"].latents_std = [77.0] * 24
            y = (
                2.0
                * torch.nn.functional.interpolate(
                    x,
                    size=(dims[2], int(rp.target_latent_h), int(rp.target_latent_w)),
                    mode="nearest",
                )
                + 0.5
            )
            flat_y = y.contiguous().view(-1)
            ctypes.memmove(int(rp.latent_out), int(flat_y.data_ptr()), flat_y.numel() * 4)
            return 0

        def qf_upscaler_destroy(self, _u: Any) -> int:
            return 0

        def qf_upscaler_estimate_vram(self, _p: Any, _o: Any) -> int:
            return 0

        def qf_upscaler_unload_vram(self, _u: Any, _t: int, _f: Any) -> int:
            return 0

        def qf_upscaler_resident_vram_bytes(self, _u: Any, _o: Any) -> int:
            return 0

    rt = QuantFuncOpenH3SharpRuntime(explicit_lib=_NonIdUpLib(), skip_autoload=True)

    # 1. tile_mode: full -> (0,0,0), auto -> (64,64,8), tiled -> (64,64,8), invalid -> ValueError
    z_in = torch.linspace(-1.0, 2.0, 24 * 2 * 4 * 4, dtype=torch.float32).reshape(1, 24, 2, 4, 4)
    custom_m = [0.25 + 0.01 * i for i in range(24)]
    custom_s = [1.5 + 0.05 * i for i in range(24)]
    m_t = torch.tensor(custom_m, dtype=torch.float32).view(1, 24, 1, 1, 1)
    s_t = torch.tensor(custom_s, dtype=torch.float32).view(1, 24, 1, 1, 1)
    for mode, expected_tile in (("full", (0, 0, 0)), ("auto", (64, 64, 8)), ("tiled", (64, 64, 8))):
        seen_tiles.clear()
        out = rt.run_native_upscaler(
            z_in,
            weights_path=str(up_w),
            device_id=0,
            stage_dev=torch.device("cpu"),
            lat_h=8,
            lat_w=8,
            sharpness=1,
            tile_mode=mode,
            latent_tile_size=64,
            latent_tile_overlap=8,
            latents_mean=custom_m,
            latents_std=custom_s,
        )
        assert seen_tiles == [expected_tile]
        x_exp = (z_in - m_t) / s_t
        y_exp = (
            2.0 * torch.nn.functional.interpolate(x_exp, size=(2, 8, 8), mode="nearest") + 0.5
        ) * s_t + m_t
        assert torch.allclose(out, y_exp, atol=1e-5)

    with pytest.raises(ValueError, match="tile_mode"):
        rt.run_native_upscaler(
            z_in,
            weights_path=str(up_w),
            device_id=0,
            stage_dev=torch.device("cpu"),
            lat_h=8,
            lat_w=8,
            sharpness=1,
            tile_mode="bogus",
            latent_tile_size=64,
            latent_tile_overlap=8,
        )

    # overlap >= tile_size rejected fail-closed for BOTH "auto" and "tiled" in runtime and pipeline
    for bad_mode in ("auto", "tiled"):
        for bad_ov in (64, 80):
            with pytest.raises(ValueError, match="latent_tile_overlap"):
                rt.run_native_upscaler(
                    z_in,
                    weights_path=str(up_w),
                    device_id=0,
                    stage_dev=torch.device("cpu"),
                    lat_h=8,
                    lat_w=8,
                    sharpness=1,
                    tile_mode=bad_mode,
                    latent_tile_size=64,
                    latent_tile_overlap=bad_ov,
                )
    pipe_ov_chk = ohr.load_openh3_regenerate_pipeline(
        transformer=SimpleNamespace(_text_dim=lambda: 64),
        vae=SimpleNamespace(),
        variant="regenerate_2k",
        upscale_model_path=up_w,
        silence_audio_path=tmp_path / "unused.safetensors",
        _runner=lambda **kw: {"latents": kw["latents"]},
    )
    for bad_mode in ("auto", "tiled"):
        with pytest.raises(ValueError, match="latent_tile_overlap"):
            pipe_ov_chk(
                z_in,
                target_resolution="1080p",
                tile_mode=bad_mode,
                latent_tile_size=64,
                latent_tile_overlap=64,
            )

    # nn.Parameter(requires_grad=False) stats read cleanly by both H3 resolver and _vae_latent_norm helpers
    class _ParamVae(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.latents_mean = torch.nn.Parameter(torch.tensor(custom_m, dtype=torch.float32), requires_grad=False)
            self.latents_std = torch.nn.Parameter(torch.tensor(custom_s, dtype=torch.float32), requires_grad=False)

    from quantfunc.core._vae_latent_norm import scale_vae_latents, unscale_vae_latents

    pv = _ParamVae()
    pm, ps = resolve_h3_upscaler_norm_stats_cpu(24, vae=pv)
    assert torch.allclose(pm.view(-1), torch.tensor(custom_m, dtype=torch.float32))
    assert torch.allclose(ps.view(-1), torch.tensor(custom_s, dtype=torch.float32))
    z_sc = scale_vae_latents(pv, z_in)
    assert torch.allclose(z_sc, (z_in - m_t) / s_t, atol=1e-5)
    assert torch.allclose(unscale_vae_latents(pv, z_sc), z_in, atol=1e-5)

    # 2. Conflicting VAE stats vs builtin H3 stats: mutated mid-run VAE attrs must NOT corrupt unscale
    vae_mut = SimpleNamespace(
        latents_mean=list(custom_m),
        latents_std=list(custom_s),
        config=SimpleNamespace(latents_mean=[50.0] * 24, latents_std=[50.0] * 24),
    )
    mutate_vae_box["vae"] = vae_mut
    out_mut = rt.run_native_upscaler(
        z_in,
        weights_path=str(up_w),
        device_id=0,
        stage_dev=torch.device("cpu"),
        lat_h=8,
        lat_w=8,
        sharpness=1,
        tile_mode="full",
        latent_tile_size=64,
        latent_tile_overlap=8,
        vae=vae_mut,
    )
    # Must have used original custom_m/custom_s for BOTH scale and unscale!
    assert torch.allclose(out_mut, y_exp, atol=1e-5)
    mutate_vae_box.clear()

    # 3. video_frames entry encodes once and normalizes once inside run_native_upscaler (zero double-norm!)
    seen_vf_in: list[torch.Tensor] = []
    seen_audio_scales: list[float] = []
    seen_roi_single: list[Any] = []
    z_vf = torch.linspace(-0.5, 1.5, 24 * 2 * 34 * 60, dtype=torch.float32).reshape(1, 24, 2, 34, 60)

    class _NormCaptureVae:
        latents_mean = list(custom_m)
        latents_std = list(custom_s)

        def encode_pixels_to_normalized_latents(self, _vid01: torch.Tensor) -> torch.Tensor:
            return z_vf.clone()

        def denormalize_latents(self, z: torch.Tensor) -> torch.Tensor:
            return z

        def decode(self, z: torch.Tensor, return_dict: bool = False) -> tuple[torch.Tensor]:
            _ = return_dict
            return (torch.zeros((1, 3, int(z.shape[2]), 1080, 1920), dtype=torch.float32),)

        def denormalize_pixels(self, s: torch.Tensor, *, clamp: bool = True) -> torch.Tensor:
            return s.clamp(0.0, 1.0) if clamp else s

    class _ZeroVelXfm:
        xfm = ctypes.c_void_p(0x7001)

        def _text_dim(self) -> int:
            return 64

        def __call__(self, x: torch.Tensor, audio_scale: float | None = None, **_kw: Any) -> tuple[torch.Tensor]:
            seen_vf_in.append(x.detach().clone())
            if audio_scale is not None:
                seen_audio_scales.append(float(audio_scale))
            return (torch.zeros_like(x),)

    class _SingleRoiUpLib(_NonIdUpLib):
        def qf_xfm_set_step_roi(self, _xfm: Any, ptr: Any) -> int:
            seen_roi_single.append(None if not ptr else ptr._obj)
            return 0

    pipe_vf = ohr.load_openh3_regenerate_pipeline(
        transformer=_ZeroVelXfm(),
        vae=_NormCaptureVae(),
        variant="regenerate_2k",
        upscale_model_path=up_w,
        silence_audio_path=sil,
        _lib=_SingleRoiUpLib(),
    )
    res_vf = pipe_vf(
        video_frames=torch.full((2, 16, 16, 3), 0.5, dtype=torch.float32),
        target_resolution="1080p",
        refine_steps=1,
        tile_mode="full",
    )
    assert res_vf.frames is not None
    # Single-tile path MUST call set_roi(None) (never a non-None tile ROI); default freeze_clean_audio=True; missing shifts -> audio_scale=1.0
    assert res_vf.meta["freeze_clean_audio"] is True
    assert seen_roi_single and all(r is None for r in seen_roi_single)
    assert seen_audio_scales == [pytest.approx(1.0)]
    # With zero velocity, refine output (before unpadding) equals (1-s0)*y_upscaled + s0*noise
    s0_1 = ohr.build_openh3_regen_sigmas("regenerate_2k", 1)[0]
    x_in_exp = (z_vf - m_t) / s_t
    y_1080 = (
        2.0 * torch.nn.functional.interpolate(x_in_exp, size=(2, 68, 120), mode="nearest") + 0.5
    ) * s_t + m_t
    noise_42 = torch.randn((1, 24, 2, 68, 120), generator=torch.Generator(device="cpu").manual_seed(42), dtype=torch.float32)
    assert torch.allclose(seen_vf_in[0], (1.0 - s0_1) * y_1080 + s0_1 * noise_42, atol=1e-5)
    # Also verify non-identity mutation: double-normalizing would NOT match y_1080
    y_double_norm = ((y_1080 - m_t) / s_t)
    assert not torch.allclose(y_1080, y_double_norm, atol=1e-2)

    # 3b. Progressive multi-stage upscaler cascade: <=3.0x stays 1 hop; 5.0x/7.5x cascade <=3.0x hops; >4 hops & mid-hop NaN/Inf fail closed
    hop_log: list[tuple[int, int, int, int]] = []
    hop_counts: dict[str, int] = {"create": 0, "destroy": 0}
    hop_inputs: list[torch.Tensor] = []
    inject_bad_hop1: dict[str, float] = {}

    class _HopSpyLib(_NonIdUpLib):
        def qf_upscaler_create(self, _p: Any, out_ptr: Any) -> int:
            hop_counts["create"] += 1
            return super().qf_upscaler_create(_p, out_ptr)

        def qf_upscaler_destroy(self, _u: Any) -> int:
            hop_counts["destroy"] += 1
            return super().qf_upscaler_destroy(_u)

        def qf_upscaler_run(self, _up: Any, rp_ptr: Any) -> int:
            rp = rp_ptr._obj
            dims = [int(rp.in_dims[i]) for i in range(5)]
            hop_log.append((dims[3], dims[4], int(rp.target_latent_h), int(rp.target_latent_w)))
            n_in = int(torch.tensor(dims).prod().item())
            buf_in = (ctypes.c_float * n_in).from_address(int(rp.latent_in))
            hop_inputs.append(torch.tensor(list(buf_in), dtype=torch.float32).reshape(*dims))
            rc = super().qf_upscaler_run(_up, rp_ptr)
            if "val" in inject_bad_hop1 and len(hop_log) == 1:
                n_out = dims[0] * dims[1] * dims[2] * int(rp.target_latent_h) * int(rp.target_latent_w)
                buf_out = (ctypes.c_float * n_out).from_address(int(rp.latent_out))
                buf_out[0] = inject_bad_hop1["val"]
            return rc

    rt_hop = QuantFuncOpenH3SharpRuntime(explicit_lib=_HopSpyLib(), skip_autoload=True)
    for ih, iw, oh, ow, exp_hops in (
        (48, 84, 90, 160, 1),
        (48, 84, 135, 240, 1),
        (48, 84, 144, 252, 1),  # exact 3.0x boundary -> 1 hop
        (48, 84, 145, 252, 2),  # > 3.0x boundary -> 2 hops
        (18, 32, 90, 160, 2),
        (18, 32, 135, 240, 3),
        (4, 4, 52, 52, 4),  # exact 4-hop positive upper bound (4->8->16->32->52)
        (48, 32, 64, 128, 2),  # anisotropic single-axis clamp (H clamps at 64 on hop 1)
    ):
        hop_log.clear()
        hop_inputs.clear()
        hop_counts["create"] = 0
        hop_counts["destroy"] = 0
        z_h = torch.linspace(-0.5, 1.5, 24 * 2 * ih * iw, dtype=torch.float32).reshape(1, 24, 2, ih, iw)
        out_h = rt_hop.run_native_upscaler(
            z_h,
            weights_path=str(up_w),
            device_id=0,
            stage_dev=torch.device("cpu"),
            lat_h=oh,
            lat_w=ow,
            sharpness=1,
            tile_mode="full",
            latent_tile_size=64,
            latent_tile_overlap=8,
            latents_mean=custom_m,
            latents_std=custom_s,
        )
        assert tuple(out_h.shape) == (1, 24, 2, oh, ow)
        assert hop_counts == {"create": 1, "destroy": 1}
        assert len(hop_log) == exp_hops
        assert hop_log[0][:2] == (ih, iw)
        assert hop_log[-1][2:] == (oh, ow)
        for h0, w0, h1, w1 in hop_log:
            assert max(h1 / float(h0), w1 / float(w0)) <= 3.0 + 1e-9
            assert h1 <= oh and w1 <= ow
        # Single scale before hop 1 & single unscale after final hop (kills per-hop scale/unscale!)
        ref_x = (z_h - m_t) / s_t
        assert torch.allclose(hop_inputs[0], ref_x, atol=1e-5)
        for hi, (_h0, _w0, h1, w1) in enumerate(hop_log):
            ref_x = 2.0 * torch.nn.functional.interpolate(ref_x, size=(2, h1, w1), mode="nearest") + 0.5
            if hi + 1 < len(hop_log):
                assert torch.allclose(hop_inputs[hi + 1], ref_x, atol=1e-5)
        assert torch.allclose(out_h, ref_x * s_t + m_t, atol=1e-5)

    # Mid-hop NaN / Inf fails closed BEFORE entering hop 2
    for bad_mid in (float("nan"), float("inf")):
        hop_log.clear()
        inject_bad_hop1["val"] = bad_mid
        try:
            with pytest.raises(RuntimeError, match="non-finite"):
                rt_hop.run_native_upscaler(
                    torch.zeros((1, 24, 2, 18, 32), dtype=torch.float32),
                    weights_path=str(up_w),
                    device_id=0,
                    stage_dev=torch.device("cpu"),
                    lat_h=90,
                    lat_w=160,
                    sharpness=1,
                    tile_mode="full",
                    latent_tile_size=64,
                    latent_tile_overlap=8,
                    latents_mean=custom_m,
                    latents_std=custom_s,
                )
        finally:
            inject_bad_hop1.clear()
        assert len(hop_log) == 1

    # Non-positive input or target spatial dims (both H & W) and >4-hop cascade rejected BEFORE create()!
    for bad_in, bad_tgt in (
        (torch.zeros((1, 24, 2, 0, 16), dtype=torch.float32), (32, 32)),
        (torch.zeros((1, 24, 2, 16, 0), dtype=torch.float32), (32, 32)),
        (torch.zeros((1, 24, 2, 16, 16), dtype=torch.float32), (0, 32)),
        (torch.zeros((1, 24, 2, 16, 16), dtype=torch.float32), (32, 0)),
        (torch.zeros((1, 24, 2, 16, 16), dtype=torch.float32), (-1, 32)),
        (torch.zeros((1, 24, 2, 16, 16), dtype=torch.float32), (32, -1)),
    ):
        hop_counts["create"] = 0
        with pytest.raises(ValueError, match="spatial dims must be > 0"):
            rt_hop.run_native_upscaler(
                bad_in,
                weights_path=str(up_w),
                device_id=0,
                stage_dev=torch.device("cpu"),
                lat_h=bad_tgt[0],
                lat_w=bad_tgt[1],
                sharpness=1,
                tile_mode="full",
                latent_tile_size=64,
                latent_tile_overlap=8,
                latents_mean=custom_m,
                latents_std=custom_s,
            )
        assert hop_counts["create"] == 0
    # Extreme 30x jump (4x4 -> 68x120) exceeds 4-hop cap and fails closed BEFORE create()!
    hop_counts["create"] = 0
    with pytest.raises(ValueError, match="cascade limit"):
        rt_hop.run_native_upscaler(
            z_in,
            weights_path=str(up_w),
            device_id=0,
            stage_dev=torch.device("cpu"),
            lat_h=68,
            lat_w=120,
            sharpness=1,
            tile_mode="full",
            latent_tile_size=64,
            latent_tile_overlap=8,
            latents_mean=custom_m,
            latents_std=custom_s,
        )
    assert hop_counts["create"] == 0

    # 4. Half-pair stats MUST raise ValueError at every level (explicit, vae direct, vae.config)
    for bad_kw in (
        {"latents_mean": custom_m, "latents_std": None},
        {"latents_mean": None, "latents_std": custom_s},
        {
            "latents_mean": custom_m,
            "latents_std": None,
            "vae": SimpleNamespace(latents_mean=custom_m, latents_std=custom_s),
        },
        {
            "vae": SimpleNamespace(
                latents_mean=custom_m,
                latents_std=None,
                config=SimpleNamespace(latents_mean=custom_m, latents_std=custom_s),
            )
        },
        {"vae": SimpleNamespace(config=SimpleNamespace(latents_mean=None, latents_std=custom_s))},
    ):
        with pytest.raises(ValueError, match="latents_mean and latents_std"):
            resolve_h3_upscaler_norm_stats_cpu(24, **bad_kw)

    # Built-in fallback works only when ALL levels are None and c == 24
    m_def, s_def = resolve_h3_upscaler_norm_stats_cpu(24)
    assert torch.allclose(m_def.view(-1), torch.tensor(H3_LATENTS_MEAN, dtype=torch.float32))
    assert torch.allclose(s_def.view(-1), torch.tensor(H3_LATENTS_STD, dtype=torch.float32))
    with pytest.raises(ValueError, match="24"):
        resolve_h3_upscaler_norm_stats_cpu(16)

    # Dict vae.config paired & half-pair resolution (covers isinstance(cfg, Mapping))
    m_map, s_map = resolve_h3_upscaler_norm_stats_cpu(
        24, vae=SimpleNamespace(config={"latents_mean": custom_m, "latents_std": custom_s})
    )
    assert torch.allclose(m_map.view(-1), torch.tensor(custom_m, dtype=torch.float32))
    assert torch.allclose(s_map.view(-1), torch.tensor(custom_s, dtype=torch.float32))
    with pytest.raises(ValueError, match="latents_mean and latents_std"):
        resolve_h3_upscaler_norm_stats_cpu(
            24, vae=SimpleNamespace(config={"latents_mean": custom_m, "latents_std": None})
        )

    # Non-floating video latents fail closed BEFORE isfinite; Inf upscaler output fails closed
    for bad_vid_dt in (torch.int64, torch.bool):
        bad_vid = torch.zeros((1, 24, 2, 4, 4), dtype=bad_vid_dt)
        with pytest.raises(ValueError, match="floating-point"):
            rt.run_native_upscaler(
                bad_vid,
                weights_path=str(up_w),
                device_id=0,
                stage_dev=torch.device("cpu"),
                lat_h=8,
                lat_w=8,
                sharpness=1,
                tile_mode="full",
                latent_tile_size=64,
                latent_tile_overlap=8,
            )

    # FP16 scale_vae_latents overflow (finite 1000 / 1e-3 -> Inf in FP16) fails closed BEFORE qf_upscaler_run
    seen_tiles.clear()
    z_fp16_ovf = torch.full((1, 24, 2, 4, 4), 1000.0, dtype=torch.float16)
    with pytest.raises(RuntimeError, match="scaled input latents contain NaN/Inf"):
        rt.run_native_upscaler(
            z_fp16_ovf,
            weights_path=str(up_w),
            device_id=0,
            stage_dev=torch.device("cpu"),
            lat_h=8,
            lat_w=8,
            sharpness=1,
            tile_mode="full",
            latent_tile_size=64,
            latent_tile_overlap=8,
            latents_mean=[0.0] * 24,
            latents_std=[1e-3] * 24,
        )
    assert seen_tiles == []

    class _InfUpLib(_NonIdUpLib):
        def qf_upscaler_run(self, _up: Any, rp_ptr: Any) -> int:
            rp = rp_ptr._obj
            n = int(rp.in_dims[0]) * int(rp.in_dims[1]) * int(rp.target_latent_t) * int(rp.target_latent_h) * int(rp.target_latent_w)
            buf = (ctypes.c_float * n).from_address(int(rp.latent_out))
            buf[0] = float("inf")
            return 0

    rt_inf = QuantFuncOpenH3SharpRuntime(explicit_lib=_InfUpLib(), skip_autoload=True)
    with pytest.raises(RuntimeError, match="non-finite"):
        rt_inf.run_native_upscaler(
            z_in,
            weights_path=str(up_w),
            device_id=0,
            stage_dev=torch.device("cpu"),
            lat_h=8,
            lat_w=8,
            sharpness=1,
            tile_mode="full",
            latent_tile_size=64,
            latent_tile_overlap=8,
        )


def test_openh3_multidiffusion_session_order_2kic_audio_and_sparse(tmp_path: Path) -> None:
    """Verify session_begin < set_roi(tile0), 2k_ic ref_patch, audio avg/freeze, sparse <=4 vs 8, view propagation."""
    from conftest import FakeQFLib, _FakeSym

    from quantfunc.core.checkpoint import PresetMetadata, bundled_preset_dir
    from quantfunc.core.config import EngineConfig
    from quantfunc.models.minimax_h3 import QuantFuncMiniMaxH3Transformer3DModel
    from quantfunc.native.handle import QFEngineHandle

    up_w = tmp_path / "h3_up.safetensors"
    _write_safetensors_raw(up_w, {"conv.weight": ("F32", [1, 1], b"\x00" * 4)})
    h3_w = tmp_path / "h3_xfm.safetensors"
    _write_safetensors_raw(h3_w, {"w": ("F32", [1, 1], b"\x00" * 4)})

    # 1. 4D silence audio framing + stereo L!=R order preservation + bad shape rejection
    sil_4d = tmp_path / "silence_4d.safetensors"
    arr_4d = torch.arange(32 * 2 * 124, dtype=torch.float32).reshape(1, 32, 2, 124)
    _write_safetensors_raw(sil_4d, {"audio_latent": ("F32", [1, 32, 2, 124], arr_4d.numpy().tobytes())})
    assert tuple(ohr.load_silence_audio_124f(sil_4d, 65).shape) == (1, 32, 2, 65)
    assert tuple(ohr.load_silence_audio_124f(sil_4d, 124).shape) == (1, 32, 2, 124)
    p200_4d = ohr.load_silence_audio_124f(sil_4d, 200)
    assert tuple(p200_4d.shape) == (1, 32, 2, 200) and torch.equal(p200_4d[..., 123], p200_4d[..., 199])

    # Stereo-block 3D [B, Ta, 64]: [:, :, :32] = L, [:, :, 32:] = R (matches ComfyUI layout)
    stereo_3d = torch.zeros((1, 4, 64), dtype=torch.float32)
    stereo_3d[0, :, :32] = 1.25  # L channel
    stereo_3d[0, :, 32:] = -2.5  # R channel
    norm_4d = ohr._normalize_h3_audio_latent_4d(
        stereo_3d, target_batch=1, aud_ch=32, stereo=2, device=torch.device("cpu")
    )
    assert tuple(norm_4d.shape) == (1, 32, 2, 4)
    assert torch.allclose(norm_4d[:, :, 0, :], torch.full((1, 32, 4), 1.25))
    assert torch.allclose(norm_4d[:, :, 1, :], torch.full((1, 32, 4), -2.5))

    # Row-concatenated stereo 3D [B, 2*Ta, 32]: [:Ta] = L, [Ta:] = R -> [B, 32, 2, Ta]
    row_stereo = torch.zeros((1, 8, 32), dtype=torch.float32)
    row_stereo[0, :4, :] = 0.75
    row_stereo[0, 4:, :] = -1.5
    norm_row = ohr._normalize_h3_audio_latent_4d(
        row_stereo, target_batch=1, aud_ch=32, stereo=2, device=torch.device("cpu")
    )
    assert tuple(norm_row.shape) == (1, 32, 2, 4)
    assert torch.allclose(norm_row[:, :, 0, :], torch.full((1, 32, 4), 0.75))
    assert torch.allclose(norm_row[:, :, 1, :], torch.full((1, 32, 4), -1.5))

    # batch=2 disambiguation: [2, 32, 64] with target_batch=2 MUST be [B=2, Ta=32, packed=64], NOT disk [2, 32, Ta=64]
    b2_aud = torch.zeros((2, 32, 64), dtype=torch.float32)
    b2_aud[0, :, :32] = 1.0
    b2_aud[0, :, 32:] = -1.0
    b2_aud[1, :, :32] = 2.0
    b2_aud[1, :, 32:] = -2.0
    norm_b2_dis = ohr._normalize_h3_audio_latent_4d(
        b2_aud, target_batch=2, aud_ch=32, stereo=2, device=torch.device("cpu")
    )
    assert tuple(norm_b2_dis.shape) == (2, 32, 2, 32)
    assert torch.allclose(norm_b2_dis[0, :, 0, :], torch.full((32, 32), 1.0))
    assert torch.allclose(norm_b2_dis[0, :, 1, :], torch.full((32, 32), -1.0))
    assert torch.allclose(norm_b2_dis[1, :, 0, :], torch.full((32, 32), 2.0))
    assert torch.allclose(norm_b2_dis[1, :, 1, :], torch.full((32, 32), -2.0))

    # FP64 value overflowing to FP32 Inf MUST be rejected AFTER .float() cast
    fp64_ov = torch.zeros((1, 32, 2, 4), dtype=torch.float64)
    fp64_ov[0, 0, 0, 0] = 1e40
    with pytest.raises(ValueError, match="OPENH3_AUD_SHAPE"):
        ohr._normalize_h3_audio_latent_4d(
            fp64_ov, target_batch=1, aud_ch=32, stereo=2, device=torch.device("cpu")
        )

    with pytest.raises(ValueError, match="OPENH3_AUD_SHAPE"):
        ohr._normalize_h3_audio_latent_4d(
            torch.zeros((1, 4, 17)), target_batch=1, aud_ch=32, stereo=2, device=torch.device("cpu")
        )

    # 2D [64, 4] planar stereo & [64, 64] (prefers [Ta, 64] matching [1, 64, 64]) non-constant L/R
    aud_64_4 = torch.zeros((64, 4), dtype=torch.float32)
    aud_64_4[:32, :] = 1.125
    aud_64_4[32:, :] = -2.25
    n_64_4 = ohr._normalize_h3_audio_latent_4d(
        aud_64_4, target_batch=1, aud_ch=32, stereo=2, device=torch.device("cpu")
    )
    assert tuple(n_64_4.shape) == (1, 32, 2, 4)
    assert torch.allclose(n_64_4[:, :, 0, :], torch.full((1, 32, 4), 1.125))
    assert torch.allclose(n_64_4[:, :, 1, :], torch.full((1, 32, 4), -2.25))

    aud_64_64 = torch.arange(64 * 64, dtype=torch.float32).reshape(64, 64)
    n_64_64 = ohr._normalize_h3_audio_latent_4d(
        aud_64_64, target_batch=1, aud_ch=32, stereo=2, device=torch.device("cpu")
    )
    n_1_64_64 = ohr._normalize_h3_audio_latent_4d(
        aud_64_64.unsqueeze(0), target_batch=1, aud_ch=32, stereo=2, device=torch.device("cpu")
    )
    assert tuple(n_64_64.shape) == (1, 32, 2, 64)
    assert torch.equal(n_64_64, n_1_64_64)

    # 3D [B, 64, T] planar stereo: [:, :32, :] = L, [:, 32:, :] = R
    aud_b_64_t = torch.zeros((1, 64, 5), dtype=torch.float32)
    aud_b_64_t[0, :32, :] = 0.625
    aud_b_64_t[0, 32:, :] = -0.875
    n_b_64_t = ohr._normalize_h3_audio_latent_4d(
        aud_b_64_t, target_batch=1, aud_ch=32, stereo=2, device=torch.device("cpu")
    )
    assert tuple(n_b_64_t.shape) == (1, 32, 2, 5)
    assert torch.allclose(n_b_64_t[:, :, 0, :], torch.full((1, 32, 5), 0.625))
    assert torch.allclose(n_b_64_t[:, :, 1, :], torch.full((1, 32, 5), -0.875))

    # batch=2 [2, 32, 32] disambiguation: target_batch=2 -> [B=2, 2*Ta=32, C=32] -> [2, 32, 2, 16]; target_batch=1 -> disk [1, 32, 2, 32]
    aud_2_32_32 = torch.zeros((2, 32, 32), dtype=torch.float32)
    aud_2_32_32[0, :16, :] = 1.0
    aud_2_32_32[0, 16:, :] = -1.0
    aud_2_32_32[1, :16, :] = 2.0
    aud_2_32_32[1, 16:, :] = -2.0
    n_2_32_b2 = ohr._normalize_h3_audio_latent_4d(
        aud_2_32_32, target_batch=2, aud_ch=32, stereo=2, device=torch.device("cpu")
    )
    assert tuple(n_2_32_b2.shape) == (2, 32, 2, 16)
    assert torch.allclose(n_2_32_b2[0, :, 0, :], torch.full((32, 16), 1.0))
    assert torch.allclose(n_2_32_b2[0, :, 1, :], torch.full((32, 16), -1.0))
    assert torch.allclose(n_2_32_b2[1, :, 0, :], torch.full((32, 16), 2.0))
    assert torch.allclose(n_2_32_b2[1, :, 1, :], torch.full((32, 16), -2.0))
    n_2_32_b1 = ohr._normalize_h3_audio_latent_4d(
        aud_2_32_32, target_batch=1, aud_ch=32, stereo=2, device=torch.device("cpu")
    )
    assert tuple(n_2_32_b1.shape) == (1, 32, 2, 32)

    # Row-concatenated stereo silence file [1, 8, 32] preserves rank/dtype and resizes each stereo half to [1, 4, 32]
    sil_row = tmp_path / "silence_row_1_8_32.safetensors"
    row_f = torch.zeros((1, 8, 32), dtype=torch.float32)
    row_f[0, :4, :] = 1.5
    row_f[0, 4:, :] = -3.0
    _write_safetensors_raw(sil_row, {"audio_latents": ("F32", [1, 8, 32], row_f.numpy().tobytes())})
    loaded_row_2 = ohr.load_silence_audio_124f(sil_row, 2)
    assert loaded_row_2.dtype == torch.float32 and tuple(loaded_row_2.shape) == (1, 4, 32)
    norm_row_2 = ohr._normalize_h3_audio_latent_4d(
        loaded_row_2, target_batch=1, aud_ch=32, stereo=2, device=torch.device("cpu")
    )
    assert tuple(norm_row_2.shape) == (1, 32, 2, 2)
    assert torch.allclose(norm_row_2[:, :, 0, :], torch.full((1, 32, 2), 1.5))
    assert torch.allclose(norm_row_2[:, :, 1, :], torch.full((1, 32, 2), -3.0))

    # Real production silence_audio_124f.safetensors layout: BF16 key="audio_latents" shape=[2, 32, 207]
    sil_prod = tmp_path / "silence_prod_bf16.safetensors"
    prod_arr = torch.zeros((2, 32, 207), dtype=torch.bfloat16)
    prod_arr[0, :, :] = 0.5  # L channel
    prod_arr[1, :, :] = -0.25  # R channel
    prod_arr[0, 0, 206] = 1.5  # distinct tail frame on L
    _write_safetensors_raw(
        sil_prod,
        {
            "audio_latents": ("BF16", [2, 32, 207], prod_arr.view(torch.uint16).numpy().tobytes()),
            "audio": ("F32", [1, 124, 64], torch.zeros((1, 124, 64), dtype=torch.float32).numpy().tobytes()),
        },
    )
    loaded_prod_207 = ohr.load_silence_audio_124f(sil_prod, 207)
    assert loaded_prod_207.dtype == torch.bfloat16 and tuple(loaded_prod_207.shape) == (2, 32, 207)
    assert float(loaded_prod_207[0, 0, 0].item()) == pytest.approx(0.5)
    assert float(loaded_prod_207[1, 0, 0].item()) == pytest.approx(-0.25)
    assert float(loaded_prod_207[0, 0, 206].item()) == pytest.approx(1.5)
    loaded_prod_124 = ohr.load_silence_audio_124f(sil_prod, 124)
    assert loaded_prod_124.dtype == torch.bfloat16 and tuple(loaded_prod_124.shape) == (2, 32, 124)
    loaded_prod_250 = ohr.load_silence_audio_124f(sil_prod, 250)
    assert loaded_prod_250.dtype == torch.bfloat16 and tuple(loaded_prod_250.shape) == (2, 32, 250)
    assert float(loaded_prod_250[0, 0, 249].item()) == pytest.approx(1.5)
    norm_prod = ohr._normalize_h3_audio_latent_4d(
        loaded_prod_207, target_batch=1, aud_ch=32, stereo=2, device=torch.device("cpu")
    )
    assert norm_prod.dtype == torch.float32 and tuple(norm_prod.shape) == (1, 32, 2, 207)
    assert float(norm_prod[0, 0, 0, 0].item()) == pytest.approx(0.5)
    assert float(norm_prod[0, 0, 1, 0].item()) == pytest.approx(-0.25)
    assert float(norm_prod[0, 0, 0, 206].item()) == pytest.approx(1.5)
    # 4D [B, stereo=2, C=32, Ta] permutation + broadcast from [2, 32, 207] to batch=2
    norm_prod_b2 = ohr._normalize_h3_audio_latent_4d(
        prod_arr, target_batch=2, aud_ch=32, stereo=2, device=torch.device("cpu")
    )
    assert tuple(norm_prod_b2.shape) == (2, 32, 2, 207)
    norm_4d_sk = ohr._normalize_h3_audio_latent_4d(
        prod_arr.unsqueeze(0), target_batch=1, aud_ch=32, stereo=2, device=torch.device("cpu")
    )
    assert torch.equal(norm_4d_sk, norm_prod)
    # Non-floating dtype rejected fail-closed in both _normalize_h3_audio_latent_4d and load_silence_audio_124f
    for bad_dt in (torch.int64, torch.bool):
        with pytest.raises(ValueError, match="OPENH3_AUD_SHAPE"):
            ohr._normalize_h3_audio_latent_4d(
                torch.zeros((2, 32, 207), dtype=bad_dt),
                target_batch=1,
                aud_ch=32,
                stereo=2,
                device=torch.device("cpu"),
            )
    sil_i64 = tmp_path / "silence_i64.safetensors"
    _write_safetensors_raw(sil_i64, {"audio_latents": ("I64", [2, 32, 4], b"\x00" * (2 * 32 * 4 * 8))})
    with pytest.raises(ValueError, match="Unsupported silence audio metadata"):
        ohr.load_silence_audio_124f(sil_i64, 4)

    # Channel-first 3D [1, 64, 207] preserves rank/dtype and crops dim=2 -> (1, 64, 124)
    sil_chfirst = tmp_path / "silence_chfirst.safetensors"
    cf_arr = torch.zeros((1, 64, 207), dtype=torch.float32)
    cf_arr[0, :32, 123] = 3.25
    cf_arr[0, 32:, 123] = -1.75
    _write_safetensors_raw(sil_chfirst, {"audio_latents": ("F32", [1, 64, 207], cf_arr.numpy().tobytes())})
    cf_124 = ohr.load_silence_audio_124f(sil_chfirst, 124)
    assert cf_124.dtype == torch.float32 and tuple(cf_124.shape) == (1, 64, 124)
    assert float(cf_124[0, 0, 123].item()) == pytest.approx(3.25)
    assert float(cf_124[0, 32, 123].item()) == pytest.approx(-1.75)

    # Crafted out-of-bounds / mismatched safetensors data_offsets MUST fail closed
    for idx, bad_offs in enumerate(([0, 999999], [-4, 16], [16, 8], [0, 8], [True, 8])):
        bad_st = tmp_path / f"silence_bad_offs_{idx}.safetensors"
        hdr_bytes = json.dumps(
            {"audio_latents": {"dtype": "F32", "shape": [2, 32, 4], "data_offsets": bad_offs}}
        ).encode("utf-8")
        bad_st.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + (b"\x00" * 16))
        with pytest.raises(ValueError, match="Malformed safetensors data_offsets"):
            ohr.load_silence_audio_124f(bad_st, 4)

    # 2. Event-ordered fake engine spy capturing exact session_begin / set_roi / step_av / session_end order
    class _OrderSpyLib(FakeQFLib):
        def __init__(self) -> None:
            super().__init__(echo_scale=1.0, engine_version=(0, 0, 28))
            self.events: list[tuple[str, Any]] = []
            self.tile_aud_vel_scale: float = 0.0
            self.tile_vid_vel_fn: Any = None
            self.force_nonfinite_aud_vel: bool = False
            self.last_roi_ref: tuple[int, int, int, int] = (-1, -1, 0, 0)
            self.last_roi_tgt: tuple[int, int] = (0, 0)
            self.fail_roi_reset: bool = False
            self.qf_xfm_set_step_roi = _FakeSym(self._set_roi)
            self.qf_xfm_set_sharp_branches = _FakeSym(lambda *_a: 0)
            self.qf_default_upscaler_create_params = _FakeSym(
                lambda: ohr.QFUpscalerCreateParams(struct_size=ctypes.sizeof(ohr.QFUpscalerCreateParams))
            )
            self.qf_upscaler_create = _FakeSym(self._up_create)
            self.qf_default_upscaler_run_params = _FakeSym(
                lambda: ohr.QFUpscalerRunParams(struct_size=ctypes.sizeof(ohr.QFUpscalerRunParams))
            )
            self.qf_upscaler_run = _FakeSym(self._up_run)
            self.qf_upscaler_destroy = _FakeSym(lambda _u: 0)
            self.qf_upscaler_estimate_vram = _FakeSym(lambda _p, _o: 0)
            self.qf_upscaler_unload_vram = _FakeSym(lambda _u, _t, _f: 0)
            self.qf_upscaler_resident_vram_bytes = _FakeSym(lambda _u, _o: 0)

        def qf_version(self) -> bytes:
            return b"0.0.28"

        def _qf_xfm_session_begin(self, xfm_p: Any, params_ptr: Any, out_sess_ptr: Any) -> int:
            rc = super()._qf_xfm_session_begin(xfm_p, params_ptr, out_sess_ptr)
            if rc == 0:
                self.events.append(("session_begin", dict(self.sessions[-1])))
            return rc

        def _qf_xfm_session_end(self, session: Any) -> int:
            self.events.append(("session_end", None))
            return super()._qf_xfm_session_end(session)

        def _set_roi(self, _xfm_p: Any, ptr: Any) -> int:
            if not ptr:
                self.events.append(("set_roi", None))
                self.last_roi_ref = (-1, -1, 0, 0)
                self.last_roi_tgt = (0, 0)
                if self.fail_roi_reset:
                    return self._fail(2, "injected roi reset failure")
            else:
                r = ptr._obj
                rec = (
                    int(r.target_patch_y0),
                    int(r.target_patch_x0),
                    int(r.target_full_ph),
                    int(r.target_full_pw),
                    int(r.ref_patch_y0),
                    int(r.ref_patch_x0),
                    int(r.ref_patch_h),
                    int(r.ref_patch_w),
                )
                self.events.append(("set_roi", rec))
                self.last_roi_ref = rec[4:]
                self.last_roi_tgt = rec[:2]
            return 0

        def _qf_xfm_step_av(self, session: Any, params_ptr: Any) -> int:
            rc = super()._qf_xfm_step_av(session, params_ptr)
            if rc == 0:
                p = params_ptr._obj
                if self.tile_vid_vel_fn is not None:
                    vdims = list(self.steps[-1]["dims"])
                    vn = vdims[0] * vdims[1] * vdims[2] * vdims[3] * vdims[4]
                    vval = float(self.tile_vid_vel_fn(self.last_roi_tgt[0], self.last_roi_tgt[1]))
                    vbuf = (ctypes.c_float * vn).from_address(int(p.base.velocity_out))
                    for i in range(vn):
                        vbuf[i] = vval
                if self.tile_aud_vel_scale != 0.0 or self.force_nonfinite_aud_vel:
                    adims = [int(p.audio_dims[i]) for i in range(4)]
                    an = adims[0] * adims[1] * adims[2] * adims[3]
                    # Distinct audio velocity per tile position to verify exact averaging across tiles!
                    if self.force_nonfinite_aud_vel:
                        v = float("nan")
                    else:
                        v = float(self.last_roi_ref[0] + self.last_roi_ref[1] + 1) * self.tile_aud_vel_scale
                        if self.last_roi_ref[2] == 0:
                            v = float(len([e for e in self.events if e[0] == "step_av"]) + 1) * self.tile_aud_vel_scale
                    buf = (ctypes.c_float * an).from_address(int(p.audio_velocity_out))
                    for i in range(an):
                        buf[i] = v
            self.events.append(("step_av", self.steps[-1]))
            return rc

        def _up_create(self, _p: Any, out_ptr: Any) -> int:
            out_ptr._obj.value = 0xB201
            return 0

        def _up_run(self, _u: Any, rp_ptr: Any) -> int:
            rp = rp_ptr._obj
            n = int(rp.in_dims[0]) * int(rp.in_dims[1]) * int(rp.target_latent_t) * int(rp.target_latent_h) * int(rp.target_latent_w)
            ctypes.memset(int(rp.latent_out), 0, n * 4)
            return 0

    class _PassthroughVae:
        def denormalize_latents(self, z: torch.Tensor) -> torch.Tensor:
            return z

        def decode(self, z: torch.Tensor, return_dict: bool = False) -> tuple[torch.Tensor]:
            _ = return_dict
            return (torch.zeros((1, 3, int(z.shape[2]), 2160, 3840), dtype=torch.float32),)

        def denormalize_pixels(self, s: torch.Tensor, *, clamp: bool = True) -> torch.Tensor:
            return s.clamp(0.0, 1.0) if clamp else s

    spy_lib = _OrderSpyLib()
    handle = QFEngineHandle.create(
        spy_lib, weights_path=str(h3_w), device_id=0, create_cfg={"model_arch": "minimax_h3"}
    )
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
    xfm = QuantFuncMiniMaxH3Transformer3DModel(
        handle=handle,
        config=h3_cfg,
        preset=PresetMetadata.from_file(bundled_preset_dir("minimax_h3") / "preset.json"),
        engine_config=EngineConfig(model_arch="minimax_h3"),
        torch_dtype=torch.float32,
    )
    try:
        pipe_ic = ohr.load_openh3_regenerate_pipeline(
            transformer=xfm,
            vae=_PassthroughVae(),
            variant="regenerate_2k_ic",
            upscale_model_path=up_w,
            silence_audio_path=sil_4d,
            _lib=spy_lib,
        )
        aud_init = torch.full((1, 32, 2, 4), 10.0, dtype=torch.float32)

        # (a) 2k_ic 4-step: session_begin BEFORE tile 0 set_roi, low-res ref bound + hardcoded ref_patch_*, sparse disabled, audio updated!
        spy_lib.tile_aud_vel_scale = 0.5
        low_res_in = torch.full((1, 24, 2, 16, 30), 0.75, dtype=torch.float32)
        captured_ref_vals: list[float] = []
        orig_set_av = xfm.set_av_conditions

        def _spy_set_av(*a: Any, **kw: Any) -> Any:
            refs = kw.get("refs") or []
            if refs and "latent" in refs[0]:
                captured_ref_vals.append(float(refs[0]["latent"].mean().item()))
            return orig_set_av(*a, **kw)

        xfm.set_av_conditions = _spy_set_av  # type: ignore[method-assign]
        try:
            res_4 = pipe_ic(
                low_res_in,
                audio_latents=aud_init.clone(),
                target_resolution="4k",
                refine_steps=4,
                freeze_clean_audio=False,
            )
        finally:
            xfm.set_av_conditions = orig_set_av  # type: ignore[method-assign]
        assert captured_ref_vals == [pytest.approx(0.75)]  # non-zero low-res ref bound (kills zero-ref mutation)
        assert spy_lib.events[0][0] == "session_begin"
        assert spy_lib.events[1][0] == "set_roi"
        assert spy_lib.events[2][0] == "step_av"
        # Cleanup order: set_roi(None) MUST precede session_end()
        end_idx = [i for i, e in enumerate(spy_lib.events) if e[0] == "session_end"][-1]
        assert spy_lib.events[end_idx - 1] == ("set_roi", None)
        assert spy_lib.events[0][1]["num_steps"] == 4
        assert spy_lib.events[0][1]["options"]["sparse"] == {"enabled": False}
        assert spy_lib.events[0][1]["options"]["block_cache_thresh"] == 0.0
        assert spy_lib.events[0][1]["options"]["step_cache_thresh"] == 0.0
        assert spy_lib.events[0][1]["options"]["av_sigma_shift_video"] == pytest.approx(12.0)
        assert spy_lib.events[0][1]["options"]["av_sigma_shift_audio"] == pytest.approx(3.0)
        assert len(spy_lib.events[0][1]["options"]["av_conds"]) == 1
        assert spy_lib.events[0][1]["options"]["av_conds"][0]["kind"] == "video"
        assert spy_lib.events[0][1]["options"]["av_conds"][0]["latent_dims"] == [1, 24, 2, 16, 30]
        # Hardcoded independent expected ref_patch_* for ref_grid=(8, 15) on 4K (68, 120) — zero helper tautology!
        first_15_rois = [e[1] for e in spy_lib.events if e[0] == "set_roi"][:15]
        expected_ic_rois = [
            (0, 0, 68, 120, 0, 0, 4, 4),
            (0, 22, 68, 120, 0, 2, 4, 5),
            (0, 44, 68, 120, 0, 5, 4, 5),
            (0, 66, 68, 120, 0, 8, 4, 5),
            (0, 88, 68, 120, 0, 11, 4, 4),
            (18, 0, 68, 120, 2, 0, 4, 4),
            (18, 22, 68, 120, 2, 2, 4, 5),
            (18, 44, 68, 120, 2, 5, 4, 5),
            (18, 66, 68, 120, 2, 8, 4, 5),
            (18, 88, 68, 120, 2, 11, 4, 4),
            (36, 0, 68, 120, 4, 0, 4, 4),
            (36, 22, 68, 120, 4, 2, 4, 5),
            (36, 44, 68, 120, 4, 5, 4, 5),
            (36, 66, 68, 120, 4, 8, 4, 5),
            (36, 88, 68, 120, 4, 11, 4, 4),
        ]
        assert first_15_rois == expected_ic_rois
        assert first_15_rois[1][5] == 2  # tile 1 ref x0 (independent literal)
        assert first_15_rois[0][4:] == (0, 0, 4, 4)
        assert first_15_rois[-1][4:] == (4, 11, 4, 4)
        # Average audio velocity per step over 15 tiles: mean(ry0 + rx0 + 1) * 0.5
        mean_v = (sum(r[4] + r[5] + 1 for r in expected_ic_rois) / 15.0) * 0.5
        sig4 = ohr.build_openh3_regen_sigmas("regenerate_2k_ic", 4)
        exp_aud = 10.0 + sum((sig4[i + 1] - sig4[i]) * mean_v for i in range(4))
        assert torch.allclose(res_4.audio_latents, torch.full_like(aud_init, exp_aud), atol=1e-4)
        assert xfm._av_conditions is None  # cleaned up after call
        assert xfm._regen_session_options is None
        assert xfm._audio_cond_noise_aug == pytest.approx(1.0)

        # (a2) Per-tile distinct video velocity + mutation (forcing flat weights=1 breaks weighted blend!)
        spy_lib.events.clear()
        spy_lib.steps.clear()
        spy_lib.sessions.clear()
        spy_lib.tile_aud_vel_scale = 0.0
        spy_lib.tile_vid_vel_fn = lambda py0, px0: float(py0 + px0)
        res_blend = pipe_ic(
            low_res_in,
            audio_latents=aud_init.clone(),
            target_resolution="4k",
            refine_steps=3,
            freeze_clean_audio=True,
        )
        orig_mk_w = ohr._make_axis_blend_weights_1d
        ohr._make_axis_blend_weights_1d = lambda length, *_a, device=None, torch_mod=torch, **_kw: torch_mod.ones(
            length, dtype=torch.float32, device=device
        )
        try:
            res_flat = pipe_ic(
                low_res_in,
                audio_latents=aud_init.clone(),
                target_resolution="4k",
                refine_steps=3,
                freeze_clean_audio=True,
            )
        finally:
            ohr._make_axis_blend_weights_1d = orig_mk_w
            spy_lib.tile_vid_vel_fn = None
        assert not torch.allclose(res_blend.latents, res_flat.latents, atol=1e-3)

        # (a3) Non-finite video and audio velocity outputs rejected fail-closed
        spy_lib.tile_vid_vel_fn = lambda _py0, _px0: float("inf")
        try:
            with pytest.raises(RuntimeError, match="non-finite video velocity"):
                pipe_ic(low_res_in, target_resolution="1080p", refine_steps=3, tile_mode="full")
        finally:
            spy_lib.tile_vid_vel_fn = None
        spy_lib.force_nonfinite_aud_vel = True
        try:
            with pytest.raises(RuntimeError, match="non-finite audio velocity"):
                pipe_ic(
                    low_res_in,
                    audio_latents=aud_init.clone(),
                    target_resolution="1080p",
                    refine_steps=3,
                    tile_mode="full",
                )
        finally:
            spy_lib.force_nonfinite_aud_vel = False

        # (a4) Teardown exception isolation: use tiled mode so set_roi(None) fails strictly inside finally:
        spy_lib.tile_vid_vel_fn = lambda _py0, _px0: float("nan")
        spy_lib.fail_roi_reset = True
        try:
            with pytest.raises(RuntimeError, match="non-finite video velocity"):
                pipe_ic(low_res_in, target_resolution="1080p", refine_steps=3, tile_mode="tiled")
        finally:
            spy_lib.tile_vid_vel_fn = None
            spy_lib.fail_roi_reset = False
        assert xfm._av_conditions is None
        spy_lib.events.clear()
        spy_lib.fail_roi_reset = True
        try:
            with pytest.raises(RuntimeError, match="injected roi reset failure"):
                pipe_ic(low_res_in, target_resolution="1080p", refine_steps=3, tile_mode="tiled")
        finally:
            spy_lib.fail_roi_reset = False
        assert any(e[0] == "session_end" for e in spy_lib.events)
        assert xfm._av_conditions is None
        assert xfm._regen_session_options is None

        # (b) freeze_clean_audio=True returns original input object unchanged
        spy_lib.events.clear()
        spy_lib.steps.clear()
        spy_lib.sessions.clear()
        aud_orig = aud_init.clone()
        res_frozen = pipe_ic(
            torch.zeros((1, 24, 2, 16, 30), dtype=torch.float32),
            audio_latents=aud_orig,
            target_resolution="1080p",
            refine_steps=3,
            freeze_clean_audio=True,
        )
        assert spy_lib.sessions[0]["num_steps"] == 3
        assert spy_lib.sessions[0]["options"]["sparse"] == {"enabled": False}
        assert spy_lib.sessions[0]["options"]["freeze_clean_audio"] is True
        assert res_frozen.audio_latents is aud_orig
        assert torch.equal(res_frozen.audio_latents, aud_orig)

        # (c) 8-step hf8 preserves sparse (must NOT inject sparse={"enabled": False})
        spy_lib.events.clear()
        spy_lib.steps.clear()
        spy_lib.sessions.clear()
        pipe_ic(
            torch.zeros((1, 24, 2, 16, 30), dtype=torch.float32),
            audio_latents=aud_init.clone(),
            target_resolution="1080p",
            refine_steps=8,
            tile_mode="full",
        )
        assert spy_lib.sessions[0]["num_steps"] == 8
        assert "sparse" not in spy_lib.sessions[0]["options"]

        # (d) NaN input rejected fail-closed and never leaks raw latent_ptr hex address
        bad_lat = torch.zeros((1, 24, 2, 16, 30), dtype=torch.float32)
        bad_lat[0, 0, 0, 0, 0] = float("nan")
        with pytest.raises(ValueError, match="NaN or Inf") as exc_info:
            pipe_ic(bad_lat, target_resolution="1080p", refine_steps=3)
        assert "0x" not in str(exc_info.value).lower()
        assert "latent_ptr" not in str(exc_info.value).lower()

        # Also verify NaN reference latent injected via upscaler output fails closed with zero pointer leak
        orig_up_fn = spy_lib.qf_upscaler_run._fn

        def _nan_up_run(_u: Any, rp_ptr: Any) -> int:
            rp = rp_ptr._obj
            n = int(rp.in_dims[0]) * int(rp.in_dims[1]) * int(rp.target_latent_t) * int(rp.target_latent_h) * int(rp.target_latent_w)
            buf = (ctypes.c_float * n).from_address(int(rp.latent_out))
            for i in range(n):
                buf[i] = 0.0
            buf[0] = float("nan")
            return 0

        spy_lib.qf_upscaler_run._fn = _nan_up_run
        try:
            with pytest.raises(RuntimeError, match="non-finite") as exc_up:
                pipe_ic(torch.zeros((1, 24, 2, 16, 30), dtype=torch.float32), target_resolution="1080p", refine_steps=3)
            assert "0x" not in str(exc_up.value).lower()
            assert "latent_ptr" not in str(exc_up.value).lower()
        finally:
            spy_lib.qf_upscaler_run._fn = orig_up_fn

        # (e) create_rank_pinned_view deep-copies _regen_session_options without aliasing
        xfm._set_regen_session_options({"sample_sigmas": [0.9, 0.0], "sparse": {"enabled": False}})
        view0 = xfm.create_rank_pinned_view(0)
        assert view0._regen_session_options == {"sample_sigmas": [0.9, 0.0], "sparse": {"enabled": False}}
        view0._regen_session_options["sparse"]["enabled"] = True  # type: ignore[index]
        assert xfm._regen_session_options["sparse"]["enabled"] is False  # type: ignore[index]
        xfm._set_regen_session_options(None)

        # (f) t_lat=37 (124 frames) auto-frames real production BF16 [2, 32, 207] to exact audio_dims=[1,32,2,207]
        pipe_prod_sil = ohr.load_openh3_regenerate_pipeline(
            transformer=xfm,
            vae=_PassthroughVae(),
            variant="regenerate_2k",
            upscale_model_path=up_w,
            silence_audio_path=sil_prod,
            _lib=spy_lib,
        )
        spy_lib.sessions.clear()
        spy_lib.steps.clear()
        pipe_prod_sil(
            torch.zeros((1, 24, 37, 8, 8), dtype=torch.float32),
            target_resolution="1080p",
            refine_steps=1,
            tile_mode="full",
        )
        assert spy_lib.sessions[0]["options"]["audio_dims"] == [1, 32, 2, 207]

        # (g) 2D [64, 124]: freeze=False returns updated canonical 4D; freeze=True returns original input object unchanged
        aud_2d = torch.full((64, 124), 2.0, dtype=torch.float32)
        aud_2d_frz = aud_2d.clone()
        spy_lib.tile_aud_vel_scale = 0.25
        res_2d_upd = pipe_prod_sil(
            torch.zeros((1, 24, 2, 8, 8), dtype=torch.float32),
            audio_latents=aud_2d.clone(),
            target_resolution="1080p",
            refine_steps=1,
            tile_mode="full",
            freeze_clean_audio=False,
        )
        res_2d_frz = pipe_prod_sil(
            torch.zeros((1, 24, 2, 8, 8), dtype=torch.float32),
            audio_latents=aud_2d_frz,
            target_resolution="1080p",
            refine_steps=1,
            tile_mode="full",
            freeze_clean_audio=True,
        )
        assert tuple(res_2d_upd.audio_latents.shape) == (1, 32, 2, 124)
        assert res_2d_frz.audio_latents is aud_2d_frz
        assert tuple(res_2d_frz.audio_latents.shape) == (64, 124)
        assert not torch.allclose(res_2d_upd.audio_latents, torch.full((1, 32, 2, 124), 2.0))

        # (h) Non-floating video latents rejected fail-closed at pipeline entrypoint
        for bad_vdt in (torch.int64, torch.bool):
            with pytest.raises(ValueError, match="floating-point"):
                pipe_prod_sil(
                    torch.zeros((1, 24, 2, 8, 8), dtype=bad_vdt),
                    target_resolution="1080p",
                    refine_steps=1,
                )

        # (i) 2k_ic batch=2 rejected fail-closed; 2k_ic with caller pre-bound _av_conditions preserved
        with pytest.raises(ValueError, match="batch size 1"):
            pipe_ic(
                torch.zeros((2, 24, 2, 8, 8), dtype=torch.float32),
                audio_latents=torch.zeros((2, 32, 2, 4), dtype=torch.float32),
                target_resolution="1080p",
                refine_steps=3,
                tile_mode="full",
            )
        caller_ref = torch.ones((1, 24, 2, 68, 120), dtype=torch.float32)
        xfm.set_av_conditions(refs=[{"kind": "video", "latent": caller_ref}])
        try:
            pipe_ic(
                torch.zeros((1, 24, 2, 8, 8), dtype=torch.float32),
                audio_latents=aud_init.clone(),
                target_resolution="1080p",
                refine_steps=3,
                tile_mode="full",
            )
            assert xfm._av_conditions is not None  # caller pre-bound conditions NOT cleared!
        finally:
            xfm.clear_av_conditions()

        # (j) batch=2 regenerate_2k single-GPU + bare object.__new__ missing _regen_session_options
        spy_lib.sessions.clear()
        spy_lib.events.clear()
        res_b2_sg = pipe_prod_sil(
            torch.zeros((2, 24, 2, 8, 8), dtype=torch.float32),
            audio_latents=torch.zeros((2, 32, 2, 4), dtype=torch.float32),
            target_resolution="1080p",
            refine_steps=1,
            tile_mode="full",
        )
        assert tuple(res_b2_sg.latents.shape)[0] == 2
        assert len(spy_lib.sessions) == 1
        assert spy_lib.events[0][0] == "session_begin"
        assert spy_lib.events[1][0] == "set_roi"
        assert spy_lib.events[2][0] == "step_av"

        bare = object.__new__(QuantFuncMiniMaxH3Transformer3DModel)
        torch.nn.Module.__init__(bare)
        bare._init_instance_locking()
        bare._engine_config = SimpleNamespace(parallel=None)
        bare._device_id = 0
        bare._handle = handle
        bare._default_steps = 4
        bare._audio_cond_noise_aug = 1.0
        bare._qf_device_anchor = torch.nn.Parameter(torch.empty(0, dtype=torch.float32), requires_grad=False)
        bare._clear_session_bind_caches = lambda: None  # type: ignore[method-assign]
        bare_v0 = bare.create_rank_pinned_view(0)
        assert bare_v0._regen_session_options is None
    finally:
        handle.destroy()

    # (k) batch=2 regenerate_2k with supports_cfg_parallel=True (both v0.0.30 pairs & v0.0.28 legacy symmetric)
    for eng_ver in ((0, 0, 30), (0, 0, 28)):
        cfg_lib = _OrderSpyLib()
        cfg_lib._qf_engine_version = eng_ver
        h_cfg = QFEngineHandle.create(
            cfg_lib,
            weights_path=str(h3_w),
            device_id=0,
            create_cfg={"model_arch": "minimax_h3", "parallel": {"devices": [0, 1], "strategy": "cfg_parallel"}},
        )
        xfm_cfg = QuantFuncMiniMaxH3Transformer3DModel(
            handle=h_cfg,
            config=h3_cfg,
            preset=PresetMetadata.from_file(bundled_preset_dir("minimax_h3") / "preset.json"),
            engine_config=EngineConfig(model_arch="minimax_h3", parallel={"devices": [0, 1], "strategy": "cfg_parallel"}),
            torch_dtype=torch.float32,
        )
        try:
            assert xfm_cfg.supports_cfg_parallel() is True
            pipe_cfg = ohr.load_openh3_regenerate_pipeline(
                transformer=xfm_cfg,
                vae=_PassthroughVae(),
                variant="regenerate_2k",
                upscale_model_path=up_w,
                silence_audio_path=sil_prod,
                _lib=cfg_lib,
            )
            pe_b2 = torch.ones((2, 4, 64), dtype=torch.float32)
            pe_b2[1] = 2.0  # distinct cond/uncond branches
            res_b2 = pipe_cfg(
                torch.zeros((2, 24, 2, 8, 8), dtype=torch.float32),
                prompt_embeds=pe_b2,
                audio_latents=torch.zeros((2, 32, 2, 4), dtype=torch.float32),
                target_resolution="1080p",
                refine_steps=2,
                tile_mode="full",
            )
            assert tuple(res_b2.latents.shape)[0] == 2
            assert len(cfg_lib.sessions) == 1, f"ver={eng_ver} reopened session: {cfg_lib.sessions}"
            assert cfg_lib.events[0][0] == "session_begin"
            assert cfg_lib.events[1][0] == "set_roi"
            assert cfg_lib.events[2][0] == "step_av"
            assert cfg_lib.sessions[0]["options"]["audio_dims"] == [2, 32, 2, 4]

            # batch=2 + cfg_parallel + tiled (4 tiles on 1080p): MUST keep single session and NEVER wipe step_roi!
            cfg_lib.sessions.clear()
            cfg_lib.events.clear()
            cfg_lib.steps.clear()
            res_b2_t = pipe_cfg(
                torch.zeros((2, 24, 2, 8, 8), dtype=torch.float32),
                prompt_embeds=pe_b2,
                audio_latents=torch.zeros((2, 32, 2, 4), dtype=torch.float32),
                target_resolution="1080p",
                refine_steps=2,
                tile_mode="tiled",
            )
            assert tuple(res_b2_t.latents.shape)[0] == 2
            assert len(cfg_lib.sessions) == 1, f"ver={eng_ver} tiled cfg_parallel reopened session!"
            assert cfg_lib.events[0][0] == "session_begin"
            assert cfg_lib.events[1][0] == "set_roi" and cfg_lib.events[1][1] is not None
            assert cfg_lib.events[2][0] == "step_av"
            end_positions = [i for i, e in enumerate(cfg_lib.events) if e[0] == "session_end"]
            assert len(end_positions) == 1 and cfg_lib.events[end_positions[0] - 1] == ("set_roi", None)
        finally:
            xfm_cfg.close()

    # (l) Upstream set_cache(block_cache, step_cache) disabled & 15 distinct cfg_context_key per step + reset_request_state() + malformed prompt_embeds
    cache_lib = _OrderSpyLib()
    h_cache = QFEngineHandle.create(
        cache_lib, weights_path=str(h3_w), device_id=0, create_cfg={"model_arch": "minimax_h3"}
    )
    xfm_cache = QuantFuncMiniMaxH3Transformer3DModel(
        handle=h_cache,
        config=h3_cfg,
        preset=PresetMetadata.from_file(bundled_preset_dir("minimax_h3") / "preset.json"),
        engine_config=EngineConfig(model_arch="minimax_h3"),
        torch_dtype=torch.float32,
    )
    xfm_cache.set_cache(block_cache=0.2, step_cache=0.15, step_cache_diff_beta=0.3)
    try:
        # Malformed prompt_embeds (2D, wrong text_dim, empty seq_len=0) rejected BEFORE session_begin
        for bad_pe in (
            torch.zeros((1, 64), dtype=torch.float32),
            torch.zeros((1, 2, 63), dtype=torch.float32),
            torch.zeros((1, 0, 64), dtype=torch.float32),
        ):
            with pytest.raises(ValueError, match="encoder_hidden_states"):
                xfm_cache._begin_regen_session(
                    tile_latent=torch.zeros((1, 24, 2, 64, 64), dtype=torch.float32),
                    audio_latent=None,
                    encoder_hidden_states=bad_pe,
                    sigma0=0.5,
                )
        assert len(cache_lib.sessions) == 0

        pipe_cache = ohr.load_openh3_regenerate_pipeline(
            transformer=xfm_cache,
            vae=_PassthroughVae(),
            variant="regenerate_2k",
            upscale_model_path=up_w,
            silence_audio_path=sil_prod,
            _lib=cache_lib,
        )
        pipe_cache(
            torch.zeros((1, 24, 2, 16, 30), dtype=torch.float32),
            audio_latents=torch.zeros((1, 32, 2, 4), dtype=torch.float32),
            target_resolution="4k",
            refine_steps=1,
        )
        assert cache_lib.sessions[0]["options"]["block_cache_thresh"] == 0.0
        assert cache_lib.sessions[0]["options"]["step_cache_thresh"] == 0.0
        assert cache_lib.sessions[0]["options"].get("step_cache_diff_beta", 0.0) == 0.0
        assert len(cache_lib.steps) == 15
        tile_ctx_keys = [s["cfg_context_key"] for s in cache_lib.steps]
        assert len(set(tile_ctx_keys)) == 15

        # reset_request_state() clears BOTH _regen_session_options and _regen_tile_salt
        xfm_cache._set_regen_session_options({"sharp_strength": 0.5})
        xfm_cache._set_regen_tile_salt(7)
        xfm_cache.reset_request_state()
        assert xfm_cache._regen_session_options is None
        assert xfm_cache._regen_tile_salt is None
    finally:
        xfm_cache.close()

    # (m) v0.0.30 2k_ic preserves caller audio_cond_noise_aug (0.37) across cleanup (never resets to 1.0)
    aug_lib = _OrderSpyLib()
    aug_lib._qf_engine_version = (0, 0, 30)
    aug_lib.qf_version = lambda: b"0.0.30"  # type: ignore[method-assign]
    aug_lib.qf_set_host_oom_reclaim_cb = _FakeSym(lambda *_a: 0)  # type: ignore[attr-defined]
    h_aug = QFEngineHandle.create(
        aug_lib, weights_path=str(h3_w), device_id=0, create_cfg={"model_arch": "minimax_h3"}
    )
    xfm_aug = QuantFuncMiniMaxH3Transformer3DModel(
        handle=h_aug,
        config=h3_cfg,
        preset=PresetMetadata.from_file(bundled_preset_dir("minimax_h3") / "preset.json"),
        engine_config=EngineConfig(model_arch="minimax_h3"),
        torch_dtype=torch.float32,
    )
    try:
        xfm_aug._audio_cond_noise_aug = 0.37
        pipe_aug = ohr.load_openh3_regenerate_pipeline(
            transformer=xfm_aug,
            vae=_PassthroughVae(),
            variant="regenerate_2k_ic",
            upscale_model_path=up_w,
            silence_audio_path=sil_4d,
            _lib=aug_lib,
        )
        pipe_aug(
            torch.zeros((1, 24, 2, 16, 30), dtype=torch.float32),
            audio_latents=torch.full((1, 32, 2, 4), 1.0, dtype=torch.float32),
            target_resolution="1080p",
            refine_steps=3,
            tile_mode="full",
        )
        assert xfm_aug._av_conditions is None
        assert xfm_aug._audio_cond_noise_aug == pytest.approx(0.37)

        # (n) 2K-IC keeps odd low-res ref [1,24,2,45,80] unpadded, requires ceil(45/2)=23 rows, & checks exact blend weight 0.119797
        aug_lib.sessions.clear()
        aug_lib.events.clear()
        odd_ref = torch.full((1, 24, 2, 45, 80), 2.5, dtype=torch.float32)
        pipe_aug(
            odd_ref,
            audio_latents=torch.full((1, 32, 2, 4), 1.0, dtype=torch.float32),
            target_resolution="4k",
            refine_steps=3,
        )
        av_c0 = aug_lib.sessions[0]["options"]["av_conds"][0]
        assert av_c0["latent_dims"] == [1, 24, 2, 45, 80]
        # Independent projection check for ref_grid=(ceil(45/2)=23, ceil(80/2)=40) onto 4K 68x120 first/last tiles
        odd_rois = [e[1] for e in aug_lib.events if e[0] == "set_roi"][:15]
        assert odd_rois[0][4:] == (0, 0, 11, 11)
        assert odd_rois[-1][4:] == (12, 29, 11, 11)
        # Odd ref keep_mask MUST require ceil(45/2)=23 rows (2*23*40=1840), rejecting floor=22 (1760)
        import base64

        km_ok = base64.b64encode(b"\xff" * ((2 * 23 * 40 + 7) // 8)).decode("ascii")
        km_floor = base64.b64encode(b"\xff" * ((2 * 22 * 40 + 7) // 8)).decode("ascii")
        xfm_aug.set_av_conditions(refs=[{"kind": "video", "latent": odd_ref, "keep_mask_b64": km_ok}])
        xfm_aug.clear_av_conditions()
        xfm_aug._audio_cond_noise_aug = 0.37
        with pytest.raises(ValueError, match="keep_mask"):
            xfm_aug.set_av_conditions(refs=[{"kind": "video", "latent": odd_ref, "keep_mask_b64": km_floor}])
        # Exact normalized blend weight at 4K horizontal seam x=48 (kills squaring weights -> 0.018187!)
        tp_4k = ohr._build_openh3_tile_plans(68, 120, 32, 32, 4, patch=2, device=torch.device("cpu"))
        _acc = torch.zeros((64, 120), dtype=torch.float32)
        _wt = torch.zeros((64, 120), dtype=torch.float32)
        for _y0, _y1, _x0, _x1, _roi, _m in tp_4k:
            if _y0 == 0 and _x0 in (0, 44):
                _val = 0.0 if _x0 == 0 else 1.0
                _m2d = _m[0, 0, 0]
                _acc[_y0:_y1, _x0:_x1] += _val * _m2d
                _wt[_y0:_y1, _x0:_x1] += _m2d
        w_seam_48 = float((_acc[0, 48] / _wt[0, 48]).item())
        assert abs(w_seam_48 - 0.119797) < 1e-4

        # Also assert default silence file keeps public BF16 [1, T, 64] rank & dtype when freeze_clean_audio=True
        sil_bf16_pub = tmp_path / "sil_bf16_pub.safetensors"
        pub_arr = torch.full((1, 124, 64), 0.25, dtype=torch.bfloat16)
        _write_safetensors_raw(
            sil_bf16_pub,
            {"audio_latent": ("BF16", [1, 124, 64], pub_arr.view(torch.uint16).numpy().tobytes())},
        )
        pipe_sil_pub = ohr.load_openh3_regenerate_pipeline(
            transformer=xfm_aug,
            vae=_PassthroughVae(),
            variant="regenerate_2k",
            upscale_model_path=up_w,
            silence_audio_path=sil_bf16_pub,
            _lib=aug_lib,
        )
        res_sil_pub = pipe_sil_pub(
            torch.zeros((1, 24, 2, 16, 30), dtype=torch.float32),
            target_resolution="1080p",
            refine_steps=1,
            tile_mode="full",
            freeze_clean_audio=True,
        )
        assert res_sil_pub.audio_latents.dtype == torch.bfloat16
        assert tuple(res_sil_pub.audio_latents.shape) == (1, 8, 64)

        # (o) auto VRAM-tier tile sizing: 12287->64, 12288->112, 20479->112, 20480->160, min(hw, env), overlap after resolve, upscaler receives eff_tile_size
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(ohr, "_query_device_vram_mb", lambda _d=0: None)
            for mb, exp in (("12287", 64), ("12288", 112), ("20479", 112), ("20480", 160)):
                mp.setenv("QF_VRAM_BUDGET_MB", mb)
                assert ohr._resolve_effective_latent_tile_size("auto", 64) == exp
            mp.setenv("QF_VRAM_BUDGET_MB", "24576")
            assert ohr._resolve_effective_latent_tile_size("auto", 80) == 80
            assert ohr._resolve_effective_latent_tile_size("tiled", 64) == 64
            mp.setattr(ohr, "_query_device_vram_mb", lambda _d=0: 8192.0)
            assert ohr._resolve_effective_latent_tile_size("auto", 64) == 64  # min(hw=8192, env=24576)
            mp.setattr(ohr, "_query_device_vram_mb", lambda _d=0: 24576.0)
            mp.setenv("QF_VRAM_BUDGET_MB", "16384")
            seen_eff_tiles: list[tuple[int, int, int]] = []
            orig_up_fn_o = aug_lib.qf_upscaler_run._fn

            def _spy_up_tile(u: Any, rp_ptr: Any) -> int:
                rp = rp_ptr._obj
                seen_eff_tiles.append((int(rp.tile_h), int(rp.tile_w), int(rp.tile_overlap)))
                return orig_up_fn_o(u, rp_ptr)

            aug_lib.qf_upscaler_run._fn = _spy_up_tile
            try:
                # auto + QF_VRAM_BUDGET_MB=16384 (eff=112) + latent_tile_overlap=64 MUST be accepted & forwarded!
                pipe_sil_pub(
                    torch.zeros((1, 24, 2, 16, 30), dtype=torch.float32),
                    target_resolution="1080p",
                    refine_steps=1,
                    tile_mode="auto",
                    latent_tile_size=64,
                    latent_tile_overlap=64,
                )
            finally:
                aug_lib.qf_upscaler_run._fn = orig_up_fn_o
            # 16x30 -> 68x120 (4.0x) cascades 2 hops (32x60 -> 68x120); both hops receive (112, 112, 64).
            assert seen_eff_tiles == [(112, 112, 64), (112, 112, 64)]

        # (p) Entry CA_SHRP_BUSY prevention, end_session_if_open raising & end_session()=False skip clear, step_av status 2 cleanup order
        sharp_w = tmp_path / "sharp_r2.safetensors"
        _write_safetensors_raw(
            sharp_w,
            {
                "transformer.transformer_blocks.0.adaln_proj.linear.curve_A.weight": ("F32", [1, 1], b"\x00" * 4),
                "transformer.transformer_blocks.0.adaln_proj.linear.curve_B.weight": ("F32", [1, 1], b"\x00" * 4),
            },
        )
        busy_calls: list[tuple[Any, float]] = []

        def _busy_sharp(_xfm: Any, sp: Any, _cp: Any, st: Any) -> int:
            if aug_lib._active_sessions:
                return 6  # QF_ERR_BUSY / CA_SHRP_BUSY if session still active!
            busy_calls.append((sp, float(getattr(st, "value", st))))
            aug_lib.events.append(("clear_sharp" if sp is None else "set_sharp", float(getattr(st, "value", st))))
            return 0

        aug_lib.qf_xfm_set_sharp_branches = _FakeSym(_busy_sharp)  # type: ignore[method-assign]
        pipe_sharp_r2 = ohr.load_openh3_regenerate_pipeline(
            transformer=xfm_aug,
            vae=_PassthroughVae(),
            variant="regenerate_2k_ic",
            upscale_model_path=up_w,
            sharp_model_path=sharp_w,
            silence_audio_path=sil_4d,
            _lib=aug_lib,
        )
        # Pre-open a residual active session manually before calling pipe_sharp_r2 -> MUST close before set_sharp_branches!
        xfm_aug._begin_regen_session(
            tile_latent=torch.zeros((1, 24, 2, 64, 64), dtype=torch.float32),
            audio_latent=torch.zeros((1, 32, 2, 4), dtype=torch.float32),
            encoder_hidden_states=torch.zeros((1, 2, 64), dtype=torch.float32),
            sigma0=0.5,
        )
        assert len(aug_lib._active_sessions) == 1
        pipe_sharp_r2(
            torch.zeros((1, 24, 2, 16, 30), dtype=torch.float32),
            audio_latents=torch.zeros((1, 32, 2, 4), dtype=torch.float32),
            target_resolution="1080p",
            refine_steps=3,
            sharp_strength=0.5,
            tile_mode="full",
        )
        assert len(busy_calls) == 2 and busy_calls[0][1] == pytest.approx(0.5) and busy_calls[1] == (None, 0.0)

        # Real qf_xfm_step_av returning status 2: cleanup order MUST be set_roi(None) < session_end < clear_sharp!
        aug_lib.events.clear()
        busy_calls.clear()
        orig_step_r3 = aug_lib.qf_xfm_step_av._fn

        def _fail_step_av(_sess: Any, _pp: Any) -> int:
            return aug_lib._fail(2, "injected step_av failure")

        aug_lib.qf_xfm_step_av._fn = _fail_step_av
        try:
            with pytest.raises(Exception, match="injected step_av failure"):
                pipe_sharp_r2(
                    torch.zeros((1, 24, 2, 16, 30), dtype=torch.float32),
                    audio_latents=torch.zeros((1, 32, 2, 4), dtype=torch.float32),
                    target_resolution="1080p",
                    refine_steps=3,
                    sharp_strength=0.5,
                    tile_mode="full",
                )
        finally:
            aug_lib.qf_xfm_step_av._fn = orig_step_r3
        roi_n_idx = next(i for i, e in enumerate(aug_lib.events) if e == ("set_roi", None))
        end_s_idx = next(i for i, e in enumerate(aug_lib.events) if e[0] == "session_end")
        clr_idx = next(i for i, e in enumerate(aug_lib.events) if e == ("clear_sharp", 0.0))
        assert roi_n_idx < end_s_idx < clr_idx

        # _end_transformer_session: end_session() returning False -> (True, False)
        assert ohr._end_transformer_session(SimpleNamespace(end_session=lambda: False)) == (True, False)
        # end_session_if_open raising inside finally: sharp_bank_ clear MUST be skipped (zero CA_SHRP_BUSY)!
        busy_calls.clear()
        orig_end_if_open = xfm_aug.end_session_if_open
        end_calls_box = [0]

        def _raise_on_exit_end() -> tuple[bool, bool]:
            end_calls_box[0] += 1
            if end_calls_box[0] == 1:
                return orig_end_if_open()
            raise RuntimeError("exit end_session boom")

        xfm_aug.end_session_if_open = _raise_on_exit_end  # type: ignore[method-assign]
        try:
            with pytest.raises(RuntimeError, match="exit end_session boom"):
                pipe_sharp_r2(
                    torch.zeros((1, 24, 2, 16, 30), dtype=torch.float32),
                    audio_latents=torch.zeros((1, 32, 2, 4), dtype=torch.float32),
                    target_resolution="1080p",
                    refine_steps=3,
                    sharp_strength=0.5,
                    tile_mode="full",
                )
        finally:
            xfm_aug.end_session_if_open = orig_end_if_open  # type: ignore[method-assign]
            xfm_aug.end_session_if_open()
        assert len(busy_calls) == 1 and busy_calls[0][1] == pytest.approx(0.5)  # clear skipped!

        # sharp_strength=0.0 triggers proactive clear (None, 0.0)
        busy_calls.clear()
        pipe_sharp_r2(
            torch.zeros((1, 24, 2, 16, 30), dtype=torch.float32),
            audio_latents=torch.zeros((1, 32, 2, 4), dtype=torch.float32),
            target_resolution="1080p",
            refine_steps=3,
            sharp_strength=0.0,
            tile_mode="full",
        )
        assert busy_calls == [(None, 0.0)]

        # fail_session_end_status=2: MUST skip sharp clear (avoid CA_SHRP_BUSY) AND raise RuntimeError!
        busy_calls.clear()
        aug_lib.fail_session_end_status = 2
        try:
            with pytest.raises(RuntimeError, match="failed to end active engine session"):
                pipe_sharp_r2(
                    torch.zeros((1, 24, 2, 16, 30), dtype=torch.float32),
                    audio_latents=torch.zeros((1, 32, 2, 4), dtype=torch.float32),
                    target_resolution="1080p",
                    refine_steps=3,
                    sharp_strength=0.5,
                    tile_mode="full",
                )
        finally:
            aug_lib.fail_session_end_status = None
            xfm_aug.end_session_if_open()
        assert len(busy_calls) == 1 and busy_calls[0][1] == pytest.approx(0.5)  # clear skipped!

        # Independent finally recovery: set_staged_schedule(None) raising MUST NOT skip clearing _av_conditions / salts / aug!
        orig_set_sched = xfm_aug.set_staged_schedule

        def _boom_sched(s: Any) -> Any:
            if s is None:
                raise RuntimeError("sched restore boom")
            return orig_set_sched(s)

        xfm_aug.set_staged_schedule = _boom_sched  # type: ignore[method-assign]
        try:
            with pytest.raises(RuntimeError, match="sched restore boom"):
                pipe_aug(
                    torch.zeros((1, 24, 2, 16, 30), dtype=torch.float32),
                    audio_latents=torch.zeros((1, 32, 2, 4), dtype=torch.float32),
                    target_resolution="1080p",
                    refine_steps=3,
                    tile_mode="full",
                )
        finally:
            xfm_aug.set_staged_schedule = orig_set_sched  # type: ignore[method-assign]
        assert xfm_aug._av_conditions is None
        assert xfm_aug._regen_session_options is None
        assert xfm_aug._regen_tile_salt is None
        assert xfm_aug._audio_cond_noise_aug == pytest.approx(0.37)

        # Non-finite audio update output (huge finite velocity overflowing FP32 sum) fails closed
        def _huge_aud_step(sess: Any, params_ptr: Any) -> int:
            rc = _OrderSpyLib._qf_xfm_step_av(aug_lib, sess, params_ptr)
            if rc == 0:
                p = params_ptr._obj
                an = int(p.audio_dims[0]) * int(p.audio_dims[1]) * int(p.audio_dims[2]) * int(p.audio_dims[3])
                abuf = (ctypes.c_float * an).from_address(int(p.audio_velocity_out))
                for i in range(an):
                    abuf[i] = 1e38
            return rc

        orig_aug_step = aug_lib.qf_xfm_step_av._fn
        aug_lib.qf_xfm_step_av._fn = _huge_aud_step
        try:
            with pytest.raises(RuntimeError, match="audio update produced non-finite"):
                pipe_aug(
                    torch.zeros((1, 24, 2, 16, 30), dtype=torch.float32),
                    audio_latents=torch.full((1, 32, 2, 4), -3e38, dtype=torch.float32),
                    target_resolution="1080p",
                    refine_steps=3,
                    tile_mode="full",
                    freeze_clean_audio=False,
                )
        finally:
            aug_lib.qf_xfm_step_av._fn = orig_aug_step
    finally:
        xfm_aug.close()


