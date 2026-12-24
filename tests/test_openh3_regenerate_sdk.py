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
    arr = torch.arange(124 * 64, dtype=torch.float32).reshape(1, 124, 64)
    _write_safetensors_raw(sil, {"audio_latent": ("F32", [1, 124, 64], arr.numpy().tobytes())})
    assert tuple(ohr.load_silence_audio_124f(sil, 65).shape) == (1, 65, 64)
    assert tuple(ohr.load_silence_audio_124f(sil, 124).shape) == (1, 124, 64)
    p200 = ohr.load_silence_audio_124f(sil, 200)
    assert tuple(p200.shape) == (1, 200, 64) and torch.equal(p200[:, 123, :], p200[:, 199, :])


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
    assert seen["up_runs"] == 1 and seen["destroyed"] == 1 and seen["xfm_steps"] == 3
    assert seen["enc_ctx_shapes"] == [(1, 1, 64)] * 3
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
    assert seen["enc_ctx_shapes"][-2:] == [(1, 2, 64), (1, 2, 64)]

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
    assert sigmas_seen == pytest.approx([0.909375, 6.0 / 7.0, 2.0 / 3.0], rel=1e-6)
    assert float(res.latents.mean().item()) < 1.0  # Negative Euler integration step (s_next - s_cur < 0)
    assert res.frames is not None
    assert len(fake_lib.roi_calls) == 2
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

    s0 = ohr.build_openh3_regen_sigmas("regenerate_2k", 3)[0]
    exp_noise_42 = torch.randn(step0_seed42_a.shape, generator=torch.Generator(device="cpu").manual_seed(42), dtype=torch.float32)
    exp_cur0_42 = (1.0 - s0) * 0.25 + s0 * exp_noise_42
    exp_noise_99 = torch.randn(step0_seed99.shape, generator=torch.Generator(device="cpu").manual_seed(99), dtype=torch.float32)
    exp_cur0_99 = (1.0 - s0) * 0.25 + s0 * exp_noise_99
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
        assert fake_4k_lib.sessions[0]["width"] == 3840
        assert fake_4k_lib.sessions[0]["height"] == 2176  # 136 * 16, never unpadded 2160!
        assert fake_4k_lib.roi_records == [(handle_4k.xfm, (0, 0, 68, 120)), (handle_4k.xfm, None)]
        assert tuple(res_4k.latents.shape) == (1, 24, 2, 135, 240)
        assert tuple(res_4k.frames.shape) == (1, 3, 2, 2160, 3840)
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
    assert len(strict_lib.sharp_calls) == 1
    assert strict_lib.sharp_calls[0]["xfm_raw"] == handle.xfm
    assert strict_lib.sharp_calls[0]["xfm_val"] == live_xfm_val
    assert strict_lib.sharp_calls[0]["strength"] == pytest.approx(0.6)
    assert len(strict_lib.roi_calls) == 2
    assert strict_lib.roi_calls[0]["xfm_raw"] == handle.xfm and strict_lib.roi_calls[0]["roi"] is not None
    assert strict_lib.roi_calls[1]["xfm_raw"] == handle.xfm and strict_lib.roi_calls[1]["roi"] is None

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
        orig_qf_step = lib.qf_xfm_step._fn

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
            mp.setattr(QuantFuncBaseTransformer, "_build_step_params", staticmethod(_spy_build))
            mp.setattr(lib.qf_xfm_step, "_fn", _spy_qf_step)

            # 1) Positive: transformer on cuda:0 + CPU latents/prompt_embeds -> upscaler & step run on cuda:0
            res_cuda = pipe(cpu_lat, prompt_embeds=cpu_pe, target_resolution="1080p", refine_steps=3)
            assert res_cuda.frames is not None
            assert res_cuda.latents.device == torch.device("cuda:0")
            assert lib.up_runs[-1] == {"flags": 0, "producer_stream": 1}
            assert len(c_step_checks) == 3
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
                orig_cdll_step = lib_cdll.qf_xfm_step._fn
                mp.setattr(
                    lib_cdll.qf_xfm_step,
                    "_fn",
                    lambda sess, pp: (
                        cdll_checks.append(
                            {
                                "latent_in_dev": step_param_devs[-1]["latent_in_dev"],
                                "velocity_out_dev": step_param_devs[-1]["velocity_out_dev"],
                                "context_dev": step_param_devs[-1]["context_dev"],
                                "producer_stream": int(
                                    (pp._obj if hasattr(pp, "_obj") else pp.contents).producer_stream
                                ),
                            }
                        ),
                        orig_cdll_step(sess, pp),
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
                assert len(cdll_checks) == 3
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


