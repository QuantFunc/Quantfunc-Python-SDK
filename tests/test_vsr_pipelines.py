"""Pure-CPU unit tests for L4 VSR Pipelines (SeedVR2, RelayVSR, FlashVSR) & safe .pth bridge."""

from __future__ import annotations

import json
import os
import stat
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from quantfunc.models import vsr as mvsr
from quantfunc.native import errors
from quantfunc.pipelines import vsr as pvsr


def _write_safetensors_empty(path: Path) -> None:
    hdr = json.dumps({}).encode("utf-8")
    path.write_bytes(len(hdr).to_bytes(8, "little") + hdr)


def _bilinear_runner(**kwargs: Any) -> torch.Tensor:
    frames = kwargs["frames"]
    nchw = frames.permute(0, 3, 1, 2).float()
    up = torch.nn.functional.interpolate(
        nchw, size=(kwargs["out_h"], kwargs["out_w"]), mode="bilinear", align_corners=False
    )
    return up.permute(0, 2, 3, 1).to(dtype=frames.dtype)


def test_frame_grids_and_parallel_guards() -> None:
    assert mvsr.seedvr2_padded_frame_count(1) == 1
    assert mvsr.seedvr2_padded_frame_count(2) == 5
    assert mvsr.seedvr2_padded_frame_count(6) == 9
    assert mvsr.seedvr2_padded_frame_count(10) == 13

    assert mvsr.relayvsr_keyframes(1) == [0]
    assert mvsr.relayvsr_keyframes(16) == [0, 15]
    assert mvsr.relayvsr_keyframes(35) == [0, 15, 30, 34]

    assert mvsr.flashvsr_frame_plan(1) == (21, 25)
    assert mvsr.flashvsr_frame_plan(21) == (21, 25)
    assert mvsr.flashvsr_frame_plan(22) == (29, 33)

    ok_auto = mvsr.normalize_vsr_parallel_config(
        {"devices": [0, 1], "strategy": "auto"},
        sm_probe=lambda _i: 89,
        device_count_probe=lambda: 2,
    )
    assert ok_auto is not None and ok_auto["devices"] == [0, 1]

    ok_ns_auto = mvsr.normalize_vsr_parallel_config(
        SimpleNamespace(devices=[0, 1], strategy="auto", vae_strategy="auto"),
        sm_probe=lambda _i: 120,
        device_count_probe=lambda: 2,
    )
    assert isinstance(ok_ns_auto, dict) and ok_ns_auto["strategy"] == "auto"

    for bad_vsr_strat in ("stage_split", "pipeline_split"):
        with pytest.raises(ValueError, match="auto"):
            mvsr.normalize_vsr_parallel_config(
                SimpleNamespace(devices=[0, 1], strategy=bad_vsr_strat, vae_strategy="auto"),
                sm_probe=lambda _i: 120,
                device_count_probe=lambda: 2,
            )

    with pytest.raises(ValueError, match="PAR_HETEROG_SM"):
        mvsr.normalize_vsr_parallel_config(
            {"devices": [0, 1], "strategy": "auto"},
            sm_probe=lambda i: 89 if i == 0 else 86,
            device_count_probe=lambda: 2,
        )

    with pytest.raises(ValueError, match="VSR_PAR_ULYSSES_UNSUP"):
        mvsr.normalize_vsr_parallel_config(
            {"devices": [0, 1], "strategy": "ulysses_sp"},
            sm_probe=lambda _i: 89,
            device_count_probe=lambda: 2,
        )


def test_seedvr2_relayvsr_flashvsr_pipelines_and_video_audio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dit_s = tmp_path / "seedvr2_ema_3b.safetensors"
    vae_s = tmp_path / "seedvr2_ema_vae.safetensors"
    dit_r = tmp_path / "relayvsr_x4.safetensors"
    vae_r = tmp_path / "relayvsr_flash_vae.safetensors"
    dit_f = tmp_path / "flashvsr_1_3b.safetensors"
    tcd_f = tmp_path / "TCDecoder.pth"
    prm_f = tmp_path / "posi_prompt_emb.pth"
    for p in (dit_s, vae_s, dit_r, vae_r, dit_f):
        _write_safetensors_empty(p)
    torch.save({"dec.w": torch.ones((2, 2))}, tcd_f, _use_new_zipfile_serialization=False)
    torch.save(torch.ones((1, 4, 16)), prm_f, _use_new_zipfile_serialization=False)

    cache_dir = tmp_path / "cache"
    calls: list[dict[str, Any]] = []

    def _spy_runner(**kwargs: Any) -> torch.Tensor:
        calls.append(kwargs)
        return _bilinear_runner(**kwargs)

    # 1) SeedVR2: RGBA preservation + multi-tile + color_fix + upscale_video audio parity
    test_key = "qf_" + ("0" * 64)
    with pvsr.QuantFuncSeedVR2Pipeline.from_pretrained(
        dit_s,
        vae_s,
        api_key=test_key,
        parallel_config={"devices": [0, 1], "strategy": "auto"},
        cache_dir=cache_dir,
        runner=_spy_runner,
        sm_probe=lambda _i: 89,
        device_count_probe=lambda: 2,
    ) as spipe:
        assert spipe.api_key_present is True
        assert test_key not in repr(spipe)
        rgba = torch.rand((6, 32, 48, 4), dtype=torch.float32)
        out_rgba = spipe(
            rgba,
            target_resolution=128,
            batch_size=9,
            color_correction="lab",
            fidelity_blend=0.85,
            tile_size=128,
            tile_overlap=32,
        )
        assert tuple(out_rgba.shape) == (6, 128, 192, 4)
        assert torch.isfinite(out_rgba).all()
        assert len(calls) >= 2

        written: dict[str, Any] = {}
        audio_wave = torch.ones((2, 16000), dtype=torch.float32)
        out_mp4 = spipe.upscale_video(
            tmp_path / "in.mp4",
            tmp_path / "out.mp4",
            preserve_audio=True,
            _video_reader=lambda _p: (torch.rand((5, 32, 32, 3)), 30.0, audio_wave, 44100),
            _video_writer=lambda f, **kw: (written.update({"frames": f, **kw}) or Path(kw["output_path"])),
            target_resolution=64,
            tile_size=64,
            tile_overlap=16,
        )
        assert out_mp4 == tmp_path / "out.mp4"
        assert tuple(written["frames"].shape) == (5, 64, 64, 3)
        assert written["audio"] is audio_wave
        assert written["fps"] == 30.0
        assert written["audio_sample_rate"] == 44100

    # 2) RelayVSR: x4 + sparse keyframes + detail + frame mismatch mutation
    calls.clear()
    with pvsr.QuantFuncRelayVSRPipeline.from_pretrained(dit_r, vae_r, upscale_factor=4, runner=_spy_runner) as rpipe:
        out_r = rpipe(torch.rand((16, 16, 20, 3)), detail=1.5, color_correction="oklab", tile_size=64, tile_overlap=16)
        assert tuple(out_r.shape) == (16, 64, 80, 3)
        assert calls[0]["keyframes"] == [0, 15]

        # Mutation: video frame count mismatch aborts before writing output
        with monkeypatch.context() as mp:
            mp.setattr(
                pvsr.QuantFuncRelayVSRPipeline,
                "__call__",
                lambda _self, _frames, **_kw: torch.zeros((4, 64, 64, 3)),
            )
            with pytest.raises(ValueError, match="frame count mismatch"):
                rpipe.upscale_video(
                    tmp_path / "in.mp4",
                    tmp_path / "out.mp4",
                    _video_reader=lambda _p: (torch.rand((5, 16, 16, 3)), 24.0, torch.zeros((2, 1000)), 32000),
                    _video_writer=lambda f, **kw: Path(kw["output_path"]),
                )

    # 3) FlashVSR: non-ZIP .pth TCDecoder & prompt_emb bridge + LCSA + 25f pad
    # Default lq_proj_mode MUST be "buffer" (v1.0); explicit "causal" (v1.1) passes through; invalid rejected.
    _, _, f_vcfg = pvsr._mvsr.load_vsr_preset("flashvsr")
    assert f_vcfg["default_lq_proj_mode"] == "buffer"
    assert f_vcfg["lq_proj_modes"] == ["causal", "buffer"]
    calls.clear()
    with pvsr.QuantFuncFlashVSRPipeline.from_pretrained(
        dit_f,
        tcd_f,
        prompt_emb_path=prm_f,
        mode="tiny_long",
        upscale_factor=4,
        cache_dir=cache_dir,
        allowed_roots=[tmp_path],
        runner=_spy_runner,
    ) as fpipe_def:
        assert fpipe_def.transformer.lq_proj_mode == "buffer"
        fpipe_def(
            torch.rand((10, 24, 32, 3)),
            topk_ratio=2.0,
            kv_ratio=3.0,
            local_range=9,
            color_correction="wavelet",
            tile_size=128,
            tile_overlap=0,
        )
        assert calls[0]["lq_proj_mode"] == "buffer"
    calls.clear()
    with pvsr.QuantFuncFlashVSRPipeline.from_pretrained(
        dit_f,
        tcd_f,
        prompt_emb_path=prm_f,
        mode="tiny_long",
        lq_proj_mode="causal",
        upscale_factor=4,
        cache_dir=cache_dir,
        allowed_roots=[tmp_path],
        runner=_spy_runner,
    ) as fpipe_causal:
        assert fpipe_causal.transformer.lq_proj_mode == "causal"
        fpipe_causal(
            torch.rand((10, 24, 32, 3)),
            topk_ratio=2.0,
            kv_ratio=3.0,
            local_range=9,
            color_correction="wavelet",
            tile_size=128,
            tile_overlap=0,
        )
        assert calls[0]["lq_proj_mode"] == "causal"
    with pytest.raises(ValueError, match="lq_proj_mode"):
        pvsr.QuantFuncFlashVSRPipeline.from_pretrained(
            dit_f,
            tcd_f,
            prompt_emb_path=prm_f,
            lq_proj_mode="bogus",
            cache_dir=cache_dir,
            allowed_roots=[tmp_path],
            runner=_spy_runner,
        )

    calls.clear()
    with pvsr.QuantFuncFlashVSRPipeline.from_pretrained(
        dit_f,
        tcd_f,
        prompt_emb_path=prm_f,
        mode="tiny_long",
        lq_proj_mode="buffer",
        upscale_factor=4,
        cache_dir=cache_dir,
        allowed_roots=[tmp_path],
        runner=_spy_runner,
    ) as fpipe:
        assert fpipe.transformer.prompt_emb_path is not None
        assert fpipe.transformer.prompt_emb_path.endswith(".safetensors")
        out_f = fpipe(
            torch.rand((10, 24, 32, 3)),
            topk_ratio=2.0,
            kv_ratio=3.0,
            local_range=9,
            color_correction="wavelet",
            tile_size=128,
            tile_overlap=0,
        )
        assert tuple(out_f.shape) == (10, 96, 128, 3)
        assert calls[0]["effective_frames"] == 25
        with pytest.raises(ValueError):
            fpipe(torch.rand((2, 16, 16, 3)), local_range=8)


def test_sdk_legacy_bridge_security_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    models = tmp_path / "models"
    cache = tmp_path / "vsr_cache"
    models.mkdir()
    cache.mkdir()
    monkeypatch.setenv("QF_VSR_CACHE_DIR", str(cache))

    # Non-ZIP .pth single tensor (exercises unconditional f.seek(0))
    pth = models / "posi_prompt_emb.pth"
    torch.save(torch.zeros((1, 4, 16), dtype=torch.float16), pth, _use_new_zipfile_serialization=False)
    out = pvsr.ensure_safetensors_artifact(pth, allowed_roots=[models])
    assert out.startswith(str(cache)) and out.endswith(".safetensors")

    # Path escape & symlink & Windows reparse point & TOCTOU & ZIP bomb
    outside = tmp_path / "escape.pth"
    torch.save({"w": torch.zeros((2, 2))}, outside, _use_new_zipfile_serialization=False)
    with pytest.raises(ValueError):
        pvsr.ensure_safetensors_artifact(outside, allowed_roots=[models])

    sym = models / "sym.pth"
    os.symlink(pth, sym)
    with pytest.raises(ValueError, match="symlink|reparse"):
        pvsr.ensure_safetensors_artifact(sym, allowed_roots=[models])

    monkeypatch.setattr(os, "lstat", lambda *_a, **_kw: SimpleNamespace(st_mode=stat.S_IFREG | 0o644, st_size=64, st_dev=1, st_ino=1, st_file_attributes=0x0400))
    with pytest.raises(ValueError, match="reparse"):
        pvsr.ensure_safetensors_artifact(pth, allowed_roots=[models])
    monkeypatch.undo()

    monkeypatch.setattr(os, "fstat", lambda _fd: SimpleNamespace(st_mode=stat.S_IFREG | 0o644, st_size=64, st_dev=99, st_ino=88))
    with pytest.raises(ValueError, match="TOCTOU|mismatch"):
        pvsr.ensure_safetensors_artifact(pth, allowed_roots=[models])
    monkeypatch.undo()

    bomb = models / "bomb.pth"
    with zipfile.ZipFile(bomb, "w") as zf:
        zf.writestr("archive/data.pkl", b"x")
    orig_zip = zipfile.ZipFile

    class _BombZip:
        def __init__(self, *a: Any, **kw: Any) -> None:
            self._inner = orig_zip(*a, **kw)

        def __enter__(self) -> _BombZip:
            return self

        def __exit__(self, *a: Any) -> None:
            self._inner.close()

        def infolist(self) -> list[Any]:
            return [SimpleNamespace(file_size=5 * 1024 * 1024 * 1024)]

    monkeypatch.setattr(zipfile, "ZipFile", _BombZip)
    with pytest.raises(ValueError, match="4 GiB"):
        pvsr.ensure_safetensors_artifact(bomb, allowed_roots=[models])
    monkeypatch.undo()

    # CR #2 DEFECT-3: HF Hub symlinked .safetensors -> extensionless blob target must succeed & keep .safetensors path
    hf_root = models / "hf_hub"
    hf_blobs = hf_root / "blobs"
    hf_snap = hf_root / "snapshots" / "rev001"
    hf_blobs.mkdir(parents=True)
    hf_snap.mkdir(parents=True)
    blob_target = hf_blobs / ("a" * 64)
    _write_safetensors_empty(blob_target)
    hf_link = hf_snap / "relayvsr_x4.safetensors"
    os.symlink(os.path.relpath(blob_target, hf_snap), hf_link)
    out_hf = pvsr.ensure_safetensors_artifact(hf_link, allowed_roots=[models])
    assert out_hf.endswith("relayvsr_x4.safetensors")
    assert Path(out_hf).read_bytes() == blob_target.read_bytes()

    # Symlinked .safetensors pointing to non-safetensors garbage blob -> rejected fail-closed
    bad_blob = hf_blobs / ("b" * 64)
    bad_blob.write_bytes(b"not a safetensors header at all")
    bad_link = hf_snap / "corrupt.safetensors"
    os.symlink(os.path.relpath(bad_blob, hf_snap), bad_link)
    with pytest.raises(ValueError):
        pvsr.ensure_safetensors_artifact(bad_link, allowed_roots=[models])

    # Symlinked .safetensors escaping allowed_roots -> rejected fail-closed
    outside_blob = tmp_path / ("c" * 64)
    _write_safetensors_empty(outside_blob)
    esc_link = hf_snap / "escape.safetensors"
    os.symlink(outside_blob, esc_link)
    with pytest.raises(ValueError, match="escapes"):
        pvsr.ensure_safetensors_artifact(esc_link, allowed_roots=[models])

    # Symlink located outside allowed_roots pointing to an in-root extensionless blob -> rejected fail-closed
    outside_link = tmp_path / "outside_link.safetensors"
    os.symlink(blob_target, outside_link)
    with pytest.raises(ValueError, match="escapes"):
        pvsr.ensure_safetensors_artifact(outside_link, allowed_roots=[models])

    # Zero leaked temp files
    assert [p for p in cache.iterdir() if ".tmp." in p.name] == []


def test_vsr_pipeline_auto_discovers_load_lib(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify SeedVR2/RelayVSR/FlashVSR auto-discover loader.load_lib() and obey Engine 0.0.28 C-API."""
    import ctypes

    from quantfunc.native import capi, loader

    dit = tmp_path / "seedvr2_ema_3b.safetensors"
    vae = tmp_path / "seedvr2_ema_vae.safetensors"
    dit_r = tmp_path / "relayvsr_x4.safetensors"
    vae_r = tmp_path / "relayvsr_flash_vae.safetensors"
    dit_f = tmp_path / "flashvsr_1_3b.safetensors"
    tcd_f = tmp_path / "TCDecoder.safetensors"
    for p in (dit, vae, dit_r, vae_r, dit_f, tcd_f):
        _write_safetensors_empty(p)

    load_calls: list[int] = []
    seen_steps: list[dict[str, Any]] = []
    seen_decode_dims: list[tuple[int, ...]] = []
    seen_decode_flags: list[int] = []
    seen_decode_latents: list[Any] = []
    seen_session_ctx_dims: list[tuple[int, int, int]] = []
    seen_vae_create_cfgs: list[dict[str, Any]] = []
    seen_decode_cond_dims: list[tuple[tuple[int, ...], tuple[int, ...], int]] = []
    seen_decode_cond_tensors: list[tuple[Any, Any]] = []

    class _AutoMockLib:
        _qf_engine_version = (0, 0, 28)

        def __init__(self) -> None:
            self.active_arch: str = "seedvr2"
            self.auth_configs: list[dict[str, Any]] = []
            self.call_order: list[str] = []

        def qf_version(self) -> bytes:
            return b"0.0.28"

        def qf_last_error(self) -> bytes:
            return b""

        def qf_auth_configure(self, cfg_ptr: Any) -> int:
            cfg = cfg_ptr._obj
            assert int(cfg.struct_size) == ctypes.sizeof(capi.QFAuthConfig)
            assert int(cfg.device_id) >= 0
            self.auth_configs.append(
                {
                    "server_url": cfg.server_url.decode("utf-8") if cfg.server_url else "",
                    "api_key": cfg.api_key.decode("utf-8") if cfg.api_key else "",
                    "cache_dir": cfg.cache_dir.decode("utf-8") if cfg.cache_dir else "",
                    "device_id": int(cfg.device_id),
                }
            )
            self.call_order.append("qf_auth_configure")
            return capi.QF_OK

        def qf_default_xfm_create_params(self) -> capi.QFXfmCreateParams:
            return capi.QFXfmCreateParams(struct_size=ctypes.sizeof(capi.QFXfmCreateParams))

        def qf_xfm_create(self, p_ptr: Any, out_ptr: Any) -> int:
            self.call_order.append("qf_xfm_create")
            raw_cfg = p_ptr._obj.config_json
            if raw_cfg:
                cfg = json.loads(raw_cfg.decode("utf-8"))
                self.active_arch = str(cfg.get("model_arch", "seedvr2"))
            out_ptr._obj.value = 0x3111
            return capi.QF_OK

        def qf_xfm_destroy(self, _x: Any) -> int:
            return capi.QF_OK

        def qf_default_vae_create_params(self) -> capi.QFVaeCreateParams:
            return capi.QFVaeCreateParams(struct_size=ctypes.sizeof(capi.QFVaeCreateParams))

        def qf_vae_create(self, p_ptr: Any, out_ptr: Any) -> int:
            self.call_order.append("qf_vae_create")
            raw_vcfg = p_ptr._obj.config_json
            if raw_vcfg:
                vcfg = json.loads(raw_vcfg.decode("utf-8"))
                seen_vae_create_cfgs.append(vcfg)
            out_ptr._obj.value = 0x3222
            return capi.QF_OK

        def qf_vae_destroy(self, _v: Any) -> int:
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

        def qf_vae_encode(self, _v: Any, p_ptr: Any) -> int:
            ep = p_ptr._obj
            assert self.active_arch == "seedvr2"
            assert (ep.flags & (capi.QF_VAE_ENC_FLAG_PIXELS_IS_HOST | capi.QF_VAE_ENC_FLAG_OUTPUT_IS_HOST)) == (
                capi.QF_VAE_ENC_FLAG_PIXELS_IS_HOST | capi.QF_VAE_ENC_FLAG_OUTPUT_IS_HOST
            )
            return capi.QF_OK

        def qf_vae_estimate_vram(self, *_a: Any) -> int:
            return capi.QF_OK

        def qf_vae_query_output_shape(self, *_a: Any) -> int:
            return capi.QF_OK

        def qf_vae_decode(self, _v: Any, p_ptr: Any) -> int:
            last_vae_arch = seen_vae_create_cfgs[-1].get("vae_arch", "") if seen_vae_create_cfgs else ""
            is_flash_full = self.active_arch == "flashvsr" and last_vae_arch == "wan21_causal3d"
            assert self.active_arch == "seedvr2" or is_flash_full
            p = p_ptr._obj
            assert (p.flags & (capi.QF_VAE_FLAG_LATENT_IS_HOST | capi.QF_VAE_FLAG_OUTPUT_IS_HOST)) == (
                capi.QF_VAE_FLAG_LATENT_IS_HOST | capi.QF_VAE_FLAG_OUTPUT_IS_HOST
            )
            if self.active_arch == "seedvr2":
                assert (int(p.flags) & capi.QF_VAE_FLAG_APPLY_LATENT_DENORM) != 0
            else:
                assert (int(p.flags) & capi.QF_VAE_FLAG_APPLY_LATENT_DENORM) == 0
            dims = tuple(int(p.dims[i]) for i in range(5))
            seen_decode_dims.append(dims)
            seen_decode_flags.append(int(p.flags))
            dt_t = (
                torch.float32
                if int(p.latent_dtype) == capi.QF_DTYPE_FP32
                else (torch.bfloat16 if int(p.latent_dtype) == capi.QF_DTYPE_BF16 else torch.float16)
            )
            elem_sz = 4 if dt_t == torch.float32 else 2
            n_lat = 1
            for d in dims:
                n_lat *= d
            raw_lat = (ctypes.c_ubyte * (n_lat * elem_sz)).from_address(int(p.latent_in))
            seen_decode_latents.append(torch.frombuffer(bytearray(raw_lat), dtype=dt_t).reshape(dims).clone())
            return capi.QF_OK

        def qf_vae_decode_batch(self, *_a: Any) -> int:
            return capi.QF_OK

        def qf_vae_unload_vram(self, *_a: Any) -> int:
            return capi.QF_OK

        def qf_vae_resident_vram_bytes(self, *_a: Any) -> int:
            return capi.QF_OK

        def qf_default_session_begin_params(self) -> capi.QFSessionBeginParams:
            return capi.QFSessionBeginParams(struct_size=ctypes.sizeof(capi.QFSessionBeginParams))

        def qf_xfm_session_begin(self, _x: Any, sb_ptr: Any, out_ptr: Any) -> int:
            sb = sb_ptr._obj
            seen_session_ctx_dims.append(tuple(int(sb.max_context_dims[i]) for i in range(3)))
            out_ptr._obj.value = 0x3555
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

        def qf_xfm_step_vsr(self, _sess: Any, p_ptr: Any) -> int:
            p = p_ptr._obj
            raw_opts = json.loads(p.options_json.decode("utf-8")) if p.options_json else {}
            assert set(raw_opts.keys()) <= {"vsr_lcsa", "vsr_tile_index"}, f"CA_VSR_OKEY: unexpected keys {raw_opts}"
            lat_dims = tuple(int(p.base.dims[i]) for i in range(5))
            cnd_dims = tuple(int(p.cond_dims[i]) for i in range(5))
            ctx_dims = tuple(int(p.base.context_dims[i]) for i in range(3))
            dt_t = (
                torch.float32
                if int(p.base.dtype) == capi.QF_DTYPE_FP32
                else (torch.bfloat16 if int(p.base.dtype) == capi.QF_DTYPE_BF16 else torch.float16)
            )
            elem_sz = 4 if dt_t == torch.float32 else 2
            n_lat = 1
            for d in lat_dims:
                n_lat *= d
            raw_in = (ctypes.c_ubyte * (n_lat * elem_sz)).from_address(int(p.base.latent_in))
            vel_fill = torch.full(lat_dims, 0.25, dtype=dt_t)
            ctypes.memmove(int(p.base.velocity_out), vel_fill.data_ptr(), n_lat * elem_sz)
            dt_c = (
                torch.float32
                if int(p.cond_dtype) == capi.QF_DTYPE_FP32
                else (torch.bfloat16 if int(p.cond_dtype) == capi.QF_DTYPE_BF16 else torch.float16)
            )
            elem_c = 4 if dt_c == torch.float32 else 2
            n_cnd = 1
            for d in cnd_dims:
                n_cnd *= d
            raw_cnd = (ctypes.c_ubyte * (n_cnd * elem_c)).from_address(int(p.cond_tensor))
            step_rec: dict[str, Any] = {
                "arch": self.active_arch,
                "dtype": int(p.base.dtype),
                "cond_dtype": int(p.cond_dtype),
                "latent_dims": lat_dims,
                "cond_dims": cnd_dims,
                "sigma": float(p.base.sigma),
                "latent_in": torch.frombuffer(bytearray(raw_in), dtype=dt_t).reshape(lat_dims).clone(),
                "velocity_out": vel_fill,
                "cond_tensor": torch.frombuffer(bytearray(raw_cnd), dtype=dt_c).reshape(cnd_dims).clone(),
            }
            if self.active_arch == "seedvr2":
                assert 0.0 <= float(p.base.sigma) <= 1.0, f"QF:SVR2_ST_SIG violated: {p.base.sigma}"
                step_rec["context_ptr"] = int(p.base.context or 0)
                step_rec["context_dims"] = ctx_dims
                step_rec["context_dtype"] = int(p.base.context_dtype)
            seen_steps.append(step_rec)
            return capi.QF_OK

        def qf_vae_decode_cond(self, _vae: Any, p_ptr: Any) -> int:
            assert self.active_arch != "seedvr2", "SeedVR2 must call qf_vae_decode, never qf_vae_decode_cond"
            p = p_ptr._obj
            b_dims = tuple(int(p.base.dims[i]) for i in range(5))
            c_dims = tuple(int(p.cond_dims[i]) for i in range(5))
            seen_decode_cond_dims.append((b_dims, c_dims, int(p.base.flags)))
            dt_l = (
                torch.float32
                if int(p.base.latent_dtype) == capi.QF_DTYPE_FP32
                else (torch.bfloat16 if int(p.base.latent_dtype) == capi.QF_DTYPE_BF16 else torch.float16)
            )
            elem_l = 4 if dt_l == torch.float32 else 2
            n_l = 1
            for d in b_dims:
                n_l *= d
            raw_l = (ctypes.c_ubyte * (n_l * elem_l)).from_address(int(p.base.latent_in))
            dt_p = (
                torch.float32
                if int(p.cond_dtype) == capi.QF_DTYPE_FP32
                else (torch.bfloat16 if int(p.cond_dtype) == capi.QF_DTYPE_BF16 else torch.float16)
            )
            elem_p = 4 if dt_p == torch.float32 else 2
            n_p = 1
            for d in c_dims:
                n_p *= d
            raw_p = (ctypes.c_ubyte * (n_p * elem_p)).from_address(int(p.cond_pixels))
            seen_decode_cond_tensors.append(
                (
                    torch.frombuffer(bytearray(raw_l), dtype=dt_l).reshape(b_dims).clone(),
                    torch.frombuffer(bytearray(raw_p), dtype=dt_p).reshape(c_dims).clone(),
                )
            )
            return capi.QF_OK

        def qf_vsr_color_fix(self, _p: Any) -> int:
            return capi.QF_OK

        def qf_upscale_plan_tiles(self, p_ptr: Any) -> int:
            p = p_ptr._obj
            tgt_h = int(p.target_full_height) if int(p.target_full_height) > 0 else int(p.full_height) * max(1, int(p.scale_factor))
            tgt_w = int(p.target_full_width) if int(p.target_full_width) > 0 else int(p.full_width) * max(1, int(p.scale_factor))
            p.out_num_tiles[0] = 1
            p.out_eff_tile_h[0] = tgt_h
            p.out_eff_tile_w[0] = tgt_w
            if p.out_tiles_cap >= 1:
                p.out_tiles[0].in_x0 = 0
                p.out_tiles[0].in_y0 = 0
                p.out_tiles[0].in_x1 = int(p.full_width)
                p.out_tiles[0].in_y1 = int(p.full_height)
                p.out_tiles[0].out_x0 = 0
                p.out_tiles[0].out_y0 = 0
                p.out_tiles[0].out_x1 = tgt_w
                p.out_tiles[0].out_y1 = tgt_h
            return capi.QF_OK

    mock_lib = _AutoMockLib()
    monkeypatch.setattr(loader, "load_lib", lambda **_kw: (load_calls.append(1), mock_lib)[1])
    with pvsr.QuantFuncSeedVR2Pipeline.from_pretrained(dit, vae) as pipe:
        assert pipe._lib is mock_lib
        assert pipe.transformer._lib is mock_lib
        assert len(load_calls) >= 1
        out = pipe(torch.rand((1, 16, 16, 3), dtype=torch.float32), target_resolution=64, tile_size=64, tile_overlap=16, color_correction="none")
        assert tuple(out.shape) == (1, 64, 64, 3) and out.dtype == torch.float32
        assert seen_steps[-1]["dtype"] == capi.QF_DTYPE_BF16
        assert seen_steps[-1]["cond_dtype"] == capi.QF_DTYPE_BF16
        assert seen_steps[-1]["cond_dims"] == (1, 17, 1, 8, 8)
        assert seen_decode_dims == [(1, 16, 1, 8, 8)]
        assert (seen_decode_flags[-1] & capi.QF_VAE_FLAG_APPLY_LATENT_DENORM) != 0
        assert seen_decode_cond_dims == []

        # Pipeline noise_scale > 1.0 clamping, scaled seeded noise, 1-step Euler, DENORM, and context_emb passthrough
        ctx_emb = torch.randn((6, 5120), dtype=torch.float32)
        _ = pipe(
            torch.rand((1, 16, 16, 3), dtype=torch.float32),
            target_resolution=64,
            seed=77,
            noise_scale=1.6,
            tile_size=64,
            tile_overlap=16,
            color_correction="none",
            context_emb=ctx_emb,
        )
        assert seen_steps[-1]["sigma"] == 1.0
        assert seen_steps[-1]["context_ptr"] != 0
        assert seen_steps[-1]["context_dims"] == (1, 6, 5120)
        assert seen_session_ctx_dims[-1] == (1, 6, 5120)
        assert seen_steps[-1]["context_dtype"] == capi.QF_DTYPE_BF16
        gen77 = torch.Generator(device="cpu").manual_seed(77)
        exp_in = (torch.randn((1, 16, 1, 8, 8), generator=gen77, dtype=torch.float32) * 1.6).to(torch.bfloat16)
        assert torch.equal(seen_steps[-1]["latent_in"], exp_in)
        exp_dec = (exp_in.float() - 1.0 * seen_steps[-1]["velocity_out"].float()).to(torch.bfloat16)
        assert torch.equal(seen_decode_latents[-1], exp_dec)
        assert (seen_decode_flags[-1] & capi.QF_VAE_FLAG_APPLY_LATENT_DENORM) != 0

        # Invalid context_emb fails closed eagerly before C-API step invocation
        steps_before = len(seen_steps)
        with pytest.raises(ValueError, match="context_emb"):
            pipe(
                torch.rand((1, 16, 16, 3), dtype=torch.float32),
                target_resolution=64,
                tile_size=64,
                tile_overlap=16,
                color_correction="none",
                context_emb=torch.randn((6, 1024), dtype=torch.float32),
            )
        assert len(seen_steps) == steps_before

    # SM75 via sm_probe resolves compute_dtype to FP16 while still returning float32
    with pvsr.QuantFuncSeedVR2Pipeline.from_pretrained(dit, vae, sm_probe=lambda _i: 75) as pipe75:
        out75 = pipe75(torch.rand((1, 16, 16, 3), dtype=torch.float32), target_resolution=64, tile_size=64, tile_overlap=16, color_correction="none")
        assert out75.dtype == torch.float32
        assert seen_steps[-1]["dtype"] == capi.QF_DTYPE_FP16
        assert seen_steps[-1]["cond_dtype"] == capi.QF_DTYPE_FP16

    with pvsr.QuantFuncRelayVSRPipeline.from_pretrained(dit_r, vae_r, upscale_factor=4) as rpipe:
        r_in = torch.linspace(0.0, 1.0, 17 * 16 * 16 * 3, dtype=torch.float32).reshape(17, 16, 16, 3)
        out_r = rpipe(r_in, seed=21, tile_size=64, tile_overlap=16, color_correction="none")
        assert tuple(out_r.shape) == (17, 64, 64, 3) and out_r.dtype == torch.float32
        assert seen_steps[-1]["dtype"] == capi.QF_DTYPE_BF16
        assert seen_steps[-1]["cond_dtype"] == capi.QF_DTYPE_BF16
        assert seen_steps[-1]["latent_dims"] == (1, 48, 3, 4, 4)
        assert seen_steps[-1]["cond_dims"] == (1, 3, 3, 16, 16)
        assert seen_steps[-1]["arch"] == "relayvsr"
        assert seen_decode_cond_dims[-1][0] == (1, 48, 3, 4, 4)
        assert seen_decode_cond_dims[-1][1] == (1, 17, 16, 16, 3)
        assert (seen_decode_cond_dims[-1][2] & (capi.QF_VAE_FLAG_LATENT_IS_HOST | capi.QF_VAE_FLAG_OUTPUT_IS_HOST)) == (
            capi.QF_VAE_FLAG_LATENT_IS_HOST | capi.QF_VAE_FLAG_OUTPUT_IS_HOST
        )
        gen_r = torch.Generator(device="cpu").manual_seed(21)
        exp_r_in = torch.randn((1, 48, 3, 4, 4), generator=gen_r, dtype=torch.float32).to(torch.bfloat16)
        assert torch.equal(seen_steps[-1]["latent_in"], exp_r_in)
        exp_r_dec = (exp_r_in.float() - float(seen_steps[-1]["sigma"]) * seen_steps[-1]["velocity_out"].float()).to(torch.bfloat16)
        assert torch.equal(seen_decode_cond_tensors[-1][0], exp_r_dec)
        assert float(seen_steps[-1]["cond_tensor"].min().item()) < -0.5
        assert float(seen_decode_cond_tensors[-1][1].min().item()) >= 0.0

    with pvsr.QuantFuncFlashVSRPipeline.from_pretrained(dit_f, tcd_f, upscale_factor=4) as fpipe:
        f_in = torch.linspace(0.0, 1.0, 1 * 16 * 16 * 3, dtype=torch.float32).reshape(1, 16, 16, 3)
        out_f = fpipe(f_in, seed=31, tile_size=128, tile_overlap=0, color_correction="none")
        assert tuple(out_f.shape) == (1, 64, 64, 3) and out_f.dtype == torch.float32
        assert seen_steps[-1]["arch"] == "flashvsr"
        assert seen_steps[-1]["dtype"] == capi.QF_DTYPE_BF16
        assert seen_steps[-1]["cond_dtype"] == capi.QF_DTYPE_BF16
        assert seen_steps[-1]["latent_dims"] == (1, 16, 7, 16, 16)
        assert seen_steps[-1]["cond_dims"] == (1, 3, 25, 128, 128)
        assert seen_decode_cond_dims[-1][1] == (1, 25, 128, 128, 3)
        gen_f = torch.Generator(device="cpu").manual_seed(31)
        exp_f_in = torch.randn((1, 16, 7, 16, 16), generator=gen_f, dtype=torch.float32).to(torch.bfloat16)
        assert torch.equal(seen_steps[-1]["latent_in"], exp_f_in)
        exp_f_dec = (exp_f_in.float() - float(seen_steps[-1]["sigma"]) * seen_steps[-1]["velocity_out"].float()).to(torch.bfloat16)
        assert torch.equal(seen_decode_cond_tensors[-1][0], exp_f_dec)
        assert float(seen_steps[-1]["cond_tensor"].min().item()) < -0.5
        assert float(seen_decode_cond_tensors[-1][1].min().item()) >= 0.0

    # FlashVSR mode="full" uses wan21_causal3d VAE (with 16-ch latents_mean/std) & standard qf_vae_decode (0 decode_cond)
    from quantfunc.models import vae as _mvae

    wan_vae_f = tmp_path / "Wan2.1_VAE.safetensors"
    _write_safetensors_empty(wan_vae_f)
    dec_cond_before_full = len(seen_decode_cond_dims)
    dec_before_full = len(seen_decode_dims)
    with pvsr.QuantFuncFlashVSRPipeline.from_pretrained(dit_f, wan_vae_f, mode="full", upscale_factor=4) as fpipe_full:
        vcfg_full = seen_vae_create_cfgs[-1]
        assert vcfg_full["vae_arch"] == "wan21_causal3d"
        assert "upscale_factor" not in vcfg_full
        assert vcfg_full["latents_mean"] == list(_mvae._WAN21_LATENTS_MEAN) and len(vcfg_full["latents_mean"]) == 16
        assert vcfg_full["latents_std"] == list(_mvae._WAN21_LATENTS_STD) and len(vcfg_full["latents_std"]) == 16
        out_ff = fpipe_full(
            torch.linspace(0.0, 1.0, 1 * 16 * 16 * 3, dtype=torch.float32).reshape(1, 16, 16, 3),
            seed=32,
            tile_size=128,
            tile_overlap=0,
            color_correction="none",
        )
        assert tuple(out_ff.shape) == (1, 64, 64, 3) and out_ff.dtype == torch.float32
        assert len(seen_decode_cond_dims) == dec_cond_before_full
        assert len(seen_decode_dims) == dec_before_full + 1
        assert (seen_decode_flags[-1] & capi.QF_VAE_FLAG_APPLY_LATENT_DENORM) == 0

    # Pipeline propagates qf_last_error() diagnostic detail on C-API failure
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(mock_lib, "qf_last_error", lambda: b"PSSR_DTI_MIS: strict dtype mismatch", raising=False)
        mp.setattr(mock_lib, "qf_xfm_step_vsr", lambda _s, _p: capi.QF_ERR_INVALID_ARG)
        with pvsr.QuantFuncSeedVR2Pipeline.from_pretrained(dit, vae) as err_pipe:
            with pytest.raises(RuntimeError, match="PSSR_DTI_MIS"):
                err_pipe(torch.rand((1, 16, 16, 3), dtype=torch.float32), target_resolution=64, tile_size=64, tile_overlap=16, color_correction="none")

    # Explicit api_key + cache_dir reach qf_auth_configure strictly BEFORE qf_xfm_create & qf_vae_create
    mock_lib.call_order.clear()
    mock_lib.auth_configs.clear()
    explicit_key = "qf_" + ("c" * 64)
    explicit_cache = str(tmp_path / "vsr_explicit_cache")
    with pvsr.QuantFuncSeedVR2Pipeline.from_pretrained(
        dit, vae, api_key=explicit_key, cache_dir=explicit_cache
    ) as auth_pipe:
        assert auth_pipe is not None
        assert "qf_auth_configure" in mock_lib.call_order
        assert "qf_xfm_create" in mock_lib.call_order
        assert "qf_vae_create" in mock_lib.call_order
        auth_idx = mock_lib.call_order.index("qf_auth_configure")
        xfm_idx = mock_lib.call_order.index("qf_xfm_create")
        vae_idx = mock_lib.call_order.index("qf_vae_create")
        assert auth_idx < xfm_idx < vae_idx
        assert mock_lib.auth_configs[0]["api_key"] == explicit_key
        assert mock_lib.auth_configs[0]["cache_dir"] == os.path.abspath(explicit_cache)

        # QF_ERR_AUTH during tile planning raises structured AuthError (never masked as RuntimeError)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(
                mock_lib,
                "qf_last_error",
                lambda: (
                    b"[QF_GUIDANCE:SUBSCRIPTION_REQUIRED] VSR plan requires active subscription. "
                    b"(pricing: https://www.quantfunc.com/#pricing | account: https://www.quantfunc.com/account)"
                ),
                raising=False,
            )
            mp.setattr(mock_lib, "qf_upscale_plan_tiles", lambda _p: capi.QF_ERR_AUTH)
            with pytest.raises(errors.AuthError) as tile_exc:
                auth_pipe(
                    torch.rand((1, 16, 16, 3), dtype=torch.float32),
                    target_resolution=64,
                    tile_size=64,
                    tile_overlap=16,
                    color_correction="none",
                )
            assert tile_exc.value.error_code == "SUBSCRIPTION_REQUIRED"


def test_vsr_wire_dict_no_extra_keys_and_vae_parallel(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """S01 (P/N/M + R4-03): VSR wire dict 8-key allowlist, VAE parallel+license forwarding, and single non-zero GPU lazy load."""
    import ctypes

    from conftest import FakeQFLib

    from quantfunc.core import config as qf_config
    from quantfunc.native import capi

    dit_s = tmp_path / "seedvr2_ema_3b.safetensors"
    vae_s = tmp_path / "seedvr2_ema_vae.safetensors"
    lic_s = tmp_path / "license.lic"
    _write_safetensors_empty(dit_s)
    _write_safetensors_empty(vae_s)
    lic_s.write_text("dummy", encoding="utf-8")

    # S01-P (1): normalize_vsr_parallel_config returns strict 8-key wire dict (NOT ParallelConfig)
    par_in = {"devices": [0, 1], "strategy": "auto", "vae_strategy": "vae_spatial_tile"}
    ok_auto = mvsr.normalize_vsr_parallel_config(
        par_in,
        sm_probe=lambda _i: 89,
        device_count_probe=lambda: 2,
    )
    assert isinstance(ok_auto, dict)
    assert ok_auto["devices"] == [0, 1]
    assert set(ok_auto.keys()) <= set(qf_config.ENGINE_PARALLEL_WIRE_KEYS)
    assert "primary_device" not in ok_auto and "vae_strategy" not in ok_auto

    class _VaeCapLib(FakeQFLib):
        def __init__(self) -> None:
            super().__init__(engine_version=(0, 0, 28))
            self.vae_create_cfgs: list[dict[str, Any]] = []
            self.qf_default_vae_create_params = lambda: capi.QFVaeCreateParams(  # type: ignore[assignment]
                struct_size=ctypes.sizeof(capi.QFVaeCreateParams)
            )
            self.qf_vae_estimate_vram = lambda *_a: capi.QF_OK  # type: ignore[assignment]
            self.qf_vae_create = self._cap_vae_create  # type: ignore[assignment]
            self.qf_vae_destroy = lambda _v: capi.QF_OK  # type: ignore[assignment]
            self.qf_default_vae_decode_params = lambda: capi.QFVaeDecodeParams(  # type: ignore[assignment]
                struct_size=ctypes.sizeof(capi.QFVaeDecodeParams)
            )
            self.qf_default_vae_decode_batch_params = lambda: capi.QFVaeDecodeBatchParams(  # type: ignore[assignment]
                struct_size=ctypes.sizeof(capi.QFVaeDecodeBatchParams)
            )
            self.qf_vae_query_output_shape = lambda *_a: capi.QF_OK  # type: ignore[assignment]
            self.qf_vae_decode = lambda *_a: capi.QF_OK  # type: ignore[assignment]
            self.qf_vae_decode_batch = lambda *_a: capi.QF_OK  # type: ignore[assignment]
            self.qf_vae_unload_vram = lambda *_a: capi.QF_OK  # type: ignore[assignment]
            self.qf_vae_resident_vram_bytes = lambda *_a: capi.QF_OK  # type: ignore[assignment]
            self.qf_default_step_vsr_params = lambda: mvsr.QFStepVsrParams(  # type: ignore[assignment]
                struct_size=ctypes.sizeof(mvsr.QFStepVsrParams)
            )
            self.qf_xfm_step_vsr = lambda *_a: capi.QF_OK  # type: ignore[assignment]
            self.qf_default_vae_decode_cond_params = lambda: mvsr.QFVaeDecodeCondParams(  # type: ignore[assignment]
                struct_size=ctypes.sizeof(mvsr.QFVaeDecodeCondParams)
            )
            self.qf_vae_decode_cond = lambda *_a: capi.QF_OK  # type: ignore[assignment]
            self.qf_default_vsr_color_fix_params = lambda: mvsr.QFVsrColorFixParams(  # type: ignore[assignment]
                struct_size=ctypes.sizeof(mvsr.QFVsrColorFixParams)
            )
            self.qf_vsr_color_fix = lambda *_a: capi.QF_OK  # type: ignore[assignment]
            self.qf_default_upscale_tile_plan_params = lambda: mvsr.QFUpscaleTilePlanParams(  # type: ignore[assignment]
                struct_size=ctypes.sizeof(mvsr.QFUpscaleTilePlanParams)
            )
            self.qf_upscale_plan_tiles = lambda *_a: capi.QF_OK  # type: ignore[assignment]

        def _cap_vae_create(self, p_ptr: Any, out_ptr: Any) -> int:
            p = p_ptr._obj if hasattr(p_ptr, "_obj") else p_ptr.contents
            self.vae_create_cfgs.append(json.loads(p.config_json.decode("utf-8")))
            out_ptr._obj.value = 0x5501
            return capi.QF_OK

    cap_lib = _VaeCapLib()
    par_obj = qf_config.normalize_parallel_config(par_in)
    assert par_obj is not None
    xfm = mvsr.QuantFuncSeedVR2Transformer(
        dit_path=str(dit_s),
        vae_path=str(vae_s),
        parallel_config=par_in,
        license_path=lic_s,
        lib=cap_lib,
        sm_probe=lambda _i: 89,
        device_count_probe=lambda: 2,
    )
    try:
        assert xfm.create_config["parallel"] == par_obj.to_wire_dict(role="transformer")
        assert set(xfm.create_config["parallel"].keys()) <= set(qf_config.ENGINE_PARALLEL_WIRE_KEYS)
        assert cap_lib.vae_create_cfgs[-1]["parallel"] == par_obj.to_wire_dict(role="vae")
        assert set(cap_lib.vae_create_cfgs[-1]["parallel"].keys()) <= set(qf_config.ENGINE_PARALLEL_WIRE_KEYS)
        assert cap_lib.vae_create_cfgs[-1]["license_path"] == str(lic_s)
    finally:
        xfm.close()

    # S01-N: disallow ulysses_sp / stage_split / pipeline_split / heterog SM, and vae_strategy="single"
    for bad_strat, msg in (
        ("ulysses_sp", "VSR_PAR_ULYSSES_UNSUP"),
        ("stage_split", "auto"),
        ("pipeline_split", "auto"),
    ):
        with pytest.raises(ValueError, match=msg):
            mvsr.QuantFuncSeedVR2Transformer(
                dit_path=str(dit_s),
                vae_path=str(vae_s),
                parallel_config={"devices": [0, 1], "strategy": bad_strat},
                lib=cap_lib,
                sm_probe=lambda _i: 89,
                device_count_probe=lambda: 2,
            )
    with pytest.raises(ValueError, match="PAR_HETEROG_SM"):
        mvsr.normalize_vsr_parallel_config(
            {"devices": [0, 1], "strategy": "auto"},
            sm_probe=lambda i: 89 if i == 0 else 86,
            device_count_probe=lambda: 2,
        )

    cap_lib.vae_create_cfgs.clear()
    xfm_single_vae = mvsr.QuantFuncSeedVR2Transformer(
        dit_path=str(dit_s),
        vae_path=str(vae_s),
        parallel_config={"devices": [0, 1], "strategy": "auto", "vae_strategy": "single"},
        lib=cap_lib,
        sm_probe=lambda _i: 89,
        device_count_probe=lambda: 2,
    )
    try:
        assert "parallel" not in cap_lib.vae_create_cfgs[-1]
    finally:
        xfm_single_vae.close()

    # S01-P (2, R4-03): single non-zero GPU parallel_config={"devices": [1]} preserves _primary_device == 1
    xfm_gpu1 = mvsr.QuantFuncSeedVR2Transformer(
        dit_path=str(dit_s),
        vae_path=str(vae_s),
        parallel_config={"devices": [1]},
        sm_probe=lambda _i: 89,
        device_count_probe=lambda: 2,
        _auto_load_lib=False,
    )
    assert xfm_gpu1._primary_device == 1
    assert xfm_gpu1.parallel_config is None

    seen_load_devs: list[int] = []
    seen_auth_devs: list[int] = []
    load_returns: list[Any] = [None, cap_lib, cap_lib]
    load_calls = 0

    def _fake_try_load(*, device_id: int = 0, **_kw: Any) -> tuple[Any, Any]:
        nonlocal load_calls
        seen_load_devs.append(int(device_id))
        lib_ret = load_returns[load_calls]
        load_calls += 1
        return (lib_ret, None)

    with monkeypatch.context() as mp:
        mp.setattr(pvsr._loader, "try_load_lib", _fake_try_load)
        mp.setattr(
            pvsr._cfg,
            "sync_native_auth_config",
            lambda _lib, _auth, *, device_id=0: seen_auth_devs.append(int(device_id)),
        )
        mp.setattr(mvsr, "execute_native_vsr_step", lambda *_a, **_kw: "ok")
        pipe1 = pvsr.QuantFuncSeedVR2Pipeline(xfm_gpu1)
        assert seen_load_devs == [1]  # pipelines/vsr.py:463
        seen_load_devs.clear()
        xfm_gpu1._xfm_ctx = object()
        assert pipe1._run_native_vsr_tile(frames=torch.zeros((1, 4, 4, 3))) == "ok"
        assert seen_load_devs == [1]  # pipelines/vsr.py:471
        assert seen_auth_devs == [1]

        # S01-M: removing _primary_device regresses lazy load device_id to 0 != 1 -> RED!
        seen_load_devs.clear()
        xfm_gpu1._primary_device = None  # type: ignore[assignment]
        pipe_mut = pvsr.QuantFuncSeedVR2Pipeline(xfm_gpu1)
        assert seen_load_devs == [0]
        assert pipe_mut._lib is cap_lib
    assert "stage_split" not in mvsr.VALID_PARALLEL_STRATEGIES


_SAFETENSORS_DTYPE_BYTES: dict[str, int] = {"BF16": 2, "F16": 2, "F32": 4}


def _write_safetensors_with_tensors(path: Path, tensors: dict[str, tuple[str, list[int]]]) -> None:
    import math

    header: dict[str, Any] = {}
    offset = 0
    for name, (dtype, shape) in tensors.items():
        nbytes = math.prod(shape) * _SAFETENSORS_DTYPE_BYTES[dtype]
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    raw_hdr = json.dumps(header).encode("utf-8")
    path.write_bytes(len(raw_hdr).to_bytes(8, "little") + raw_hdr + (b"\x00" * offset))


def _make_flashvsr_spy_lib() -> Any:
    import ctypes

    from conftest import FakeQFLib

    from quantfunc.native import capi

    class _FlashVsrCreateSpyLib(FakeQFLib):
        def __init__(self) -> None:
            super().__init__(engine_version=(0, 0, 28))
            self.qf_default_step_vsr_params = lambda: mvsr.QFStepVsrParams(  # type: ignore[assignment]
                struct_size=ctypes.sizeof(mvsr.QFStepVsrParams)
            )
            self.qf_xfm_step_vsr = lambda *_a: capi.QF_OK  # type: ignore[assignment]
            self.qf_default_vae_decode_cond_params = lambda: mvsr.QFVaeDecodeCondParams(  # type: ignore[assignment]
                struct_size=ctypes.sizeof(mvsr.QFVaeDecodeCondParams)
            )
            self.qf_vae_decode_cond = lambda *_a: capi.QF_OK  # type: ignore[assignment]
            self.qf_default_vsr_color_fix_params = lambda: mvsr.QFVsrColorFixParams(  # type: ignore[assignment]
                struct_size=ctypes.sizeof(mvsr.QFVsrColorFixParams)
            )
            self.qf_vsr_color_fix = lambda *_a: capi.QF_OK  # type: ignore[assignment]
            self.qf_default_upscale_tile_plan_params = lambda: mvsr.QFUpscaleTilePlanParams(  # type: ignore[assignment]
                struct_size=ctypes.sizeof(mvsr.QFUpscaleTilePlanParams)
            )
            self.qf_upscale_plan_tiles = lambda *_a: capi.QF_OK  # type: ignore[assignment]

        @property
        def create_xfm_calls(self) -> int:
            return len(self.created_configs)

        @property
        def last_create_cfg(self) -> dict[str, Any] | None:
            return self.created_configs[-1]["config"] if self.created_configs else None

    return _FlashVsrCreateSpyLib()


def test_flashvsr_transformer_default_lq_proj_mode_buffer(tmp_path: Path) -> None:
    """Direct QuantFuncFlashVSRTransformer() defaults lq_proj_mode to 'buffer' on the wire."""
    dit = tmp_path / "flashvsr_direct.safetensors"
    dec = tmp_path / "flashvsr_tcdecoder_direct.safetensors"
    _write_safetensors_with_tensors(
        dit,
        {
            "patch_embedding.weight": ("BF16", [2, 2]),
            "positive_conditioning": ("BF16", [1, 4, 16]),
        },
    )
    _write_safetensors_with_tensors(dec, {"decoder.conv1.weight": ("BF16", [2, 2])})
    direct_lib = _make_flashvsr_spy_lib()
    xfm = mvsr.QuantFuncFlashVSRTransformer(
        dit_path=str(dit),
        vae_path=str(dec),
        lib=direct_lib,
        _auto_load_lib=False,
    )
    try:
        assert xfm.lq_proj_mode == "buffer"
        assert direct_lib.create_xfm_calls == 1
        assert direct_lib.last_create_cfg is not None
        assert direct_lib.last_create_cfg["lq_proj_mode"] == "buffer"
    finally:
        xfm.close()


@pytest.mark.parametrize(
    "pos_key",
    ["positive_conditioning", "model.diffusion_model.positive_conditioning"],
)
@pytest.mark.parametrize(
    "sentinel",
    [None, "embedded", "EMBEDDED", "  embedded  ", Path("embedded"), Path("  embedded  ")],
)
def test_flashvsr_embedded_sentinel_normalized(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pos_key: str,
    sentinel: str | Path | None,
) -> None:
    """S1: FlashVSR normalizes 'embedded' sentinels to None for embedded-conditioning DiTs."""
    dit = tmp_path / "flashvsr_embedded.safetensors"
    dec = tmp_path / "flashvsr_tcdecoder.safetensors"
    _write_safetensors_with_tensors(
        dit,
        {
            "patch_embedding.weight": ("BF16", [2, 2]),
            pos_key: ("BF16", [1, 4, 16]),
        },
    )
    _write_safetensors_with_tensors(dec, {"decoder.conv1.weight": ("BF16", [2, 2])})

    seen_artifact_inputs: list[str] = []
    orig_ensure = pvsr.ensure_safetensors_artifact

    def _spy_ensure(src: str | os.PathLike[str], **kw: Any) -> str:
        seen_artifact_inputs.append(os.fspath(src))
        return orig_ensure(src, **kw)

    monkeypatch.setattr(pvsr, "ensure_safetensors_artifact", _spy_ensure)
    spy_lib = _make_flashvsr_spy_lib()

    with pvsr.QuantFuncFlashVSRPipeline.from_pretrained(
        dit,
        dec,
        lq_proj_path=sentinel,
        prompt_emb_path=sentinel,
        allowed_roots=[tmp_path],
        lib=spy_lib,
    ) as pipe:
        assert pipe.transformer.lq_proj_path is None
        assert pipe.transformer.prompt_emb_path is None
        assert "aux_weights_path" not in pipe.transformer.create_config
        assert "prompt_weights_path" not in pipe.transformer.create_config
        assert spy_lib.create_xfm_calls == 1

        assert spy_lib.last_create_cfg is not None
        assert "aux_weights_path" not in spy_lib.last_create_cfg
        assert "prompt_weights_path" not in spy_lib.last_create_cfg
        assert seen_artifact_inputs == [os.fspath(dit), os.fspath(dec)]

    direct_lib = _make_flashvsr_spy_lib()
    xfm = mvsr.QuantFuncFlashVSRTransformer(
        dit_path=str(dit),
        vae_path=str(dec),
        lq_proj_path=sentinel,
        prompt_emb_path=sentinel,
        lib=direct_lib,
    )
    try:
        assert xfm.lq_proj_path is None
        assert xfm.prompt_emb_path is None
        assert "aux_weights_path" not in xfm.create_config
        assert "prompt_weights_path" not in xfm.create_config
        assert direct_lib.create_xfm_calls == 1
    finally:
        xfm.close()

    # Non-sentinel names containing 'embedded' must NOT be swallowed
    assert mvsr.normalize_vsr_optional_artifact_path("embedded.safetensors") == "embedded.safetensors"
    assert mvsr.normalize_vsr_optional_artifact_path("/tmp/embedded/posi_prompt.pth") == "/tmp/embedded/posi_prompt.pth"

    class _CustomEmbeddedPath:
        def __fspath__(self) -> str:
            return "  EmBeDdEd  "

    assert mvsr.normalize_vsr_optional_artifact_path(_CustomEmbeddedPath()) is None


def test_flashvsr_external_prompt_emb_passes(tmp_path: Path) -> None:
    """S2: Standalone FlashVSR DiT without positive_conditioning succeeds with external prompt_emb_path/lq_proj_path."""
    dit = tmp_path / "flashvsr_standalone.safetensors"
    dec = tmp_path / "flashvsr_tcdecoder.safetensors"
    lq_st = tmp_path / "lq_proj.safetensors"
    prm_pth = tmp_path / "posi_prompt.pth"
    prm_st = tmp_path / "posi_prompt.safetensors"
    cache_dir = tmp_path / "vsr_cache"
    _write_safetensors_with_tensors(dit, {"patch_embedding.weight": ("BF16", [2, 2])})
    _write_safetensors_with_tensors(dec, {"decoder.conv1.weight": ("BF16", [2, 2])})
    _write_safetensors_with_tensors(lq_st, {"lq_proj.weight": ("BF16", [4, 4])})
    _write_safetensors_with_tensors(prm_st, {"positive_conditioning": ("BF16", [1, 4, 16])})
    torch.save(torch.ones((1, 4, 16)), prm_pth, _use_new_zipfile_serialization=False)

    for ext_prompt, expect_suffix in ((prm_pth, ".safetensors"), (prm_st, "posi_prompt.safetensors")):
        spy_lib = _make_flashvsr_spy_lib()
        with pvsr.QuantFuncFlashVSRPipeline.from_pretrained(
            dit,
            dec,
            lq_proj_path=lq_st,
            prompt_emb_path=ext_prompt,
            cache_dir=cache_dir,
            allowed_roots=[tmp_path],
            lib=spy_lib,
        ) as pipe:
            assert pipe.transformer.prompt_emb_path is not None
            assert pipe.transformer.prompt_emb_path.endswith(expect_suffix)
            assert pipe.transformer.lq_proj_path == str(lq_st.resolve())
            assert pipe.transformer.create_config["prompt_weights_path"] == pipe.transformer.prompt_emb_path
            assert pipe.transformer.create_config["aux_weights_path"] == pipe.transformer.lq_proj_path
            assert spy_lib.create_xfm_calls == 1

            assert spy_lib.last_create_cfg is not None
            assert spy_lib.last_create_cfg["prompt_weights_path"] == pipe.transformer.prompt_emb_path
            assert spy_lib.last_create_cfg["aux_weights_path"] == pipe.transformer.lq_proj_path


@pytest.mark.parametrize(
    "prompt_arg",
    [None, "embedded", "EMBEDDED", "  embedded  ", Path("embedded"), Path("  embedded  ")],
)
def test_flashvsr_missing_positive_conditioning_fails_early(
    tmp_path: Path,
    prompt_arg: str | Path | None,
) -> None:
    """S3/S6: Non-empty FlashVSR DiT missing positive_conditioning fails BEFORE qf_xfm_create."""
    dit = tmp_path / "flashvsr_no_pos.safetensors"
    dec = tmp_path / "flashvsr_tcdecoder.safetensors"
    # Include a near-miss key without dot boundary ('foo_positive_conditioning') to prove exact boundary matching
    _write_safetensors_with_tensors(
        dit,
        {
            "patch_embedding.weight": ("BF16", [2, 2]),
            "foo_positive_conditioning": ("BF16", [1, 4, 16]),
        },
    )
    _write_safetensors_with_tensors(dec, {"decoder.conv1.weight": ("BF16", [2, 2])})

    spy_lib_direct = _make_flashvsr_spy_lib()
    with pytest.raises(ValueError) as exc_direct:
        mvsr.QuantFuncFlashVSRTransformer(
            dit_path=str(dit),
            vae_path=str(dec),
            lq_proj_path=prompt_arg,
            prompt_emb_path=prompt_arg,
            lib=spy_lib_direct,
        )
    msg_d = str(exc_direct.value)
    assert "positive_conditioning" in msg_d
    assert "posi_prompt" in msg_d
    assert "prompt_emb_path" in msg_d
    assert spy_lib_direct.create_xfm_calls == 0

    spy_lib_pipe = _make_flashvsr_spy_lib()
    with pytest.raises(ValueError) as exc_pipe:
        pvsr.QuantFuncFlashVSRPipeline.from_pretrained(
            dit,
            dec,
            lq_proj_path=prompt_arg,
            prompt_emb_path=prompt_arg,
            allowed_roots=[tmp_path],
            lib=spy_lib_pipe,
        )
    msg_p = str(exc_pipe.value)
    assert "positive_conditioning" in msg_p
    assert "posi_prompt" in msg_p
    assert "prompt_emb_path" in msg_p
    assert spy_lib_pipe.create_xfm_calls == 0


def test_flashvsr_empty_header_synthetic_still_passes(tmp_path: Path) -> None:
    """S4: Empty-header synthetic FlashVSR fixture remains accepted with prompt_emb_path=None."""
    dit = tmp_path / "flashvsr_empty.safetensors"
    dec = tmp_path / "flashvsr_tcdecoder.safetensors"
    _write_safetensors_empty(dit)
    _write_safetensors_empty(dec)
    spy_lib = _make_flashvsr_spy_lib()
    with pvsr.QuantFuncFlashVSRPipeline.from_pretrained(
        dit,
        dec,
        prompt_emb_path=None,
        allowed_roots=[tmp_path],
        lib=spy_lib,
    ) as pipe:
        assert pipe.transformer.prompt_emb_path is None
        assert spy_lib.create_xfm_calls == 1



def test_flashvsr_invalid_prompt_path_rejected(tmp_path: Path) -> None:
    """S5: Empty/whitespace/non-str/bad-ext/traversal optional paths fail closed with ValueError."""
    dit = tmp_path / "flashvsr_embedded.safetensors"
    dec = tmp_path / "flashvsr_tcdecoder.safetensors"
    _write_safetensors_with_tensors(
        dit,
        {
            "patch_embedding.weight": ("BF16", [2, 2]),
            "positive_conditioning": ("BF16", [1, 4, 16]),
        },
    )
    _write_safetensors_with_tensors(dec, {"decoder.conv1.weight": ("BF16", [2, 2])})

    class _BytesPathLike:
        def __fspath__(self) -> bytes:
            return b"embedded"

    class _EmptyPathLike:
        def __fspath__(self) -> str:
            return ""

    bad_norm_inputs: list[Any] = [
        "",
        "   ",
        "\t\n",
        Path("   "),
        "prompt\x00.pth",
        123,
        False,
        b"embedded",
        _BytesPathLike(),
        _EmptyPathLike(),
    ]
    for bad in bad_norm_inputs:
        with pytest.raises(ValueError):
            mvsr.normalize_vsr_optional_artifact_path(bad)
        spy_d = _make_flashvsr_spy_lib()
        with pytest.raises(ValueError):
            mvsr.QuantFuncFlashVSRTransformer(
                dit_path=str(dit),
                vae_path=str(dec),
                prompt_emb_path=bad,
                lib=spy_d,
            )
        assert spy_d.create_xfm_calls == 0
        spy_l = _make_flashvsr_spy_lib()
        with pytest.raises(ValueError):
            mvsr.QuantFuncFlashVSRTransformer(
                dit_path=str(dit),
                vae_path=str(dec),
                lq_proj_path=bad,
                lib=spy_l,
            )
        assert spy_l.create_xfm_calls == 0

    for bad_path in ("", "   ", Path("   "), 123, "bad.txt", "../escape.pth", Path("bad.txt"), Path("../escape.pth")):
        spy_p = _make_flashvsr_spy_lib()
        with pytest.raises(ValueError):
            pvsr.QuantFuncFlashVSRPipeline.from_pretrained(
                dit,
                dec,
                prompt_emb_path=bad_path,  # type: ignore[arg-type]
                allowed_roots=[tmp_path],
                lib=spy_p,
            )
        assert spy_p.create_xfm_calls == 0
        spy_pl = _make_flashvsr_spy_lib()
        with pytest.raises(ValueError):
            pvsr.QuantFuncFlashVSRPipeline.from_pretrained(
                dit,
                dec,
                lq_proj_path=bad_path,  # type: ignore[arg-type]
                allowed_roots=[tmp_path],
                lib=spy_pl,
            )
        assert spy_pl.create_xfm_calls == 0

    # ensure_safetensors_artifact itself still rejects 'embedded' when called directly
    with pytest.raises(ValueError, match="Unsupported artifact extension"):
        pvsr.ensure_safetensors_artifact("embedded")


def test_flashvsr_bug5_mutation_m9(tmp_path: Path) -> None:
    """M9 + dedup check: single QuantFuncVsrRuntime/_VsrNativeRuntimeCompatMixin & removing positive_conditioning check breaks S3."""
    vsr_src = (Path(__file__).resolve().parent.parent / "quantfunc" / "models" / "vsr.py").read_text(encoding="utf-8")
    assert vsr_src.count("class QuantFuncVsrRuntime:") == 1
    assert vsr_src.count("class _VsrNativeRuntimeCompatMixin:") == 1

    target = 'and not any(k == "positive_conditioning" or k.endswith(".positive_conditioning") for k in dit_shapes)'
    assert vsr_src.count(target) == 1
    mut_ns: dict[str, Any] = dict(mvsr.__dict__)
    mut_ns["__name__"] = mvsr.__name__ + "_mut_m9"
    # Extract and compile only QuantFuncFlashVSRTransformer class definition cleanly via AST
    import ast
    import inspect

    cls_src = inspect.getsource(mvsr.QuantFuncFlashVSRTransformer)
    assert cls_src.count(target) == 1
    mut_cls_src = cls_src.replace(target, "and False", 1)
    ast.parse(mut_cls_src)
    exec(compile(mut_cls_src, "<flashvsr_mut_m9>", "exec"), mut_ns)
    mut_cls = mut_ns["QuantFuncFlashVSRTransformer"]

    dit = tmp_path / "flashvsr_mut_no_pos.safetensors"
    dec = tmp_path / "flashvsr_mut_tcdecoder.safetensors"
    _write_safetensors_with_tensors(dit, {"patch_embedding.weight": ("BF16", [2, 2])})
    _write_safetensors_with_tensors(dec, {"decoder.conv1.weight": ("BF16", [2, 2])})

    spy_lib = _make_flashvsr_spy_lib()
    with pytest.raises(AssertionError):
        try:
            mut_cls(dit_path=str(dit), vae_path=str(dec), lib=spy_lib)
        except ValueError:
            pass
        else:
            raise AssertionError("M9 survived: expected missing positive_conditioning to raise ValueError")
    assert spy_lib.create_xfm_calls == 1


def _write_safetensors_tensor(path: Path, tensors: dict[str, torch.Tensor]) -> Path:
    from safetensors.torch import save_file

    save_file(tensors, str(path))
    return path


def test_r161_seedvr2_pos_emb_discovery_and_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """U11 + M10: SeedVR2 pos_emb bounded discovery, explicit fail-closed, override, symlink/FIFO/TOCTOU & mutations."""
    import ast
    import inspect
    import os

    dim = mvsr.SEEDVR2_TXT_IN_DIM
    good_t = torch.full((4, dim), 0.25, dtype=torch.float32)
    env_t = torch.full((4, dim), 0.50, dtype=torch.float32)
    exp_t = torch.full((4, dim), 0.75, dtype=torch.float32)
    ovr_t = torch.full((4, dim), 1.00, dtype=torch.float32)

    monkeypatch.delenv("QF_SEEDVR2_POS_EMB_PATH", raising=False)
    vae = tmp_path / "seedvr2_vae.safetensors"
    _write_safetensors_with_tensors(vae, {"decoder.conv_in.weight": ("BF16", [16, 16, 3, 3, 3])})

    # (0) Registry binding: @register_model("seedvr2") MUST decorate QuantFuncSeedVR2Transformer itself
    from quantfunc.core.registry import get_model_class, get_model_spec

    assert get_model_class("seedvr2") is mvsr.QuantFuncSeedVR2Transformer
    assert get_model_spec("seedvr2").cls is mvsr.QuantFuncSeedVR2Transformer

    # (a1) Same-dir pos_emb.pt auto-discovery + _runner forwarding
    d1 = tmp_path / "case_samedir"
    d1.mkdir()
    dit1 = d1 / "seedvr2_ema_7b_sharp.safetensors"
    _write_safetensors_with_tensors(dit1, {"vid_in.proj.weight": ("BF16", [2, 2])})
    torch.save(good_t, d1 / "pos_emb.pt")

    seen_ctx: list[Any] = []

    def _cap_runner(**kw: Any) -> torch.Tensor:
        seen_ctx.append(kw.get("context_emb"))
        return torch.zeros((int(kw["frames"].shape[0]), kw["out_h"], kw["out_w"], 3))

    pipe1 = pvsr.QuantFuncSeedVR2Pipeline.from_pretrained(dit1, vae, runner=_cap_runner)
    assert pipe1.transformer.default_context_emb is not None
    assert pipe1.transformer.has_embedded_pos_cond is False
    frames = torch.zeros((1, 64, 64, 3), dtype=torch.float32)
    _ = pipe1(frames, target_resolution=64)
    assert seen_ctx[-1] is not None and torch.allclose(seen_ctx[-1], good_t.unsqueeze(0))

    # (d) Runtime context_emb strictly overrides default_context_emb
    seen_ctx.clear()
    _ = pipe1(frames, target_resolution=64, context_emb=ovr_t)
    assert seen_ctx[-1] is not None and torch.allclose(seen_ctx[-1], ovr_t.unsqueeze(0))

    # (a2) text_embeddings/pos_emb.safetensors discovery
    d2 = tmp_path / "case_sub"
    (d2 / "text_embeddings").mkdir(parents=True)
    dit2 = d2 / "seedvr2_ema_7b.safetensors"
    _write_safetensors_with_tensors(dit2, {"vid_in.proj.weight": ("BF16", [2, 2])})
    _write_safetensors_tensor(d2 / "text_embeddings" / "pos_emb.safetensors", {"positive_conditioning": good_t})
    pipe2 = pvsr.QuantFuncSeedVR2Pipeline.from_pretrained(dit2, vae, runner=_cap_runner)
    assert pipe2.transformer.pos_emb_path == str(d2 / "text_embeddings" / "pos_emb.safetensors")

    # (a3) HF hub symlink snapshot layout: dit lives in blobs/ while pos_emb.pt sits in snapshots/<rev>/ (dit_abspath_dir)
    blobs_dir = tmp_path / "hf_blobs"
    snap_dir = tmp_path / "hf_snapshots" / "rev1"
    blobs_dir.mkdir()
    snap_dir.mkdir(parents=True)
    real_dit = blobs_dir / "blob_dit.safetensors"
    _write_safetensors_with_tensors(real_dit, {"vid_in.proj.weight": ("BF16", [2, 2])})
    link_dit = snap_dir / "seedvr2_ema_7b.safetensors"
    os.symlink(real_dit, link_dit)
    torch.save(good_t, snap_dir / "pos_emb.pt")
    discovered_hf = mvsr.discover_seedvr2_pos_emb(str(link_dit), expected_dim=dim)
    assert discovered_hf is not None and torch.allclose(discovered_hf, good_t.unsqueeze(0))

    # (a3b) HF hub cache symlink layout where BOTH dit and pos_emb.safetensors point to extensionless blobs/<sha256>
    st_blob = blobs_dir / "deadbeef0123456789abcdef"
    _write_safetensors_tensor(st_blob, {"positive_conditioning": good_t})
    snap_st_dir = tmp_path / "hf_snapshots_st" / "rev2"
    snap_st_dir.mkdir(parents=True)
    link_dit_st = snap_st_dir / "seedvr2_7b.safetensors"
    link_pos_st = snap_st_dir / "pos_emb.safetensors"
    os.symlink(real_dit, link_dit_st)
    os.symlink(st_blob, link_pos_st)
    disc_hf_st = mvsr.discover_seedvr2_pos_emb(str(link_dit_st), expected_dim=dim)
    assert disc_hf_st is not None and disc_hf_st.shape == (1, 4, dim)
    assert torch.allclose(disc_hf_st, good_t.unsqueeze(0))
    # Explicit extensionless safetensors blob loads cleanly via header sniffing
    disc_extless = mvsr.discover_seedvr2_pos_emb(str(dit1), pos_emb_path=st_blob, expected_dim=dim)
    assert disc_extless is not None and disc_extless.shape == (1, 4, dim)
    assert torch.allclose(disc_extless, good_t.unsqueeze(0))

    # (a4) QF_SEEDVR2_POS_EMB_PATH env precedence + (b) explicit pos_emb_path precedence & "embedded" sentinel
    env_file = tmp_path / "env_pos.pt"
    exp_file = tmp_path / "exp_pos.pt"
    torch.save(env_t, env_file)
    torch.save(exp_t, exp_file)
    monkeypatch.setenv("QF_SEEDVR2_POS_EMB_PATH", str(env_file))
    disc_env = mvsr.discover_seedvr2_pos_emb(str(dit1), expected_dim=dim)
    assert disc_env is not None and torch.allclose(disc_env, env_t.unsqueeze(0))
    disc_exp = mvsr.discover_seedvr2_pos_emb(str(dit1), pos_emb_path=exp_file, expected_dim=dim)
    assert disc_exp is not None and torch.allclose(disc_exp, exp_t.unsqueeze(0))
    # Explicit "embedded" (via arg OR env) disables env and sibling auto-discovery
    pipe_emb_only = pvsr.QuantFuncSeedVR2Pipeline.from_pretrained(dit1, vae, pos_emb_path="embedded", runner=_cap_runner)
    assert pipe_emb_only.transformer.default_context_emb is None
    assert pipe_emb_only.transformer.pos_emb_path is None
    monkeypatch.setenv("QF_SEEDVR2_POS_EMB_PATH", "embedded")
    pipe_env_emb_only = pvsr.QuantFuncSeedVR2Pipeline.from_pretrained(dit1, vae, runner=_cap_runner)
    assert pipe_env_emb_only.transformer.default_context_emb is None
    assert pipe_env_emb_only.transformer.pos_emb_path is None
    monkeypatch.setenv("QF_SEEDVR2_POS_EMB_PATH", str(env_file))
    # Explicit symlink pos_emb_path allowed (follow_symlink=True)
    exp_link = tmp_path / "exp_pos_link.pt"
    os.symlink(exp_file, exp_link)
    disc_link = mvsr.discover_seedvr2_pos_emb(str(dit1), pos_emb_path=exp_link, expected_dim=dim)
    assert disc_link is not None and torch.allclose(disc_link, exp_t.unsqueeze(0))
    monkeypatch.delenv("QF_SEEDVR2_POS_EMB_PATH", raising=False)

    # (c) Explicit pos_emb_path & QF_SEEDVR2_POS_EMB_PATH fail closed on invalid/missing/corrupt/NaN/wrong_dim/oversized/FIFO
    corrupt_f = tmp_path / "corrupt.pt"
    corrupt_f.write_bytes(b"not a torch file")
    nan_f = tmp_path / "nan.pt"
    torch.save(torch.full((4, dim), float("nan")), nan_f)
    wrong_dim_f = tmp_path / "wrong_dim.pt"
    torch.save(torch.zeros((4, 64)), wrong_dim_f)
    oversized_f = tmp_path / "oversized.pt"
    oversized_f.write_bytes(b"\x00" * (mvsr._SEEDVR2_POS_EMB_MAX_BYTES + 16))
    for bad_exp in ("", "   ", tmp_path / "missing.pt", corrupt_f, nan_f, wrong_dim_f, oversized_f):
        with pytest.raises(ValueError):
            pvsr.QuantFuncSeedVR2Pipeline.from_pretrained(dit1, vae, pos_emb_path=bad_exp, runner=_cap_runner)
    if hasattr(os, "mkfifo"):
        fifo_p = tmp_path / "evil.pt"
        os.mkfifo(fifo_p)
        with pytest.raises(ValueError):
            mvsr.discover_seedvr2_pos_emb(str(dit1), pos_emb_path=fifo_p, expected_dim=dim)
    for bad_env in (str(tmp_path / "missing_env.pt"), str(corrupt_f), str(wrong_dim_f)):
        monkeypatch.setenv("QF_SEEDVR2_POS_EMB_PATH", bad_env)
        with pytest.raises(ValueError):
            pvsr.QuantFuncSeedVR2Pipeline.from_pretrained(dit1, vae, runner=_cap_runner)
    monkeypatch.delenv("QF_SEEDVR2_POS_EMB_PATH", raising=False)

    # (e) Bare checkpoint with no pos_emb: from_pretrained succeeds, __call__ without context_emb fails closed before step
    d_bare = tmp_path / "case_bare"
    d_bare.mkdir()
    dit_bare = d_bare / "seedvr2_ema_7b.safetensors"
    _write_safetensors_with_tensors(dit_bare, {"vid_in.proj.weight": ("BF16", [2, 2])})

    spy_bare = _make_flashvsr_spy_lib()
    spy_bare.strict_arch = "seedvr2"
    pipe_bare = pvsr.QuantFuncSeedVR2Pipeline.from_pretrained(dit_bare, vae, lib=spy_bare)
    native_tile_calls: list[Any] = []
    monkeypatch.setattr(
        pipe_bare,
        "_run_native_vsr_tile",
        lambda **kw: (native_tile_calls.append(kw.get("context_emb")), torch.zeros((1, kw["out_h"], kw["out_w"], 3)))[1],
    )
    with pytest.raises(ValueError, match="positive_conditioning"):
        _ = pipe_bare(frames, target_resolution=64)
    assert native_tile_calls == []

    # (e2) Non-_runner native branch forwards discovered default_context_emb into _run_native_vsr_tile
    pipe_native_disc = pvsr.QuantFuncSeedVR2Pipeline.from_pretrained(dit1, vae, lib=spy_bare)
    monkeypatch.setattr(
        pvsr,
        "_run_tiled_frames",
        lambda chunk, oh, ow, **kw: kw["tile_fn"](chunk, oh, ow, {"tile_index": 0}),
    )
    native_disc_ctx: list[Any] = []
    monkeypatch.setattr(
        pipe_native_disc,
        "_run_native_vsr_tile",
        lambda **kw: (native_disc_ctx.append(kw.get("context_emb")), torch.zeros((1, kw["out_h"], kw["out_w"], 3)))[1],
    )
    _ = pipe_native_disc(frames, target_resolution=64)
    assert len(native_disc_ctx) == 1
    assert native_disc_ctx[0] is not None and torch.allclose(native_disc_ctx[0], good_t.unsqueeze(0))

    # (f) Embedded positive_conditioning, wrapper.positive_conditioning, and empty {} synthetic header succeed
    for name, hdr in (
        ("emb1.safetensors", {"vid_in.proj.weight": ("BF16", [2, 2]), "positive_conditioning": ("BF16", [4, dim])}),
        (
            "emb2.safetensors",
            {"vid_in.proj.weight": ("BF16", [2, 2]), "model.diffusion_model.positive_conditioning": ("BF16", [4, dim])},
        ),
        ("empty.safetensors", {}),
    ):
        p_ok_dit = tmp_path / name
        _write_safetensors_with_tensors(p_ok_dit, hdr)
        ok_xfm = mvsr.QuantFuncSeedVR2Transformer(dit_path=str(p_ok_dit), vae_path=str(vae), _auto_load_lib=False)
        assert ok_xfm.has_embedded_pos_cond == (name != "empty.safetensors")

    # (g) Near-miss fake key foo_positive_conditioning fails closed
    dit_fake = tmp_path / "fake_pos.safetensors"
    _write_safetensors_with_tensors(
        dit_fake, {"vid_in.proj.weight": ("BF16", [2, 2]), "foo_positive_conditioning": ("BF16", [4, dim])}
    )
    pipe_fake = pvsr.QuantFuncSeedVR2Pipeline.from_pretrained(dit_fake, vae, lib=spy_bare)
    assert pipe_fake.transformer.has_embedded_pos_cond is False
    with pytest.raises(ValueError, match="positive_conditioning"):
        _ = pipe_fake(frames, target_resolution=64)

    # (h) Auto-discovery skips escaping symlink, corrupt file, oversized file, and FIFO; allows in-root symlink
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_pt = outside / "secret_pos.pt"
    torch.save(good_t, outside_pt)

    d_sec = tmp_path / "case_sec"
    d_sec.mkdir()
    dit_sec = d_sec / "seedvr2_ema_7b.safetensors"
    _write_safetensors_with_tensors(dit_sec, {"vid_in.proj.weight": ("BF16", [2, 2])})
    os.symlink(outside_pt, d_sec / "pos_emb.pt")
    assert mvsr.discover_seedvr2_pos_emb(str(dit_sec), expected_dim=dim) is None
    (d_sec / "pos_emb.pt").unlink()

    # Intermediate symlink parent directory (<dit_dir>/text_embeddings -> outside) MUST also be rejected
    os.symlink(outside, d_sec / "text_embeddings")
    torch.save(good_t, outside / "pos_emb.pt")
    assert mvsr.discover_seedvr2_pos_emb(str(dit_sec), expected_dim=dim) is None
    (d_sec / "text_embeddings").unlink()
    (outside / "pos_emb.pt").unlink()

    # In-root symlink inside allowed_real_roots IS accepted (TOCTOU-safe open_path = real_target)
    sub_ok = d_sec / "text_embeddings"
    sub_ok.mkdir()
    torch.save(good_t, sub_ok / "real_pos.pt")
    os.symlink(sub_ok / "real_pos.pt", d_sec / "pos_emb.pt")
    in_root = mvsr.discover_seedvr2_pos_emb(str(dit_sec), expected_dim=dim)
    assert in_root is not None and torch.allclose(in_root, good_t.unsqueeze(0))
    (d_sec / "pos_emb.pt").unlink()

    # Corrupt auto-discovered file is silently skipped (preserves backward compat)
    (d_sec / "pos_emb.pt").write_bytes(b"corrupt")
    assert mvsr.discover_seedvr2_pos_emb(str(dit_sec), expected_dim=dim) is None
    (d_sec / "pos_emb.pt").unlink()

    # Oversized auto-discovered file is skipped
    (d_sec / "pos_emb.pt").write_bytes(b"\x00" * (mvsr._SEEDVR2_POS_EMB_MAX_BYTES + 16))
    assert mvsr.discover_seedvr2_pos_emb(str(dit_sec), expected_dim=dim) is None
    (d_sec / "pos_emb.pt").unlink()

    # FIFO in auto-discovery path is skipped without blocking
    if hasattr(os, "mkfifo"):
        os.mkfifo(d_sec / "pos_emb.pt")
        assert mvsr.discover_seedvr2_pos_emb(str(dit_sec), expected_dim=dim) is None

    # M10 real source mutations
    # (1) Dropping abs_dir breaks HF symlink snapshot discovery
    cand_src = inspect.getsource(mvsr._candidate_seedvr2_pos_emb_paths)
    mut_cand_src = cand_src.replace(
        '(real_dir, os.path.join(real_dir, "text_embeddings"), abs_dir, os.path.join(abs_dir, "text_embeddings"))',
        '(real_dir, os.path.join(real_dir, "text_embeddings"))',
        1,
    )
    assert mut_cand_src != cand_src
    mut_ns: dict[str, Any] = dict(mvsr.__dict__)
    exec(compile(mut_cand_src, "<m10_cand>", "exec"), mut_ns)
    assert str(snap_dir / "pos_emb.pt") not in mut_ns["_candidate_seedvr2_pos_emb_paths"](str(link_dit))

    # (2) Substring match on _is_positive_cond_key falsely accepts foo_positive_conditioning
    key_src = inspect.getsource(mvsr._is_positive_cond_key)
    mut_key_src = key_src.replace(
        'key == "positive_conditioning" or key.endswith(".positive_conditioning")',
        '"positive_conditioning" in key',
        1,
    )
    assert mut_key_src != key_src
    exec(compile(mut_key_src, "<m10_key>", "exec"), mut_ns)
    assert mut_ns["_is_positive_cond_key"]("foo_positive_conditioning") is True
    assert mvsr._is_positive_cond_key("foo_positive_conditioning") is False

    # (3) Actually executing mutated QuantFuncSeedVR2Pipeline.__call__ without has_embedded_pos_cond guard bypasses rejection
    pvsr_src = Path(pvsr.__file__).read_text(encoding="utf-8")
    guard_target = 'and not bool(getattr(self.transformer, "has_embedded_pos_cond", False))'
    assert pvsr_src.count(guard_target) == 1
    mut_pvsr_name = pvsr.__name__ + "_mut_m10"
    import sys as _sys
    import types as _types

    mut_pvsr_mod = _types.ModuleType(mut_pvsr_name)
    monkeypatch.setitem(_sys.modules, mut_pvsr_name, mut_pvsr_mod)
    exec(compile(pvsr_src.replace(guard_target, "and False", 1), "<pvsr_mut_m10>", "exec"), mut_pvsr_mod.__dict__)
    mut_pvsr_mod.__dict__["_run_tiled_frames"] = lambda chunk, oh, ow, **kw: kw["tile_fn"](
        chunk, oh, ow, {"tile_index": 0}
    )
    mut_pipe_cls = mut_pvsr_mod.__dict__["QuantFuncSeedVR2Pipeline"]
    mut_pipe = mut_pipe_cls(pipe_bare.transformer, lib=spy_bare)
    mut_calls: list[int] = []
    monkeypatch.setattr(
        mut_pipe,
        "_run_native_vsr_tile",
        lambda **kw: (mut_calls.append(1), torch.zeros((1, kw["out_h"], kw["out_w"], 3)))[1],
    )
    _ = mut_pipe(frames, target_resolution=64)
    assert mut_calls == [1], "M10 survived: mutated pipeline did not bypass bare-checkpoint guard"


def test_torch216_restricted_legacy_nonzip_pth_security_and_seedvr2_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify PyTorch >= 2.16 non-ZIP `.pth` fallback across ensure_safetensors_artifact & SeedVR2 pos_emb, plus CWE-908/CWE-770/RCE/sparse."""
    import collections
    import io
    import pickle
    import struct
    from safetensors.torch import load_file as _st_load_file
    from quantfunc.core import checkpoint as _ckpt

    class _Torch216Proxy:
        def __getattr__(self, name: str) -> Any:
            return getattr(torch, name)

        def load(self, f: Any, *args: Any, **kwargs: Any) -> Any:
            if kwargs.get("weights_only", False):
                raise pickle.UnpicklingError(
                    "Cannot use ``weights_only=True`` with a checkpoint that is not in the zipfile format"
                )
            return torch.load(f, *args, **kwargs)

    class _TorchOtherUnpicklingProxy:
        def __getattr__(self, name: str) -> Any:
            return getattr(torch, name)

        def load(self, f: Any, *args: Any, **kwargs: Any) -> Any:
            raise pickle.UnpicklingError("Weights only load failed: unsupported global foo.Bar")

    t216 = _Torch216Proxy()
    models = tmp_path / "models"
    cache = tmp_path / "cache"
    models.mkdir()
    cache.mkdir()

    # 1) Positive: single tensor + nested OrderedDict + shared storage view under simulated PyTorch 2.16
    want = torch.arange(24, dtype=torch.float16).reshape(1, 3, 8)
    p_single = models / "posi_prompt_emb.pth"
    torch.save(want, p_single, _use_new_zipfile_serialization=False)
    out_st = pvsr.ensure_safetensors_artifact(p_single, allowed_roots=[models], cache_dir=cache, torch_mod=t216)
    assert torch.equal(_st_load_file(out_st)["positive_conditioning"], want)

    backing = torch.arange(16, dtype=torch.float32)
    nested = collections.OrderedDict([("state_dict", collections.OrderedDict([("a", backing[:8]), ("b", backing[8:])]))])
    p_nested = models / "nested.pth"
    torch.save(nested, p_nested, _use_new_zipfile_serialization=False)
    out_nested = pvsr.ensure_safetensors_artifact(p_nested, allowed_roots=[models], cache_dir=cache, torch_mod=t216)
    got_nested = _st_load_file(out_nested)
    assert torch.equal(got_nested["a"], backing[:8]) and torch.equal(got_nested["b"], backing[8:])

    # 2) Positive: SeedVR2 pos_emb legacy non-ZIP `.pth` routed through core.checkpoint.load_torch_weights_only_compat
    p_pos = models / "pos_emb.pth"
    want_pos = torch.randn((4, mvsr.SEEDVR2_TXT_IN_DIM), dtype=torch.bfloat16)
    torch.save(want_pos, p_pos, _use_new_zipfile_serialization=False)
    monkeypatch.setattr(torch, "load", t216.load)
    got_pos = mvsr._load_pos_emb_from_path_bounded(str(p_pos), expected_dim=mvsr.SEEDVR2_TXT_IN_DIM, strict_errors=True)
    assert got_pos is not None and torch.equal(got_pos, want_pos.unsqueeze(0))

    # 3) Negative: non-zipfile UnpicklingError -> ValueError("weights_only")
    with pytest.raises(ValueError, match="weights_only"):
        _ckpt.load_torch_weights_only_compat(io.BytesIO(b"junk"), _TorchOtherUnpicklingProxy(), max_unpacked_bytes=1024)

    # 4) Negative: RCE os.system & sparse tensor rejected (zero execution)
    class _RCE:
        def __reduce__(self) -> tuple[Any, tuple[str]]:
            return (os.system, ("echo SHOULD_NEVER_EXEC_RCE",))

    p_rce = models / "rce.pth"
    torch.save({"evil": _RCE()}, p_rce, _use_new_zipfile_serialization=False)
    with pytest.raises(ValueError, match="disallowed global"):
        pvsr.ensure_safetensors_artifact(p_rce, allowed_roots=[models], cache_dir=cache, torch_mod=t216)

    p_sp = models / "sparse.pth"
    torch.save(
        {"sp": torch.sparse_coo_tensor(torch.tensor([[0], [0]]), torch.tensor([1.0]), (2, 2))},
        p_sp,
        _use_new_zipfile_serialization=False,
    )
    with pytest.raises(ValueError, match="weights_only"):
        pvsr.ensure_safetensors_artifact(p_sp, allowed_roots=[models], cache_dir=cache, torch_mod=t216)

    # 5) Negative CWE-908 & CWE-770: omitted/duplicate/view storage_keys and unbacked 512 MiB allocation DoS
    def _craft_legacy(storage_numel: int, keys_list: list[Any], raw_tail: bytes = b"", view_meta: Any = None) -> io.BytesIO:
        buf = io.BytesIO()
        pickle.dump(torch.serialization.MAGIC_NUMBER, buf, protocol=2)
        pickle.dump(torch.serialization.PROTOCOL_VERSION, buf, protocol=2)
        pickle.dump({"protocol_version": 1001, "little_endian": True, "type_sizes": {"short": 2, "int": 4, "long": 4}}, buf, protocol=2)

        class _Ref:
            pass

        class _P(pickle.Pickler):
            def persistent_id(self, obj: Any) -> Any:
                if isinstance(obj, _Ref):
                    return ("storage", torch.ByteStorage, "0", "cpu", storage_numel, view_meta)
                return None

        _P(buf, protocol=2).dump(_Ref())
        pickle.dump(keys_list, buf, protocol=2)
        buf.write(raw_tail)
        buf.seek(0)
        return buf

    with pytest.raises(ValueError, match="unpopulated"):
        _ckpt._load_legacy_nonzip_pth_restricted(_craft_legacy(16, []), torch, max_unpacked_bytes=1 << 20)

    tail_dup = struct.pack("<q", 4) + b"AAAA" + struct.pack("<q", 4) + b"BBBB"
    with pytest.raises(ValueError, match="duplicate"):
        _ckpt._load_legacy_nonzip_pth_restricted(_craft_legacy(4, ["0", "0"], tail_dup), torch, max_unpacked_bytes=1 << 20)

    with pytest.raises(ValueError, match="unknown storage key"):
        _ckpt._load_legacy_nonzip_pth_restricted(
            _craft_legacy(4, ["0", "v0"], tail_dup, view_meta=("v0", 0, 4)), torch, max_unpacked_bytes=1 << 20
        )

    with pytest.raises(ValueError, match="exceeds limit"):
        _ckpt._load_legacy_nonzip_pth_restricted(
            _craft_legacy(512 * 1024 * 1024, ["0"]), torch, max_unpacked_bytes=4 << 30
        )

    with open(p_single, "rb") as fh:
        with pytest.raises(ValueError, match="max_unpacked_bytes=16"):
            _ckpt._load_legacy_nonzip_pth_restricted(fh, torch, max_unpacked_bytes=16)

    # 6) Multi-chunk readinto loop (> 4 MiB: 4 MiB + 16 B) verifies multi-iteration copy & tail chunk
    want_big = torch.arange(2_097_160, dtype=torch.int16)
    p_big = models / "big_chunked.pth"
    torch.save(want_big, p_big, _use_new_zipfile_serialization=False)
    with open(p_big, "rb") as fh:
        got_big = _ckpt.load_torch_weights_only_compat(fh, t216, max_unpacked_bytes=16 << 20)
    assert torch.equal(got_big, want_big)

    # 7) Positive view_metadata slice value verification & empty 0-numel storage
    tail_view = struct.pack("<q", 8) + bytes(range(10, 18))
    got_view = _ckpt._load_legacy_nonzip_pth_restricted(
        _craft_legacy(8, ["0"], tail_view, view_meta=("v0", 2, 4)),
        torch,
        max_unpacked_bytes=1 << 20,
    )
    assert list(got_view) == [12, 13, 14, 15]
    got_empty = _ckpt._load_legacy_nonzip_pth_restricted(
        _craft_legacy(0, ["0"], struct.pack("<q", 0)),
        torch,
        max_unpacked_bytes=1 << 20,
    )
    assert len(got_empty) == 0

    # 8) Complete negative branch matrix: empty/magic/proto/endian/BUILD/collisions/hashability/truncation
    def _craft_custom(
        refs: list[tuple[Any, ...]],
        keys_list: Any,
        raw_tail: bytes = b"",
        *,
        magic: Any = torch.serialization.MAGIC_NUMBER,
        proto: Any = torch.serialization.PROTOCOL_VERSION,
        sys_info: Any = None,
    ) -> io.BytesIO:
        buf = io.BytesIO()
        pickle.dump(magic, buf, protocol=2)
        pickle.dump(proto, buf, protocol=2)
        pickle.dump(
            {"protocol_version": 1001, "little_endian": True, "type_sizes": {"short": 2, "int": 4, "long": 4}}
            if sys_info is None
            else sys_info,
            buf,
            protocol=2,
        )
        markers = [object() for _ in refs]
        ref_map = {id(m): r for m, r in zip(markers, refs)}

        class _P2(pickle.Pickler):
            def persistent_id(self, obj: Any) -> Any:
                return ref_map.get(id(obj))

        _P2(buf, protocol=2).dump(markers)
        pickle.dump(keys_list, buf, protocol=2)
        buf.write(raw_tail)
        buf.seek(0)
        return buf

    with pytest.raises(ValueError, match="empty file"):
        _ckpt._load_legacy_nonzip_pth_restricted(io.BytesIO(b""), torch, max_unpacked_bytes=1024)
    with pytest.raises(ValueError, match="invalid magic number"):
        _ckpt._load_legacy_nonzip_pth_restricted(_craft_custom([], [], magic=12345), torch, max_unpacked_bytes=1024)
    with pytest.raises(ValueError, match="unsupported protocol version"):
        _ckpt._load_legacy_nonzip_pth_restricted(_craft_custom([], [], proto=999), torch, max_unpacked_bytes=1024)
    with pytest.raises(ValueError, match="unsupported sys_info endianness"):
        _ckpt._load_legacy_nonzip_pth_restricted(_craft_custom([], [], sys_info={"little_endian": False}), torch, max_unpacked_bytes=1024)

    buf_build = io.BytesIO()
    pickle.dump(torch.serialization.MAGIC_NUMBER, buf_build, protocol=2)
    pickle.dump(torch.serialization.PROTOCOL_VERSION, buf_build, protocol=2)
    pickle.dump({"little_endian": True}, buf_build, protocol=2)
    buf_build.write(b"\x80\x02ctorch\nByteStorage\n}\x8c\x05dtypeq\x00Nsb.")
    buf_build.seek(0)
    with pytest.raises(ValueError, match="storage tag mutation forbidden"):
        _ckpt._load_legacy_nonzip_pth_restricted(buf_build, torch, max_unpacked_bytes=1024)

    with pytest.raises(ValueError, match="storage dtype mismatch"):
        _ckpt._load_legacy_nonzip_pth_restricted(
            _craft_custom(
                [("storage", torch.ByteStorage, "0", "cpu", 4, None), ("storage", torch.FloatStorage, "0", "cpu", 4, None)],
                ["0"],
                struct.pack("<q", 4) + b"AAAA",
            ),
            torch,
            max_unpacked_bytes=1 << 20,
        )
    with pytest.raises(ValueError, match="view/root key collision"):
        _ckpt._load_legacy_nonzip_pth_restricted(
            _craft_custom([("storage", torch.ByteStorage, "0", "cpu", 4, ("0", 0, 2))], ["0"], struct.pack("<q", 4) + b"AAAA"),
            torch,
            max_unpacked_bytes=1 << 20,
        )
    with pytest.raises(ValueError, match="root/view key collision"):
        _ckpt._load_legacy_nonzip_pth_restricted(
            _craft_custom(
                [("storage", torch.ByteStorage, "0", "cpu", 4, ("v0", 0, 2)), ("storage", torch.ByteStorage, "v0", "cpu", 4, None)],
                ["0", "v0"],
                struct.pack("<q", 4) + b"AAAA" + struct.pack("<q", 4) + b"BBBB",
            ),
            torch,
            max_unpacked_bytes=1 << 20,
        )
    with pytest.raises(ValueError, match="non-hashable root_key"):
        _ckpt._load_legacy_nonzip_pth_restricted(
            _craft_custom([("storage", torch.ByteStorage, ["bad"], "cpu", 4, None)], [], b""),
            torch,
            max_unpacked_bytes=1 << 20,
        )
    with pytest.raises(ValueError, match="non-hashable view_key"):
        _ckpt._load_legacy_nonzip_pth_restricted(
            _craft_custom([("storage", torch.ByteStorage, "0", "cpu", 4, (["bad"], 0, 2))], ["0"], struct.pack("<q", 4) + b"AAAA"),
            torch,
            max_unpacked_bytes=1 << 20,
        )
    with pytest.raises(ValueError, match="non-hashable storage_key"):
        _ckpt._load_legacy_nonzip_pth_restricted(
            _craft_custom([("storage", torch.ByteStorage, "0", "cpu", 4, None)], [["bad"]], struct.pack("<q", 4) + b"AAAA"),
            torch,
            max_unpacked_bytes=1 << 20,
        )
    with pytest.raises(ValueError, match="storage view out of range"):
        _ckpt._load_legacy_nonzip_pth_restricted(
            _craft_custom([("storage", torch.ByteStorage, "0", "cpu", 4, ("v0", 2, 4))], ["0"], struct.pack("<q", 4) + b"AAAA"),
            torch,
            max_unpacked_bytes=1 << 20,
        )
    with pytest.raises(ValueError, match="invalid storage key table"):
        _ckpt._load_legacy_nonzip_pth_restricted(
            _craft_custom([("storage", torch.ByteStorage, "0", "cpu", 4, None)], "0", struct.pack("<q", 4) + b"AAAA"),
            torch,
            max_unpacked_bytes=1 << 20,
        )
    with pytest.raises(ValueError, match="truncated storage header"):
        _ckpt._load_legacy_nonzip_pth_restricted(_craft_legacy(4, ["0"], b"\x01\x02"), torch, max_unpacked_bytes=1 << 20)
    with pytest.raises(ValueError, match="storage length mismatch"):
        _ckpt._load_legacy_nonzip_pth_restricted(_craft_legacy(4, ["0"], struct.pack("<q", 2) + b"AA"), torch, max_unpacked_bytes=1 << 20)
    with pytest.raises(ValueError, match="truncated storage payload"):
        _ckpt._load_legacy_nonzip_pth_restricted(_craft_legacy(4, ["0"], struct.pack("<q", 4) + b"AA"), torch, max_unpacked_bytes=1 << 20)


def test_seedvr2_960_raised_cosine_tail_overlap_and_other_vsr_linear(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify SeedVR2 default 960, 768px fallback tail overlap, raised_cosine, and Relay/Flash/PSSR linear parity."""
    import ctypes
    import math

    from quantfunc.pipelines import _tile_blend as tb

    # 1. SeedVR2 preset defaults to 960x960 (avoiding 1024^2 narrow edge windows)
    _, _, seed_vcfg = mvsr.load_vsr_preset("seedvr2")
    assert int(seed_vcfg["default_tile_h"]) == 960
    assert int(seed_vcfg["default_tile_w"]) == 960

    # 2. Pure-Python fallback: actual_overlap_feather=True computes 768px X & 656px Y on 4K tail seams; False stays 64px
    _, _, rects_actual = mvsr.plan_vsr_tiles(
        2160,
        3840,
        num_frames=1,
        scale_factor=1,
        align_multiple=16,
        tile_h=960,
        tile_w=960,
        overlap_h=64,
        overlap_w=64,
        lib=None,
        actual_overlap_feather=True,
    )
    assert len(rects_actual) == 15
    y_starts = sorted({r["out_y0"] for r in rects_actual})
    x_starts = sorted({r["out_x0"] for r in rects_actual})
    assert y_starts == [0, 896, 1200]
    assert x_starts == [0, 896, 1792, 2688, 2880]
    row0 = [r for r in rects_actual if r["out_y0"] == 0]
    assert row0[3]["feather_left"] == 64 and row0[3]["feather_right"] == 768
    assert row0[4]["feather_left"] == 768 and row0[4]["feather_right"] == 0
    col0 = [r for r in rects_actual if r["out_x0"] == 0]
    assert col0[0]["feather_top"] == 0 and col0[0]["feather_bottom"] == 64
    assert col0[1]["feather_top"] == 64 and col0[1]["feather_bottom"] == 656
    assert col0[2]["feather_top"] == 656 and col0[2]["feather_bottom"] == 0

    _, _, rects_legacy = mvsr.plan_vsr_tiles(
        2160,
        3840,
        num_frames=1,
        scale_factor=1,
        align_multiple=16,
        tile_h=960,
        tile_w=960,
        overlap_h=64,
        overlap_w=64,
        lib=None,
        actual_overlap_feather=False,
    )
    row0_leg = [r for r in rects_legacy if r["out_y0"] == 0]
    assert row0_leg[3]["feather_right"] == 64 and row0_leg[4]["feather_left"] == 64

    # 3. Native qf_upscale_plan_tiles branch honors actual_overlap_feather consistently with Python fallback
    class _NativeTilePlanLib:
        _qf_engine_version = (0, 0, 28)

        def __init__(self, *, multi: bool = False) -> None:
            self._multi = multi

        def qf_version(self) -> bytes:
            return b"0.0.28"

        def qf_last_error(self) -> bytes:
            return b""

        def qf_default_upscale_tile_plan_params(self) -> Any:
            return mvsr.QFUpscaleTilePlanParams(struct_size=ctypes.sizeof(mvsr.QFUpscaleTilePlanParams))

        def qf_upscale_plan_tiles(self, pp: Any) -> int:
            p = pp._obj
            if self._multi:
                p.out_num_tiles.contents.value = 2
                p.out_eff_tile_h.contents.value = 960
                p.out_eff_tile_w.contents.value = 960
                if p.out_tiles:
                    t0, t1 = p.out_tiles[0], p.out_tiles[1]
                    t0.out_x0, t0.out_y0, t0.out_x1, t0.out_y1 = 0, 0, 960, 960
                    t0.feather_left, t0.feather_top, t0.feather_right, t0.feather_bottom = 240, 0, 240, 0
                    t1.out_x0, t1.out_y0, t1.out_x1, t1.out_y1 = 192, 0, 1152, 960
                    t1.feather_left, t1.feather_top, t1.feather_right, t1.feather_bottom = 240, 0, 240, 0
                return 0
            p.out_num_tiles.contents.value = 1
            p.out_eff_tile_h.contents.value = 960
            p.out_eff_tile_w.contents.value = 960
            if p.out_tiles:
                t = p.out_tiles[0]
                t.out_x0, t.out_y0, t.out_x1, t.out_y1 = 0, 0, 960, 960
                t.feather_left, t.feather_top, t.feather_right, t.feather_bottom = 240, 0, 240, 0
            return 0

    # Mark native symbols present for has_vsr_capi
    def _wrap_native_lib(*, multi: bool = False) -> _NativeTilePlanLib:
        nlib_obj = _NativeTilePlanLib(multi=multi)
        for sym in (
            "qf_default_upscale_tile_plan_params",
            "qf_upscale_plan_tiles",
            "qf_upscale_color_fix",
            "qf_default_upscale_color_fix_params",
            "qf_upscale_encode_step",
            "qf_default_upscale_encode_params",
            "qf_upscale_decode_step",
            "qf_default_upscale_decode_params",
            "qf_upscale_dit_step",
            "qf_default_upscale_dit_step_params",
        ):
            if not hasattr(nlib_obj, sym):
                setattr(nlib_obj, sym, lambda *_a, **_kw: 0)
        return nlib_obj

    nlib = _wrap_native_lib(multi=False)
    nlib_multi = _wrap_native_lib(multi=True)
    monkeypatch.setattr(mvsr, "has_vsr_capi", lambda _l: True)
    # 1-tile native with actual_overlap_feather=True recomputes stale 240 -> 0
    _, _, rects_native = mvsr.plan_vsr_tiles(
        960,
        960,
        scale_factor=1,
        tile_h=960,
        tile_w=960,
        overlap_h=64,
        overlap_w=64,
        lib=nlib,
        actual_overlap_feather=True,
    )
    assert rects_native[0]["feather_left"] == 0 and rects_native[0]["feather_right"] == 0
    # 1-tile native with actual_overlap_feather=False leaves engine-provided 240 untouched
    _, _, rects_native_raw = mvsr.plan_vsr_tiles(
        960,
        960,
        scale_factor=1,
        tile_h=960,
        tile_w=960,
        overlap_h=64,
        overlap_w=64,
        lib=nlib,
        actual_overlap_feather=False,
    )
    assert rects_native_raw[0]["feather_left"] == 240 and rects_native_raw[0]["feather_right"] == 240
    # Multi-tile native with actual_overlap_feather=True recomputes stale 240 -> exact 768px overlap
    _, _, rects_native_multi = mvsr.plan_vsr_tiles(
        960,
        1152,
        scale_factor=1,
        tile_h=960,
        tile_w=960,
        overlap_h=64,
        overlap_w=64,
        lib=nlib_multi,
        actual_overlap_feather=True,
    )
    assert (rects_native_multi[0]["feather_left"], rects_native_multi[0]["feather_right"]) == (0, 768)
    assert (rects_native_multi[1]["feather_left"], rects_native_multi[1]["feather_right"]) == (768, 0)

    # Irregular two-row native tile layout: pairwise intersection handles both wide-spanning row & staggered seams
    irreg_rects = [
        {"out_x0": 0, "out_y0": 0, "out_x1": 600, "out_y1": 512, "feather_left": 9, "feather_top": 9, "feather_right": 9, "feather_bottom": 9},
        {"out_x0": 500, "out_y0": 0, "out_x1": 1024, "out_y1": 512, "feather_left": 9, "feather_top": 9, "feather_right": 9, "feather_bottom": 9},
        {"out_x0": 0, "out_y0": 400, "out_x1": 1024, "out_y1": 960, "feather_left": 9, "feather_top": 9, "feather_right": 9, "feather_bottom": 9},
    ]
    mvsr._apply_actual_overlap_feather(irreg_rects)
    assert (irreg_rects[0]["feather_left"], irreg_rects[0]["feather_right"], irreg_rects[0]["feather_top"], irreg_rects[0]["feather_bottom"]) == (0, 100, 0, 112)
    # tile 2 spans [0,1024)x[400,960), overlapping tile 1 [500,1024)x[0,512) -> left overlap max(100, 1024-500)=524
    assert (irreg_rects[1]["feather_left"], irreg_rects[1]["feather_right"], irreg_rects[1]["feather_top"], irreg_rects[1]["feather_bottom"]) == (524, 0, 0, 112)
    assert (irreg_rects[2]["feather_left"], irreg_rects[2]["feather_right"], irreg_rects[2]["feather_top"], irreg_rects[2]["feather_bottom"]) == (0, 524, 112, 0)
    stagger_rects = [
        {"out_x0": 0, "out_y0": 0, "out_x1": 500, "out_y1": 360, "feather_left": 0, "feather_top": 0, "feather_right": 0, "feather_bottom": 0},
        {"out_x0": 420, "out_y0": 0, "out_x1": 900, "out_y1": 360, "feather_left": 0, "feather_top": 0, "feather_right": 0, "feather_bottom": 0},
        {"out_x0": 0, "out_y0": 360, "out_x1": 300, "out_y1": 720, "feather_left": 0, "feather_top": 0, "feather_right": 0, "feather_bottom": 0},
        {"out_x0": 250, "out_y0": 360, "out_x1": 900, "out_y1": 720, "feather_left": 0, "feather_top": 0, "feather_right": 0, "feather_bottom": 0},
    ]
    mvsr._apply_actual_overlap_feather(stagger_rects)
    assert (stagger_rects[0]["feather_right"], stagger_rects[1]["feather_left"]) == (80, 80)
    assert (stagger_rects[2]["feather_right"], stagger_rects[3]["feather_left"]) == (50, 50)
    assert all(r["feather_top"] == 0 and r["feather_bottom"] == 0 for r in stagger_rects)
    monkeypatch.undo()

    # 4. RaisedCosine 2-tile complementary sum == 1.0, 3-tile & overlapping-ramp normalized constant == 1.0
    for ov in (64, 768):
        wa = tb.make_axis_blend_weights_1d(960, 0, ov, blend_curve="raised_cosine", min_weight=1e-6, device="cpu", torch_mod=torch)
        wb = tb.make_axis_blend_weights_1d(960, ov, 0, blend_curve="raised_cosine", min_weight=1e-6, device="cpu", torch_mod=torch)
        assert float((wa[960 - ov :] + wb[:ov] - 1.0).abs().max().item()) <= 1e-6
        assert float(wa[0].item()) == pytest.approx(1.0)
        assert float(wb[-1].item()) == pytest.approx(1.0)

    # 3-tile normalized reconstruction of constant 1.0 (incl. overlapping ramps ov_start + ov_end > length)
    w_ov = tb.make_axis_blend_weights_1d(100, 70, 70, blend_curve="raised_cosine", min_weight=1e-4, device="cpu", torch_mod=torch)
    assert float(w_ov.min().item()) >= 1e-4
    assert torch.allclose(w_ov, w_ov.flip(0), atol=1e-6)
    acc = torch.zeros(220, dtype=torch.float32)
    wt = torch.zeros(220, dtype=torch.float32)
    spans = [(0, 100, 0, 70), (60, 160, 40, 40), (120, 220, 70, 0)]
    for s0, s1, os_, oe_ in spans:
        ww = tb.make_axis_blend_weights_1d(s1 - s0, os_, oe_, blend_curve="raised_cosine", min_weight=1e-4, device="cpu", torch_mod=torch)
        acc[s0:s1] += ww
        wt[s0:s1] += ww
    assert float((acc / wt.clamp(min=1e-6) - 1.0).abs().max().item()) <= 1e-6

    # Default linear matches legacy formula identically & honors explicit min_weight
    w_lin = pvsr._feather_weights_1d(16, 4, 6, device="cpu", torch_mod=torch)
    exp_head = torch.arange(1, 5, dtype=torch.float32) / 5.0
    exp_tail = torch.arange(6, 0, -1, dtype=torch.float32) / 7.0
    assert torch.allclose(w_lin[:4], exp_head, atol=1e-7)
    assert torch.allclose(w_lin[4:10], torch.ones(6), atol=1e-7)
    assert torch.allclose(w_lin[10:], exp_tail, atol=1e-7)
    w_lin_clamped = tb.make_axis_blend_weights_1d(
        16, 4, 6, blend_curve="linear", min_weight=0.5, device="cpu", torch_mod=torch
    )
    assert float(w_lin_clamped.min().item()) == pytest.approx(0.5)
    assert torch.allclose(w_lin_clamped[:4], exp_head.clamp(min=0.5), atol=1e-7)
    assert torch.allclose(w_lin_clamped[10:], exp_tail.clamp(min=0.5), atol=1e-7)

    # axis_tile_intervals positive edge cases + negative fail-closed validation
    assert tb.axis_tile_intervals(10, 16, 0) == [(0, 10)]
    assert tb.axis_tile_intervals(10, 10, 0) == [(0, 10)]
    assert tb.axis_tile_intervals(20, 10, 0) == [(0, 10), (10, 20)]
    for bad_args in (
        (0, 10, 0),
        (-4, 10, 0),
        (10, 0, 0),
        (10, -2, 0),
        (10, 10, -1),
        (10, 10, 10),
        (10, 10, 15),
        (True, 10, 0),
        (10, True, 0),
        (10, 10, False),
        (10.0, 10, 0),
    ):
        with pytest.raises(ValueError):
            tb.axis_tile_intervals(*bad_args)  # type: ignore[arg-type]

    # Negative validation on _tile_blend
    for bad_kw in (
        {"length": 0, "ov_start": 0, "ov_end": 0},
        {"length": 16, "ov_start": -1, "ov_end": 0},
        {"length": 16, "ov_start": 0, "ov_end": -1},
        {"length": 16, "ov_start": 4, "ov_end": 4, "blend_curve": "quadratic"},
        {"length": 16, "ov_start": 4, "ov_end": 4, "min_weight": float("nan")},
        {"length": 16, "ov_start": 4, "ov_end": 4, "min_weight": float("inf")},
        {"length": 16, "ov_start": 4, "ov_end": 4, "min_weight": -0.1},
        {"length": 16, "ov_start": 4, "ov_end": 4, "min_weight": 1.5},
        {"length": 16, "ov_start": 4, "ov_end": 4, "min_weight": True},
    ):
        with pytest.raises(ValueError):
            tb.make_axis_blend_weights_1d(**bad_kw, torch_mod=torch)

    # 5. _StrictDevTorch compatibility (NO torch.minimum, NO .abs(), tensor-on-left)
    class _StrictTensor:
        def __init__(self, data: torch.Tensor) -> None:
            self._data = data

        def clamp(self, *a: Any, **kw: Any) -> _StrictTensor:
            return _StrictTensor(self._data.clamp(*a, **kw))

        def __getitem__(self, k: Any) -> _StrictTensor:
            return _StrictTensor(self._data[k])

        def __setitem__(self, k: Any, v: Any) -> None:
            self._data[k] = v._data if isinstance(v, _StrictTensor) else v

        def __add__(self, o: Any) -> _StrictTensor:
            return _StrictTensor(self._data + (o._data if isinstance(o, _StrictTensor) else o))

        def __sub__(self, o: Any) -> _StrictTensor:
            return _StrictTensor(self._data - (o._data if isinstance(o, _StrictTensor) else o))

        def __rsub__(self, o: Any) -> _StrictTensor:
            return _StrictTensor((o._data if isinstance(o, _StrictTensor) else o) - self._data)

        def __mul__(self, o: Any) -> _StrictTensor:
            return _StrictTensor(self._data * (o._data if isinstance(o, _StrictTensor) else o))

        def __truediv__(self, o: Any) -> _StrictTensor:
            return _StrictTensor(self._data / (o._data if isinstance(o, _StrictTensor) else o))

    class _StrictTorch:
        float32 = torch.float32

        @staticmethod
        def ones(n: int, *, device: Any = None, dtype: Any = None) -> _StrictTensor:
            return _StrictTensor(torch.ones(n, dtype=dtype))

        @staticmethod
        def arange(*a: Any, device: Any = None, dtype: Any = None) -> _StrictTensor:
            return _StrictTensor(torch.arange(*a, dtype=dtype))

        @staticmethod
        def cos(t: _StrictTensor) -> _StrictTensor:
            return _StrictTensor(torch.cos(t._data))

    for curve in ("linear", "raised_cosine"):
        s_out = tb.make_axis_blend_weights_1d(10, 7, 7, blend_curve=curve, min_weight=1e-4, device="cpu", torch_mod=_StrictTorch)
        r_out = tb.make_axis_blend_weights_1d(10, 7, 7, blend_curve=curve, min_weight=1e-4, device="cpu", torch_mod=torch)
        assert torch.allclose(s_out._data, r_out, atol=1e-6)
        assert math.isfinite(float(s_out._data.sum().item()))

    # 6. Pipeline scoping: ONLY SeedVR2 enables raised_cosine + actual_overlap_feather; Relay/Flash stay linear/False
    seen_calls: list[tuple[str, str, bool]] = []
    orig_tiled = pvsr._run_tiled_frames

    def _spy_tiled(*a: Any, **kw: Any) -> Any:
        seen_calls.append(
            (active_arch, str(kw.get("blend_curve", "linear")), bool(kw.get("actual_overlap_feather", False)))
        )
        return orig_tiled(*a, **kw)

    monkeypatch.setattr(pvsr, "_run_tiled_frames", _spy_tiled)
    dit_s = tmp_path / "seedvr2_ema_3b.safetensors"
    vae_s = tmp_path / "seedvr2_ema_vae.safetensors"
    dit_r = tmp_path / "relayvsr_x4.safetensors"
    vae_r = tmp_path / "relayvsr_flash_vae.safetensors"
    dit_f = tmp_path / "flashvsr_1_3b.safetensors"
    tcd_f = tmp_path / "TCDecoder.pth"
    prm_f = tmp_path / "posi_prompt_emb.pth"
    for p in (dit_s, vae_s, dit_r, vae_r, dit_f):
        _write_safetensors_empty(p)
    torch.save({"dec.w": torch.ones((2, 2))}, tcd_f, _use_new_zipfile_serialization=False)
    torch.save(torch.ones((1, 4, 16)), prm_f, _use_new_zipfile_serialization=False)

    active_arch = "seedvr2"
    with pvsr.QuantFuncSeedVR2Pipeline.from_pretrained(dit_s, vae_s, runner=_bilinear_runner) as sp:
        sp(torch.rand((1, 32, 32, 3)), target_resolution=128, tile_size=64, tile_overlap=16, color_correction="none")
    active_arch = "relayvsr"
    with pvsr.QuantFuncRelayVSRPipeline.from_pretrained(dit_r, vae_r, upscale_factor=4, runner=_bilinear_runner) as rp:
        rp(torch.rand((1, 32, 32, 3)), tile_size=64, tile_overlap=16, color_correction="none")
    active_arch = "flashvsr"
    with pvsr.QuantFuncFlashVSRPipeline.from_pretrained(
        dit_f, tcd_f, prompt_emb_path=prm_f, upscale_factor=4, runner=_bilinear_runner
    ) as fp:
        fp(torch.rand((1, 32, 32, 3)), tile_size=128, tile_overlap=0, color_correction="none")

    assert seen_calls == [
        ("seedvr2", "raised_cosine", True),
        ("relayvsr", "linear", False),
        ("flashvsr", "linear", False),
    ]



