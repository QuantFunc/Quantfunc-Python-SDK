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

    ok_stage = mvsr.normalize_vsr_parallel_config(
        SimpleNamespace(devices=[0, 1], strategy="stage_split", vae_strategy="auto"),
        sm_probe=lambda _i: 120,
        device_count_probe=lambda: 2,
    )
    assert ok_stage is not None and ok_stage["strategy"] == "stage_split"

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
