"""Track B3 (v0.3.1 R4o) unit & mutation tests (S1-S11, M1-M11) for SDK Media & Host-RAM Parity."""
from __future__ import annotations

import ast
import ctypes
import gc
import inspect
import json
import math
import os
import re
import subprocess
import sys
import textwrap
import threading
import time
import tracemalloc
import types
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import av
import numpy as np
import pytest
import torch
from PIL import Image

import quantfunc
from quantfunc.core import memory as mem
from quantfunc.native import capi, loader
from quantfunc.pipelines import media

SDK_ROOT = Path(__file__).resolve().parent.parent


def _make_frames(n: int, h: int, w: int, *, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    y = torch.linspace(0.0, 1.0, h, dtype=torch.float32).view(1, h, 1, 1)
    x = torch.linspace(0.0, 1.0, w, dtype=torch.float32).view(1, 1, w, 1)
    t = torch.linspace(0.0, 1.0, max(n, 2), dtype=torch.float32)[:n].view(n, 1, 1, 1)
    rgb = torch.cat(
        [
            (x * 0.7 + t * 0.3).expand(n, h, w, 1),
            (y * 0.8 + (1.0 - t) * 0.2).expand(n, h, w, 1),
            ((x + y) * 0.5).expand(n, h, w, 1),
        ],
        dim=-1,
    )
    if dtype == torch.uint8:
        return (rgb * 255.0).round().to(torch.uint8)
    return rgb.to(dtype=dtype)


def _make_tone(sr: int, dur_s: float, *, channels: int = 2) -> torch.Tensor:
    n = max(1, int(round(sr * dur_s)))
    t = torch.arange(n, dtype=torch.float32) / float(sr)
    sig = 0.4 * torch.sin(2.0 * math.pi * 440.0 * t)
    return sig.unsqueeze(0).repeat(channels, 1).contiguous()


def _probe_mp4(path: Path) -> dict[str, Any]:
    with av.open(str(path), mode="r") as c:
        vs = c.streams.video[0]
        cc = vs.codec_context
        v_dur_ms = float(vs.duration * vs.time_base) * 1000.0 if vs.duration is not None else 0.0
        frames_rgb: list[np.ndarray] = []
        for f in c.decode(video=0):
            frames_rgb.append(f.to_ndarray(format="rgb24"))
        a_info: dict[str, Any] = {"audio": None}
        if c.streams.audio:
            ast_s = c.streams.audio[0]
            a_dur_ms = float(ast_s.duration * ast_s.time_base) * 1000.0 if ast_s.duration is not None else 0.0
            a_chunks: list[np.ndarray] = []
            c.seek(0)
            for af in c.decode(audio=0):
                a_chunks.append(af.to_ndarray().astype(np.float32).reshape(-1))
            rms = float(np.sqrt(np.mean(np.concatenate(a_chunks) ** 2))) if a_chunks else 0.0
            a_info["audio"] = {
                "codec": ast_s.codec_context.name,
                "sample_rate": ast_s.rate,
                "channels": ast_s.channels,
                "dur_ms": a_dur_ms,
                "rms": rms,
            }
        return {
            "width": vs.width,
            "height": vs.height,
            "pix_fmt": vs.pix_fmt,
            "codec": cc.name,
            "frame_count": len(frames_rgb),
            "v_dur_ms": v_dur_ms,
            "vui": (cc.color_primaries, cc.color_trc, cc.colorspace, cc.color_range),
            "first_mean": float(frames_rgb[0].mean()) if frames_rgb else 0.0,
            "last_mean": float(frames_rgb[-1].mean()) if frames_rgb else 0.0,
            **a_info,
        }


# ---------------------------------------------------------------------------
# S1: Routing, nvenc alias, 9 presets, custom codecs, ~ path, invalid rejects
# ---------------------------------------------------------------------------
def test_export_av_mp4_routing_nvenc_alias_presets_and_custom_codecs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    frames = _make_frames(4, 32, 32)

    # 1) "nvenc" alias maps to "h264_nvenc"
    assert media._validate_video_codec("nvenc") == "h264_nvenc"
    assert media._validate_video_codec("h264_nvenc") == "h264_nvenc"

    # 2) All 9 presets accepted; invalid rejected
    for p in ("ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower", "veryslow"):
        assert media._validate_preset(p) == p
    for bad_p in ("placebo", "turbo", "", 123, None):
        with pytest.raises(ValueError, match="preset"):
            media.export_av_mp4(frames, output_path=tmp_path / "badp.mp4", preset=bad_p)  # type: ignore[arg-type]

    # 3) 4-tier routing + smart skip on OOM / session limit / >4096 / nvenc_vram_ok=False
    # 3a) Full T1 -> T2 -> T3 -> T4 waterfall
    trace_full: list[str] = []
    with (
        mock.patch.object(media, "_cuda_masked_by_env", return_value=False),
        mock.patch.object(media, "_plan_yuv_conversion", return_value=(True, 4, True)),
        mock.patch.object(media, "_probe_pyav_nvenc", return_value=True),
        mock.patch.object(media, "_iter_ffmpeg_executables", return_value=["/usr/bin/ffmpeg"]),
        mock.patch.object(media, "_probe_ffmpeg_nvenc", return_value=True),
        mock.patch.object(
            media,
            "_export_pyav_mp4",
            side_effect=lambda _s, _a, **kw: (
                trace_full.append(f"pyav:{kw['video_codec']}"),
                (_ for _ in ()).throw(
                    RuntimeError("generic pyav nvenc err")
                    if kw["video_codec"] == "h264_nvenc"
                    else RuntimeError("Unknown encoder 'libx264'")
                ),
            ),
        ),
        mock.patch.object(
            media,
            "_export_ffmpeg_mp4",
            side_effect=lambda _s, _a, **kw: (
                trace_full.append(f"ff:{kw['video_codec']}"),
                (_ for _ in ()).throw(RuntimeError("ffmpeg nvenc err"))
                if kw["video_codec"] == "h264_nvenc"
                else Path(kw["tmp_mp4"]).write_bytes(b"t4ok"),
            ),
        ),
    ):
        media.export_av_mp4(frames, output_path=tmp_path / "full_t1_t4.mp4")
    assert trace_full == ["pyav:h264_nvenc", "ff:h264_nvenc", "pyav:libx264", "ff:libx264"]

    # 3b) Explicit video_codec="nvenc": NV1 -> NV2 fallback; fail-closed with 0 software calls when unavailable
    trace_nv: list[str] = []
    with (
        mock.patch.object(media, "_cuda_masked_by_env", return_value=False),
        mock.patch.object(media, "_plan_yuv_conversion", return_value=(True, 4, True)),
        mock.patch.object(media, "_probe_pyav_nvenc", return_value=True),
        mock.patch.object(media, "_iter_ffmpeg_executables", return_value=["/usr/bin/ffmpeg"]),
        mock.patch.object(media, "_probe_ffmpeg_nvenc", return_value=True),
        mock.patch.object(
            media,
            "_export_pyav_mp4",
            side_effect=lambda _s, _a, **kw: (
                trace_nv.append(f"pyav:{kw['video_codec']}"),
                (_ for _ in ()).throw(RuntimeError("pyav nv1 err")),
            ),
        ),
        mock.patch.object(
            media,
            "_export_ffmpeg_mp4",
            side_effect=lambda _s, _a, **kw: (
                trace_nv.append(f"ff:{kw['video_codec']}"),
                Path(kw["tmp_mp4"]).write_bytes(b"nv2ok"),
            ),
        ),
    ):
        media.export_av_mp4(frames, output_path=tmp_path / "nv1_to_nv2.mp4", video_codec="nvenc")
    assert trace_nv == ["pyav:h264_nvenc", "ff:h264_nvenc"]

    trace_fc: list[str] = []
    with (
        mock.patch.object(media, "_probe_pyav_nvenc", return_value=False),
        mock.patch.object(media, "_iter_ffmpeg_executables", return_value=["/usr/bin/ffmpeg"]),
        mock.patch.object(media, "_probe_ffmpeg_nvenc", return_value=False),
        mock.patch.object(media, "_export_pyav_mp4", side_effect=lambda *_a, **kw: trace_fc.append(f"pyav:{kw['video_codec']}")),
        mock.patch.object(media, "_export_ffmpeg_mp4", side_effect=lambda *_a, **kw: trace_fc.append(f"ff:{kw['video_codec']}")),
    ):
        with pytest.raises(RuntimeError, match="h264_nvenc"):
            media.export_av_mp4(frames, output_path=tmp_path / "nv_failclosed.mp4", video_codec="nvenc")
    assert trace_fc == []

    # 3c) Smart skip to Tier 3 on session limit AND CUDA OOM
    for nv_err_msg in ("session limit exceeded", "CUDA out of memory"):
        trace: list[str] = []
        with (
            mock.patch.object(media, "_cuda_masked_by_env", return_value=False),
            mock.patch.object(media, "_plan_yuv_conversion", return_value=(True, 4, True)),
            mock.patch.object(media, "_probe_pyav_nvenc", return_value=True),
            mock.patch.object(media, "_iter_ffmpeg_executables", return_value=["/usr/bin/ffmpeg"]),
            mock.patch.object(media, "_probe_ffmpeg_nvenc", return_value=True),
            mock.patch.object(
                media,
                "_export_pyav_mp4",
                side_effect=lambda _s, _a, _m=nv_err_msg, _tr=trace, **kw: (
                    _tr.append(f"pyav:{kw['video_codec']}"),
                    (_ for _ in ()).throw(RuntimeError(_m))
                    if kw["video_codec"] == "h264_nvenc"
                    else Path(kw["tmp_mp4"]).write_bytes(b"mp4ok"),
                ),
            ),
            mock.patch.object(media, "_export_ffmpeg_mp4", side_effect=lambda *_a, _tr=trace, **kw: _tr.append(f"ff:{kw['video_codec']}")),
        ):
            media.export_av_mp4(frames, output_path=tmp_path / "smart_skip.mp4")
        assert trace == ["pyav:h264_nvenc", "pyav:libx264"], nv_err_msg

    # 3d) Smart skip directly to Tier 3 (0 NVENC attempts) on nvenc_vram_ok=False AND >4096 width
    for skip_tag, test_frames, nv_ok in (
        ("vram_low", frames, False),
        ("gt_4096", torch.zeros((1, 16, 4100, 3), dtype=torch.uint8), True),
    ):
        trace_skip: list[str] = []
        with (
            mock.patch.object(media, "_cuda_masked_by_env", return_value=False),
            mock.patch.object(media, "_plan_yuv_conversion", return_value=(False, 1, nv_ok)),
            mock.patch.object(media, "_probe_pyav_nvenc", return_value=True),
            mock.patch.object(media, "_iter_ffmpeg_executables", return_value=["/usr/bin/ffmpeg"]),
            mock.patch.object(media, "_probe_ffmpeg_nvenc", return_value=True),
            mock.patch.object(
                media,
                "_export_pyav_mp4",
                side_effect=lambda _s, _a, _tr=trace_skip, **kw: (
                    _tr.append(f"pyav:{kw['video_codec']}"),
                    Path(kw["tmp_mp4"]).write_bytes(b"t3ok"),
                ),
            ),
            mock.patch.object(media, "_export_ffmpeg_mp4", side_effect=lambda *_a, _tr=trace_skip, **kw: _tr.append(f"ff:{kw['video_codec']}")),
        ):
            media.export_av_mp4(test_frames, output_path=tmp_path / f"skip_{skip_tag}.mp4")
        assert trace_skip == ["pyav:libx264"], skip_tag

    # backend="pyav" isolates FFmpeg; backend="ffmpeg" isolates PyAV
    pyav_hits = [0]
    ff_hits = [0]
    with (
        mock.patch.object(media, "_probe_pyav_nvenc", return_value=False),
        mock.patch.object(media, "_probe_ffmpeg_nvenc", return_value=False),
        mock.patch.object(media, "_iter_ffmpeg_executables", return_value=["/usr/bin/ffmpeg"]),
        mock.patch.object(
            media, "_export_pyav_mp4", side_effect=lambda _s, _a, **kw: (pyav_hits.__setitem__(0, pyav_hits[0] + 1), Path(kw["tmp_mp4"]).write_bytes(b"p"))
        ),
        mock.patch.object(
            media, "_export_ffmpeg_mp4", side_effect=lambda _s, _a, **kw: (ff_hits.__setitem__(0, ff_hits[0] + 1), Path(kw["tmp_mp4"]).write_bytes(b"f"))
        ),
    ):
        media.export_av_mp4(frames, output_path=tmp_path / "b_pyav.mp4", backend="pyav")
        assert pyav_hits[0] == 1 and ff_hits[0] == 0
        media.export_av_mp4(frames, output_path=tmp_path / "b_ff.mp4", backend="ffmpeg")
        assert pyav_hits[0] == 1 and ff_hits[0] == 1

    # 4) Custom codec isolation: mpeg4 gets NO -crf/-preset/-cq/-x264-params; libx265 gets -preset/-crf (no -x264-params);
    #    libx264 gets BT.709 -x264-params; h264_nvenc gets NO -x264-params.
    cmd_mpeg4 = media._build_ffmpeg_command(
        "/bin/ffmpeg", width=32, height=32, fps=24.0, video_codec="mpeg4", crf=18, preset="fast",
        audio_bitrate=192000, sample_rate=48000, audio_channels=0, wav_path=None, gpu_index=None,
        input_pix_fmt="yuv420p", tmp_mp4=tmp_path / "m4.mp4",
    )
    assert "-crf" not in cmd_mpeg4 and "-preset" not in cmd_mpeg4 and "-cq" not in cmd_mpeg4
    assert "-x264-params" not in cmd_mpeg4
    cmd_x265 = media._build_ffmpeg_command(
        "/bin/ffmpeg", width=32, height=32, fps=24.0, video_codec="libx265", crf=22, preset="faster",
        audio_bitrate=192000, sample_rate=48000, audio_channels=0, wav_path=None, gpu_index=None,
        input_pix_fmt="yuv420p", tmp_mp4=tmp_path / "x265.mp4",
    )
    assert cmd_x265[cmd_x265.index("-crf") + 1] == "22" and cmd_x265[cmd_x265.index("-preset") + 1] == "faster"
    assert "-x264-params" not in cmd_x265
    cmd_x264 = media._build_ffmpeg_command(
        "/bin/ffmpeg", width=32, height=32, fps=24.0, video_codec="libx264", crf=18, preset="veryfast",
        audio_bitrate=192000, sample_rate=48000, audio_channels=0, wav_path=None, gpu_index=None,
        input_pix_fmt="yuv420p", tmp_mp4=tmp_path / "x264.mp4",
    )
    assert cmd_x264[cmd_x264.index("-x264-params") + 1] == (
        "colorprim=bt709:transfer=bt709:colormatrix=bt709:fullrange=off"
    )
    assert cmd_x264[cmd_x264.index("-colorspace") + 1] == "bt709"
    assert cmd_x264[cmd_x264.index("-color_primaries") + 1] == "bt709"
    assert cmd_x264[cmd_x264.index("-color_trc") + 1] == "bt709"
    assert cmd_x264[cmd_x264.index("-color_range") + 1] == "tv"
    cmd_nvenc = media._build_ffmpeg_command(
        "/bin/ffmpeg", width=32, height=32, fps=24.0, video_codec="h264_nvenc", crf=18, preset="fast",
        audio_bitrate=192000, sample_rate=48000, audio_channels=0, wav_path=None, gpu_index=0,
        input_pix_fmt="nv12", tmp_mp4=tmp_path / "nvenc.mp4",
    )
    assert "-x264-params" not in cmd_nvenc

    # Batch export_av_mp4(libx264, backend="ffmpeg") produces BT.709 VUI (1, 1, 1, 1)
    out_batch_ff = media.export_av_mp4(
        frames,
        output_path=tmp_path / "batch_x264_ff.mp4",
        video_codec="libx264",
        preset="veryfast",
        backend="ffmpeg",
    )
    info_batch_ff = _probe_mp4(out_batch_ff)
    assert info_batch_ff["vui"] == (1, 1, 1, 1), f"unexpected batch ffmpeg VUI: {info_batch_ff!r}"

    # Inline mutation: dropping -x264-params branch for libx264 fails the command assertion
    build_src = textwrap.dedent(inspect.getsource(media._build_ffmpeg_command))
    assert 'if video_codec == "libx264":' in build_src
    ns_build = dict(media._build_ffmpeg_command.__globals__)
    exec(
        compile(build_src.replace('if video_codec == "libx264":', "if False:", 1), "<mut:no_x264_params>", "exec"),
        ns_build,
    )
    mut_cmd_x264 = ns_build["_build_ffmpeg_command"](
        "/bin/ffmpeg", width=32, height=32, fps=24.0, video_codec="libx264", crf=18, preset="veryfast",
        audio_bitrate=192000, sample_rate=48000, audio_channels=0, wav_path=None, gpu_index=None,
        input_pix_fmt="yuv420p", tmp_mp4=tmp_path / "x264_mut.mp4",
    )
    with pytest.raises(AssertionError):
        assert "-x264-params" in mut_cmd_x264

    # Real PyAV mpeg4 custom codec succeeds cleanly with isolated options
    out_mp4 = media.export_av_mp4(frames, output_path=tmp_path / "custom_mpeg4.mp4", video_codec="mpeg4", backend="pyav")
    assert out_mp4.is_file() and out_mp4.stat().st_size > 0

    # 5) '~' home path expansion
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    out_tilde = media.export_av_mp4(frames, output_path="~/tilde_out.mp4", video_codec="libx264", backend="pyav")
    assert out_tilde == (fake_home / "tilde_out.mp4").resolve() and out_tilde.is_file()


# ---------------------------------------------------------------------------
# S2: Cold subprocess zero-NumPy multi-chunk 66x50 (yuv420p & nv12) + plane guards
# ---------------------------------------------------------------------------
def test_cold_subprocess_zero_numpy_multichunk_and_plane_guards(tmp_path: Path) -> None:
    # 1) AST check: L4 media.py has ZERO import ctypes
    src = (SDK_ROOT / "quantfunc" / "pipelines" / "media.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(a.name != "ctypes" for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.module != "ctypes"

    # 2) Cold subprocess with sys.modules["numpy"] = None BEFORE import torch / quantfunc
    out_yuv = tmp_path / "cold_66x50.mp4"
    script = textwrap.dedent(
        f"""
        import sys
        sys.modules["numpy"] = None
        sys.path.insert(0, {str(SDK_ROOT)!r})
        import av, torch
        from pathlib import Path
        from quantfunc.pipelines import media

        orig_view = media.tensor_cpu_bytes_view
        view_calls = [0]
        def spy_view(t):
            view_calls[0] += 1
            return orig_view(t)
        media.tensor_cpu_bytes_view = spy_view
        media._FRAME_CHUNK_SIZE = 8

        frames = torch.linspace(0.0, 1.0, 20 * 50 * 66 * 3, dtype=torch.float32).reshape(20, 50, 66, 3)
        audio = torch.sin(torch.arange(20 * 1000, dtype=torch.float32) * 0.05).unsqueeze(0).repeat(2, 1)
        out = media.export_av_mp4(
            frames,
            audio=(audio, 24000),
            output_path={str(out_yuv)!r},
            fps=24.0,
            video_codec="libx264",
            preset="veryfast",
            backend="pyav",
        )
        assert out.is_file() and out.stat().st_size > 0
        assert view_calls[0] > 0, "tensor_cpu_bytes_view must be invoked"

        # Also exercise nv12 plane updates for 66x50 (H%4==2) without NumPy!
        vf_nv12 = av.VideoFrame(66, 50, "nv12")
        flat_nv12 = media._tensor_chunk_to_bt709_yuv(frames[:1], pix_fmt="nv12", is_neg1_pos1=False, target_device="cpu")[0]
        sc = {{}}
        media._update_video_plane(vf_nv12.planes[0], flat_nv12[:66 * 50].view(50, 66), sc)
        media._update_video_plane(vf_nv12.planes[1], flat_nv12[66 * 50:].view(25, 66), sc)
        assert bytes(vf_nv12.planes[0])[:66] == bytes(flat_nv12[:66].tolist())
        assert bytes(vf_nv12.planes[1])[:66] == bytes(flat_nv12[66 * 50 : 66 * 50 + 66].tolist())
        print("COLD_ZERO_NUMPY_OK", view_calls[0])
        """
    )
    res = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        timeout=60,
        check=False,
    )
    assert res.returncode == 0, f"Cold zero-NumPy subprocess failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "COLD_ZERO_NUMPY_OK" in res.stdout
    info = _probe_mp4(out_yuv)
    assert (info["width"], info["height"]) == (66, 50)
    assert info["frame_count"] == 20
    assert info["vui"] == (1, 1, 1, 1)

    # 3) _update_video_plane guards: line_size < w_p rejected, non-contiguous slice works, torch.zeros zero-pads tail
    with pytest.raises(ValueError, match="line_size"):
        media._update_video_plane(
            SimpleNamespace(line_size=12, buffer_size=48, update=lambda _b: None),
            torch.zeros((4, 16), dtype=torch.uint8),
        )
    got_buf: list[bytes] = []
    non_contig = torch.arange(4 * 20, dtype=torch.uint8).reshape(4, 20)[:, ::2]
    assert not non_contig.is_contiguous()
    media._update_video_plane(
        SimpleNamespace(line_size=16, buffer_size=64, update=lambda b: got_buf.append(bytes(b))),
        non_contig,
        {},
    )
    arr = np.frombuffer(got_buf[0], dtype=np.uint8).reshape(4, 16)
    assert np.array_equal(arr[:, :10], non_contig.contiguous().numpy())
    assert int(arr[:, 10:].max()) == 0


# ---------------------------------------------------------------------------
# S3: Lazy _FrameSource (5D x3, ndarray seq, RGBA PIL vs 4-ch tensor, CUDA 0-.cpu, tail NaN/min, deleted legacy)
# ---------------------------------------------------------------------------
def test_lazy_frame_source_layouts_tail_nan_global_min_and_deleted_legacy(tmp_path: Path) -> None:
    assert not hasattr(media, "_normalize_video_frames")

    # 3 5D axis orders produce identical frames
    base = _make_frames(4, 16, 16, dtype=torch.float32)  # [T, H, W, 3]
    s_thwc = media._prepare_video_frame_source(base.unsqueeze(0))
    s_tchw = media._prepare_video_frame_source(base.permute(0, 3, 1, 2).unsqueeze(0))
    s_cthw = media._prepare_video_frame_source(base.permute(3, 0, 1, 2).unsqueeze(0))
    assert torch.equal(s_thwc.get_chunk(0, 4), base)
    assert torch.equal(s_tchw.get_chunk(0, 4), base)
    assert torch.equal(s_cthw.get_chunk(0, 4), base)

    # Sequence of homogeneous same-size ndarrays positively accepted
    np_seq = [(base[i].numpy() * 255.0).round().astype(np.uint8) for i in range(4)]
    s_np = media._prepare_video_frame_source(np_seq)
    assert (s_np.num_frames, s_np.height, s_np.width) == (4, 16, 16)
    assert s_np.get_chunk(0, 4).dtype == torch.uint8

    # RGBA PIL accepted -> RGB; 4-ch tensor rejected
    rgba_pils = [Image.new("RGBA", (32, 32), color=(40, 80, 120, 255)) for _ in range(3)]
    s_pil = media._prepare_video_frame_source(rgba_pils)
    assert s_pil.get_chunk(0, 3).shape == (3, 32, 32, 3)
    with pytest.raises(ValueError, match="3 RGB"):
        media._prepare_video_frame_source(torch.zeros((3, 32, 32, 4)))

    # Mixed sizes, mixed dtypes (e.g. [uint8, float32_nan] bypassing isfinite), mixed devices & int32 rejected
    with pytest.raises(ValueError, match="identical dimensions"):
        media._prepare_video_frame_source([np.zeros((16, 16, 3), dtype=np.uint8), np.zeros((16, 32, 3), dtype=np.uint8)])
    with pytest.raises(ValueError, match="identical dtype"):
        media._prepare_video_frame_source([
            torch.zeros((16, 16, 3), dtype=torch.uint8),
            torch.full((16, 16, 3), float("nan"), dtype=torch.float32),
        ])
    with pytest.raises(ValueError, match="dtype"):
        media._prepare_video_frame_source(torch.zeros((2, 16, 16, 3), dtype=torch.int32))

    # Tail-chunk-only NaN and Inf rejected (across > _FRAME_CHUNK_SIZE=16 frames!)
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        t_tail = torch.zeros((20, 16, 16, 3), dtype=torch.float32)
        t_tail[19, 0, 0, 0] = bad_val
        with pytest.raises(ValueError, match="NaN or Inf"):
            media._prepare_video_frame_source(t_tail)

    # Chunk 0 all zeros + tail chunk -0.8 -> global is_neg1_pos1 == True -> frame 0 encodes as mid-gray ~128!
    t_neg = torch.zeros((20, 32, 32, 3), dtype=torch.float32)
    t_neg[19, 0, 0, 0] = -0.8
    src_neg = media._prepare_video_frame_source(t_neg)
    assert src_neg.is_neg1_pos1 is True
    out_neg = media.export_av_mp4(t_neg, output_path=tmp_path / "global_neg1.mp4", video_codec="libx264", backend="pyav")
    info_neg = _probe_mp4(out_neg)
    assert 110.0 <= info_neg["first_mean"] <= 145.0

    # CUDA tensor preserved on GPU: 0 calls to .cpu() during _prepare_video_frame_source & get_chunk!
    cpu_calls = [0]

    class _MockCudaTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, data: torch.Tensor):
            return torch.Tensor._make_subclass(cls, data, require_grad=False)

        @property
        def device(self):  # type: ignore[override]
            return torch.device("cuda", 1)

        def cpu(self, *a, **kw):  # type: ignore[override]
            cpu_calls[0] += 1
            raise AssertionError("CUDA tensor must NOT call .cpu() during lazy source prep")

    cuda_like = _MockCudaTensor(torch.zeros((4, 16, 16, 3), dtype=torch.float32))
    src_cu = media._prepare_video_frame_source(cuda_like)
    assert src_cu.device == torch.device("cuda", 1)
    assert cpu_calls[0] == 0

    # Mixed device sequence ([cpu, cuda]) rejected cleanly
    with pytest.raises(ValueError, match="same device"):
        media._prepare_video_frame_source([
            torch.zeros((16, 16, 3), dtype=torch.float32),
            _MockCudaTensor(torch.zeros((16, 16, 3), dtype=torch.float32)),
        ])


# ---------------------------------------------------------------------------
# S4: SDK audio dtypes, non-standard rates, <8000 Hz reject, short-tail & sync
# ---------------------------------------------------------------------------
def test_sdk_audio_dtypes_nonstandard_rates_low_sr_reject_and_sync(tmp_path: Path) -> None:
    frames = _make_frames(24, 32, 32)  # 1.0 s @ 24fps

    # < 8000 Hz rejected fail-closed
    for low_sr in (8, 24, 7999, 0, -1):
        with pytest.raises(ValueError):
            media.export_av_mp4(frames, audio=(_make_tone(16000, 0.2), low_sr), output_path=tmp_path / "low.mp4")
        with pytest.raises(ValueError):
            media.export_av_mp4(frames, audio=_make_tone(16000, 0.2), audio_sample_rate=low_sr, output_path=tmp_path / "low2.mp4")

    # Dtypes: fp16, bf16, int16, ndarray on both backends
    base_tone = _make_tone(48000, 1.0, channels=2)
    for tag, wav_in in (
        ("fp16", base_tone.to(torch.float16)),
        ("bf16", base_tone.to(torch.bfloat16)),
        ("int16", (base_tone * 32767.0).round().to(torch.int16)),
        ("ndarray", base_tone.numpy()),
    ):
        for bk in ("pyav", "ffmpeg"):
            out = media.export_av_mp4(
                frames, audio=(wav_in, 48000), output_path=tmp_path / f"dt_{tag}_{bk}.mp4",
                fps=24.0, video_codec="libx264", preset="veryfast", backend=bk,  # type: ignore[arg-type]
            )
            info = _probe_mp4(out)
            assert info["audio"]["rms"] > 0.05, (tag, bk)
            assert info["audio"]["sample_rate"] == 48000

    # Non-standard sample rates: 12345 -> 12000, 50000 -> 48000, 192000 -> 96000 + sync tolerance
    for in_sr, exp_sr in ((12345, 12000), (50000, 48000), (192000, 96000)):
        wav = _make_tone(in_sr, 1.0, channels=2)
        for bk in ("pyav", "ffmpeg"):
            out = media.export_av_mp4(
                frames, audio=(wav, in_sr), output_path=tmp_path / f"sr_{in_sr}_{bk}.mp4",
                fps=24.0, video_codec="libx264", preset="veryfast", backend=bk,  # type: ignore[arg-type]
            )
            info = _probe_mp4(out)
            assert info["audio"]["sample_rate"] == exp_sr, (in_sr, bk)
            assert info["audio"]["rms"] > 0.05, (in_sr, bk)
            tol_ms = max(50.0, math.ceil(1.5 * 1024.0 / float(exp_sr) * 1000.0))
            assert abs(info["v_dur_ms"] - info["audio"]["dur_ms"]) <= tol_ms, (in_sr, bk, info)


# ---------------------------------------------------------------------------
# S5: SDK safe _iter_ffmpeg_executables, WAV closed before Popen, pipe timeout
# ---------------------------------------------------------------------------
def test_sdk_ffmpeg_discovery_wav_closed_before_popen_and_timeout(tmp_path: Path) -> None:
    # 1) System PATH takes priority over imageio_ffmpeg; rejects empty & relative entries; dedups symlinks
    d_sys = tmp_path / "sys_bin"
    d_sym = tmp_path / "sym_bin"
    d_sys.mkdir(); d_sym.mkdir()
    sys_ff = d_sys / "ffmpeg"
    sys_ff.write_text("#!/bin/sh\n")
    sys_ff.chmod(0o755)
    (d_sym / "ffmpeg").symlink_to(sys_ff)
    bundled = tmp_path / "bundled_ff"
    bundled.write_text("#!/bin/sh\n")
    bundled.chmod(0o755)
    with (
        mock.patch.dict(os.environ, {"PATH": f"{os.pathsep}rel_dir{os.pathsep}{d_sys}{os.pathsep}{d_sym}"}),
        mock.patch.dict(sys.modules, {"imageio_ffmpeg": SimpleNamespace(get_ffmpeg_exe=lambda: str(bundled))}),
        mock.patch.object(media, "_POSIX_FALLBACK_FFMPEG_PATHS", ()),
    ):
        assert media._iter_ffmpeg_executables() == [str(sys_ff), str(bundled)]

    # 2) Record exact WAV close() timestamp strictly before subprocess.Popen entry!
    ts_log: dict[str, float] = {}
    orig_wave_close = wave.Wave_write.close
    orig_popen = subprocess.Popen

    def _spy_wave_close(self):
        ret = orig_wave_close(self)
        ts_log["wav_closed"] = time.perf_counter_ns()
        return ret

    def _spy_popen(*a, **kw):
        ts_log["popen_enter"] = time.perf_counter_ns()
        return orig_popen(*a, **kw)

    with (
        mock.patch.object(wave.Wave_write, "close", _spy_wave_close),
        mock.patch.object(media.subprocess, "Popen", side_effect=_spy_popen),
    ):
        media.export_av_mp4(
            _make_frames(4, 32, 32),
            audio=(_make_tone(32000, 0.2, channels=2), 32000),
            output_path=tmp_path / "wav_order.mp4",
            video_codec="libx264",
            preset="veryfast",
            backend="ffmpeg",
        )
    assert "wav_closed" in ts_log and "popen_enter" in ts_log
    assert ts_log["wav_closed"] < ts_log["popen_enter"]

    # 3) Full-pipe hang timeout reaps child in <3s, leaves 0 temp files & 0 lingering threads
    hang_dir = tmp_path / "sdk_hang"
    hang_dir.mkdir()
    big_frames = _make_frames(36, 256, 256)
    t0 = time.monotonic()
    with (
        mock.patch.object(media, "_iter_ffmpeg_executables", return_value=[sys.executable]),
        mock.patch.object(media, "_ENCODE_MIN_TIMEOUT_SEC", 0.25),
        mock.patch.object(media, "_ENCODE_TIMEOUT_PER_FRAME_SEC", 0.005),
        mock.patch.object(
            media, "_build_ffmpeg_command", return_value=[sys.executable, "-c", "import time; time.sleep(30)"]
        ),
    ):
        with pytest.raises(RuntimeError, match="timed out"):
            media.export_av_mp4(
                big_frames, output_path=hang_dir / "hang.mp4", video_codec="libx264", backend="ffmpeg"
            )
    assert (time.monotonic() - t0) < 6.0
    assert list(hang_dir.iterdir()) == []
    assert not any(t.name.startswith("qf-sdk-ffmpeg") and t.is_alive() for t in threading.enumerate())


# ---------------------------------------------------------------------------
# S6: Dual budget, 4K <=150 MiB, OOM fallback, cache cleaner scope
# ---------------------------------------------------------------------------
def test_sdk_dual_budget_4k_cap_oom_and_cache_cleaner_scope() -> None:
    fake_cuda = SimpleNamespace(
        is_available=lambda: True,
        mem_get_info=lambda _i=0: (8 * (1 << 30), 12 * (1 << 30)),
    )
    with (
        mock.patch.object(media, "_cuda_masked_by_env", return_value=False),
        mock.patch.object(media, "_get_effective_host_ram_bytes", return_value=128 * 1024 * 1024),
        mock.patch.object(torch, "cuda", fake_cuda),
    ):
        use_gpu, chunk, nv_ok = media._plan_yuv_conversion(enc_w=3840, enc_h=2160, num_frames=8, gpu_index=0)
    assert use_gpu is False and chunk == 1 and nv_ok is True

    # 4K strip peak <= 150 MiB and bit-exact vs full-frame BT.709
    f4k = torch.zeros((1, 2160, 3840, 3), dtype=torch.uint8)
    f4k[0, ::19, ::23, 0] = 210
    f4k[0, 1::17, 2::29, 2] = 120
    full = media._tensor_chunk_to_bt709_yuv(f4k, pix_fmt="yuv420p", is_neg1_pos1=False, target_device="cpu")
    tracemalloc.start()
    try:
        slot = torch.empty_like(full)
        media._convert_chunk_to_yuv_cpu_into(f4k, slot, pix_fmt="yuv420p", is_neg1_pos1=False)
        _cur, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak <= 150 * 1024 * 1024
    assert torch.equal(slot, full)

    # Real _export_ffmpeg_mp4 4K CPU fallback writes per-frame (<=12 MiB/write) & analytical peak <=150 MiB
    f4k_5 = torch.zeros((5, 2160, 3840, 3), dtype=torch.uint8)
    src_4k = media._prepare_video_frame_source(f4k_5)
    frame_yuv_b = (3840 * 2160 * 3) // 2
    sdk_write_sizes: list[int] = []

    class _CountingStdin:
        def write(self, data):
            sdk_write_sizes.append(len(data))
            return len(data)

        def close(self):
            return None

    def _fake_popen_sdk_4k(_cmd, **_kw):
        return SimpleNamespace(
            stdin=_CountingStdin(),
            stderr=SimpleNamespace(read=lambda _n=4096: b"", close=lambda: None),
            poll=lambda: 0,
            kill=lambda: None,
            wait=lambda timeout=None: 0,
        )

    with mock.patch.object(media.subprocess, "Popen", side_effect=_fake_popen_sdk_4k):
        media._export_ffmpeg_mp4(
            src_4k,
            None,
            ffmpeg_exe="/fake/ffmpeg",
            tmp_mp4=Path("/tmp/unused_sdk_4k.mp4"),
            fps=24.0,
            sample_rate=48000,
            video_codec="libx264",
            crf=18,
            preset="veryfast",
            audio_bitrate=192000,
            gpu_index=None,
            use_gpu=False,
            chunk_frames=4,
        )
    assert sdk_write_sizes == [frame_yuv_b] * 5
    assert max(sdk_write_sizes) <= 12 * 1024 * 1024
    assert 2 * 4 * frame_yuv_b + media._CPU_YUV_STRIP_WORK_BUDGET_BYTES + max(sdk_write_sizes) <= 150 * 1024 * 1024

    # Mid-stream CUDA OOM fallback in _run_async_yuv_pipeline keeps bit-exact YUV bytes
    frames = _make_frames(20, 16, 16)
    src = media._prepare_video_frame_source(frames)
    expected = media._tensor_chunk_to_bt709_yuv(frames, pix_fmt="yuv420p", is_neg1_pos1=False, target_device="cpu")
    orig_yuv = media._tensor_chunk_to_bt709_yuv
    call_n = [0]
    got_chunks: list[torch.Tensor] = []

    def _oom_chunk1(c, **kw):
        idx = call_n[0]
        call_n[0] += 1
        if idx == 1:
            raise RuntimeError("CUDA out of memory")
        return orig_yuv(c, pix_fmt=kw["pix_fmt"], is_neg1_pos1=kw["is_neg1_pos1"], target_device="cpu")

    with (
        mock.patch.object(torch.cuda, "is_available", return_value=False),
        mock.patch.object(media, "_tensor_chunk_to_bt709_yuv", side_effect=_oom_chunk1),
    ):
        media._run_async_yuv_pipeline(
            src,
            lambda s, _c: got_chunks.append(s.clone()),
            pix_fmt="yuv420p",
            use_gpu=True,
            chunk_frames=8,
            gpu_index=0,
        )
    assert torch.equal(torch.cat(got_chunks, dim=0), expected)

    # Cache cleaner scope: offload_to_ram & single-GPU release_all(device_id=0) preserve cache; global release_all clears!
    media._clear_nvenc_probe_cache()
    media._NVENC_PROBE_CACHE[("pyav:h264_nvenc", 0, 0, 0)] = (True, None)
    mem._run_global_vram_cache_cleaners(mode="offload_to_ram", device_id=None)
    assert len(media._NVENC_PROBE_CACHE) == 1
    mem._run_global_vram_cache_cleaners(mode="release_all", device_id=0)
    assert len(media._NVENC_PROBE_CACHE) == 1
    mem._run_global_vram_cache_cleaners(mode="release_all", device_id=None)
    assert len(media._NVENC_PROBE_CACHE) == 0


# ---------------------------------------------------------------------------
# S7: StreamingVideoWriter positive (dual backend, open precheck, cuda:1 bind, live stream, range latch, timeout)
# ---------------------------------------------------------------------------
def test_streaming_video_writer_open_check_gpu_bind_streaming_and_latch(tmp_path: Path) -> None:
    assert quantfunc.StreamingVideoWriter is media.StreamingVideoWriter
    assert quantfunc.pipelines.StreamingVideoWriter is media.StreamingVideoWriter

    # 1) PyAV & FFmpeg streaming roundtrip + real streaming consumption BEFORE close()
    audio = _make_tone(48000, 0.5, channels=2)
    for bk in ("pyav", "ffmpeg"):
        out_p = tmp_path / f"stream_{bk}.mp4"
        with media.StreamingVideoWriter(
            out_p, width=64, height=48, fps=24.0, audio=(audio, 48000),
            video_codec="libx264", preset="veryfast", backend=bk,  # type: ignore[arg-type]
        ) as w:
            w.write_frames(_make_frames(6, 48, 64))
            assert w.frames_written == 6
            assert not out_p.exists(), "must not publish before close()"
            assert w._state["tmp_mp4"] is not None
            w.write_frames(_make_frames(6, 48, 64))
            assert w.frames_written == 12
        info = _probe_mp4(out_p)
        assert (info["width"], info["height"]) == (64, 48)
        assert info["frame_count"] == 12
        assert info["vui"] == (1, 1, 1, 1), f"unexpected VUI for backend={bk!r}: {info!r}"
        assert info["audio"]["rms"] > 0.05

    # 2) open() explicitly invokes codec_context.open() -> NVENC open failure falls back to libx264 BEFORE chunk 0!
    open_calls: list[str] = []
    orig_cfg = media._configure_pyav_video_stream

    def _fail_nvenc_open(container, **kw):
        open_calls.append(kw["video_codec"])
        if kw["video_codec"] == "h264_nvenc":
            raise RuntimeError("h264_nvenc width exceeds 4096")
        return orig_cfg(container, **kw)

    with (
        mock.patch.object(media, "_cuda_masked_by_env", return_value=False),
        mock.patch.object(media, "_plan_yuv_conversion", return_value=(False, 8, True)),
        mock.patch.object(media, "_probe_pyav_nvenc", return_value=True),
        mock.patch.object(media, "_configure_pyav_video_stream", side_effect=_fail_nvenc_open),
    ):
        w_fb = media.StreamingVideoWriter(tmp_path / "open_fb.mp4", width=64, height=64, video_codec="auto", backend="pyav")
        w_fb.open()
        assert open_calls == ["h264_nvenc", "libx264"]
        assert w_fb.codec_used == "libx264"
        w_fb.write_frames(_make_frames(4, 64, 64))
        w_fb.close()

    # 3) Deferred CUDA device binding on first write_frames() when device=None (cuda:1 -> gpu_index=1)
    class _Cuda1Tensor(torch.Tensor):
        @staticmethod
        def __new__(cls, data: torch.Tensor):
            return torch.Tensor._make_subclass(cls, data, require_grad=False)

        @property
        def device(self):  # type: ignore[override]
            return torch.device("cuda", 1)

    w_gpu = media.StreamingVideoWriter(tmp_path / "cuda1_bind.mp4", width=32, height=32, video_codec="libx264", backend="pyav")
    assert w_gpu.gpu_index is None
    w_gpu.write_frames(_Cuda1Tensor(torch.zeros((2, 32, 32, 3), dtype=torch.float32)))
    assert w_gpu.gpu_index == 1
    w_gpu.close()

    # 4) input_range="auto" first-chunk latch: chunk 1 has -0.8 -> chunk 2 all zeros encodes mid-gray 110..145!
    out_latch = tmp_path / "latch.mp4"
    chunk1 = torch.zeros((4, 32, 32, 3), dtype=torch.float32)
    chunk1[0, 0, 0, 0] = -0.8
    chunk2 = torch.zeros((4, 32, 32, 3), dtype=torch.float32)
    with media.StreamingVideoWriter(out_latch, width=32, height=32, video_codec="libx264", backend="pyav", input_range="auto") as wl:
        wl.write_frames(chunk1)
        wl.write_frames(chunk2)
    info_l = _probe_mp4(out_latch)
    assert 110.0 <= info_l["last_mean"] <= 145.0

    # 5) Per-write timeout enforced on slow encode
    def _slow_enc(*_a, **_kw):
        time.sleep(0.08)

    with mock.patch.object(media, "_encode_pyav_yuv_frame", side_effect=_slow_enc):
        w_to = media.StreamingVideoWriter(
            tmp_path / "wto.mp4", width=32, height=32, video_codec="libx264", backend="pyav", write_timeout_sec=0.05
        )
        with pytest.raises(RuntimeError, match="timed out"):
            w_to.write_frames(_make_frames(4, 32, 32))
    assert not (tmp_path / "wto.mp4").exists()


# ---------------------------------------------------------------------------
# S8: StreamingVideoWriter negative (user exc after chunk 1, midstream rollback, GC finalize)
# ---------------------------------------------------------------------------
def test_streaming_video_writer_negative_user_exc_midstream_abort_and_gc(tmp_path: Path) -> None:
    # 1) Constructor validation rejects odd / bool / invalid dims & input_range
    for kw in (
        {"width": 33, "height": 32},
        {"width": 32, "height": 33},
        {"width": True, "height": 32},
        {"width": 0, "height": 32},
        {"width": 32, "height": 32, "input_range": "weird"},
        {"width": 32, "height": 32, "write_timeout_sec": 0.0},
        {"width": 32, "height": 32, "write_timeout_sec": True},
    ):
        with pytest.raises(ValueError):
            media.StreamingVideoWriter(tmp_path / "bad.mp4", **kw)  # type: ignore[arg-type]

    # 2) 0-frame close() raises ValueError and leaves 0 files
    d0 = tmp_path / "zero_f"
    d0.mkdir()
    w0 = media.StreamingVideoWriter(d0 / "z.mp4", width=32, height=32, video_codec="libx264", backend="pyav")
    with pytest.raises(ValueError, match="0 frames"):
        w0.close()
    assert list(d0.iterdir()) == []

    # 3) Dimension drift / channel drift / chunk-2 NaN roll back atomically
    for tag, bad_chunk2 in (
        ("dim_drift", _make_frames(2, 48, 32)),
        ("ch_drift", torch.zeros((2, 32, 32, 4))),
        ("nan_c2", torch.full((2, 32, 32, 3), float("nan"))),
    ):
        d_err = tmp_path / f"err_{tag}"
        d_err.mkdir()
        w_e = media.StreamingVideoWriter(d_err / "out.mp4", width=32, height=32, video_codec="libx264", backend="pyav")
        w_e.write_frames(_make_frames(2, 32, 32))
        with pytest.raises(ValueError):
            w_e.write_frames(bad_chunk2)
        assert list(d_err.iterdir()) == [], tag

    # 4) User raises sentinel exception INSIDE `with` AFTER chunk 1 succeeds -> __exit__ calls abort()!
    class _SentinelUserError(RuntimeError):
        pass

    d_usr = tmp_path / "user_exc"
    d_usr.mkdir()
    target_usr = d_usr / "aborted.mp4"
    for bk in ("pyav", "ffmpeg"):
        with pytest.raises(_SentinelUserError, match="user boom"):
            with media.StreamingVideoWriter(
                target_usr,
                width=32,
                height=32,
                audio=(_make_tone(32000, 0.2), 32000),
                video_codec="libx264",
                preset="veryfast",
                backend=bk,  # type: ignore[arg-type]
            ) as w_u:
                w_u.write_frames(_make_frames(4, 32, 32))
                raise _SentinelUserError("user boom")
        assert not target_usr.exists(), bk
        assert list(d_usr.iterdir()) == [], f"temp files leaked on {bk}: {list(d_usr.iterdir())}"
        assert not any(t.name.startswith("qf-sdk-stream-ffmpeg") and t.is_alive() for t in threading.enumerate())

    # 5) Idempotent repeated abort() + writes/close after abort() rejected
    w_ab = media.StreamingVideoWriter(tmp_path / "ab.mp4", width=32, height=32, video_codec="libx264", backend="pyav")
    w_ab.write_frames(_make_frames(2, 32, 32))
    w_ab.abort()
    w_ab.abort()  # idempotent
    with pytest.raises(RuntimeError, match="aborted"):
        w_ab.write_frames(_make_frames(2, 32, 32))
    with pytest.raises(RuntimeError, match="aborted"):
        w_ab.close()

    # 6) Non-blocking weakref.finalize cleans unpublished temp files & orphan subprocess on GC
    d_gc = tmp_path / "gc_clean"
    d_gc.mkdir()
    w_gc = media.StreamingVideoWriter(
        d_gc / "gc.mp4", width=32, height=32, video_codec="libx264", preset="ultrafast", backend="pyav"
    )
    w_gc.write_frames(_make_frames(50, 32, 32))
    assert any(p.name.startswith(".tmp-") for p in d_gc.iterdir())
    del w_gc
    gc.collect()
    assert list(d_gc.iterdir()) == []

    d_gc_ff = tmp_path / "gc_clean_ff"
    d_gc_ff.mkdir()
    w_gc_ff = media.StreamingVideoWriter(
        d_gc_ff / "gc_ff.mp4",
        width=32,
        height=32,
        audio=(_make_tone(32000, 0.2), 32000),
        video_codec="libx264",
        preset="veryfast",
        backend="ffmpeg",
    )
    w_gc_ff.write_frames(_make_frames(4, 32, 32))
    proc_ref = w_gc_ff._state["proc"]
    assert any(p.name.startswith(".tmp-") for p in d_gc_ff.iterdir())
    del w_gc_ff
    gc.collect()
    if proc_ref is not None:
        proc_ref.wait(timeout=2.0)
    assert list(d_gc_ff.iterdir()) == []

    # 7) _open_ffmpeg_tier Popen OSError cleans up temp WAV & leaves 0 residue in target dir
    d_popen_err = tmp_path / "popen_err"
    d_popen_err.mkdir()
    w_pe = media.StreamingVideoWriter(
        d_popen_err / "fail.mp4",
        width=32,
        height=32,
        audio=(_make_tone(32000, 0.2), 32000),
        video_codec="libx264",
        preset="veryfast",
        backend="ffmpeg",
    )
    with (
        mock.patch.object(media, "_iter_ffmpeg_executables", return_value=["/fake/ffmpeg"]),
        mock.patch.object(media.subprocess, "Popen", side_effect=OSError("spawn failed")),
    ):
        with pytest.raises(OSError, match="spawn failed"):
            w_pe.open()
    assert list(d_popen_err.iterdir()) == [], f"temp WAV or MP4 leaked on Popen OSError: {list(d_popen_err.iterdir())}"


# ---------------------------------------------------------------------------
# S9: SDK _read_host_ram_readonly() & get_vram_telemetry() #97 recomputed backfill
# ---------------------------------------------------------------------------
def test_host_ram_win32_cgroup_v2_and_capi97_recomputed_backfill(tmp_path: Path) -> None:
    gib = 1 << 30
    mib = 1 << 20

    # 1) Win32 GlobalMemoryStatusEx: commit=0, commit<avail, commit==avail, commit>avail, ret=0, missing windll, exception
    for avail_b, commit_b, exp_eff in (
        (8 * gib, 0, 0),
        (8 * gib, 4 * gib, 4 * gib),
        (8 * gib, 8 * gib, 8 * gib),
        (8 * gib, 12 * gib, 8 * gib),
    ):
        def _fake_gmse(ptr, _a=avail_b, _c=commit_b):
            st = ptr._obj
            st.ullTotalPhys = 32 * gib
            st.ullAvailPhys = _a
            st.ullAvailPageFile = _c
            return 1

        fake_windll = SimpleNamespace(kernel32=SimpleNamespace(GlobalMemoryStatusEx=_fake_gmse))
        with (
            mock.patch.object(mem.sys, "platform", "win32"),
            mock.patch.object(mem.ctypes, "windll", fake_windll, create=True),
        ):
            hr = mem._read_host_ram_readonly()
        assert hr == {
            "total_bytes": 32 * gib,
            "available_bytes": avail_b,
            "commit_available_bytes": commit_b,
            "has_commit_cap": True,
            "effective_available_bytes": exp_eff,
            "cgroup_capped": False,
        }

    # Win32 failures: return 0, missing windll, exception
    for fake_wd in (
        SimpleNamespace(kernel32=SimpleNamespace(GlobalMemoryStatusEx=lambda _p: 0)),
        None,
        SimpleNamespace(kernel32=SimpleNamespace(GlobalMemoryStatusEx=lambda _p: (_ for _ in ()).throw(OSError("boom")))),
    ):
        with (
            mock.patch.object(mem.sys, "platform", "win32"),
            mock.patch.object(mem.ctypes, "windll", fake_wd, create=True),
        ):
            hr_fail = mem._read_host_ram_readonly()
        assert hr_fail == {
            "total_bytes": None,
            "available_bytes": None,
            "commit_available_bytes": None,
            "has_commit_cap": False,
            "effective_available_bytes": None,
            "cgroup_capped": False,
        }

    # 2) Linux nested cgroup v2 + non-root mountinfo mount + commonpath traversal guard
    cg_root = tmp_path / "cg2_mount"
    parent_d = cg_root / "slice.parent"
    leaf_d = parent_d / "job.leaf"
    leaf_d.mkdir(parents=True)
    (cg_root / "memory.max").write_text("max\n", encoding="ascii")
    (cg_root / "memory.current").write_text("0\n", encoding="ascii")
    (parent_d / "memory.max").write_text(str(3 * gib), encoding="ascii")
    (parent_d / "memory.current").write_text(str(1 * gib), encoding="ascii")  # 2 GiB left
    (leaf_d / "memory.max").write_text(str(6 * gib), encoding="ascii")
    (leaf_d / "memory.current").write_text(str(1 * gib), encoding="ascii")  # 5 GiB left

    proc_cg = tmp_path / "self_cgroup"
    proc_cg.write_text("0::/slice.parent/job.leaf\n", encoding="utf-8")
    proc_mi = tmp_path / "self_mountinfo"
    proc_mi.write_text(f"44 21 0:30 / {cg_root} rw,nosuid - cgroup2 cgroup2 rw\n", encoding="utf-8")
    capped, cg_avail = mem._read_cgroup_v2_ram_cap_readonly(
        proc_cgroup_path=str(proc_cg),
        proc_mountinfo_path=str(proc_mi),
    )
    assert capped is True and cg_avail == 2 * gib

    proc_cg_esc = tmp_path / "self_cgroup_esc"
    proc_cg_esc.write_text("0::/../../etc\n", encoding="utf-8")
    assert mem._resolve_cgroup_v2_dir_readonly(
        proc_cgroup_path=str(proc_cg_esc), proc_mountinfo_path=str(proc_mi)
    ) is None

    # 2b) Linux /proc/meminfo missing MemAvailable (with & without cgroup cap) and missing /proc/meminfo
    meminfo_no_avail = tmp_path / "meminfo_no_avail"
    meminfo_no_avail.write_text("MemTotal:       16777216 kB\nMemFree:         2097152 kB\n", encoding="ascii")
    orig_builtin_open = open

    def _open_no_avail(path, *a, **kw):
        if path == "/proc/meminfo":
            return orig_builtin_open(meminfo_no_avail, *a, **kw)
        return orig_builtin_open(path, *a, **kw)

    def _open_missing_meminfo(path, *a, **kw):
        if path == "/proc/meminfo":
            raise OSError("missing /proc/meminfo")
        return orig_builtin_open(path, *a, **kw)

    with (
        mock.patch.object(mem.sys, "platform", "linux"),
        mock.patch("builtins.open", side_effect=_open_no_avail),
        mock.patch.object(mem, "_read_cgroup_v2_ram_cap_readonly", return_value=(False, None)),
    ):
        hr_no_avail = mem._read_host_ram_readonly()
    assert hr_no_avail == {
        "total_bytes": 16 * gib,
        "available_bytes": None,
        "commit_available_bytes": None,
        "has_commit_cap": False,
        "effective_available_bytes": None,
        "cgroup_capped": False,
    }

    with (
        mock.patch.object(mem.sys, "platform", "linux"),
        mock.patch("builtins.open", side_effect=_open_no_avail),
        mock.patch.object(mem, "_read_cgroup_v2_ram_cap_readonly", return_value=(True, 2 * gib)),
    ):
        hr_no_avail_cg = mem._read_host_ram_readonly()
    assert hr_no_avail_cg == {
        "total_bytes": 16 * gib,
        "available_bytes": None,
        "commit_available_bytes": None,
        "has_commit_cap": False,
        "effective_available_bytes": 2 * gib,
        "cgroup_capped": True,
    }

    with (
        mock.patch.object(mem.sys, "platform", "linux"),
        mock.patch("builtins.open", side_effect=_open_missing_meminfo),
        mock.patch.object(mem, "_read_cgroup_v2_ram_cap_readonly", return_value=(False, None)),
    ):
        hr_missing_mi = mem._read_host_ram_readonly()
    assert hr_missing_mi == {
        "total_bytes": None,
        "available_bytes": None,
        "commit_available_bytes": None,
        "has_commit_cap": False,
        "effective_available_bytes": None,
        "cgroup_capped": False,
    }

    # 3) #97 partial-key backfill: native avail=8G, commit=0, missing effective -> MUST recompute 0 (never copy fb's 6G!)
    partial_payload = {
        "schema_version": 1,
        "telemetry_source": "native_capi_97",
        "device_id": -1,
        "devices": [],
        "components": [],
        "host_ram": {
            "total_bytes": 32 * gib,
            "available_bytes": 8 * gib,
            "commit_available_bytes": 0,
            "has_commit_cap": True,
        },
    }
    fb_stale = {
        "total_bytes": 32 * gib,
        "available_bytes": 7 * gib,
        "commit_available_bytes": 6 * gib,
        "has_commit_cap": True,
        "effective_available_bytes": 6 * gib,
        "cgroup_capped": False,
    }
    with (
        mock.patch.object(mem, "call_vram_telemetry_json", return_value=dict(partial_payload)),
        mock.patch.object(mem, "_read_host_ram_with_cgroup_readonly", return_value=(fb_stale, None)),
    ):
        snap = mem.get_vram_telemetry(lib=object())
    assert snap["host_ram"] == {
        "total_bytes": 32 * gib,
        "available_bytes": 8 * gib,
        "commit_available_bytes": 0,
        "has_commit_cap": True,
        "cgroup_capped": False,
        "effective_available_bytes": 0,
    }

    # Native 0 and False values are preserved (never overwritten by fallback)
    native_false_payload = {
        "schema_version": 1,
        "telemetry_source": "native_capi_97",
        "device_id": -1,
        "devices": [],
        "components": [],
        "host_ram": {
            "available_bytes": 8 * gib,
            "commit_available_bytes": 0,
            "has_commit_cap": False,
            "cgroup_capped": False,
        },
    }
    with (
        mock.patch.object(mem, "call_vram_telemetry_json", return_value=dict(native_false_payload)),
        mock.patch.object(mem, "_read_host_ram_with_cgroup_readonly", return_value=(fb_stale, 512 * mib)),
    ):
        snap2 = mem.get_vram_telemetry(lib=object())
    assert snap2["host_ram"]["has_commit_cap"] is False
    assert snap2["host_ram"]["cgroup_capped"] is False
    assert snap2["host_ram"]["commit_available_bytes"] == 0
    assert snap2["host_ram"]["effective_available_bytes"] == 8 * gib

    # Missing host_ram entirely gets full 6-key backfill with zero native/CUDA side effect
    missing_hr_payload = {
        "schema_version": 1,
        "telemetry_source": "native_capi_97",
        "device_id": -1,
        "devices": [],
        "components": [],
    }
    with (
        mock.patch.object(mem, "call_vram_telemetry_json", return_value=dict(missing_hr_payload)),
        mock.patch.object(loader, "load_lib", side_effect=AssertionError("must not load native lib")),
    ):
        snap3 = mem.get_vram_telemetry(lib=object())
    assert set(snap3["host_ram"].keys()) == set(mem._HOST_RAM_ALL_KEYS)


# ---------------------------------------------------------------------------
# S10: Signature defaults & export parity
# ---------------------------------------------------------------------------
def test_signature_defaults_and_exports_parity() -> None:
    sig = inspect.signature(media.export_av_mp4)
    assert sig.parameters["video_codec"].default == "auto"
    assert sig.parameters["preset"].default == "fast"
    assert "StreamingVideoWriter" in quantfunc.__all__
    assert "StreamingVideoWriter" in quantfunc.pipelines.__all__
    assert "StreamingVideoWriter" in media.__all__


# ---------------------------------------------------------------------------
# S11: SDK Mutation Arms M1-M11 (all 11 mutations independently turn RED)
# ---------------------------------------------------------------------------
def test_mutations_b3_sdk(tmp_path: Path) -> None:
    gib = 1 << 30

    # M1: memory.py removes sys.platform == "win32" branch -> Win32 GlobalMemoryStatusEx check turns RED
    src_hr = textwrap.dedent(inspect.getsource(mem._read_host_ram_with_cgroup_readonly))
    assert 'if sys.platform == "win32":' in src_hr
    ns_m1 = dict(mem._read_host_ram_with_cgroup_readonly.__globals__)
    exec(compile(src_hr.replace('if sys.platform == "win32":', "if False:", 1), "<mut:sdk_m1>", "exec"), ns_m1)
    fake_wd = SimpleNamespace(kernel32=SimpleNamespace(GlobalMemoryStatusEx=lambda p: (
        setattr(p._obj, "ullTotalPhys", 16 * gib), setattr(p._obj, "ullAvailPhys", 8 * gib), setattr(p._obj, "ullAvailPageFile", 4 * gib), 1
    )[-1]))
    with mock.patch.object(mem.sys, "platform", "win32"), mock.patch.object(mem.ctypes, "windll", fake_wd, create=True):
        info_m1, _ = ns_m1["_read_host_ram_with_cgroup_readonly"]()
    with pytest.raises(AssertionError):
        assert info_m1["has_commit_cap"] is True

    # M2: Win32 ignores commit_b (effective = avail_b) -> commit < avail turns RED
    src_win = textwrap.dedent(inspect.getsource(mem._read_windows_memory_status_readonly))
    assert '"effective_available_bytes": min(avail_b, commit_b),' in src_win
    ns_m2 = dict(mem._read_windows_memory_status_readonly.__globals__)
    exec(compile(src_win.replace('"effective_available_bytes": min(avail_b, commit_b),', '"effective_available_bytes": avail_b,', 1), "<mut:sdk_m2>", "exec"), ns_m2)
    with mock.patch.object(mem.ctypes, "windll", fake_wd, create=True):
        w_m2 = ns_m2["_read_windows_memory_status_readonly"]()
    with pytest.raises(AssertionError):
        assert w_m2["effective_available_bytes"] == 4 * gib

    # M3: cgroup v2 only reads root, ignoring hierarchy -> nested parent cap turns RED
    src_cg = textwrap.dedent(inspect.getsource(mem._read_cgroup_v2_ram_cap_readonly))
    anchor_m3 = "    resolved = _resolve_cgroup_v2_dir_readonly("
    assert anchor_m3 in src_cg
    ns_m3 = dict(mem._read_cgroup_v2_ram_cap_readonly.__globals__)
    exec(compile(src_cg.replace("if resolved is not None:", "if False:", 1), "<mut:sdk_m3>", "exec"), ns_m3)
    cg_r = tmp_path / "m3_cg"
    (cg_r / "p" / "l").mkdir(parents=True)
    (cg_r / "memory.max").write_text("max\n"); (cg_r / "memory.current").write_text("0\n")
    (cg_r / "p" / "memory.max").write_text(str(2 * gib)); (cg_r / "p" / "memory.current").write_text(str(1 * gib))
    (cg_r / "p" / "l" / "memory.max").write_text("max\n"); (cg_r / "p" / "l" / "memory.current").write_text("0\n")
    pcg = tmp_path / "m3_pcg"; pcg.write_text("0::/p/l\n")
    pmi = tmp_path / "m3_pmi"; pmi.write_text(f"1 1 0:1 / {cg_r} rw - cgroup2 cgroup2 rw\n")
    cap_ok, av_ok = mem._read_cgroup_v2_ram_cap_readonly(proc_cgroup_path=str(pcg), proc_mountinfo_path=str(pmi))
    assert cap_ok is True and av_ok == 1 * gib
    cap_m3, av_m3 = ns_m3["_read_cgroup_v2_ram_cap_readonly"](proc_cgroup_path=str(pcg), proc_mountinfo_path=str(pmi))
    with pytest.raises(AssertionError):
        assert cap_m3 is True and av_m3 == 1 * gib

    # M4: #97 backfill blindly copies fb["effective_available_bytes"] without recomputing -> turns RED
    src_bf = textwrap.dedent(inspect.getsource(mem._backfill_native_host_ram))
    anchor_m4 = '    if "effective_available_bytes" not in merged:'
    assert anchor_m4 in src_bf
    idx_m4 = src_bf.index(anchor_m4)
    mut_m4 = src_bf[:idx_m4] + '    if "effective_available_bytes" not in merged:\n        merged["effective_available_bytes"] = fb["effective_available_bytes"]\n    payload["host_ram"] = merged\n    return payload\n'
    ns_m4 = dict(mem._backfill_native_host_ram.__globals__)
    exec(compile(mut_m4, "<mut:sdk_m4>", "exec"), ns_m4)
    fb_m4 = {"total_bytes": 32 * gib, "available_bytes": 7 * gib, "commit_available_bytes": 6 * gib, "has_commit_cap": True, "effective_available_bytes": 6 * gib, "cgroup_capped": False}
    ns_m4["_read_host_ram_with_cgroup_readonly"] = lambda: (fb_m4, None)
    p_m4 = {"host_ram": {"total_bytes": 32 * gib, "available_bytes": 8 * gib, "commit_available_bytes": 0, "has_commit_cap": True}}
    res_m4 = ns_m4["_backfill_native_host_ram"](p_m4)
    with pytest.raises(AssertionError):
        assert res_m4["host_ram"]["effective_available_bytes"] == 0

    # M5: imageio_ffmpeg placed BEFORE system PATH -> PATH-first check turns RED
    src_it = textwrap.dedent(inspect.getsource(media._iter_ffmpeg_executables))
    anchor_m5 = "            raw_candidates.append(bundled)"
    assert anchor_m5 in src_it
    ns_m5 = dict(media._iter_ffmpeg_executables.__globals__)
    exec(compile(src_it.replace(anchor_m5, "            raw_candidates.insert(0, bundled)", 1), "<mut:sdk_m5>", "exec"), ns_m5)
    d5 = tmp_path / "m5_sys"; d5.mkdir()
    s5 = d5 / "ffmpeg"; s5.write_text("#!/bin/sh\n"); s5.chmod(0o755)
    b5 = tmp_path / "m5_bun"; b5.write_text("#!/bin/sh\n"); b5.chmod(0o755)
    with (
        mock.patch.dict(os.environ, {"PATH": str(d5)}),
        mock.patch.dict(sys.modules, {"imageio_ffmpeg": SimpleNamespace(get_ffmpeg_exe=lambda: str(b5))}),
        mock.patch.object(media, "_POSIX_FALLBACK_FFMPEG_PATHS", ()),
    ):
        ns_m5["_POSIX_FALLBACK_FFMPEG_PATHS"] = ()
        with pytest.raises(AssertionError):
            assert ns_m5["_iter_ffmpeg_executables"]()[0] == str(s5)

    # M6: removing _VALID_PRESETS validation accepts invalid preset
    src_pr = textwrap.dedent(inspect.getsource(media._validate_preset))
    ns_m6 = dict(media._validate_preset.__globals__)
    exec(compile(src_pr.replace("or preset not in _VALID_PRESETS", ""), "<mut:sdk_m6>", "exec"), ns_m6)
    with pytest.raises((AssertionError, pytest.fail.Exception)):
        with pytest.raises(ValueError):
            ns_m6["_validate_preset"]("bogus_preset")

    # M7: _prepare_video_frame_source only inspects chunk 0 min -> tail -0.8 misclassified
    src_fs = textwrap.dedent(inspect.getsource(media._prepare_video_frame_source))
    anchor_m7 = "                for start in range(0, num_frames, _FRAME_CHUNK_SIZE):"
    assert anchor_m7 in src_fs
    ns_m7 = dict(media._prepare_video_frame_source.__globals__)
    exec(compile(src_fs.replace(anchor_m7, "                for start in (0,):", 1), "<mut:sdk_m7>", "exec"), ns_m7)
    t_tail_neg = torch.zeros((20, 16, 16, 3), dtype=torch.float32)
    t_tail_neg[19, 0, 0, 0] = -0.8
    assert media._prepare_video_frame_source(t_tail_neg).is_neg1_pos1 is True
    with pytest.raises(AssertionError):
        assert ns_m7["_prepare_video_frame_source"](t_tail_neg).is_neg1_pos1 is True

    # M8: removing ctx.thread_type = "AUTO" breaks ThreadType.AUTO enum check & SEI multi-thread check!
    src_cfg = textwrap.dedent(inspect.getsource(media._configure_pyav_video_stream))
    anchor_m8 = '        ctx.thread_type = "AUTO"'
    assert anchor_m8 in src_cfg
    ns_m8 = dict(media._configure_pyav_video_stream.__globals__)
    exec(compile(src_cfg.replace(anchor_m8, "        ctx.thread_count = 1", 1), "<mut:sdk_m8>", "exec"), ns_m8)
    mp4_m8 = tmp_path / "m8.mp4"
    with av.open(str(mp4_m8), mode="w", format="mp4", options={"movflags": "+faststart"}) as c8:
        vs8, _ = ns_m8["_configure_pyav_video_stream"](
            c8, width=384, height=256, fps=24.0, video_codec="libx264", crf=18, preset="fast", gpu_index=None
        )
        with pytest.raises(AssertionError):
            assert vs8.codec_context.thread_type == av.codec.context.ThreadType.AUTO
        vf8 = av.VideoFrame(384, 256, "yuv420p")
        for p in vf8.planes:
            p.update(bytes(p.buffer_size))
        for _ in range(4):
            for pkt in vs8.encode(vf8):
                c8.mux(pkt)
        for pkt in vs8.encode(None):
            c8.mux(pkt)
    m_sei = re.search(rb"threads=(\d+)", mp4_m8.read_bytes())
    assert m_sei is not None
    if (os.cpu_count() or 1) > 1:
        with pytest.raises(AssertionError):
            assert int(m_sei.group(1)) > 1

    # M9: cache cleaner drops `device_id is None` filter -> single-GPU release_all(device_id=0) wipes cache
    mut_cleaner = lambda mode, _dev_id: media._clear_nvenc_probe_cache() if mode == "release_all" else None  # noqa: E731
    media._NVENC_PROBE_CACHE[("pyav:h264_nvenc", 0, 0, 0)] = (True, None)
    mut_cleaner("release_all", 0)
    with pytest.raises(AssertionError):
        assert len(media._NVENC_PROBE_CACHE) == 1

    # M10: _update_video_plane skips stride padding -> 66x50 plane update fails or corrupts row stride
    src_pl = textwrap.dedent(inspect.getsource(media._update_video_plane))
    anchor_m10 = "    if stride == w_p and buf_size == h_p * w_p:"
    assert anchor_m10 in src_pl
    ns_m10 = dict(media._update_video_plane.__globals__)
    exec(compile(src_pl.replace(anchor_m10, "    if True:", 1), "<mut:sdk_m10>", "exec"), ns_m10)
    vf_m10 = av.VideoFrame(66, 50, "yuv420p")
    with pytest.raises(ValueError):
        ns_m10["_update_video_plane"](vf_m10.planes[0], torch.zeros((50, 66), dtype=torch.uint8), {})

    # M11: StreamingVideoWriter.__exit__ fails to call self.abort() on user exception -> falsely publishes file!
    src_ex = textwrap.dedent(inspect.getsource(media.StreamingVideoWriter.__exit__))
    anchor_m11 = "    if exc_type is not None:\n        self.abort()\n        return False"
    assert anchor_m11 in src_ex
    ns_m11 = dict(media.StreamingVideoWriter.__exit__.__globals__)
    exec(
        compile(
            src_ex.replace(anchor_m11, "    if not self._closed and not self._aborted:\n        self.close()\n    return False", 1),
            "<mut:sdk_m11>",
            "exec",
        ),
        ns_m11,
    )

    class _MutWriter(media.StreamingVideoWriter):
        __exit__ = ns_m11["__exit__"]

    d_m11 = tmp_path / "m11_exit"
    d_m11.mkdir()
    out_m11 = d_m11 / "should_not_exist.mp4"
    with pytest.raises(RuntimeError, match="sentinel_m11"):
        with _MutWriter(out_m11, width=32, height=32, video_codec="libx264", backend="pyav") as wm:
            wm.write_frames(_make_frames(4, 32, 32))
            raise RuntimeError("sentinel_m11")
    with pytest.raises(AssertionError):
        assert not out_m11.exists()


def test_fast_aminmax_prescan_zero_copy_buffer_view_and_layout_parity(tmp_path: Path) -> None:
    """Verify fused torch.aminmax prescan (zero stack copy on list[Tensor], unpermuted BCTHW/TCHW,
    GPU/CPU layout parity, NaN/+Inf/-Inf across float dtypes), zero-copy PEP 688 memoryview in
    tensor_cpu_bytes_view, and mutation guard."""
    import gc
    import hashlib
    from quantfunc.core.tensor_bytes import tensor_cpu_bytes_view

    # 1. Zero-copy readonly memoryview contract (GC-safe, write-protected, empty-safe, PyAV/PIL/SHA256)
    def _make_detached_view() -> memoryview:
        t_tmp = torch.arange(64 * 3, dtype=torch.uint8).reshape(8, 8, 3)
        return tensor_cpu_bytes_view(t_tmp)

    mv_gc = _make_detached_view()
    gc.collect()
    assert isinstance(mv_gc, memoryview)
    assert mv_gc.readonly is True
    assert bytes(mv_gc) == bytes(range(64 * 3))
    with pytest.raises(TypeError):
        mv_gc[0] = 99
    img = Image.frombytes("RGB", (8, 8), mv_gc)
    assert img.size == (8, 8)
    h = hashlib.sha256()
    h.update(mv_gc)
    assert len(h.hexdigest()) == 64
    mv_gc.release()

    mv_empty = tensor_cpu_bytes_view(torch.empty((0,), dtype=torch.uint8))
    assert isinstance(mv_empty, memoryview) and mv_empty.readonly and len(mv_empty) == 0
    mv_empty.release()

    # 2. All 4 float dtypes reject tail NaN, +Inf, -Inf and detect tail -0.8 cleanly
    for dt in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            t_bad = torch.zeros((20, 16, 16, 3), dtype=dt)
            t_bad[19, 7, 9, 2] = bad_val
            with pytest.raises(ValueError, match="NaN or Inf"):
                media._prepare_video_frame_source(t_bad)
        t_neg = torch.zeros((20, 16, 16, 3), dtype=dt)
        t_neg[19, 3, 4, 1] = -0.8
        assert media._prepare_video_frame_source(t_neg).is_neg1_pos1 is True

    # 3. list[Tensor] prescan invokes ZERO torch.stack copies!
    flist = [torch.full((16, 16, 3), 0.25, dtype=torch.float32) for _ in range(20)]
    flist[19][0, 0, 0] = -0.8
    orig_stack = torch.stack
    stack_calls = [0]

    def _spy_stack(*a, **kw):
        stack_calls[0] += 1
        return orig_stack(*a, **kw)

    with mock.patch.object(torch, "stack", side_effect=_spy_stack):
        src_list = media._prepare_video_frame_source(flist)
    assert stack_calls[0] == 0, "list[Tensor] prescan must not copy via torch.stack"
    assert src_list.is_neg1_pos1 is True

    # 4. Raw unpermuted layout ("tchw", "cthw") produces bit-exact YUV identical to "thwc"
    base = _make_frames(6, 32, 48, dtype=torch.float32)
    yuv_thwc = media._tensor_chunk_to_bt709_yuv(base, pix_fmt="nv12", is_neg1_pos1=False, target_device="cpu")
    src_tchw = media._prepare_video_frame_source(base.permute(0, 3, 1, 2).contiguous())
    raw_tchw, lay_tchw = src_tchw.get_raw_chunk(0, 6)
    assert lay_tchw == "tchw"
    yuv_tchw = media._tensor_chunk_to_bt709_yuv(
        raw_tchw, pix_fmt="nv12", is_neg1_pos1=False, target_device="cpu", layout=lay_tchw
    )
    assert torch.equal(yuv_tchw, yuv_thwc)

    src_cthw = media._prepare_video_frame_source(base.permute(3, 0, 1, 2).contiguous().unsqueeze(0))
    raw_cthw, lay_cthw = src_cthw.get_raw_chunk(0, 6)
    assert lay_cthw == "cthw"
    yuv_cthw = media._tensor_chunk_to_bt709_yuv(
        raw_cthw, pix_fmt="nv12", is_neg1_pos1=False, target_device="cpu", layout=lay_cthw
    )
    assert torch.equal(yuv_cthw, yuv_thwc)

    # End-to-end export of BCTHW with PyAV produces valid MP4 with matching frame count
    out_bcthw = media.export_av_mp4(
        base.permute(3, 0, 1, 2).contiguous().unsqueeze(0),
        output_path=tmp_path / "bcthw_fast.mp4",
        video_codec="libx264",
        backend="pyav",
    )
    info_b = _probe_mp4(out_bcthw)
    assert (info_b["width"], info_b["height"], info_b["frame_count"]) == (48, 32, 6)

    # 5. Compiled mutation: dropping math.isfinite(c_max) allows tail +Inf to slip through (RED!)
    src_fs = textwrap.dedent(inspect.getsource(media._prepare_video_frame_source))
    anchor_inf = "if not (math.isfinite(c_min) and math.isfinite(c_max)):"
    assert anchor_inf in src_fs
    ns_mut = dict(media._prepare_video_frame_source.__globals__)
    exec(compile(src_fs.replace(anchor_inf, "if not math.isfinite(c_min):", 1), "<mut:sdk_aminmax_inf>", "exec"), ns_mut)
    t_pos_inf = torch.zeros((20, 16, 16, 3), dtype=torch.float32)
    t_pos_inf[19, 0, 0, 0] = float("inf")
    with pytest.raises(ValueError, match="NaN or Inf"):
        media._prepare_video_frame_source(t_pos_inf)
    with pytest.raises(pytest.fail.Exception):
        with pytest.raises(ValueError, match="NaN or Inf"):
            ns_mut["_prepare_video_frame_source"](t_pos_inf)


def test_final_cr_r1_media_bare_sr_immutability_cgroup_wav_pyav_oom_and_buffer_view(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Final CR R1->R2 parity: non-AAC bare waveform SR preservation, float32 immutability & stride-0 expand,
    cgroup avail==0 1-frame chunk, temp WAV cleanup on writeframes OSError, PyAV UnknownCodecError fallback,
    PyAV BrokenPipeError fail-closed (no dst overwrite), CUDA list .stack() OOM CPU fallback, dead regex removal,
    and buffer_view real zero-copy + weakref lifetime."""
    import weakref
    from quantfunc.native import buffer_view as _bv

    # 1. Dead _WIN_DRIVE_RE removed
    assert not hasattr(media, "_WIN_DRIVE_RE")

    # 2. Non-AAC bare waveform sample rate preservation (192000 Hz & 40000 Hz) in export_av_mp4 & StreamingVideoWriter
    frames_4 = _make_frames(4, 32, 32, dtype=torch.float32)
    wav_192k = _make_tone(192000, 1.0, channels=1)
    seen_pyav_sr: list[int] = []
    orig_export_pyav = media._export_pyav_mp4

    def _spy_export_pyav(*a: Any, **kw: Any) -> Any:
        seen_pyav_sr.append(int(kw["sample_rate"]))
        return orig_export_pyav(*a, **kw)

    with mock.patch.object(media, "_export_pyav_mp4", side_effect=_spy_export_pyav):
        out_192k = media.export_av_mp4(
            frames_4,
            audio=wav_192k,
            output_path=tmp_path / "bare_192k_pyav.mp4",
            fps=4.0,
            audio_sample_rate=192000,
            video_codec="libx264",
            backend="pyav",
        )
    assert seen_pyav_sr == [192000], f"Bare waveform SR was overwritten before resampling: {seen_pyav_sr}"
    info_192k = _probe_mp4(out_192k)
    assert info_192k["audio"] is not None
    assert info_192k["audio"]["sample_rate"] == 96000
    assert 850.0 <= info_192k["audio"]["dur_ms"] <= 1250.0, f"Expected ~1s resampled audio, got {info_192k['audio']}"

    # Intermediate non-AAC rate (40000 Hz) + FFmpeg temp WAV header preserves raw 192000 Hz
    seen_wav_sr: list[int] = []
    orig_write_wav = media._write_temp_wav_closed

    def _spy_write_wav(audio_f32: torch.Tensor, sr: int, parent_dir: Path) -> Path:
        seen_wav_sr.append(int(sr))
        wp = orig_write_wav(audio_f32, sr, parent_dir)
        with wave.open(str(wp), "rb") as wf:
            assert wf.getframerate() == int(sr)
        return wp

    with mock.patch.object(media, "_write_temp_wav_closed", side_effect=_spy_write_wav):
        if media._iter_ffmpeg_executables():
            media.export_av_mp4(
                frames_4,
                audio=_make_tone(40000, 0.5, channels=1),
                output_path=tmp_path / "bare_40k_ff.mp4",
                fps=4.0,
                audio_sample_rate=40000,
                video_codec="libx264",
                backend="ffmpeg",
            )
            assert seen_wav_sr[-1] == 40000

    # StreamingVideoWriter preserves raw 192000 Hz on bare waveform
    sw_path = tmp_path / "stream_192k.mp4"
    with media.StreamingVideoWriter(
        sw_path,
        width=32,
        height=32,
        fps=4.0,
        audio=wav_192k,
        audio_sample_rate=192000,
        video_codec="libx264",
        backend="pyav",
    ) as sw:
        assert sw._audio_sr == 192000
        sw.write_frames(frames_4)
    info_sw = _probe_mp4(sw_path)
    assert info_sw["audio"] is not None and info_sw["audio"]["sample_rate"] == 96000
    assert 850.0 <= info_sw["audio"]["dur_ms"] <= 1250.0

    # Negative: invalid sample rates (< 8000, <= 0, bool) still rejected even when audio=None
    for bad_sr in (4000, 0, -1, True):
        with pytest.raises(ValueError):
            media.export_av_mp4(frames_4, output_path=tmp_path / "bad_sr.mp4", audio_sample_rate=bad_sr)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            media.StreamingVideoWriter(tmp_path / "bad_sw.mp4", width=32, height=32, audio_sample_rate=bad_sr)  # type: ignore[arg-type]

    # Mutation: clamping raw_sr via _select_aac_sample_rate before _normalize_audio drops 192000 -> 96000 (RED!)
    exp_src = textwrap.dedent(inspect.getsource(media.export_av_mp4))
    old_sr_block = 'raw_sr = _require_pos_int(audio_sample_rate, "audio_sample_rate")\n    _select_aac_sample_rate(raw_sr, name="audio_sample_rate")'
    assert old_sr_block in exp_src
    ns_sr = dict(media.export_av_mp4.__globals__)
    exec(
        compile(
            exp_src.replace(old_sr_block, 'raw_sr = _select_aac_sample_rate(audio_sample_rate, name="audio_sample_rate")', 1),
            "<mut:export_av_mp4_sr>",
            "exec",
        ),
        ns_sr,
    )
    mut_seen_sr: list[int] = []
    with mock.patch.object(
        media,
        "_export_pyav_mp4",
        side_effect=lambda *a, **kw: (mut_seen_sr.append(int(kw["sample_rate"])), Path(kw["tmp_mp4"]).write_bytes(b"ok")),
    ):
        ns_sr["export_av_mp4"](
            frames_4,
            audio=wav_192k,
            output_path=tmp_path / "mut_sr.mp4",
            audio_sample_rate=192000,
            video_codec="libx264",
            backend="pyav",
        )
    with pytest.raises(AssertionError):
        assert mut_seen_sr == [192000]

    # 3. Caller float32 frames immutability (input_range="0_1" / [-0.03, 1.05]) & stride-0 expand()
    f_oob = torch.tensor([-0.03, 0.5, 1.05], dtype=torch.float32).view(1, 1, 1, 3).repeat(2, 16, 16, 1)
    f_oob_orig = f_oob.clone()
    clamped = media._prepare_rgb_float(f_oob, is_neg1_pos1=False, target_device="cpu")
    assert torch.equal(f_oob, f_oob_orig), "_prepare_rgb_float mutated caller's float32 tensor in place!"
    assert float(clamped.min().item()) == 0.0 and float(clamped.max().item()) == 1.0

    media.export_av_mp4(
        f_oob,
        output_path=tmp_path / "immut_01.mp4",
        video_codec="libx264",
        backend="pyav",
    )
    assert torch.equal(f_oob, f_oob_orig), "export_av_mp4 mutated caller's float32 tensor!"

    with media.StreamingVideoWriter(
        tmp_path / "immut_sw.mp4", width=16, height=16, video_codec="libx264", backend="pyav", input_range="0_1"
    ) as sw_im:
        sw_im.write_frames(f_oob)
    assert torch.equal(f_oob, f_oob_orig), "StreamingVideoWriter mutated caller's float32 tensor!"

    base_s0 = torch.tensor([-0.03, 0.5, 1.05], dtype=torch.float32).view(1, 1, 1, 3)
    base_s0_orig = base_s0.clone()
    expanded_s0 = base_s0.expand(4, 16, 16, 3)
    out_s0 = media._prepare_rgb_float(expanded_s0, is_neg1_pos1=False, target_device="cpu")
    assert out_s0.shape == (4, 16, 16, 3) and torch.equal(base_s0, base_s0_orig)
    media.export_av_mp4(expanded_s0, output_path=tmp_path / "stride0_expand.mp4", video_codec="libx264", backend="pyav")
    assert torch.equal(base_s0, base_s0_orig)

    # Mutation: restoring in-place clamp_ mutates caller tensor & fails stride-0 expand (RED!)
    prep_src = textwrap.dedent(inspect.getsource(media._prepare_rgb_float))
    assert "return rgb_f.clamp(0.0, 1.0)" in prep_src
    ns_prep = dict(media._prepare_rgb_float.__globals__)
    exec(
        compile(prep_src.replace("return rgb_f.clamp(0.0, 1.0)", "return rgb_f.clamp_(0.0, 1.0)", 1), "<mut:prep>", "exec"),
        ns_prep,
    )
    f_mut = f_oob_orig.clone()
    ns_prep["_prepare_rgb_float"](f_mut, is_neg1_pos1=False, target_device="cpu")
    with pytest.raises(AssertionError):
        assert torch.equal(f_mut, f_oob_orig)
    with pytest.raises(RuntimeError):
        ns_prep["_prepare_rgb_float"](base_s0.clone().expand(4, 16, 16, 3), is_neg1_pos1=False, target_device="cpu")

    # 4. Cgroup avail == 0 treated as 0 headroom (1-frame chunk, NOT 4-frame default) + negative + mutation
    with mock.patch.object(
        media,
        "_read_host_ram_readonly",
        return_value={"effective_available_bytes": 0, "cgroup_capped": True},
    ):
        assert media._get_effective_host_ram_bytes() == 0
        use_g0, chunk0, _ = media._plan_yuv_conversion(enc_w=3840, enc_h=2160, num_frames=16, gpu_index=None)
        assert use_g0 is False and chunk0 == 1
    for bad_ram in (None, -1, False, "0"):
        with mock.patch.object(
            media,
            "_read_host_ram_readonly",
            return_value={"effective_available_bytes": bad_ram},
        ):
            assert media._get_effective_host_ram_bytes() is None

    ram_src = textwrap.dedent(inspect.getsource(media._get_effective_host_ram_bytes))
    assert "val >= 0" in ram_src
    ns_ram = dict(media._get_effective_host_ram_bytes.__globals__)
    exec(compile(ram_src.replace("val >= 0", "val > 0", 1), "<mut:host_ram_0>", "exec"), ns_ram)
    with mock.patch.object(
        media,
        "_read_host_ram_readonly",
        return_value={"effective_available_bytes": 0, "cgroup_capped": True},
    ):
        ns_ram["_read_host_ram_readonly"] = media._read_host_ram_readonly
        with pytest.raises(AssertionError):
            assert ns_ram["_get_effective_host_ram_bytes"]() == 0

    # 5. Temp WAV cleanup on writeframes OSError
    wav_dir = tmp_path / "wav_fail_dir"
    wav_dir.mkdir()

    class _FailWaveWriter:
        def __enter__(self) -> _FailWaveWriter:
            return self

        def __exit__(self, *_a: Any) -> bool:
            return False

        def setnchannels(self, _c: int) -> None:
            pass

        def setsampwidth(self, _w: int) -> None:
            pass

        def setframerate(self, _r: int) -> None:
            pass

        def writeframes(self, _data: Any) -> None:
            raise OSError("simulated ENOSPC on writeframes")

    with mock.patch.object(wave, "open", return_value=_FailWaveWriter()):
        with pytest.raises(OSError, match="ENOSPC"):
            media._write_temp_wav_closed(torch.zeros((1, 1024), dtype=torch.float32), 32000, wav_dir)
    assert list(wav_dir.glob(".tmp-wav-*.wav")) == [], "Partial temp WAV leaked after writeframes OSError!"

    # 6. PyAV UnknownCodecError("libx264") recognized & falls back cleanly to external FFmpeg in auto mode
    class UnknownCodecError(ValueError):
        pass

    u_err = UnknownCodecError("libx264")
    assert media._is_pyav_missing_encoder_error(u_err, "libx264") is True
    assert media._is_pyav_missing_encoder_error(ValueError("libx264"), "libx264") is False
    assert media._is_pyav_missing_encoder_error(RuntimeError("I/O failure"), "libx264") is False

    ff_called: list[str] = []
    with (
        mock.patch.object(media, "_pyav_available", return_value=True),
        mock.patch.object(media, "_export_pyav_mp4", side_effect=u_err),
        mock.patch.object(media, "_iter_ffmpeg_executables", return_value=["/fake/ffmpeg"]),
        mock.patch.object(
            media,
            "_export_ffmpeg_mp4",
            side_effect=lambda *a, **kw: (ff_called.append(str(kw["video_codec"])), Path(kw["tmp_mp4"]).write_bytes(b"ffok")),
        ),
    ):
        out_fb = media.export_av_mp4(
            frames_4,
            output_path=tmp_path / "pyav_unknown_codec_fb.mp4",
            video_codec="libx264",
            backend="auto",
        )
    assert ff_called == ["libx264"] and out_fb.read_bytes() == b"ffok"

    # Mutation: removing MRO class-name check breaks UnknownCodecError("libx264") detection (RED!)
    pyav_err_src = textwrap.dedent(inspect.getsource(media._is_pyav_missing_encoder_error))
    assert "_PYAV_MISSING_ENCODER_EXC_NAMES" in pyav_err_src
    ns_pe = dict(media._is_pyav_missing_encoder_error.__globals__)
    exec(
        compile(
            pyav_err_src.replace(
                "if any(cls.__name__ in _PYAV_MISSING_ENCODER_EXC_NAMES for cls in type(exc).__mro__):\n        return True",
                "pass",
                1,
            ),
            "<mut:pyav_unknown_codec>",
            "exec",
        ),
        ns_pe,
    )
    with pytest.raises(AssertionError):
        assert ns_pe["_is_pyav_missing_encoder_error"](u_err, "libx264") is True

    # 7. PyAV BrokenPipeError fails closed (both sync single-chunk & async multi-chunk) and never overwrites dst
    for label, n_f, chunk_f in (("sync_single", 4, 16), ("async_multi", 6, 2)):
        dst_keep = tmp_path / f"keep_{label}.mp4"
        dst_keep.write_bytes(b"ORIGINAL_VALID_MP4")
        with (
            mock.patch.object(media, "_plan_yuv_conversion", return_value=(False, chunk_f, False)),
            mock.patch.object(media, "_encode_pyav_yuv_frame", side_effect=BrokenPipeError("pyav broken pipe")),
        ):
            with pytest.raises(BrokenPipeError, match="pyav broken pipe"):
                media.export_av_mp4(
                    _make_frames(n_f, 32, 32),
                    output_path=dst_keep,
                    video_codec="libx264",
                    backend="pyav",
                )
        assert dst_keep.read_bytes() == b"ORIGINAL_VALID_MP4", f"PyAV BrokenPipeError overwrote dst in {label}!"
        assert list(tmp_path.glob(".tmp-*.mp4")) == []

    # 8. CUDA frame-list .stack() OOM falls back cleanly to CPU in sync, async, AND StreamingVideoWriter
    flist_4 = [torch.full((16, 16, 3), 0.4, dtype=torch.float32) for _ in range(4)]
    src_fl = media._prepare_video_frame_source(flist_4)

    # Verify get_cpu_chunk moves each element to CPU before stacking
    orig_stack_fn = torch.stack
    stack_arg_devs: list[list[str]] = []

    def _spy_cpu_stack(tensors: Any, *a: Any, **kw: Any) -> torch.Tensor:
        stack_arg_devs.append([str(t.device.type) for t in tensors])
        return orig_stack_fn(tensors, *a, **kw)

    with mock.patch.object(torch, "stack", side_effect=_spy_cpu_stack):
        cpu_c = src_fl.get_cpu_chunk(0, 4)
    assert cpu_c.shape == (4, 16, 16, 3) and stack_arg_devs == [["cpu", "cpu", "cpu", "cpu"]]

    for mode_name, chunk_sz in (("sync_single", 4), ("async_multi", 2)):
        oom_src = media._FrameSource(
            num_frames=4,
            height=16,
            width=16,
            dtype=torch.float32,
            device=torch.device("cpu"),
            is_neg1_pos1=False,
            getter=lambda _s, _e: (_ for _ in ()).throw(RuntimeError("CUDA out of memory. Tried to allocate 128 MiB")),
            cpu_getter=lambda s, e: torch.stack(flist_4[s:e], dim=0),
        )
        got_frames = [0]
        media._run_async_yuv_pipeline(
            oom_src,
            lambda slot, cnt: got_frames.__setitem__(0, got_frames[0] + cnt),
            pix_fmt="yuv420p",
            use_gpu=True,
            chunk_frames=chunk_sz,
            gpu_index=0,
            allow_sync_single_chunk=(mode_name == "sync_single"),
        )
        assert got_frames[0] == 4, f"CUDA stack OOM fallback failed in {mode_name}"

    # Non-OOM RuntimeError in get_raw_chunk must NOT be swallowed
    bad_src = media._FrameSource(
        num_frames=2,
        height=16,
        width=16,
        dtype=torch.float32,
        device=torch.device("cpu"),
        is_neg1_pos1=False,
        getter=lambda _s, _e: (_ for _ in ()).throw(RuntimeError("non-oom stack error")),
        cpu_getter=lambda s, e: torch.stack(flist_4[s:e], dim=0),
    )
    with pytest.raises(RuntimeError, match="non-oom stack error"):
        media._run_async_yuv_pipeline(
            bad_src,
            lambda _slot, _cnt: None,
            pix_fmt="yuv420p",
            use_gpu=True,
            chunk_frames=2,
            gpu_index=0,
        )

    # StreamingVideoWriter.write_frames CUDA stack OOM fallback
    sw_oom = tmp_path / "sw_stack_oom.mp4"
    with (
        mock.patch.object(media, "_plan_yuv_conversion", return_value=(True, 4, False)),
        mock.patch.object(
            media,
            "_prepare_video_frame_source",
            return_value=media._FrameSource(
                num_frames=4,
                height=16,
                width=16,
                dtype=torch.float32,
                device=torch.device("cpu"),
                is_neg1_pos1=False,
                getter=lambda _s, _e: (_ for _ in ()).throw(RuntimeError("CUDA out of memory")),
                cpu_getter=lambda s, e: torch.stack(flist_4[s:e], dim=0),
            ),
        ),
    ):
        with media.StreamingVideoWriter(
            sw_oom, width=16, height=16, video_codec="libx264", backend="pyav"
        ) as sw_o:
            assert sw_o.write_frames(flist_4) == 4
            assert sw_o._use_gpu is False
    assert _probe_mp4(sw_oom)["frame_count"] == 4

    # 9. buffer_view.py: real zero-copy mutation + weakref lifetime until memoryview.release()
    if sys.version_info >= (3, 12):
        t_zc = torch.arange(32, dtype=torch.uint8)
        st_ref = weakref.ref(t_zc.untyped_storage())
        mv_zc = _bv.tensor_cpu_bytes_view(t_zc)
        sub_zc = mv_zc[4:12]
        assert sub_zc[1] == 5
        t_zc[5] = 222
        assert sub_zc[1] == 222, "Underlying tensor mutation was NOT visible through memoryview slice (copied!)"
        del t_zc
        gc.collect()
        assert st_ref() is not None, "Storage freed while memoryview and slice still alive!"
        mv_zc.release()
        gc.collect()
        assert st_ref() is not None, "Storage freed after parent release while slice still alive!"
        assert sub_zc[1] == 222
        sub_zc.release()
        gc.collect()
        assert st_ref() is None, "Storage leaked after releasing all memoryviews!"

        # Mutation arm: forcing ctypes.string_at copy breaks zero-copy visibility (RED!)
        bv_src = textwrap.dedent(inspect.getsource(_bv.tensor_cpu_bytes_view))
        assert "if sys.version_info >= (3, 12):" in bv_src
        ns_bv = dict(_bv.tensor_cpu_bytes_view.__globals__)
        exec(compile(bv_src.replace("if sys.version_info >= (3, 12):", "if False:", 1), "<mut:bv_copy>", "exec"), ns_bv)
        t_mut_zc = torch.arange(32, dtype=torch.uint8)
        mv_copy = ns_bv["tensor_cpu_bytes_view"](t_mut_zc)
        sub_copy = mv_copy[4:12]
        t_mut_zc[5] = 222
        try:
            with pytest.raises(AssertionError):
                assert sub_copy[1] == 222
        finally:
            sub_copy.release()
            mv_copy.release()


if __name__ == "__main__":
    raise SystemExit(pytest.main(["-p", "no:cacheprovider", __file__]))
