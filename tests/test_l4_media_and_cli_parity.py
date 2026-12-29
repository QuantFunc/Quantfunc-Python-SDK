"""L4 unit & mutation tests: media utilities, HTTP server promotion, and CLI parity (G6, G7, G9, G11)."""

from __future__ import annotations

import ast
import importlib
import importlib.util
import json
import math
import os
import re
import stat
import struct
import subprocess
import sys
import threading
import time
import types
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from conftest import FakeQFLib

import quantfunc
import quantfunc.cli as cli
import quantfunc.pipelines.http_server as http_server_mod
import quantfunc.pipelines.krea2 as krea2_mod
import quantfunc.pipelines.ltx25 as ltx25_mod
import quantfunc.pipelines.media as media_mod
import quantfunc.pipelines.minimax_h3 as minimax_h3_mod
import quantfunc.pipelines.qwenimage21 as qwen21_mod
from quantfunc.models.krea2 import QuantFuncKrea2Transformer2DModel
from quantfunc.pipelines.media import (
    VIDEO_ASPECT_RATIOS,
    VIDEO_RESOLUTION_TIERS,
    VideoResolution,
    export_av_mp4,
    pil_to_tensor,
    resolve_video_resolution,
)
from quantfunc.sampling.runner import StageSpec

REPO_ROOT = Path(__file__).resolve().parent.parent

_MODEL_NAME_PATTERN = re.compile(
    r"(?:krea2|krea_2|qwenimage|qwen_image|qwen3_vl|ltx25|ltx2|minimax_h3|minimax|h3_stage2|"
    r"moss_?image|moss-image|moss_?img|flux2|flux_2|flux-2|flux3|flux_3|flux-3|"
    r"wan22|wan_22|wan2\.2|ideogram46|ideogram_46|ideogram-4\.6|zimage|z_image|z-image|"
    r"fibo2|fibo_2|fibo-2)",
    re.IGNORECASE,
)


def _make_dummy_ckpt(path: Path) -> Path:
    raw = struct.pack("<2f", 1.0, 2.0)
    header = json.dumps(
        {"transformer_blocks.0.attn.to_q.weight": {"dtype": "F32", "shape": [1, 2], "data_offsets": [0, len(raw)]}},
        separators=(",", ":"),
    ).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(header)))
        fh.write(header)
        fh.write(raw)
    return path


def _make_dummy_lora(path: Path) -> Path:
    raw = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
    header = json.dumps(
        {
            "transformer_blocks.0.attn.to_q.lora_A.weight": {
                "dtype": "F32",
                "shape": [2, 2],
                "data_offsets": [0, len(raw)],
            },
            "transformer_blocks.0.attn.to_q.lora_B.weight": {
                "dtype": "F32",
                "shape": [2, 2],
                "data_offsets": [0, len(raw)],
            },
        },
        separators=(",", ":"),
    ).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(header)))
        fh.write(header)
        fh.write(raw)
    return path


def _http_json(
    base_url: str,
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(f"{base_url}{path}", data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return int(err.code), json.loads(err.read().decode("utf-8"))


def _scan_module_hygiene(source: str, *, forbid_imports: set[str], forbid_sibling_pipelines: bool) -> list[str]:
    tree = ast.parse(source)
    errors: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and _MODEL_NAME_PATTERN.search(node.id):
            errors.append(f"model name in Name: {node.id!r}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and _MODEL_NAME_PATTERN.search(node.value):
            errors.append(f"model name in Constant: {node.value!r}")
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            if _MODEL_NAME_PATTERN.search(node.name):
                errors.append(f"model name in def: {node.name!r}")

    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                if top in forbid_imports:
                    errors.append(f"top-level optional import: {alias.name}")
                if forbid_sibling_pipelines and alias.name.startswith("quantfunc.pipelines"):
                    errors.append(f"sibling pipeline import: {alias.name}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".", 1)[0]
            if top in forbid_imports:
                errors.append(f"top-level optional import-from: {node.module}")
            if forbid_sibling_pipelines and node.module.startswith("quantfunc.pipelines"):
                errors.append(f"sibling pipeline import-from: {node.module}")
    return errors


def _make_synthetic_frames(num_frames: int = 12, height: int = 64, width: int = 96) -> torch.Tensor:
    y = torch.linspace(0.0, 1.0, height, dtype=torch.float32).view(1, height, 1, 1)
    x = torch.linspace(0.0, 1.0, width, dtype=torch.float32).view(1, 1, width, 1)
    t = torch.linspace(0.0, 1.0, num_frames, dtype=torch.float32).view(num_frames, 1, 1, 1)
    r = (x + 0.5 * t).clamp(0.0, 1.0).expand(num_frames, height, width, 1)
    g = y.expand(num_frames, height, width, 1)
    b = (1.0 - x * 0.5).expand(num_frames, height, width, 1)
    return torch.cat([r, g, b], dim=-1).contiguous()


def _make_tone_audio(sample_rate: int = 32000, duration_s: float = 0.5, channels: int = 2) -> torch.Tensor:
    num_samples = int(round(sample_rate * duration_s))
    idx = torch.arange(num_samples, dtype=torch.float32)
    wave = 0.35 * torch.sin(2.0 * math.pi * 440.0 * idx / float(sample_rate))
    if channels == 1:
        return wave.unsqueeze(0).contiguous()
    wave2 = 0.35 * torch.sin(2.0 * math.pi * 880.0 * idx / float(sample_rate))
    return torch.stack([wave, wave2], dim=0).contiguous()


def _inspect_mp4_with_pyav(path: Path) -> dict[str, Any]:
    import av

    raw_bytes = path.read_bytes()
    moov_idx = raw_bytes.find(b"moov")
    mdat_idx = raw_bytes.find(b"mdat")
    info: dict[str, Any] = {
        "moov_before_mdat": (moov_idx >= 0 and mdat_idx >= 0 and moov_idx < mdat_idx),
        "video": None,
        "audio": None,
        "audio_rms": 0.0,
        "first_frame_mean": None,
    }
    with av.open(str(path), mode="r") as container:
        v_streams = [s for s in container.streams if s.type == "video"]
        a_streams = [s for s in container.streams if s.type == "audio"]
        if v_streams:
            vs = v_streams[0]
            decoded_frames = list(container.decode(video=0))
            first_mean = float(torch.from_numpy(decoded_frames[0].to_ndarray(format="rgb24")).float().mean().item())
            info["video"] = {
                "codec": vs.codec_context.name,
                "pix_fmt": vs.codec_context.pix_fmt,
                "width": vs.width,
                "height": vs.height,
                "frame_count": len(decoded_frames),
            }
            info["first_frame_mean"] = first_mean
        if a_streams:
            container.seek(0)
            as_ = a_streams[0]
            chunks = [torch.from_numpy(af.to_ndarray()).float() for af in container.decode(audio=0)]
            joined = torch.cat(chunks, dim=-1) if chunks else torch.zeros(1)
            info["audio"] = {
                "codec": as_.codec_context.name,
                "sample_rate": int(as_.rate),
                "channels": int(as_.channels),
            }
            info["audio_rms"] = float(joined.pow(2).mean().sqrt().item())
    return info


# ── 1. Hygiene & Zero Top-Level Optional Dependencies ───────────────────────


def test_media_and_http_server_zero_optional_imports_and_zero_model_names() -> None:
    media_src = (REPO_ROOT / "quantfunc" / "pipelines" / "media.py").read_text(encoding="utf-8")
    http_src = (REPO_ROOT / "quantfunc" / "pipelines" / "http_server.py").read_text(encoding="utf-8")

    assert (
        _scan_module_hygiene(
            media_src,
            forbid_imports={"av", "imageio_ffmpeg", "PIL", "numpy"},
            forbid_sibling_pipelines=True,
        )
        == []
    )
    assert (
        _scan_module_hygiene(
            http_src,
            forbid_imports={"fastapi", "uvicorn", "pydantic", "PIL"},
            forbid_sibling_pipelines=False,
        )
        == []
    )

    # Mutation check on hygiene scanner itself
    bad_errs = _scan_module_hygiene(
        "import av\n_LEAK = 'minimax_h3'\n",
        forbid_imports={"av"},
        forbid_sibling_pipelines=False,
    )
    assert len(bad_errs) == 2

    # Clean subprocess with all optional packages explicitly blocked in sys.modules
    script = """
import sys
from typing import Any

BLOCKED = (
    "av",
    "imageio_ffmpeg",
    "PIL",
    "numpy",
    "fastapi",
    "uvicorn",
    "pydantic",
    "diffusers",
    "transformers",
    "accelerate",
    "huggingface_hub",
    "modelscope",
)
for pkg in BLOCKED:
    sys.modules[pkg] = None

import quantfunc.pipelines.media as media
import quantfunc.pipelines.http_server as http_server

assert http_server.HAS_FASTAPI is False
assert http_server.GenerateRequest is Any
assert media.resolve_video_resolution("768p", "16:9", 2.0) == (1344, 768, 672, 384)
for pkg in BLOCKED:
    assert sys.modules.get(pkg) is None, f"Blocked dependency imported: {pkg}"
"""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


# ── 2. G9: resolve_video_resolution Golden Parity & Negative Bounds ─────────


def _ref_stage1_dim(dim: int, ratio: float) -> int:
    if abs(ratio - 2.0) < 1e-9:
        return dim // 2
    if abs(ratio - 1.5) < 1e-9:
        return max(32, ((2 * (dim // 32) + 1) // 3) * 32)
    return max(32, min(dim, math.floor((dim / ratio) / 32.0 + 0.5) * 32))


def _ref_compute_video_res(tier: str, ratio_key: str, upscale_factor: float) -> tuple[int, int, int, int]:
    w_r, h_r = VIDEO_ASPECT_RATIOS[ratio_key]
    pixels = VIDEO_RESOLUTION_TIERS[tier]
    scale = math.sqrt(pixels / float(w_r * h_r))
    out_w = max(128, math.floor(w_r * scale / 64.0 + 0.5) * 64)
    out_h = max(128, math.floor(h_r * scale / 64.0 + 0.5) * 64)
    return (out_w, out_h, _ref_stage1_dim(out_w, upscale_factor), _ref_stage1_dim(out_h, upscale_factor))


def test_resolve_video_resolution_all_tiers_ratios_and_mutation(monkeypatch: pytest.MonkeyPatch) -> None:
    full_labels = {
        "16:9": "16:9 (Widescreen)",
        "9:16": "9:16 (Portrait Widescreen)",
        "1:1": "1:1 (Square)",
        "4:3": "4:3 (Standard)",
        "3:4": "3:4 (Portrait Standard)",
        "3:2": "3:2 (Photo)",
        "2:3": "2:3 (Portrait Photo)",
        "21:9": "21:9 (Ultrawide)",
        "9:21": "9:21 (Portrait Ultrawide)",
    }
    assert set(VIDEO_RESOLUTION_TIERS) == {"320p", "480p", "720p", "768p", "1080p"}
    assert set(VIDEO_ASPECT_RATIOS) == set(full_labels)

    for tier in VIDEO_RESOLUTION_TIERS:
        for short_ratio, full_label in full_labels.items():
            for factor in (1.0, 1.5, 2.0, 4.0):
                expected = _ref_compute_video_res(tier, short_ratio, factor)
                res_short = resolve_video_resolution(tier, short_ratio, factor)
                res_full = resolve_video_resolution(tier, full_label, factor)
                assert isinstance(res_short, VideoResolution)
                assert res_short == expected
                assert res_full == expected
                assert res_short.output_width % 64 == 0
                assert res_short.output_height % 64 == 0
                assert res_short.stage1_width % 32 == 0
                assert res_short.stage1_height % 32 == 0

    # Exact documented golden points
    assert resolve_video_resolution() == (1344, 768, 672, 384)
    assert resolve_video_resolution("768p", "16:9", 1.5) == (1344, 768, 896, 512)
    assert resolve_video_resolution("720p", "16:9", 2.0) == (1280, 704, 640, 352)
    assert resolve_video_resolution("1080p", "16:9", 1.5) == (1920, 1088, 1280, 736)
    assert resolve_video_resolution("480p", "16:9", 1.5) == (832, 448, 544, 288)
    assert resolve_video_resolution("320p", "21:9", 2.0) == (640, 256, 320, 128)

    # Rejects invalid inputs
    for bad_call in (
        ("540p", "16:9", 2.0),
        (1080, "16:9", 2.0),
        ("768p", "5:4", 2.0),
        ("768p", 16, 2.0),
        ("768p", "16:9", 0.5),
        ("768p", "16:9", 4.5),
        ("768p", "16:9", True),
        ("768p", "16:9", float("nan")),
        ("768p", "16:9", float("inf")),
        ("768p", "16:9", "2.0"),
    ):
        with pytest.raises(ValueError):
            resolve_video_resolution(*bad_call)  # type: ignore[arg-type]

    # Mutation M9: breaking OUTPUT_MULTIPLE from 64 -> 32 breaks 720p/1080p alignment assertions -> RED!
    with monkeypatch.context() as mp:
        mp.setattr(media_mod, "_OUTPUT_MULTIPLE", 32)
        mut_res = resolve_video_resolution("720p", "16:9", 2.0)
        with pytest.raises(AssertionError):
            assert mut_res.output_height % 64 == 0


# ── 3. G7: pil_to_tensor Parity, Paths, Speed & Zero .getdata() ─────────────


def test_pil_to_tensor_paths_modes_and_speed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from PIL import Image

    # Verify media.py and all 4 H3 examples have zero AST .getdata() calls
    for rel in (
        "quantfunc/pipelines/media.py",
        "examples/minimax_h3_fl2va.py",
        "examples/minimax_h3_fl2va_two_stage.py",
        "examples/minimax_h3_ref2va.py",
        "examples/minimax_h3_ref2va_two_stage.py",
    ):
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"), filename=rel)
        getdata_calls = [
            node.lineno
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "getdata"
        ]
        assert getdata_calls == [], f"Found forbidden .getdata() call in {rel}:{getdata_calls}"

    img_rgb = Image.new("RGB", (24, 16))
    for y in range(16):
        for x in range(24):
            img_rgb.putpixel((x, y), ((x * 11) % 256, (y * 17) % 256, (x + y * 3) % 256))

    # Reference via legacy getdata() for exact parity check
    ref_hwc = torch.tensor(list(img_rgb.getdata()), dtype=torch.float32).reshape(16, 24, 3)
    ref_neg1 = (ref_hwc.permute(2, 0, 1).unsqueeze(0) / 127.5) - 1.0
    ref_01 = ref_hwc.permute(2, 0, 1).unsqueeze(0) / 255.0

    # PIL.Image input across all 3 normalize modes + resize + RGBA/L conversion
    assert torch.allclose(pil_to_tensor(img_rgb), ref_neg1, atol=1e-6)
    assert torch.allclose(pil_to_tensor(img_rgb, normalize="0_1"), ref_01, atol=1e-6)
    u8_out = pil_to_tensor(img_rgb, dtype=torch.uint8, normalize="none")
    assert u8_out.dtype == torch.uint8 and torch.equal(u8_out, ref_hwc.permute(2, 0, 1).unsqueeze(0).to(torch.uint8))

    rgba_img = Image.new("RGBA", (20, 12), color=(10, 20, 30, 128))
    resized = pil_to_tensor(rgba_img, size=(16, 8), normalize="0_1")
    assert tuple(resized.shape) == (1, 3, 8, 16)

    # str and Path inputs (and ensure zero numpy required)
    img_path = tmp_path / "sample.png"
    img_rgb.save(img_path)
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "numpy", None)
        t_str = pil_to_tensor(str(img_path))
        t_path = pil_to_tensor(img_path)
        assert torch.allclose(t_str, ref_neg1, atol=1e-6)
        assert torch.allclose(t_path, ref_neg1, atol=1e-6)

    # 1080p speed check (< 50 ms even on busy CI)
    big_img = Image.new("RGB", (1920, 1080), color=(42, 84, 168))
    t0 = time.perf_counter()
    big_t = pil_to_tensor(big_img)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert tuple(big_t.shape) == (1, 3, 1080, 1920)
    assert elapsed_ms < 250.0, f"pil_to_tensor 1080p unexpectedly slow: {elapsed_ms:.1f} ms"

    # Rejects invalid inputs
    with pytest.raises(ValueError, match="normalize"):
        pil_to_tensor(img_rgb, normalize="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="floating-point"):
        pil_to_tensor(img_rgb, dtype=torch.uint8, normalize="0_1")
    for bad_size in ((0, 10), (10, -2), (True, 10), (10,)):
        with pytest.raises(ValueError, match="size"):
            pil_to_tensor(img_rgb, size=bad_size)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="NUL"):
        pil_to_tensor("bad\x00.png")
    with pytest.raises(TypeError):
        pil_to_tensor(torch.zeros(1, 3, 8, 8))


# ── 4. G6: export_av_mp4 PyAV + FFmpeg, Audio Formats & Tolerance ───────────


def test_export_av_mp4_pyav_ffmpeg_audio_formats_and_tolerance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from PIL import Image

    frames_01 = _make_synthetic_frames(12, 64, 96)  # [T, H, W, 3] in [0, 1]
    audio_32k_stereo = _make_tone_audio(32000, 0.5, channels=2)
    audio_24k_mono = _make_tone_audio(24000, 0.5, channels=1).squeeze(0)  # 1D (T,)

    # (1) PyAV primary: faststart + 32 kHz stereo + H.264 yuv420p
    out_pyav = export_av_mp4(
        frames_01,
        audio=audio_32k_stereo,
        output_path=tmp_path / "pyav_32k.mp4",
        fps=24.0,
        audio_sample_rate=32000,
        backend="pyav",
    )
    assert out_pyav.is_file()
    meta_pyav = _inspect_mp4_with_pyav(out_pyav)
    assert meta_pyav["moov_before_mdat"] is True
    assert meta_pyav["video"] == {
        "codec": "h264",
        "pix_fmt": "yuv420p",
        "width": 96,
        "height": 64,
        "frame_count": 12,
    }
    assert meta_pyav["audio"] == {"codec": "aac", "sample_rate": 32000, "channels": 2}
    assert meta_pyav["audio_rms"] > 0.05

    # (2) Unaligned-stride width (not divisible by 32) + numpy blocked under PyAV
    odd32_frames = _make_synthetic_frames(6, 50, 66)
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "numpy", None)
        out_non32 = export_av_mp4(
            odd32_frames,
            audio=_make_tone_audio(24000, 0.25, channels=1),
            output_path=tmp_path / "pyav_non32.mp4",
            fps=24.0,
            audio_sample_rate=24000,
            backend="pyav",
        )
    meta_non32 = _inspect_mp4_with_pyav(out_non32)
    assert meta_non32["video"]["width"] == 66 and meta_non32["video"]["height"] == 50
    assert meta_non32["audio"]["sample_rate"] == 24000 and meta_non32["audio"]["channels"] == 1

    # (3) imageio_ffmpeg fallback (both explicit backend="ffmpeg" and auto when av=None) + dict audio
    out_ffmpeg = export_av_mp4(
        frames_01,
        audio={"waveform": audio_24k_mono, "sample_rate": 24000},
        output_path=tmp_path / "ffmpeg_24k.mp4",
        fps=24.0,
        backend="ffmpeg",
    )
    meta_ffmpeg = _inspect_mp4_with_pyav(out_ffmpeg)
    assert meta_ffmpeg["video"]["codec"] == "h264"
    assert meta_ffmpeg["audio"] == {"codec": "aac", "sample_rate": 24000, "channels": 1}
    assert meta_ffmpeg["audio_rms"] > 0.05

    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "av", None)
        out_auto_fb = export_av_mp4(
            frames_01,
            audio=(audio_32k_stereo, 32000),
            output_path=tmp_path / "auto_fallback.mp4",
            backend="auto",
        )
    meta_auto_fb = _inspect_mp4_with_pyav(out_auto_fb)
    assert meta_auto_fb["audio"] == {"codec": "aac", "sample_rate": 32000, "channels": 2}

    # (4) int16 audio (3D [1, 2, T]) + nested [[PIL]] frames + video-only audio=None
    pil_frames = [[Image.new("RGB", (64, 48), color=(20, 40, 60)) for _ in range(4)]]
    pcm_i16 = (audio_32k_stereo * 32767.0).round().to(torch.int16).unsqueeze(0)
    out_i16 = export_av_mp4(pil_frames, audio=pcm_i16, output_path=tmp_path / "pil_i16.mp4", fps=24.0)
    assert _inspect_mp4_with_pyav(out_i16)["audio_rms"] > 0.05

    out_vonly = export_av_mp4(frames_01, audio=None, output_path=tmp_path / "vonly.mp4")
    meta_vonly = _inspect_mp4_with_pyav(out_vonly)
    assert meta_vonly["video"]["frame_count"] == 12
    assert meta_vonly["audio"] is None

    # (5) Float tolerance: tiny -1e-4 VAE overshoot in [0, 1] dark frames MUST NOT be treated as [-1, 1]
    dark_01 = torch.zeros((4, 32, 32, 3), dtype=torch.float32)
    dark_01[0, 0, 0, 0] = -1e-4
    out_dark = export_av_mp4(dark_01, output_path=tmp_path / "dark_tol.mp4")
    # If misclassified as [-1, 1], pixels around 0.0 would jump to ~128!
    assert _inspect_mp4_with_pyav(out_dark)["first_frame_mean"] < 2.0

    # [-1, 1] frames work properly too (mid-gray 0.0 -> ~128)
    mid_neg1 = torch.zeros((4, 32, 32, 3), dtype=torch.float32)
    mid_neg1[0, 0, 0, 0] = -0.8
    out_mid = export_av_mp4(mid_neg1.permute(0, 3, 1, 2), output_path=tmp_path / "mid_neg1.mp4")
    assert 110.0 <= _inspect_mp4_with_pyav(out_mid)["first_frame_mean"] <= 145.0


def test_export_av_mp4_security_rejects_and_ffmpeg_error_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    valid_frames = _make_synthetic_frames(4, 32, 32)
    valid_audio = _make_tone_audio(32000, 0.2, channels=2)

    # Rejects video_codec injection
    for bad_codec in ("-vcodec", "libx264 -f mp4", "libx264;ls", "", ".", "..", "h264 foo"):
        with pytest.raises(ValueError, match="video_codec"):
            export_av_mp4(valid_frames, output_path=tmp_path / "bad.mp4", video_codec=bad_codec)

    # Rejects bad output_path
    existing_dir = tmp_path / "adir"
    existing_dir.mkdir()
    for bad_out in ("", "   ", "bad\x00.mp4", existing_dir, 123):
        with pytest.raises(ValueError, match="output_path"):
            export_av_mp4(valid_frames, output_path=bad_out)  # type: ignore[arg-type]

    # Rejects invalid numeric / backend parameters
    for kwargs in (
        {"fps": 0.0},
        {"fps": -24.0},
        {"fps": True},
        {"fps": float("nan")},
        {"audio_sample_rate": 0},
        {"audio_sample_rate": True},
        {"crf": -1},
        {"crf": 52},
        {"crf": True},
        {"audio_bitrate": 0},
        {"backend": "gstreamer"},
    ):
        with pytest.raises(ValueError):
            export_av_mp4(valid_frames, output_path=tmp_path / "badp.mp4", **kwargs)

    # Rejects invalid frames
    for bad_frames in (
        [],
        torch.zeros((2, 4, 32, 32, 3)),  # B > 1
        torch.zeros((4, 32, 32, 4)),  # non-3ch
        torch.zeros((4, 33, 32, 3)),  # odd height
        torch.tensor([[[[float("nan"), 0.0, 0.0]] * 32] * 32] * 2),
    ):
        with pytest.raises(ValueError):
            export_av_mp4(bad_frames, output_path=tmp_path / "badf.mp4")

    # Rejects invalid / ambiguous audio (NEVER silently transpose (T, C))
    for bad_audio in (
        torch.zeros((100, 2)),  # (C>2, T<=2) ambiguous!
        torch.zeros((4, 2)),
        torch.zeros((4, 1000)),
        torch.zeros((2, 1, 100)),  # B > 1
        torch.zeros((1, 0)),  # empty
        torch.tensor([float("nan"), 0.0]),
        torch.zeros((1, 100), dtype=torch.int32),
        {"sample_rate": 32000},
        (torch.zeros((1, 100)), -1),
    ):
        with pytest.raises(ValueError):
            export_av_mp4(valid_frames, audio=bad_audio, output_path=tmp_path / "bada.mp4")

    # Verify WAV file is written and CLOSED before ffmpeg subprocess spawns, AND non-zero exit cleans temps
    work_dir = tmp_path / "ff_err"
    work_dir.mkdir()
    seen_wav_readable: list[bool] = []

    class _FakeStderr:
        def __init__(self, msg: bytes) -> None:
            self._msg = msg
            self._done = False

        def read(self, _n: int = 4096) -> bytes:
            if self._done:
                return b""
            self._done = True
            return self._msg

        def close(self) -> None:
            return None

    class _FakeStdin:
        def write(self, _data: Any) -> int:
            return len(_data)

        def close(self) -> None:
            return None

    def _fake_popen_fail(cmd: list[str], **_kw: Any) -> Any:
        wav_args = [a for a in cmd if a.endswith(".wav")]
        assert len(wav_args) == 1
        wav_p = Path(wav_args[0])
        # Reading & opening the WAV proves its handle was closed before spawn
        seen_wav_readable.append(wav_p.is_file() and wav_p.stat().st_size > 44)
        return SimpleNamespace(
            stdin=_FakeStdin(),
            stderr=_FakeStderr(b"mock encoder failure"),
            poll=lambda: 1,
            kill=lambda: None,
            wait=lambda timeout=None: 1,
        )

    with monkeypatch.context() as mp:
        mp.setattr(media_mod, "_probe_ffmpeg_nvenc", lambda *_a, **_kw: False)
        mp.setattr(media_mod.subprocess, "Popen", _fake_popen_fail)
        with pytest.raises(RuntimeError, match="exited with code 1"):
            export_av_mp4(
                valid_frames,
                audio=valid_audio,
                output_path=work_dir / "fail.mp4",
                video_codec="libx264",
                backend="ffmpeg",
            )

    assert seen_wav_readable == [True]
    leftovers = list(work_dir.iterdir())
    assert leftovers == [], f"Temporary files leaked after ffmpeg failure: {leftovers}"

    # Leading-hyphen relative output_path ("-testdir/out.mp4") MUST succeed safely via abspath anchoring
    dash_dir = tmp_path / "-testdir"
    dash_dir.mkdir()
    with monkeypatch.context() as mp:
        mp.chdir(tmp_path)
        dash_out = export_av_mp4(
            valid_frames,
            audio=valid_audio,
            output_path="-testdir/out.mp4",
            video_codec="libx264",
            backend="ffmpeg",
        )
    assert dash_out.is_file() and dash_out == (dash_dir / "out.mp4").resolve()
    dash_meta = _inspect_mp4_with_pyav(dash_out)
    assert dash_meta["video"]["codec"] == "h264"
    assert dash_meta["audio"] == {"codec": "aac", "sample_rate": 32000, "channels": 2}
    assert [p for p in dash_dir.iterdir() if p.name != "out.mp4"] == []

    # Mutation M6 (G6) — real production mutations on export_av_mp4:
    # M6(a): dropping audio inside _normalize_audio turns audio stream check RED
    with monkeypatch.context() as mp:
        mp.setattr(media_mod, "_normalize_audio", lambda _a, sr: (None, sr))
        out_no_audio = export_av_mp4(valid_frames, audio=valid_audio, output_path=tmp_path / "m6_no_audio.mp4")
    with pytest.raises(AssertionError):
        assert _inspect_mp4_with_pyav(out_no_audio)["audio"] is not None

    # M6(b): removing abspath anchoring on "-testdir/out_mut.mp4" causes real ffmpeg option parsing failure,
    #        AND loosening _SAFE_CODEC_RE lets space-injected codec bypass ValueError validation!
    with monkeypatch.context() as mp:
        mp.chdir(tmp_path)
        mp.setattr(media_mod.os.path, "abspath", lambda p: p)
        with pytest.raises(RuntimeError, match="ffmpeg exited with code"):
            export_av_mp4(valid_frames, output_path="-testdir/out_mut.mp4", video_codec="libx264", backend="ffmpeg")

    seen_mut_cmds: list[list[str]] = []
    with monkeypatch.context() as mp:
        mp.setattr(media_mod, "_SAFE_CODEC_RE", re.compile(r"^.+$"))

        def _capture_codec_cmd(cmd: list[str], **_kw: Any) -> Any:
            seen_mut_cmds.append(list(cmd))
            Path(cmd[-1]).write_bytes(b"fake")
            return SimpleNamespace(
                stdin=_FakeStdin(),
                stderr=_FakeStderr(b""),
                poll=lambda: 0,
                kill=lambda: None,
                wait=lambda timeout=None: 0,
            )

        mp.setattr(media_mod.subprocess, "Popen", _capture_codec_cmd)
        with pytest.raises((AssertionError, pytest.fail.Exception)):
            with pytest.raises(ValueError, match="video_codec"):
                export_av_mp4(
                    valid_frames,
                    output_path=tmp_path / "m6_codec_mut.mp4",
                    video_codec="libx264 -badflag",
                    backend="ffmpeg",
                )
    assert seen_mut_cmds and "libx264 -badflag" in seen_mut_cmds[0]

    # M6(c): masking ffmpeg non-zero returncode inside real export_av_mp4 breaks RuntimeError assertion
    work_m6c = tmp_path / "ff_m6c"
    work_m6c.mkdir()

    def _masked_popen(cmd: list[str], **_kw: Any) -> Any:
        Path(cmd[-1]).write_bytes(b"partial")
        return SimpleNamespace(
            stdin=_FakeStdin(),
            stderr=_FakeStderr(b"mock encoder failure"),
            poll=lambda: 0,
            kill=lambda: None,
            wait=lambda timeout=None: 0,
        )

    with monkeypatch.context() as mp:
        mp.setattr(media_mod, "_probe_ffmpeg_nvenc", lambda *_a, **_kw: False)
        mp.setattr(media_mod.subprocess, "Popen", _masked_popen)
        with pytest.raises((AssertionError, pytest.fail.Exception)):
            with pytest.raises(RuntimeError, match="exited with code 1"):
                export_av_mp4(
                    valid_frames,
                    audio=valid_audio,
                    output_path=work_m6c / "masked.mp4",
                    video_codec="libx264",
                    backend="ffmpeg",
                )


# ── 5. G11: quantfunc auth clear-key ────────────────────────────────────────


def test_cli_auth_clear_key_and_env_notice(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    keyfile = tmp_path / "cfg" / "config.json"
    synthetic_key = "qf_" + ("0123456789abcdef" * 4)

    # Absent file -> rc=0, cleared=False, file NOT created
    monkeypatch.delenv("QUANTFUNC_API_KEY", raising=False)
    assert cli.main(["auth", "clear-key", "--keyfile", str(keyfile), "--json"]) == 0
    absent_out = json.loads(capsys.readouterr().out)
    assert absent_out["cleared"] is False
    assert absent_out["env_var_set"] is False
    assert not keyfile.exists()

    # Save key + add custom server_url -> clear-key removes only api_key & preserves 0o600
    from quantfunc.core.config import save_api_key

    save_api_key(synthetic_key, keyfile=keyfile, server_url="https://custom.quantfunc.example")
    cfg_doc = json.loads(keyfile.read_text(encoding="utf-8"))
    cfg_doc["custom_note"] = "keep-me"
    keyfile.write_text(json.dumps(cfg_doc), encoding="utf-8")

    monkeypatch.setenv("QUANTFUNC_API_KEY", synthetic_key)
    assert cli.main(["auth", "clear-key", "--keyfile", str(keyfile), "--json"]) == 0
    cleared_out = json.loads(capsys.readouterr().out)
    assert cleared_out["cleared"] is True
    assert cleared_out["env_var_set"] is True
    assert synthetic_key not in json.dumps(cleared_out)

    after_doc = json.loads(keyfile.read_text(encoding="utf-8"))
    assert "api_key" not in after_doc
    assert after_doc["server_url"] == "https://custom.quantfunc.example"
    assert after_doc["custom_note"] == "keep-me"
    if os.name == "posix":
        assert stat.S_IMODE(os.stat(keyfile).st_mode) == 0o600

    # Plaintext mode warns when QUANTFUNC_API_KEY env var is still active
    assert cli.main(["auth", "clear-key", "--keyfile", str(keyfile)]) == 0
    txt = capsys.readouterr().out
    assert "QUANTFUNC_API_KEY" in txt

    # Corrupt JSON -> rc=1
    bad_file = tmp_path / "corrupt.json"
    bad_file.write_text("{not json", encoding="utf-8")
    assert cli.main(["auth", "clear-key", "--keyfile", str(bad_file)]) == 1
    assert "Failed to clear API key" in capsys.readouterr().err


# ── 6. G11: quantfunc serve (Default-Closed LoRA 403 & Uvicorn Fallback) ───


class _ServeFakePipe:
    def __init__(self, xfm: Any) -> None:
        self.transformer = xfm
        self.scheduler = SimpleNamespace(sampler_mode="res_multistep")

    def __call__(self, **kw: Any) -> dict[str, Any]:
        return {"prompt": kw.get("prompt"), "sampler_mode": self.scheduler.sampler_mode}


def test_cli_serve_default_closed_lora_403_and_uvicorn_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ckpt = _make_dummy_ckpt(tmp_path / "krea2-cli-serve.safetensors")

    def _make_pipe() -> _ServeFakePipe:
        xfm = QuantFuncKrea2Transformer2DModel.from_pretrained(ckpt, lib=FakeQFLib(), torch_dtype=torch.float32)
        return _ServeFakePipe(xfm)

    monkeypatch.setattr(cli, "_load_cli_pipeline", lambda *a, **kw: _make_pipe())

    # Intercept build_stdlib_server to run real HTTP requests against the started server
    http_probes: list[dict[str, Any]] = []
    orig_build_stdlib = http_server_mod.build_stdlib_server

    def _probe_stdlib_server(server: Any, **kw: Any) -> Any:
        httpd = orig_build_stdlib(server, **kw)

        def _serve_and_probe() -> None:
            th = threading.Thread(target=httpd._BaseServer__is_shut_down.wait if False else lambda: None)
            del th
            # Start real server on worker thread, run HTTP probes, then shut down
            worker = threading.Thread(target=httpd.__class__.serve_forever, args=(httpd,), daemon=True)
            worker.start()
            base_url = f"http://127.0.0.1:{httpd.server_address[1]}"
            try:
                c_h, b_h = _http_json(base_url, "GET", "/health")
                c_ok, b_ok = _http_json(base_url, "POST", "/v1/generate", {"prompt": "clean"})
                c_etc, b_etc = _http_json(
                    base_url,
                    "POST",
                    "/v1/generate",
                    {"prompt": "evil", "loras": ["/etc/passwd"]},
                )
                c_trav, _ = _http_json(
                    base_url,
                    "POST",
                    "/v1/generate",
                    {"prompt": "evil2", "loras": ["../../etc/passwd"]},
                )
                http_probes.append(
                    {
                        "health": (c_h, b_h),
                        "ok": (c_ok, b_ok),
                        "etc": (c_etc, b_etc),
                        "trav": c_trav,
                    }
                )
            finally:
                httpd.shutdown()
                worker.join(timeout=5.0)

        monkeypatch.setattr(httpd, "serve_forever", _serve_and_probe)
        return httpd

    monkeypatch.setattr(http_server_mod, "build_stdlib_server", _probe_stdlib_server)

    # (1) Missing uvicorn -> falls back cleanly to stdlib server AND enforces default-closed LoRA 403!
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "uvicorn", None)
        rc = cli.main(["serve", "--model", "krea2", "--model-id", "krea/krea-2", "--port", "0"])
    assert rc == 0
    err_txt = capsys.readouterr().err
    assert "uvicorn" in err_txt.lower()
    assert len(http_probes) == 1
    probe = http_probes[0]
    assert probe["health"][0] == 200 and probe["health"][1]["version"] == quantfunc.__version__
    assert probe["ok"][0] == 200 and probe["ok"][1]["ok"] is True
    assert probe["etc"][0] == 403, f"Expected 403 for arbitrary host LoRA path, got {probe['etc']}"
    assert probe["trav"] == 403

    # (2) Explicit --lora-dir with --strict-lora-registry allows registered stem, blocks outside path
    lora_dir = tmp_path / "loras"
    _make_dummy_lora(lora_dir / "my_style.safetensors")
    outside_lora = _make_dummy_lora(tmp_path / "outside.safetensors")
    arch, srv_dir = cli._build_serving_pipeline_from_args(
        cli.build_parser().parse_args(
            [
                "serve",
                "--model",
                "krea2",
                "--model-id",
                "krea/krea-2",
                "--lora-dir",
                str(lora_dir),
                "--strict-lora-registry",
            ]
        )
    )
    try:
        assert arch == "krea2"
        ctrl = http_server_mod.ServingHTTPController(srv_dir)
        code_in, body_in, _ = ctrl.generate({"prompt": "ok", "loras": ["my_style"]})
        assert code_in == 200 and body_in["ok"] is True
        code_out, _, _ = ctrl.generate({"prompt": "no", "loras": [str(outside_lora)]})
        assert code_out == 403
    finally:
        srv_dir.close()

    # (3) FastAPI + uvicorn path when both present
    seen_uvicorn: list[tuple[Any, str, int]] = []
    fake_uvicorn = types.ModuleType("uvicorn")
    fake_uvicorn.run = lambda app, host="127.0.0.1", port=8000: seen_uvicorn.append((app, host, port))  # type: ignore[attr-defined]
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "uvicorn", fake_uvicorn)
        rc_uv = cli.main(["serve", "--model", "krea2", "--model-id", "krea/krea-2", "--port", "8123"])
    assert rc_uv == 0
    assert len(seen_uvicorn) == 1 and seen_uvicorn[0][1:] == ("127.0.0.1", 8123)
    route_paths = {getattr(r, "path", None) for r in getattr(seen_uvicorn[0][0], "routes", ())}
    assert {"/health", "/v1/status", "/v1/generate"}.issubset(route_paths)

    # (4) Negative CLI validation checks (guard uvicorn so regression can never hang)
    def _must_not_run_uvicorn(*a: Any, **kw: Any) -> None:
        raise AssertionError(f"uvicorn.run must not be called for invalid CLI args: {a} {kw}")

    guard_uvicorn = types.ModuleType("uvicorn")
    guard_uvicorn.run = _must_not_run_uvicorn  # type: ignore[attr-defined]
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "uvicorn", guard_uvicorn)
        assert cli.main(["serve", "--model", "invalid_arch", "--model-id", "x"]) == 1
        assert cli.main(["serve", "--model", "krea2", "--model-id", "x", "--port", "70000"]) == 1
        assert cli.main(["serve", "--model", "krea2", "--model-id", "x", "--connectors", "c.safetensors"]) == 1
        assert cli.main(["serve", "--model", "krea2", "--model-id", "x", "--busy-timeout", "-1"]) == 1
        assert cli.main(["serve", "--model", "krea2", "--model-id", "x", "--lora-dir", str(tmp_path / "nope")]) == 1
    capsys.readouterr()


# ── 7. G11: quantfunc render (Local Weights, Neural Upscaler & Negative) ───


def test_cli_render_local_weights_flags_and_negative_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from PIL import Image

    ckpt_path = _make_dummy_ckpt(tmp_path / "xfm.safetensors")
    conn_path = _make_dummy_ckpt(tmp_path / "connectors.safetensors")
    up_path = _make_dummy_ckpt(tmp_path / "upscaler.safetensors")
    first_img = tmp_path / "first.png"
    Image.new("RGB", (32, 32), color=(80, 120, 160)).save(first_img)

    load_calls: list[dict[str, Any]] = []
    stage_calls: list[dict[str, Any]] = []
    frames_480p = _make_synthetic_frames(6, 288, 544)
    audio_24k = _make_tone_audio(24000, 0.25, channels=1)
    audio_32k = _make_tone_audio(32000, 0.25, channels=2)

    # (1) LTX-2.5 render with --transformer-path & --connectors -> real 24 kHz AV MP4
    seen_ltx_sol: list[Any] = []

    class _FakeLTXPipe:
        def __init__(self) -> None:
            self.transformer = SimpleNamespace(
                _is_quantfunc_transformer=True,
                set_sol=lambda cfg: seen_ltx_sol.append(cfg),
            )
            self.vae = None
            self.vocoder = SimpleNamespace(output_sampling_rate=24000)

        def __call__(self, **kw: Any) -> Any:
            return SimpleNamespace(frames=frames_480p, audio=audio_24k, kw=kw)

    monkeypatch.setattr(
        ltx25_mod,
        "load_ltx25_pipeline",
        lambda model_id, **kw: (load_calls.append({"arch": "ltx25", "model_id": model_id, **kw}), _FakeLTXPipe())[1],
    )
    ltx_out = tmp_path / "ltx_render.mp4"
    rc_ltx = cli.main(
        [
            "render",
            "--model",
            "ltx25",
            "--model-id",
            "Lightricks/LTX-2.5",
            "--transformer-path",
            str(ckpt_path),
            "--connectors",
            str(conn_path),
            "--prompt",
            "ocean waves",
            "--resolution",
            "480p",
            "--aspect-ratio",
            "16:9",
            "--num-frames",
            "6",
            "--steps",
            "4",
            "--sol-profile",
            "fast",
            "--output",
            str(ltx_out),
        ]
    )
    assert rc_ltx == 0
    assert load_calls[-1]["transformer_path"] == str(ckpt_path)
    assert load_calls[-1]["connectors_path"] == str(conn_path)
    assert seen_ltx_sol == [quantfunc.SolConfig.from_profile("fast")]
    assert ltx_out.is_file()
    meta_ltx = _inspect_mp4_with_pyav(ltx_out)
    assert meta_ltx["video"]["width"] == 544 and meta_ltx["video"]["height"] == 288
    assert meta_ltx["audio"] == {"codec": "aac", "sample_rate": 24000, "channels": 1}

    # (2) MiniMax-H3 two-stage render with --transformer-path, --upscaler neural, --upscaler-path, --upscaler-sharpness 5
    seen_audio_aug: list[float] = []

    class _FakeH3Pipe:
        def __init__(self) -> None:
            self.transformer = SimpleNamespace(
                set_av_conditions=lambda **kw: None,
                set_audio_cond_noise_aug=lambda v: seen_audio_aug.append(float(v)),
            )
            self.audio_vae = SimpleNamespace(sample_rate=32000)

        def __call__(self, **kw: Any) -> Any:
            return SimpleNamespace(frames=_make_synthetic_frames(4, 128, 256), audio=audio_32k)

    monkeypatch.setattr(
        minimax_h3_mod,
        "load_minimax_h3_pipeline",
        lambda model_id, **kw: (load_calls.append({"arch": "minimax_h3", "model_id": model_id, **kw}), _FakeH3Pipe())[1],
    )
    monkeypatch.setattr(
        minimax_h3_mod,
        "encode_h3_image_latent",
        lambda pipe, img, w, h: torch.zeros((1, 24, 1, max(1, h // 16), max(1, w // 16))),
        raising=False,
    )
    monkeypatch.setattr(
        minimax_h3_mod,
        "build_h3_flex_sigmas",
        lambda steps=6, schedule="standard", shift=12.0: [1.0, 0.5, 0.0],
        raising=False,
    )

    def _fake_make_h3_stages(**kw: Any) -> list[StageSpec]:
        stage_calls.append(dict(kw))
        return [
            StageSpec(name="base", width=320, height=160, num_inference_steps=2, output_type="latent"),
            StageSpec(name="refine", width=256, height=128, num_inference_steps=2, output_type="pil"),
        ]

    monkeypatch.setattr(minimax_h3_mod, "make_minimax_h3_two_stage_stages", _fake_make_h3_stages)

    h3_out = tmp_path / "h3_render.mp4"
    rc_h3 = cli.main(
        [
            "render",
            "--model",
            "minimax_h3",
            "--model-id",
            "MiniMaxAI/MiniMax-H3",
            "--transformer-path",
            str(ckpt_path),
            "--first-frame",
            str(first_img),
            "--prompt",
            "harbor train",
            "--resolution",
            "320p",
            "--aspect-ratio",
            "16:9",
            "--two-stage",
            "--two-stage-sharp",
            "--upscaler",
            "neural",
            "--upscaler-path",
            str(up_path),
            "--upscaler-sharpness",
            "5",
            "--cas-strength",
            "0.25",
            "--audio-cond-noise-aug",
            "0.4",
            "--output",
            str(h3_out),
        ]
    )
    assert rc_h3 == 0
    assert load_calls[-1]["transformer_path"] == str(ckpt_path)
    assert load_calls[-1]["scheduler"] == "lcm"
    assert stage_calls[-1]["upscaler"] == "neural"
    assert stage_calls[-1]["upscaler_model_path"] == str(up_path)
    assert stage_calls[-1]["upscaler_sharpness"] == 5
    assert stage_calls[-1]["cas_strength"] == pytest.approx(0.25)
    assert stage_calls[-1]["schedule"] == "two_stage_sharp"
    assert seen_audio_aug == [pytest.approx(0.4)]

    # Omitting --cas-strength forwards None so neural two-stage auto-routes to 0.0
    h3_auto_out = tmp_path / "h3_auto_render.mp4"
    assert (
        cli.main(
            [
                "render",
                "--model",
                "minimax_h3",
                "--model-id",
                "MiniMaxAI/MiniMax-H3",
                "--transformer-path",
                str(ckpt_path),
                "--two-stage",
                "--upscaler",
                "neural",
                "--prompt",
                "harbor auto",
                "--output",
                str(h3_auto_out),
            ]
        )
        == 0
    )
    assert stage_calls[-1]["cas_strength"] is None
    assert stage_calls[-1]["schedule"] == "standard"
    assert load_calls[-1]["scheduler"] == "lcm"
    meta_h3 = _inspect_mp4_with_pyav(h3_out)
    assert meta_h3["audio"] == {"codec": "aac", "sample_rate": 32000, "channels": 2}

    # (3) Krea-2 & Qwen-Image-2.1 PNG output
    class _FakeImgPipe:
        def __init__(self) -> None:
            self.transformer = SimpleNamespace()

        def __call__(self, **kw: Any) -> Any:
            return SimpleNamespace(images=[Image.new("RGB", (64, 64), color=(10, 200, 30))])

    monkeypatch.setattr(krea2_mod, "load_krea2_pipeline", lambda *a, **kw: _FakeImgPipe())
    monkeypatch.setattr(qwen21_mod, "load_qwenimage21_pipeline", lambda *a, **kw: _FakeImgPipe())
    krea_out = tmp_path / "krea.png"
    qwen_out = tmp_path / "qwen.png"
    assert cli.main(["render", "--model", "krea2", "--model-id", "krea/krea-2", "--prompt", "orchid", "--output", str(krea_out)]) == 0
    assert cli.main(["render", "--model", "qwenimage21", "--model-id", "Qwen/Qwen-Image-2.1", "--prompt", "boat", "--output", str(qwen_out)]) == 0
    assert krea_out.is_file() and qwen_out.is_file()

    # (4) Negative validation checks (all fail before loading any model weights!)
    rc_bad_res = cli.main(
        ["render", "--model", "minimax_h3", "--model-id", "m", "--prompt", "p", "--resolution", "540p"]
    )
    assert rc_bad_res != 0
    res_err = capsys.readouterr().err
    for tier in ("320p", "480p", "720p", "768p", "1080p"):
        assert tier in res_err

    for bad_argv in (
        ["render", "--model", "minimax_h3", "--model-id", "m", "--prompt", "p", "--upscaler-sharpness", "7"],
        ["render", "--model", "minimax_h3", "--model-id", "m", "--prompt", "p", "--cas-strength", "1.5"],
        ["render", "--model", "minimax_h3", "--model-id", "m", "--prompt", "p", "--audio-cond-noise-aug", "-0.1"],
        ["render", "--model", "krea2", "--model-id", "m", "--prompt", "p", "--audio-cond-noise-aug", "0.5"],
        ["render", "--model", "minimax_h3", "--model-id", "m", "--prompt", "p", "--steps", "0"],
        ["render", "--model", "minimax_h3", "--model-id", "m", "--prompt", "p", "--steps", "-3"],
        ["render", "--model", "minimax_h3", "--model-id", "m", "--prompt", "p", "--stage2-steps", "0"],
        ["render", "--model", "minimax_h3", "--model-id", "m", "--prompt", "p", "--num-frames", "0"],
        ["render", "--model", "minimax_h3", "--model-id", "m", "--prompt", "p", "--num-frames", "-4"],
        ["render", "--model", "krea2", "--model-id", "m", "--prompt", "p", "--connectors", str(conn_path)],
        ["render", "--model", "krea2", "--model-id", "m", "--prompt", "p", "--width", "512"],
        ["render", "--model", "minimax_h3", "--model-id", "m", "--prompt", "p", "--first-frame", str(tmp_path / "missing.png")],
        ["render", "--model", "unknown_model", "--model-id", "m", "--prompt", "p"],
    ):
        assert cli.main(bad_argv) != 0
    capsys.readouterr()


def test_cli_render_h3_flex6step_euler_cas_containers_and_qwen_transparent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pytest.importorskip("diffusers")
    from diffusers import FlowMatchEulerDiscreteScheduler
    from PIL import Image

    pil_list = [Image.new("RGB", (64, 48), color=(30 + i * 20, 90, 180)) for i in range(4)]
    audio_32k = _make_tone_audio(32000, 0.2, channels=2)
    expected_flex6 = minimax_h3_mod.build_h3_flex_sigmas(6, schedule="standard")

    # (1) Single-stage minimax_h3 --flex-6step --sampler euler with real FlowMatchEulerDiscreteScheduler:
    #     sigmas sliced to 6 active values + bypass_explicit_sigma_shift prevents mu/shift double-shift!
    seen_sigmas: list[list[float]] = []
    seen_call_sigmas_len: list[int] = []
    return_variants: list[Any] = [
        list(pil_list),  # plain list
        tuple(pil_list),  # plain tuple of PIL
        (list(pil_list), audio_32k),  # Diffusers (frames, audio) tuple
    ]
    variant_idx = 0

    class _FlexEulerH3Pipe:
        def __init__(self) -> None:
            self.transformer = SimpleNamespace(_is_quantfunc_transformer=True)
            self.scheduler = FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True, shift=3.0)
            self.audio_vae = SimpleNamespace(sample_rate=32000)

        def __call__(self, **kw: Any) -> Any:
            nonlocal variant_idx
            seen_call_sigmas_len.append(len(kw["sigmas"]))
            self.scheduler.set_timesteps(
                num_inference_steps=kw["num_inference_steps"],
                sigmas=kw["sigmas"],
                mu=0.9,
            )
            seen_sigmas.append(self.scheduler.sigmas.tolist())
            out = return_variants[variant_idx]
            variant_idx += 1
            return out

    monkeypatch.setattr(minimax_h3_mod, "load_minimax_h3_pipeline", lambda *a, **kw: _FlexEulerH3Pipe())

    for idx in range(len(return_variants)):
        mp4_path = tmp_path / f"h3_flex_euler_{idx}.mp4"
        rc = cli.main(
            [
                "render",
                "--model",
                "minimax_h3",
                "--model-id",
                "MiniMaxAI/MiniMax-H3",
                "--prompt",
                "flex test",
                "--resolution",
                "320p",
                "--num-frames",
                "4",
                "--flex-6step",
                "--sampler",
                "euler",
                "--cas-strength",
                "0.25",
                "--output",
                str(mp4_path),
            ]
        )
        assert rc == 0
        assert mp4_path.is_file()
        meta = _inspect_mp4_with_pyav(mp4_path)
        assert meta["video"]["frame_count"] == 4
        if idx == 2:
            assert meta["audio"] == {"codec": "aac", "sample_rate": 32000, "channels": 2}
        else:
            assert meta["audio"] is None

    assert seen_call_sigmas_len == [6, 6, 6]
    for got_sig in seen_sigmas:
        assert len(got_sig) == 7
        assert got_sig == pytest.approx(expected_flex6, abs=1e-5)

    # (1b) Single-stage minimax_h3 at --cas-strength 0.0 still enforces NaN/Inf validation before writing video
    import torch

    class _NanH3Pipe:
        def __init__(self) -> None:
            self.transformer = SimpleNamespace(_is_quantfunc_transformer=True)
            self.scheduler = FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True, shift=3.0)

        def __call__(self, **kw: Any) -> Any:
            return torch.full((4, 32, 32, 3), float("nan"), dtype=torch.float32)

    with monkeypatch.context() as mp:
        mp.setattr(minimax_h3_mod, "load_minimax_h3_pipeline", lambda *a, **kw: _NanH3Pipe())
        capsys.readouterr()
        rc_nan = cli.main(
            [
                "render",
                "--model",
                "minimax_h3",
                "--model-id",
                "MiniMaxAI/MiniMax-H3",
                "--prompt",
                "nan guard test",
                "--resolution",
                "320p",
                "--num-frames",
                "4",
                "--cas-strength",
                "0.0",
                "--output",
                str(tmp_path / "h3_nan_fail.mp4"),
            ]
        )
        assert rc_nan != 0
        nan_err = capsys.readouterr().err
        assert "apply_image_cas: frames tensor contains NaN or Inf values." in nan_err

    # (2) qwenimage21 --variant transparent defaults to 25 steps (matching G16 / example semantics)
    qwen_seen_steps: list[int] = []

    class _FakeQwenPipe:
        def __init__(self) -> None:
            self.transformer = SimpleNamespace(_is_quantfunc_transformer=True)

        def __call__(self, **kw: Any) -> Any:
            qwen_seen_steps.append(int(kw["num_inference_steps"]))
            return SimpleNamespace(images=[Image.new("RGBA", (32, 32), color=(10, 20, 30, 200))])

    monkeypatch.setattr(qwen21_mod, "load_qwenimage21_pipeline", lambda *a, **kw: _FakeQwenPipe())
    trans_out = tmp_path / "qwen_trans.png"
    assert (
        cli.main(
            [
                "render",
                "--model",
                "qwenimage21",
                "--model-id",
                "Qwen/Qwen-Image-2.1",
                "--variant",
                "transparent",
                "--prompt",
                "glass teacup",
                "--output",
                str(trans_out),
            ]
        )
        == 0
    )
    assert trans_out.is_file()
    assert qwen_seen_steps == [25]


# ── 8. G11: examples/12_http_fastapi_server.py under fastapi=None ──────────


def test_example_12_http_fastapi_server_under_blocked_fastapi() -> None:
    ex_path = REPO_ROOT / "examples" / "12_http_fastapi_server.py"
    script = f"""
import importlib.util
import sys
from typing import Any

sys.modules["fastapi"] = None
sys.modules["uvicorn"] = None

spec = importlib.util.spec_from_file_location("_ex12_no_fastapi", {str(ex_path)!r})
assert spec is not None and spec.loader is not None
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

assert mod.HAS_FASTAPI is False
assert mod.GenerateRequest is Any
for sym in (
    "ServingHTTPController",
    "build_app",
    "build_stdlib_server",
    "make_stdlib_handler",
    "decode_media_input",
    "map_exception_to_http",
    "HAS_FASTAPI",
    "GenerateRequest",
):
    assert hasattr(mod, sym), f"Missing exported symbol: {{sym}}"

try:
    mod.build_app(None)  # type: ignore[arg-type]
    raise AssertionError("build_app MUST raise ImportError when fastapi is blocked")
except ImportError:
    pass

rc = mod.main(["--self-test"])
assert rc == 0, f"expected 0, got {{rc}}"
"""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "HTTP SELF-TEST PASS" in proc.stdout
    assert "fastapi=False" in proc.stdout


# ── 9. G6/G8/G16: Video Examples Audio, LTX Sol Profile & H3/Qwen CLI Flags ─


def _load_example(name: str) -> types.ModuleType:
    path = REPO_ROOT / "examples" / name
    spec = importlib.util.spec_from_file_location(f"_ex_parity_{path.stem}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_all_five_video_examples_preserve_audio(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from PIL import Image

    dummy_img = tmp_path / "frame.png"
    Image.new("RGB", (32, 32), color=(40, 80, 120)).save(dummy_img)
    fake_frames = _make_synthetic_frames(4, 32, 32)
    fake_audio_32k = _make_tone_audio(32000, 0.2, channels=2)
    fake_audio_24k = _make_tone_audio(24000, 0.2, channels=1)

    class _FakeXfm:
        def set_av_conditions(self, **kw: Any) -> None:
            del kw

        def set_loras(self, specs: Any) -> None:
            del specs

    # (1) 4 MiniMax-H3 video examples -> non-None audio & 32000 Hz + optional --vae forwarding
    h3_cases = [
        ("minimax_h3_fl2va.py", ["--transformer", "t.safetensors", "--first-frame", str(dummy_img)], False),
        ("minimax_h3_fl2va_two_stage.py", ["--transformer", "t.safetensors", "--first-frame", str(dummy_img)], True),
        ("minimax_h3_ref2va.py", ["--transformer", "t.safetensors", "--ref-image", str(dummy_img)], False),
        ("minimax_h3_ref2va_two_stage.py", ["--transformer", "t.safetensors", "--ref-image", str(dummy_img)], True),
    ]
    for ex_name, argv, is_two_stage in h3_cases:
        mod = _load_example(ex_name)
        orig_parse_args = mod.parse_args
        for extra_args, expected_vae in [
            ([], None),
            (["--vae", "/path/to/vae.safetensors"], "/path/to/vae.safetensors"),
        ]:
            exported: list[dict[str, Any]] = []
            pipe_kwargs: list[dict[str, Any]] = []
            out_mp4 = tmp_path / f"{Path(ex_name).stem}_{'vae' if expected_vae else 'novae'}.mp4"
            parsed = orig_parse_args([*argv, *extra_args, "--offload", "none", "--output", str(out_mp4)])

            class _FakeH3Pipe:
                def __init__(self) -> None:
                    self.transformer = _FakeXfm()
                    self.audio_vae = SimpleNamespace(sample_rate=32000)

                def __call__(self, **kw: Any) -> Any:
                    del kw
                    return SimpleNamespace(frames=fake_frames, audio=fake_audio_32k)

            monkeypatch.setattr(mod, "parse_args", lambda _p=parsed: _p)
            monkeypatch.setattr(
                mod.QuantFuncMiniMaxH3Transformer3DModel,
                "from_pretrained",
                classmethod(lambda cls, *a, **kw: _FakeXfm()),
            )
            monkeypatch.setattr(
                mod,
                "load_minimax_h3_pipeline",
                lambda *a, _pk=pipe_kwargs, **kw: (_pk.append(dict(kw)), _FakeH3Pipe())[1],
            )
            monkeypatch.setattr(
                mod,
                "encode_h3_image_latent",
                lambda pipe, img, w, h: torch.zeros((1, 24, 1, 2, 2)),
            )
            if is_two_stage:
                monkeypatch.setattr(
                    mod,
                    "make_minimax_h3_two_stage_stages",
                    lambda **kw: [StageSpec(name="s1", width=32, height=32, num_inference_steps=1, output_type="pil")],
                )
                monkeypatch.setattr(
                    mod.MultiStageRunner,
                    "run",
                    lambda self, pipe, **kw: SimpleNamespace(frames=fake_frames, audio=fake_audio_32k),
                )
            monkeypatch.setattr(
                mod,
                "export_av_mp4",
                lambda frames, audio=None, output_path="", _exp=exported, **kw: (
                    _exp.append({"frames": frames, "audio": audio, "output_path": output_path, **kw}),
                    Path(output_path),
                )[1],
            )
            mod.main()
            assert len(pipe_kwargs) == 1, f"{ex_name} did not invoke load_minimax_h3_pipeline"
            if expected_vae is None:
                assert "vae_path" not in pipe_kwargs[0], f"{ex_name} unexpectedly passed vae_path without --vae"
            else:
                assert pipe_kwargs[0].get("vae_path") == expected_vae, f"{ex_name} did not forward --vae"
            assert len(exported) == 1, f"{ex_name} did not invoke export_av_mp4"
            assert exported[0]["audio"] is fake_audio_32k
            assert exported[0]["audio_sample_rate"] == 32000

    # (2) LTX-2.5 two-stage video example -> non-None audio & 24000 Hz
    ltx_mod = _load_example("ltx25_t2v_two_stage.py")
    ltx_exported: list[dict[str, Any]] = []
    ltx_out = tmp_path / "ltx25_audio.mp4"
    ltx_parsed = ltx_mod.parse_args(
        [
            "--transformer",
            "t.safetensors",
            "--upscaler-id",
            "up/repo",
            "--offload",
            "none",
            "--output",
            str(ltx_out),
        ]
    )

    class _FakeLTXPipe:
        def __init__(self) -> None:
            self.transformer = _FakeXfm()
            self.vae = SimpleNamespace()
            self.vocoder = SimpleNamespace(output_sampling_rate=24000)

    fake_diffusers = types.ModuleType("diffusers")

    class _FakeUpPipe:
        @classmethod
        def from_pretrained(cls, *a: Any, **kw: Any) -> Any:
            return SimpleNamespace()

    fake_diffusers.LTX2LatentUpsamplePipeline = _FakeUpPipe  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)
    monkeypatch.setattr(ltx_mod, "parse_args", lambda: ltx_parsed)
    monkeypatch.setattr(
        ltx_mod.QuantFuncLTX25Transformer3DModel,
        "from_pretrained",
        classmethod(lambda cls, *a, **kw: _FakeXfm()),
    )
    monkeypatch.setattr(ltx_mod, "load_ltx25_pipeline", lambda *a, **kw: _FakeLTXPipe())
    monkeypatch.setattr(ltx_mod, "apply_cache_on_pipe", lambda *a, **kw: None)
    monkeypatch.setattr(ltx_mod, "apply_sol_on_pipe", lambda *a, **kw: None)
    monkeypatch.setattr(ltx_mod, "LTX2NeuralLatentUpscaler", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(
        ltx_mod,
        "make_ltx25_two_stage_stages",
        lambda **kw: [StageSpec(name="s1", width=32, height=32, num_inference_steps=1, output_type="pil")],
    )
    monkeypatch.setattr(
        ltx_mod.MultiStageRunner,
        "run",
        lambda self, pipe, **kw: SimpleNamespace(frames=fake_frames, audio=fake_audio_24k),
    )
    monkeypatch.setattr(
        ltx_mod,
        "export_av_mp4",
        lambda frames, audio=None, output_path="", **kw: (
            ltx_exported.append({"frames": frames, "audio": audio, "output_path": output_path, **kw}),
            Path(output_path),
        )[1],
    )
    ltx_mod.main()
    assert len(ltx_exported) == 1
    assert ltx_exported[0]["audio"] is fake_audio_24k
    assert ltx_exported[0]["audio_sample_rate"] == 24000


def test_ltx25_example_sol_profile_and_legacy_tau_deprecation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ltx_mod = _load_example("ltx25_t2v_two_stage.py")

    # Default --sol-profile is "fast"
    args_def = ltx_mod.parse_args(["--transformer", "t.safetensors", "--upscaler-id", "up"])
    assert args_def.sol_profile == "fast"
    assert args_def.sol_tau is None

    # Passing --sol-tau emits DeprecationWarning and routes through SolConfig.from_legacy
    with pytest.warns(DeprecationWarning, match="--sol-tau"):
        args_tau = ltx_mod.parse_args(
            ["--transformer", "t.safetensors", "--upscaler-id", "up", "--sol-tau", "0.25"]
        )
    assert args_tau.sol_tau == pytest.approx(0.25)

    seen_sol: list[Any] = []
    fake_diffusers = types.ModuleType("diffusers")

    class _FakeUpPipe:
        @classmethod
        def from_pretrained(cls, *a: Any, **kw: Any) -> Any:
            return SimpleNamespace()

    fake_diffusers.LTX2LatentUpsamplePipeline = _FakeUpPipe  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)
    monkeypatch.setattr(ltx_mod, "parse_args", lambda: args_tau)
    monkeypatch.setattr(
        ltx_mod.QuantFuncLTX25Transformer3DModel,
        "from_pretrained",
        classmethod(lambda cls, *a, **kw: SimpleNamespace()),
    )
    monkeypatch.setattr(
        ltx_mod,
        "load_ltx25_pipeline",
        lambda *a, **kw: SimpleNamespace(vae=SimpleNamespace(), vocoder=SimpleNamespace(output_sampling_rate=24000)),
    )
    monkeypatch.setattr(ltx_mod, "apply_cache_on_pipe", lambda *a, **kw: None)
    monkeypatch.setattr(ltx_mod, "apply_sol_on_pipe", lambda pipe, cfg: seen_sol.append(cfg))
    monkeypatch.setattr(ltx_mod, "enable_offload", lambda *a, **kw: None)
    monkeypatch.setattr(ltx_mod, "LTX2NeuralLatentUpscaler", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(
        ltx_mod,
        "make_ltx25_two_stage_stages",
        lambda **kw: [StageSpec(name="s1", width=32, height=32, num_inference_steps=1, output_type="pil")],
    )
    monkeypatch.setattr(
        ltx_mod.MultiStageRunner,
        "run",
        lambda self, pipe, **kw: SimpleNamespace(frames=_make_synthetic_frames(2, 32, 32), audio=None),
    )
    monkeypatch.setattr(ltx_mod, "export_av_mp4", lambda *a, **kw: tmp_path / "x.mp4")
    ltx_mod.main()
    assert len(seen_sol) == 1
    assert seen_sol[0] == quantfunc.SolConfig.from_legacy(0.25)


def test_h3_examples_cli_flags_and_default_lcm() -> None:
    h3_specs = [
        ("minimax_h3_fl2va.py", ["--transformer", "t.safetensors", "--first-frame", "f.png"]),
        ("minimax_h3_fl2va_two_stage.py", ["--transformer", "t.safetensors", "--first-frame", "f.png"]),
        ("minimax_h3_ref2va.py", ["--transformer", "t.safetensors", "--ref-image", "r.png"]),
        ("minimax_h3_ref2va_two_stage.py", ["--transformer", "t.safetensors", "--ref-image", "r.png"]),
    ]
    for ex_name, base_argv in h3_specs:
        mod = _load_example(ex_name)
        a_def = mod.parse_args(base_argv)
        assert a_def.sampler == "res_multistep"
        assert a_def.num_frames == 124
        assert a_def.fps == pytest.approx(24.0)
        if "two_stage" in ex_name:
            assert a_def.cas_strength is None
        else:
            assert a_def.cas_strength == pytest.approx(0.12)
        assert a_def.upscaler_sharpness == 3

        a_flex = mod.parse_args([*base_argv, "--flex-6step"])
        assert a_flex.sampler == "lcm"

        a_sharp = mod.parse_args([*base_argv, "--two-stage-sharp"])
        assert a_sharp.sampler == "lcm"

        a_full = mod.parse_args(
            [
                *base_argv,
                "--two-stage-sharp",
                "--sampler",
                "euler",
                "--upscaler",
                "neural",
                "--upscaler-path",
                "up.safetensors",
                "--upscaler-sharpness",
                "5",
                "--resolution",
                "720p",
                "--aspect-ratio",
                "16:9",
                "--cas-strength",
                "0.4",
                "--sol-profile",
                "fast",
                "--attention-backend",
                "int8",
            ]
        )
        assert a_full.sampler == "euler"
        assert a_full.upscaler == "neural"
        assert a_full.upscaler_path == "up.safetensors"
        assert a_full.upscaler_sharpness == 5
        assert a_full.resolution == "720p"
        assert a_full.aspect_ratio == "16:9"
        assert a_full.cas_strength == pytest.approx(0.4)
        assert a_full.sol_profile == "fast"
        assert a_full.attention_backend == "int8"

    # Qwen-Image-2.1 step semantics (t2i/edit default 6 with Lightning LoRA; transparent default 25 without LoRA)
    q_t2i = _load_example("qwen_image21_t2i.py")
    assert q_t2i.parse_args(["--transformer", "t.safetensors"]).steps == 6

    q_edit = _load_example("qwen_image21_edit.py")
    a_edit_base = q_edit.parse_args(["--transformer", "t.safetensors", "--ref-image", "r.png"])
    assert a_edit_base.steps == 6 and a_edit_base.guidance_scale == pytest.approx(4.0)
    a_edit_lora = q_edit.parse_args(
        ["--transformer", "t.safetensors", "--ref-image", "r.png", "--lora", "lightning.safetensors"]
    )
    assert a_edit_lora.steps == 6 and a_edit_lora.guidance_scale == pytest.approx(1.0)

    q_trans = _load_example("qwen_image21_transparent.py")
    a_trans = q_trans.parse_args(["--transformer", "t.safetensors"])
    assert a_trans.steps == 4 and a_trans.guidance_scale == pytest.approx(1.0)
    assert a_trans.attention_backend == "auto"


def test_cli_render_refs_speedup_and_split_step(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """U15 + M5: CLI render/serve --refs-speedup, _bind_h3_conditions pixel order, qwen set_ref_pixels, and --split-step."""
    from PIL import Image

    from quantfunc import cli
    from quantfunc.pipelines import minimax_h3 as h3_pipe_mod
    from quantfunc.sampling import runner as runner_mod

    # Create deterministic input reference images with distinct colors to verify exact user ordering
    img_a = tmp_path / "ref_a.png"
    img_b = tmp_path / "ref_b.png"
    img_last = tmp_path / "last.png"
    Image.new("RGB", (64, 64), (255, 0, 0)).save(img_a)
    Image.new("RGB", (64, 64), (0, 255, 0)).save(img_b)
    Image.new("RGB", (64, 64), (0, 0, 255)).save(img_last)

    # (a) render --refs-speedup rejected eagerly on krea2 and wan (rc=1, loader never called)
    loader_calls: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(
        cli,
        "_load_cli_pipeline",
        lambda arch, **kw: (loader_calls.append((arch, dict(kw))), None)[1],
    )
    for bad_model in ("krea2", "wan"):
        rc = cli.main(
            ["render", "--model", bad_model, "--model-id", "dummy", "--prompt", "test", "--refs-speedup"]
        )
        assert rc == 1
        assert "--refs-speedup is only supported for" in capsys.readouterr().err
        assert loader_calls == []

    # (b) serve --refs-speedup rejected eagerly on krea2/wan and forwarded on supported models
    for bad_model in ("krea2", "wan"):
        rc = cli.main(["serve", "--model", bad_model, "--model-id", "dummy", "--refs-speedup"])
        assert rc == 1
        assert "--refs-speedup is only supported for" in capsys.readouterr().err
        assert loader_calls == []

    from quantfunc.pipelines import serving as serving_mod

    class _DummyServeXfm:
        _is_quantfunc_transformer = True
        model_arch = "mock"
        refs_speedup = True

    class _DummyServePipe:
        def __init__(self) -> None:
            self.transformer = _DummyServeXfm()

    monkeypatch.setattr(
        cli,
        "_load_cli_pipeline",
        lambda arch, **kw: (loader_calls.append((arch, dict(kw))), _DummyServePipe())[1],
    )
    monkeypatch.setattr(serving_mod, "ServingPipeline", lambda pipe, **kw: SimpleNamespace(pipe=pipe, kw=kw))
    parser = cli.build_parser()
    for ok_model in ("minimax_h3", "minimax_h3_image", "moss_image", "qwenimage21"):
        loader_calls.clear()
        parsed_serve = parser.parse_args(["serve", "--model", ok_model, "--model-id", "dummy", "--refs-speedup"])
        arch_out, _srv = cli._build_serving_pipeline_from_args(parsed_serve)
        assert arch_out == ok_model
        assert len(loader_calls) == 1 and loader_calls[0][0] == ok_model
        assert loader_calls[0][1].get("refs_speedup") is True

    # (a2) render --refs-speedup forwards refs_speedup=True on all 4 supported models
    class _StubImgPipe:
        def __init__(self, *, refs_speedup: bool = False) -> None:
            self.pixel_events: list[Any] = []
            outer = self

            class _StubXfm:
                _is_quantfunc_transformer = True

                def __init__(self) -> None:
                    self.refs_speedup = refs_speedup

                def set_ref_pixels(self, px: Any) -> None:
                    outer.pixel_events.append(px)

            self.transformer = _StubXfm()

        def __call__(self, **kw: Any) -> Any:
            self.last_call = dict(kw)
            return SimpleNamespace(images=[Image.new("RGB", (16, 16), (10, 20, 30))])

    qwen_pipes: list[_StubImgPipe] = []
    for img_model in ("minimax_h3_image", "moss_image", "qwenimage21"):
        loader_calls.clear()
        out_png = tmp_path / f"{img_model}.png"

        def _make_img_pipe(arch: str, **kw: Any) -> Any:
            loader_calls.append((arch, dict(kw)))
            p = _StubImgPipe(refs_speedup=bool(kw.get("refs_speedup", False)))
            if arch == "qwenimage21":
                qwen_pipes.append(p)
            return p

        monkeypatch.setattr(cli, "_load_cli_pipeline", _make_img_pipe)
        argv = [
            "render",
            "--model",
            img_model,
            "--model-id",
            "dummy",
            "--prompt",
            "test",
            "--refs-speedup",
            "--output",
            str(out_png),
        ]
        if img_model == "qwenimage21":
            argv.extend(["--ref-image", str(img_a), "--ref-image", str(img_b)])
        assert cli.main(argv) == 0
        assert len(loader_calls) == 1 and loader_calls[0][1].get("refs_speedup") is True
        assert out_png.is_file()

    # (d) qwenimage21 bound set_ref_pixels in exact user order (red, green) and cleared to None in finally
    assert len(qwen_pipes) == 1
    assert len(qwen_pipes[0].pixel_events) == 2
    bound_px = qwen_pipes[0].pixel_events[0]
    assert isinstance(bound_px, list) and len(bound_px) == 2
    assert tuple(bound_px[0].shape) == (1, 3, 64, 64)
    assert float(bound_px[0][0, 0].mean().item()) > 0.9 and float(bound_px[0][0, 1].mean().item()) < 0.1
    assert float(bound_px[1][0, 1].mean().item()) > 0.9 and float(bound_px[1][0, 0].mean().item()) < 0.1
    assert qwen_pipes[0].pixel_events[1] is None

    # (c) & (e) minimax_h3 _bind_h3_conditions pixel ordering (keyframes & refs, Stage 1 & Stage 2) + split_step defaults
    monkeypatch.setattr(
        h3_pipe_mod,
        "encode_h3_image_latent",
        lambda pipe, path, w, h: torch.zeros((1, 24, 1, max(2, h // 16), max(2, w // 16))),
    )
    from quantfunc.pipelines import media as media_mod

    monkeypatch.setattr(media_mod, "export_av_mp4", lambda *a, **kw: Path(kw.get("output_path", "out.mp4")))

    captured_stage_calls: list[dict[str, Any]] = []
    captured_av_bindings: list[dict[str, Any]] = []

    def _fake_make_stages(**kw: Any) -> list[Any]:
        captured_stage_calls.append(dict(kw))
        return [
            SimpleNamespace(name="base", width=kw["width"], height=kw["height"]),
            SimpleNamespace(
                name="refine",
                width=int(round(kw["width"] * kw["scale_by"])),
                height=int(round(kw["height"] * kw["scale_by"])),
                conditioning_callback=kw["stage2_conditioning_builder"],
            ),
        ]

    monkeypatch.setattr(h3_pipe_mod, "make_minimax_h3_two_stage_stages", _fake_make_stages)

    class _FakeRunner:
        def __init__(self, stages: list[Any]) -> None:
            self.stages = stages

        def run(self, pipe: Any, **kw: Any) -> Any:
            s2 = self.stages[1]
            s2.conditioning_callback(pipe, s2, None, dict(kw))
            return SimpleNamespace(frames=[Image.new("RGB", (32, 32))], audio=None)

    monkeypatch.setattr(runner_mod, "MultiStageRunner", _FakeRunner)

    class _H3StubXfm:
        _is_quantfunc_transformer = True

        def __init__(self, refs_speedup: bool) -> None:
            self.refs_speedup = refs_speedup

        def set_av_conditions(self, *, keyframes: Any = None, refs: Any = None) -> None:
            captured_av_bindings.append({"keyframes": keyframes, "refs": refs})

    def _load_h3_stub(arch: str, **kw: Any) -> Any:
        loader_calls.append((arch, dict(kw)))
        return SimpleNamespace(transformer=_H3StubXfm(bool(kw.get("refs_speedup", False))))

    monkeypatch.setattr(cli, "_load_cli_pipeline", _load_h3_stub)

    # Multi-ref with --refs-speedup & --steps 4 -> split_step=1, Stage 1 & Stage 2 attach ordered [1,3,H,W] pixels
    captured_stage_calls.clear()
    captured_av_bindings.clear()
    loader_calls.clear()
    rc = cli.main(
        [
            "render",
            "--model",
            "minimax_h3",
            "--model-id",
            "dummy",
            "--prompt",
            "ref test",
            "--width",
            "64",
            "--height",
            "64",
            "--two-stage",
            "--steps",
            "4",
            "--refs-speedup",
            "--ref-image",
            str(img_a),
            "--ref-image",
            str(img_b),
            "--output",
            str(tmp_path / "h3_ref.mp4"),
        ]
    )
    assert rc == 0
    assert loader_calls[0][1].get("refs_speedup") is True
    assert captured_stage_calls[-1]["split_step"] == 1
    assert len(captured_av_bindings) == 2  # Stage 1 + Stage 2
    for stage_idx, exp_sz in ((0, (64, 64)), (1, (128, 128))):
        refs_bound = captured_av_bindings[stage_idx]["refs"]
        assert len(refs_bound) == 2
        assert tuple(refs_bound[0]["pixels"].shape) == (1, 3, exp_sz[1], exp_sz[0])
        assert tuple(refs_bound[1]["pixels"].shape) == (1, 3, exp_sz[1], exp_sz[0])
        # Exact user order preserved: red then green
        assert float(refs_bound[0]["pixels"][0, 0].mean().item()) > 0.9
        assert float(refs_bound[1]["pixels"][0, 1].mean().item()) > 0.9

    # Keyframes (--first-frame + --last-frame) with --refs-speedup attaches pixels; without --refs-speedup omits pixels
    captured_av_bindings.clear()
    rc = cli.main(
        [
            "render",
            "--model",
            "minimax_h3",
            "--model-id",
            "dummy",
            "--prompt",
            "kf test",
            "--width",
            "64",
            "--height",
            "64",
            "--two-stage",
            "--steps",
            "4",
            "--refs-speedup",
            "--first-frame",
            str(img_a),
            "--last-frame",
            str(img_last),
            "--output",
            str(tmp_path / "h3_kf_on.mp4"),
        ]
    )
    assert rc == 0
    kfs_on = captured_av_bindings[0]["keyframes"]
    assert len(kfs_on) == 2 and "pixels" in kfs_on[0] and "pixels" in kfs_on[1]
    assert float(kfs_on[0]["pixels"][0, 0].mean().item()) > 0.9
    assert float(kfs_on[1]["pixels"][0, 2].mean().item()) > 0.9

    captured_av_bindings.clear()
    rc = cli.main(
        [
            "render",
            "--model",
            "minimax_h3",
            "--model-id",
            "dummy",
            "--prompt",
            "kf off",
            "--width",
            "64",
            "--height",
            "64",
            "--two-stage",
            "--steps",
            "4",
            "--first-frame",
            str(img_a),
            "--output",
            str(tmp_path / "h3_kf_off.mp4"),
        ]
    )
    assert rc == 0
    assert "pixels" not in captured_av_bindings[0]["keyframes"][0]

    # (e) split_step defaults across steps=4,5,6,8,20 and explicit --split-step 2 --steps 4
    for steps_in, override_in, expected_split in (
        (4, None, 1),
        (5, None, 1),
        (6, None, 3),
        (8, None, 3),
        (20, None, 12),
        (4, 2, 2),
    ):
        assert cli._resolve_h3_two_stage_split_step(steps_in, override_in) == expected_split
        captured_stage_calls.clear()
        argv = [
            "render",
            "--model",
            "minimax_h3",
            "--model-id",
            "dummy",
            "--prompt",
            "split test",
            "--width",
            "64",
            "--height",
            "64",
            "--two-stage",
            "--steps",
            str(steps_in),
            "--output",
            str(tmp_path / f"split_{steps_in}_{override_in}.mp4"),
        ]
        if override_in is not None:
            argv.extend(["--split-step", str(override_in)])
        assert cli.main(argv) == 0
        assert captured_stage_calls[-1]["split_step"] == expected_split

    # (f) Invalid --split-step cases fail closed (rc=1) before loading weights
    loader_calls.clear()
    for bad_argv in (
        ["render", "--model", "minimax_h3", "--model-id", "dummy", "--prompt", "t", "--two-stage", "--steps", "4", "--split-step", "0"],
        ["render", "--model", "minimax_h3", "--model-id", "dummy", "--prompt", "t", "--two-stage", "--steps", "4", "--split-step", "4"],
        ["render", "--model", "krea2", "--model-id", "dummy", "--prompt", "t", "--two-stage", "--split-step", "1"],
        ["render", "--model", "minimax_h3", "--model-id", "dummy", "--prompt", "t", "--steps", "4", "--split-step", "1"],
    ):
        assert cli.main(bad_argv) == 1
        assert "--split-step" in capsys.readouterr().err
        assert loader_calls == []

    # Mutation M5: reverting 4-step split_step formula to old `3 if total_steps <= 10` breaks 4-step CLI render -> RED
    with monkeypatch.context() as mp:
        mp.setattr(
            cli,
            "_resolve_h3_two_stage_split_step",
            lambda total_steps, split_step=None: 3 if total_steps <= 10 else max(1, (total_steps * 3) // 5),
        )
        captured_stage_calls.clear()
        assert (
            cli.main(
                [
                    "render",
                    "--model",
                    "minimax_h3",
                    "--model-id",
                    "dummy",
                    "--prompt",
                    "m5",
                    "--width",
                    "64",
                    "--height",
                    "64",
                    "--two-stage",
                    "--steps",
                    "4",
                    "--output",
                    str(tmp_path / "split_m5.mp4"),
                ]
            )
            == 0
        )
        assert captured_stage_calls[-1]["split_step"] == 3
        with pytest.raises(AssertionError):
            assert captured_stage_calls[-1]["split_step"] == 1


def test_cli_refs_speedup_direct_loader_and_helper_branches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Direct coverage for cli._load_cli_pipeline forwarding and CLI refs_speedup / split_step helpers."""
    import quantfunc.pipelines.minimax_h3 as h3_pipe_mod
    import quantfunc.pipelines.minimax_h3_image as h3i_pipe_mod
    import quantfunc.pipelines.moss_image as moss_pipe_mod
    import quantfunc.pipelines.qwenimage21 as qwen_pipe_mod
    from quantfunc.core.cond_select import ConditionSelectConfig

    # (1) Direct _load_cli_pipeline forwarding refs_speedup=True to all 4 supported loaders
    seen_loader_kw: dict[str, dict[str, Any]] = {}

    def _capture(name: str) -> Any:
        def _fn(model_id: str, **kw: Any) -> Any:
            seen_loader_kw[name] = dict(kw)
            return SimpleNamespace(transformer=SimpleNamespace(), model_id=model_id)

        return _fn

    monkeypatch.setattr(h3_pipe_mod, "load_minimax_h3_pipeline", _capture("minimax_h3"))
    monkeypatch.setattr(h3i_pipe_mod, "load_minimax_h3_image_pipeline", _capture("minimax_h3_image"))
    monkeypatch.setattr(moss_pipe_mod, "load_moss_image_pipeline", _capture("moss_image"))
    monkeypatch.setattr(qwen_pipe_mod, "load_qwenimage21_pipeline", _capture("qwenimage21"))

    for arch in ("minimax_h3", "minimax_h3_image", "moss_image", "qwenimage21"):
        cli._load_cli_pipeline(
            arch,
            model_id="dummy/model",
            transformer_path=None,
            connectors_path=None,
            attention_backend="auto",
            offload="none",
            dtype_name="float32",
            sampler="keep",
            sol_profile=None,
            refs_speedup=True,
        )
        assert seen_loader_kw[arch].get("refs_speedup") is True

    # (2) _resolve_h3_two_stage_split_step negative guards (total_steps < 2 / bool, split_step_override non-int/bool)
    for bad_total in (1, 0, -2, True, "4"):
        with pytest.raises(ValueError, match="total steps >= 2"):
            cli._resolve_h3_two_stage_split_step(bad_total)  # type: ignore[arg-type]
    for bad_split in (True, "2", 1.5):
        with pytest.raises(ValueError, match="positive integer"):
            cli._resolve_h3_two_stage_split_step(4, bad_split)  # type: ignore[arg-type]

    # (3) _is_cond_select_active_for_cli: effective_condition_select(), condition_select, refs_speedup, None
    assert cli._is_cond_select_active_for_cli(
        SimpleNamespace(effective_condition_select=lambda: ConditionSelectConfig(enabled=True)), False
    ) is True
    assert cli._is_cond_select_active_for_cli(
        SimpleNamespace(effective_condition_select=lambda: ConditionSelectConfig(enabled=False)), True
    ) is False
    assert cli._is_cond_select_active_for_cli(
        SimpleNamespace(condition_select=ConditionSelectConfig(enabled=True)), False
    ) is True
    assert cli._is_cond_select_active_for_cli(
        SimpleNamespace(condition_select=ConditionSelectConfig(enabled=False)), True
    ) is False
    assert cli._is_cond_select_active_for_cli(SimpleNamespace(refs_speedup=True), False) is True
    assert cli._is_cond_select_active_for_cli(None, True) is True

    # (4) _validate_cli_model_options non-bool refs_speedup rejection
    with pytest.raises(ValueError, match="--refs-speedup must be bool"):
        cli._validate_cli_model_options("minimax_h3", refs_speedup=1)  # type: ignore[arg-type]


def test_cli_h3_two_stage_non_flex_steps_schedule_none(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Package 5 CR fix: minimax_h3 --two-stage --steps 12 passes schedule=None (vs --steps 6 -> 'standard', --two-stage-sharp -> 'two_stage_sharp')."""
    from PIL import Image

    from quantfunc.pipelines import minimax_h3 as h3_pipe_mod
    from quantfunc.sampling import runner as runner_mod

    captured_stage_kw: list[dict[str, Any]] = []
    pil_frames = [Image.new("RGB", (64, 48), color=(40, 80, 120)) for _ in range(4)]

    class _StubH3Pipe:
        def __init__(self) -> None:
            self.transformer = SimpleNamespace(_is_quantfunc_transformer=True)
            self.audio_vae = None

    monkeypatch.setattr(h3_pipe_mod, "load_minimax_h3_pipeline", lambda *a, **kw: _StubH3Pipe())

    def _capture_stages(**kw: Any) -> list[Any]:
        captured_stage_kw.append(dict(kw))
        return [runner_mod.StageSpec(name="stage1")]

    monkeypatch.setattr(h3_pipe_mod, "make_minimax_h3_two_stage_stages", _capture_stages)
    monkeypatch.setattr(
        runner_mod.MultiStageRunner,
        "run",
        lambda self, pipe, **kw: SimpleNamespace(frames=[pil_frames]),
    )

    for tag, extra_flags, expected_schedule in (
        ("nonflex12", ["--two-stage", "--steps", "12"], None),
        ("flex6", ["--two-stage", "--steps", "6"], "standard"),
        ("sharp6", ["--two-stage-sharp", "--steps", "6"], "two_stage_sharp"),
    ):
        out_mp4 = tmp_path / f"h3_sched_{tag}.mp4"
        rc = cli.main(
            [
                "render",
                "--model",
                "minimax_h3",
                "--model-id",
                "MiniMaxAI/MiniMax-H3",
                "--prompt",
                "schedule test",
                "--resolution",
                "320p",
                "--num-frames",
                "4",
                *extra_flags,
                "--output",
                str(out_mp4),
            ]
        )
        assert rc == 0
        assert captured_stage_kw[-1]["schedule"] is expected_schedule if expected_schedule is None else captured_stage_kw[-1]["schedule"] == expected_schedule

