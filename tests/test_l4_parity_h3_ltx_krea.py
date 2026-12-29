"""Track B L4 unit & mutation tests: H3 neural upscaler, Flex sigmas, H3 VAE encode, LTX-2.5 guard/sigmas, Krea-2 defaults."""

from __future__ import annotations

import copy
import json
import math
import os
import struct
import sys
import types
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

import quantfunc.pipelines.h3_upscaler as h3_up_mod
import quantfunc.pipelines.ltx25 as ltx25_mod
import quantfunc.pipelines.minimax_h3 as minimax_h3_mod
from quantfunc.accelerate.hooks import attach_session_hooks
from quantfunc.core.config import default_cache_dir
from quantfunc.pipelines._common import finalize_pipeline_load
from quantfunc.pipelines.h3_upscaler import (
    DEFAULT_H3_UPSCALER_FILENAME,
    DEFAULT_H3_UPSCALER_REPO,
    DEFAULT_H3_UPSCALER_SUBFOLDER,
    H3_LATENTS_MEAN,
    H3_LATENTS_STD,
    MiniMaxH3NeuralLatentUpscaler,
    clear_h3_upscaler_cache,
    resolve_h3_upscaler_path,
)
from quantfunc.pipelines.krea2 import make_krea2_two_stage_stages
from quantfunc.pipelines.ltx25 import (
    LTX25_STAGE1_DISTILLED_SIGMAS,
    LTX25_STAGE2_SIGMAS,
    ensure_deterministic_scheduler,
    load_ltx25_pipeline,
    make_ltx25_two_stage_stages,
)
from quantfunc.pipelines.minimax_h3 import (
    H3_FLEX_SCHEDULES,
    H3_FLEX_STEP_CHOICES,
    build_h3_flex_sigmas,
    encode_h3_image_latent,
    make_minimax_h3_two_stage_stages,
)
from quantfunc.sampling.bundle import LatentBundle
from quantfunc.sampling.lcm import FlowMatchLCMScheduler
from quantfunc.sampling.postprocess import apply_image_cas
from quantfunc.sampling.res_multistep import FlowMatchResMultistepScheduler
from quantfunc.sampling.runner import MultiStageRunner
from quantfunc.sampling.upscalers import InterpolateLatentUpscaler, LatentUpscaler

# ── Synthetic LBH 2D v1 Safetensors Checkpoint Builder ──────────────────────


def _build_tiny_h3_upscaler_ckpt(
    path: Path,
    *,
    in_channels: int = 24,
    channels: int = 32,
    in_blocks: int = 1,
    out_blocks: int = 1,
    embed_dim: int = 16,
    num_frequencies: int = 16,
    tier_dim: int = 32,
    temporal_every: int = 2,
    temporal_kernel: int = 3,
    key_prefix: str = "",
    dtype: torch.dtype = torch.float32,
    seed: int = 7,
) -> tuple[Path, Any]:
    safetensors_torch = pytest.importorskip("safetensors.torch")
    nn_classes = h3_up_mod._ensure_nn_classes()
    torch.manual_seed(seed)
    model = nn_classes["VideoLatentResizer"](
        in_channels=in_channels,
        in_blocks=in_blocks,
        out_blocks=out_blocks,
        channels=channels,
        embed_dim=embed_dim,
        num_frequencies=num_frequencies,
        tier_dim=tier_dim,
        temporal_every=temporal_every,
        temporal_kernel=temporal_kernel,
    )
    # Give zero-initialized layers small non-zero weights so sharpness/temporal/norm differences are unmistakable!
    with torch.no_grad():
        for name, param in model.named_parameters():
            param.copy_(torch.randn_like(param) * 0.05)
            if "bias" in name:
                param.copy_(torch.randn_like(param) * 0.02)
    sd = {f"{key_prefix}{k}": v.detach().to(dtype=dtype).contiguous() for k, v in model.state_dict().items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    safetensors_torch.save_file(sd, str(path))
    return path, model.eval()


# ── Row 1 & Mutation M1: Forward, 24ch norm, 1-based sharpness, audio, CPU fp32 ──


def test_h3_neural_upscaler_forward_norm_sharpness_and_audio(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_h3_upscaler_cache()
    ckpt, ref_model = _build_tiny_h3_upscaler_ckpt(tmp_path / "tiny_h3_up.safetensors")

    x = torch.randn(1, 24, 4, 4, 4, generator=torch.Generator().manual_seed(12), dtype=torch.float32)
    audio = torch.randn(1, 8, 12, 16, generator=torch.Generator().manual_seed(13), dtype=torch.float32)
    audio_copy = audio.clone()
    bundle = LatentBundle(video_or_image=x, audio=audio)

    up1 = MiniMaxH3NeuralLatentUpscaler(ckpt, sharpness=1)
    up6 = MiniMaxH3NeuralLatentUpscaler(ckpt, sharpness=6)
    assert isinstance(up1, LatentUpscaler)

    out1 = up1(bundle, target_height=128, target_width=128)
    out6 = up6(bundle, target_height=128, target_width=128)

    assert tuple(out1.video_or_image.shape) == (1, 24, 4, 8, 8)
    assert out1.audio is audio
    assert torch.equal(out1.audio, audio_copy)
    assert up1._last_compute_dtype == torch.float32

    # Manual reference matching 24ch norm + 1-based tier (model internally does t - 1.0) + denorm
    mean_t = torch.tensor(H3_LATENTS_MEAN, dtype=torch.float32).view(1, 24, 1, 1, 1)
    std_t = torch.tensor(H3_LATENTS_STD, dtype=torch.float32).view(1, 24, 1, 1, 1)
    with torch.no_grad():
        ref1 = ref_model((x - mean_t) / std_t, target_hw=(8, 8), tier=1.0) * std_t + mean_t
        ref6 = ref_model((x - mean_t) / std_t, target_hw=(8, 8), tier=6.0) * std_t + mean_t

    assert (out1.video_or_image - ref1).abs().max().item() < 1e-5
    assert (out6.video_or_image - ref6).abs().max().item() < 1e-5
    # Verify 1-based sharpness genuinely affects output
    assert (out1.video_or_image - out6.video_or_image).abs().max().item() > 1e-4

    # Verify FourierScaleEmbedding2D subtracts 1.0 internally (sharpness=1 -> t-1=0.0, sharpness=6 -> 5.0)
    with torch.no_grad():
        emb1 = ref_model.resizer.embed(2.0, 2.0, tier=1.0)
        emb_none = ref_model.resizer.embed(2.0, 2.0, tier=None)
        assert torch.allclose(emb1, emb_none, atol=1e-6)  # None defaults to t=1 -> t-1=0.0!

    # Mutation arm M1(a): mutating real MiniMaxH3NeuralLatentUpscaler to pass pre-decremented tier
    # (double -1: sharpness - 1) MUST fail parity
    orig_load_cached = h3_up_mod._load_cached_upscaler
    with monkeypatch.context() as mp:
        def _mut_double_sub_load(*a: Any, **kw: Any) -> Any:
            real_m = orig_load_cached(*a, **kw)
            orig_fwd = real_m.forward
            mp.setattr(
                real_m,
                "forward",
                lambda x_in, *fa, tier=None, **fkw: orig_fwd(
                    x_in, *fa, tier=(None if tier is None else float(tier) - 1.0), **fkw
                ),
            )
            return real_m

        mp.setattr(h3_up_mod, "_load_cached_upscaler", _mut_double_sub_load)
        mut_double_sub = up1(bundle, target_height=128, target_width=128)
    with pytest.raises(AssertionError):
        assert (mut_double_sub.video_or_image - ref1).abs().max().item() < 1e-5

    # Mutation arm M1(b): mutating production H3_LATENTS_MEAN/STD to identity (skipping norm/denorm)
    # inside real MiniMaxH3NeuralLatentUpscaler MUST fail parity
    with monkeypatch.context() as mp:
        mp.setattr(h3_up_mod, "H3_LATENTS_MEAN", (0.0,) * 24)
        mp.setattr(h3_up_mod, "H3_LATENTS_STD", (1.0,) * 24)
        up_no_norm = MiniMaxH3NeuralLatentUpscaler(ckpt, sharpness=1)
        mut_no_norm = up_no_norm(bundle, target_height=128, target_width=128)
    with pytest.raises(AssertionError):
        assert (mut_no_norm.video_or_image - ref1).abs().max().item() < 1e-5

    clear_h3_upscaler_cache()


# ── Row 2: Chunking (F=70), upscaler. prefix, FP8->FP16, tier_dim=0, cache ──


def test_h3_neural_upscaler_chunking_prefix_fp8_tier0_and_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_h3_upscaler_cache()
    ckpt_plain, _ = _build_tiny_h3_upscaler_ckpt(tmp_path / "plain.safetensors", seed=21)
    ckpt_prefixed, _ = _build_tiny_h3_upscaler_ckpt(
        tmp_path / "prefixed.safetensors", key_prefix="upscaler.", seed=21
    )
    ckpt_tier0, _ = _build_tiny_h3_upscaler_ckpt(
        tmp_path / "tier0.safetensors", num_frequencies=4, tier_dim=0, seed=22
    )

    # (1) Temporal chunking (F=70, chunk_frames=32) matches unchunked full forward (exact RF overlap)
    x_long = torch.randn(1, 24, 70, 4, 4, generator=torch.Generator().manual_seed(30))
    b_long = LatentBundle(video_or_image=x_long)
    up_chunk = MiniMaxH3NeuralLatentUpscaler(ckpt_plain, sharpness=3, chunk_frames=32, enable_chunking=True)
    up_full = MiniMaxH3NeuralLatentUpscaler(ckpt_plain, sharpness=3, enable_chunking=False)
    out_chunk = up_chunk(b_long, target_height=128, target_width=128).video_or_image
    out_full = up_full(b_long, target_height=128, target_width=128).video_or_image
    assert tuple(out_chunk.shape) == (1, 24, 70, 8, 8)
    assert torch.isfinite(out_chunk).all()
    assert (out_chunk - out_full).abs().max().item() < 1e-5

    # (2) 'upscaler.' key prefix stripped and produces bit-equivalent result
    x_small = x_long[:, :, :4]
    out_plain = MiniMaxH3NeuralLatentUpscaler(ckpt_plain, sharpness=3)(
        LatentBundle(video_or_image=x_small), target_height=128, target_width=128
    ).video_or_image
    out_prefixed = MiniMaxH3NeuralLatentUpscaler(ckpt_prefixed, sharpness=3)(
        LatentBundle(video_or_image=x_small), target_height=128, target_width=128
    ).video_or_image
    assert (out_plain - out_prefixed).abs().max().item() < 1e-6

    # (3) FP8 checkpoint -> FP16 -> compute_dtype loads cleanly
    fp8_dt = getattr(torch, "float8_e4m3fn", None)
    if fp8_dt is not None:
        ckpt_fp8, _ = _build_tiny_h3_upscaler_ckpt(
            tmp_path / "fp8_up.safetensors", dtype=fp8_dt, seed=23
        )
        out_fp8 = MiniMaxH3NeuralLatentUpscaler(ckpt_fp8, sharpness=2)(
            LatentBundle(video_or_image=x_small), target_height=128, target_width=128
        ).video_or_image
        assert tuple(out_fp8.shape) == (1, 24, 4, 8, 8) and torch.isfinite(out_fp8).all()

    # (4) tier_dim=0 checkpoint loads strictly and executes cleanly
    out_t0 = MiniMaxH3NeuralLatentUpscaler(ckpt_tier0, sharpness=4)(
        LatentBundle(video_or_image=x_small), target_height=128, target_width=128
    ).video_or_image
    assert tuple(out_t0.shape) == (1, 24, 4, 8, 8) and torch.isfinite(out_t0).all()

    # (5) Single-slot CPU cache hit count & clear_h3_upscaler_cache()
    clear_h3_upscaler_cache()
    header_reads = 0
    orig_read_hdr = h3_up_mod._read_safetensors_header

    def _spy_read_hdr(p: str):
        nonlocal header_reads
        header_reads += 1
        return orig_read_hdr(p)

    monkeypatch.setattr(h3_up_mod, "_read_safetensors_header", _spy_read_hdr)
    up_c = MiniMaxH3NeuralLatentUpscaler(ckpt_plain, sharpness=3)
    up_c(LatentBundle(video_or_image=x_small), target_height=128, target_width=128)
    assert header_reads == 1
    up_c(LatentBundle(video_or_image=x_small), target_height=128, target_width=128)
    assert header_reads == 1  # cache hit!
    clear_h3_upscaler_cache()
    up_c(LatentBundle(video_or_image=x_small), target_height=128, target_width=128)
    assert header_reads == 2  # reloaded after clear!
    clear_h3_upscaler_cache()


# ── Row 3: Non-CPU device offload & finally cleanup (normal + exception) ────


def test_h3_neural_upscaler_offload_and_exception_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_h3_upscaler_cache()
    ckpt, _ = _build_tiny_h3_upscaler_ckpt(tmp_path / "offload.safetensors")

    moves: list[str] = []
    empty_calls: list[int] = []
    fail_mode = {"raise": False}

    class _FakeAccelModel:
        def __init__(self) -> None:
            self.resizer = SimpleNamespace(
                conv_in=SimpleNamespace(in_channels=24),
                tier_dim=32,
            )

        def to(self, *args: Any, **kwargs: Any) -> Any:
            dev = kwargs.get("device", args[0] if args else None)
            moves.append(str(dev))
            return self

        def __call__(self, x: torch.Tensor, *, target_hw: tuple[int, int], **_kw: Any) -> torch.Tensor:
            if fail_mode["raise"]:
                raise RuntimeError("synthetic_upscaler_failure")
            b, c, t, _h, _w = x.shape
            return torch.zeros((b, c, t, target_hw[0], target_hw[1]), dtype=x.dtype)

    fake_model = _FakeAccelModel()
    monkeypatch.setattr(h3_up_mod, "_load_cached_upscaler", lambda *_a, **_kw: fake_model)
    monkeypatch.setattr(h3_up_mod, "_try_empty_cuda_cache", lambda: empty_calls.append(1))

    # Avoid real CUDA allocation on CPU-only test runners by intercepting .to(device=cuda) on tensors
    orig_tensor_to = torch.Tensor.to

    def _mock_tensor_to(self: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        dev = kwargs.get("device")
        if isinstance(dev, torch.device) and dev.type == "cuda":
            kwargs = dict(kwargs)
            kwargs["device"] = torch.device("cpu")
        return orig_tensor_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", _mock_tensor_to)

    x = torch.randn(1, 24, 2, 4, 4, dtype=torch.float32)
    up = MiniMaxH3NeuralLatentUpscaler(ckpt, device="cuda", compute_dtype=torch.float32)

    # Normal path
    out = up(LatentBundle(video_or_image=x), target_height=128, target_width=128)
    assert tuple(out.video_or_image.shape) == (1, 24, 2, 8, 8)
    assert moves == ["cuda", "cpu"]
    assert len(empty_calls) == 1

    # Exception path: finally MUST still offload back to cpu and clear CUDA cache
    moves.clear()
    empty_calls.clear()
    fail_mode["raise"] = True
    with pytest.raises(RuntimeError, match="synthetic_upscaler_failure"):
        up(LatentBundle(video_or_image=x), target_height=128, target_width=128)
    assert moves == ["cuda", "cpu"]
    assert len(empty_calls) == 1


# ── Row 4: resolve_h3_upscaler_path (HF, local file/dir, offline fail) ──────


def test_h3_upscaler_resolve_path_hf_local_and_offline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    local_file = tmp_path / "custom.safetensors"
    local_file.write_bytes(b"placeholder")
    assert resolve_h3_upscaler_path(local_file) == local_file

    # Directory containing default filename
    dir_def = tmp_path / "dir_default"
    dir_def.mkdir()
    def_file = dir_def / DEFAULT_H3_UPSCALER_FILENAME
    def_file.write_bytes(b"placeholder")
    assert resolve_h3_upscaler_path(dir_def) == def_file

    # Directory containing single .safetensors file
    dir_single = tmp_path / "dir_single"
    dir_single.mkdir()
    only_file = dir_single / "only.safetensors"
    only_file.write_bytes(b"placeholder")
    assert resolve_h3_upscaler_path(dir_single) == only_file

    # HF Hub auto-download mock
    hf_calls: list[dict[str, Any]] = []
    cached_hf_file = tmp_path / "hf_cache" / DEFAULT_H3_UPSCALER_FILENAME
    cached_hf_file.parent.mkdir(parents=True, exist_ok=True)
    cached_hf_file.write_bytes(b"placeholder")

    fake_hf = types.ModuleType("huggingface_hub")

    def _fake_dl(**kwargs: Any) -> str:
        hf_calls.append(dict(kwargs))
        if kwargs.get("local_files_only"):
            raise FileNotFoundError("Offline cache miss")
        return str(cached_hf_file)

    fake_hf.hf_hub_download = _fake_dl  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)

    # Default H3 latent upscaler points to 3D conv v1 bf16 weight (preserving 2D+3D auto-detect)
    assert DEFAULT_H3_UPSCALER_SUBFOLDER == "minimax_h3_latent_upscaler_3d_conv_v1"
    assert DEFAULT_H3_UPSCALER_FILENAME == "minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors"
    assert DEFAULT_H3_UPSCALER_SUBFOLDER == h3_up_mod.DEFAULT_H3_3D_UPSCALER_SUBFOLDER
    assert DEFAULT_H3_UPSCALER_FILENAME == h3_up_mod.DEFAULT_H3_3D_UPSCALER_FILENAME

    resolved = resolve_h3_upscaler_path(None)
    assert resolved == cached_hf_file
    assert hf_calls[-1] == {
        "repo_id": DEFAULT_H3_UPSCALER_REPO,
        "subfolder": "minimax_h3_latent_upscaler_3d_conv_v1",
        "filename": "minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors",
        "cache_dir": str(Path(default_cache_dir()) / "upscalers"),
        "local_files_only": False,
    }

    # local_files_only=True and HF_HUB_OFFLINE=1 both pass local_files_only=True and fail closed
    with pytest.raises(FileNotFoundError, match="Offline cache miss"):
        resolve_h3_upscaler_path(None, local_files_only=True)
    assert hf_calls[-1]["local_files_only"] is True

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(FileNotFoundError, match="Offline cache miss"):
        resolve_h3_upscaler_path(None)
    assert hf_calls[-1]["local_files_only"] is True

    # Missing huggingface_hub -> actionable ImportError
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    with pytest.raises(ImportError, match="quantfunc\\[hf\\]"):
        resolve_h3_upscaler_path(None)


# ── Row 5: Trust boundaries & invalid input rejects (incl. FIFO S_ISREG) ────


def test_h3_neural_upscaler_trust_boundary_and_rejects(tmp_path: Path) -> None:
    clear_h3_upscaler_cache()
    ckpt, _ = _build_tiny_h3_upscaler_ckpt(tmp_path / "valid.safetensors")
    x = torch.randn(1, 24, 2, 4, 4, dtype=torch.float32)
    b = LatentBundle(video_or_image=x)

    # Sharpness & chunk_frames rejects
    for bad_sharp in (0, 7, -1, True, False, "3"):
        with pytest.raises(ValueError, match="sharpness"):
            MiniMaxH3NeuralLatentUpscaler(ckpt, sharpness=bad_sharp)  # type: ignore[arg-type]
    for bad_cf in (0, -4, True):
        with pytest.raises(ValueError, match="chunk_frames"):
            MiniMaxH3NeuralLatentUpscaler(ckpt, chunk_frames=bad_cf)  # type: ignore[arg-type]

    up = MiniMaxH3NeuralLatentUpscaler(ckpt)
    # Single-sided / non-32px / downscale / 4D / wrong channels / NaN latent
    with pytest.raises(ValueError, match="target_height"):
        up(b, target_height=128, target_width=None)
    with pytest.raises(ValueError, match="divisible by 32"):
        up(b, target_height=100, target_width=128)
    with pytest.raises(ValueError, match="downscaling"):
        up(b, target_height=32, target_width=32)  # 32//16=2 < 4
    with pytest.raises(ValueError, match="5D"):
        up(LatentBundle(video_or_image=torch.randn(1, 24, 4, 4)), target_height=128, target_width=128)
    with pytest.raises(ValueError, match="expects 24 latent channels"):
        up(LatentBundle(video_or_image=torch.randn(1, 16, 2, 4, 4)), target_height=128, target_width=128)
    bad_x = x.clone()
    bad_x[0, 0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="NaN or Inf"):
        up(LatentBundle(video_or_image=bad_x), target_height=128, target_width=128)

    # Path trust boundaries: NUL, broken symlink, non-.safetensors, FIFO (stat.S_ISREG), HF '..'
    with pytest.raises(ValueError, match="NUL"):
        resolve_h3_upscaler_path("/tmp/bad\x00.safetensors")
    with pytest.raises(ValueError, match="invalid path segment"):
        resolve_h3_upscaler_path(None, subfolder="../escape")
    with pytest.raises(ValueError, match="invalid path segment"):
        resolve_h3_upscaler_path(None, filename="../bad.safetensors")

    broken_link = tmp_path / "broken.safetensors"
    broken_link.symlink_to(tmp_path / "does_not_exist.safetensors")
    with pytest.raises(ValueError, match="broken symlink"):
        resolve_h3_upscaler_path(broken_link)

    bad_ext = tmp_path / "model.pt"
    bad_ext.write_bytes(b"not safetensors")
    with pytest.raises(ValueError, match=".safetensors"):
        resolve_h3_upscaler_path(bad_ext)

    with pytest.raises(FileNotFoundError):
        resolve_h3_upscaler_path(tmp_path / "missing.safetensors")

    if hasattr(os, "mkfifo"):
        fifo_path = tmp_path / "evil_fifo.safetensors"
        os.mkfifo(fifo_path)
        with pytest.raises(ValueError, match="regular file"):
            resolve_h3_upscaler_path(fifo_path)
        # Also rejected directly inside _read_safetensors_header without blocking on open()!
        with pytest.raises(ValueError, match="regular file"):
            h3_up_mod._read_safetensors_header(str(fifo_path))

    # Header & tensor corruption rejects
    trunc = tmp_path / "trunc.safetensors"
    trunc.write_bytes(b"\x01\x02")
    with pytest.raises(ValueError, match="truncated"):
        h3_up_mod._read_safetensors_header(str(trunc))

    oversized = tmp_path / "oversized.safetensors"
    oversized.write_bytes(struct.pack("<Q", 65 * 1024 * 1024) + b"{}")
    with pytest.raises(ValueError, match="invalid safetensors header size"):
        h3_up_mod._read_safetensors_header(str(oversized))

    bad_off = tmp_path / "bad_offsets.safetensors"
    hdr = json.dumps(
        {"resizer.conv_in.weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 9999]}},
        separators=(",", ":"),
    ).encode("utf-8")
    bad_off.write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\x00" * 4)
    with pytest.raises(ValueError, match="data_offsets"):
        h3_up_mod._read_safetensors_header(str(bad_off))

    bad_dtype = tmp_path / "int_dtype.safetensors"
    hdr_int = json.dumps(
        {"resizer.conv_in.weight": {"dtype": "I32", "shape": [1], "data_offsets": [0, 4]}},
        separators=(",", ":"),
    ).encode("utf-8")
    bad_dtype.write_bytes(struct.pack("<Q", len(hdr_int)) + hdr_int + b"\x00" * 4)
    with pytest.raises(ValueError, match="unsupported tensor dtype"):
        h3_up_mod._read_safetensors_header(str(bad_dtype))

    # Mixed 'upscaler.' + unprefixed keys
    with pytest.raises(ValueError, match="mixes"):
        h3_up_mod._detect_arch_from_header(
            {
                "upscaler.resizer.conv_in.weight": ("F32", (32, 24, 3, 3)),
                "resizer.conv_in.bias": ("F32", (32,)),
            }
        )

    # NaN weight tensor inside valid-shaped checkpoint
    safetensors_torch = pytest.importorskip("safetensors.torch")
    ckpt_nan, m_nan = _build_tiny_h3_upscaler_ckpt(tmp_path / "nan_w.safetensors")
    sd_nan = {k: v.clone() for k, v in m_nan.state_dict().items()}
    sd_nan["resizer.conv_in.bias"][0] = float("nan")
    safetensors_torch.save_file(sd_nan, str(ckpt_nan))
    clear_h3_upscaler_cache()
    with pytest.raises(ValueError, match="non-finite"):
        MiniMaxH3NeuralLatentUpscaler(ckpt_nan)(b, target_height=128, target_width=128)

    # vae.latents_std <= 0 rejected
    bad_std = list(H3_LATENTS_STD)
    bad_std[3] = 0.0
    bad_vae = SimpleNamespace(latents_mean=H3_LATENTS_MEAN, latents_std=bad_std)
    with pytest.raises(ValueError, match="strictly > 0"):
        MiniMaxH3NeuralLatentUpscaler(ckpt, vae=bad_vae)(b, target_height=128, target_width=128)
    clear_h3_upscaler_cache()


# ── Row 7 & Row 8: H3 Flex sigmas golden parity & negative rejects ──────────


def test_build_h3_flex_sigmas_golden_parity() -> None:
    golden_tables = {
        ("simple", 4): [1.0, 36.0 / 37.0, 12.0 / 13.0, 0.8, 0.0],
        ("standard", 6): [1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0],
        ("standard", 8): [1.0, 0.981132, 0.952381, 0.903226, 0.8, 0.656716, 0.474576, 0.270677, 0.0],
        ("two_stage_sharp", 6): [1.0, 0.979592, 0.947368, 0.896797, 0.679245, 0.270677, 0.0],
        ("two_stage_sharp", 8): [1.0, 0.985507, 0.965517, 0.937368, 0.896797, 0.769344, 0.542714, 0.216433, 0.0],
    }

    for schedule, anchors in H3_FLEX_SCHEDULES.items():
        for steps in H3_FLEX_STEP_CHOICES:
            sig_int = build_h3_flex_sigmas(steps, schedule=schedule, shift=12.0)
            sig_str = build_h3_flex_sigmas(str(steps), schedule=schedule, shift=12.0)
            assert sig_int == sig_str
            assert len(sig_int) == steps + 1
            assert sig_int[0] == 1.0 and sig_int[-1] == 0.0
            assert all(a > b for a, b in zip(sig_int, sig_int[1:], strict=False))

            # Exact divmod + shift=12 reference (< 1e-12)
            m = len(anchors) - 1
            for i in range(steps + 1):
                idx, rem = divmod(i * m, steps)
                q = anchors[idx] if rem == 0 else (1.0 - rem / steps) * anchors[idx] + (rem / steps) * anchors[idx + 1]
                ref_s = 0.0 if q <= 0.0 else (1.0 if q >= 1.0 else (12.0 * q) / (1.0 + 11.0 * q))
                assert abs(sig_int[i] - ref_s) < 1e-12

            if (schedule, steps) in golden_tables:
                assert sig_int == pytest.approx(golden_tables[(schedule, steps)], abs=1e-6)


def test_build_h3_flex_sigmas_rejects_invalid() -> None:
    for bad_steps in (5, 11, 0, -6, True, False, "5", "11", 6.0):
        with pytest.raises(ValueError, match="steps"):
            build_h3_flex_sigmas(bad_steps)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="schedule"):
        build_h3_flex_sigmas(6, schedule="unknown")
    for bad_shift in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="shift"):
            build_h3_flex_sigmas(6, shift=bad_shift)


def test_h3_flex_simple_schedule_positive_negative_and_mutation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify H3 Flex 'simple' preset parity with build_linear_sigmas, two-stage split, rejects, and mutation."""
    from quantfunc.sampling.sigmas import build_linear_sigmas

    assert "simple" in H3_FLEX_SCHEDULES
    assert H3_FLEX_SCHEDULES["simple"] == (1.0, 0.0)

    expected_4 = [1.0, 36.0 / 37.0, 12.0 / 13.0, 0.8, 0.0]
    s4_int = build_h3_flex_sigmas(4, schedule="simple", shift=12.0)
    s4_str = build_h3_flex_sigmas("4", schedule="simple", shift=12.0)
    assert s4_int == s4_str
    assert s4_int == pytest.approx(expected_4, abs=1e-12)

    for steps in H3_FLEX_STEP_CHOICES:
        assert build_h3_flex_sigmas(steps, schedule="simple", shift=12.0) == pytest.approx(
            build_linear_sigmas(steps, shift=12.0),
            abs=1e-12,
        )

    # Positive: make_minimax_h3_two_stage_stages accepts schedule="simple"
    stages = make_minimax_h3_two_stage_stages(
        total_steps=4,
        split_step=2,
        schedule="simple",
        shift=12.0,
    )
    assert stages[0].num_inference_steps == 2 and stages[1].num_inference_steps == 2
    assert list(stages[0].sigmas or ()) == pytest.approx(expected_4[:3], abs=1e-12)
    assert list(stages[1].sigmas or ()) == pytest.approx(expected_4[2:], abs=1e-12)

    # Negative: case/whitespace/unknown schedules and invalid step count rejected
    for bad_sched in ("SIMPLE", "simple ", "not_a_schedule"):
        with pytest.raises(ValueError, match="schedule"):
            build_h3_flex_sigmas(4, schedule=bad_sched)
        with pytest.raises(ValueError, match="Unsupported schedule"):
            make_minimax_h3_two_stage_stages(total_steps=4, split_step=2, schedule=bad_sched)
    with pytest.raises(ValueError, match="steps"):
        build_h3_flex_sigmas(5, schedule="simple")

    # Mutation: redirecting 'simple' anchors to 'standard' anchors MUST fail the uniform-q golden check
    with monkeypatch.context() as mp:
        mp.setitem(H3_FLEX_SCHEDULES, "simple", H3_FLEX_SCHEDULES["standard"])
        mut_s4 = build_h3_flex_sigmas(4, schedule="simple", shift=12.0)
        with pytest.raises(AssertionError):
            assert mut_s4 == pytest.approx(expected_4, abs=1e-6)


# ── Row 10 (L4a): finalize_pipeline_load(scheduler="lcm") ───────────────────


def test_finalize_pipeline_load_lcm() -> None:
    pytest.importorskip("diffusers")
    from diffusers import FlowMatchEulerDiscreteScheduler

    class _MinXfm:
        _is_quantfunc_transformer = True

        def end_session_if_open(self) -> tuple[bool, bool]:
            return (False, True)

    pipe_euler = SimpleNamespace(
        transformer=_MinXfm(),
        scheduler=FlowMatchEulerDiscreteScheduler(shift=3.0),
    )
    finalize_pipeline_load(pipe_euler, scheduler="lcm", attach_hooks=True)
    assert isinstance(pipe_euler.scheduler, FlowMatchLCMScheduler)
    assert pipe_euler.scheduler.sampler_mode == "lcm"
    assert pipe_euler.scheduler.shift == pytest.approx(3.0)
    assert "set_timesteps" in pipe_euler.scheduler.__dict__

    # Existing FlowMatchResMultistepScheduler switches mode in-place
    res_sched = FlowMatchResMultistepScheduler(sampler_mode="res_multistep")
    pipe_res = SimpleNamespace(transformer=_MinXfm(), scheduler=res_sched)
    finalize_pipeline_load(pipe_res, scheduler="lcm", attach_hooks=False)
    assert pipe_res.scheduler is res_sched
    assert res_sched.sampler_mode == "lcm"


# ── Row 13: make_minimax_h3_two_stage_stages defaults, neural + CAS + audio ─


def test_h3_two_stage_defaults_neural_cas_audio_and_explicit_reject(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_h3_upscaler_cache()

    # (1) FL2VA & Ref2VA defaults
    fl_stages = make_minimax_h3_two_stage_stages(variant="fl2va")
    assert (fl_stages[0].width, fl_stages[0].height) == (672, 384)
    assert (fl_stages[1].width, fl_stages[1].height) == (1344, 768)
    assert fl_stages[0].num_frames == 124 and fl_stages[1].num_frames == 124
    assert fl_stages[0].num_inference_steps == 3 and fl_stages[1].num_inference_steps == 5
    expected_full = build_h3_flex_sigmas(8, schedule="standard", shift=12.0)
    assert list(fl_stages[0].sigmas or ()) == pytest.approx(expected_full[:4])
    assert list(fl_stages[1].sigmas or ()) == pytest.approx(expected_full[3:])

    # Explicit schedule="two_stage_sharp" still works as documented
    sharp_stages = make_minimax_h3_two_stage_stages(variant="fl2va", schedule="two_stage_sharp")
    expected_sharp = build_h3_flex_sigmas(8, schedule="two_stage_sharp", shift=12.0)
    assert list(sharp_stages[0].sigmas or ()) == pytest.approx(expected_sharp[:4])

    ref_stages = make_minimax_h3_two_stage_stages(variant="ref2va")
    assert (ref_stages[0].width, ref_stages[0].height) == (672, 384)
    assert (ref_stages[1].width, ref_stages[1].height) == (1344, 768)

    # (2) schedule=None + total_steps=20 gracefully falls back to linear (legacy callers)
    lin_stages = make_minimax_h3_two_stage_stages(total_steps=20, split_step=12, schedule=None, shift=1.0)
    assert lin_stages[0].num_inference_steps == 12 and lin_stages[1].num_inference_steps == 8
    assert lin_stages[0].sigmas is not None and lin_stages[0].sigmas[1] == pytest.approx(0.95)

    # Explicit Flex schedule with total_steps=20 MUST fail closed
    with pytest.raises(ValueError, match="steps"):
        make_minimax_h3_two_stage_stages(total_steps=20, split_step=12, schedule="two_stage_sharp")

    # (3) Full integration: F6 — upscaler="neural" default cas_strength=None routes to 0.0
    #     while preserving NaN/Inf validation & result.audio; upscaler="interp" runs default sharpening;
    #     QUANTFUNC_H3_CAS_STRENGTH env overrides & non-H3 pipelines remain unaffected.
    ckpt, _ = _build_tiny_h3_upscaler_ckpt(tmp_path / "h3_2s_neural.safetensors")
    stage2_seen_latent_shape: list[tuple[int, ...]] = []
    audio_lat = torch.randn(1, 4, 8, 8)
    audio_wav = torch.sin(torch.linspace(0.0, 20.0, 3200)).unsqueeze(0)

    # High-contrast non-clipping RGB frame so CAS produces measurable sharpening when active
    decoded_rgb = torch.full((1, 2, 16, 16, 3), 0.25, dtype=torch.float32)
    decoded_rgb[:, :, ::2, ::2, :] = 0.85
    decoded_rgb[:, :, 1::2, 1::2, :] = 0.35

    class _MiniXfm:
        _is_quantfunc_transformer = True
        quality_enhance = False

        def set_quality_enhance(self, v: bool) -> None:
            self.quality_enhance = bool(v)

        def end_session_if_open(self) -> tuple[bool, bool]:
            return (False, True)

    class _MockH3NeuralPipe:
        def __init__(self, inject_nan: bool = False) -> None:
            self.transformer = _MiniXfm()
            self.inject_nan = inject_nan

        def run_denoise(self, **kw: Any) -> dict[str, Any]:
            del kw
            return {
                "latents": torch.randn(1, 24, 2, 4, 4, generator=torch.Generator().manual_seed(5)),
                "audio_latents": audio_lat,
            }

        def __call__(self, **kw: Any) -> Any:
            stage2_seen_latent_shape.append(tuple(kw["latents"].shape))
            assert kw["audio_latents"] is audio_lat
            frames = decoded_rgb.clone()
            if self.inject_nan:
                frames[0, 0, 2, 2, 0] = float("nan")
            return SimpleNamespace(frames=frames, audio=audio_wav)

    monkeypatch.delenv("QUANTFUNC_H3_CAS_STRENGTH", raising=False)
    neural_stages = make_minimax_h3_two_stage_stages(
        width=64,
        height=64,
        scale_by=2.0,
        num_frames=2,
        total_steps=6,
        split_step=3,
        upscaler="neural",
        upscaler_model_path=ckpt,
        upscaler_sharpness=4,
        output_type="pil",
    )
    assert isinstance(neural_stages[1].upscaler, MiniMaxH3NeuralLatentUpscaler)
    assert neural_stages[1].post_decode is not None

    result = MultiStageRunner(neural_stages).run(_MockH3NeuralPipe(), prompt="harbor")
    # Neural upscaler upscaled [1, 24, 2, 4, 4] -> [1, 24, 2, 8, 8] (128px / 16)
    assert stage2_seen_latent_shape == [(1, 24, 2, 8, 8)]
    # Audio preserved by exact reference!
    assert result.audio is audio_wav
    # Neural upscaling routes to strength=0.0 (unsharpened) while keeping NaN/Inf validation active!
    assert (result.frames - decoded_rgb).abs().max().item() < 1e-6
    with pytest.raises(ValueError, match="NaN or Inf"):
        MultiStageRunner(neural_stages).run(_MockH3NeuralPipe(inject_nan=True), prompt="harbor")

    # Classic interp two-stage defaults to standard post-decode sharpening
    interp_stages = make_minimax_h3_two_stage_stages(
        width=64,
        height=64,
        scale_by=2.0,
        num_frames=2,
        total_steps=6,
        split_step=3,
        upscaler="interp",
        output_type="pil",
    )
    assert interp_stages[1].post_decode is not None
    res_interp = MultiStageRunner(interp_stages).run(_MockH3NeuralPipe(), prompt="harbor")
    expected_cas_default = apply_image_cas(decoded_rgb, strength=0.12, device="cpu")
    assert (res_interp.frames - expected_cas_default).abs().max().item() < 1e-6
    assert (res_interp.frames - decoded_rgb).abs().max().item() > 1e-4

    # QUANTFUNC_H3_CAS_STRENGTH env override applies cleanly; invalid env raises ValueError
    monkeypatch.setenv("QUANTFUNC_H3_CAS_STRENGTH", "0.25")
    env_neural_stages = make_minimax_h3_two_stage_stages(
        width=64,
        height=64,
        scale_by=2.0,
        num_frames=2,
        total_steps=6,
        split_step=3,
        upscaler="neural",
        upscaler_model_path=ckpt,
        output_type="pil",
    )
    res_env = MultiStageRunner(env_neural_stages).run(_MockH3NeuralPipe(), prompt="harbor")
    expected_cas_025 = apply_image_cas(decoded_rgb, strength=0.25, device="cpu")
    assert (res_env.frames - expected_cas_025).abs().max().item() < 1e-6
    monkeypatch.setenv("QUANTFUNC_H3_CAS_STRENGTH", "not_a_float")
    with pytest.raises(ValueError, match="QUANTFUNC_H3_CAS_STRENGTH"):
        make_minimax_h3_two_stage_stages(upscaler="interp")
    monkeypatch.delenv("QUANTFUNC_H3_CAS_STRENGTH", raising=False)

    # Non-H3 two-stage workflows (Krea-2, LTX-2.5) NEVER attach H3 CAS post_decode
    assert all(s.post_decode is None for s in make_krea2_two_stage_stages())
    assert all(s.post_decode is None for s in make_ltx25_two_stage_stages(upscaler=InterpolateLatentUpscaler(scale_by=2.0)))

    # Mutation M14: skipping neural post_decode (setting None) lets NaN frames escape without ValueError!
    neural_stages[1].post_decode = None
    mut_nan_out = MultiStageRunner(neural_stages).run(_MockH3NeuralPipe(inject_nan=True), prompt="harbor")
    assert torch.isnan(mut_nan_out.frames).any()
    clear_h3_upscaler_cache()


# ── Row 27, 28 & Mutation M7: encode_h3_image_latent ────────────────────────


def test_encode_h3_image_latent_both_norm_modes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from PIL import Image

    img = Image.new("RGB", (48, 32), color=(200, 100, 50))
    img_path = tmp_path / "keyframe.png"
    img.save(img_path)

    raw_lat = torch.arange(1 * 24 * 1 * 2 * 2, dtype=torch.float32).reshape(1, 24, 1, 2, 2) * 0.1

    # (1) 24-channel latents_mean / latents_std normalization (accepts PIL.Image & Path/str)
    mean_vec = torch.linspace(-0.5, 0.5, 24)
    std_vec = torch.linspace(0.5, 2.0, 24)

    class _ChanNormVAE:
        device = torch.device("cpu")
        dtype = torch.float32
        latents_mean = mean_vec
        latents_std = std_vec

        def encode(self, x: torch.Tensor) -> Any:
            assert tuple(x.shape) == (1, 3, 1, 32, 32)
            assert x.min().item() >= -1.0 - 1e-5 and x.max().item() <= 1.0 + 1e-5
            return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: raw_lat.clone()))

    pipe_chan = SimpleNamespace(vae=_ChanNormVAE())
    out_pil = encode_h3_image_latent(pipe_chan, img, 32, 32)
    out_path = encode_h3_image_latent(pipe_chan, img_path, 32, 32)
    out_str = encode_h3_image_latent(_ChanNormVAE(), str(img_path), 32, 32)
    expected_chan = (raw_lat - mean_vec.view(1, 24, 1, 1, 1)) / std_vec.view(1, 24, 1, 1, 1)
    assert (out_pil - expected_chan).abs().max().item() < 1e-6
    assert (out_path - expected_chan).abs().max().item() < 1e-6
    assert (out_str - expected_chan).abs().max().item() < 1e-6

    # (2) Scalar shift_factor / scaling_factor normalization
    class _ScalarNormVAE:
        device = torch.device("cpu")
        dtype = torch.float32
        config = SimpleNamespace(shift_factor=0.25, scaling_factor=0.5)

        def encode(self, x: torch.Tensor) -> Any:
            assert tuple(x.shape) == (1, 3, 1, 32, 32)
            return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: raw_lat.clone()))

    out_scalar = encode_h3_image_latent(SimpleNamespace(vae=_ScalarNormVAE()), img, 32, 32)
    expected_scalar = (raw_lat - 0.25) * 0.5
    assert (out_scalar - expected_scalar).abs().max().item() < 1e-6

    # Mutation arm M7(a): mutating real encode_h3_image_latent stat coercion to identity (skipping
    # channelwise normalization) MUST fail numerical parity assertion
    with monkeypatch.context() as mp:
        mp.setattr(
            minimax_h3_mod,
            "_coerce_channel_stat_vector",
            lambda _raw, ch, name, *, require_positive: (
                torch.ones(ch, dtype=torch.float32)
                if require_positive
                else torch.zeros(ch, dtype=torch.float32)
            ),
        )
        mut_unnorm = encode_h3_image_latent(SimpleNamespace(vae=_ChanNormVAE()), img, 32, 32)
    with pytest.raises(AssertionError):
        assert (mut_unnorm - expected_chan).abs().max().item() < 1e-6


def test_encode_h3_image_latent_fail_closed(tmp_path: Path) -> None:
    from PIL import Image

    img = Image.new("RGB", (32, 32), color=(128, 128, 128))

    # Missing VAE -> RuntimeError matching "VAE" (compatible with test_l4_pipelines_and_cli.py)
    with pytest.raises(RuntimeError, match="VAE"):
        encode_h3_image_latent(SimpleNamespace(vae=None), img, 32, 32)
    with pytest.raises(RuntimeError, match="VAE"):
        encode_h3_image_latent(None, img, 32, 32)

    # Zero or negative latents_std -> ValueError
    class _ZeroStdVAE:
        device = torch.device("cpu")
        dtype = torch.float32
        latents_mean = torch.zeros(24)
        latents_std = torch.tensor([0.0] + [1.0] * 23)

        def encode(self, _x: torch.Tensor) -> Any:
            return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: torch.ones(1, 24, 1, 2, 2)))

    with pytest.raises(ValueError, match="strictly positive"):
        encode_h3_image_latent(SimpleNamespace(vae=_ZeroStdVAE()), img, 32, 32)

    # Non-positive width/height -> ValueError
    for bad_w, bad_h in ((0, 32), (32, -16), (True, 32)):
        with pytest.raises(ValueError, match="positive integer"):
            encode_h3_image_latent(SimpleNamespace(vae=_ZeroStdVAE()), img, bad_w, bad_h)  # type: ignore[arg-type]


# ── Row 36, 37 & Mutation M10: LTX-2.5 loader order, guard, calibrated sigmas ──


def test_ltx25_loader_order_calibrated_sigmas_no_double_shift_and_distilled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("diffusers")
    from diffusers import (
        DDPMScheduler,
        EulerAncestralDiscreteScheduler,
        FlowMatchEulerDiscreteScheduler,
    )

    class _MinLTX:
        _is_quantfunc_transformer = True

        def __init__(self) -> None:
            self.schedules: list[Any] = []
            self.quality_enhance = False

        def set_quality_enhance(self, v: bool) -> None:
            self.quality_enhance = bool(v)

        def set_staged_schedule(self, s: Any) -> None:
            self.schedules.append(s)

        def set_sol_sigmas(self, _s: Any) -> None:
            pass

        def end_session_if_open(self) -> tuple[bool, bool]:
            return (False, True)

    # (1) load_ltx25_pipeline calls finalize_pipeline_load BEFORE ensure_deterministic_scheduler:
    #     passing scheduler="lcm" with deterministic_scheduler=True intercepts LCM, switches to euler,
    #     preserves runtime shift=3.5, keeps session hooks attached, and emits 1 UserWarning!
    class _FakeLTXPipeCls:
        @classmethod
        def from_pretrained(cls, model_id: str, transformer: Any, **kw: Any) -> Any:
            del model_id, kw
            s = FlowMatchEulerDiscreteScheduler(shift=2.0)
            s.set_shift(3.5)
            return SimpleNamespace(transformer=transformer, scheduler=s)

    xfm = _MinLTX()
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        pipe = load_ltx25_pipeline(
            "Lightricks/LTX-2.5",
            transformer=xfm,
            pipeline_cls=_FakeLTXPipeCls,
            scheduler="lcm",
            deterministic_scheduler=True,
            attach_hooks=True,
        )
    assert isinstance(pipe.scheduler, FlowMatchResMultistepScheduler)
    assert not isinstance(pipe.scheduler, FlowMatchLCMScheduler)
    assert pipe.scheduler.sampler_mode == "euler"
    assert pipe.scheduler.shift == pytest.approx(3.5)
    assert len(rec) == 1
    assert "set_timesteps" in pipe.scheduler.__dict__
    pipe.scheduler.set_timesteps(3)
    assert len(xfm.schedules) == 1

    # (2) ensure_deterministic_scheduler intercepts DDPM, EulerAncestral, SDE class & algorithm_type="sde-..."
    for stoch_sched in (
        DDPMScheduler(),
        EulerAncestralDiscreteScheduler(),
        SimpleNamespace(config={"shift": 2.5, "algorithm_type": "sde-dpmsolver++"}, shift=4.2),
    ):
        p = SimpleNamespace(transformer=_MinLTX(), scheduler=stoch_sched)
        attach_session_hooks(p)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            ensure_deterministic_scheduler(p)
        assert isinstance(p.scheduler, FlowMatchResMultistepScheduler)
        assert p.scheduler.sampler_mode == "euler"
        assert len(w) == 1
        assert "set_timesteps" in p.scheduler.__dict__
        if getattr(stoch_sched, "shift", None) == 4.2:
            assert p.scheduler.shift == pytest.approx(4.2)

    # (3) Live diffusers 0.37.1 calibrated sigmas: ZERO divide-by-zero, ZERO duplicate 0.0, ZERO double shift!
    class _DoubleUp:
        def __call__(self, bundle: LatentBundle, **_kw: Any) -> LatentBundle:
            return bundle

    for sched_factory in (
        lambda: FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True, shift=3.0, shift_terminal=0.1),
        lambda: FlowMatchResMultistepScheduler(use_dynamic_shifting=True, shift=3.0, shift_terminal=0.1),
    ):
        sched_live = sched_factory()
        observed_sigmas: list[list[float]] = []

        class _CalibPipe:
            def __init__(self, sched: Any, sink: list[list[float]]) -> None:
                self.transformer = _MinLTX()
                self.scheduler = sched
                self._sink = sink

            def __call__(self, **kw: Any) -> Any:
                # Simulate diffusers 0.37.1 LTX2Pipeline.__call__:
                # audio_scheduler = copy.deepcopy(self.scheduler) inside bypass_explicit_sigma_shift,
                # followed by retrieve_timesteps(mu=0.9) on BOTH schedulers and audio_sched.step()!
                audio_sched = copy.deepcopy(self.scheduler)
                self.scheduler.set_timesteps(
                    num_inference_steps=kw["num_inference_steps"],
                    sigmas=kw["sigmas"],
                    mu=0.9,
                )
                audio_sched.set_timesteps(
                    num_inference_steps=kw["num_inference_steps"],
                    sigmas=kw["sigmas"],
                    mu=0.9,
                )
                assert torch.allclose(audio_sched.timesteps, self.scheduler.timesteps, atol=1e-6)
                z = torch.zeros(1, 2, 4, 4, dtype=torch.float32)
                audio_sched.step(z, self.scheduler.timesteps[0], z, return_dict=False)
                self._sink.append(self.scheduler.sigmas.tolist())
                return SimpleNamespace(
                    frames=torch.zeros(1, 4, 2, 4, 4),
                    audio=torch.zeros(1, 2, 4, 4),
                )

        distilled_stages = make_ltx25_two_stage_stages(
            upscaler=_DoubleUp(),
            distilled=True,
            output_type="latent",
        )
        assert LTX25_STAGE2_SIGMAS == (0.909375, 0.725, 0.421875, 0.0)
        assert distilled_stages[0].num_inference_steps == 8
        assert distilled_stages[0].guidance_scale == pytest.approx(1.0)
        assert distilled_stages[1].num_inference_steps == 3
        assert distilled_stages[1].sigmas == pytest.approx((0.909375, 0.725, 0.421875))

        # UT-14: Stage-2 Step-1 2nd-order step ratio c2 >= 0.35 (vs M5 old table < 0.35)
        h_prev_s2 = -math.log(LTX25_STAGE2_SIGMAS[1] / LTX25_STAGE2_SIGMAS[0])
        h_cur_s2 = -math.log(LTX25_STAGE2_SIGMAS[2] / LTX25_STAGE2_SIGMAS[1])
        c2_s2 = h_prev_s2 / h_cur_s2
        assert c2_s2 == pytest.approx(0.41847, abs=1e-4)
        assert c2_s2 >= 0.35

        # M5 mutation arm: legacy table (0.85, 0.725, 0.4219, 0.0) has c2 < 0.35 and mismatches default
        legacy_s2 = (0.85, 0.725, 0.4219, 0.0)
        assert legacy_s2 != LTX25_STAGE2_SIGMAS
        legacy_c2 = (-math.log(legacy_s2[1] / legacy_s2[0])) / (-math.log(legacy_s2[2] / legacy_s2[1]))
        assert legacy_c2 < 0.35

        # Verify SKILL.md stays in sync with LTX25_STAGE2_SIGMAS
        skill_text = (Path(__file__).resolve().parent.parent / "skills" / "quantfunc" / "SKILL.md").read_text(
            encoding="utf-8"
        )
        assert "LTX25_STAGE2_SIGMAS = (0.909375, 0.725, 0.421875, 0.0)" in skill_text
        assert "(0.85, 0.725, 0.4219, 0.0)" not in skill_text

        # Verify FlowMatchResMultistepScheduler Stage-2 Step 1 matches analytical RES_2M (<= 1e-6) and diverges from Euler
        s2_rm = FlowMatchResMultistepScheduler(num_train_timesteps=1000, shift=1.0, sampler_mode="res_multistep")
        s2_eu = FlowMatchResMultistepScheduler(num_train_timesteps=1000, shift=1.0, sampler_mode="euler")
        s2_rm.set_timesteps(sigmas=list(LTX25_STAGE2_SIGMAS[:-1]))
        s2_eu.set_timesteps(sigmas=list(LTX25_STAGE2_SIGMAS[:-1]))
        x0 = torch.full((1, 2, 4, 4), 1.0, dtype=torch.float32)
        x_rm = x0.clone()
        x_eu = x0.clone()
        for idx, vel_val in enumerate((0.2, 0.9)):
            vel = torch.full_like(x_rm, vel_val)
            x_rm = s2_rm.step(vel, s2_rm.timesteps[idx], x_rm, return_dict=False)[0]
            x_eu = s2_eu.step(vel, s2_eu.timesteps[idx], x_eu, return_dict=False)[0]
        s0, s1, s2 = LTX25_STAGE2_SIGMAS[0], LTX25_STAGE2_SIGMAS[1], LTX25_STAGE2_SIGMAS[2]
        x1 = x0 + (s1 - s0) * 0.2
        d0 = x0 - s0 * 0.2
        d1 = x1 - s1 * 0.9
        h_a = -math.log(s2) - (-math.log(s1))
        c2_a = (-math.log(s0) - (-math.log(s1))) / h_a
        phi1_a = (1.0 - math.exp(-h_a)) / h_a
        phi2_a = (math.exp(-h_a) - 1.0 + h_a) / (h_a * h_a)
        b1_a = phi1_a - phi2_a / c2_a
        b2_a = phi2_a / c2_a
        x2_ref = math.exp(-h_a) * x1 + h_a * (b1_a * d1 + b2_a * d0)
        assert float((x_rm - x2_ref).abs().max().item()) <= 1e-6
        assert float((x_rm - x_eu).abs().max().item()) > 1e-3

        MultiStageRunner(distilled_stages).run(_CalibPipe(sched_live, observed_sigmas), prompt="ocean")
        # Stage 1: exact 8-step calibrated distilled sigmas + single trailing 0.0 (len == 9)
        assert len(observed_sigmas[0]) == 9
        assert observed_sigmas[0] == pytest.approx(list(LTX25_STAGE1_DISTILLED_SIGMAS), abs=1e-6)
        # Stage 2: exact 3-step calibrated sigmas + single trailing 0.0 (len == 4)
        assert len(observed_sigmas[1]) == 4
        assert observed_sigmas[1] == pytest.approx(list(LTX25_STAGE2_SIGMAS), abs=1e-6)
        # Scheduler dynamic shifting config fully restored after stages!
        assert sched_live.config.use_dynamic_shifting is True
        assert sched_live.shift == pytest.approx(3.0)
        assert sched_live.config.shift_terminal == pytest.approx(0.1)

    # (4) Deterministic conflict resolution for stage1_steps / stage1_sigmas / distilled=True
    s_non_distilled = make_ltx25_two_stage_stages(upscaler=_DoubleUp(), distilled=False)
    assert s_non_distilled[0].num_inference_steps == 20
    assert s_non_distilled[0].guidance_scale == pytest.approx(3.0)
    assert s_non_distilled[0].sigmas is None
    assert s_non_distilled[1].num_inference_steps == 3
    assert s_non_distilled[1].sigmas == pytest.approx((0.909375, 0.725, 0.421875))

    # Explicit stage2_sigmas override
    s_custom_s2 = make_ltx25_two_stage_stages(
        upscaler=_DoubleUp(),
        distilled=True,
        stage2_sigmas=(0.8, 0.4, 0.0),
    )
    assert s_custom_s2[1].num_inference_steps == 2
    assert s_custom_s2[1].sigmas == pytest.approx((0.8, 0.4))

    # distilled=True + explicit stage1_steps=12 -> does NOT force 8-step table!
    s_custom_distilled = make_ltx25_two_stage_stages(upscaler=_DoubleUp(), distilled=True, stage1_steps=12)
    assert s_custom_distilled[0].num_inference_steps == 12
    assert s_custom_distilled[0].sigmas is None
    assert s_custom_distilled[0].guidance_scale == pytest.approx(1.0)

    # Explicit stage1_sigmas infers stage1_steps when omitted
    s_inferred = make_ltx25_two_stage_stages(
        upscaler=_DoubleUp(),
        stage1_sigmas=(1.0, 0.8, 0.5, 0.2, 0.0),
    )
    assert s_inferred[0].num_inference_steps == 4
    assert s_inferred[0].sigmas == pytest.approx((1.0, 0.8, 0.5, 0.2))

    # Conflicting stage1_steps / stage2_steps MUST fail closed with ValueError
    with pytest.raises(ValueError, match="stage1_steps"):
        make_ltx25_two_stage_stages(upscaler=_DoubleUp(), stage1_steps=5, stage1_sigmas=(1.0, 0.5, 0.0))
    with pytest.raises(ValueError, match="stage2_steps"):
        make_ltx25_two_stage_stages(upscaler=_DoubleUp(), stage2_steps=5)

    # (5) Mutation arm M10(a): reversing order (guard BEFORE finalize) leaves LCM unguarded -> MUST FAIL
    pipe_rev = _FakeLTXPipeCls.from_pretrained("Lightricks/LTX-2.5", _MinLTX())
    ensure_deterministic_scheduler(pipe_rev)  # runs before finalize!
    finalize_pipeline_load(pipe_rev, scheduler="lcm", attach_hooks=False)
    with pytest.raises(AssertionError):
        assert pipe_rev.scheduler.sampler_mode == "euler"

    # (6) Mutation arm M10(b): mutating ensure_deterministic_scheduler so it skips copying runtime
    #     sched.shift drops runtime shift 3.5 back to config default 2.0 -> MUST FAIL
    lcm_with_shift = FlowMatchLCMScheduler(shift=2.0)
    lcm_with_shift.set_shift(3.5)
    pipe_m10b = SimpleNamespace(transformer=_MinLTX(), scheduler=lcm_with_shift)
    orig_has_attr = ltx25_mod._has_direct_attr
    with monkeypatch.context() as mp:
        mp.setattr(
            ltx25_mod,
            "_has_direct_attr",
            lambda obj, name: False if name == "shift" else orig_has_attr(obj, name),
        )
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            ensure_deterministic_scheduler(pipe_m10b)
    with pytest.raises(AssertionError):
        assert pipe_m10b.scheduler.shift == pytest.approx(3.5)


def test_ltx25_deterministic_guard_noop_and_opt_out() -> None:
    pytest.importorskip("diffusers")
    from diffusers import FlowMatchEulerDiscreteScheduler

    class _MinXfm:
        _is_quantfunc_transformer = True

        def end_session_if_open(self) -> tuple[bool, bool]:
            return (False, True)

    class _FakePipeCls:
        @classmethod
        def from_pretrained(cls, model_id: str, transformer: Any, **kw: Any) -> Any:
            del model_id, kw
            return SimpleNamespace(transformer=transformer, scheduler=FlowMatchEulerDiscreteScheduler())

    # Opt-out deterministic_scheduler=False preserves LCM
    pipe_optout = load_ltx25_pipeline(
        "Lightricks/LTX-2.5",
        transformer=_MinXfm(),
        pipeline_cls=_FakePipeCls,
        scheduler="lcm",
        deterministic_scheduler=False,
        attach_hooks=False,
    )
    assert isinstance(pipe_optout.scheduler, FlowMatchLCMScheduler)
    assert pipe_optout.scheduler.sampler_mode == "lcm"

    # Already-deterministic scheduler: zero warnings, exact same object returned
    det_sched = FlowMatchResMultistepScheduler(sampler_mode="euler")
    pipe_det = SimpleNamespace(scheduler=det_sched)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        out = ensure_deterministic_scheduler(pipe_det)
    assert out is det_sched
    assert pipe_det.scheduler is det_sched
    assert rec == []


# ── Row 47 & Mutation M13: Krea-2 two-stage defaults ────────────────────────


def test_krea2_two_stage_defaults() -> None:
    stages = make_krea2_two_stage_stages()
    assert len(stages) == 2
    assert stages[0].num_inference_steps == 8
    assert stages[1].num_inference_steps == 3
    assert stages[1].denoise == pytest.approx(0.3)
    assert stages[1].upscaler._inner.mode == "nearest-exact"
    assert stages[1].upscaler._inner.canvas_multiple == 16

    # Mutation arm M13: old default denoise=0.55 MUST fail == 0.3 assertion
    old_stages = make_krea2_two_stage_stages(denoise=0.55)
    with pytest.raises(AssertionError):
        assert old_stages[1].denoise == pytest.approx(0.3)


# ── S04 & S05: v0.0.27 H3 4-step/sharpness=1/progressive & H3/LTX/Krea2 face_refine ─


def test_h3_v027_4step_sharpness_progressive_and_two_stage_face_refine() -> None:
    import ctypes

    import numpy as np

    from quantfunc.enhance import FaceRefineConfig, RegionRefineConfig, RegionTrackBundle
    from quantfunc.native import capi
    from quantfunc.native.errors import UnsupportedError
    from quantfunc.pipelines import krea2 as krea2_mod
    from quantfunc.pipelines import ltx25 as ltx25_mod
    from quantfunc.pipelines import minimax_h3 as h3_mod
    from quantfunc.pipelines.h3_upscaler import SHARPNESS_DEFAULT

    # 1. S04: upscaler_sharpness default lowered to SHARPNESS_DEFAULT == 1
    assert SHARPNESS_DEFAULT == 1
    stages_neural = h3_mod.make_minimax_h3_two_stage_stages(
        width=256,
        height=256,
        num_frames=5,
        upscaler="neural",
    )
    assert stages_neural[1].upscaler.sharpness == 1
    # Mutation arm: old default 3 fails == 1
    old_sharp = h3_mod.make_minimax_h3_two_stage_stages(
        width=256,
        height=256,
        num_frames=5,
        upscaler="neural",
        upscaler_sharpness=3,
    )
    with pytest.raises(AssertionError):
        assert old_sharp[1].upscaler.sharpness == 1

    # 2. S04: H3 Flex 4-step curved_4step exact shifted sigmas
    assert 4 in h3_mod.H3_FLEX_STEP_CHOICES
    assert "curved_4step" in h3_mod.H3_FLEX_SCHEDULES
    s4 = h3_mod.build_h3_flex_sigmas(4, schedule="curved_4step", shift=12.0)
    assert s4 == pytest.approx([1.0, 0.968610, 0.880309, 0.620690, 0.0], abs=1e-5)

    # 3. S04: build_h3_progressive_sigmas & handoff_h3_progressive_av (audio_scale=4.0 default)
    captured_prog: list[dict[str, Any]] = []

    class _MockProgLib:
        def qf_last_error(self) -> bytes:
            return b""

        def qf_enhance_plan_regions(self, _p: Any) -> int:
            return capi.QF_OK

        def qf_enhance_crop_regions(self, _p: Any) -> int:
            return capi.QF_OK

        def qf_enhance_stitch_regions(self, _p: Any) -> int:
            return capi.QF_OK

        def qf_enhance_progressive_step(self, p_ptr: Any) -> int:
            p = p_ptr._obj if hasattr(p_ptr, "_obj") else p_ptr.contents
            captured_prog.append({"mode": int(p.mode), "audio_scale": float(p.audio_scale)})
            if int(p.mode) == capi.QF_ENHANCE_PROGRESSIVE_MODE_SOLVE_SIGMAS:
                n = int(p.num_steps)
                anchors = (1.0, 0.72, 0.38, 0.12, 0.0)
                sv, sa = float(p.shift_video), float(p.shift_audio)
                for idx in range(n + 1):
                    t = anchors[idx] if n == 4 else 1.0 - idx / n
                    p.out_video_sigmas[idx] = 0.0 if t <= 0.0 else (sv * t) / (1.0 + (sv - 1.0) * t)
                    if p.out_audio_sigmas:
                        p.out_audio_sigmas[idx] = 0.0 if t <= 0.0 else (sa * t) / (1.0 + (sa - 1.0) * t)
                return capi.QF_OK
            skm1, sk, ns, asc = float(p.sigma_km1), float(p.sigma_k), float(p.noise_scale), float(p.audio_scale)
            v_x0 = np.ctypeslib.as_array((ctypes.c_float * int(p.video_numel)).from_address(int(p.video_x0_high)))
            v_n = np.ctypeslib.as_array((ctypes.c_float * int(p.video_numel)).from_address(int(p.video_noise_high)))
            v_out = np.ctypeslib.as_array((ctypes.c_float * int(p.video_numel)).from_address(int(p.out_video_resume)))
            v_out[:] = (1.0 - sk) * v_x0 + (sk * ns) * v_n
            if int(p.audio_numel) > 0:
                ax = np.ctypeslib.as_array((ctypes.c_float * int(p.audio_numel)).from_address(int(p.audio_x_km1)))
                ax0 = np.ctypeslib.as_array((ctypes.c_float * int(p.audio_numel)).from_address(int(p.audio_x0_km1)))
                ao = np.ctypeslib.as_array((ctypes.c_float * int(p.audio_numel)).from_address(int(p.out_audio_resume)))
                ratio = sk / skm1
                a_xk = ratio * ax + (1.0 - ratio) * ax0
                ao[:] = a_xk / ((1.0 - sk) * asc)
            return capi.QF_OK

    mock_lib = _MockProgLib()
    v_sig, a_sig = h3_mod.build_h3_progressive_sigmas(4, lib=mock_lib)
    assert list(v_sig) == pytest.approx([1.0, 0.968610, 0.880309, 0.620690, 0.0], abs=1e-5)
    assert list(a_sig) == pytest.approx([1.0, 0.885246, 0.647727, 0.290323, 0.0], abs=1e-5)

    vx0 = np.ones((1, 4, 2, 2), dtype=np.float32) * 0.5
    vn = np.zeros_like(vx0)
    ax = np.full((1, 4, 8), 0.7, dtype=np.float32)
    ax0 = np.full((1, 4, 8), 0.2, dtype=np.float32)
    v_res, a_res = h3_mod.handoff_h3_progressive_av(
        vx0,
        vn,
        sigma_km1=float(a_sig[1]),
        sigma_k=float(a_sig[2]),
        audio_x_km1=ax,
        audio_x0_km1=ax0,
        lib=mock_lib,
    )
    assert captured_prog[-1]["audio_scale"] == pytest.approx(4.0)
    assert v_res.shape == vx0.shape and a_res is not None
    expected_xk = (float(a_sig[2]) / float(a_sig[1])) * ax + (1.0 - float(a_sig[2]) / float(a_sig[1])) * ax0
    restored = a_res * 4.0 * (1.0 - float(a_sig[2]))
    assert np.max(np.abs(restored - expected_xk)) < 1e-5

    # Legacy 53-sym lib without qf_enhance_* fails closed with UnsupportedError
    legacy_lib = SimpleNamespace(qf_last_error=lambda: b"")
    with pytest.raises(UnsupportedError):
        h3_mod.build_h3_progressive_sigmas(4, lib=legacy_lib)

    # 4. S05: Two-stage face_refine disabled zero-regression & latent fail-closed across H3/LTX25/Krea2
    h3_dis = h3_mod.make_minimax_h3_two_stage_stages(
        width=256, height=256, num_frames=5, face_refine=FaceRefineConfig(enabled=False)
    )
    assert len(h3_dis) == 2

    class _UpNoop:
        def __call__(self, b: Any, **_kw: Any) -> Any:
            return b

    ltx_dis = ltx25_mod.make_ltx25_two_stage_stages(
        upscaler=_UpNoop(), face_refine=FaceRefineConfig(enabled=False)
    )
    assert ltx_dis[1].post_decode is None
    krea_dis = krea2_mod.make_krea2_two_stage_stages(face_refine=FaceRefineConfig(enabled=False))
    assert krea_dis[1].post_decode is None and krea_dis[1].stage_call_adapter is None

    with pytest.raises(ValueError, match="output_type='latent'"):
        h3_mod.make_minimax_h3_two_stage_stages(
            width=256, height=256, num_frames=5, output_type="latent", face_refine=FaceRefineConfig(enabled=True)
        )
    with pytest.raises(ValueError, match="output_type='latent'"):
        ltx25_mod.make_ltx25_two_stage_stages(
            upscaler=_UpNoop(), output_type="latent", face_refine=FaceRefineConfig(enabled=True)
        )
    with pytest.raises(ValueError, match="output_type='latent'"):
        krea2_mod.make_krea2_two_stage_stages(
            output_type="latent", face_refine=FaceRefineConfig(enabled=True)
        )

    # 5. S05: Enabled face_refine in two-stage H3/LTX25 preserves audio untouched
    track_1 = RegionTrackBundle(
        schema_version=1,
        kind="face",
        num_frames=1,
        src_size=(32, 32),
        num_tracks=1,
        crop_boxes=np.array([[[4.0, 4.0, 16.0, 16.0]]], dtype=np.float32),
        region_rects_norm=np.array([[[0.25, 0.25, 0.5, 0.5]]], dtype=np.float32),
        frame_weights=np.ones((1, 1), dtype=np.float32),
        roll_angles=None,
        track_areas=(256.0,),
    )
    stitch_seen: list[int] = []

    class _MockCropStitchLib(_MockProgLib):
        def qf_enhance_crop_regions(self, p_ptr: Any) -> int:
            p = p_ptr._obj if hasattr(p_ptr, "_obj") else p_ptr.contents
            out_n = int(p.pad_to_frames) if int(p.pad_to_frames) > 0 else int(p.num_frames)
            out = np.ctypeslib.as_array(
                (ctypes.c_float * (out_n * int(p.canvas_height) * int(p.canvas_width) * 3)).from_address(int(p.out_crops))
            )
            out[:] = 0.5
            return capi.QF_OK

        def qf_enhance_stitch_regions(self, p_ptr: Any) -> int:
            p = p_ptr._obj if hasattr(p_ptr, "_obj") else p_ptr.contents
            stitch_seen.append(int(p.num_frames))
            base = np.ctypeslib.as_array(
                (ctypes.c_float * (int(p.num_frames) * int(p.frame_height) * int(p.frame_width) * 3)).from_address(int(p.base_frames))
            )
            out = np.ctypeslib.as_array(
                (ctypes.c_float * (int(p.num_frames) * int(p.frame_height) * int(p.frame_width) * 3)).from_address(int(p.out_frames))
            )
            out[:] = np.clip(base + 0.05, 0.0, 1.0)
            return capi.QF_OK

    audio_sentinel = torch.randn(1, 2, 16)
    h3_stages_en = h3_mod.make_minimax_h3_two_stage_stages(
        width=32,
        height=32,
        num_frames=1,
        output_type="np",
        cas_strength=0.0,
        face_refine=RegionRefineConfig(enabled=True, steps=0, denoise=0.0, de_shine=0.5),
        region_track=track_1,
        enhance_lib=_MockCropStitchLib(),
    )
    frames_in = np.full((1, 1, 32, 32, 3), 0.4, dtype=np.float32)
    out_obj = SimpleNamespace(frames=frames_in.copy(), audio=audio_sentinel)
    out_refined = h3_stages_en[1].post_decode(out_obj, h3_stages_en[1])
    assert out_refined.audio is audio_sentinel
    assert stitch_seen == [1]
    assert np.allclose(out_refined.frames, 0.45, atol=1e-5)


def test_h3_upscaler_v028_3d_native_handle_routing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify MiniMaxH3NeuralLatentUpscaler accepts backend='auto'|'python'|'native' & NativeUpscalerHandle gate."""
    from quantfunc.native.errors import UnsupportedError
    from quantfunc.pipelines import h3_upscaler as h3_up_mod

    ckpt, _ = _build_tiny_h3_upscaler_ckpt(tmp_path / "h3_up_v028.safetensors")

    # Reject unknown backend names fail-closed
    with pytest.raises(ValueError, match="backend"):
        MiniMaxH3NeuralLatentUpscaler(ckpt, backend="bogus")

    # Requesting explicit backend='native' on CPU device fails closed
    up_native_cpu = MiniMaxH3NeuralLatentUpscaler(ckpt, backend="native")
    with pytest.raises(RuntimeError, match="CUDA device"):
        up_native_cpu(LatentBundle(video_or_image=torch.randn(1, 24, 1, 4, 4)), target_height=128, target_width=128)

    # Requesting explicit backend='native' on CUDA when engine lacks #64..#71 fails closed
    from conftest import FakeQFLib

    old_lib = FakeQFLib(engine_version=(0, 0, 27))
    up_native_old = MiniMaxH3NeuralLatentUpscaler(ckpt, backend="native", device="cuda:0", _lib=old_lib)
    with pytest.raises(UnsupportedError, match="qf_upscaler_"):
        up_native_old(LatentBundle(video_or_image=torch.randn(1, 24, 1, 4, 4)), target_height=128, target_width=128)

    # Requesting backend='native' on CUDA with missing engine fails closed
    monkeypatch.setattr("quantfunc.native.installer.has_ready_so", lambda **_kw: False)
    up_native_missing = MiniMaxH3NeuralLatentUpscaler(ckpt, backend="native", device="cuda:0")
    with pytest.raises(RuntimeError, match="not installed"):
        up_native_missing(LatentBundle(video_or_image=torch.randn(1, 24, 1, 4, 4)), target_height=128, target_width=128)

    # Requesting explicit backend='native' on CUDA with 0.0.28 #64..#71 succeeds cleanly (config_json + QFUpscalerRunParams)
    import ctypes
    import json

    from quantfunc.native import capi
    from quantfunc.pipelines.h3_upscaler import H3_LATENTS_MEAN, H3_LATENTS_STD

    seen_native: dict[str, Any] = {"destroyed": 0}

    class _FakeNativeUpscalerLib:
        _qf_engine_version = (0, 0, 28)

        def qf_version(self) -> bytes:
            return b"0.0.28"

        def qf_last_error(self) -> bytes:
            return b""

        def qf_default_upscaler_create_params(self) -> capi.QFUpscalerCreateParams:
            return capi.QFUpscalerCreateParams(struct_size=ctypes.sizeof(capi.QFUpscalerCreateParams))

        def qf_upscaler_create(self, p_ptr: Any, out_ptr: Any) -> int:
            p = p_ptr._obj
            seen_native["weights_path"] = bytes(p.weights_path).decode("utf-8")
            seen_native["device_id"] = int(p.device_id)
            seen_native["config_json"] = bytes(p.config_json).decode("utf-8") if p.config_json else None
            out_ptr._obj.value = 0x4444
            return capi.QF_OK

        def qf_default_upscaler_run_params(self) -> capi.QFUpscalerRunParams:
            return capi.QFUpscalerRunParams(struct_size=ctypes.sizeof(capi.QFUpscalerRunParams))

        def qf_upscaler_run(self, up: Any, rp_ptr: Any) -> int:
            assert int(up.value if hasattr(up, "value") else up) == 0x4444
            rp = rp_ptr._obj
            seen_native["run_params"] = rp
            dims = [int(rp.in_dims[i]) for i in range(5)]
            assert dims == [1, 24, 1, 4, 4]
            assert (int(rp.target_latent_t), int(rp.target_latent_h), int(rp.target_latent_w)) == (1, 8, 8)
            n_out = dims[0] * dims[1] * int(rp.target_latent_t) * int(rp.target_latent_h) * int(rp.target_latent_w)
            out_arr = (ctypes.c_float * n_out).from_address(int(rp.latent_out))
            for i in range(n_out):
                out_arr[i] = 0.5
            return capi.QF_OK

        def qf_upscaler_destroy(self, up: Any) -> int:
            assert int(up.value if hasattr(up, "value") else up) == 0x4444
            seen_native["destroyed"] += 1
            return capi.QF_OK

        def qf_upscaler_estimate_vram(self, _p_ptr: Any, out_est: Any) -> int:
            _ = out_est
            return capi.QF_OK

        def qf_upscaler_unload_vram(self, _up: Any, _tgt: int, out_freed: Any) -> int:
            if out_freed is not None:
                out_freed._obj.value = 0
            return capi.QF_OK

        def qf_upscaler_resident_vram_bytes(self, _up: Any, out_bytes: Any) -> int:
            if out_bytes is not None:
                out_bytes._obj.value = 0
            return capi.QF_OK

    orig_tensor_to = torch.Tensor.to
    orig_torch_empty = torch.empty

    def _cpu_alias_to(self: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        new_args = [torch.device("cpu") if isinstance(a, torch.device) and a.type == "cuda" else a for a in args]
        new_kw = {
            k: (torch.device("cpu") if k == "device" and isinstance(v, torch.device) and v.type == "cuda" else v)
            for k, v in kwargs.items()
        }
        return orig_tensor_to(self, *new_args, **new_kw)

    def _cpu_alias_empty(*args: Any, **kwargs: Any) -> torch.Tensor:
        if isinstance(kwargs.get("device"), torch.device) and kwargs["device"].type == "cuda":
            kwargs = dict(kwargs)
            kwargs["device"] = torch.device("cpu")
        return orig_torch_empty(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: False)
        mp.setattr(torch.Tensor, "to", _cpu_alias_to)
        mp.setattr(torch, "empty", _cpu_alias_empty)
        up_native = MiniMaxH3NeuralLatentUpscaler(ckpt, backend="native", device="cuda:0", _lib=_FakeNativeUpscalerLib())
        out_native = up_native(
            LatentBundle(video_or_image=torch.randn(1, 24, 1, 4, 4)),
            target_height=128,
            target_width=128,
        )
    assert seen_native["run_params"].producer_stream == 0

    from types import SimpleNamespace

    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: True)
        mp.setattr(torch.cuda, "current_stream", lambda _d=None: SimpleNamespace(cuda_stream=0))
        mp.setattr(torch.Tensor, "to", _cpu_alias_to)
        mp.setattr(torch, "empty", _cpu_alias_empty)
        up_native_s1 = MiniMaxH3NeuralLatentUpscaler(ckpt, backend="native", device="cuda:0", _lib=_FakeNativeUpscalerLib())
        _ = up_native_s1(
            LatentBundle(video_or_image=torch.randn(1, 24, 1, 4, 4)),
            target_height=128,
            target_width=128,
        )
    assert seen_native["run_params"].producer_stream == 1
    assert up_native._last_arch == "native"
    h3_up_mod.clear_h3_upscaler_cache()
    assert seen_native["device_id"] == 0 and seen_native["destroyed"] == 2
    assert json.loads(seen_native["config_json"]) == {"offload_mode": "auto", "vram_budget_mb": 0}
    assert isinstance(seen_native["run_params"], capi.QFUpscalerRunParams)
    expected_ch = (0.5 * torch.tensor(H3_LATENTS_STD) + torch.tensor(H3_LATENTS_MEAN)).view(1, 24, 1, 1, 1)
    assert tuple(out_native.video_or_image.shape) == (1, 24, 1, 8, 8)
    assert torch.allclose(out_native.video_or_image, expected_ch.expand_as(out_native.video_or_image), atol=1e-5)

    # Default backend='auto' smoothly falls back to pure-PyTorch FP32 execution when native is absent
    up_auto = MiniMaxH3NeuralLatentUpscaler(ckpt, backend="auto")
    out_b = up_auto(LatentBundle(video_or_image=torch.randn(1, 24, 1, 4, 4)), target_height=128, target_width=128)
    assert tuple(out_b.video_or_image.shape) == (1, 24, 1, 8, 8)
    assert h3_up_mod.DEFAULT_H3_3D_UPSCALER_SUBFOLDER == "minimax_h3_latent_upscaler_3d_conv_v1"
    assert h3_up_mod.DEFAULT_H3_3D_UPSCALER_FILENAME == "minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors"
    assert h3_up_mod.DEFAULT_H3_UPSCALER_SUBFOLDER == h3_up_mod.DEFAULT_H3_3D_UPSCALER_SUBFOLDER
    assert h3_up_mod.DEFAULT_H3_UPSCALER_FILENAME == h3_up_mod.DEFAULT_H3_3D_UPSCALER_FILENAME


def test_ltx25_effective_quality_ratio_always_one(tmp_path: Path) -> None:
    """LTX-2.5 distilled keeps cat_keep_ratio=1.0 for both quality_enhance=False and True (ComfyUI parity)."""
    from quantfunc.models.ltx25 import QuantFuncLTX25Transformer3DModel

    ckpt = tmp_path / "ltx_qr.safetensors"
    hdr = json.dumps({"t.weight": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]}}).encode("utf-8")
    ckpt.write_bytes(len(hdr).to_bytes(8, "little") + hdr + (b"\x00" * 16))
    cfg = {
        "in_channels": 128,
        "audio_in_channels": 128,
        "audio_mel_bins": 16,
        "cross_attention_dim": 64,
        "audio_cross_attention_dim": 64,
        "spatial_compression": 32,
        "temporal_compression": 8,
    }
    fake_handle = SimpleNamespace(
        lib=None,
        xfm=None,
        device_id=0,
        is_closed=lambda: False,
        end_session_if_open=lambda: (False, True),
        reference_audio_pending=lambda: False,
        destroy=lambda: None,
        close=lambda: None,
    )
    xfm = QuantFuncLTX25Transformer3DModel.from_pretrained(ckpt, config=cfg, handle=fake_handle)
    try:
        for qe in (False, True):
            xfm.set_quality_enhance(qe)
            assert xfm._effective_quality_ratio() == 1.0
            assert xfm._effective_quality_ratio(has_refs=False, batch=1, single_cond_group=True) == 1.0
            assert xfm._effective_quality_ratio(has_refs=True, batch=2, single_cond_group=False) == 1.0
            opts = xfm._build_base_session_options()
            assert opts["cat_keep_ratio"] == 1.0
    finally:
        xfm.close()


