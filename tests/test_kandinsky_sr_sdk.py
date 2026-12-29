"""Comprehensive unit, boundary, security, and mutation tests for Kandinsky ImageSR 2.0 & VSR 2.0 SDK.

Covers S01–S07 offline pure-CPU (0-SKIP, zero gcc/.so, zero network).
"""

from __future__ import annotations

import ctypes
import inspect
import json
import logging
import math
import os
import shutil
import struct
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn.functional as F

import quantfunc
from quantfunc.core import memory as mem_mod
from quantfunc.core.config import ParallelConfig
from quantfunc.core.registry import detect_model_arch
from quantfunc.models import auto as auto_mod
from quantfunc.models import kandinsky_sr as m_ksr
from quantfunc.models import vsr as m_vsr
from quantfunc.native import capi as capi_mod
from quantfunc.native._handle import wire_transport as wt_mod
from quantfunc.pipelines import kandinsky_sr as p_ksr
from quantfunc.pipelines import media as media_mod
from quantfunc.pipelines import vsr as p_vsr
from test_layering_and_hygiene import check_no_hardcoded_model_geometry

REPO_ROOT = Path(__file__).resolve().parent.parent


# ── Fixture Helpers (Zero Real Weights, Minimal Valid Safetensors Headers) ──


def _write_st(path: Path, tensors: dict[str, tuple[str, list[int]]]) -> Path:
    hdr: dict[str, Any] = {}
    blob = bytearray()
    dt_bytes = {"F32": 4, "BF16": 2, "F16": 2}
    for name, (dt, shape) in tensors.items():
        n = 1
        for d in shape:
            n *= d
        size = n * dt_bytes[dt]
        start = len(blob)
        blob.extend(b"\x00" * size)
        hdr[name] = {"dtype": dt, "shape": shape, "data_offsets": [start, len(blob)]}
    raw_hdr = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(raw_hdr)) + raw_hdr + bytes(blob))
    return path


def _make_imagesr_4b_ckpt(path: Path) -> Path:
    return _write_st(
        path,
        {
            "time_embed_table": ("F32", [26, 4]),
            "visual_embeddings.in_layer.weight": ("BF16", [4, 64]),
            "out_layer.out_layer.weight": ("BF16", [64, 4]),
            "visual_transformer_blocks.0.self_attention.to_query.weight": ("BF16", [4, 4]),
        },
    )


def _make_imagesr_flash_ckpt(path: Path) -> Path:
    return _write_st(
        path,
        {
            "time_embed_table": ("F32", [26, 4]),
            "visual_embeddings.in_layer.weight": ("BF16", [4, 64]),
            "out_layer.out_layer.weight": ("BF16", [64, 4]),
            "bridge.weight": ("BF16", [4, 4]),
            "bridge_bias": ("F32", [4]),
            "visual_transformer_blocks.0.self_attention.qkv.weight": ("BF16", [12, 4]),
        },
    )


def _make_flux1_vae_ckpt(path: Path, z_ch: int = 16, *, with_quant_conv: bool = False) -> Path:
    tensors: dict[str, tuple[str, list[int]]] = {
        "encoder.conv_in.weight": ("BF16", [4, 3, 3, 3]),
        "decoder.conv_in.weight": ("BF16", [4, z_ch, 3, 3]),
    }
    if with_quant_conv:
        tensors["quant_conv.weight"] = ("BF16", [z_ch, z_ch, 1, 1])
    return _write_st(path, tensors)


def _make_vsr_dit_ckpt(path: Path, *, out_ch: int = 640, in_ch: int = 129) -> Path:
    return _write_st(
        path,
        {
            "pooled_bias": ("BF16", [4]),
            "visual_embeddings.in_layer.weight": ("BF16", [4, in_ch]),
            "out_layer.out_layer.weight": ("BF16", [out_ch, 4]),
            "visual_transformer_blocks.0.self_attention.to_query.weight": ("BF16", [4, 4]),
        },
    )


def _make_kvae3d_ckpt(path: Path, *, z_ch: int = 64, spade: bool = True) -> Path:
    tensors: dict[str, tuple[str, list[int]]] = {
        "encoder.conv_in.conv.weight": ("BF16", [4, 3, 3, 3, 3]),
        "decoder.conv_in.conv.weight": ("BF16", [4, z_ch, 3, 3, 3]),
    }
    if spade:
        tensors["decoder.mid.block_1.norm1.conv_y.weight"] = ("BF16", [4, z_ch, 1, 1, 1])
        tensors["decoder.mid.block_1.norm1.conv_b.weight"] = ("BF16", [4, z_ch, 1, 1, 1])
    return _write_st(path, tensors)


def _make_lu_ckpt(path: Path, *, branches: tuple[int, ...] = (2, 4), z_ch: int = 64) -> Path:
    tensors: dict[str, tuple[str, list[int]]] = {}
    if 2 in branches and 4 in branches:
        tensors["_models.0.mid_input_proj.0.weight"] = ("BF16", [4, z_ch, 1, 1, 1])
        tensors["_models.0.x2_branch.0.weight"] = ("BF16", [4, 4, 1, 1, 1])
        tensors["_models.1.input_proj.0.weight"] = ("BF16", [4, z_ch, 1, 1, 1])
        tensors["_models.1.upsample_1.linear.weight"] = ("BF16", [4, 4])
        tensors["_models.1.upsample_2.linear.weight"] = ("BF16", [4, 4])
    elif branches == (2,):
        tensors["mid_input_proj.0.weight"] = ("BF16", [4, z_ch, 1, 1, 1])
        tensors["x2_branch.0.weight"] = ("BF16", [4, 4, 1, 1, 1])
    elif branches == (4,):
        tensors["input_proj.0.weight"] = ("BF16", [4, z_ch, 1, 1, 1])
        tensors["upsample_1.linear.weight"] = ("BF16", [4, 4])
        tensors["upsample_2.linear.weight"] = ("BF16", [4, 4])
    return _write_st(path, tensors)


def _mit_wavelet_ref(sr_hwc: torch.Tensor, ref_hwc: torch.Tensor) -> torch.Tensor:
    """Exact MIT kandinsky-image-sr/fast.py:157-164 5-level undecimated binomial wavelet reference."""
    sr = sr_hwc.permute(2, 0, 1).unsqueeze(0).float()
    ref = ref_hwc.permute(2, 0, 1).unsqueeze(0).float()
    k = sr.new_tensor([0.25, 0.5, 0.25])
    k = torch.outer(k, k)[None, None].repeat(3, 1, 1, 1)
    delta = ref - sr
    for r in (1, 2, 4, 8, 16):
        delta = F.conv2d(F.pad(delta, (r,) * 4, mode="replicate"), k, dilation=r, groups=3)
    return (sr + delta).clamp(0.0, 1.0).squeeze(0).permute(1, 2, 0)


# ── S01: L0 Caps, Lazy Exports, Auto Factory, Validators & Cold Import ───────


def test_l0_caps_auto_factory_validators_and_direct_cold_import(tmp_path: Path) -> None:
    # 1. L0 arch registration (20 concrete arches, zero allowlist expansion)
    concrete = wt_mod.VALID_MODEL_ARCHES - {"auto"}
    assert len(concrete) == 20
    assert {"kandinsky_imagesr", "kandinsky_vsr"} <= concrete
    assert "kandinsky_imagesr" in wt_mod._ARCH_SESSION_CAPS
    assert "kandinsky_vsr" in wt_mod._ARCH_SESSION_CAPS
    assert len(wt_mod.CREATE_CONFIG_ALLOWLIST) == 23
    assert len(wt_mod.SESSION_OPTIONS_ALLOWLIST) == 50

    # 2. Three-layer PEP 562 lazy exports
    for sym in (
        "QuantFuncKandinskyImageSRTransformer",
        "QuantFuncKandinskyVideoSRTransformer",
        "validate_kandinsky_imagesr_checkpoint",
        "validate_kandinsky_vsr_checkpoint",
    ):
        assert getattr(quantfunc, sym) is getattr(quantfunc.models, sym)
    for sym in (
        "QuantFuncKandinskyImageSRPipeline",
        "QuantFuncKandinskyVideoSRPipeline",
        "load_kandinsky_imagesr_pipeline",
        "load_kandinsky_vsr_pipeline",
    ):
        assert getattr(quantfunc, sym) is getattr(quantfunc.pipelines, sym)

    # 3. AutoQuantFuncTransformer (both explicit arch= and auto-detect) + validators pos/neg
    img4b = _make_imagesr_4b_ckpt(tmp_path / "kandinsky_imagesr_4b.safetensors")
    imgfl = _make_imagesr_flash_ckpt(tmp_path / "kandinsky_imagesr_flash.safetensors")
    fvae = _make_flux1_vae_ckpt(tmp_path / "flux1_vae.safetensors")
    vsr_dit = _make_vsr_dit_ckpt(tmp_path / "kandinsky_vsr_2_0.safetensors")
    kvae = _make_kvae3d_ckpt(tmp_path / "kvae_3d.safetensors")
    lu_both = _make_lu_ckpt(tmp_path / "lu_both.safetensors", branches=(2, 4))

    info_4b = m_ksr.validate_kandinsky_imagesr_checkpoint(img4b, vae_path=fvae)
    assert info_4b["variant"] == "base_4b"
    info_fl = m_ksr.validate_kandinsky_imagesr_checkpoint(imgfl, vae_path=fvae)
    assert info_fl["variant"] == "flash_2b"
    info_vsr = m_ksr.validate_kandinsky_vsr_checkpoint(vsr_dit, vae_path=kvae, latent_upscaler_path=lu_both)
    assert info_vsr["mode"] == "distilled" and info_vsr["n_grid"] == 10 and info_vsr["available_lu_scales"] == frozenset({2, 4})

    # Explicit variant conflict, wrong family, empty header, wrong VAE (32ch / quant_conv / 128ch) -> ValueError
    with pytest.raises(ValueError, match="conflicts"):
        m_ksr.validate_kandinsky_imagesr_checkpoint(imgfl, variant="base_4b")
    with pytest.raises(ValueError, match="excluded"):
        m_ksr.validate_kandinsky_imagesr_checkpoint(vsr_dit)
    with pytest.raises(ValueError, match="excluded"):
        m_ksr.validate_kandinsky_vsr_checkpoint(img4b)
    empty_st = tmp_path / "empty.safetensors"
    empty_st.write_bytes(struct.pack("<Q", 2) + b"{}")
    with pytest.raises(ValueError, match="Empty"):
        m_ksr.validate_kandinsky_imagesr_checkpoint(empty_st)
    with pytest.raises(ValueError, match="Empty"):
        m_ksr.validate_kandinsky_vsr_checkpoint(empty_st)
    bad_vae32 = _make_flux1_vae_ckpt(tmp_path / "flux2_32ch_vae.safetensors", z_ch=32)
    bad_sdxl = _make_flux1_vae_ckpt(tmp_path / "sdxl_vae.safetensors", z_ch=4, with_quant_conv=True)
    bad_kvae128 = _make_kvae3d_ckpt(tmp_path / "kvae30_128ch.safetensors", z_ch=128)
    with pytest.raises(ValueError, match="channel"):
        m_ksr.validate_kandinsky_imagesr_checkpoint(img4b, vae_path=bad_vae32)
    with pytest.raises(ValueError, match="quant_conv"):
        m_ksr.validate_kandinsky_imagesr_checkpoint(img4b, vae_path=bad_sdxl)
    with pytest.raises(ValueError, match="z_channels"):
        m_ksr.validate_kandinsky_vsr_checkpoint(vsr_dit, vae_path=bad_kvae128)

    # AutoQuantFuncTransformer explicit + auto-detect
    m1 = auto_mod.AutoQuantFuncTransformer.from_pretrained(
        img4b, arch="kandinsky_imagesr", vae_path=fvae, _auto_load_lib=False
    )
    assert isinstance(m1, m_ksr.QuantFuncKandinskyImageSRTransformer) and m1.variant == "base_4b"
    m2 = auto_mod.AutoQuantFuncTransformer.from_pretrained(imgfl, vae_path=fvae, _auto_load_lib=False)
    assert isinstance(m2, m_ksr.QuantFuncKandinskyImageSRTransformer) and m2.variant == "flash_2b"
    m3 = auto_mod.AutoQuantFuncTransformer.from_pretrained(
        vsr_dit, arch="kandinsky_vsr", vae_path=kvae, latent_upscaler_path=lu_both, _auto_load_lib=False
    )
    assert isinstance(m3, m_ksr.QuantFuncKandinskyVideoSRTransformer)
    m4 = auto_mod.AutoQuantFuncTransformer.from_pretrained(vsr_dit, vae_path=kvae, _auto_load_lib=False)
    assert isinstance(m4, m_ksr.QuantFuncKandinskyVideoSRTransformer)

    # AutoQuantFuncTransformer with config={"arch": ...} positive & cross-family negative tests
    m5 = auto_mod.AutoQuantFuncTransformer.from_pretrained(
        img4b,
        config={"arch": "kandinsky_imagesr", "extra_meta": "ok"},
        vae_path=fvae,
        _auto_load_lib=False,
    )
    assert isinstance(m5, m_ksr.QuantFuncKandinskyImageSRTransformer)
    m6 = auto_mod.AutoQuantFuncTransformer.from_pretrained(
        vsr_dit,
        config={"arch": "kandinsky_vsr", "extra_meta": "ok"},
        vae_path=kvae,
        _auto_load_lib=False,
    )
    assert isinstance(m6, m_ksr.QuantFuncKandinskyVideoSRTransformer)
    with pytest.raises(ValueError, match="does not match expected architecture"):
        auto_mod.AutoQuantFuncTransformer.from_pretrained(
            img4b,
            arch="kandinsky_imagesr",
            config={"arch": "kandinsky_vsr"},
            vae_path=fvae,
            _auto_load_lib=False,
        )
    with pytest.raises(ValueError, match="does not match expected architecture"):
        m_ksr.QuantFuncKandinskyVideoSRTransformer.from_pretrained(
            vsr_dit,
            config={"model_arch": "kandinsky_imagesr"},
            vae_path=kvae,
            _auto_load_lib=False,
        )
    with pytest.raises(TypeError, match="mapping or None"):
        m_ksr.QuantFuncKandinskyImageSRTransformer.from_pretrained(
            img4b,
            config="not-a-mapping",  # type: ignore[arg-type]
            vae_path=fvae,
            _auto_load_lib=False,
        )

    # Transformer.from_pretrained missing vae_path rejected; bundle dir resolution works
    with pytest.raises(ValueError, match="vae_path"):
        m_ksr.QuantFuncKandinskyImageSRTransformer.from_pretrained(img4b, _auto_load_lib=False)
    with pytest.raises(ValueError, match="vae_path"):
        m_ksr.QuantFuncKandinskyVideoSRTransformer.from_pretrained(vsr_dit, _auto_load_lib=False)

    img_bundle = tmp_path / "img_bundle"
    _make_imagesr_4b_ckpt(img_bundle / "transformer" / "diffusion_pytorch_model.safetensors")
    _make_flux1_vae_ckpt(img_bundle / "vae" / "diffusion_pytorch_model.safetensors")
    m_bundle_img = m_ksr.QuantFuncKandinskyImageSRTransformer.from_pretrained(img_bundle, _auto_load_lib=False)
    assert m_bundle_img.variant == "base_4b"

    vsr_bundle = tmp_path / "vsr_bundle"
    _make_vsr_dit_ckpt(vsr_bundle / "transformer" / "diffusion_pytorch_model.safetensors")
    _make_kvae3d_ckpt(vsr_bundle / "vae" / "diffusion_pytorch_model.safetensors")
    _make_lu_ckpt(vsr_bundle / "latent_upscaler" / "diffusion_pytorch_model.safetensors", branches=(2, 4))
    m_bundle_vsr = m_ksr.QuantFuncKandinskyVideoSRTransformer.from_pretrained(vsr_bundle, _auto_load_lib=False)
    assert m_bundle_vsr.available_lu_scales == frozenset({2, 4})

    # Pipeline from_pretrained & load_*_pipeline loaders + _auto_load_lib=False propagation (zero try_load_lib call)
    from quantfunc.native import loader as _qf_loader

    autoload_hits: list[int] = []
    orig_try_load = _qf_loader.try_load_lib
    try:
        _qf_loader.try_load_lib = lambda *a, **kw: (autoload_hits.append(1) or (None, RuntimeError("no lib")))
        p_img_fp = p_ksr.QuantFuncKandinskyImageSRPipeline.from_pretrained(img4b, fvae, _auto_load_lib=False)
        p_img_ld = p_ksr.load_kandinsky_imagesr_pipeline(imgfl, fvae, _auto_load_lib=False)
        p_vsr_fp = p_ksr.QuantFuncKandinskyVideoSRPipeline.from_pretrained(vsr_dit, kvae, _auto_load_lib=False)
        p_vsr_ld = p_ksr.load_kandinsky_vsr_pipeline(vsr_dit, kvae, latent_upscaler_path=lu_both, _auto_load_lib=False)
        # Also test direct pipeline ctor with _auto_load_lib=False transformer and runner=None
        p_img_dir = p_ksr.QuantFuncKandinskyImageSRPipeline(m1)
        p_vsr_dir = p_ksr.QuantFuncKandinskyVideoSRPipeline(m4)
        assert isinstance(p_img_fp, p_ksr.QuantFuncKandinskyImageSRPipeline)
        assert isinstance(p_img_ld, p_ksr.QuantFuncKandinskyImageSRPipeline)
        assert isinstance(p_vsr_fp, p_ksr.QuantFuncKandinskyVideoSRPipeline)
        assert isinstance(p_vsr_ld, p_ksr.QuantFuncKandinskyVideoSRPipeline)
        assert isinstance(p_img_dir, p_ksr.QuantFuncKandinskyImageSRPipeline)
        assert isinstance(p_vsr_dir, p_ksr.QuantFuncKandinskyVideoSRPipeline)
        assert autoload_hits == []
    finally:
        _qf_loader.try_load_lib = orig_try_load

    # ImageSRTransformer encode_image_latent / decode_image_latent / predict_velocity native bridge
    img_calls: list[str] = []

    class _FakeImgVaeCtx:
        def encode(self, **kw: Any) -> None:
            img_calls.append("encode")
            ctypes.memset(kw["latent_out_ptr"], 0, int(kw["latent_out_capacity"]))

        def new_decode_params(self) -> capi_mod.QFVaeDecodeParams:
            return capi_mod.QFVaeDecodeParams(struct_size=ctypes.sizeof(capi_mod.QFVaeDecodeParams))

        def decode(self, dp: capi_mod.QFVaeDecodeParams) -> None:
            img_calls.append("decode")
            ctypes.memset(dp.pixels_out, 0, int(dp.pixels_out_capacity))

    class _FakeImgXfmCtx:
        def session_begin(self, **_kw: Any) -> None:
            img_calls.append("begin")

        def step(self, sp: capi_mod.QFStepParams) -> None:
            img_calls.append("step")
            ctypes.memset(sp.velocity_out, 0, int(sp.velocity_out_capacity))

        def session_end(self) -> None:
            img_calls.append("end")

    m1._vae_ctx = _FakeImgVaeCtx()
    m1._xfm_ctx = _FakeImgXfmCtx()
    z_img = m1.encode_image_latent(torch.zeros(1, 1, 16, 16, 3))
    assert tuple(z_img.shape) == (1, 16, 1, 2, 2)
    v_img = m1.predict_velocity(z_img, timestep=0.17)
    assert tuple(v_img.shape) == (1, 16, 1, 2, 2)
    px_img = m1.decode_image_latent(z_img)
    assert tuple(px_img.shape) == (1, 1, 16, 16, 3)
    assert img_calls == ["encode", "begin", "step", "end", "decode"]

    # _match_hint dot-segment boundary guard (prevents e.g. "up.5." matching "decoder.group.5.weight")
    assert m_ksr._match_hint("decoder.up.5.weight", ("up.5.",)) is True
    assert m_ksr._match_hint("up.5.weight", ("up.5.",)) is True
    assert m_ksr._match_hint("decoder.group.5.weight", ("up.5.",)) is False
    assert m_ksr._match_hint("my_pooled_bias_extra", ("pooled_bias",)) is False
    assert m_ksr._match_hint("model.pooled_bias", ("pooled_bias",)) is True

    # 4. Direct cold-import subprocess with numpy/diffusers/PIL/av/safetensors blocked + M-TOPLEVEL-NUMPY mutation
    cold_script = """
import builtins, socket, sys, urllib.request
for mod in ("numpy", "diffusers", "PIL", "av", "safetensors"):
    sys.modules[mod] = None
def _no_net(*_a, **_kw):
    raise AssertionError("network forbidden")
socket.socket = _no_net
urllib.request.urlopen = _no_net
real_open = builtins.open
def _no_write(file, mode="r", *a, **kw):
    if any(ch in mode for ch in ("w", "a", "x", "+")):
        raise AssertionError(f"disk write forbidden: {file}")
    return real_open(file, mode, *a, **kw)
builtins.open = _no_write
import quantfunc
import quantfunc.models.kandinsky_sr
import quantfunc.pipelines.kandinsky_sr
assert hasattr(quantfunc.models.kandinsky_sr, "QuantFuncKandinskyImageSRTransformer")
assert hasattr(quantfunc.pipelines.kandinsky_sr, "QuantFuncKandinskyVideoSRPipeline")
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", cold_script], cwd=str(tmp_path), env=env, capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, f"Cold import failed:\n{proc.stdout}\n{proc.stderr}"

    # Mutation M-TOPLEVEL-NUMPY: inject AFTER `from __future__ import annotations` + positive `import math` control!
    for rel_mod in ("quantfunc/models/kandinsky_sr.py", "quantfunc/pipelines/kandinsky_sr.py"):
        orig_src = (REPO_ROOT / rel_mod).read_text(encoding="utf-8")
        anchor = "from __future__ import annotations\n"
        assert anchor in orig_src

        # Positive control: injecting stdlib `import math` after __future__ MUST exit 0 (proves no SyntaxError!)
        pos_root = tmp_path / f"pos_{Path(rel_mod).parent.name}"
        shutil.copytree(REPO_ROOT / "quantfunc", pos_root / "quantfunc")
        (pos_root / rel_mod).write_text(orig_src.replace(anchor, anchor + "import math\n", 1), encoding="utf-8")
        pos_env = dict(env)
        pos_env["PYTHONPATH"] = str(pos_root)
        pos_proc = subprocess.run(
            [sys.executable, "-c", cold_script], cwd=str(pos_root), env=pos_env, capture_output=True, text=True, check=False
        )
        assert pos_proc.returncode == 0, f"Positive import math control failed:\n{pos_proc.stderr}"

        # Negative mutation: injecting `import numpy` after __future__ MUST fail with ModuleNotFoundError (NOT SyntaxError!)
        mut_root = tmp_path / f"mut_{Path(rel_mod).parent.name}"
        shutil.copytree(REPO_ROOT / "quantfunc", mut_root / "quantfunc")
        (mut_root / rel_mod).write_text(orig_src.replace(anchor, anchor + "import numpy\n", 1), encoding="utf-8")
        mut_env = dict(env)
        mut_env["PYTHONPATH"] = str(mut_root)
        mut_proc = subprocess.run(
            [sys.executable, "-c", cold_script],
            cwd=str(mut_root),
            env=mut_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert mut_proc.returncode != 0, f"M-TOPLEVEL-NUMPY failed to catch top-level import numpy in {rel_mod}"
        assert "SyntaxError" not in mut_proc.stderr and "numpy" in mut_proc.stderr


# ── S02: ImageSR 2.0 Zero-NumPy, 27/26 Timesteps, 4B/Flash & Wavelet Muts ───


def test_imagesr_pipeline_zero_numpy_26_steps_and_wavelet_mutations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    img4b = _make_imagesr_4b_ckpt(tmp_path / "kandinsky_imagesr_4b.safetensors")
    imgfl = _make_imagesr_flash_ckpt(tmp_path / "kandinsky_imagesr_flash.safetensors")
    fvae = _make_flux1_vae_ckpt(tmp_path / "flux1_vae.safetensors")
    _, _, vcfg = m_vsr.load_vsr_preset("kandinsky_imagesr")

    # 1. All 27 (scale, creativity) golden anchors + ALL 52 decimal +/-1e-6 endpoints PASS & +/-2e-6 REJECT
    golden_27 = {
        1: [0.005, 0.015, 0.025, 0.035, 0.05, 0.07, 0.086, 0.1, 0.118],
        2: [0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.3],
        4: [0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38],
    }
    for fac in (1, 2, 4):
        for cr in range(9):
            t = p_ksr.resolve_imagesr_timestep(vcfg, fac, creativity=cr)
            assert t == pytest.approx(golden_27[fac][cr], abs=1e-12)
    from decimal import Decimal

    baked = [float(v) for v in vcfg["baked_timesteps"]]
    assert len(baked) == 26
    for bt in baked:
        bt_dec = Decimal(str(bt))
        assert p_ksr.resolve_imagesr_timestep(
            vcfg, 4, one_step_t=float(bt_dec + Decimal("0.000001"))
        ) == pytest.approx(bt, abs=1e-12)
        assert p_ksr.resolve_imagesr_timestep(
            vcfg, 4, one_step_t=float(bt_dec - Decimal("0.000001"))
        ) == pytest.approx(bt, abs=1e-12)
        with pytest.raises(ValueError, match="tolerance"):
            p_ksr.resolve_imagesr_timestep(vcfg, 4, one_step_t=float(bt_dec + Decimal("0.000001000001")))
        with pytest.raises(ValueError, match="tolerance"):
            p_ksr.resolve_imagesr_timestep(vcfg, 4, one_step_t=float(bt_dec + Decimal("0.000002")))
        with pytest.raises(ValueError, match="tolerance"):
            p_ksr.resolve_imagesr_timestep(vcfg, 4, one_step_t=float(bt_dec - Decimal("0.000002")))
    with pytest.raises(ValueError, match="mutually exclusive"):
        p_ksr.resolve_imagesr_timestep(vcfg, 4, creativity=4, one_step_t=0.244)
    for bad_cr in (-1, 9, True, 1.5):
        with pytest.raises(ValueError):
            p_ksr.resolve_imagesr_timestep(vcfg, 4, creativity=bad_cr)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        p_ksr.resolve_imagesr_timestep(vcfg, 8)

    # 2. Zero-NumPy end-to-end 4B & Flash 2B: B=2 split to B=1, tile_overlap=0 no seam, RGBA & NaN-alpha guard
    sf = float(vcfg["vae_scaling_factor"])
    assert float(vcfg["vae_shift_factor"]) == 0.0
    dit_calls_4b: list[tuple[tuple[int, ...], float]] = []

    def _mock_enc(pix_bthwc: torch.Tensor) -> torch.Tensor:
        b, t, h, w, _ = pix_bthwc.shape
        # Deterministic linear map scaled by sf (shift=0.0)
        mean_rgb = pix_bthwc.permute(0, 4, 1, 2, 3)  # [1, 3, 1, H, W]
        down = F.avg_pool2d(mean_rgb[:, :, 0], kernel_size=8, stride=8).unsqueeze(2)
        lat = down.repeat(1, 6, 1, 1, 1)[:, :16] * sf
        return lat

    def _mock_dit_4b(z_lq: torch.Tensor, ts: float) -> torch.Tensor:
        dit_calls_4b.append((tuple(z_lq.shape), ts))
        return torch.zeros_like(z_lq)

    def _mock_dec(z_hr: torch.Tensor) -> torch.Tensor:
        unscaled = z_hr / sf
        up = F.interpolate(unscaled[:, :3, 0], scale_factor=8, mode="nearest").unsqueeze(2)
        return up.permute(0, 2, 3, 4, 1).clamp(0.0, 1.0)

    xfm_4b = m_ksr.QuantFuncKandinskyImageSRTransformer(dit_path=img4b, vae_path=fvae, _auto_load_lib=False)
    pipe_4b = p_ksr.QuantFuncKandinskyImageSRPipeline(
        xfm_4b, runner={"encode": _mock_enc, "dit": _mock_dit_4b, "decode": _mock_dec}
    )

    dit_calls_fl: list[tuple[tuple[int, ...], float]] = []
    xfm_fl = m_ksr.QuantFuncKandinskyImageSRTransformer(dit_path=imgfl, vae_path=fvae, _auto_load_lib=False)
    pipe_fl = p_ksr.QuantFuncKandinskyImageSRPipeline(
        xfm_fl,
        runner={
            "encode": _mock_enc,
            "dit": lambda z, ts: (dit_calls_fl.append((tuple(z.shape), ts)) or torch.zeros_like(z)),
            "decode": _mock_dec,
        },
    )

    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "numpy", None)
        # B=2 RGBA constant colors (distinct per batch item) + tile_overlap=0 -> zero seam, exact batch order
        img_a = torch.full((1, 64, 64, 4), 0.25)
        img_b = torch.full((1, 64, 64, 4), 0.75)
        batch_in = torch.cat([img_a, img_b], dim=0)
        out_4b = pipe_4b(batch_in, upscale_factor=2, tile_size=64, tile_overlap=0, color_correction="none")
        assert tuple(out_4b.shape) == (2, 128, 128, 4)
        assert all(shp[0] == 1 for shp, _ in dit_calls_4b)
        assert torch.allclose(out_4b[0, ..., :3], torch.full((128, 128, 3), 0.25), atol=1e-5)
        assert torch.allclose(out_4b[1, ..., :3], torch.full((128, 128, 3), 0.75), atol=1e-5)
        assert torch.allclose(out_4b[0, ..., 3], torch.full((128, 128), 0.25), atol=1e-5)

        # Flash 2B: B=2 -> exactly 1 DiT call per sample (total 2 calls, each B=1), padded >= 496
        out_fl = pipe_fl(batch_in[..., :3], upscale_factor=2, tile_size=256, tile_overlap=64, color_correction="auto")
        assert tuple(out_fl.shape) == (2, 128, 128, 3)
        assert len(dit_calls_fl) == 2
        assert all(shp[0] == 1 and shp[3] >= 62 and shp[4] >= 62 for shp, _ in dit_calls_fl)

        # Empty dims & NaN/Inf in Alpha rejected fail-closed BEFORE splitting alpha
        with pytest.raises(ValueError, match="non-empty"):
            pipe_4b(torch.zeros((0, 32, 32, 3)), tile_size=64, tile_overlap=0)
        bad_rgba = torch.full((1, 32, 32, 4), 0.5)
        bad_rgba[0, 0, 0, 3] = float("nan")
        with pytest.raises(ValueError, match="NaN or Inf"):
            pipe_4b(bad_rgba, tile_size=64, tile_overlap=0)
        with pytest.raises(ValueError, match="tile_overlap"):
            pipe_4b(img_a, tile_size=64, tile_overlap=64)

    # 3. Wavelet strict_dilations=True parity (16x64, 64x64, 256x256) + 16x64 mutation + >=128 native mock + legacy parity
    for h, w in ((16, 64), (64, 64), (256, 256)):
        gen = torch.Generator().manual_seed(h * 100 + w)
        sr_img = torch.rand((1, h, w, 3), generator=gen)
        ref_img = torch.rand((1, h, w, 3), generator=gen)
        got = m_vsr.apply_vsr_color_fix_streaming(
            sr_img, ref_img, mode="wavelet", fidelity_blend=1.0, wavelet_levels=5, strict_dilations=True
        )
        expected = _mit_wavelet_ref(sr_img[0], ref_img[0]).unsqueeze(0)
        assert float((got - expected).abs().max().item()) <= 1e-6

    # Mutation M-WAVELET on 16x64 low-frequency gradient: clamping r=16 to 15 (or breaking) OR box blur MUST fail!
    y_grad = torch.linspace(0.0, 1.0, 16).view(16, 1, 1).expand(16, 64, 3)
    x_grad = torch.linspace(0.0, 1.0, 64).view(1, 64, 1).expand(16, 64, 3)
    sr_16 = (0.3 * y_grad + 0.5 * x_grad).clamp(0.0, 1.0)
    ref_16 = (0.8 * y_grad + 0.1 * (1.0 - x_grad)).clamp(0.0, 1.0)
    exact_16 = m_vsr._color_fix_frame_torch(
        sr_16, ref_16, mode="wavelet", luminance_weight=0.8, fidelity_blend=1.0, wavelet_levels=5,
        torch_mod=torch, strict_dilations=True,
    )
    assert float((exact_16 - _mit_wavelet_ref(sr_16, ref_16)).abs().max().item()) <= 1e-6
    # Mutated (a): clamping r to min(r, h-1)=15 instead of 16
    delta_clamped = (ref_16 - sr_16).permute(2, 0, 1).unsqueeze(0)
    for r in (1, 2, 4, 8, 15):
        delta_clamped = m_vsr._wavelet_blur_2d(delta_clamped, r, torch, strict_dilations=True)
    clamped_16 = (sr_16 + delta_clamped.squeeze(0).permute(1, 2, 0)).clamp(0.0, 1.0)
    assert float((clamped_16 - exact_16).abs().max().item()) > 1e-3
    # Mutated (b): legacy box blur (strict_dilations=False)
    box_16 = m_vsr._color_fix_frame_torch(
        sr_16, ref_16, mode="wavelet", luminance_weight=0.8, fidelity_blend=1.0, wavelet_levels=5,
        torch_mod=torch, strict_dilations=False,
    )
    assert float((box_16 - exact_16).abs().max().item()) > 1e-2

    # Native dispatch mock: >=128 calls qf_vsr_color_fix, <128 makes 0 native calls
    native_cf_calls: list[tuple[int, int]] = []

    class _MockCfLib:
        def qf_default_vsr_color_fix_params(self) -> capi_mod.QFVsrColorFixParams:
            return capi_mod.QFVsrColorFixParams()

        def qf_vsr_color_fix(self, p_ptr: Any) -> int:
            p = p_ptr._obj
            native_cf_calls.append((int(p.dims[2]), int(p.dims[3])))
            ctypes.memmove(p.dst_frames, p.src_frames, int(p.src_frames_bytes))
            return capi_mod.QF_OK

    mock_cf_lib = _MockCfLib()
    monkeypatch.setattr(m_vsr, "has_vsr_capi", lambda _lib: True)
    m_vsr.apply_vsr_color_fix_streaming(
        torch.rand(1, 64, 64, 3), torch.rand(1, 64, 64, 3),
        mode="wavelet", strict_dilations=True, lib=mock_cf_lib,
    )
    assert native_cf_calls == []
    m_vsr.apply_vsr_color_fix_streaming(
        torch.rand(1, 128, 128, 3), torch.rand(1, 128, 128, 3),
        mode="wavelet", strict_dilations=True, lib=mock_cf_lib,
    )
    assert native_cf_calls == [(128, 128)]

    # Legacy default (strict_dilations=False) bit-exact identical to explicit False
    s_leg = torch.rand(1, 32, 32, 3)
    r_leg = torch.rand(1, 32, 32, 3)
    out_def = m_vsr.apply_vsr_color_fix_streaming(s_leg, r_leg, mode="wavelet")
    out_false = m_vsr.apply_vsr_color_fix_streaming(s_leg, r_leg, mode="wavelet", strict_dilations=False)
    assert torch.equal(out_def, out_false)

    # 6. M-SHIFT mutation on real _native_vae_encode_5d & _native_vae_decode_5d (shift=0.0 vs 0.1159)
    captured_decode_lat: list[torch.Tensor] = []

    class _ShiftProbeVaeCtx:
        def encode(self, **kw: Any) -> None:
            # Fill raw latent with constant 1.0 float32
            n = int(kw["latent_out_capacity"]) // 4
            buf = (ctypes.c_float * n).from_address(int(kw["latent_out_ptr"]))
            for i in range(n):
                buf[i] = 1.0

        def new_decode_params(self) -> capi_mod.QFVaeDecodeParams:
            return capi_mod.QFVaeDecodeParams(struct_size=ctypes.sizeof(capi_mod.QFVaeDecodeParams))

        def decode(self, dp: capi_mod.QFVaeDecodeParams) -> None:
            d0, d1, d2, d3, d4 = (int(dp.dims[i]) for i in range(5))
            n = d0 * d1 * d2 * d3 * d4
            vals = (ctypes.c_float * n).from_address(int(dp.latent_in))
            captured_decode_lat.append(torch.tensor(list(vals), dtype=torch.float32))
            ctypes.memset(dp.pixels_out, 0, int(dp.pixels_out_capacity))

    probe_vae = _ShiftProbeVaeCtx()
    enc_0 = m_ksr._native_vae_encode_5d(
        probe_vae, torch.zeros(1, 1, 16, 16, 3), c_lat=16, t_lat=1, h_lat=2, w_lat=2,
        scaling_factor=0.3611, shift_factor=0.0, torch_mod=torch,
    )
    enc_mut = m_ksr._native_vae_encode_5d(
        probe_vae, torch.zeros(1, 1, 16, 16, 3), c_lat=16, t_lat=1, h_lat=2, w_lat=2,
        scaling_factor=0.3611, shift_factor=0.1159, torch_mod=torch,
    )
    assert float(enc_0.mean().item()) == pytest.approx(0.3611, abs=1e-6)
    assert float(enc_mut.mean().item()) == pytest.approx((1.0 - 0.1159) * 0.3611, abs=1e-6)
    assert abs(float(enc_0.mean().item()) - float(enc_mut.mean().item())) > 0.04

    m_ksr._native_vae_decode_5d(
        probe_vae, torch.full((1, 16, 1, 2, 2), 0.3611), out_t=1, out_h=16, out_w=16,
        scaling_factor=0.3611, shift_factor=0.0, torch_mod=torch,
    )
    m_ksr._native_vae_decode_5d(
        probe_vae, torch.full((1, 16, 1, 2, 2), 0.3611), out_t=1, out_h=16, out_w=16,
        scaling_factor=0.3611, shift_factor=0.1159, torch_mod=torch,
    )
    assert float(captured_decode_lat[0].mean().item()) == pytest.approx(1.0, abs=1e-6)
    assert float(captured_decode_lat[1].mean().item()) == pytest.approx(1.1159, abs=1e-6)

    # 7. one_step_t edge rejections (0.0, 1.0, NaN, True) + all color_correction modes (lab/oklab/adain)
    for bad_t in (0.0, 1.0, float("nan"), True):
        with pytest.raises(ValueError):
            p_ksr.resolve_imagesr_timestep(vcfg, 2, one_step_t=bad_t)

    pipe_cc = p_ksr.QuantFuncKandinskyImageSRPipeline(
        xfm_4b,
        runner={
            "encode": lambda p: torch.zeros(1, 16, 1, p.shape[2] // 8, p.shape[3] // 8),
            "dit": lambda z, _t: torch.zeros_like(z),
            "decode": lambda z: torch.full((1, 1, z.shape[3] * 8, z.shape[4] * 8, 3), 0.7),
        },
    )
    for cc_mode in ("lab", "oklab", "adain"):
        cc_out = pipe_cc(torch.full((1, 32, 32, 3), 0.4), upscale_factor=1, tile_size=64, tile_overlap=0, color_correction=cc_mode)
        assert tuple(cc_out.shape) == (1, 32, 32, 3) and torch.isfinite(cc_out).all()

    # 8. 4B multi-tile with tile_overlap > 0 + Flash multi-tile tile_overlap=0 + P0 dark-dot regression (16px overlap @ 2048/4096)
    const_runner = {
        "encode": lambda p: torch.full((1, 16, 1, p.shape[2] // 8, p.shape[3] // 8), 0.8),
        "dit": lambda z, _t: torch.zeros_like(z),
        "decode": lambda z: torch.full((1, 1, z.shape[3] * 8, z.shape[4] * 8, 3), 0.8),
    }
    pipe_4b_tile = p_ksr.QuantFuncKandinskyImageSRPipeline(xfm_4b, runner=const_runner)
    out_4b_ov = pipe_4b_tile(
        torch.full((1, 96, 96, 3), 0.8), upscale_factor=1, tile_size=64, tile_overlap=16, color_correction="none"
    )
    assert float((out_4b_ov - 0.8).abs().max().item()) < 1e-5

    # P0 crossing-center regression: 4B tiled at tile_size=2048, tile_overlap=16 (2x2 tiles -> 4080x4080)
    # Using analytical 2x2 _boundary_aware_window at 2048 & 4096 AND real _run_4b_single / _flash_vae_pass!
    for big_ts in (2048, 4096):
        ov_px = 16
        stride_px = big_ts - ov_px
        full_side = stride_px + big_ts
        acc = torch.zeros((full_side, full_side), dtype=torch.float32)
        wt = torch.zeros((full_side, full_side), dtype=torch.float32)
        for ri, y0 in enumerate((0, stride_px)):
            for ci, x0 in enumerate((0, stride_px)):
                w = p_ksr._boundary_aware_window(
                    big_ts, big_ts, top=(ri == 0), bottom=(ri == 1), left=(ci == 0), right=(ci == 1),
                    device=torch.device("cpu"), torch_mod=torch,
                )
                acc[y0 : y0 + big_ts, x0 : x0 + big_ts] += 0.8 * w
                wt[y0 : y0 + big_ts, x0 : x0 + big_ts] += w
        # Verify the exact crossing center fails with min=1e-8/1e-6 (dark dot) and passes <1e-5 with min=1e-20!
        reconstructed = acc / wt.clamp(min=1e-20)
        assert float((reconstructed - 0.8).abs().max().item()) < 1e-5
        if big_ts == 4096:
            # Mutation M-CLAMP-1E8: reverting 1e-20 -> 1e-8 creates severe dark crossing dots (> 0.1 error)!
            mutated_1e8 = acc / wt.clamp(min=1e-8)
            assert float((mutated_1e8 - 0.8).abs().max().item()) > 0.1

    # Verify CUDA default stream maps to _CUDA_STREAM_LEGACY == 1 via reused _current_cuda_stream_ptr
    fake_cuda_dev = SimpleNamespace(type="cuda", index=0)
    fake_torch_cuda = SimpleNamespace(
        cuda=SimpleNamespace(current_stream=lambda _dev: SimpleNamespace(cuda_stream=0))
    )
    assert m_vsr._current_cuda_stream_ptr(fake_cuda_dev, fake_torch_cuda) == 1

    # Verify native_wavelet_min_side preset key is genuinely wired (raising it to 256 disables native on 128x128)
    native_cf_calls.clear()
    orig_ms = xfm_fl.vsr_config["native_wavelet_min_side"]
    xfm_fl.vsr_config["native_wavelet_min_side"] = 256
    try:
        pipe_ms = p_ksr.QuantFuncKandinskyImageSRPipeline(xfm_fl, runner=const_runner)
        pipe_ms._runtime.lib = mock_cf_lib
        pipe_ms(torch.full((1, 128, 128, 3), 0.8), upscale_factor=1, tile_size=256, tile_overlap=0, color_correction="wavelet")
        assert native_cf_calls == []  # 128 < 256 -> stayed on PyTorch!
    finally:
        xfm_fl.vsr_config["native_wavelet_min_side"] = orig_ms

    # Real 4B pipeline call with tile_size=2048, tile_overlap=16 on 2064x2064 (2x2 crossing center!)
    out_4b_big = pipe_4b_tile(
        torch.full((1, 2064, 2064, 3), 0.8), upscale_factor=1, tile_size=2048, tile_overlap=16, color_correction="none"
    )
    assert float((out_4b_big - 0.8).abs().max().item()) < 1e-5

    # Real Flash 2B multi-tile: tile_overlap=0 AND tile_size=2048, tile_overlap=16 (crossing center <1e-5!)
    pipe_fl_tile = p_ksr.QuantFuncKandinskyImageSRPipeline(xfm_fl, runner=const_runner)
    out_fl_ov0 = pipe_fl_tile(
        torch.full((1, 512, 512, 3), 0.8), upscale_factor=1, tile_size=256, tile_overlap=0, color_correction="none"
    )
    assert float((out_fl_ov0 - 0.8).abs().max().item()) < 1e-5
    out_fl_big = pipe_fl_tile(
        torch.full((1, 2064, 2064, 3), 0.8), upscale_factor=1, tile_size=2048, tile_overlap=16, color_correction="none"
    )
    assert float((out_fl_big - 0.8).abs().max().item()) < 1e-5


# ── S03: VSR 2.0 Full Matrix, Sizing, Temporal, Rational FPS & Mutations ────


def test_vsr_pipeline_full_matrix_sizing_temporal_and_mutations(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # 0. Phase 1 strictly has NO use_nabla parameter
    for fn in (
        p_ksr.QuantFuncKandinskyVideoSRPipeline.__call__,
        p_ksr.QuantFuncKandinskyVideoSRPipeline.from_pretrained,
        p_ksr.QuantFuncKandinskyVideoSRPipeline.upscale_video,
    ):
        assert "use_nabla" not in inspect.signature(fn).parameters

    # 1. Non-constant n_grid=10 PiFlow DXPolicy exact 85+43 substeps + DDPM & shift mutations
    sched = p_ksr.PiflowScheduler(shift=5.0, n_grid=10, eps=1e-6, final_step_size_scale=0.5, num_policy_substeps=128)
    sigmas = sched.set_timesteps(2)
    assert sigmas[0] == pytest.approx(1.0, abs=1e-6)
    assert sigmas[1] == pytest.approx(5.0 / 7.0, abs=1e-6)

    x0 = torch.randn(1, 64, 2, 4, 4, generator=torch.Generator().manual_seed(7))
    # Non-constant velocity across grid axis (grid*64 + c layout!)
    grid_factors = torch.linspace(0.2, 2.0, 10).view(1, 10, 1, 1, 1, 1)
    ch_factors = torch.linspace(0.5, 1.5, 64).view(1, 1, 64, 1, 1, 1)
    v_grid_major = (grid_factors * ch_factors * torch.ones(1, 10, 64, 2, 4, 4)).reshape(1, 640, 2, 4, 4)
    # Transposed c*10 + grid mutation MUST produce a distinctly different output!
    v_chan_major = (grid_factors * ch_factors * torch.ones(1, 10, 64, 2, 4, 4)).permute(0, 2, 1, 3, 4, 5).reshape(1, 640, 2, 4, 4)
    x1 = sched.step(v_grid_major, 0, x0)
    x2 = sched.step(v_grid_major * 0.5, 1, x1)
    assert sched.last_substep_counts == [85, 43]
    assert torch.isfinite(x2).all()
    sched_mut = p_ksr.PiflowScheduler(shift=5.0, n_grid=10, eps=1e-6, final_step_size_scale=0.5, num_policy_substeps=128)
    sched_mut.set_timesteps(2)
    x1_mut = sched_mut.step(v_chan_major, 0, x0)
    assert float((x1 - x1_mut).abs().max().item()) > 1e-2

    # Mutation M-PIFLOW-SHIFT: shift=3.5 produces a distinctly different schedule & output
    sched_35 = p_ksr.PiflowScheduler(shift=3.5, n_grid=10, eps=1e-6, final_step_size_scale=0.5, num_policy_substeps=128)
    s35 = sched_35.set_timesteps(2)
    assert abs(s35[1] - sigmas[1]) > 0.05

    # Mutation M-DDPM: sqrt(1 - 0.7^2) != sqrt(1 - 0.7) != (1 - 0.7)
    lq = torch.full((1, 64, 1, 2, 2), 2.0)
    nz = torch.full((1, 64, 1, 2, 2), 1.0)
    x_ddpm = p_ksr.degrade_lq_latent(lq, nz, noise_scale=0.7, noise_type="ddpm")
    assert float(x_ddpm.mean().item()) == pytest.approx(math.sqrt(1.0 - 0.49) * 2.0 + 0.7, abs=1e-6)
    assert abs(float(x_ddpm.mean().item()) - (math.sqrt(0.3) * 2.0 + 0.7)) > 0.3
    assert abs(float(x_ddpm.mean().item()) - (0.3 * 2.0 + 0.7)) > 0.8

    # 2. VSR 1.0 companion scheduler_config.json (shift=3.5) vs VSR 2.0 default (5.0) vs Teacher (out=64)
    v1_dir = tmp_path / "vsr1"
    v1_dit = _make_vsr_dit_ckpt(v1_dir / "kandinsky_vsr_v1.safetensors", out_ch=640)
    (v1_dir / "scheduler_config.json").write_text(json.dumps({"shift": 3.5, "nfe": 2}), encoding="utf-8")
    kvae = _make_kvae3d_ckpt(tmp_path / "kvae3d.safetensors")
    xfm_v1 = m_ksr.QuantFuncKandinskyVideoSRTransformer(dit_path=v1_dit, vae_path=kvae, _auto_load_lib=False)
    assert xfm_v1.sampling_settings["shift"] == pytest.approx(3.5)

    v2_dit = _make_vsr_dit_ckpt(tmp_path / "kandinsky_vsr_v2.safetensors", out_ch=640)
    xfm_v2 = m_ksr.QuantFuncKandinskyVideoSRTransformer(dit_path=v2_dit, vae_path=kvae, _auto_load_lib=False)
    assert xfm_v2.sampling_settings["shift"] == pytest.approx(5.0)

    # Distilled steps!=2 warns and locks to 2 NFE; companion JSON {"nfe": 4} is ALSO locked to 2!
    v_nfe4_dir = tmp_path / "vsr_nfe4"
    v_nfe4_dit = _make_vsr_dit_ckpt(v_nfe4_dir / "kandinsky_vsr_nfe4.safetensors", out_ch=640)
    (v_nfe4_dir / "scheduler_config.json").write_text(json.dumps({"shift": 5.0, "nfe": 4}), encoding="utf-8")
    xfm_nfe4 = m_ksr.QuantFuncKandinskyVideoSRTransformer(dit_path=v_nfe4_dit, vae_path=kvae, _auto_load_lib=False)
    nfe4_steps_seen: list[int] = []
    pipe_nfe4 = p_ksr.QuantFuncKandinskyVideoSRPipeline(
        xfm_nfe4,
        runner={
            "encode": lambda p: torch.zeros(1, 64, 1, p.shape[2] // 16, p.shape[3] // 16),
            "dit": lambda x, sig, idx, tot: (nfe4_steps_seen.append(idx) or torch.zeros(1, 640, x.shape[2], x.shape[3], x.shape[4])),
            "decode": lambda z, out_frames: torch.full((1, out_frames, z.shape[3] * 16, z.shape[4] * 16, 3), 0.5),
        },
    )
    pipe_nfe4(torch.zeros(1, 64, 64, 3), scale="2x", num_inference_steps=2)
    assert nfe4_steps_seen == [0, 1]

    dist_steps_seen: list[int] = []
    pipe_v2 = p_ksr.QuantFuncKandinskyVideoSRPipeline(
        xfm_v2,
        runner={
            "encode": lambda p: torch.zeros(1, 64, 1, p.shape[2] // 16, p.shape[3] // 16),
            "dit": lambda x, sig, idx, tot: (dist_steps_seen.append(idx) or torch.zeros(1, 640, x.shape[2], x.shape[3], x.shape[4])),
            "decode": lambda z, out_frames: torch.full((1, out_frames, z.shape[3] * 16, z.shape[4] * 16, 3), 0.5),
        },
    )
    with caplog.at_level(logging.WARNING):
        pipe_v2(torch.zeros(1, 64, 64, 3), scale="2x", num_inference_steps=5)
    assert dist_steps_seen == [0, 1]
    assert any("calibrated nfe=2" in rec.message for rec in caplog.records)

    # Teacher out=64 runs steps-1 (5 -> 4) FlowMatch Euler steps
    teacher_dit = _make_vsr_dit_ckpt(tmp_path / "kandinsky_vsr_teacher.safetensors", out_ch=64)
    xfm_t = m_ksr.QuantFuncKandinskyVideoSRTransformer(dit_path=teacher_dit, vae_path=kvae, _auto_load_lib=False)
    assert xfm_t.mode == "teacher" and xfm_t.n_grid == 1
    teacher_steps_seen: list[float] = []
    pipe_t = p_ksr.QuantFuncKandinskyVideoSRPipeline(
        xfm_t,
        runner={
            "encode": lambda p: torch.zeros(1, 64, 1, p.shape[2] // 16, p.shape[3] // 16),
            "dit": lambda x, sig, idx, tot: (teacher_steps_seen.append(sig) or torch.zeros_like(x)),
            "decode": lambda z, out_frames: torch.full((1, out_frames, z.shape[3] * 16, z.shape[4] * 16, 3), 0.4),
        },
    )
    pipe_t(torch.zeros(1, 64, 64, 3), scale="2x", num_inference_steps=5)
    assert len(teacher_steps_seen) == 4

    # 3. Single-handle LU target_scale="auto" (2x -> 4x -> 2.25x, zero DiT key leakage, single-branch missing & capacity guards)
    lu_both = _make_lu_ckpt(tmp_path / "lu_both.safetensors", branches=(2, 4))
    lu_2x_only = _make_lu_ckpt(tmp_path / "lu_2x_only.safetensors", branches=(2,))

    lu_creates: list[dict[str, Any]] = []
    lu_runs: list[tuple[float, tuple[int, ...], int, int]] = []
    sess_opts_seen: list[Any] = []

    class _MockKandinskyV031Lib:
        def qf_version(self) -> bytes:
            return b"0.0.31"

        def qf_last_error(self) -> bytes:
            return b""

        def qf_auth_configure(self, _p: Any) -> int:
            return capi_mod.QF_OK

        def qf_xfm_create(self, _p: Any, out: Any) -> int:
            out._obj.value = 0x1111
            return capi_mod.QF_OK

        def qf_xfm_destroy(self, _h: Any) -> None:
            pass

        def qf_xfm_session_begin(self, _h: Any, bp: Any, out_s: Any) -> int:
            raw = bp._obj.options_json
            sess_opts_seen.append(json.loads(raw.decode("utf-8")) if raw else None)
            out_s._obj.value = 0x2222
            return capi_mod.QF_OK

        def qf_xfm_step(self, _s: Any, sp: Any) -> int:
            ctypes.memset(sp._obj.velocity_out, 0, int(sp._obj.velocity_out_capacity))
            return capi_mod.QF_OK

        def qf_xfm_session_end(self, _s: Any) -> int:
            return capi_mod.QF_OK

        def qf_default_vae_create_params(self) -> Any:
            return capi_mod.QFVaeCreateParams(struct_size=ctypes.sizeof(capi_mod.QFVaeCreateParams))

        def qf_default_vae_decode_params(self) -> Any:
            return capi_mod.QFVaeDecodeParams(struct_size=ctypes.sizeof(capi_mod.QFVaeDecodeParams))

        def qf_default_vae_decode_batch_params(self) -> Any:
            return capi_mod.QFVaeDecodeBatchParams(struct_size=ctypes.sizeof(capi_mod.QFVaeDecodeBatchParams))

        def qf_default_vae_encode_params(self) -> Any:
            return capi_mod.QFVaeEncodeParams(struct_size=ctypes.sizeof(capi_mod.QFVaeEncodeParams))

        def qf_vae_estimate_vram(self, *_a: Any) -> int:
            return capi_mod.QF_OK

        def qf_vae_create(self, _p: Any, out: Any) -> int:
            out._obj.value = 0x3333
            return capi_mod.QF_OK

        def qf_vae_destroy(self, _h: Any) -> None:
            pass

        def qf_vae_encode(self, _v: Any, ep: Any) -> int:
            ctypes.memset(ep._obj.latent_out, 0, int(ep._obj.latent_out_capacity))
            return capi_mod.QF_OK

        def qf_vae_decode(self, _v: Any, dp: Any) -> int:
            ctypes.memset(dp._obj.pixels_out, 0, int(dp._obj.pixels_out_capacity))
            return capi_mod.QF_OK

        def qf_vae_has_encoder(self, _v: Any, out: Any) -> int:
            out._obj.value = 1
            return capi_mod.QF_OK

        def qf_vae_query_encode_output_shape(self, _v: Any, _p: Any, _d: Any, _b: Any) -> int:
            return capi_mod.QF_OK

        def qf_vae_query_output_shape(self, _v: Any, _p: Any, _d: Any, _b: Any) -> int:
            return capi_mod.QF_OK

        def qf_vae_decode_batch(self, _v: Any, _p: Any) -> int:
            return capi_mod.QF_OK

        def qf_vae_unload_vram(self, _v: Any, _b: int, out: Any) -> int:
            out._obj.value = 0
            return capi_mod.QF_OK

        def qf_vae_resident_vram_bytes(self, _v: Any, out: Any) -> int:
            out._obj.value = 0
            return capi_mod.QF_OK

        def qf_default_upscaler_create_params(self) -> Any:
            return capi_mod.QFUpscalerCreateParams(struct_size=ctypes.sizeof(capi_mod.QFUpscalerCreateParams))

        def qf_default_upscaler_run_params(self) -> Any:
            return capi_mod.QFUpscalerRunParams(struct_size=ctypes.sizeof(capi_mod.QFUpscalerRunParams))

        def qf_upscaler_create(self, p: Any, out: Any) -> int:
            cfg = json.loads(p._obj.config_json.decode("utf-8"))
            lu_creates.append(cfg)
            out._obj.value = 0x4444
            return capi_mod.QF_OK

        def qf_upscaler_destroy(self, _u: Any) -> None:
            pass

        def qf_upscaler_run(self, _u: Any, rp: Any) -> int:
            p = rp._obj
            lu_runs.append((float(p.scale_override), tuple(int(p.in_dims[i]) for i in range(5)), int(p.target_latent_h), int(p.target_latent_w)))
            ctypes.memset(p.latent_out, 0, int(p.latent_out_capacity))
            return capi_mod.QF_OK

        def qf_upscaler_estimate_vram(self, _p: Any, _o: Any) -> int:
            return capi_mod.QF_OK

        def qf_upscaler_unload_vram(self, _u: Any, _b: int, out: Any) -> int:
            out._obj.value = 0
            return capi_mod.QF_OK

        def qf_upscaler_resident_vram_bytes(self, _u: Any, out: Any) -> int:
            out._obj.value = 0
            return capi_mod.QF_OK

    mock_lib = _MockKandinskyV031Lib()
    xfm_lu = m_ksr.QuantFuncKandinskyVideoSRTransformer(
        dit_path=v2_dit, vae_path=kvae, latent_upscaler_path=lu_both, lib=mock_lib, _auto_load_lib=False
    )
    try:
        assert len(lu_creates) == 1
        assert lu_creates[0]["target_scale"] == "auto"
        assert set(lu_creates[0].keys()) <= m_ksr.KANDINSKY_UPSCALER_CONFIG_ALLOWLIST
        assert "model_arch" not in lu_creates[0] and "attention_backend" not in lu_creates[0]

        pipe_lu = p_ksr.QuantFuncKandinskyVideoSRPipeline(xfm_lu, lib=mock_lib)
        o2 = pipe_lu(torch.zeros(1, 64, 64, 3), scale="2x", overlap=0.0)
        o4 = pipe_lu(torch.zeros(1, 64, 64, 3), scale="4x", overlap=0.0)
        o225 = pipe_lu(torch.zeros(1, 64, 64, 3), scale="2.25x", overlap=0.0)
        assert tuple(o2.shape) == (1, 128, 128, 3)
        assert tuple(o4.shape) == (1, 256, 256, 3)
        assert tuple(o225.shape) == (1, 144, 144, 3)
        assert len(lu_creates) == 1  # single handle across 2x -> 4x -> 2.25x!
        assert [r[0] for r in lu_runs] == [2.0, 4.0, 2.0]
        assert all(opts is not None and "sparse" not in opts for opts in sess_opts_seen)
        # Engine contract: dit_session passes PIXEL num_frames = (num_frames_lat - 1) * 4 + 1 (1->1, 2->5, 31->121)!
        assert all(opts["num_frames"] == 1 for opts in sess_opts_seen)
        # Also test multi-frame 1+4k tail padding (F=3 -> aligned_f=5 -> t_lat=2 -> pixel num_frames=5, cropped back to 3!)
        o_tail = pipe_lu(torch.zeros(3, 64, 64, 3), scale="2x", overlap=0.0)
        assert tuple(o_tail.shape) == (3, 128, 128, 3)
        assert sess_opts_seen[-1]["num_frames"] == 5
        with xfm_lu.dit_session(width_px=512, height_px=512, num_steps=2, num_frames_lat=31, dtype=torch.float32):
            pass
        assert sess_opts_seen[-1]["num_frames"] == 121

        # Bad target_latent_t / target_latent_w / non-5D out_buf rejected fail-closed
        tiny_lat = torch.zeros(1, 64, 2, 4, 4)
        with pytest.raises(ValueError, match="target_latent_t"):
            xfm_lu.upscale_latent(tiny_lat, scale=2, target_latent_t=5)
        with pytest.raises(ValueError, match="target_latent_w"):
            xfm_lu.upscale_latent(tiny_lat, scale=2, target_latent_w=99)
        with pytest.raises(ValueError, match="5D"):
            xfm_lu.upscale_latent(tiny_lat, scale=2, out_buf=torch.zeros(4))
    finally:
        xfm_lu.close()

    # Teacher native dit_session/dit_step + LU parallel device placement (devices=(1,0) -> lu_dev==1)
    xfm_t_nat = m_ksr.QuantFuncKandinskyVideoSRTransformer(
        dit_path=teacher_dit, vae_path=kvae, lib=mock_lib, _auto_load_lib=False
    )
    try:
        pipe_t_nat = p_ksr.QuantFuncKandinskyVideoSRPipeline(xfm_t_nat, lib=mock_lib)
        o_t_nat = pipe_t_nat(torch.zeros(1, 64, 64, 3), scale="2x", num_inference_steps=4, overlap=0.0)
        assert tuple(o_t_nat.shape) == (1, 128, 128, 3)
    finally:
        xfm_t_nat.close()

    lu_devs_seen: list[int] = []
    orig_lu_create = mock_lib.qf_upscaler_create
    try:
        def _cap_lu_dev(p: Any, out: Any) -> int:
            lu_devs_seen.append(int(p._obj.device_id))
            return orig_lu_create(p, out)
        mock_lib.qf_upscaler_create = _cap_lu_dev  # type: ignore[method-assign]
        xfm_lu_par = m_ksr.QuantFuncKandinskyVideoSRTransformer(
            dit_path=v2_dit, vae_path=kvae, latent_upscaler_path=lu_both,
            parallel_config=ParallelConfig(devices=(1, 0), strategy="auto"),
            sm_probe=lambda _d: 89, device_count_probe=lambda: 2,
            lib=mock_lib, _auto_load_lib=False,
        )
        try:
            assert lu_devs_seen == [1]
        finally:
            xfm_lu_par.close()
    finally:
        mock_lib.qf_upscaler_create = orig_lu_create  # type: ignore[method-assign]

    # Single-branch LU (2x only) rejects 4x fail-closed
    xfm_lu2 = m_ksr.QuantFuncKandinskyVideoSRTransformer(
        dit_path=v2_dit, vae_path=kvae, latent_upscaler_path=lu_2x_only, lib=mock_lib, _auto_load_lib=False
    )
    try:
        with pytest.raises(ValueError, match="missing from checkpoint"):
            xfm_lu2.upscale_latent(torch.zeros(1, 64, 1, 4, 4), scale=4)
    finally:
        xfm_lu2.close()

    # 4. Pixel Route (0 LU calls) + exact even sizing BEFORE target_resolution cap (hd/fullhd/2k/4k/none)
    _, _, vsr_cfg = m_vsr.load_vsr_preset("kandinsky_vsr")
    assert p_ksr.resolve_vsr_target_size(240, 426, Fraction(9, 4), None, vsr_cfg) == (540, 958)
    assert p_ksr.resolve_vsr_target_size(240, 426, Fraction(9, 4), "none", vsr_cfg) == (540, 958)
    assert p_ksr.resolve_vsr_target_size(240, 426, Fraction(9, 4), "hd", vsr_cfg) == (540, 958)
    assert p_ksr.resolve_vsr_target_size(512, 768, Fraction(9, 4), "none", vsr_cfg) == (1152, 1728)
    assert p_ksr.resolve_vsr_target_size(540, 960, Fraction(4, 1), "none", vsr_cfg) == (2160, 3840)
    assert p_ksr.resolve_vsr_target_size(540, 960, Fraction(4, 1), "4k", vsr_cfg) == (2160, 3840)
    assert p_ksr.resolve_vsr_target_size(600, 1100, Fraction(4, 1), "4k", vsr_cfg) == (2094, 3840)
    assert p_ksr.resolve_vsr_target_size(540, 960, Fraction(4, 1), "2k", vsr_cfg) == (1440, 2560)
    assert p_ksr.resolve_vsr_target_size(540, 960, Fraction(4, 1), "fullhd", vsr_cfg) == (1080, 1920)
    assert p_ksr.resolve_vsr_target_size(540, 960, Fraction(4, 1), "hd", vsr_cfg) == (720, 1280)

    # Pixel route end-to-end on small non-16x input 240x426 @ 2.25x + "hd" -> 540x958
    lu_runs_before = len(lu_runs)
    xfm_pix = m_ksr.QuantFuncKandinskyVideoSRTransformer(
        dit_path=v2_dit, vae_path=kvae, latent_upscaler_path=None, lib=mock_lib, _auto_load_lib=False
    )
    try:
        pipe_pix = p_ksr.QuantFuncKandinskyVideoSRPipeline(xfm_pix, lib=mock_lib)
        out_225_hd = pipe_pix(torch.zeros(1, 240, 426, 3), scale="2.25x", target_resolution="hd")
        assert tuple(out_225_hd.shape) == (1, 540, 958, 3)
        assert len(lu_runs) == lu_runs_before
    finally:
        xfm_pix.close()

    # 5. stitch_mode="pixels" vs "latent" dual-domain analytical reference with nonlinear sigmoid VAE
    dec_count_px = 0
    dec_count_lat = 0

    def _nl_dec_px(z: torch.Tensor, out_frames: int) -> torch.Tensor:
        nonlocal dec_count_px
        dec_count_px += 1
        up = F.interpolate(z[:, :3, 0], scale_factor=16, mode="nearest").unsqueeze(2)
        return torch.sigmoid(up).permute(0, 2, 3, 4, 1)

    def _nl_dec_lat(z: torch.Tensor, out_frames: int) -> torch.Tensor:
        nonlocal dec_count_lat
        dec_count_lat += 1
        up = F.interpolate(z[:, :3, 0], scale_factor=16, mode="nearest").unsqueeze(2)
        return torch.sigmoid(up).permute(0, 2, 3, 4, 1)

    # 2 horizontal tiles: input 256x512 @ 2x -> aspect=2.0 picks base (512,768), tile (256,384) -> 2 overlapping tiles in W!
    tile_vals = iter([torch.full((1, 64, 1, 32, 48), -2.0), torch.full((1, 64, 1, 32, 48), 2.0)])
    tile_vals_2 = iter([torch.full((1, 64, 1, 32, 48), -2.0), torch.full((1, 64, 1, 32, 48), 2.0)])

    def _make_stitch_pipe(dec_fn: Any, tv_iter: Any) -> p_ksr.QuantFuncKandinskyVideoSRPipeline:
        return p_ksr.QuantFuncKandinskyVideoSRPipeline(
            xfm_t,
            runner={
                "encode": lambda p: next(tv_iter),
                "dit": lambda x, sig, idx, tot: torch.zeros_like(x),
                "decode": dec_fn,
            },
        )

    # Set lq_noise_scale=0 via monkeypatch on preset copy so denoised latent equals exact -2 / +2
    orig_ns = xfm_t.vsr_config["lq_noise_scale"]
    xfm_t.vsr_config["lq_noise_scale"] = 0.0
    try:
        in_stitch = torch.zeros(1, 256, 512, 3)
        out_px = _make_stitch_pipe(_nl_dec_px, tile_vals)(
            in_stitch, scale="2x", num_inference_steps=2, overlap=0.2, stitch_mode="pixels"
        )
        out_lat = _make_stitch_pipe(_nl_dec_lat, tile_vals_2)(
            in_stitch, scale="2x", num_inference_steps=2, overlap=0.2, stitch_mode="latent"
        )
    finally:
        xfm_t.vsr_config["lq_noise_scale"] = orig_ns
    assert dec_count_px == 2
    assert dec_count_lat == 1
    # In the overlap center column, sigmoid(-2) and sigmoid(+2) average to 0.5 in both domains,
    # whereas at an asymmetric overlap pixel, nonlinear sigmoid(w0*-2 + w1*2) != w0*sig(-2)+w1*sig(2)!
    assert float((out_px - out_lat).abs().max().item()) > 1e-2

    # Independent pure-PyTorch narrow-band raised-cosine feather reference check (<= 1e-6) WITHOUT calling production helpers!
    def _indep_feather_1d(n: int, ov_s: int, ov_e: int) -> torch.Tensor:
        w_s = torch.ones(n, dtype=torch.float32)
        if ov_s > 0:
            t_s = (torch.arange(ov_s, dtype=torch.float32) + 0.5) / float(ov_s)
            w_s[:ov_s] = (0.5 - 0.5 * torch.cos(math.pi * t_s)).clamp(min=1e-6)
        w_e = torch.ones(n, dtype=torch.float32)
        if ov_e > 0:
            t_e = (torch.arange(ov_e, dtype=torch.float32) + 0.5) / float(ov_e)
            w_e[n - ov_e :] = (0.5 + 0.5 * torch.cos(math.pi * t_e)).clamp(min=1e-6)
        return (w_s * w_e).clamp(min=1e-6)

    w_px_0 = _indep_feather_1d(768, 0, 512).view(1, 768).expand(512, 768)
    w_px_1 = _indep_feather_1d(768, 512, 0).view(1, 768).expand(512, 768)
    acc_px_ref = torch.zeros((512, 1024), dtype=torch.float32)
    wt_px_ref = torch.zeros((512, 1024), dtype=torch.float32)
    acc_px_ref[:, 0:768] += torch.sigmoid(torch.tensor(-2.0)) * w_px_0
    wt_px_ref[:, 0:768] += w_px_0
    acc_px_ref[:, 256:1024] += torch.sigmoid(torch.tensor(2.0)) * w_px_1
    wt_px_ref[:, 256:1024] += w_px_1
    ref_px = acc_px_ref / wt_px_ref.clamp(min=1e-20)
    assert float((out_px[0, :, :, 0] - ref_px).abs().max().item()) <= 1e-6

    w_lat_0 = _indep_feather_1d(48, 0, 32).view(1, 48).expand(32, 48)
    w_lat_1 = _indep_feather_1d(48, 32, 0).view(1, 48).expand(32, 48)
    acc_lat_ref = torch.zeros((32, 64), dtype=torch.float32)
    wt_lat_ref = torch.zeros((32, 64), dtype=torch.float32)
    acc_lat_ref[:, 0:48] += (-2.0) * w_lat_0
    wt_lat_ref[:, 0:48] += w_lat_0
    acc_lat_ref[:, 16:64] += 2.0 * w_lat_1
    wt_lat_ref[:, 16:64] += w_lat_1
    ref_lat_px = F.interpolate(torch.sigmoid(acc_lat_ref / wt_lat_ref.clamp(min=1e-20))[None, None], scale_factor=16, mode="nearest")[0, 0]
    assert float((out_lat[0, :, :, 0] - ref_lat_px).abs().max().item()) <= 1e-6

    # P0 VSR multi-tile outer-corner blackening regression: 512x512->1024x1024 & 512x768->1024x1536, overlap=0.2, BOTH domains!
    orig_ns2 = xfm_t.vsr_config["lq_noise_scale"]
    xfm_t.vsr_config["lq_noise_scale"] = 0.0
    try:
        const_vsr_pipe = p_ksr.QuantFuncKandinskyVideoSRPipeline(
            xfm_t,
            runner={
                "encode": lambda p: torch.full((1, 64, 1, p.shape[2] // 16, p.shape[3] // 16), 0.8),
                "dit": lambda x, sig, idx, tot: torch.zeros_like(x),
                "decode": lambda z, out_frames: torch.full((1, out_frames, z.shape[3] * 16, z.shape[4] * 16, 3), float(z.mean().item())),
            },
        )
        for in_hw, exp_hw in (((512, 512), (1024, 1024)), ((512, 768), (1024, 1536))):
            for smode in ("pixels", "latent"):
                captured_vid: list[torch.Tensor] = []

                def _cap_writer(frames_out: torch.Tensor, **_kw: Any) -> Path:
                    captured_vid.append(frames_out.clone())
                    return tmp_path / f"const_{in_hw[0]}_{in_hw[1]}_{smode}.mp4"

                const_vsr_pipe.upscale_video(
                    "in.mp4",
                    tmp_path / f"const_{in_hw[0]}_{in_hw[1]}_{smode}.mp4",
                    preserve_audio=False,
                    _video_reader=lambda _p, hw=in_hw: (torch.full((1, hw[0], hw[1], 3), 0.8), 24.0, None, 32000),
                    _video_writer=_cap_writer,
                    scale="2x",
                    num_inference_steps=2,
                    stitch_mode=smode,
                )
                const_out = captured_vid[0]
                assert tuple(const_out.shape) == (1, exp_hw[0], exp_hw[1], 3)
                assert float((const_out - 0.8).abs().max().item()) < 1e-5
                assert float(const_out[0, 0, 0, 0].item()) == pytest.approx(0.8, abs=1e-5)
                assert float(const_out[0, 0, -1, 0].item()) == pytest.approx(0.8, abs=1e-5)
                assert float(const_out[0, -1, 0, 0].item()) == pytest.approx(0.8, abs=1e-5)
                assert float(const_out[0, -1, -1, 0].item()) == pytest.approx(0.8, abs=1e-5)
    finally:
        xfm_t.vsr_config["lq_noise_scale"] = orig_ns2

    # VSR 1.0 companion shift=3.5 end-to-end step check + _denoise_tile_latent M-DDPM check + no mutable last_output_frame_rate
    v1_sigmas_seen: list[float] = []
    pipe_v1 = p_ksr.QuantFuncKandinskyVideoSRPipeline(
        xfm_v1,
        runner={
            "encode": lambda p: torch.full((1, 64, 1, p.shape[2] // 16, p.shape[3] // 16), 2.0),
            "dit": lambda x, sig, idx, tot: (v1_sigmas_seen.append(sig) or torch.zeros(1, 640, x.shape[2], x.shape[3], x.shape[4])),
            "decode": lambda z, out_frames: torch.full((1, out_frames, z.shape[3] * 16, z.shape[4] * 16, 3), 0.5),
        },
    )
    assert not hasattr(pipe_v1, "last_output_frame_rate")
    pipe_v1(torch.zeros(1, 64, 64, 3), scale="2x", num_inference_steps=2)
    assert v1_sigmas_seen[0] == pytest.approx(1.0, abs=1e-6)
    assert v1_sigmas_seen[1] == pytest.approx(3.5 / 5.5, abs=1e-6)

    # _denoise_tile_latent M-DDPM check: with dit returning 0, denoised latent equals degrade_lq_latent(lq, noise, 0.7, "ddpm")!
    denoise_in_seen: list[torch.Tensor] = []
    pipe_ddpm = p_ksr.QuantFuncKandinskyVideoSRPipeline(
        xfm_t,
        runner={
            "encode": lambda p: torch.full((1, 64, 1, p.shape[2] // 16, p.shape[3] // 16), 2.0),
            "dit": lambda x, sig, idx, tot: (denoise_in_seen.append(x.clone()) or torch.zeros_like(x)),
            "decode": lambda z, out_frames: torch.zeros((1, out_frames, z.shape[3] * 16, z.shape[4] * 16, 3)),
        },
    )
    pipe_ddpm(torch.zeros(1, 64, 64, 3), scale="2x", num_inference_steps=2, seed=99)
    gen_chk = torch.Generator(device="cpu").manual_seed(99)
    exp_nz = torch.randn(denoise_in_seen[0].shape, generator=gen_chk, dtype=torch.float32)
    exp_ddpm = math.sqrt(1.0 - 0.49) * 2.0 + 0.7 * exp_nz
    assert float((denoise_in_seen[0] - exp_ddpm).abs().max().item()) < 1e-5

    # 6. Temporal windows single-truth rule: 200/121/16, 200/121/0, 241/121/0, 242/121/0
    for total_f, ov, exp_ov, exp_skip in (
        (200, 16, 42, 1),
        (200, 0, 42, 1),
        (241, 0, 1, 0),
        (242, 0, 0, 0),
    ):
        wins = m_vsr.plan_temporal_windows(
            total_f, 121, ov, min_window_frames=17, max_window_frames=361, window_stride=8, overlap_stride=8, max_window_overlap=60
        )
        assert len(wins) == 2
        assert wins[1]["overlap_prev"] == exp_ov
        assert wins[1]["skip_leading"] == exp_skip

    # Verify 200/121/0 preserves exact 200 frame identity continuity end-to-end
    ramp = torch.linspace(0.0, 1.0, 200).view(200, 1, 1, 1).expand(200, 16, 16, 3).contiguous()
    pipe_id = p_ksr.QuantFuncKandinskyVideoSRPipeline(
        xfm_v2,
        runner=lambda win_in, **_kw: F.interpolate(
            win_in.permute(0, 3, 1, 2), scale_factor=2.0, mode="nearest"
        ).permute(0, 2, 3, 1),
    )
    out_200 = pipe_id(ramp, scale="2x", window_frames=121, window_overlap=0)
    assert tuple(out_200.shape) == (200, 32, 32, 3)
    assert torch.allclose(out_200[:, 0, 0, 0], torch.linspace(0.0, 1.0, 200), atol=1e-5)

    # 7. Rational FPS resampling (125@25 -> 120, 2000@48000/1001 -> 1001, 1@60 -> 1) + RGBA sync + M-FPS-FLOAT mutation
    res_125, fps_125, _ = p_ksr.resample_video_frames_rational(torch.zeros(125, 4, 4, 3), 25)
    assert int(res_125.shape[0]) == 120 and fps_125 == Fraction(24, 1)

    res_ntsc, fps_ntsc, _ = p_ksr.resample_video_frames_rational(
        torch.zeros(2000, 2, 2, 3), Fraction(48000, 1001)
    )
    assert int(res_ntsc.shape[0]) == 1001 and fps_ntsc == Fraction(24, 1)

    # Mutation M-FPS-FLOAT: float division loses 1 frame on BOTH 125@25 and 2000@(48000/1001)!
    assert int(125 / (25.0 / 24.0)) == 119  # would fail == 120!
    assert int(2000 * 24.0 / float(Fraction(48000, 1001))) == 1000  # would fail == 1001!
    # Also verify end-to-end via pipeline __call__ & pure compute_effective_output_fps
    out_ntsc_pipe = pipe_id(torch.zeros(2000, 16, 16, 3), scale="2x", frame_rate=Fraction(48000, 1001))
    assert int(out_ntsc_pipe.shape[0]) == 1001
    assert p_ksr.compute_effective_output_fps(Fraction(48000, 1001), 24) == Fraction(24, 1)
    assert p_ksr.compute_effective_output_fps(Fraction(24000, 1001), 24) == Fraction(24000, 1001)

    res_1, _, _ = p_ksr.resample_video_frames_rational(torch.zeros(1, 4, 4, 3), 60.0)
    assert int(res_1.shape[0]) == 1

    # RGBA synchronized resampling + bad alpha rejection
    rgba_25 = torch.zeros(125, 16, 16, 4)
    rgba_25[:, :, :, 3] = torch.linspace(0.0, 1.0, 125).view(125, 1, 1)
    out_rgba = pipe_id(rgba_25, scale="2x", frame_rate=25.0)
    assert tuple(out_rgba.shape) == (120, 32, 32, 4)
    bad_vid_rgba = rgba_25[:5].clone()
    bad_vid_rgba[2, 0, 0, 3] = float("inf")
    with pytest.raises(ValueError, match="NaN or Inf"):
        pipe_id(bad_vid_rgba, scale="2x")


# ── S04: Shared PyAV Stereo MP4 EOF Fix + Rational Audio Trim ────────────────


def test_shared_pyav_reader_stereo_mp4_preserve_false_and_silent_video(tmp_path: Path) -> None:
    v2_dit = _make_vsr_dit_ckpt(tmp_path / "kandinsky_vsr_v2.safetensors")
    kvae = _make_kvae3d_ckpt(tmp_path / "kvae3d.safetensors")
    xfm = m_ksr.QuantFuncKandinskyVideoSRTransformer(dit_path=v2_dit, vae_path=kvae, _auto_load_lib=False)
    pipe = p_ksr.QuantFuncKandinskyVideoSRPipeline(
        xfm,
        runner=lambda win_in, **_kw: F.interpolate(
            win_in.permute(0, 3, 1, 2), scale_factor=2.0, mode="nearest"
        ).permute(0, 2, 3, 1),
    )

    # 1. Real 125f @ 25fps stereo sine-wave MP4 via export_av_mp4
    sr = 48000
    in_mp4 = tmp_path / "in_125f_25fps_stereo.mp4"
    frames_in = torch.rand(125, 32, 32, 3, generator=torch.Generator().manual_seed(11))
    t_axis = torch.linspace(0.0, 5.0, 5 * sr)
    stereo_in = torch.stack([0.3 * torch.sin(2 * math.pi * 440.0 * t_axis), 0.3 * torch.cos(2 * math.pi * 660.0 * t_axis)], dim=0)
    media_mod.export_av_mp4(frames_in, audio=stereo_in, output_path=in_mp4, fps=25.0, audio_sample_rate=sr)

    # Shared _read_video_with_audio MUST return non-empty stereo [2, N] AND exact Fraction(25, 1)
    dec_frames, dec_fps, dec_audio, dec_sr = p_vsr._read_video_with_audio(in_mp4, torch)
    assert int(dec_frames.shape[0]) == 125
    assert isinstance(dec_fps, Fraction) and dec_fps == Fraction(25, 1)
    assert dec_audio is not None and dec_audio.ndim == 2 and int(dec_audio.shape[0]) == 2 and int(dec_audio.shape[1]) > 0
    assert dec_sr == sr

    # 2. upscale_video trims PCM to exact round(120/24 * sr) == 240000 samples (spy writer + real export)
    written_calls: list[dict[str, Any]] = []

    def _spy_writer(frames_out: torch.Tensor, **kw: Any) -> Path:
        written_calls.append({"shape": tuple(frames_out.shape), **kw})
        return media_mod.export_av_mp4(frames_out, **kw)

    out_mp4 = tmp_path / "out_120f_24fps_stereo.mp4"
    pipe.upscale_video(in_mp4, out_mp4, preserve_audio=True, _video_writer=_spy_writer, scale="2x")
    assert out_mp4.is_file()
    assert written_calls[-1]["shape"] == (120, 64, 64, 3)
    assert written_calls[-1]["fps"] == pytest.approx(24.0)
    assert written_calls[-1]["audio"] is not None
    assert int(written_calls[-1]["audio"].shape[-1]) == round(120 / 24 * sr)

    # 3. Rational non-integer FPS 2000f @ Fraction(48000, 1001) -> 1001f & exact 2002000 samples!
    ntsc_audio = torch.zeros(2, 2100000, dtype=torch.float32)
    ntsc_written: list[dict[str, Any]] = []
    pipe.upscale_video(
        "synthetic_ntsc.mp4",
        tmp_path / "out_ntsc.mp4",
        preserve_audio=True,
        _video_reader=lambda _p: (torch.zeros(2000, 16, 16, 3), Fraction(48000, 1001), ntsc_audio, 48000),
        _video_writer=lambda fr, **kw: (ntsc_written.append({"f": int(fr.shape[0]), **kw}) or Path(kw["output_path"])),
        scale="2x",
        window_frames=361,
        window_overlap=0,
    )
    assert ntsc_written[0]["f"] == 1001
    assert int(ntsc_written[0]["audio"].shape[-1]) == 2002000

    # 4. preserve_audio=False & silent video (audio=None) both produce clean silent MP4
    out_no_audio = tmp_path / "out_preserve_false.mp4"
    pipe.upscale_video(in_mp4, out_no_audio, preserve_audio=False, _video_writer=_spy_writer, scale="2x")
    assert written_calls[-1]["audio"] is None and out_no_audio.is_file()

    silent_in = tmp_path / "silent_in.mp4"
    media_mod.export_av_mp4(frames_in[:10], audio=None, output_path=silent_in, fps=24.0)
    _, _, silent_aud, _ = p_vsr._read_video_with_audio(silent_in, torch)
    assert silent_aud is None
    out_silent = tmp_path / "silent_out.mp4"
    pipe.upscale_video(silent_in, out_silent, preserve_audio=True, _video_writer=_spy_writer, scale="2x")
    assert written_calls[-1]["audio"] is None and out_silent.is_file()

    # 5. Malformed sample_rate, non-Tensor audio, empty waveform & non-finite waveform rejected BEFORE GPU inference!
    runner_calls = 0

    def _spy_runner(win_in: torch.Tensor, **_kw: Any) -> torch.Tensor:
        nonlocal runner_calls
        runner_calls += 1
        return F.interpolate(win_in.permute(0, 3, 1, 2), scale_factor=2.0, mode="nearest").permute(0, 2, 3, 1)

    pipe_spy = p_ksr.QuantFuncKandinskyVideoSRPipeline(xfm, runner=_spy_runner)
    for bad_sr in (0, -1, True, "48000"):
        with pytest.raises(ValueError, match="sample_rate"):
            pipe_spy.upscale_video(
                "bad.mp4",
                tmp_path / "bad.mp4",
                _video_reader=lambda _p: (torch.zeros(4, 16, 16, 3), 24.0, torch.zeros(2, 100), bad_sr),
                _video_writer=lambda *_a, **_kw: tmp_path / "bad.mp4",
            )
    with pytest.raises(ValueError, match="floating-point"):
        pipe_spy.upscale_video(
            "bad_type_aud.mp4",
            tmp_path / "bad.mp4",
            _video_reader=lambda _p: (torch.zeros(4, 16, 16, 3), 24.0, "not-a-tensor", 48000),
            _video_writer=lambda *_a, **_kw: tmp_path / "bad.mp4",
        )
    with pytest.raises(ValueError, match="non-empty"):
        pipe_spy.upscale_video(
            "empty_aud.mp4",
            tmp_path / "bad.mp4",
            _video_reader=lambda _p: (torch.zeros(4, 16, 16, 3), 24.0, torch.zeros(2, 0), 48000),
            _video_writer=lambda *_a, **_kw: tmp_path / "bad.mp4",
        )
    bad_nan_aud = torch.zeros(2, 100)
    bad_nan_aud[0, 5] = float("nan")
    with pytest.raises(ValueError, match="NaN or Inf"):
        pipe_spy.upscale_video(
            "nan_aud.mp4",
            tmp_path / "bad.mp4",
            _video_reader=lambda _p: (torch.zeros(4, 16, 16, 3), 24.0, bad_nan_aud, 48000),
            _video_writer=lambda *_a, **_kw: tmp_path / "bad.mp4",
        )
    assert runner_calls == 0  # pre-inference validation guarantees ZERO GPU runs on bad audio/sample_rate!

    # 5b. 5.1 (6-channel) audio rejected BEFORE GPU inference when default MP4 writer (_video_writer=None) is active!
    with pytest.raises(ValueError, match="audio channels"):
        pipe_spy.upscale_video(
            "surround_51.mp4",
            tmp_path / "bad_51.mp4",
            preserve_audio=True,
            _video_reader=lambda _p: (torch.zeros(4, 16, 16, 3), 24.0, torch.zeros(6, 100), 48000),
            _video_writer=None,
        )
    assert runner_calls == 0

    # 5c. 3D single-frame custom _video_reader + default real writer path + short-frame runner mismatch guard
    out_3d_mp4 = tmp_path / "out_3d_default_writer.mp4"
    pipe_spy.upscale_video(
        "single_3d.mp4",
        out_3d_mp4,
        preserve_audio=False,
        _video_reader=lambda _p: (torch.full((16, 16, 3), 0.5), 24.0, None, 32000),
        _video_writer=None,
        scale="2x",
    )
    assert out_3d_mp4.is_file() and out_3d_mp4.stat().st_size > 0

    pipe_short = p_ksr.QuantFuncKandinskyVideoSRPipeline(
        xfm,
        runner=lambda win_in, **_kw: torch.zeros(max(1, int(win_in.shape[0]) - 1), 32, 32, 3),
    )
    with pytest.raises(ValueError, match="frame count mismatch"):
        pipe_short.upscale_video(
            "short_out.mp4",
            tmp_path / "short_out.mp4",
            preserve_audio=False,
            _video_reader=lambda _p: (torch.zeros(4, 16, 16, 3), 24.0, None, 32000),
            _video_writer=lambda *_a, **_kw: tmp_path / "short_out.mp4",
            scale="2x",
        )

    # 6. _read_video_with_audio direct negative cases (no video stream, 0 frames, bad sr, NaN audio) + packed int16/int32/uint8
    import av as _av_mod
    import numpy as _np_mod

    class _FakeAudioFrame:
        def __init__(self, arr: Any, *, is_packed: bool = True, nb_channels: int = 2) -> None:
            self._arr = arr
            self.format = SimpleNamespace(is_packed=is_packed)
            self.layout = SimpleNamespace(nb_channels=nb_channels)

        def to_ndarray(self) -> Any:
            return self._arr

    class _FakeVideoFrame:
        def __init__(self, h: int = 4, w: int = 4) -> None:
            self._arr = _np_mod.full((h, w, 3), 128, dtype=_np_mod.uint8)

        def to_ndarray(self, format: str = "rgb24") -> Any:
            return self._arr

    class _FakePkt:
        def __init__(self, stype: str, frames: list[Any], *, raise_eof: bool = False) -> None:
            self.stream = SimpleNamespace(type=stype)
            self._frames = frames
            self._raise_eof = raise_eof

        def decode(self) -> list[Any]:
            if self._raise_eof:
                raise EOFError("audio eof")
            return self._frames

    def _run_fake_av(v_streams: list[Any], a_streams: list[Any], pkts: list[Any]) -> Any:
        class _FakeContainer:
            streams = list(v_streams) + list(a_streams)

            def demux(self, _streams: Any) -> Any:
                return iter(pkts)

            def __enter__(self) -> Any:
                return self

            def __exit__(self, *_a: Any) -> None:
                pass

        orig_open = _av_mod.open
        try:
            _av_mod.open = lambda _p: _FakeContainer()
            return p_vsr._read_video_with_audio("fake.mp4", torch)
        finally:
            _av_mod.open = orig_open

    v_st = SimpleNamespace(type="video", average_rate=Fraction(24, 1), guessed_rate=Fraction(24, 1))
    with pytest.raises(ValueError, match="no video stream"):
        _run_fake_av([], [], [])
    with pytest.raises(ValueError, match="0 video frames"):
        _run_fake_av([v_st], [], [])
    with pytest.raises(ValueError, match="sample_rate"):
        _run_fake_av([v_st], [SimpleNamespace(type="audio", sample_rate=0)], [_FakePkt("video", [_FakeVideoFrame()])])
    nan_arr = _np_mod.array([[0.5, float("nan")]], dtype=_np_mod.float32)
    with pytest.raises(ValueError, match="non-finite"):
        _run_fake_av(
            [v_st],
            [SimpleNamespace(type="audio", sample_rate=48000)],
            [_FakePkt("video", [_FakeVideoFrame()]), _FakePkt("audio", [_FakeAudioFrame(nan_arr)])],
        )

    # Packed int16 / int32 / uint8 unpacking produces normalized float32 in [-1, 1]
    for arr, exp_ch0, exp_ch1 in (
        (_np_mod.array([[16384, -16384]], dtype=_np_mod.int16), 0.5, -0.5),
        (_np_mod.array([[1073741824, -1073741824]], dtype=_np_mod.int32), 0.5, -0.5),
        (_np_mod.array([[192, 64]], dtype=_np_mod.uint8), 0.5, -0.5),
    ):
        _, _, a_out, a_sr = _run_fake_av(
            [v_st],
            [SimpleNamespace(type="audio", sample_rate=48000)],
            [_FakePkt("video", [_FakeVideoFrame()]), _FakePkt("audio", [_FakeAudioFrame(arr, is_packed=True, nb_channels=2)])],
        )
        assert a_sr == 48000 and a_out is not None and tuple(a_out.shape) == (2, 1)
        assert float(a_out[0, 0].item()) == pytest.approx(exp_ch0, abs=1e-2)
        assert float(a_out[1, 0].item()) == pytest.approx(exp_ch1, abs=1e-2)


# ── S05: Three-Handle Cross-GPU VRAM, Rollback & request_scope Policy ────────


def test_three_handle_vram_cross_gpu_rollback_and_request_scope_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    v2_dit = _make_vsr_dit_ckpt(tmp_path / "kandinsky_vsr_v2.safetensors")
    kvae = _make_kvae3d_ckpt(tmp_path / "kvae3d.safetensors")
    lu_both = _make_lu_ckpt(tmp_path / "lu_both.safetensors", branches=(2, 4))

    # 1. VAE receives offload_mode, vram_budget_mb, vae_par["devices"][0]; VAE failure rolls back _xfm_ctx!
    vae_create_seen: list[tuple[int, dict[str, Any]]] = []
    destroyed_ptrs: list[int] = []

    class _RollbackLib:
        def __init__(self, *, fail_vae: bool = False, fail_lu: bool = False) -> None:
            self.fail_vae = fail_vae
            self.fail_lu = fail_lu

        def qf_version(self) -> bytes:
            return b"0.0.31"

        def qf_last_error(self) -> bytes:
            return b"boom"

        def qf_auth_configure(self, _p: Any) -> int:
            return capi_mod.QF_OK

        def qf_xfm_create(self, _p: Any, out: Any) -> int:
            out._obj.value = 0xA001
            return capi_mod.QF_OK

        def qf_xfm_destroy(self, h: Any) -> None:
            destroyed_ptrs.append(int(h.value if hasattr(h, "value") else h))

        def qf_default_vae_create_params(self) -> Any:
            return capi_mod.QFVaeCreateParams(struct_size=ctypes.sizeof(capi_mod.QFVaeCreateParams))

        def qf_default_vae_decode_params(self) -> Any:
            return capi_mod.QFVaeDecodeParams(struct_size=ctypes.sizeof(capi_mod.QFVaeDecodeParams))

        def qf_default_vae_decode_batch_params(self) -> Any:
            return capi_mod.QFVaeDecodeBatchParams(struct_size=ctypes.sizeof(capi_mod.QFVaeDecodeBatchParams))

        def qf_vae_estimate_vram(self, *_a: Any) -> int:
            return capi_mod.QF_OK

        def qf_vae_create(self, p: Any, out: Any) -> int:
            vae_create_seen.append((int(p._obj.device_id), json.loads(p._obj.config_json.decode("utf-8"))))
            if self.fail_vae:
                return capi_mod.QF_ERR_INTERNAL
            out._obj.value = 0xB002
            return capi_mod.QF_OK

        def qf_vae_destroy(self, h: Any) -> None:
            destroyed_ptrs.append(int(h.value if hasattr(h, "value") else h))

        def qf_vae_query_output_shape(self, *_a: Any) -> int:
            return capi_mod.QF_OK

        def qf_vae_decode(self, *_a: Any) -> int:
            return capi_mod.QF_OK

        def qf_vae_decode_batch(self, *_a: Any) -> int:
            return capi_mod.QF_OK

        def qf_vae_unload_vram(self, *_a: Any) -> int:
            return capi_mod.QF_OK

        def qf_vae_resident_vram_bytes(self, *_a: Any) -> int:
            return capi_mod.QF_OK

        def qf_default_upscaler_create_params(self) -> Any:
            return capi_mod.QFUpscalerCreateParams(struct_size=ctypes.sizeof(capi_mod.QFUpscalerCreateParams))

        def qf_default_upscaler_run_params(self) -> Any:
            return capi_mod.QFUpscalerRunParams(struct_size=ctypes.sizeof(capi_mod.QFUpscalerRunParams))

        def qf_upscaler_create(self, _p: Any, out: Any) -> int:
            if self.fail_lu:
                return capi_mod.QF_ERR_INTERNAL
            out._obj.value = 0xC003
            return capi_mod.QF_OK

        def qf_upscaler_destroy(self, h: Any) -> None:
            destroyed_ptrs.append(int(h.value if hasattr(h, "value") else h))

        def qf_upscaler_run(self, *_a: Any) -> int:
            return capi_mod.QF_OK

        def qf_upscaler_estimate_vram(self, *_a: Any) -> int:
            return capi_mod.QF_OK

        def qf_upscaler_unload_vram(self, *_a: Any) -> int:
            return capi_mod.QF_OK

        def qf_upscaler_resident_vram_bytes(self, *_a: Any) -> int:
            return capi_mod.QF_OK

    par_01 = ParallelConfig(devices=(1, 0), strategy="auto")
    with pytest.raises(RuntimeError):
        m_ksr.QuantFuncKandinskyVideoSRTransformer(
            dit_path=v2_dit, vae_path=kvae, offload_mode="block_offload", vram_budget_mb=4096,
            parallel_config=par_01, sm_probe=lambda _d: 89, device_count_probe=lambda: 2,
            lib=_RollbackLib(fail_vae=True), _auto_load_lib=False,
        )
    assert vae_create_seen[-1][0] == 1  # vae_par["devices"][0] == 1
    assert vae_create_seen[-1][1]["offload_mode"] == "block_offload"
    assert vae_create_seen[-1][1]["vram_budget_mb"] == 4096
    assert 0xA001 in destroyed_ptrs  # _xfm_ctx rolled back!

    # LU creation failure rolls back BOTH _vae_ctx and _xfm_ctx in reverse order!
    destroyed_ptrs.clear()
    with pytest.raises(RuntimeError):
        m_ksr.QuantFuncKandinskyVideoSRTransformer(
            dit_path=v2_dit, vae_path=kvae, latent_upscaler_path=lu_both,
            lib=_RollbackLib(fail_lu=True), _auto_load_lib=False,
        )
    assert destroyed_ptrs == [0xB002, 0xA001]

    # 2. Cross-GPU 3-handle tests: BOTH 0/1/0 (device_id=0 frees 50, leaves 20) AND 0/0/1 (device_id=1 frees LU 40)!
    class _FakeCtx:
        def __init__(self, name: str, dev: int, res_bytes: int, log: list[str]) -> None:
            self.name = name
            self.device_id = dev
            self._res = res_bytes
            self.log = log

        def resident_vram_bytes(self) -> int:
            return self._res

        def unload_vram(self, _req: int = capi_mod.QF_UINT64_MAX) -> int:
            freed = self._res
            self._res = 0
            self.log.append(f"unload:{self.name}")
            return freed

        def destroy(self) -> None:
            self._res = 0
            self.log.append(f"destroy:{self.name}")

    # Layout A: 0/1/0 -> unload_vram(pipe, device_id=0) frees 50, leaves 20 on dev 1
    log_a: list[str] = []
    xfm_a = m_ksr.QuantFuncKandinskyVideoSRTransformer(dit_path=v2_dit, vae_path=kvae, _auto_load_lib=False)
    xfm_a._xfm_ctx = _FakeCtx("_xfm_ctx", 0, 10, log_a)
    xfm_a._vae_ctx = _FakeCtx("_vae_ctx", 1, 20, log_a)
    xfm_a._upscaler_ctx = _FakeCtx("_upscaler_ctx", 0, 40, log_a)
    pipe_a = p_ksr.QuantFuncKandinskyVideoSRPipeline(xfm_a)
    assert xfm_a.resident_vram_bytes() == 70
    assert quantfunc.unload_vram(pipe_a, device_id=0) == 50
    assert xfm_a.resident_vram_bytes() == 20
    assert xfm_a._vae_ctx.resident_vram_bytes() == 20

    # Layout B: 0/0/1 (LU exclusive on GPU 1!) -> unload_vram(pipe, device_id=1) frees ONLY LU 40!
    log_b: list[str] = []
    xfm_b = m_ksr.QuantFuncKandinskyVideoSRTransformer(dit_path=v2_dit, vae_path=kvae, _auto_load_lib=False)
    xfm_b._xfm_ctx = _FakeCtx("_xfm_ctx", 0, 10, log_b)
    xfm_b._vae_ctx = _FakeCtx("_vae_ctx", 0, 20, log_b)
    xfm_b._upscaler_ctx = _FakeCtx("_upscaler_ctx", 1, 40, log_b)
    pipe_b = p_ksr.QuantFuncKandinskyVideoSRPipeline(xfm_b)
    assert mem_mod._resolve_obj_device_id(xfm_b) is None  # _AMBIGUOUS_DEVICE because _upscaler_ctx is on dev 1!
    assert quantfunc.unload_vram(pipe_b, device_id=1) == 40
    assert xfm_b.resident_vram_bytes() == 30
    assert log_b == ["unload:_upscaler_ctx"]

    # Reverse close() order: ["_upscaler_ctx", "_vae_ctx", "_xfm_ctx"]
    log_c: list[str] = []
    xfm_c = m_ksr.QuantFuncKandinskyVideoSRTransformer(dit_path=v2_dit, vae_path=kvae, _auto_load_lib=False)
    xfm_c._xfm_ctx = _FakeCtx("_xfm_ctx", 0, 10, log_c)
    xfm_c._vae_ctx = _FakeCtx("_vae_ctx", 0, 20, log_c)
    xfm_c._upscaler_ctx = _FakeCtx("_upscaler_ctx", 0, 40, log_c)
    xfm_c.close()
    assert log_c == ["destroy:_upscaler_ctx", "destroy:_vae_ctx", "destroy:_xfm_ctx"]

    # Mutation M-SDK-3HANDLE: dropping _upscaler_ctx from _native_ctx_attrs breaks resident/device_id=1/close!
    with monkeypatch.context() as mp:
        mp.setattr(xfm_b, "_native_ctx_attrs", ("_xfm_ctx", "_vae_ctx"))
        xfm_b._upscaler_ctx._res = 40
        assert xfm_b.resident_vram_bytes() == 30  # missed LU 40 -> proves 3-handle attr is load-bearing!
        # Also verify M-SDK-3HANDLE on device_id=1 cross-GPU unload AND close()!
        assert xfm_b.unload_vram(mode="offload_to_ram", device_id=1) == 0  # missed LU on dev 1!
        close_mut_log: list[str] = []
        xfm_m = m_ksr.QuantFuncKandinskyVideoSRTransformer(dit_path=v2_dit, vae_path=kvae, _auto_load_lib=False)
        xfm_m._xfm_ctx = _FakeCtx("_xfm_ctx", 0, 10, close_mut_log)
        xfm_m._vae_ctx = _FakeCtx("_vae_ctx", 0, 20, close_mut_log)
        xfm_m._upscaler_ctx = _FakeCtx("_upscaler_ctx", 1, 40, close_mut_log)
        mp.setattr(xfm_m, "_native_ctx_attrs", ("_xfm_ctx", "_vae_ctx"))
        xfm_m.close()
        assert "destroy:_upscaler_ctx" not in close_mut_log  # proves 3-handle close() is load-bearing!

    # 3. request_scope cleanup policy: resident/auto vs block_offload + explicit override + nested + exception + sibling + release_all
    def _mk_scoped_pipe(offload_mode: str) -> tuple[p_ksr.QuantFuncKandinskyVideoSRPipeline, list[str]]:
        log: list[str] = []
        xfm = m_ksr.QuantFuncKandinskyVideoSRTransformer(
            dit_path=v2_dit, vae_path=kvae, offload_mode=offload_mode, _auto_load_lib=False
        )
        xfm._xfm_ctx = _FakeCtx("_xfm_ctx", 0, 100, log)
        xfm._vae_ctx = _FakeCtx("_vae_ctx", 0, 200, log)
        xfm._upscaler_ctx = _FakeCtx("_upscaler_ctx", 0, 50, log)
        pipe = p_ksr.QuantFuncKandinskyVideoSRPipeline(
            xfm,
            runner=lambda win_in, **_kw: F.interpolate(
                win_in.permute(0, 3, 1, 2), scale_factor=2.0, mode="nearest"
            ).permute(0, 2, 3, 1),
        )
        return pipe, log

    # (a) resident & auto defaults: do NOT unload on __call__ or request_scope()
    for keep_mode in ("resident", "auto"):
        p_keep, log_keep = _mk_scoped_pipe(keep_mode)
        p_keep(torch.zeros(1, 16, 16, 3), scale="2x")
        with p_keep.request_scope():
            pass
        assert log_keep == [] and p_keep.resident_vram_bytes() == 350

    # (b) resident + explicit unload_on_exit=True: DOES unload on normal AND exception exit
    p_res, log_res = _mk_scoped_pipe("resident")
    with p_res.request_scope(unload_on_exit=True):
        pass
    assert len(log_res) == 3 and p_res.resident_vram_bytes() == 0

    p_res_exc, log_res_exc = _mk_scoped_pipe("resident")
    with pytest.raises(RuntimeError, match="resident boom"):
        with p_res_exc.request_scope(unload_on_exit=True):
            raise RuntimeError("resident boom")
    assert len(log_res_exc) == 3 and p_res_exc.resident_vram_bytes() == 0

    # (b2) top-level quantfunc.unload_vram(pipe, mode="release_all") destroys all 3 handles in reverse order
    p_rel, log_rel = _mk_scoped_pipe("resident")
    freed_rel = quantfunc.unload_vram(p_rel, mode="release_all")
    assert freed_rel == 350 and p_rel.resident_vram_bytes() == 0
    assert log_rel == ["destroy:_upscaler_ctx", "destroy:_vae_ctx", "destroy:_xfm_ctx"]
    assert p_rel.transformer._upscaler_ctx is None and p_rel.transformer._vae_ctx is None and p_rel.transformer._xfm_ctx is None

    # (c) block_offload default: unloads on __call__, normal exit, AND exception exit; never touches sibling pipe2!
    p_blk, log_blk = _mk_scoped_pipe("block_offload")
    p_sib, log_sib = _mk_scoped_pipe("block_offload")
    p_blk(torch.zeros(1, 16, 16, 3), scale="2x")
    assert len(log_blk) == 3 and log_sib == [] and p_sib.resident_vram_bytes() == 350

    # (d) block_offload + explicit unload_on_exit=False: suppresses unload!
    p_blk2, log_blk2 = _mk_scoped_pipe("block_offload")
    with p_blk2.request_scope(unload_on_exit=False):
        p_blk2(torch.zeros(1, 16, 16, 3), scale="2x")
    assert log_blk2 == [] and p_blk2.resident_vram_bytes() == 350

    # (e) Nested scope + exception exit: unloads ONCE at outermost exit, sibling untouched
    p_nest, log_nest = _mk_scoped_pipe("block_offload")
    with pytest.raises(RuntimeError, match="inner boom"):
        with p_nest.request_scope():
            with p_nest.request_scope():
                assert log_nest == []
                raise RuntimeError("inner boom")
            # unreachable
    assert len(log_nest) == 3
    assert log_sib == [] and p_sib.resident_vram_bytes() == 350

    # (f) Parameter/tensor validation failure under block_offload STILL triggers request_scope cleanup!
    p_val_vsr, log_val_vsr = _mk_scoped_pipe("block_offload")
    with pytest.raises(ValueError, match="seed"):
        p_val_vsr(torch.zeros(1, 16, 16, 3), scale="2x", seed=-1)
    assert len(log_val_vsr) == 3 and p_val_vsr.resident_vram_bytes() == 0

    img4b_s5 = _make_imagesr_4b_ckpt(tmp_path / "s5_img4b.safetensors")
    fvae_s5 = _make_flux1_vae_ckpt(tmp_path / "s5_fvae.safetensors")
    log_val_img: list[str] = []
    xfm_img_blk = m_ksr.QuantFuncKandinskyImageSRTransformer(
        dit_path=img4b_s5, vae_path=fvae_s5, offload_mode="block_offload", _auto_load_lib=False
    )
    xfm_img_blk._xfm_ctx = _FakeCtx("_xfm_ctx", 0, 100, log_val_img)
    xfm_img_blk._vae_ctx = _FakeCtx("_vae_ctx", 0, 200, log_val_img)
    p_val_img = p_ksr.QuantFuncKandinskyImageSRPipeline(xfm_img_blk)
    with pytest.raises(ValueError, match="creativity"):
        p_val_img(torch.zeros(1, 16, 16, 3), upscale_factor=2, creativity=99)
    assert len(log_val_img) == 2 and p_val_img.resident_vram_bytes() == 0

    # 4. core/memory.py dynamic _native_ctx_attrs discovery (custom _aux_ctx on GPU 1!)
    log_aux: list[str] = []

    class _CustomAuxModel:
        _native_ctx_attrs = ("_xfm_ctx", "_aux_ctx")

        def __init__(self) -> None:
            self._xfm_ctx = _FakeCtx("_xfm_ctx", 0, 15, log_aux)
            self._aux_ctx = _FakeCtx("_aux_ctx", 1, 35, log_aux)

        def unload_vram(self, req_bytes: int = capi_mod.QF_UINT64_MAX) -> int:
            return self._xfm_ctx.unload_vram(req_bytes) + self._aux_ctx.unload_vram(req_bytes)

    aux_m = _CustomAuxModel()
    assert mem_mod._resolve_obj_device_id(aux_m) is None  # ambiguous across GPU 0 and GPU 1!
    assert quantfunc.unload_vram(aux_m, device_id=1) == 35
    assert log_aux == ["unload:_aux_ctx"]
    assert aux_m._xfm_ctx.resident_vram_bytes() == 15 and aux_m._aux_ctx.resident_vram_bytes() == 0

    # 5. PresetMetadata positional-argument backward compatibility (strict_header_security at end!)
    from quantfunc.core.checkpoint import PresetMetadata

    pm_pos = PresetMetadata(
        "legacy_arch", "Legacy", "image", (1, 8, 8), 8, 1, 0.8, 0, 0, 0,
        None, None, None, None, (), (), (), (), (), (), (), (), 0, False, 2, "0.0.28",
    )
    assert pm_pos.ref_patch_size == 2
    assert pm_pos.min_engine_version == "0.0.28"
    assert pm_pos.strict_header_security is False


# ── S06: Auto First-Probe Symlink Security, >128 MiB Header, Version & Legacy ─


def test_auto_symlink_first_probe_security_version_and_legacy_runner(tmp_path: Path) -> None:
    img4b = _make_imagesr_4b_ckpt(tmp_path / "real_imagesr.safetensors")
    fvae = _make_flux1_vae_ckpt(tmp_path / "flux1_vae.safetensors")
    vsr_dit = _make_vsr_dit_ckpt(tmp_path / "real_vsr.safetensors")
    kvae = _make_kvae3d_ckpt(tmp_path / "kvae3d.safetensors")

    # 1. Symlink rejected on BOTH explicit arch= AND auto-detect (named & anonymous)
    sym_named = tmp_path / "kandinsky_imagesr_link.safetensors"
    sym_named.symlink_to(img4b)
    sym_anon = tmp_path / "mystery_blob.safetensors"
    sym_anon.symlink_to(vsr_dit)

    with pytest.raises(ValueError, match="symlink"):
        auto_mod.AutoQuantFuncTransformer.from_pretrained(
            sym_named, arch="kandinsky_imagesr", vae_path=fvae, _auto_load_lib=False
        )
    with pytest.raises(ValueError, match="symlink"):
        auto_mod.AutoQuantFuncTransformer.from_pretrained(sym_named, vae_path=fvae, _auto_load_lib=False)
    with pytest.raises(ValueError, match="symlink"):
        auto_mod.AutoQuantFuncTransformer.from_pretrained(sym_anon, vae_path=kvae, _auto_load_lib=False)
    with pytest.raises(ValueError, match="symlink"):
        detect_model_arch(sym_named)
    with pytest.raises(ValueError, match="symlink"):
        detect_model_arch(sym_anon)

    # Legacy family (seedvr2) symlink remains 100% compatible!
    seed_real = _write_st(
        tmp_path / "real_seedvr2.safetensors",
        {"vid_in.proj.weight": ("BF16", [4, 17]), "txt_in.weight": ("BF16", [4, 4]), "vid_out.proj.weight": ("BF16", [16, 4])},
    )
    seed_sym = tmp_path / "seedvr2_3b_link.safetensors"
    seed_sym.symlink_to(seed_real)
    assert detect_model_arch(seed_sym) == "seedvr2"

    # 2. >128 MiB safetensors header rejected fail-closed (BOTH named AND anonymous!)
    huge_hdr = tmp_path / "kandinsky_imagesr_huge.safetensors"
    huge_hdr.write_bytes(struct.pack("<Q", (128 << 20) + 16) + b"{}")
    with pytest.raises(ValueError, match="header length"):
        auto_mod.AutoQuantFuncTransformer.from_pretrained(
            huge_hdr, arch="kandinsky_imagesr", vae_path=fvae, _auto_load_lib=False
        )
    with pytest.raises(ValueError, match="header length"):
        detect_model_arch(huge_hdr)
    anon_huge = tmp_path / "anon_huge.safetensors"
    anon_huge.write_bytes(struct.pack("<Q", (128 << 20) + 16) + b"{}")
    with pytest.raises(ValueError, match="header length"):
        detect_model_arch(anon_huge)

    # Standalone .json symlink rejected for strict-header architecture
    real_cfg_js = tmp_path / "real_kandinsky_cfg.json"
    real_cfg_js.write_text(json.dumps({"model_arch": "kandinsky_vsr"}), encoding="utf-8")
    sym_cfg_js = tmp_path / "sym_kandinsky_cfg.json"
    sym_cfg_js.symlink_to(real_cfg_js)
    with pytest.raises(ValueError, match="symlink"):
        detect_model_arch(sym_cfg_js)
    with pytest.raises(ValueError, match="symlink"):
        detect_model_arch(sym_cfg_js, strict_header=True)

    # 3. Malformed companion scheduler_config.json (NaN, Infinity, >64 KiB, symlink file, symlink scheduler/ dir, out-of-bounds)
    for tag, payload in (
        ("nan", '{"shift": NaN}'),
        ("inf", '{"shift": Infinity}'),
        ("big", '{"pad": "' + ("a" * (1 << 16)) + '"}'),
        ("eps_one", '{"eps": 1.0}'),
        ("nfe_big", '{"nfe": 17}'),
        ("substeps_big", '{"num_policy_substeps": 5000}'),
        ("shift_zero", '{"shift": 0.0}'),
        ("scale_zero", '{"final_step_size_scale": 0.0}'),
    ):
        d = tmp_path / f"bad_sched_{tag}"
        dit_p = _make_vsr_dit_ckpt(d / "kandinsky_vsr.safetensors")
        (d / "scheduler_config.json").write_text(payload, encoding="utf-8")
        with pytest.raises(ValueError):
            m_ksr.validate_kandinsky_vsr_checkpoint(dit_p)

    # Symlinked intermediate scheduler/ directory rejected fail-closed!
    sched_real_dir = tmp_path / "real_sched_dir"
    sched_real_dir.mkdir()
    (sched_real_dir / "scheduler_config.json").write_text('{"shift": 5.0}', encoding="utf-8")
    bundle_sym_sched = tmp_path / "bundle_sym_sched"
    dit_in_xfm = _make_vsr_dit_ckpt(bundle_sym_sched / "transformer" / "kandinsky_vsr.safetensors")
    (bundle_sym_sched / "scheduler").symlink_to(sched_real_dir, target_is_directory=True)
    with pytest.raises(ValueError, match="non-symlink"):
        m_ksr.validate_kandinsky_vsr_checkpoint(dit_in_xfm)

    d_sym = tmp_path / "bad_sched_sym"
    dit_sym = _make_vsr_dit_ckpt(d_sym / "kandinsky_vsr.safetensors")
    real_js = tmp_path / "real_sched.json"
    real_js.write_text('{"shift": 5.0}', encoding="utf-8")
    (d_sym / "scheduler_config.json").symlink_to(real_js)
    with pytest.raises(ValueError, match="non-symlink"):
        m_ksr.validate_kandinsky_vsr_checkpoint(dit_sym)

    # 4. Engine 0.0.30 (< 0.0.31), illegal budget & illegal parallel strategy rejected fail-closed
    old_lib = SimpleNamespace(qf_version=lambda: b"0.0.30")
    with pytest.raises(RuntimeError, match="0.0.31"):
        m_ksr.QuantFuncKandinskyImageSRTransformer(dit_path=img4b, vae_path=fvae, lib=old_lib, _auto_load_lib=False)
    with pytest.raises(RuntimeError, match="0.0.31"):
        m_ksr.QuantFuncKandinskyVideoSRTransformer(dit_path=vsr_dit, vae_path=kvae, lib=old_lib, _auto_load_lib=False)
    with pytest.raises(ValueError):
        m_ksr.QuantFuncKandinskyImageSRTransformer(dit_path=img4b, vae_path=fvae, vram_budget_mb=-1, _auto_load_lib=False)
    with pytest.raises(ValueError, match="ulysses_sp"):
        m_ksr.QuantFuncKandinskyVideoSRTransformer(
            dit_path=vsr_dit, vae_path=kvae,
            parallel_config={"devices": [0, 1], "strategy": "ulysses_sp"},
            _auto_load_lib=False,
        )

    # 5. Legacy 1-step execute_native_vsr_step AND QuantFuncVsrRuntime.run_native_vsr_tile reject Kandinsky fail-closed
    fake_v031 = SimpleNamespace(qf_version=lambda: b"0.0.31", _qf_has_vsr_api=True)
    xfm_img_rt = m_ksr.QuantFuncKandinskyImageSRTransformer(dit_path=img4b, vae_path=fvae, _auto_load_lib=False)
    xfm_vsr_rt = m_ksr.QuantFuncKandinskyVideoSRTransformer(dit_path=vsr_dit, vae_path=kvae, _auto_load_lib=False)
    for k_arch, k_xfm in (("kandinsky_imagesr", xfm_img_rt), ("kandinsky_vsr", xfm_vsr_rt)):
        with pytest.raises(ValueError, match="Unsupported VSR architecture"):
            m_vsr.execute_native_vsr_step(
                fake_v031,
                xfm_ctx=object(),
                vae_ctx=object(),
                tile_rgb=torch.zeros(1, 16, 16, 3),
                out_h=32,
                out_w=32,
                sigma=1.0,
                seed=0,
                arch=k_arch,
            )
        rt = m_vsr.QuantFuncVsrRuntime(transformer=k_xfm, explicit_lib=fake_v031, skip_autoload=True)
        with pytest.raises(ValueError, match="Unsupported VSR architecture"):
            rt.run_native_vsr_tile(arch=k_arch, tile_rgb=torch.zeros(1, 16, 16, 3))

    # 6. Directory symlink (explicit arch= AND auto-detect + direct Transformer.from_pretrained) + subdir symlink rejected!
    real_bundle = tmp_path / "real_vsr_bundle"
    _make_vsr_dit_ckpt(real_bundle / "transformer" / "diffusion_pytorch_model.safetensors")
    _make_kvae3d_ckpt(real_bundle / "vae" / "diffusion_pytorch_model.safetensors")
    sym_bundle = tmp_path / "sym_vsr_bundle"
    sym_bundle.symlink_to(real_bundle, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        auto_mod.AutoQuantFuncTransformer.from_pretrained(sym_bundle, arch="kandinsky_vsr", _auto_load_lib=False)
    with pytest.raises(ValueError, match="symlink"):
        auto_mod.AutoQuantFuncTransformer.from_pretrained(sym_bundle, _auto_load_lib=False)
    with pytest.raises(ValueError, match="symlink"):
        detect_model_arch(sym_bundle)
    with pytest.raises(ValueError, match="symlink"):
        m_ksr.QuantFuncKandinskyVideoSRTransformer.from_pretrained(sym_bundle, _auto_load_lib=False)

    sub_sym_bundle = tmp_path / "sub_sym_bundle"
    sub_sym_bundle.mkdir()
    (sub_sym_bundle / "transformer").symlink_to(real_bundle / "transformer", target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        detect_model_arch(sub_sym_bundle)
    with pytest.raises(ValueError, match="symlink"):
        m_ksr.QuantFuncKandinskyVideoSRTransformer.from_pretrained(sub_sym_bundle, _auto_load_lib=False)

    # 7. All header validators reject bias-only / missing-anchor files fail-closed (zero silent fallback!)
    flux_bias_only = _write_st(
        tmp_path / "flux_bias_only.safetensors",
        {"encoder.conv_in.weight": ("BF16", [4, 3, 3, 3]), "decoder.conv_in.bias": ("BF16", [4])},
    )
    with pytest.raises(ValueError, match="decoder.conv_in.weight"):
        m_ksr.validate_kandinsky_imagesr_checkpoint(img4b, vae_path=flux_bias_only)

    flux_enc_bias_only = _write_st(
        tmp_path / "flux_enc_bias_only.safetensors",
        {"encoder.conv_in.bias": ("BF16", [4]), "decoder.conv_in.weight": ("BF16", [4, 16, 3, 3])},
    )
    with pytest.raises(ValueError, match="encoder.conv_in.weight"):
        m_ksr.validate_kandinsky_imagesr_checkpoint(img4b, vae_path=flux_enc_bias_only)

    img_no_variant_anchors = _write_st(
        tmp_path / "img_no_anchors.safetensors",
        {
            "time_embed_table": ("F32", [26, 4]),
            "visual_embeddings.in_layer.weight": ("BF16", [4, 64]),
            "out_layer.out_layer.weight": ("BF16", [64, 4]),
        },
    )
    with pytest.raises(ValueError, match="Unrecognized Kandinsky ImageSR"):
        m_ksr.validate_kandinsky_imagesr_checkpoint(img_no_variant_anchors)

    kvae_spade_bias_only = _write_st(
        tmp_path / "kvae_spade_bias_only.safetensors",
        {
            "encoder.conv_in.conv.weight": ("BF16", [4, 3, 3, 3, 3]),
            "decoder.conv_in.conv.weight": ("BF16", [4, 64, 3, 3, 3]),
            "decoder.mid.block_1.norm1.conv_y.bias": ("BF16", [4]),
            "decoder.mid.block_1.norm1.conv_b.bias": ("BF16", [4]),
        },
    )
    with pytest.raises(ValueError, match="CachedSpatialNorm3D"):
        m_ksr.validate_kandinsky_vsr_checkpoint(vsr_dit, vae_path=kvae_spade_bias_only)

    lu_bias_only = _write_st(
        tmp_path / "lu_bias_only.safetensors",
        {"x2_branch.0.bias": ("BF16", [4]), "mid_input_proj.0.bias": ("BF16", [4])},
    )
    with pytest.raises(ValueError, match="input_proj.0.weight"):
        m_ksr.validate_kandinsky_vsr_checkpoint(vsr_dit, vae_path=kvae, latent_upscaler_path=lu_bias_only)

    vsr_no_out_w = _write_st(
        tmp_path / "vsr_no_out_w.safetensors",
        {
            "pooled_bias": ("BF16", [4]),
            "visual_embeddings.in_layer.weight": ("BF16", [4, 129]),
            "out_layer.out_layer.bias": ("BF16", [640]),
        },
    )
    with pytest.raises(ValueError, match="out_layer.out_layer.weight"):
        m_ksr.validate_kandinsky_vsr_checkpoint(vsr_no_out_w)

    # 7b. from_pretrained runs validator ONLY ONCE (zero duplicate header/companion reads via _prevalidated!)
    val_img_calls = 0
    orig_val_img = m_ksr.validate_kandinsky_imagesr_checkpoint
    try:
        def _spy_val_img(*a: Any, **kw: Any) -> dict[str, Any]:
            nonlocal val_img_calls
            val_img_calls += 1
            return orig_val_img(*a, **kw)
        m_ksr.validate_kandinsky_imagesr_checkpoint = _spy_val_img  # type: ignore[assignment]
        m_ksr.QuantFuncKandinskyImageSRTransformer.from_pretrained(img4b, vae_path=fvae, _auto_load_lib=False)
        assert val_img_calls == 1
    finally:
        m_ksr.validate_kandinsky_imagesr_checkpoint = orig_val_img  # type: ignore[assignment]

    val_vsr_calls = 0
    orig_val_vsr = m_ksr.validate_kandinsky_vsr_checkpoint
    try:
        def _spy_val_vsr(*a: Any, **kw: Any) -> dict[str, Any]:
            nonlocal val_vsr_calls
            val_vsr_calls += 1
            return orig_val_vsr(*a, **kw)
        m_ksr.validate_kandinsky_vsr_checkpoint = _spy_val_vsr  # type: ignore[assignment]
        m_ksr.QuantFuncKandinskyVideoSRTransformer.from_pretrained(vsr_dit, vae_path=kvae, _auto_load_lib=False)
        assert val_vsr_calls == 1
    finally:
        m_ksr.validate_kandinsky_vsr_checkpoint = orig_val_vsr  # type: ignore[assignment]

    # 8. upscale_latent out_buf non-5D / non-contiguous / wrong dtype / wrong 5D B,C / cross-CUDA device rejected
    xfm_lu_chk = m_ksr.QuantFuncKandinskyVideoSRTransformer(dit_path=vsr_dit, vae_path=kvae, _auto_load_lib=False)
    xfm_lu_chk._upscaler_ctx = object()
    xfm_lu_chk.available_lu_scales = frozenset({2, 4})
    tiny_lat = torch.zeros(1, 64, 1, 4, 4, dtype=torch.float32)
    with pytest.raises(ValueError, match="5D"):
        xfm_lu_chk.upscale_latent(tiny_lat, scale=2, out_buf=torch.zeros(1, 64, 8))
    with pytest.raises(ValueError, match="contiguous"):
        xfm_lu_chk.upscale_latent(tiny_lat, scale=2, out_buf=torch.zeros(1, 64, 1, 8, 8).transpose(3, 4))
    with pytest.raises(ValueError, match="dtype"):
        xfm_lu_chk.upscale_latent(tiny_lat, scale=2, out_buf=torch.zeros(1, 64, 1, 8, 8, dtype=torch.float16))
    with pytest.raises(ValueError, match="shape"):
        xfm_lu_chk.upscale_latent(tiny_lat, scale=2, out_buf=torch.zeros(2, 64, 1, 8, 8, dtype=torch.float32))
    with pytest.raises(ValueError, match="shape"):
        xfm_lu_chk.upscale_latent(tiny_lat, scale=2, out_buf=torch.zeros(1, 32, 1, 8, 8, dtype=torch.float32))

    class _FakeCudaTensor:
        def __init__(self, shape: tuple[int, ...], dev_idx: int) -> None:
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = torch.float32
            self.device = SimpleNamespace(type="cuda", index=dev_idx)
        def contiguous(self) -> Any:
            return self
        def is_contiguous(self) -> bool:
            return True
        def numel(self) -> int:
            n = 1
            for d in self.shape:
                n *= d
            return n
        def element_size(self) -> int:
            return 4

    fake_torch_mod = SimpleNamespace(Tensor=_FakeCudaTensor)
    with pytest.raises(ValueError, match="device"):
        xfm_lu_chk.upscale_latent(
            _FakeCudaTensor((1, 64, 1, 4, 4), 0),
            scale=2,
            out_buf=_FakeCudaTensor((1, 64, 1, 8, 8), 1),
            torch_mod=fake_torch_mod,
        )

    # 8b. wire_transport rejects pre-f32 out-of-bounds step_cache_diff_beta (1.00000001 and -1e-50)
    from quantfunc.native.errors import InvalidArgError

    for bad_beta in (1.00000001, -1e-50):
        with pytest.raises(InvalidArgError, match="CA_OPT_SCB"):
            wt_mod._validate_v031_session_fields({"step_cache_diff_beta": bad_beta})

    # 9. vram_budget_mb=True (bool), illegal offload_mode, illegal attention_backend rejected fail-closed
    with pytest.raises(ValueError):
        m_ksr.QuantFuncKandinskyImageSRTransformer(dit_path=img4b, vae_path=fvae, vram_budget_mb=True, _auto_load_lib=False)
    with pytest.raises(ValueError):
        m_ksr.QuantFuncKandinskyImageSRTransformer(dit_path=img4b, vae_path=fvae, offload_mode="bogus", _auto_load_lib=False)
    with pytest.raises(ValueError):
        m_ksr.QuantFuncKandinskyVideoSRTransformer(dit_path=vsr_dit, vae_path=kvae, attention_backend="bogus", _auto_load_lib=False)

    # 10. examples/kandinsky_imagesr_4k.py entry-point BHWC [0,1] regression check
    import importlib.util
    from PIL import Image

    ex_path = REPO_ROOT / "examples" / "kandinsky_imagesr_4k.py"
    spec = importlib.util.spec_from_file_location("kandinsky_imagesr_4k_example", ex_path)
    assert spec is not None and spec.loader is not None
    ex_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ex_mod)

    in_png = tmp_path / "sample_in.png"
    out_png = tmp_path / "sample_out.png"
    Image.new("RGB", (20, 12), color=(51, 102, 204)).save(in_png)
    seen_imgs: list[torch.Tensor] = []

    class _FakeExPipe:
        def __call__(self, img: torch.Tensor, **_kw: Any) -> torch.Tensor:
            seen_imgs.append(img.clone())
            return img

        def close(self) -> None:
            pass

    orig_loader = ex_mod.load_kandinsky_imagesr_pipeline
    try:
        ex_mod.load_kandinsky_imagesr_pipeline = lambda *_a, **_kw: _FakeExPipe()
        ex_mod.main(["--dit-path", str(img4b), "--vae-path", str(fvae), "--input", str(in_png), "--output", str(out_png)])
    finally:
        ex_mod.load_kandinsky_imagesr_pipeline = orig_loader
    assert len(seen_imgs) == 1
    got_in = seen_imgs[0]
    assert tuple(got_in.shape) == (1, 12, 20, 3)  # BHWC, NOT NCHW!
    assert got_in.dtype == torch.float32
    assert float(got_in.min().item()) >= 0.0 and float(got_in.max().item()) <= 1.0
    assert float(got_in[0, 0, 0, 0].item()) == pytest.approx(51.0 / 255.0, abs=1e-4)
    assert float(got_in[0, 0, 0, 2].item()) == pytest.approx(204.0 / 255.0, abs=1e-4)
    assert out_png.is_file()

    # 11. examples/kandinsky_vsr_video_upscale.py no---input demo branch (no removed last_output_frame_rate!)
    vsr_ex_path = REPO_ROOT / "examples" / "kandinsky_vsr_video_upscale.py"
    vsr_spec = importlib.util.spec_from_file_location("kandinsky_vsr_example", vsr_ex_path)
    assert vsr_spec is not None and vsr_spec.loader is not None
    vsr_ex_mod = importlib.util.module_from_spec(vsr_spec)
    vsr_spec.loader.exec_module(vsr_ex_mod)

    exported_fps: list[float] = []
    vsr_closed: list[bool] = []

    class _FakeVsrExPipe:
        vsr_config = {"target_fps": 24.0}

        def __call__(self, frames: torch.Tensor, **_kw: Any) -> torch.Tensor:
            return frames

        def close(self) -> None:
            vsr_closed.append(True)

    assert not hasattr(_FakeVsrExPipe(), "last_output_frame_rate")
    orig_vsr_loader = vsr_ex_mod.load_kandinsky_vsr_pipeline
    orig_export = vsr_ex_mod.export_av_mp4
    try:
        vsr_ex_mod.load_kandinsky_vsr_pipeline = lambda *_a, **_kw: _FakeVsrExPipe()
        vsr_ex_mod.export_av_mp4 = lambda _vid, *, audio=None, output_path="", fps=24.0: exported_fps.append(float(fps))
        vsr_ex_mod.main([
            "--dit-path", str(vsr_dit), "--vae-path", str(kvae),
            "--fps", "30.0", "--frames", "5", "--height", "32", "--width", "32",
            "--output", str(tmp_path / "vsr_demo_30.mp4"),
        ])
        vsr_ex_mod.main([
            "--dit-path", str(vsr_dit), "--vae-path", str(kvae),
            "--fps", "16.0", "--frames", "5", "--height", "32", "--width", "32",
            "--output", str(tmp_path / "vsr_demo_16.mp4"),
        ])
    finally:
        vsr_ex_mod.load_kandinsky_vsr_pipeline = orig_vsr_loader
        vsr_ex_mod.export_av_mp4 = orig_export
    assert exported_fps == [24.0, 16.0]
    assert len(vsr_closed) == 2


# ── S07: Dual-File Geometry Hardcode Guard & Mutation Kill ──────────────────


def test_mutation_geometry_hardcode_both_kandinsky_files(tmp_path: Path) -> None:
    assert check_no_hardcoded_model_geometry(REPO_ROOT) == []

    for rel_path in ("quantfunc/models/kandinsky_sr.py", "quantfunc/pipelines/kandinsky_sr.py"):
        copy_root = tmp_path / f"geom_{Path(rel_path).parent.name}"
        shutil.copytree(REPO_ROOT / "quantfunc", copy_root / "quantfunc")
        target = copy_root / rel_path
        target.write_text(
            target.read_text(encoding="utf-8") + "\ndef _bad_geom_probe(x):\n    return x * 16\n",
            encoding="utf-8",
        )
        errs = check_no_hardcoded_model_geometry(copy_root)
        assert any("Hardcoded geometry constant 16" in e and "kandinsky_sr.py" in e for e in errs), (
            f"Geometry hardcode guard missed injection in {rel_path}: {errs}"
        )


def test_kandinsky_sr_stages_cpu_latents_to_cuda_for_native_cdll(tmp_path: Path) -> None:
    """Regression lock for QF:K_RT_15: CPU latents auto-stage to CUDA for real CDLL qf_xfm_step."""
    img_dit = _make_imagesr_4b_ckpt(tmp_path / "img4b_dev.safetensors")
    fvae = _make_flux1_vae_ckpt(tmp_path / "fvae_dev.safetensors")
    vsr_dit = _make_vsr_dit_ckpt(tmp_path / "vsr_dev.safetensors")
    kvae = _make_kvae3d_ckpt(tmp_path / "kvae_dev.safetensors")

    m_img = m_ksr.QuantFuncKandinskyImageSRTransformer(
        dit_path=img_dit, vae_path=fvae, variant="base_4b", _auto_load_lib=False
    )
    m_vsr = m_ksr.QuantFuncKandinskyVideoSRTransformer(
        dit_path=vsr_dit, vae_path=kvae, _auto_load_lib=False
    )

    class _FakeDevTensor:
        def __init__(self, shape: tuple[int, ...], device: Any, dtype: Any, ptr: int) -> None:
            self.shape = tuple(int(d) for d in shape)
            self.ndim = len(self.shape)
            self.device = device
            self.dtype = dtype
            self._ptr = int(ptr)

        def to(self, *, device: Any = None, dtype: Any = None) -> _FakeDevTensor:
            nd = self.device if device is None else device
            ndt = self.dtype if dtype is None else dtype
            if nd == self.device and ndt == self.dtype:
                return self
            base = 0xD0000000 if getattr(nd, "type", None) == "cuda" else 0xC0000000
            return _FakeDevTensor(self.shape, nd, ndt, base + (getattr(nd, "index", 0) or 0) * 0x1000)

        def contiguous(self) -> _FakeDevTensor:
            return self

        def float(self) -> _FakeDevTensor:
            return _FakeDevTensor(self.shape, self.device, torch.float32, self._ptr)

        def data_ptr(self) -> int:
            return self._ptr

        def numel(self) -> int:
            n = 1
            for d in self.shape:
                n *= d
            return n

        def element_size(self) -> int:
            return 4 if self.dtype == torch.float32 else 2

    class _FakeCudaTorch:
        float32 = torch.float32
        bfloat16 = torch.bfloat16
        float16 = torch.float16

        def __init__(self, *, cuda_available: bool = True, stream_val: int = 0xCAFE) -> None:
            self.allocated_devices: list[Any] = []
            self.cuda = SimpleNamespace(
                is_available=lambda: cuda_available,
                current_stream=lambda _dev=None: SimpleNamespace(cuda_stream=stream_val),
            )

        @staticmethod
        def device(spec: Any, idx: int | None = None) -> Any:
            return torch.device(spec, idx) if idx is not None else torch.device(spec)

        def empty_like(self, tensor: _FakeDevTensor) -> _FakeDevTensor:
            self.allocated_devices.append(tensor.device)
            return _FakeDevTensor(tensor.shape, tensor.device, tensor.dtype, tensor._ptr + 0x100)

        def empty(self, shape: tuple[int, ...], *, device: Any, dtype: Any) -> _FakeDevTensor:
            self.allocated_devices.append(device)
            base = 0xD1000000 if getattr(device, "type", None) == "cuda" else 0xC1000000
            return _FakeDevTensor(shape, device, dtype, base + (getattr(device, "index", 0) or 0) * 0x1000)

    seen_begins: list[dict[str, Any]] = []
    seen_steps: list[tuple[int, int, int]] = []

    class _RecordXfmCtx:
        def __init__(self, device_id: int) -> None:
            self.device_id = device_id

        def session_begin(self, **kw: Any) -> None:
            seen_begins.append(dict(kw))

        def step(self, sp: capi_mod.QFStepParams) -> None:
            seen_steps.append((int(sp.latent_in), int(sp.velocity_out), int(sp.producer_stream)))

        def session_end(self) -> None:
            pass

    fake_lib = SimpleNamespace(_qf_requires_device_ptrs=True)
    ft = _FakeCudaTorch(cuda_available=True, stream_val=0xCAFE)

    # 1) ImageSR predict_velocity: CPU input -> stages to cuda:1, restores CPU on return
    m_img._lib = fake_lib
    m_img._xfm_ctx = _RecordXfmCtx(device_id=1)
    cpu_img_lat = _FakeDevTensor((1, 16, 1, 2, 2), torch.device("cpu"), torch.float32, 0xC0000000)
    out_img = m_img.predict_velocity(cpu_img_lat, timestep=0.17, torch_mod=ft)
    assert out_img.device == torch.device("cpu")
    assert ft.allocated_devices[-1] == torch.device("cuda", 1)
    assert seen_begins[-1]["producer_stream"] == 0xCAFE
    assert seen_steps[-1] == (0xD0001000, 0xD0001100, 0xCAFE)

    # 2) VSR dit_session + dit_step: CPU input -> stages to cuda:1, restores CPU on return
    m_vsr._lib = fake_lib
    m_vsr._xfm_ctx = _RecordXfmCtx(device_id=1)
    cpu_vsr_lat = _FakeDevTensor((1, 64, 1, 2, 2), torch.device("cpu"), torch.float32, 0xC0000000)
    with m_vsr.dit_session(
        width_px=32, height_px=32, num_steps=2, num_frames_lat=1, dtype=torch.float32, device=torch.device("cpu"), torch_mod=ft
    ):
        out_vsr = m_vsr.dit_step(cpu_vsr_lat, sigma=1.0, step_index=0, total_steps=2, torch_mod=ft)
    assert out_vsr.device == torch.device("cpu")
    assert ft.allocated_devices[-1] == torch.device("cuda", 1)
    assert seen_begins[-1]["producer_stream"] == 0xCAFE
    assert seen_steps[-1] == (0xD0001000, 0xD1001000, 0xCAFE)

    # 3) Negative control: native CDLL requiring device ptrs with CUDA unavailable fails closed
    ft_nocuda = _FakeCudaTorch(cuda_available=False)
    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        m_img.predict_velocity(cpu_img_lat, timestep=0.17, torch_mod=ft_nocuda)
    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        with m_vsr.dit_session(
            width_px=32, height_px=32, num_steps=2, num_frames_lat=1, dtype=torch.float32, device=None, torch_mod=ft_nocuda
        ):
            pass
    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        m_vsr.dit_step(cpu_vsr_lat, sigma=1.0, step_index=0, total_steps=2, torch_mod=ft_nocuda)


# ── S08: Low-VRAM Stage CUDA Headroom and OOM Recovery Tests ───────────────


class _FakeCudaStageTensor:
    """Minimal tensor double supporting CUDA/CPU device tracking, OOM injection, and exact math."""

    def __init__(
        self,
        data: torch.Tensor,
        device: torch.device,
        *,
        ptr: int = 0xD0000000,
        fail_float: list[BaseException] | None = None,
        fail_to: list[BaseException] | None = None,
        fail_contiguous: list[BaseException] | None = None,
        on_alloc: list[str] | None = None,
        label: str = "t",
    ) -> None:
        self._data = data.detach().cpu().clone()
        self.device = device
        self.dtype = self._data.dtype
        self.shape = tuple(int(d) for d in self._data.shape)
        self.ndim = len(self.shape)
        self._ptr = int(ptr)
        self._fail_float = fail_float
        self._fail_to = fail_to
        self._fail_contiguous = fail_contiguous
        self._on_alloc = on_alloc
        self._label = label

    def _pop_fail(self, queue: list[BaseException] | None) -> None:
        if queue:
            raise queue.pop(0)

    def contiguous(self) -> _FakeCudaStageTensor:
        if getattr(self.device, "type", None) == "cuda":
            self._pop_fail(self._fail_contiguous)
        return self

    def to(self, *, device: Any = None, dtype: Any = None) -> _FakeCudaStageTensor:
        nd = self.device if device is None else (device if isinstance(device, torch.device) else torch.device(device))
        ndt = self.dtype if dtype is None else dtype
        if getattr(nd, "type", None) == "cuda" and nd != self.device:
            self._pop_fail(self._fail_to)
        if nd == self.device and ndt == self.dtype:
            return self
        data = self._data.to(dtype=ndt)
        if self._on_alloc is not None:
            self._on_alloc.append(f"to:{self._label}:{nd.type}:{ndt}")
        base = 0xD2000000 if nd.type == "cuda" else 0xC2000000
        return _FakeCudaStageTensor(
            data, nd, ptr=base, fail_float=self._fail_float, on_alloc=self._on_alloc, label=self._label
        )

    def float(self) -> _FakeCudaStageTensor:
        if getattr(self.device, "type", None) == "cuda":
            self._pop_fail(self._fail_float)
        if self.dtype == torch.float32:
            return self
        if self._on_alloc is not None:
            self._on_alloc.append(f"float:{self._label}:{self.device.type}")
        return _FakeCudaStageTensor(self._data.float(), self.device, ptr=self._ptr + 0x10, on_alloc=self._on_alloc)

    def __sub__(self, other: float) -> _FakeCudaStageTensor:
        return _FakeCudaStageTensor(self._data - other, self.device, ptr=self._ptr + 0x20, on_alloc=self._on_alloc)

    def __add__(self, other: float) -> _FakeCudaStageTensor:
        return _FakeCudaStageTensor(self._data + other, self.device, ptr=self._ptr + 0x20, on_alloc=self._on_alloc)

    def __mul__(self, other: float) -> _FakeCudaStageTensor:
        return _FakeCudaStageTensor(self._data * other, self.device, ptr=self._ptr + 0x20, on_alloc=self._on_alloc)

    def __truediv__(self, other: float) -> _FakeCudaStageTensor:
        return _FakeCudaStageTensor(self._data / other, self.device, ptr=self._ptr + 0x20, on_alloc=self._on_alloc)

    def data_ptr(self) -> int:
        return self._ptr

    def numel(self) -> int:
        return int(self._data.numel())

    def element_size(self) -> int:
        return int(self._data.element_size())

    def is_contiguous(self) -> bool:
        return True


def _make_stage_torch(
    *,
    free_seq: list[int],
    events: list[str],
    fail_empty: list[BaseException] | None = None,
    cuda_available: bool = True,
    cuda_initialized: bool = True,
    include_device_ctx: bool = True,
) -> Any:
    idx_box = [0]

    def _mem_get_info(_dev: Any) -> tuple[int, int]:
        events.append("mem_get_info")
        i = min(idx_box[0], len(free_seq) - 1)
        idx_box[0] += 1
        return (free_seq[i], 8 * 1024 * 1024 * 1024)

    def _empty_cache() -> None:
        events.append("empty_cache")

    class _DevCtx:
        def __init__(self, dev: Any) -> None:
            self.dev = dev

        def __enter__(self) -> None:
            events.append(f"dev_ctx:{self.dev}")

        def __exit__(self, *_a: Any) -> None:
            pass

    cuda_kw: dict[str, Any] = {
        "is_available": lambda: cuda_available,
        "is_initialized": lambda: cuda_initialized,
        "mem_get_info": _mem_get_info,
        "empty_cache": _empty_cache,
        "current_stream": lambda _dev=None: SimpleNamespace(cuda_stream=0xBEEF),
        "OutOfMemoryError": torch.cuda.OutOfMemoryError,
    }
    if include_device_ctx:
        cuda_kw["device"] = lambda dev: _DevCtx(dev)

    class _StageTorch:
        Tensor = _FakeCudaStageTensor
        float32 = torch.float32
        bfloat16 = torch.bfloat16
        float16 = torch.float16
        AcceleratorError = getattr(torch, "AcceleratorError", RuntimeError)
        cuda = SimpleNamespace(**cuda_kw)

        @staticmethod
        def device(spec: Any, idx: int | None = None) -> torch.device:
            return torch.device(spec, idx) if idx is not None else torch.device(spec)

        @staticmethod
        def empty(shape: tuple[int, ...], *, device: Any, dtype: Any) -> _FakeCudaStageTensor:
            if getattr(device, "type", None) == "cuda" and fail_empty:
                raise fail_empty.pop(0)
            events.append(f"empty:{device.type}:{shape}")
            base = 0xD1000000 if getattr(device, "type", None) == "cuda" else 0xC1000000
            return _FakeCudaStageTensor(torch.zeros(shape, dtype=dtype), device, ptr=base)

        @staticmethod
        def empty_like(t: _FakeCudaStageTensor) -> _FakeCudaStageTensor:
            if getattr(t.device, "type", None) == "cuda" and fail_empty:
                raise fail_empty.pop(0)
            events.append(f"empty_like:{t.device.type}:{t.shape}")
            return _FakeCudaStageTensor(torch.zeros(t.shape, dtype=t.dtype), t.device, ptr=t._ptr + 0x100)

    return _StageTorch()


def _make_recording_peer(name: str, events: list[str], *, current_session: Any = None, ptr: int = 0) -> Any:
    obj = SimpleNamespace(
        current_session=current_session,
        unload_vram=lambda req: events.append(f"unload:{name}:{req}") or 1024,
    )
    if ptr:
        setattr(obj, name, ptr)
    return obj


def test_kandinsky_sr_stage_headroom_positive_negative_and_boundaries(tmp_path: Path) -> None:
    floor = 256 * 1024 * 1024
    cuda0 = torch.device("cuda", 0)
    cpu = torch.device("cpu")

    # 1. Helper direct: CPU is total no-op; ample VRAM is zero empty_cache + zero offload.
    events: list[str] = []
    ft_cpu = _make_stage_torch(free_seq=[0], events=events)
    xfm_p = _make_recording_peer("xfm", events)
    assert m_ksr._ensure_stage_cuda_headroom(None, peer_handles=(("xfm", xfm_p),), device=cpu, min_bytes=1, torch_mod=ft_cpu) is False
    assert events == []

    # Exact floor boundary: free == 256 MiB -> no reclaim; free == 256 MiB - 1 -> reclaim!
    ft_exact = _make_stage_torch(free_seq=[floor], events=events)
    assert m_ksr._ensure_stage_cuda_headroom(None, peer_handles=(("xfm", xfm_p),), device=cuda0, min_bytes=1, torch_mod=ft_exact) is False
    assert events == ["mem_get_info"]

    events.clear()
    ft_below = _make_stage_torch(free_seq=[floor - 1, floor - 1], events=events)
    assert m_ksr._ensure_stage_cuda_headroom(None, peer_handles=(("xfm", xfm_p),), device=cuda0, min_bytes=1, torch_mod=ft_below) is True
    assert events == [
        "mem_get_info",
        "dev_ctx:cuda:0",
        "empty_cache",
        "mem_get_info",
        f"unload:xfm:{capi_mod.QF_UINT64_MAX}",
        "dev_ctx:cuda:0",
        "empty_cache",
    ]

    # 4 * min_bytes boundary when 4 * min_bytes > 256 MiB.
    big_min = 100 * 1024 * 1024
    events.clear()
    ft_big_ok = _make_stage_torch(free_seq=[4 * big_min], events=events)
    assert m_ksr._ensure_stage_cuda_headroom(None, peer_handles=(("xfm", xfm_p),), device=cuda0, min_bytes=big_min, torch_mod=ft_big_ok) is False
    assert events == ["mem_get_info"]

    events.clear()
    ft_big_low = _make_stage_torch(free_seq=[4 * big_min - 1, 4 * big_min - 1], events=events)
    assert m_ksr._ensure_stage_cuda_headroom(None, peer_handles=(("xfm", xfm_p),), device=cuda0, min_bytes=big_min, torch_mod=ft_big_low) is True
    assert f"unload:xfm:{capi_mod.QF_UINT64_MAX}" in events

    # empty_cache() alone restores headroom -> ZERO sibling offload!
    events.clear()
    ft_recover = _make_stage_torch(free_seq=[floor - 1, floor], events=events)
    assert m_ksr._ensure_stage_cuda_headroom(None, peer_handles=(("xfm", xfm_p),), device=cuda0, min_bytes=1, torch_mod=ft_recover) is False
    assert not any(e.startswith("unload:") for e in events)
    assert events.count("empty_cache") == 1

    # Active xfm session guard: never offload xfm when current_session is non-None!
    events.clear()
    active_xfm = _make_recording_peer("xfm", events, current_session=ctypes.c_void_p(0x1234))
    ft_active = _make_stage_torch(free_seq=[floor - 1, floor - 1], events=events, include_device_ctx=False)
    assert m_ksr._ensure_stage_cuda_headroom(None, peer_handles=(("xfm", active_xfm),), device=cuda0, min_bytes=1, torch_mod=ft_active) is False
    assert not any(e.startswith("unload:") for e in events)
    assert events.count("empty_cache") == 1

    # Raw C-API pointer fallback via lib.qf_xfm_unload_vram / qf_vae_unload_vram / qf_upscaler_unload_vram.
    capi_calls: list[tuple[str, int, int]] = []

    class _RawUnloadLib:
        def qf_xfm_unload_vram(self, ptr: Any, req: int, out_freed: Any) -> int:
            capi_calls.append(("xfm", int(ptr.value), int(req)))
            out_freed._obj.value = 4096
            return capi_mod.QF_OK

        def qf_vae_unload_vram(self, ptr: Any, req: int, out_freed: Any) -> int:
            capi_calls.append(("vae", int(ptr.value), int(req)))
            out_freed._obj.value = 2048
            return capi_mod.QF_OK

        def qf_upscaler_unload_vram(self, ptr: Any, req: int, out_freed: Any) -> int:
            capi_calls.append(("upscaler", int(ptr.value), int(req)))
            out_freed._obj.value = 1024
            return capi_mod.QF_OK

    events.clear()
    ft_raw = _make_stage_torch(free_seq=[floor - 1, floor - 1], events=events, cuda_initialized=False)
    ok = m_ksr._ensure_stage_cuda_headroom(
        _RawUnloadLib(),
        peer_handles=(("xfm", 0xA001), ("vae", SimpleNamespace(vae=0xB002)), ("upscaler", 0xC003), ("xfm", 0)),
        device=cuda0,
        min_bytes=1,
        torch_mod=ft_raw,
    )
    assert ok is True
    assert capi_calls == [
        ("xfm", 0xA001, capi_mod.QF_UINT64_MAX),
        ("vae", 0xB002, capi_mod.QF_UINT64_MAX),
        ("upscaler", 0xC003, capi_mod.QF_UINT64_MAX),
    ]
    assert events.count("empty_cache") == 2
    assert not any(e.startswith("dev_ctx:") for e in events)  # skipped when cuda.is_initialized() is False

    # 2. Wired through ImageSR & VSR wrappers: tight VRAM offloads idle siblings; ample VRAM does ZERO offload.
    img_dit = _make_imagesr_4b_ckpt(tmp_path / "img4b_st.safetensors")
    fvae = _make_flux1_vae_ckpt(tmp_path / "fvae_st.safetensors")
    vsr_dit = _make_vsr_dit_ckpt(tmp_path / "vsr_st.safetensors")
    kvae = _make_kvae3d_ckpt(tmp_path / "kvae_st.safetensors")
    lu_ckpt = _make_lu_ckpt(tmp_path / "lu_st.safetensors", branches=(2, 4))

    m_img = m_ksr.QuantFuncKandinskyImageSRTransformer(dit_path=img_dit, vae_path=fvae, variant="base_4b", _auto_load_lib=False)
    m_vsr = m_ksr.QuantFuncKandinskyVideoSRTransformer(dit_path=vsr_dit, vae_path=kvae, latent_upscaler_path=lu_ckpt, _auto_load_lib=False)

    def _make_ctxs(ev: list[str]) -> tuple[Any, Any, Any]:
        xfm = SimpleNamespace(
            device_id=0,
            current_session=None,
            unload_vram=lambda req: ev.append(f"unload:xfm:{req}") or 1,
            session_begin=lambda **_kw: ev.append("xfm:session_begin"),
            step=lambda _sp: ev.append("xfm:step"),
            session_end=lambda: ev.append("xfm:session_end"),
        )
        vae = SimpleNamespace(
            device_id=0,
            unload_vram=lambda req: ev.append(f"unload:vae:{req}") or 1,
            encode=lambda **_kw: ev.append("vae:encode"),
            new_decode_params=lambda: capi_mod.QFVaeDecodeParams(struct_size=ctypes.sizeof(capi_mod.QFVaeDecodeParams)),
            decode=lambda _dp: ev.append("vae:decode"),
        )
        lu = SimpleNamespace(
            device_id=0,
            unload_vram=lambda req: ev.append(f"unload:upscaler:{req}") or 1,
            new_run_params=lambda: capi_mod.QFUpscalerRunParams(struct_size=ctypes.sizeof(capi_mod.QFUpscalerRunParams)),
            run=lambda _rp: ev.append("lu:run"),
        )
        return xfm, vae, lu

    fake_lib = SimpleNamespace(_qf_requires_device_ptrs=True)
    m_img._lib = fake_lib
    m_vsr._lib = fake_lib
    pix_img = _FakeCudaStageTensor(torch.zeros((1, 1, 16, 16, 3), dtype=torch.bfloat16), cuda0)
    lat_img = _FakeCudaStageTensor(torch.zeros((1, 16, 1, 2, 2), dtype=torch.bfloat16), cuda0)
    pix_vsr = _FakeCudaStageTensor(torch.zeros((1, 1, 16, 16, 3), dtype=torch.bfloat16), cuda0)
    lat_vsr = _FakeCudaStageTensor(torch.zeros((1, 64, 1, 2, 2), dtype=torch.bfloat16), cuda0)

    # Tight VRAM -> every stage offloads ONLY its idle siblings strictly BEFORE staging/session_begin;
    # dit_step (mid-session) triggers ZERO headroom probe / empty_cache / offload!
    for label, call_fn, expected_unloads, forbidden_unloads, anchor in (
        (
            "img_enc",
            lambda ft: m_img.encode_image_latent(pix_img, torch_mod=ft),
            [f"unload:xfm:{capi_mod.QF_UINT64_MAX}"],
            ["unload:vae:"],
            "vae:encode",
        ),
        (
            "img_dec",
            lambda ft: m_img.decode_image_latent(lat_img, torch_mod=ft),
            [f"unload:xfm:{capi_mod.QF_UINT64_MAX}"],
            ["unload:vae:"],
            "vae:decode",
        ),
        (
            "img_dit",
            lambda ft: m_img.predict_velocity(lat_img, timestep=0.17, torch_mod=ft),
            [f"unload:vae:{capi_mod.QF_UINT64_MAX}"],
            ["unload:xfm:"],
            "xfm:session_begin",
        ),
        (
            "vsr_enc",
            lambda ft: m_vsr.encode_video_latent(pix_vsr, torch_mod=ft),
            [f"unload:xfm:{capi_mod.QF_UINT64_MAX}", f"unload:upscaler:{capi_mod.QF_UINT64_MAX}"],
            ["unload:vae:"],
            "vae:encode",
        ),
        (
            "vsr_dec",
            lambda ft: m_vsr.decode_video_latent(lat_vsr, out_frames=1, torch_mod=ft),
            [f"unload:xfm:{capi_mod.QF_UINT64_MAX}", f"unload:upscaler:{capi_mod.QF_UINT64_MAX}"],
            ["unload:vae:"],
            "vae:decode",
        ),
        (
            "vsr_lu",
            lambda ft: m_vsr.upscale_latent(lat_vsr, scale=2, torch_mod=ft),
            [f"unload:xfm:{capi_mod.QF_UINT64_MAX}", f"unload:vae:{capi_mod.QF_UINT64_MAX}"],
            ["unload:upscaler:"],
            "lu:run",
        ),
    ):
        ev: list[str] = []
        xfm, vae, lu = _make_ctxs(ev)
        m_img._xfm_ctx, m_img._vae_ctx = xfm, vae
        m_vsr._xfm_ctx, m_vsr._vae_ctx, m_vsr._upscaler_ctx = xfm, vae, lu
        ft_tight = _make_stage_torch(free_seq=[floor - 1, floor - 1], events=ev)
        call_fn(ft_tight)
        anchor_idx = ev.index(anchor)
        for u in expected_unloads:
            assert u in ev and ev.index(u) < anchor_idx, f"{label}: missing/late {u} in {ev}"
        for fu in forbidden_unloads:
            assert not any(e.startswith(fu) for e in ev), f"{label}: self-offloaded {fu} in {ev}"

        # Ample VRAM negative control: ZERO empty_cache and ZERO offload!
        ev_amp: list[str] = []
        xfm_a, vae_a, lu_a = _make_ctxs(ev_amp)
        m_img._xfm_ctx, m_img._vae_ctx = xfm_a, vae_a
        m_vsr._xfm_ctx, m_vsr._vae_ctx, m_vsr._upscaler_ctx = xfm_a, vae_a, lu_a
        ft_amp = _make_stage_torch(free_seq=[floor * 4], events=ev_amp)
        call_fn(ft_amp)
        assert not any(e.startswith("unload:") or e == "empty_cache" for e in ev_amp), f"{label}: {ev_amp}"

    # VSR dit_session offloads vae + upscaler BEFORE session_begin; dit_step mid-session does ZERO probes/offload!
    ev_sess: list[str] = []
    xfm_s, vae_s, lu_s = _make_ctxs(ev_sess)
    m_vsr._xfm_ctx, m_vsr._vae_ctx, m_vsr._upscaler_ctx = xfm_s, vae_s, lu_s
    ft_sess = _make_stage_torch(free_seq=[floor - 1, floor - 1], events=ev_sess)
    with m_vsr.dit_session(
        width_px=32, height_px=32, num_steps=2, num_frames_lat=1, dtype=torch.bfloat16, device=cuda0, torch_mod=ft_sess
    ):
        sb_idx = ev_sess.index("xfm:session_begin")
        assert ev_sess.index(f"unload:vae:{capi_mod.QF_UINT64_MAX}") < sb_idx
        assert ev_sess.index(f"unload:upscaler:{capi_mod.QF_UINT64_MAX}") < sb_idx
        ev_step_start = len(ev_sess)
        m_vsr.dit_step(lat_vsr, sigma=1.0, step_index=0, total_steps=2, torch_mod=ft_sess)
        mid_events = ev_sess[ev_step_start:]
        assert not any(e == "mem_get_info" or e == "empty_cache" or e.startswith("unload:") for e in mid_events), mid_events

    # Invalid out_buf in upscale_latent raises ValueError with ZERO peer offload!
    ev_bad: list[str] = []
    xfm_b, vae_b, lu_b = _make_ctxs(ev_bad)
    m_vsr._xfm_ctx, m_vsr._vae_ctx, m_vsr._upscaler_ctx = xfm_b, vae_b, lu_b
    ft_bad = _make_stage_torch(free_seq=[floor - 1, floor - 1], events=ev_bad)
    with pytest.raises(ValueError, match="out_buf must be a torch.Tensor"):
        m_vsr.upscale_latent(lat_vsr, scale=2, out_buf="bad", torch_mod=ft_bad)
    assert ev_bad == []


def test_kandinsky_sr_stage_oom_retry_cpu_fallback_and_fail_closed(tmp_path: Path) -> None:
    floor = 256 * 1024 * 1024
    cuda0 = torch.device("cuda", 0)
    accel_cls = getattr(torch, "AcceleratorError", RuntimeError)

    def _make_oom_exc(kind: str) -> BaseException:
        if kind == "torch_oom":
            return torch.cuda.OutOfMemoryError("CUDA out of memory")
        return accel_cls("CUDA error: out of memory")

    # 1. Transient OOM (both torch.cuda.OutOfMemoryError and torch.AcceleratorError) recovers on 1-shot retry.
    for kind in ("torch_oom", "accel_oom"):
        events: list[str] = []
        xfm_p = _make_recording_peer("xfm", events)
        ft_retry = _make_stage_torch(free_seq=[floor * 4], events=events, fail_empty=[_make_oom_exc(kind)])
        out = m_ksr._run_with_stage_oom_retry(
            lambda: ft_retry.empty((1, 4), device=cuda0, dtype=torch.bfloat16),
            lib=None,
            peer_handles=(("xfm", xfm_p),),
            device=cuda0,
            torch_mod=ft_retry,
        )
        assert out.device == cuda0
        assert events == [f"unload:xfm:{capi_mod.QF_UINT64_MAX}", "dev_ctx:cuda:0", "empty_cache", "empty:cuda:(1, 4)"]

    # 2. Persistent OOM triggers offload + empty_cache once, retries once, and fails closed!
    events_p: list[str] = []
    xfm_pp = _make_recording_peer("xfm", events_p)
    ft_persist = _make_stage_torch(
        free_seq=[floor * 4],
        events=events_p,
        fail_empty=[accel_cls("CUDA error: out of memory"), accel_cls("CUDA error: out of memory")],
    )
    with pytest.raises(accel_cls, match="out of memory"):
        m_ksr._run_with_stage_oom_retry(
            lambda: ft_persist.empty((1, 4), device=cuda0, dtype=torch.bfloat16),
            lib=None,
            peer_handles=(("xfm", xfm_pp),),
            device=cuda0,
            torch_mod=ft_persist,
        )
    assert events_p == [f"unload:xfm:{capi_mod.QF_UINT64_MAX}", "dev_ctx:cuda:0", "empty_cache"]

    # 3. Non-OOM errors (including non-OOM AcceleratorError) fail closed immediately with ZERO offload/retry!
    for non_oom in (RuntimeError("shape mismatch"), accel_cls("CUDA error: illegal memory access")):
        events_n: list[str] = []
        xfm_n = _make_recording_peer("xfm", events_n)
        calls = [0]

        def _boom() -> None:
            calls[0] += 1
            raise non_oom

        ft_n = _make_stage_torch(free_seq=[floor * 4], events=events_n)
        with pytest.raises(type(non_oom)):
            m_ksr._run_with_stage_oom_retry(
                _boom,
                lib=None,
                peer_handles=(("xfm", xfm_n),),
                device=cuda0,
                torch_mod=ft_n,
            )
        assert calls[0] == 1
        assert events_n == []

    # 4. Elementwise scaling: transient OOM retries on CUDA; persistent OOM falls back cleanly to CPU float32!
    img_dit = _make_imagesr_4b_ckpt(tmp_path / "img4b_oom.safetensors")
    fvae = _make_flux1_vae_ckpt(tmp_path / "fvae_oom.safetensors")
    m_img = m_ksr.QuantFuncKandinskyImageSRTransformer(dit_path=img_dit, vae_path=fvae, variant="base_4b", _auto_load_lib=False)

    class _FillOneVae:
        def __init__(self, *, fail_float_queue: list[BaseException]) -> None:
            self.fail_float_queue = fail_float_queue
            self.decode_flags: list[int] = []
            self.last_out_lat: _FakeCudaStageTensor | None = None

        def encode(self, **_kw: Any) -> None:
            pass

        def new_decode_params(self) -> capi_mod.QFVaeDecodeParams:
            return capi_mod.QFVaeDecodeParams(struct_size=ctypes.sizeof(capi_mod.QFVaeDecodeParams))

        def decode(self, dp: capi_mod.QFVaeDecodeParams) -> None:
            self.decode_flags.append(int(dp.flags))

    # 4a. _native_vae_encode_5d: transient OOM on .float() retries on CUDA and preserves exact math.
    ev_e1: list[str] = []
    fail_q1: list[BaseException] = [accel_cls("CUDA error: out of memory")]
    enc_t1 = _FakeCudaStageTensor(torch.full((1, 16, 1, 2, 2), 2.0, dtype=torch.bfloat16), cuda0, fail_float=fail_q1)

    class _RetTensorTorch:
        float32 = torch.float32
        bfloat16 = torch.bfloat16
        float16 = torch.float16
        AcceleratorError = accel_cls
        cuda = _make_stage_torch(free_seq=[floor * 4], events=ev_e1).cuda

        def __init__(self, ret_t: _FakeCudaStageTensor) -> None:
            self._ret_t = ret_t

        def empty(self, _shape: tuple[int, ...], *, device: Any, dtype: Any) -> _FakeCudaStageTensor:
            assert device == cuda0
            assert dtype == torch.bfloat16
            return self._ret_t

    res_e1 = m_ksr._native_vae_encode_5d(
        _FillOneVae(fail_float_queue=[]),
        _FakeCudaStageTensor(torch.zeros((1, 1, 16, 16, 3), dtype=torch.bfloat16), cuda0),
        c_lat=16, t_lat=1, h_lat=2, w_lat=2, scaling_factor=0.5, shift_factor=0.25,
        lib=None, peer_handles=(("xfm", _make_recording_peer("xfm", ev_e1)),),
        torch_mod=_RetTensorTorch(enc_t1),
    )
    assert res_e1.device == cuda0
    assert res_e1.dtype == torch.float32
    assert torch.allclose(res_e1._data, torch.full((1, 16, 1, 2, 2), (2.0 - 0.25) * 0.5))
    assert f"unload:xfm:{capi_mod.QF_UINT64_MAX}" in ev_e1
    assert "empty_cache" in ev_e1

    # 4b. _native_vae_encode_5d (shift_factor=0.0): persistent OOM on .float() falls back safely to CPU float32!
    ev_e2: list[str] = []
    fail_q2: list[BaseException] = [
        accel_cls("CUDA error: out of memory"),
        torch.cuda.OutOfMemoryError("CUDA out of memory"),
    ]
    enc_t2 = _FakeCudaStageTensor(torch.full((1, 16, 1, 2, 2), 3.0, dtype=torch.bfloat16), cuda0, fail_float=fail_q2)
    res_e2 = m_ksr._native_vae_encode_5d(
        _FillOneVae(fail_float_queue=[]),
        _FakeCudaStageTensor(torch.zeros((1, 1, 16, 16, 3), dtype=torch.bfloat16), cuda0),
        c_lat=16, t_lat=1, h_lat=2, w_lat=2, scaling_factor=0.5, shift_factor=0.0,
        lib=None, peer_handles=(("xfm", _make_recording_peer("xfm", ev_e2)),),
        torch_mod=_RetTensorTorch(enc_t2),
    )
    assert res_e2.device == torch.device("cpu")
    assert res_e2.dtype == torch.float32
    assert torch.allclose(res_e2._data, torch.full((1, 16, 1, 2, 2), 1.5))
    assert ev_e2.count(f"unload:xfm:{capi_mod.QF_UINT64_MAX}") == 1

    # 4c. _native_vae_decode_5d: persistent OOM on unscale math falls back to CPU + sets HOST flags!
    ev_d: list[str] = []
    dec_vae = _FillOneVae(fail_float_queue=[])
    fail_qd: list[BaseException] = [
        accel_cls("CUDA error: out of memory"),
        accel_cls("CUDA error: out of memory"),
    ]
    dec_lat = _FakeCudaStageTensor(torch.full((1, 16, 1, 2, 2), 1.0, dtype=torch.bfloat16), cuda0, fail_float=fail_qd)
    ft_d = _make_stage_torch(free_seq=[floor * 4], events=ev_d)
    res_d = m_ksr._native_vae_decode_5d(
        dec_vae, dec_lat, out_t=1, out_h=16, out_w=16, scaling_factor=0.5, shift_factor=0.25,
        lib=None, peer_handles=(("xfm", _make_recording_peer("xfm", ev_d)),), torch_mod=ft_d,
    )
    assert res_d.device == torch.device("cpu")
    assert res_d.dtype == torch.float32
    host_flags = capi_mod.QF_VAE_FLAG_LATENT_IS_HOST | capi_mod.QF_VAE_FLAG_OUTPUT_IS_HOST
    assert dec_vae.decode_flags == [host_flags]
    assert f"unload:xfm:{capi_mod.QF_UINT64_MAX}" in ev_d

    # 5. Staging input tensor reference is deleted right after C-API return (before scaling math)!
    import weakref

    class _WeakTrackTensor(_FakeCudaStageTensor):
        pass

    live_ref: list[weakref.ReferenceType[Any]] = []
    events_del: list[str] = []

    class _NonContigPix(_WeakTrackTensor):
        def __init__(self, data: torch.Tensor) -> None:
            super().__init__(data, cuda0)

        def contiguous(self) -> _WeakTrackTensor:
            copy = _WeakTrackTensor(self._data, cuda0, ptr=0xD5000000)
            live_ref.append(weakref.ref(copy))
            return copy

    class _RefCheckLat(_FakeCudaStageTensor):
        def float(self) -> _FakeCudaStageTensor:
            # At the moment elementwise scaling runs, the staging copy `pix` must already be freed!
            assert live_ref and live_ref[0]() is None, "staging input tensor `pix` stayed alive across latent scaling!"
            return super().float()

    class _RefCheckTorch:
        float32 = torch.float32
        bfloat16 = torch.bfloat16
        float16 = torch.float16
        AcceleratorError = accel_cls
        cuda = _make_stage_torch(free_seq=[floor * 4], events=events_del).cuda

        def empty(self, _shape: tuple[int, ...], *, device: Any, dtype: Any) -> _RefCheckLat:
            return _RefCheckLat(torch.ones((1, 16, 1, 2, 2), dtype=dtype), device)

    out_ref = m_ksr._native_vae_encode_5d(
        _FillOneVae(fail_float_queue=[]),
        _NonContigPix(torch.zeros((1, 1, 16, 16, 3), dtype=torch.bfloat16)),
        c_lat=16, t_lat=1, h_lat=2, w_lat=2, scaling_factor=0.5, shift_factor=0.0,
        lib=None, peer_handles=(), torch_mod=_RefCheckTorch(),
    )
    assert out_ref.device == cuda0
    assert torch.allclose(out_ref._data, torch.full((1, 16, 1, 2, 2), 0.5))

    # 6. predict_velocity: CPU input skips CUDA fp32 alloc; CUDA transient staging OOM retries;
    #    persistent .float() OOM falls back to CPU float32.
    m_img._lib = SimpleNamespace(_qf_requires_device_ptrs=True)
    ev_pv: list[str] = []
    alloc_trace: list[str] = []
    m_img._xfm_ctx = SimpleNamespace(
        device_id=0,
        session_begin=lambda **_kw: None,
        step=lambda _sp: None,
        session_end=lambda: None,
    )
    m_img._vae_ctx = _make_recording_peer("vae", ev_pv)

    class _PvTorch:
        float32 = torch.float32
        bfloat16 = torch.bfloat16
        float16 = torch.float16
        AcceleratorError = accel_cls
        cuda = _make_stage_torch(free_seq=[floor * 4], events=ev_pv).cuda

        def __init__(self, *, fail_empty_like: list[BaseException], fail_out_float: list[BaseException]) -> None:
            self._fail_el = fail_empty_like
            self._fail_of = fail_out_float

        @staticmethod
        def device(spec: Any, idx: int | None = None) -> torch.device:
            return torch.device(spec, idx) if idx is not None else torch.device(spec)

        def empty_like(self, t: _FakeCudaStageTensor) -> _FakeCudaStageTensor:
            if self._fail_el:
                raise self._fail_el.pop(0)
            return _FakeCudaStageTensor(
                torch.full(t.shape, 2.0, dtype=t.dtype),
                t.device,
                ptr=t._ptr + 0x100,
                fail_float=self._fail_of,
                on_alloc=alloc_trace,
                label="vel",
            )

    cpu_lat = _FakeCudaStageTensor(torch.zeros((1, 16, 1, 2, 2), dtype=torch.bfloat16), torch.device("cpu"))
    out_cpu_pv = m_img.predict_velocity(cpu_lat, timestep=0.17, torch_mod=_PvTorch(fail_empty_like=[], fail_out_float=[]))
    assert out_cpu_pv.device == torch.device("cpu")
    assert out_cpu_pv.dtype == torch.float32
    assert alloc_trace == ["to:vel:cpu:torch.bfloat16", "float:vel:cpu"]

    ev_pv.clear()
    alloc_trace.clear()
    cuda_lat = _FakeCudaStageTensor(torch.zeros((1, 16, 1, 2, 2), dtype=torch.bfloat16), cuda0)
    out_retry_pv = m_img.predict_velocity(
        cuda_lat,
        timestep=0.17,
        torch_mod=_PvTorch(
            fail_empty_like=[accel_cls("CUDA error: out of memory")],
            fail_out_float=[accel_cls("CUDA error: out of memory"), accel_cls("CUDA error: out of memory")],
        ),
    )
    assert out_retry_pv.device == torch.device("cpu")
    assert out_retry_pv.dtype == torch.float32
    assert torch.allclose(out_retry_pv._data, torch.full((1, 16, 1, 2, 2), 2.0))
    assert ev_pv.count(f"unload:vae:{capi_mod.QF_UINT64_MAX}") == 2


class _StrictDevTensor:
    """Tensor double backed by CPU torch.Tensor that fails loudly on any virtual device mismatch."""

    def __init__(self, data: torch.Tensor, device: torch.device, transfers: list[tuple[torch.device, torch.device]]) -> None:
        self._data = data.detach().cpu().clone()
        self.device = device
        self._transfers = transfers

    @property
    def shape(self) -> torch.Size:
        return self._data.shape

    @property
    def ndim(self) -> int:
        return self._data.ndim

    @property
    def dtype(self) -> torch.dtype:
        return self._data.dtype

    def size(self, dim: int | None = None) -> Any:
        return self._data.size() if dim is None else self._data.size(dim)

    def dim(self) -> int:
        return self._data.dim()

    def numel(self) -> int:
        return int(self._data.numel())

    def element_size(self) -> int:
        return int(self._data.element_size())

    def item(self) -> Any:
        return self._data.item()

    def _wrap(self, data: torch.Tensor, dev: torch.device | None = None) -> _StrictDevTensor:
        return _StrictDevTensor(data, self.device if dev is None else dev, self._transfers)

    def _check_same(self, other: Any) -> Any:
        if isinstance(other, _StrictDevTensor):
            if self.device != other.device:
                raise RuntimeError(
                    f"Expected all tensors to be on the same device, found {self.device} and {other.device}"
                )
            return other._data
        return other

    def to(self, *args: Any, device: Any = None, dtype: Any = None) -> _StrictDevTensor:
        if args:
            arg0 = args[0]
            if isinstance(arg0, torch.dtype):
                dtype = arg0 if dtype is None else dtype
            else:
                device = arg0 if device is None else device
        nd = self.device if device is None else (device if isinstance(device, torch.device) else torch.device(device))
        ndt = self.dtype if dtype is None else dtype
        if nd != self.device:
            self._transfers.append((self.device, nd))
        return _StrictDevTensor(self._data.to(dtype=ndt), nd, self._transfers)

    def contiguous(self) -> _StrictDevTensor:
        return self._wrap(self._data.contiguous())

    def float(self) -> _StrictDevTensor:
        return self._wrap(self._data.float())

    def permute(self, *dims: int) -> _StrictDevTensor:
        return self._wrap(self._data.permute(*dims))

    def reshape(self, *shape: Any) -> _StrictDevTensor:
        return self._wrap(self._data.reshape(*shape))

    def view(self, *shape: Any) -> _StrictDevTensor:
        return self._wrap(self._data.view(*shape))

    def clamp(self, *a: Any, **kw: Any) -> _StrictDevTensor:
        return self._wrap(self._data.clamp(*a, **kw))

    def round(self) -> _StrictDevTensor:
        return self._wrap(self._data.round())

    def floor(self) -> _StrictDevTensor:
        return self._wrap(self._data.floor())

    def squeeze(self, *a: Any) -> _StrictDevTensor:
        return self._wrap(self._data.squeeze(*a))

    def expand(self, *sizes: int) -> _StrictDevTensor:
        return self._wrap(self._data.expand(*sizes))

    def unsqueeze(self, dim: int) -> _StrictDevTensor:
        return self._wrap(self._data.unsqueeze(dim))

    def max(self, *a: Any, **kw: Any) -> _StrictDevTensor:
        return self._wrap(self._data.max(*a, **kw))

    def __getitem__(self, key: Any) -> _StrictDevTensor:
        return self._wrap(self._data[key])

    def __setitem__(self, key: Any, value: Any) -> None:
        self._data[key] = self._check_same(value)

    def __add__(self, other: Any) -> _StrictDevTensor:
        return self._wrap(self._data + self._check_same(other))

    def __radd__(self, other: Any) -> _StrictDevTensor:
        return self._wrap(self._check_same(other) + self._data)

    def __iadd__(self, other: Any) -> _StrictDevTensor:
        self._data = self._data + self._check_same(other)
        return self

    def __sub__(self, other: Any) -> _StrictDevTensor:
        return self._wrap(self._data - self._check_same(other))

    def __rsub__(self, other: Any) -> _StrictDevTensor:
        return self._wrap(self._check_same(other) - self._data)

    def __mul__(self, other: Any) -> _StrictDevTensor:
        return self._wrap(self._data * self._check_same(other))

    def __rmul__(self, other: Any) -> _StrictDevTensor:
        return self._wrap(self._check_same(other) * self._data)

    def __truediv__(self, other: Any) -> _StrictDevTensor:
        return self._wrap(self._data / self._check_same(other))

    def __rtruediv__(self, other: Any) -> _StrictDevTensor:
        return self._wrap(self._check_same(other) / self._data)

    def __pow__(self, other: Any) -> _StrictDevTensor:
        return self._wrap(self._data ** self._check_same(other))

    def __gt__(self, other: Any) -> _StrictDevTensor:
        return self._wrap(self._data > self._check_same(other))


def _make_strict_dev_torch(transfers: list[tuple[torch.device, torch.device]]) -> Any:
    def _wrap(data: torch.Tensor, device: Any) -> _StrictDevTensor:
        dev = device if isinstance(device, torch.device) else torch.device(device)
        return _StrictDevTensor(data, dev, transfers)

    def _same_dev(items: Sequence[_StrictDevTensor]) -> torch.device:
        dev = items[0].device
        for it in items[1:]:
            if it.device != dev:
                raise RuntimeError(f"Expected all tensors to be on the same device, found {dev} and {it.device}")
        return dev

    class _StrictF:
        @staticmethod
        def interpolate(t: _StrictDevTensor, *a: Any, **kw: Any) -> _StrictDevTensor:
            return _wrap(F.interpolate(t._data, *a, **kw), t.device)

        @staticmethod
        def pad(t: _StrictDevTensor, *a: Any, **kw: Any) -> _StrictDevTensor:
            return _wrap(F.pad(t._data, *a, **kw), t.device)

    class _StrictDevTorch:
        float32 = torch.float32
        bfloat16 = torch.bfloat16
        float16 = torch.float16
        long = torch.long
        Generator = torch.Generator
        nn = SimpleNamespace(functional=_StrictF)

        @staticmethod
        def device(spec: Any, idx: int | None = None) -> torch.device:
            return torch.device(spec, idx) if idx is not None else torch.device(spec)

        @staticmethod
        def zeros(shape: Any, *, device: Any, dtype: Any = torch.float32) -> _StrictDevTensor:
            return _wrap(torch.zeros(shape, dtype=dtype), device)

        @staticmethod
        def ones(shape: Any, *, device: Any, dtype: Any = torch.float32) -> _StrictDevTensor:
            return _wrap(torch.ones(shape, dtype=dtype), device)

        @staticmethod
        def full(shape: Any, fill_value: Any, *, device: Any, dtype: Any = torch.float32) -> _StrictDevTensor:
            return _wrap(torch.full(shape, fill_value, dtype=dtype), device)

        @staticmethod
        def arange(*a: Any, device: Any, dtype: Any = torch.float32) -> _StrictDevTensor:
            return _wrap(torch.arange(*a, dtype=dtype), device)

        @staticmethod
        def linspace(*a: Any, dtype: Any = torch.float32, device: Any = "cpu") -> _StrictDevTensor:
            return _wrap(torch.linspace(*a, dtype=dtype), device)

        @staticmethod
        def hann_window(*a: Any, device: Any, dtype: Any = torch.float32) -> _StrictDevTensor:
            return _wrap(torch.hann_window(*a, dtype=dtype), device)

        @staticmethod
        def cos(t: _StrictDevTensor) -> _StrictDevTensor:
            return _wrap(torch.cos(t._data), t.device)

        @staticmethod
        def randn(
            shape: Any,
            *,
            generator: Any = None,
            dtype: Any = torch.float32,
            device: Any = None,
        ) -> _StrictDevTensor:
            dev_obj = torch.device(device) if device is not None else torch.device("cpu")
            return _wrap(torch.randn(shape, generator=generator, dtype=dtype, device="cpu"), dev_obj)

        @staticmethod
        def cat(tensors: Sequence[_StrictDevTensor], dim: int = 0) -> _StrictDevTensor:
            dev = _same_dev(tensors)
            return _wrap(torch.cat([t._data for t in tensors], dim=dim), dev)

        @staticmethod
        def stack(tensors: Sequence[_StrictDevTensor], dim: int = 0) -> _StrictDevTensor:
            dev = _same_dev(tensors)
            return _wrap(torch.stack([t._data for t in tensors], dim=dim), dev)

        @staticmethod
        def sum(t: _StrictDevTensor, dim: int | None = None) -> _StrictDevTensor:
            return _wrap(torch.sum(t._data) if dim is None else torch.sum(t._data, dim=dim), t.device)

        @staticmethod
        def where(cond: _StrictDevTensor, x: _StrictDevTensor, y: _StrictDevTensor) -> _StrictDevTensor:
            dev = _same_dev((cond, x, y))
            return _wrap(torch.where(cond._data, x._data, y._data), dev)

        @staticmethod
        def gather(t: _StrictDevTensor, dim: int, index: _StrictDevTensor) -> _StrictDevTensor:
            dev = _same_dev((t, index))
            return _wrap(torch.gather(t._data, dim=dim, index=index._data), dev)

    return _StrictDevTorch()


def test_kandinsky_sr_multigpu_peer_filter_and_pipeline_cpu_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    floor = 256 * 1024 * 1024
    cuda0 = torch.device("cuda", 0)
    cuda1 = torch.device("cuda", 1)
    cpu = torch.device("cpu")

    # 1. Multi-GPU asymmetric negative test: never offload a peer handle on a different GPU!
    ev_mg: list[str] = []
    xfm_gpu0 = SimpleNamespace(
        device_id=0,
        current_session=None,
        unload_vram=lambda req: ev_mg.append(f"unload:xfm0:{req}") or 1,
    )
    xfm_gpu1 = SimpleNamespace(
        device_id=1,
        current_session=None,
        unload_vram=lambda req: ev_mg.append(f"unload:xfm1:{req}") or 1,
    )
    xfm_bool = SimpleNamespace(
        device_id=True,
        current_session=None,
        unload_vram=lambda req: ev_mg.append(f"unload:xfm_bool:{req}") or 1,
    )
    ft_mg = _make_stage_torch(free_seq=[floor - 1, floor - 1], events=ev_mg)
    assert (
        m_ksr._ensure_stage_cuda_headroom(
            None, peer_handles=(("xfm", xfm_gpu0),), device=cuda1, min_bytes=1, torch_mod=ft_mg
        )
        is False
    )
    assert not any(e.startswith("unload:") for e in ev_mg)
    assert (
        m_ksr._force_reclaim_stage_cuda(
            None, peer_handles=(("xfm", xfm_gpu0),), device=cuda1, torch_mod=ft_mg
        )
        is False
    )
    assert not any(e.startswith("unload:") for e in ev_mg)

    # Same-card device_id=1 offloads normally; non-int bool device_id fails closed on non-zero cuda:1
    # (consistent with vsr._is_peer_same_cuda_device multi-GPU unknown-peer protection).
    ev_mg.clear()
    ft_mg2 = _make_stage_torch(free_seq=[floor - 1, floor - 1], events=ev_mg)
    assert (
        m_ksr._ensure_stage_cuda_headroom(
            None,
            peer_handles=(("xfm", xfm_gpu0), ("xfm", xfm_gpu1), ("xfm", xfm_bool)),
            device=cuda1,
            min_bytes=1,
            torch_mod=ft_mg2,
        )
        is True
    )
    assert [e for e in ev_mg if e.startswith("unload:")] == [
        f"unload:xfm1:{capi_mod.QF_UINT64_MAX}",
    ]

    # On single-GPU cuda:0, bool device_id=True is not misread as int 1 and still offloads.
    ev_mg.clear()
    ft_mg_s0 = _make_stage_torch(free_seq=[floor - 1, floor - 1], events=ev_mg)
    assert (
        m_ksr._ensure_stage_cuda_headroom(
            None,
            peer_handles=(("xfm", xfm_gpu0), ("xfm", xfm_gpu1), ("xfm", xfm_bool)),
            device=cuda0,
            min_bytes=1,
            torch_mod=ft_mg_s0,
        )
        is True
    )
    assert [e for e in ev_mg if e.startswith("unload:")] == [
        f"unload:xfm0:{capi_mod.QF_UINT64_MAX}",
        f"unload:xfm_bool:{capi_mod.QF_UINT64_MAX}",
    ]

    # device=torch.device("cuda") (index is None) consults torch.cuda.current_device().
    ev_mg.clear()
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    ft_mg3 = _make_stage_torch(free_seq=[floor - 1, floor - 1], events=ev_mg)
    assert (
        m_ksr._force_reclaim_stage_cuda(
            None, peer_handles=(("xfm", xfm_gpu0), ("xfm", xfm_gpu1)), device=torch.device("cuda"), torch_mod=ft_mg3
        )
        is True
    )
    assert [e for e in ev_mg if e.startswith("unload:")] == [f"unload:xfm1:{capi_mod.QF_UINT64_MAX}"]

    # 2. Pipeline-level CUDA->CPU fallback integration tests across all 5 pipeline paths.
    img4b_ckpt = _make_imagesr_4b_ckpt(tmp_path / "img4b_fb.safetensors")
    flash_ckpt = _make_imagesr_flash_ckpt(tmp_path / "flash_fb.safetensors")
    fvae_ckpt = _make_flux1_vae_ckpt(tmp_path / "fvae_fb.safetensors")
    vsr_ckpt = _make_vsr_dit_ckpt(tmp_path / "vsr_fb.safetensors")
    kvae_ckpt = _make_kvae3d_ckpt(tmp_path / "kvae_fb.safetensors")

    xfm_4b = m_ksr.QuantFuncKandinskyImageSRTransformer(
        dit_path=img4b_ckpt, vae_path=fvae_ckpt, variant="base_4b", _auto_load_lib=False
    )
    xfm_fl = m_ksr.QuantFuncKandinskyImageSRTransformer(
        dit_path=flash_ckpt, vae_path=fvae_ckpt, variant="flash_2b", _auto_load_lib=False
    )
    xfm_vsr = m_ksr.QuantFuncKandinskyVideoSRTransformer(
        dit_path=vsr_ckpt, vae_path=kvae_ckpt, _auto_load_lib=False
    )

    def _assert_no_cpu_to_cuda(transfers: list[tuple[torch.device, torch.device]], label: str) -> None:
        bad = [(s, d) for s, d in transfers if s.type == "cpu" and d.type == "cuda"]
        assert not bad, f"{label}: unexpected CPU->CUDA bounce-back transfers: {bad}"

    # 2a. ImageSR 4B _run_4b_single: tile 0 mixes CUDA z_lq + CPU v_pred & CPU decode; tile 1 stays CUDA.
    tr_4b: list[tuple[torch.device, torch.device]] = []
    ft_4b = _make_strict_dev_torch(tr_4b)
    cnt_4b = {"enc": 0, "dit": 0, "dec": 0}

    def _enc_4b(p: _StrictDevTensor) -> _StrictDevTensor:
        cnt_4b["enc"] += 1
        return _StrictDevTensor(torch.full((1, 16, 1, p.shape[2] // 8, p.shape[3] // 8), 0.6), cuda0, tr_4b)

    def _dit_4b(z: _StrictDevTensor, _t: float) -> _StrictDevTensor:
        cnt_4b["dit"] += 1
        dev = cpu if cnt_4b["dit"] == 1 else cuda0
        return _StrictDevTensor(torch.full(z.shape, 0.2), dev, tr_4b)

    def _dec_4b(z: _StrictDevTensor) -> _StrictDevTensor:
        cnt_4b["dec"] += 1
        dev = cpu if cnt_4b["dec"] == 1 else cuda0
        val = float(z._data.mean().item())
        return _StrictDevTensor(torch.full((1, 1, z.shape[3] * 8, z.shape[4] * 8, 3), val), dev, tr_4b)

    pipe_4b = p_ksr.QuantFuncKandinskyImageSRPipeline(
        xfm_4b, runner={"encode": _enc_4b, "dit": _dit_4b, "decode": _dec_4b}, _auto_load_lib=False
    )
    img_4b = _StrictDevTensor(torch.full((1, 12, 20, 3), 0.5), cuda0, tr_4b)
    out_4b = pipe_4b._run_4b_single(img_4b, upscale_factor=2, timestep=0.5, tile_size=16, tile_overlap=8, torch_mod=ft_4b)
    assert out_4b.device == cpu
    assert out_4b.shape == (1, 24, 40, 3)
    assert torch.allclose(out_4b._data, torch.full((1, 24, 40, 3), 0.5))
    assert cnt_4b["enc"] >= 2 and cnt_4b["dec"] >= 2
    _assert_no_cpu_to_cuda(tr_4b, "imagesr_4b")

    # 2b. ImageSR Flash _flash_vae_pass (encode + decode) + _run_flash_single.
    tr_fl: list[tuple[torch.device, torch.device]] = []
    ft_fl = _make_strict_dev_torch(tr_fl)
    call_fl = {"enc": 0, "dec": 0}

    def _enc_fl(p: _StrictDevTensor) -> _StrictDevTensor:
        call_fl["enc"] += 1
        dev = cpu if call_fl["enc"] == 2 else cuda0  # tile 0 CUDA, tile 1 falls back to CPU
        return _StrictDevTensor(torch.full((1, 16, 1, p.shape[2] // 8, p.shape[3] // 8), 0.7), dev, tr_fl)

    def _dit_fl(z: _StrictDevTensor, _t: float) -> _StrictDevTensor:
        return _StrictDevTensor(torch.full(z.shape, 0.4), cpu, tr_fl)

    def _dec_fl(z: _StrictDevTensor) -> _StrictDevTensor:
        call_fl["dec"] += 1
        dev = cpu if call_fl["dec"] == 1 else cuda0  # tile 0 falls back to CPU, tile 1 stays CUDA
        val = float(z._data.mean().item())
        return _StrictDevTensor(torch.full((1, 1, z.shape[3] * 8, z.shape[4] * 8, 3), val), dev, tr_fl)

    pipe_fl = p_ksr.QuantFuncKandinskyImageSRPipeline(
        xfm_fl, runner={"encode": _enc_fl, "dit": _dit_fl, "decode": _dec_fl}, _auto_load_lib=False
    )
    img_fl = _StrictDevTensor(torch.full((1, 32, 32, 3), 0.3), cuda0, tr_fl)
    out_fl = pipe_fl._run_flash_single(img_fl, upscale_factor=2, timestep=0.5, tile_size=32, tile_overlap=16, torch_mod=ft_fl)
    assert out_fl.device == cpu
    assert out_fl.shape == (1, 64, 64, 3)
    assert torch.allclose(out_fl._data, torch.full((1, 64, 64, 3), 0.5))
    assert call_fl["enc"] >= 2 and call_fl["dec"] >= 2
    _assert_no_cpu_to_cuda(tr_fl, "imagesr_flash")

    # 2c. VSR _denoise_tile_latent: 2-step PiflowScheduler with x on CUDA and step 0 returning CPU!
    tr_dn: list[tuple[torch.device, torch.device]] = []
    ft_dn = _make_strict_dev_torch(tr_dn)
    step_devs: list[torch.device] = []

    def _dit_piflow(x: _StrictDevTensor, _sig: float, idx: int, _total: int) -> _StrictDevTensor:
        step_devs.append(x.device)
        dev = cpu if idx == 0 else cuda0
        return _StrictDevTensor(torch.zeros((1, 640, x.shape[2], x.shape[3], x.shape[4])), dev, tr_dn)

    pipe_vsr_pf = p_ksr.QuantFuncKandinskyVideoSRPipeline(
        xfm_vsr, runner={"dit": _dit_piflow}, _auto_load_lib=False
    )
    lq_cuda = _StrictDevTensor(torch.full((1, 64, 1, 2, 2), 0.25), cuda0, tr_dn)
    warned = [False]
    # Note: _denoise_tile_latent seeds noise on CPU then calls .to(device=lq_lat_bcthw.device); filter that single init transfer.
    out_pf = pipe_vsr_pf._denoise_tile_latent(
        lq_cuda, base_h=16, base_w=16, num_inference_steps=2, tile_seed=7, warned_steps=warned, torch_mod=ft_dn
    )
    assert out_pf.device == cpu
    assert step_devs == [cuda0, cpu]
    assert torch.isfinite(out_pf._data).all()
    assert len([(s, d) for s, d in tr_dn if s.type == "cpu" and d.type == "cuda"]) == 1  # noise init only

    # Teacher Euler branch (n_grid == 1): x on CUDA, vel on CPU -> exact step without mismatch.
    vsr_euler_ckpt = _make_vsr_dit_ckpt(tmp_path / "vsr_euler_fb.safetensors", out_ch=64, in_ch=129)
    xfm_euler = m_ksr.QuantFuncKandinskyVideoSRTransformer(
        dit_path=vsr_euler_ckpt, vae_path=kvae_ckpt, _auto_load_lib=False
    )
    tr_eu: list[tuple[torch.device, torch.device]] = []
    ft_eu = _make_strict_dev_torch(tr_eu)
    pipe_euler = p_ksr.QuantFuncKandinskyVideoSRPipeline(
        xfm_euler,
        runner={"dit": lambda x, _s, _i, _n: _StrictDevTensor(torch.full(x.shape, 0.5), cpu, tr_eu)},
        _auto_load_lib=False,
    )
    out_eu = pipe_euler._denoise_tile_latent(
        _StrictDevTensor(torch.zeros((1, 64, 1, 2, 2)), cuda0, tr_eu),
        base_h=16, base_w=16, num_inference_steps=3, tile_seed=11, warned_steps=[False], torch_mod=ft_eu,
    )
    assert out_eu.device == cpu
    assert torch.isfinite(out_eu._data).all()

    # 2d. VSR _run_spatial_window: both stitch_mode="latent" and stitch_mode="pixels" with mixed CUDA/CPU tiles.
    for smode in ("latent", "pixels"):
        tr_sw: list[tuple[torch.device, torch.device]] = []
        ft_sw = _make_strict_dev_torch(tr_sw)
        sw_cnt = {"dit": 0, "dec": 0}

        def _sw_enc(p: _StrictDevTensor) -> _StrictDevTensor:
            return _StrictDevTensor(torch.full((1, 64, 1, p.shape[2] // 16, p.shape[3] // 16), 0.2), cuda0, tr_sw)

        def _sw_dit(x: _StrictDevTensor, _sig: float, _i: int, _n: int) -> _StrictDevTensor:
            sw_cnt["dit"] += 1
            dev = cpu if sw_cnt["dit"] >= 3 else cuda0  # tile 0 CUDA, tile 1 falls back to CPU
            return _StrictDevTensor(torch.zeros((1, 640, x.shape[2], x.shape[3], x.shape[4])), dev, tr_sw)

        def _sw_dec(z: _StrictDevTensor, *, out_frames: int) -> _StrictDevTensor:
            sw_cnt["dec"] += 1
            dev = (cpu if sw_cnt["dec"] == 2 else cuda0) if smode == "pixels" else z.device
            return _StrictDevTensor(torch.full((1, out_frames, z.shape[3] * 16, z.shape[4] * 16, 3), 0.4), dev, tr_sw)

        pipe_sw = p_ksr.QuantFuncKandinskyVideoSRPipeline(
            xfm_vsr,
            runner={"encode": _sw_enc, "dit": _sw_dit, "decode": _sw_dec},
            _auto_load_lib=False,
        )
        # Use small snap-16-aligned base_resolutions so 16x32 forces 2 horizontal tiles.
        monkeypatch.setitem(pipe_sw.vsr_config, "base_resolutions", [[32, 32]])
        win_in = _StrictDevTensor(torch.full((1, 16, 32, 3), 0.5), cuda0, tr_sw)
        out_sw = pipe_sw._run_spatial_window(
            win_in,
            tiling_scale=2,
            pre_upscale=1.0,
            seed=42,
            num_inference_steps=2,
            overlap=0.2,
            stitch_mode=smode,
            warned_steps=[False],
            torch_mod=ft_sw,
        )
        assert out_sw.device == cpu, f"{smode}: expected CPU fallback output, got {out_sw.device}"
        assert out_sw.shape == (1, 32, 64, 3)
        assert torch.allclose(out_sw._data, torch.full((1, 32, 64, 3), 0.4))
        assert sw_cnt["dit"] >= 4

    # 2e. Shared fallback helper guards for batch cat, color_fix ref, multi-window blend, and alpha.
    tr_h: list[tuple[torch.device, torch.device]] = []
    acc_h = _StrictDevTensor(torch.ones((1, 2, 2, 3)), cuda0, tr_h)
    wts_h = _StrictDevTensor(torch.ones((1, 2, 2, 1)), cuda0, tr_h)
    win_h = _StrictDevTensor(torch.ones((1, 2, 2, 1)), cuda0, tr_h)
    rhs_h = _StrictDevTensor(torch.full((1, 2, 2, 3), 2.0), cpu, tr_h)
    acc_h, wts_h, win_h, rhs_h = p_ksr._align_accum_for_cpu_fallback(acc_h, wts_h, win_h, rhs_h)
    assert (acc_h.device, wts_h.device, win_h.device, rhs_h.device) == (cpu, cpu, cpu, cpu)
    acc_h += rhs_h * win_h
    assert torch.allclose(acc_h._data, torch.full((1, 2, 2, 3), 3.0))
    _assert_no_cpu_to_cuda(tr_h, "align_helpers")


# ── S09: ImageSR 4B 3-Phase Batching & Color-Fix 6G CUDA OOM Recovery ──────


def test_imagesr_4b_three_phase_batching_order_and_bit_exact(tmp_path: Path) -> None:
    """_run_4b_single must run all encodes, then all DiT steps, then all decodes with 0.0 drift."""
    img4b_ckpt = _make_imagesr_4b_ckpt(tmp_path / "img4b_3ph.safetensors")
    fvae_ckpt = _make_flux1_vae_ckpt(tmp_path / "fvae_3ph.safetensors")
    xfm_4b = m_ksr.QuantFuncKandinskyImageSRTransformer(
        dit_path=img4b_ckpt, vae_path=fvae_ckpt, variant="base_4b", _auto_load_lib=False
    )

    def _enc_det(p: torch.Tensor) -> torch.Tensor:
        # [1, 1, H, W, 3] -> deterministic non-constant [1, 16, 1, H//8, W//8]
        p_nchw = p[:, 0].permute(0, 3, 1, 2).float()
        ds = F.avg_pool2d(p_nchw, kernel_size=8, stride=8)
        ch = torch.linspace(0.75, 1.25, 16, dtype=torch.float32).view(1, 16, 1, 1)
        return (ds[:, :1].repeat(1, 16, 1, 1) * ch + 0.1 * ds[:, 1:2]).unsqueeze(2)

    def _dit_det(z: torch.Tensor, t: float) -> torch.Tensor:
        return (z.float() * 0.25 - 0.05 * float(t)).sin()

    def _dec_det(z: torch.Tensor) -> torch.Tensor:
        z_nchw = z[:, :, 0].float()
        rgb = torch.stack(
            [z_nchw[:, 0:4].mean(dim=1), z_nchw[:, 4:10].mean(dim=1), z_nchw[:, 10:16].mean(dim=1)],
            dim=1,
        )
        up = F.interpolate(rgb, scale_factor=8, mode="nearest")
        return up.permute(0, 2, 3, 1).unsqueeze(1).contiguous()

    def _interleaved_ref(
        img_1hwc: torch.Tensor, *, upscale_factor: int, timestep: float, tile_size: int, tile_overlap: int
    ) -> torch.Tensor:
        nchw = img_1hwc.permute(0, 3, 1, 2).float()
        _, _, orig_h, orig_w = (int(d) for d in nchw.shape)
        lq_tile = tile_size // upscale_factor
        overlap_frac = float(tile_overlap) / float(tile_size)
        stride = lq_tile if tile_overlap == 0 else max(1, int(lq_tile * (1.0 - overlap_frac)))
        pad_h, pad_w = max(0, lq_tile - orig_h), max(0, lq_tile - orig_w)
        padded = F.pad(nchw, (0, pad_w, 0, pad_h), mode="replicate") if (pad_h > 0 or pad_w > 0) else nchw
        p_h, p_w = int(padded.shape[2]), int(padded.shape[3])
        tops = p_ksr._imagesr_tile_positions(p_h, lq_tile, stride)
        lefts = p_ksr._imagesr_tile_positions(p_w, lq_tile, stride)
        acc = torch.zeros((1, 3, p_h * upscale_factor, p_w * upscale_factor), dtype=torch.float32)
        wts = torch.zeros((1, 1, p_h * upscale_factor, p_w * upscale_factor), dtype=torch.float32)
        for ri, top in enumerate(tops):
            for ci, left in enumerate(lefts):
                tile = padded[:, :, top : top + lq_tile, left : left + lq_tile]
                if upscale_factor != 1:
                    tile = F.interpolate(tile, size=(tile_size, tile_size), mode="bicubic", align_corners=False)
                z_lq = _enc_det(tile.clamp(0.0, 1.0).permute(0, 2, 3, 1).unsqueeze(1).contiguous())
                v_pred = _dit_det(z_lq, timestep)
                z_hr = z_lq.float() - float(timestep) * v_pred.float()
                pred = _dec_det(z_hr)[:, 0].permute(0, 3, 1, 2).float()
                if tile_overlap == 0:
                    win = torch.ones((1, 1, tile_size, tile_size), dtype=torch.float32)
                else:
                    win = p_ksr._boundary_aware_window(
                        tile_size,
                        tile_size,
                        top=(ri == 0),
                        bottom=(ri == len(tops) - 1),
                        left=(ci == 0),
                        right=(ci == len(lefts) - 1),
                        device=torch.device("cpu"),
                        torch_mod=torch,
                    ).view(1, 1, tile_size, tile_size)
                ty, tx = top * upscale_factor, left * upscale_factor
                acc[:, :, ty : ty + tile_size, tx : tx + tile_size] += pred * win
                wts[:, :, ty : ty + tile_size, tx : tx + tile_size] += win
        eps = float(xfm_4b.vsr_config.get("weight_clamp_eps", 1e-20))
        return (acc / wts.clamp(min=eps)).clamp(0.0, 1.0)[:, :, : orig_h * upscale_factor, : orig_w * upscale_factor].permute(0, 2, 3, 1).contiguous()

    for factor, side, ov in ((2, 12, 8), (2, 16, 0), (1, 24, 8)):
        phases: list[str] = []
        pipe = p_ksr.QuantFuncKandinskyImageSRPipeline(
            xfm_4b,
            runner={
                "encode": lambda p, _ph=phases: (_ph.append("enc") or _enc_det(p)),
                "dit": lambda z, t, _ph=phases: (_ph.append("dit") or _dit_det(z, t)),
                "decode": lambda z, _ph=phases: (_ph.append("dec") or _dec_det(z)),
            },
            _auto_load_lib=False,
        )
        grid = torch.linspace(0.05, 0.95, side * side * 3, dtype=torch.float32).reshape(1, side, side, 3)
        img = (grid + 0.1 * (grid * 7.0).sin()).clamp(0.0, 1.0)
        out = pipe._run_4b_single(
            img, upscale_factor=factor, timestep=0.5, tile_size=16, tile_overlap=ov, torch_mod=torch
        )
        ref = _interleaved_ref(img, upscale_factor=factor, timestep=0.5, tile_size=16, tile_overlap=ov)
        assert phases == ["enc"] * 4 + ["dit"] * 4 + ["dec"] * 4, f"factor={factor}, ov={ov}: {phases}"
        assert float((out - ref).abs().max().item()) == 0.0

    # Strict CUDA->CPU fallback monotonicity under 3-phase 2x2 execution (no CPU->CUDA bounce-back).
    cuda0 = torch.device("cuda", 0)
    cpu = torch.device("cpu")
    tr: list[tuple[torch.device, torch.device]] = []
    ft = _make_strict_dev_torch(tr)
    ph_fb: list[str] = []

    def _enc_fb(p: _StrictDevTensor) -> _StrictDevTensor:
        ph_fb.append("enc")
        return _StrictDevTensor(_enc_det(p._data), cuda0, tr)

    def _dit_fb(z: _StrictDevTensor, t: float) -> _StrictDevTensor:
        ph_fb.append("dit")
        dev = cpu if ph_fb.count("dit") == 1 else cuda0
        return _StrictDevTensor(_dit_det(z._data, t), dev, tr)

    def _dec_fb(z: _StrictDevTensor) -> _StrictDevTensor:
        ph_fb.append("dec")
        dev = cpu if ph_fb.count("dec") == 1 else cuda0
        return _StrictDevTensor(_dec_det(z._data), dev, tr)

    pipe_fb = p_ksr.QuantFuncKandinskyImageSRPipeline(
        xfm_4b,
        runner={"encode": _enc_fb, "dit": _dit_fb, "decode": _dec_fb},
        _auto_load_lib=False,
    )
    grid_fb = torch.linspace(0.05, 0.95, 12 * 12 * 3, dtype=torch.float32).reshape(1, 12, 12, 3)
    out_fb = pipe_fb._run_4b_single(
        _StrictDevTensor(grid_fb, cuda0, tr),
        upscale_factor=2,
        timestep=0.5,
        tile_size=16,
        tile_overlap=8,
        torch_mod=ft,
    )
    ref_fb = _interleaved_ref(grid_fb, upscale_factor=2, timestep=0.5, tile_size=16, tile_overlap=8)
    assert ph_fb == ["enc"] * 4 + ["dit"] * 4 + ["dec"] * 4
    assert out_fb.device == cpu
    assert float((out_fb._data - ref_fb).abs().max().item()) == 0.0
    assert not [(s, d) for s, d in tr if s.type == "cpu" and d.type == "cuda"]


def test_imagesr_color_correction_cuda_oom_recovery_and_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Color correction must do 1-shot reclaim on CUDA OOM, fall back to CPU on persistent OOM, and re-raise non-OOM."""
    img4b_ckpt = _make_imagesr_4b_ckpt(tmp_path / "img4b_cc_oom.safetensors")
    fvae_ckpt = _make_flux1_vae_ckpt(tmp_path / "fvae_cc_oom.safetensors")
    xfm = m_ksr.QuantFuncKandinskyImageSRTransformer(
        dit_path=img4b_ckpt, vae_path=fvae_ckpt, variant="base_4b", _auto_load_lib=False
    )
    cuda0 = torch.device("cuda", 0)
    cpu = torch.device("cpu")
    accel_cls = getattr(torch, "AcceleratorError", RuntimeError)

    class _CCDevTensor(_StrictDevTensor):
        def is_floating_point(self) -> bool:
            return bool(self._data.is_floating_point())

        def all(self) -> _CCDevTensor:
            return _CCDevTensor(self._data.all(), self.device, self._transfers)

        def item(self) -> Any:
            return self._data.item()

        def _wrap(self, data: torch.Tensor, device: torch.device | None = None) -> _CCDevTensor:
            return _CCDevTensor(data, self.device if device is None else device, self._transfers)

    def _make_cc_torch(
        events: list[str],
        transfers: list[tuple[torch.device, torch.device]],
        *,
        fail_interp: list[BaseException] | None = None,
    ) -> Any:
        def _wrap(data: torch.Tensor, dev: Any) -> _CCDevTensor:
            d = dev if isinstance(dev, torch.device) else torch.device(dev)
            return _CCDevTensor(data, d, transfers)

        def _same_dev(items: Sequence[_StrictDevTensor]) -> torch.device:
            d0 = items[0].device
            for it in items[1:]:
                if it.device != d0:
                    raise RuntimeError(f"Expected all tensors on {d0}, found {it.device}")
            return d0

        class _CCF:
            @staticmethod
            def interpolate(t: _StrictDevTensor, *a: Any, **kw: Any) -> _CCDevTensor:
                if getattr(t.device, "type", None) == "cuda" and fail_interp:
                    raise fail_interp.pop(0)
                return _wrap(F.interpolate(t._data, *a, **kw), t.device)

            @staticmethod
            def pad(t: _StrictDevTensor, *a: Any, **kw: Any) -> _CCDevTensor:
                return _wrap(F.pad(t._data, *a, **kw), t.device)

        class _DevCtx:
            def __init__(self, dev: Any) -> None:
                self.dev = dev

            def __enter__(self) -> None:
                events.append(f"dev_ctx:{self.dev}")

            def __exit__(self, *_a: Any) -> None:
                pass

        class _CCTorch:
            Tensor = _CCDevTensor
            float32 = torch.float32
            bfloat16 = torch.bfloat16
            float16 = torch.float16
            AcceleratorError = accel_cls
            nn = SimpleNamespace(functional=_CCF)
            cuda = SimpleNamespace(
                OutOfMemoryError=torch.cuda.OutOfMemoryError,
                is_initialized=lambda: True,
                empty_cache=lambda: events.append("empty_cache"),
                device=lambda dev: _DevCtx(dev),
            )

            @staticmethod
            def device(spec: Any, idx: int | None = None) -> torch.device:
                return torch.device(spec, idx) if idx is not None else torch.device(spec)

            @staticmethod
            def zeros(shape: Any, *, device: Any, dtype: Any = torch.float32) -> _CCDevTensor:
                return _wrap(torch.zeros(shape, dtype=dtype), device)

            @staticmethod
            def ones(shape: Any, *, device: Any, dtype: Any = torch.float32) -> _CCDevTensor:
                return _wrap(torch.ones(shape, dtype=dtype), device)

            @staticmethod
            def isfinite(t: _StrictDevTensor) -> _CCDevTensor:
                return _wrap(torch.isfinite(t._data), t.device)

            @staticmethod
            def cat(tensors: Sequence[_StrictDevTensor], dim: int = 0) -> _CCDevTensor:
                return _wrap(torch.cat([t._data for t in tensors], dim=dim), _same_dev(tensors))

        return _CCTorch()

    def _assert_no_c2c(tr: list[tuple[torch.device, torch.device]], label: str) -> None:
        bad = [(s, d) for s, d in tr if s.type == "cpu" and d.type == "cuda"]
        assert not bad, f"{label}: unexpected CPU->CUDA transfer: {bad}"

    def _make_pipe_and_peers(
        events: list[str],
        fail_cf: list[BaseException] | None = None,
        *,
        cf_calls: list[str] | None = None,
    ) -> p_ksr.QuantFuncKandinskyImageSRPipeline:
        xfm._vae_ctx = _make_recording_peer("vae", events)
        xfm._xfm_ctx = _make_recording_peer("xfm", events)
        pipe = p_ksr.QuantFuncKandinskyImageSRPipeline(
            xfm,
            runner={
                "encode": lambda p: _CCDevTensor(
                    torch.full((1, 16, 1, p.shape[2] // 8, p.shape[3] // 8), 0.6), p.device, p._transfers
                ),
                "dit": lambda z, _t: _CCDevTensor(torch.zeros_like(z._data), z.device, z._transfers),
                "decode": lambda z: _CCDevTensor(
                    torch.full((1, 1, z.shape[3] * 8, z.shape[4] * 8, 3), 0.7), z.device, z._transfers
                ),
            },
            _auto_load_lib=False,
        )

        def _fake_apply_color_fix(sr_t: Any, ref_t: Any, **kw: Any) -> Any:
            if cf_calls is not None:
                cf_calls.append(f"{sr_t.device.type}:{ref_t.device.type}:{kw['mode']}")
            if sr_t.device != ref_t.device:
                raise RuntimeError(f"Mixed devices in color fix: {sr_t.device} vs {ref_t.device}")
            if sr_t.device.type == "cuda" and fail_cf:
                raise fail_cf.pop(0)
            res = m_vsr.apply_vsr_color_fix_streaming(
                sr_t._data,
                ref_t._data,
                mode=kw["mode"],
                luminance_weight=kw["luminance_weight"],
                fidelity_blend=kw["fidelity_blend"],
                wavelet_levels=kw["wavelet_levels"],
                strict_dilations=kw["strict_dilations"],
                native_wavelet_min_side=kw["native_wavelet_min_side"],
                torch_mod=torch,
            )
            return _CCDevTensor(res, sr_t.device, sr_t._transfers)

        monkeypatch.setattr(pipe._runtime, "apply_color_fix", _fake_apply_color_fix)
        return pipe

    raw_rgb = torch.linspace(0.1, 0.9, 8 * 8 * 3, dtype=torch.float32).reshape(1, 8, 8, 3)
    raw_alpha = torch.full((1, 8, 8, 1), 0.5, dtype=torch.float32)
    raw_rgba = torch.cat([raw_rgb, raw_alpha], dim=-1)
    ref_sr_raw = torch.full((1, 16, 16, 3), 0.7, dtype=torch.float32)
    ref_rgb_up = F.interpolate(raw_rgb.permute(0, 3, 1, 2), size=(16, 16), mode="bicubic", align_corners=False).clamp(0.0, 1.0).permute(0, 2, 3, 1).contiguous()

    # (i) reclaim_idle_cuda: CPU no-op and multi-GPU peer filter.
    ev_r: list[str] = []
    xfm._vae_ctx = SimpleNamespace(device_id=0, unload_vram=lambda req: ev_r.append(f"vae0:{req}") or 1)
    xfm._xfm_ctx = SimpleNamespace(
        device_id=1, current_session=None, unload_vram=lambda req: ev_r.append(f"xfm1:{req}") or 1
    )
    ft_r = _make_cc_torch(ev_r, [])
    assert xfm.reclaim_idle_cuda(device=cpu, torch_mod=ft_r) is False
    assert ev_r == []
    assert xfm.reclaim_idle_cuda(device=cuda0, torch_mod=ft_r) is True
    assert ev_r == [f"vae0:{capi_mod.QF_UINT64_MAX}", f"dev_ctx:{cuda0}", "empty_cache"]

    for cc_mode in ("wavelet", "adain"):
        expected_rgb = m_vsr.apply_vsr_color_fix_streaming(
            ref_sr_raw,
            ref_rgb_up,
            mode=cc_mode,
            luminance_weight=float(xfm.vsr_config["default_luminance_weight"]),
            fidelity_blend=float(xfm.vsr_config["default_fidelity_blend"]),
            wavelet_levels=int(xfm.vsr_config["default_wavelet_levels"]),
            strict_dilations=True,
            native_wavelet_min_side=int(xfm.vsr_config.get("native_wavelet_min_side", 128)),
            torch_mod=torch,
        ).float()

        # (a) Normal CUDA path: 0 offloads, 0 empty_cache, stays on CUDA.
        ev, tr, calls = [], [], []
        ft = _make_cc_torch(ev, tr)
        pipe = _make_pipe_and_peers(ev, cf_calls=calls)
        monkeypatch.setitem(sys.modules, "torch", ft)
        out_ok = pipe(
            _CCDevTensor(raw_rgb, cuda0, tr),
            upscale_factor=2,
            tile_size=16,
            tile_overlap=0,
            color_correction=cc_mode,
        )
        assert out_ok.device == cuda0 and ev == [] and calls == [f"cuda:cuda:{cc_mode}"]
        assert float((out_ok._data - expected_rgb).abs().max().item()) == 0.0

        # (b) Transient CUDA OOM (torch OutOfMemoryError + AcceleratorError): 1 reclaim, stays on CUDA.
        for oom_exc in (
            torch.cuda.OutOfMemoryError("CUDA out of memory"),
            accel_cls("CUDA error: out of memory"),
        ):
            ev, tr, calls = [], [], []
            ft = _make_cc_torch(ev, tr)
            pipe = _make_pipe_and_peers(ev, fail_cf=[oom_exc], cf_calls=calls)
            monkeypatch.setitem(sys.modules, "torch", ft)
            out_rt = pipe(
                _CCDevTensor(raw_rgb, cuda0, tr),
                upscale_factor=2,
                tile_size=16,
                tile_overlap=0,
                color_correction=cc_mode,
            )
            assert out_rt.device == cuda0
            assert calls == [f"cuda:cuda:{cc_mode}", f"cuda:cuda:{cc_mode}"]
            assert [e for e in ev if not e.startswith("dev_ctx:")] == [
                f"unload:vae:{capi_mod.QF_UINT64_MAX}",
                f"unload:xfm:{capi_mod.QF_UINT64_MAX}",
                "empty_cache",
            ]
            assert float((out_rt._data - expected_rgb).abs().max().item()) == 0.0

        # (c) Persistent CUDA OOM with RGBA: 1 reclaim, safe CPU fallback with aligned alpha & 0 CPU->CUDA.
        ev, tr, calls = [], [], []
        ft = _make_cc_torch(ev, tr)
        pipe = _make_pipe_and_peers(
            ev,
            fail_cf=[
                torch.cuda.OutOfMemoryError("CUDA out of memory 1"),
                torch.cuda.OutOfMemoryError("CUDA out of memory 2"),
            ],
            cf_calls=calls,
        )
        monkeypatch.setitem(sys.modules, "torch", ft)
        out_fb = pipe(
            _CCDevTensor(raw_rgba, cuda0, tr),
            upscale_factor=2,
            tile_size=16,
            tile_overlap=0,
            color_correction=cc_mode,
        )
        assert out_fb.device == cpu and out_fb.shape == (1, 16, 16, 4)
        assert calls == [f"cuda:cuda:{cc_mode}", f"cuda:cuda:{cc_mode}", f"cpu:cpu:{cc_mode}"]
        assert [e for e in ev if not e.startswith("dev_ctx:")] == [
            f"unload:vae:{capi_mod.QF_UINT64_MAX}",
            f"unload:xfm:{capi_mod.QF_UINT64_MAX}",
            "empty_cache",
        ]
        assert float((out_fb._data[..., :3] - expected_rgb).abs().max().item()) == 0.0
        _assert_no_c2c(tr, f"cc_persistent_oom_{cc_mode}")

    # (d) ref_rgb interpolate transient OOM -> recovers on CUDA; persistent OOM -> builds ref on CPU & falls back.
    ev, tr, calls = [], [], []
    ft = _make_cc_torch(ev, tr, fail_interp=[torch.cuda.OutOfMemoryError("interp oom")])
    pipe = _make_pipe_and_peers(ev, cf_calls=calls)
    out_ir = pipe._apply_color_fix_with_oom_recovery(
        _CCDevTensor(ref_sr_raw, cuda0, tr),
        _CCDevTensor(raw_rgb, cuda0, tr),
        eff_cc="wavelet",
        out_h=16,
        out_w=16,
        torch_mod=ft,
    )
    assert out_ir.device == cuda0 and ev.count("empty_cache") == 1 and calls == ["cuda:cuda:wavelet"]

    ev, tr, calls = [], [], []
    ft = _make_cc_torch(
        ev,
        tr,
        fail_interp=[
            torch.cuda.OutOfMemoryError("interp oom 1"),
            torch.cuda.OutOfMemoryError("interp oom 2"),
        ],
    )
    pipe = _make_pipe_and_peers(ev, cf_calls=calls)
    out_ifb = pipe._apply_color_fix_with_oom_recovery(
        _CCDevTensor(ref_sr_raw, cuda0, tr),
        _CCDevTensor(raw_rgb, cuda0, tr),
        eff_cc="wavelet",
        out_h=16,
        out_w=16,
        torch_mod=ft,
    )
    assert out_ifb.device == cpu and ev.count("empty_cache") == 1 and calls == ["cpu:cpu:wavelet"]
    _assert_no_c2c(tr, "cc_interp_persistent_oom")

    # (e) Transient OOM in ref_rgb build followed by OOM in apply_color_fix: at most 1 reclaim total -> CPU fallback.
    ev, tr, calls = [], [], []
    ft = _make_cc_torch(ev, tr, fail_interp=[torch.cuda.OutOfMemoryError("interp oom")])
    pipe = _make_pipe_and_peers(
        ev,
        fail_cf=[torch.cuda.OutOfMemoryError("cf oom")],
        cf_calls=calls,
    )
    out_combo = pipe._apply_color_fix_with_oom_recovery(
        _CCDevTensor(ref_sr_raw, cuda0, tr),
        _CCDevTensor(raw_rgb, cuda0, tr),
        eff_cc="wavelet",
        out_h=16,
        out_w=16,
        torch_mod=ft,
    )
    assert out_combo.device == cpu
    assert [e for e in ev if not e.startswith("dev_ctx:")] == [
        f"unload:vae:{capi_mod.QF_UINT64_MAX}",
        f"unload:xfm:{capi_mod.QF_UINT64_MAX}",
        "empty_cache",
    ]
    assert calls == ["cuda:cuda:wavelet", "cpu:cpu:wavelet"]
    _assert_no_c2c(tr, "cc_combo_single_reclaim")

    # (f) Non-OOM exceptions re-raise verbatim on attempt 1 (0 offloads) and attempt 2 (1 offload, no CPU fallback).
    non_oom_errs = [RuntimeError("shape mismatch")]
    if accel_cls is not RuntimeError:
        non_oom_errs.append(accel_cls("CUDA error: illegal memory access"))
    for non_oom in non_oom_errs:
        ev, tr = [], []
        ft = _make_cc_torch(ev, tr)
        pipe = _make_pipe_and_peers(ev, fail_cf=[non_oom])
        with pytest.raises(type(non_oom)) as exc_info:
            pipe._apply_color_fix_with_oom_recovery(
                _CCDevTensor(ref_sr_raw, cuda0, tr),
                _CCDevTensor(raw_rgb, cuda0, tr),
                eff_cc="wavelet",
                out_h=16,
                out_w=16,
                torch_mod=ft,
            )
        assert exc_info.value is non_oom and ev == []

        ev, tr = [], []
        ft = _make_cc_torch(ev, tr, fail_interp=[non_oom])
        pipe = _make_pipe_and_peers(ev)
        with pytest.raises(type(non_oom)) as exc_info2:
            pipe._apply_color_fix_with_oom_recovery(
                _CCDevTensor(ref_sr_raw, cuda0, tr),
                _CCDevTensor(raw_rgb, cuda0, tr),
                eff_cc="wavelet",
                out_h=16,
                out_w=16,
                torch_mod=ft,
            )
        assert exc_info2.value is non_oom and ev == []

        ev, tr, calls = [], [], []
        ft = _make_cc_torch(ev, tr)
        pipe = _make_pipe_and_peers(
            ev, fail_cf=[torch.cuda.OutOfMemoryError("first oom"), non_oom], cf_calls=calls
        )
        with pytest.raises(type(non_oom)) as exc_info3:
            pipe._apply_color_fix_with_oom_recovery(
                _CCDevTensor(ref_sr_raw, cuda0, tr),
                _CCDevTensor(raw_rgb, cuda0, tr),
                eff_cc="wavelet",
                out_h=16,
                out_w=16,
                torch_mod=ft,
            )
        assert exc_info3.value is non_oom and ev.count("empty_cache") == 1
        assert calls == ["cuda:cuda:wavelet", "cuda:cuda:wavelet"]

    # (g) Mixed sr=cpu + rgb=cuda aligns ref_src to CPU first -> 0 reclaims, stays on CPU.
    ev, tr, calls = [], [], []
    ft = _make_cc_torch(ev, tr)
    pipe = _make_pipe_and_peers(ev, cf_calls=calls)
    out_mix = pipe._apply_color_fix_with_oom_recovery(
        _CCDevTensor(ref_sr_raw, cpu, tr),
        _CCDevTensor(raw_rgb, cuda0, tr),
        eff_cc="wavelet",
        out_h=16,
        out_w=16,
        torch_mod=ft,
    )
    assert out_mix.device == cpu and ev == [] and calls == ["cpu:cpu:wavelet"]
    _assert_no_c2c(tr, "cc_mixed_sr_cpu_rgb_cuda")


def test_imagesr_color_fix_native_oom_status3_real_dispatch_and_cpu_torch_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real dispatch (no mock on apply_color_fix): native QF_ERR_OOM=3 recovery, <=2 native calls on persistent OOM, status 1 fail-closed."""
    img4b = _make_imagesr_4b_ckpt(tmp_path / "img4b_cf_oom.safetensors")
    fvae = _make_flux1_vae_ckpt(tmp_path / "fvae_cf_oom.safetensors")
    xfm = m_ksr.QuantFuncKandinskyImageSRTransformer(dit_path=img4b, vae_path=fvae, _auto_load_lib=False)

    # Status code specificity: only status 3 / qf_err_oom / OutOfMemoryError matches
    assert m_ksr._is_cuda_oom_error(RuntimeError("qf_vsr_color_fix failed on frame 0 (status 3)")) is True
    assert m_ksr._is_cuda_oom_error(RuntimeError("QF_ERR_OOM while allocating temp")) is True
    assert m_ksr._is_cuda_oom_error(RuntimeError("qf_vsr_color_fix failed on frame 0 (status 1)")) is False
    assert m_ksr._is_cuda_oom_error(RuntimeError("qf_vsr_color_fix failed on frame 0 (status 30)")) is False
    assert m_ksr._is_cuda_oom_error(RuntimeError("qf_vsr_color_fix failed on frame 0 (status 31)")) is False

    import ctypes as _ctypes

    class _FakeColorFixLib:
        def __init__(self, statuses: list[int]) -> None:
            self._statuses = list(statuses)
            self.calls = 0

        def qf_version(self) -> bytes:
            return b"0.0.31"

        def qf_last_error(self) -> bytes:
            return b""

        def qf_default_vsr_color_fix_params(self) -> Any:
            return m_vsr.QFVsrColorFixParams()

        def qf_vsr_color_fix(self, p_ptr: Any) -> int:
            self.calls += 1
            st = self._statuses.pop(0) if self._statuses else 0
            if st == 0:
                p = _ctypes.cast(p_ptr, _ctypes.POINTER(m_vsr.QFVsrColorFixParams)).contents
                _ctypes.memmove(p.dst_frames, p.src_frames, int(p.src_frames_bytes))
            return st

    monkeypatch.setattr(m_vsr, "has_vsr_capi", lambda lib: isinstance(lib, _FakeColorFixLib))
    monkeypatch.setattr(m_ksr, "_empty_cuda_cache_best_effort", lambda *_a, **_kw: None)

    cpu_dev = torch.device("cpu")
    cuda_dev = torch.device("cuda", 0)
    raw_sr = torch.full((1, 128, 128, 3), 0.7, dtype=torch.float32)
    raw_rgb = torch.full((1, 64, 64, 3), 0.3, dtype=torch.float32)

    class _TaggedTensor:
        def __init__(self, data: torch.Tensor, dev: torch.device) -> None:
            self._data = data
            self.device = dev
            self.dtype = data.dtype
            self.shape = data.shape
            self.ndim = data.ndim

        def to(self, *args: Any, **kwargs: Any) -> _TaggedTensor:
            target = args[0] if args and isinstance(args[0], torch.device) else kwargs.get("device", self.device)
            return _TaggedTensor(self._data, target if isinstance(target, torch.device) else torch.device(target))

        def float(self) -> _TaggedTensor:
            return _TaggedTensor(self._data.float(), self.device)

        def permute(self, *dims: int) -> _TaggedTensor:
            return _TaggedTensor(self._data.permute(*dims), self.device)

        def contiguous(self) -> _TaggedTensor:
            return _TaggedTensor(self._data.contiguous(), self.device)

        def clamp(self, lo: float, hi: float) -> _TaggedTensor:
            return _TaggedTensor(self._data.clamp(lo, hi), self.device)

    class _RealDispatchTorchProxy:
        Tensor = torch.Tensor
        float32 = torch.float32
        float16 = torch.float16
        bfloat16 = torch.bfloat16
        device = torch.device
        cuda = torch.cuda
        AcceleratorError = getattr(torch, "AcceleratorError", None)

        class nn:  # noqa: N801
            class functional:  # noqa: N801
                @staticmethod
                def interpolate(x: Any, **kw: Any) -> Any:
                    if isinstance(x, _TaggedTensor):
                        return _TaggedTensor(F.interpolate(x._data, **kw), x.device)
                    return F.interpolate(x, **kw)

        @staticmethod
        def empty_like(t: torch.Tensor) -> torch.Tensor:
            return torch.empty_like(t)

    # Real runtime wrapper converts tagged CPU/CUDA tensor cleanly into real torch.Tensor for apply_vsr_color_fix_streaming
    class _RealDispatchRuntime:
        def __init__(self, inner: Any) -> None:
            self.lib = inner.lib
            self.seen_use_native: list[bool] = []
            self._inner = inner

        def apply_color_fix(self, sr_t: Any, ref_t: Any, **kw: Any) -> Any:
            self.seen_use_native.append(bool(kw.get("use_native", True)))
            sr_raw = sr_t._data if isinstance(sr_t, _TaggedTensor) else sr_t
            ref_raw = ref_t._data if isinstance(ref_t, _TaggedTensor) else ref_t
            dev = sr_t.device if isinstance(sr_t, _TaggedTensor) else sr_raw.device
            res = self._inner.apply_color_fix(
                sr_raw,
                ref_raw,
                mode=kw["mode"],
                luminance_weight=kw["luminance_weight"],
                fidelity_blend=kw["fidelity_blend"],
                wavelet_levels=kw["wavelet_levels"],
                strict_dilations=kw["strict_dilations"],
                native_wavelet_min_side=kw["native_wavelet_min_side"],
                use_native=kw.get("use_native", True),
                torch_mod=torch,
            )
            return _TaggedTensor(res, dev)

    torch_proxy = _RealDispatchTorchProxy()

    def _run_case(statuses: list[int]) -> tuple[Any, _FakeColorFixLib, _RealDispatchRuntime, list[str]]:
        reclaim_ev: list[str] = []
        lib = _FakeColorFixLib(statuses)
        xfm._lib = lib
        xfm._vae_ctx = SimpleNamespace(device_id=0, vae=_ctypes.c_void_p(0x1234), unload_vram=lambda req: reclaim_ev.append(f"vae:{req}") or 1)
        xfm._xfm_ctx = SimpleNamespace(device_id=0, xfm=None, current_session=None, unload_vram=lambda req: reclaim_ev.append(f"xfm:{req}") or 1)
        pipe = p_ksr.QuantFuncKandinskyImageSRPipeline(xfm, lib=lib, _auto_load_lib=False)
        rt = _RealDispatchRuntime(pipe._runtime)
        pipe._runtime = rt  # type: ignore[assignment]
        out = pipe._apply_color_fix_with_oom_recovery(
            _TaggedTensor(raw_sr, cuda_dev),
            _TaggedTensor(raw_rgb, cuda_dev),
            eff_cc="wavelet",
            out_h=128,
            out_w=128,
            torch_mod=torch_proxy,
        )
        return out, lib, rt, reclaim_ev

    # (i) Transient status 3 with empty detail -> 1 reclaim, 2 native calls, succeeds on CUDA
    out_rec, lib_rec, rt_rec, ev_rec = _run_case([capi_mod.QF_ERR_OOM, 0])
    assert out_rec.device == cuda_dev and tuple(out_rec.shape) == (1, 128, 128, 3)
    assert lib_rec.calls == 2
    assert rt_rec.seen_use_native == [True, True]
    assert len(ev_rec) == 2

    # (ii) Persistent status 3 -> native called EXACTLY 2 times, 3rd call uses pure Torch CPU (use_native=False)
    out_fb, lib_fb, rt_fb, ev_fb = _run_case([capi_mod.QF_ERR_OOM, capi_mod.QF_ERR_OOM, 0])
    assert out_fb.device == cpu_dev and tuple(out_fb.shape) == (1, 128, 128, 3)
    assert bool(torch.isfinite(out_fb._data).all().item())
    assert lib_fb.calls == 2
    assert rt_fb.seen_use_native == [True, True, False]
    assert len(ev_fb) == 2

    # (iii) Status 1 (non-OOM) -> 0 reclaims, 1 native call, raises immediately
    lib_err = _FakeColorFixLib([1])
    xfm._lib = lib_err
    ev_err: list[str] = []
    xfm._vae_ctx = SimpleNamespace(device_id=0, vae=_ctypes.c_void_p(0x1234), unload_vram=lambda req: ev_err.append(f"vae:{req}") or 1)
    xfm._xfm_ctx = SimpleNamespace(device_id=0, xfm=None, current_session=None, unload_vram=lambda req: ev_err.append(f"xfm:{req}") or 1)
    pipe_err = p_ksr.QuantFuncKandinskyImageSRPipeline(xfm, lib=lib_err, _auto_load_lib=False)
    pipe_err._runtime = _RealDispatchRuntime(pipe_err._runtime)  # type: ignore[assignment]
    with pytest.raises(RuntimeError, match="status 1"):
        pipe_err._apply_color_fix_with_oom_recovery(
            _TaggedTensor(raw_sr, cuda_dev),
            _TaggedTensor(raw_rgb, cuda_dev),
            eff_cc="wavelet",
            out_h=128,
            out_w=128,
            torch_mod=torch_proxy,
        )
    assert lib_err.calls == 1 and ev_err == []

    # Direct transformer.apply_color_fix(..., use_native=False) bypasses native library
    lib_skip = _FakeColorFixLib([1])
    xfm._lib = lib_skip
    out_skip = xfm.apply_color_fix(
        raw_sr,
        torch.full((1, 128, 128, 3), 0.3, dtype=torch.float32),
        mode="wavelet",
        luminance_weight=0.8,
        fidelity_blend=1.0,
        wavelet_levels=5,
        use_native=False,
        torch_mod=torch,
    )
    assert lib_skip.calls == 0 and tuple(out_skip.shape) == (1, 128, 128, 3)


def test_pyav_read_video_with_audio_preserves_relative_pts_offsets() -> None:
    """PyAV reader aligns delayed, early, fully-trimmed, aligned, huge-PTS, and stream.start_time audio."""
    import av as _av_mod
    import numpy as _np_mod

    class _PtsVideoFrame:
        def __init__(self, pts: int | None, time_base: Fraction | None) -> None:
            self.pts = pts
            self.time_base = time_base
            self._arr = _np_mod.full((4, 4, 3), 128, dtype=_np_mod.uint8)

        def to_ndarray(self, format: str = "rgb24") -> Any:
            return self._arr

    class _PtsAudioFrame:
        def __init__(self, arr: Any, pts: int | None, time_base: Fraction | None) -> None:
            self._arr = arr
            self.pts = pts
            self.time_base = time_base
            self.format = SimpleNamespace(is_packed=False)
            self.layout = SimpleNamespace(nb_channels=1)

        def to_ndarray(self) -> Any:
            return self._arr

    class _Pkt:
        def __init__(self, stype: str, frames: list[Any]) -> None:
            self.stream = SimpleNamespace(type=stype)
            self._frames = frames

        def decode(self) -> list[Any]:
            return self._frames

    def _run(v_st: Any, a_st: Any, pkts: list[Any]) -> Any:
        class _Ctr:
            streams = [v_st, a_st]

            def demux(self, _s: Any) -> Any:
                return iter(pkts)

            def __enter__(self) -> Any:
                return self

            def __exit__(self, *_a: Any) -> None:
                pass

        orig_open = _av_mod.open
        try:
            _av_mod.open = lambda _p: _Ctr()
            return p_vsr._read_video_with_audio("pts_test.mp4", torch)
        finally:
            _av_mod.open = orig_open

    tb = Fraction(1, 48000)
    v_st = SimpleNamespace(type="video", average_rate=Fraction(24, 1), guessed_rate=Fraction(24, 1), time_base=tb, start_time=None)
    a_st = SimpleNamespace(type="audio", sample_rate=48000, time_base=tb, start_time=None)
    tone_1s = _np_mod.full((1, 48000), 0.5, dtype=_np_mod.float32)

    # 1. Delayed audio (+1.0s): prepends 48,000 zeros; signal starts at sample 48,000
    _, _, a_del, sr_del = _run(
        v_st, a_st, [_Pkt("video", [_PtsVideoFrame(0, tb)] * 24), _Pkt("audio", [_PtsAudioFrame(tone_1s, 48000, tb)])]
    )
    assert sr_del == 48000 and a_del is not None and tuple(a_del.shape) == (1, 96000)
    assert float(a_del[0, :48000].abs().max().item()) == 0.0
    assert float(a_del[0, 48000].item()) == pytest.approx(0.5)

    # 2. Early audio (-1.0s): trims first 48,000 samples
    ramp = _np_mod.linspace(0.0, 1.0, 96000, dtype=_np_mod.float32).reshape(1, 96000)
    _, _, a_early, _ = _run(
        v_st, a_st, [_Pkt("video", [_PtsVideoFrame(48000, tb)] * 24), _Pkt("audio", [_PtsAudioFrame(ramp, 0, tb)])]
    )
    assert a_early is not None and tuple(a_early.shape) == (1, 48000)
    assert float(a_early[0, 0].item()) == pytest.approx(float(ramp[0, 48000]), abs=1e-6)

    # 3. Aligned audio with non-zero base PTS: unchanged
    _, _, a_eq, _ = _run(
        v_st, a_st, [_Pkt("video", [_PtsVideoFrame(480000, tb)] * 24), _Pkt("audio", [_PtsAudioFrame(tone_1s, 480000, tb)])]
    )
    assert a_eq is not None and tuple(a_eq.shape) == (1, 48000)
    assert float(a_eq[0, 0].item()) == pytest.approx(0.5)

    # 4. Early audio ending completely before video -> None
    _, _, a_gone, _ = _run(
        v_st, a_st, [_Pkt("video", [_PtsVideoFrame(144000, tb)] * 24), _Pkt("audio", [_PtsAudioFrame(tone_1s, 0, tb)])]
    )
    assert a_gone is None

    # 5. Huge malformed PTS delay -> capped at video_dur_samples + sr (96,000 zeros for 1s video @ 48kHz)
    _, _, a_cap, _ = _run(
        v_st, a_st, [_Pkt("video", [_PtsVideoFrame(0, tb)] * 24), _Pkt("audio", [_PtsAudioFrame(tone_1s, 10**12, tb)])]
    )
    assert a_cap is not None and tuple(a_cap.shape) == (1, 96000 + 48000)
    assert float(a_cap[0, :96000].abs().max().item()) == 0.0

    # 6. Fallback to stream.start_time when frame.pts is None
    v_st_fb = SimpleNamespace(type="video", average_rate=Fraction(24, 1), guessed_rate=Fraction(24, 1), time_base=tb, start_time=0)
    a_st_fb = SimpleNamespace(type="audio", sample_rate=48000, time_base=tb, start_time=24000)
    _, _, a_stfb, _ = _run(
        v_st_fb, a_st_fb, [_Pkt("video", [_PtsVideoFrame(None, None)] * 24), _Pkt("audio", [_PtsAudioFrame(tone_1s, None, None)])]
    )
    assert a_stfb is not None and tuple(a_stfb.shape) == (1, 24000 + 48000)
    assert float(a_stfb[0, :24000].abs().max().item()) == 0.0
    assert float(a_stfb[0, 24000].item()) == pytest.approx(0.5)


def test_imagesr_cpu_color_fix_native_oom_status3_fallback_and_non_oom(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CPU (and CPU output + CUDA ref) color_fix falls back to pure Torch on native status 3, raises on status 1."""
    import ctypes as _ctypes

    img4b = _make_imagesr_4b_ckpt(tmp_path / "img4b_cpu_cf.safetensors")
    fvae = _make_flux1_vae_ckpt(tmp_path / "fvae_cpu_cf.safetensors")
    xfm = m_ksr.QuantFuncKandinskyImageSRTransformer(dit_path=img4b, vae_path=fvae, _auto_load_lib=False)

    class _FakeColorFixLib:
        def __init__(self, statuses: list[int]) -> None:
            self._statuses = list(statuses)
            self.calls = 0

        def qf_version(self) -> bytes:
            return b"0.0.31"

        def qf_last_error(self) -> bytes:
            return b""

        def qf_default_vsr_color_fix_params(self) -> Any:
            return m_vsr.QFVsrColorFixParams()

        def qf_vsr_color_fix(self, p_ptr: Any) -> int:
            self.calls += 1
            st = self._statuses.pop(0) if self._statuses else 0
            if st == 0:
                p = _ctypes.cast(p_ptr, _ctypes.POINTER(m_vsr.QFVsrColorFixParams)).contents
                _ctypes.memmove(p.dst_frames, p.src_frames, int(p.src_frames_bytes))
            return st

    monkeypatch.setattr(m_vsr, "has_vsr_capi", lambda lib: isinstance(lib, _FakeColorFixLib))
    monkeypatch.setattr(m_ksr, "_empty_cuda_cache_best_effort", lambda *_a, **_kw: None)

    cpu_dev = torch.device("cpu")
    cuda_dev = torch.device("cuda", 0)
    interp_devices: list[torch.device] = []

    class _TaggedTensor:
        def __init__(self, data: torch.Tensor, dev: torch.device) -> None:
            self._data = data
            self.device = dev
            self.dtype = data.dtype
            self.shape = data.shape
            self.ndim = data.ndim

        def to(self, *args: Any, **kwargs: Any) -> _TaggedTensor:
            target = args[0] if args and isinstance(args[0], torch.device) else kwargs.get("device", self.device)
            return _TaggedTensor(self._data, target if isinstance(target, torch.device) else torch.device(target))

        def float(self) -> _TaggedTensor:
            return _TaggedTensor(self._data.float(), self.device)

        def permute(self, *dims: int) -> _TaggedTensor:
            return _TaggedTensor(self._data.permute(*dims), self.device)

        def contiguous(self) -> _TaggedTensor:
            return _TaggedTensor(self._data.contiguous(), self.device)

        def clamp(self, lo: float, hi: float) -> _TaggedTensor:
            return _TaggedTensor(self._data.clamp(lo, hi), self.device)

    class _TorchProxy:
        Tensor = torch.Tensor
        float32 = torch.float32
        float16 = torch.float16
        bfloat16 = torch.bfloat16
        device = torch.device
        cuda = torch.cuda
        AcceleratorError = getattr(torch, "AcceleratorError", None)

        class nn:  # noqa: N801
            class functional:  # noqa: N801
                @staticmethod
                def interpolate(x: Any, **kw: Any) -> Any:
                    if isinstance(x, _TaggedTensor):
                        interp_devices.append(x.device)
                        return _TaggedTensor(F.interpolate(x._data, **kw), x.device)
                    return F.interpolate(x, **kw)

    class _RealDispatchRuntime:
        def __init__(self, inner: Any) -> None:
            self.lib = inner.lib
            self.seen_use_native: list[bool] = []
            self._inner = inner

        def apply_color_fix(self, sr_t: Any, ref_t: Any, **kw: Any) -> Any:
            self.seen_use_native.append(bool(kw.get("use_native", True)))
            sr_raw = sr_t._data if isinstance(sr_t, _TaggedTensor) else sr_t
            ref_raw = ref_t._data if isinstance(ref_t, _TaggedTensor) else ref_t
            dev = sr_t.device if isinstance(sr_t, _TaggedTensor) else sr_raw.device
            res = self._inner.apply_color_fix(
                sr_raw,
                ref_raw,
                mode=kw["mode"],
                luminance_weight=kw["luminance_weight"],
                fidelity_blend=kw["fidelity_blend"],
                wavelet_levels=kw["wavelet_levels"],
                strict_dilations=kw["strict_dilations"],
                native_wavelet_min_side=kw["native_wavelet_min_side"],
                use_native=kw.get("use_native", True),
                torch_mod=torch,
            )
            return _TaggedTensor(res, dev)

    raw_sr = torch.full((1, 128, 128, 3), 0.7, dtype=torch.float32)
    raw_rgb = torch.full((1, 64, 64, 3), 0.3, dtype=torch.float32)

    # (i) CPU 128x128 + CPU ref, native status 3 with empty detail -> falls back to pure Torch CPU
    lib_oom = _FakeColorFixLib([capi_mod.QF_ERR_OOM])
    xfm._lib = lib_oom
    pipe_oom = p_ksr.QuantFuncKandinskyImageSRPipeline(xfm, lib=lib_oom, _auto_load_lib=False)
    rt_oom = _RealDispatchRuntime(pipe_oom._runtime)
    pipe_oom._runtime = rt_oom  # type: ignore[assignment]
    out_cpu = pipe_oom._apply_color_fix_with_oom_recovery(
        raw_sr,
        raw_rgb,
        eff_cc="wavelet",
        out_h=128,
        out_w=128,
        torch_mod=torch,
    )
    assert out_cpu.device == cpu_dev and tuple(out_cpu.shape) == (1, 128, 128, 3)
    assert bool(torch.isfinite(out_cpu._data).all().item())
    assert lib_oom.calls == 1
    assert rt_oom.seen_use_native == [True, False]

    # (ii) CPU output + simulated CUDA ref, native status 3 -> ref aligned to CPU + pure Torch CPU fallback
    lib_mix = _FakeColorFixLib([capi_mod.QF_ERR_OOM])
    xfm._lib = lib_mix
    pipe_mix = p_ksr.QuantFuncKandinskyImageSRPipeline(xfm, lib=lib_mix, _auto_load_lib=False)
    rt_mix = _RealDispatchRuntime(pipe_mix._runtime)
    pipe_mix._runtime = rt_mix  # type: ignore[assignment]
    interp_devices.clear()
    out_mix = pipe_mix._apply_color_fix_with_oom_recovery(
        _TaggedTensor(raw_sr, cpu_dev),
        _TaggedTensor(raw_rgb, cuda_dev),
        eff_cc="wavelet",
        out_h=128,
        out_w=128,
        torch_mod=_TorchProxy(),
    )
    assert interp_devices == [cpu_dev]
    assert out_mix.device == cpu_dev and tuple(out_mix.shape) == (1, 128, 128, 3)
    assert bool(torch.isfinite(out_mix._data).all().item())
    assert lib_mix.calls == 1
    assert rt_mix.seen_use_native == [True, False]

    # (iii) CPU 128x128 + native status 1 (non-OOM) -> raises immediately with zero fallback
    lib_err = _FakeColorFixLib([1])
    xfm._lib = lib_err
    pipe_err = p_ksr.QuantFuncKandinskyImageSRPipeline(xfm, lib=lib_err, _auto_load_lib=False)
    rt_err = _RealDispatchRuntime(pipe_err._runtime)
    pipe_err._runtime = rt_err  # type: ignore[assignment]
    with pytest.raises(RuntimeError, match="status 1"):
        pipe_err._apply_color_fix_with_oom_recovery(
            raw_sr,
            raw_rgb,
            eff_cc="wavelet",
            out_h=128,
            out_w=128,
            torch_mod=torch,
        )
    assert lib_err.calls == 1
    assert rt_err.seen_use_native == [True]


def test_is_cuda_oom_error_prefers_explicit_non_oom_native_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit non-3 native status (attr or text) overrides 'out of memory' text; bool attrs are ignored."""
    import ctypes as _ctypes

    from quantfunc.native import errors as err_mod

    # Structured status attributes take precedence over OOM text
    for attr in ("status_code", "status", "qf_status"):
        exc_non_oom = RuntimeError("CUDA out of memory")
        setattr(exc_non_oom, attr, 1)
        assert m_ksr._is_cuda_oom_error(exc_non_oom) is False

        exc_oom = RuntimeError("native error")
        setattr(exc_oom, attr, capi_mod.QF_ERR_OOM)
        assert m_ksr._is_cuda_oom_error(exc_oom) is True

        # Booleans must NOT be treated as integer status codes (True != 1, False != 0)
        for bval in (True, False):
            exc_bool = RuntimeError("CUDA out of memory")
            setattr(exc_bool, attr, bval)
            assert m_ksr._is_cuda_oom_error(exc_bool) is True

    assert m_ksr._is_cuda_oom_error(err_mod.InvalidArgError("CUDA out of memory")) is False
    assert m_ksr._is_cuda_oom_error(err_mod.OutOfMemoryError("oom")) is True

    # Native status text (status 1) and (status=1) override 'out of memory' text
    assert m_ksr._is_cuda_oom_error(RuntimeError("qf_vsr_color_fix failed on frame 0 (status 1): CUDA out of memory")) is False
    assert m_ksr._is_cuda_oom_error(RuntimeError("qf_vsr_color_fix failed (status=1): CUDA out of memory")) is False
    assert m_ksr._is_cuda_oom_error(RuntimeError("qf_vsr_color_fix failed (status=3)")) is True

    class _FakeAccelError(Exception):
        pass

    fake_torch_accel = SimpleNamespace(cuda=SimpleNamespace(OutOfMemoryError=None), AcceleratorError=_FakeAccelError)
    assert m_ksr._is_cuda_oom_error(_FakeAccelError("qf_vsr_color_fix (status 1): CUDA out of memory"), fake_torch_accel) is False
    assert m_ksr._is_cuda_oom_error(_FakeAccelError("qf_vsr_color_fix (status=1): out of memory"), fake_torch_accel) is False
    assert m_ksr._is_cuda_oom_error(_FakeAccelError("CUDA out of memory"), fake_torch_accel) is True

    # Flash 2B CPU color-fix path: native status 1 + diagnostic text "CUDA out of memory" -> raises immediately, 0 CPU fallback
    flash_ckpt = _make_imagesr_flash_ckpt(tmp_path / "flash2b_status1_oom_text.safetensors")
    fvae_ckpt = _make_flux1_vae_ckpt(tmp_path / "fvae_flash2b_status1.safetensors")
    xfm_fl = m_ksr.QuantFuncKandinskyImageSRTransformer(
        dit_path=flash_ckpt,
        vae_path=fvae_ckpt,
        variant="flash_2b",
        _auto_load_lib=False,
    )

    class _FakeStatus1OomTextLib:
        def __init__(self) -> None:
            self.calls = 0

        def qf_version(self) -> bytes:
            return b"0.0.31"

        def qf_last_error(self) -> bytes:
            return b"CUDA out of memory"

        def qf_default_vsr_color_fix_params(self) -> Any:
            return m_vsr.QFVsrColorFixParams()

        def qf_vsr_color_fix(self, _p_ptr: Any) -> int:
            self.calls += 1
            return 1

    monkeypatch.setattr(m_vsr, "has_vsr_capi", lambda lib: isinstance(lib, _FakeStatus1OomTextLib))
    lib_fl = _FakeStatus1OomTextLib()
    xfm_fl._lib = lib_fl
    xfm_fl._vae_ctx = SimpleNamespace(device_id=0, vae=_ctypes.c_void_p(0x5678))
    pipe_fl = p_ksr.QuantFuncKandinskyImageSRPipeline(xfm_fl, lib=lib_fl, _auto_load_lib=False)

    seen_use_native: list[bool] = []
    inner_rt = pipe_fl._runtime

    class _SpyRuntime:
        lib = inner_rt.lib

        def apply_color_fix(self, sr_t: Any, ref_t: Any, **kw: Any) -> Any:
            seen_use_native.append(bool(kw.get("use_native", True)))
            return inner_rt.apply_color_fix(sr_t, ref_t, **kw)

    pipe_fl._runtime = _SpyRuntime()  # type: ignore[assignment]
    raw_sr = torch.full((1, 128, 128, 3), 0.7, dtype=torch.float32)
    raw_rgb = torch.full((1, 64, 64, 3), 0.3, dtype=torch.float32)
    with pytest.raises(RuntimeError, match=r"status 1.*CUDA out of memory"):
        pipe_fl._apply_color_fix_with_oom_recovery(
            raw_sr,
            raw_rgb,
            eff_cc="wavelet",
            out_h=128,
            out_w=128,
            torch_mod=torch,
        )
    assert lib_fl.calls == 1
    assert seen_use_native == [True]


def test_pyav_read_video_with_audio_first_frame_pts_and_float_overflow() -> None:
    """Missing frame-0 PTS never borrows frame-1 PTS, and extreme PTS never triggers OverflowError."""
    import av as _av_mod
    import numpy as _np_mod

    class _PtsVideoFrame:
        def __init__(self, pts: int | None, time_base: Fraction | None) -> None:
            self.pts = pts
            self.time_base = time_base
            self._arr = _np_mod.full((4, 4, 3), 128, dtype=_np_mod.uint8)

        def to_ndarray(self, format: str = "rgb24") -> Any:
            return self._arr

    class _PtsAudioFrame:
        def __init__(self, arr: Any, pts: int | None, time_base: Fraction | None) -> None:
            self._arr = arr
            self.pts = pts
            self.time_base = time_base
            self.format = SimpleNamespace(is_packed=False)
            self.layout = SimpleNamespace(nb_channels=1)

        def to_ndarray(self) -> Any:
            return self._arr

    class _Pkt:
        def __init__(self, stype: str, frames: list[Any]) -> None:
            self.stream = SimpleNamespace(type=stype)
            self._frames = frames

        def decode(self) -> list[Any]:
            return self._frames

    def _run(v_st: Any, a_st: Any, pkts: list[Any]) -> Any:
        class _Ctr:
            streams = [v_st, a_st]

            def demux(self, _s: Any) -> Any:
                return iter(pkts)

            def __enter__(self) -> Any:
                return self

            def __exit__(self, *_a: Any) -> None:
                pass

        orig_open = _av_mod.open
        try:
            _av_mod.open = lambda _p: _Ctr()
            return p_vsr._read_video_with_audio("pts_edge.mp4", torch)
        finally:
            _av_mod.open = orig_open

    tb = Fraction(1, 48000)
    tone_1s = _np_mod.full((1, 48000), 0.5, dtype=_np_mod.float32)

    # (i) Only video frame 0 misses PTS (frame 1 has PTS=48000) -> zero mis-trim
    for v_start_time in (None, 0):
        v_st = SimpleNamespace(
            type="video",
            average_rate=Fraction(24, 1),
            guessed_rate=Fraction(24, 1),
            time_base=tb,
            start_time=v_start_time,
        )
        a_st = SimpleNamespace(type="audio", sample_rate=48000, time_base=tb, start_time=None)
        _, _, a_out, _ = _run(
            v_st,
            a_st,
            [
                _Pkt("video", [_PtsVideoFrame(None, tb), _PtsVideoFrame(48000, tb)] + [_PtsVideoFrame(96000, tb)] * 22),
                _Pkt("audio", [_PtsAudioFrame(tone_1s, 0, tb)]),
            ],
        )
        assert a_out is not None and tuple(a_out.shape) == (1, 48000)

    # (ii) Only audio chunk 0 misses PTS (chunk 1 has PTS=48000) -> zero mis-pad
    for a_start_time in (None, 0):
        v_st = SimpleNamespace(
            type="video",
            average_rate=Fraction(24, 1),
            guessed_rate=Fraction(24, 1),
            time_base=tb,
            start_time=None,
        )
        a_st = SimpleNamespace(type="audio", sample_rate=48000, time_base=tb, start_time=a_start_time)
        _, _, a_out, _ = _run(
            v_st,
            a_st,
            [
                _Pkt("video", [_PtsVideoFrame(0, tb)] * 24),
                _Pkt("audio", [_PtsAudioFrame(tone_1s, None, tb), _PtsAudioFrame(tone_1s, 48000, tb)]),
            ],
        )
        assert a_out is not None and tuple(a_out.shape) == (1, 96000)

    # (iii) Extreme float64 PTS deltas -> no OverflowError (capped on delay, None on early)
    tb_sec = Fraction(1, 1)
    v_st_s = SimpleNamespace(
        type="video",
        average_rate=Fraction(24, 1),
        guessed_rate=Fraction(24, 1),
        time_base=tb_sec,
        start_time=None,
    )
    a_st_s = SimpleNamespace(type="audio", sample_rate=48000, time_base=tb_sec, start_time=None)
    for v_pts, a_pts, expect_none in (
        (0, 10**307, False),
        (10**307, 0, True),
        (-10**308, 10**308, False),
        (10**308, -10**308, True),
    ):
        _, _, a_ext, _ = _run(
            v_st_s,
            a_st_s,
            [_Pkt("video", [_PtsVideoFrame(v_pts, tb_sec)] * 24), _Pkt("audio", [_PtsAudioFrame(tone_1s, a_pts, tb_sec)])],
        )
        if expect_none:
            assert a_ext is None
        else:
            assert a_ext is not None and tuple(a_ext.shape) == (1, 96000 + 48000)
            assert float(a_ext[0, :96000].abs().max().item()) == 0.0


def test_cr_r1_closures_registry_preserve_audio_kandinsky_schedule_and_color_fix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CR R1 #4/#5/#6b: dir probe skips unrelated bad st, preserve_audio=False skips bad audio, stable shift/te/color_fix."""
    import numpy as np

    # 1. Item #4: non-strict directory probing skips unrelated 0-byte & >128 MiB corrupt .safetensors
    dir_probe = tmp_path / "dir_with_corrupt"
    dir_probe.mkdir()
    (dir_probe / "00_empty.safetensors").write_bytes(b"")
    (dir_probe / "01_implausible.safetensors").write_bytes(struct.pack("<Q", (128 << 20) + 16) + b"{}")
    _write_st(
        dir_probe / "02_valid_seedvr2.safetensors",
        {
            "vid_in.proj.weight": ("BF16", [4, 17]),
            "txt_in.weight": ("BF16", [4, 4]),
            "vid_out.proj.weight": ("BF16", [16, 4]),
        },
    )
    assert detect_model_arch(dir_probe) == "seedvr2"
    # Strict directory probing MUST still fail closed on the bad header!
    with pytest.raises(ValueError):
        detect_model_arch(dir_probe, strict_header=True)

    # Named strict_header_security=True corrupt file inside dir MUST still fail closed!
    dir_strict_named = tmp_path / "dir_strict_named"
    dir_strict_named.mkdir()
    (dir_strict_named / "00_kandinsky_imagesr_corrupt.safetensors").write_bytes(b"")
    _make_imagesr_4b_ckpt(dir_strict_named / "01_valid.safetensors")
    with pytest.raises(ValueError):
        detect_model_arch(dir_strict_named)

    # Item #5 (R2): Named non-strict preset files with 0-byte / corrupt / >128 MiB header:
    # - Single-file direct probe MUST fail closed!
    # - Non-strict directory probe skips bad named files and detects subsequent valid checkpoint; strict_header=True fails closed!
    dir_named_bad = tmp_path / "dir_named_bad_presets"
    dir_named_bad.mkdir()
    bad_named_specs = (
        ("00_moss_image_convrot.safetensors", b""),
        ("01_minimax_h3_quantfunc.safetensors", b"not-a-safetensors"),
        ("02_flux2_convrot.safetensors", struct.pack("<Q", (128 << 20) + 16) + b"{}"),
    )
    for fname, raw_b in bad_named_specs:
        fp = dir_named_bad / fname
        fp.write_bytes(raw_b)
        with pytest.raises(ValueError):
            detect_model_arch(fp)
    _write_st(
        dir_named_bad / "03_valid_seedvr2.safetensors",
        {
            "vid_in.proj.weight": ("BF16", [4, 17]),
            "txt_in.weight": ("BF16", [4, 4]),
            "vid_out.proj.weight": ("BF16", [16, 4]),
        },
    )
    assert detect_model_arch(dir_named_bad) == "seedvr2"
    with pytest.raises(ValueError):
        detect_model_arch(dir_named_bad, strict_header=True)

    # 2. Item #5: preserve_audio=False skips corrupt audio stream (sample_rate=0 / NaN audio) in both VSR & Kandinsky VSR
    class _BadAudioFrame:
        pts = 0
        time_base = Fraction(1, 32000)

        def to_ndarray(self) -> Any:
            return np.full((1, 8), np.nan, dtype=np.float32)

    class _GoodVideoFrame:
        pts = 0
        time_base = Fraction(1, 24)

        def to_ndarray(self, format: str = "rgb24") -> Any:
            assert format == "rgb24"
            return np.full((16, 16, 3), 128, dtype=np.uint8)

    class _FakePkt:
        def __init__(self, stype: str, frames: list[Any]) -> None:
            self.stream = SimpleNamespace(type=stype)
            self._frames = frames

        def decode(self) -> list[Any]:
            return self._frames

    demuxed_types: list[list[str]] = []

    class _FakeBadAudioContainer:
        def __init__(self) -> None:
            self.streams = [
                SimpleNamespace(type="video", average_rate=Fraction(24, 1), guessed_rate=Fraction(24, 1), time_base=Fraction(1, 24), start_time=0),
                SimpleNamespace(type="audio", sample_rate=0, time_base=Fraction(1, 32000), start_time=0),
            ]

        def __enter__(self) -> _FakeBadAudioContainer:
            return self

        def __exit__(self, *_a: Any) -> bool:
            return False

        def demux(self, streams: list[Any]) -> list[Any]:
            demuxed_types.append([s.type for s in streams])
            pkts = [_FakePkt("video", [_GoodVideoFrame(), _GoodVideoFrame()])]
            if any(s.type == "audio" for s in streams):
                pkts.append(_FakePkt("audio", [_BadAudioFrame()]))
            return pkts

    fake_av = SimpleNamespace(open=lambda _p: _FakeBadAudioContainer(), error=SimpleNamespace(EOFError=EOFError))
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "av", fake_av)
        # preserve_audio=True (include_audio=True) MUST reject bad sample_rate=0
        with pytest.raises(ValueError, match="sample_rate"):
            p_vsr._read_video_with_audio("bad_audio.mp4", torch)

        # preserve_audio=False via SeedVR2 (_BaseQuantFuncVsrPipeline.upscale_video) succeeds cleanly!
        written: list[dict[str, Any]] = []

        def _rec_writer(frames: Any, *, audio: Any, output_path: Any, fps: float, audio_sample_rate: int) -> Path:
            written.append({"audio": audio, "fps": fps, "sr": audio_sample_rate, "shape": tuple(frames.shape)})
            return Path(output_path)

        class _StubSeedPipe(p_vsr.QuantFuncSeedVR2Pipeline):
            def __call__(self, frames: Any, **_kw: Any) -> Any:
                return frames

        seed_pipe = _StubSeedPipe.__new__(_StubSeedPipe)
        out_seed = seed_pipe.upscale_video(
            "bad_audio.mp4", tmp_path / "seed_silent.mp4", preserve_audio=False, _video_writer=_rec_writer
        )
        assert out_seed.name == "seed_silent.mp4"
        assert written[-1]["audio"] is None and written[-1]["sr"] == 32000
        assert demuxed_types[-1] == ["video"]

        # preserve_audio=False via QuantFuncKandinskyVideoSRPipeline.upscale_video succeeds cleanly!
        class _StubKVsrPipe(p_ksr.QuantFuncKandinskyVideoSRPipeline):
            def __call__(self, frames: Any, **_kw: Any) -> Any:
                return frames

        dit_p = _make_vsr_dit_ckpt(tmp_path / "kvsr_bad_aud.safetensors")
        kvae_p = _make_kvae3d_ckpt(tmp_path / "kvae_bad_aud.safetensors")
        k_xfm = m_ksr.QuantFuncKandinskyVideoSRTransformer.from_pretrained(dit_p, vae_path=kvae_p, _auto_load_lib=False)
        k_pipe = _StubKVsrPipe(transformer=k_xfm)
        out_k = k_pipe.upscale_video(
            "bad_audio.mp4", tmp_path / "kvsr_silent.mp4", preserve_audio=False, _video_writer=_rec_writer
        )
        assert out_k.name == "kvsr_silent.mp4"
        assert written[-1]["audio"] is None and written[-1]["sr"] == 32000
        assert demuxed_types[-1] == ["video"]

    # 3. Item #6b: cancellation-free shift_timesteps (shift=1e-8, t=1.0 -> finite 1.0, NO inf!) & FP32 underflow guard
    ts = torch.tensor([1.0, 0.5, 0.0], dtype=torch.float32)
    shifted = p_ksr.shift_timesteps(ts, 1e-8)
    assert bool(torch.isfinite(shifted).all().item())
    assert float(shifted[0].item()) == pytest.approx(1.0, abs=1e-6)
    assert float(shifted[1].item()) == pytest.approx(1e-8, rel=1e-4)
    assert float(shifted[2].item()) == 0.0

    # Extreme FP32 underflow shift=1e-50 / eps=1e-50 & shift=1e-45 non-terminal underflow fail closed (zero NaN!)
    with pytest.raises(ValueError, match="float32"):
        p_ksr.shift_timesteps(torch.tensor([1.0], dtype=torch.float32), 1e-50)
    with pytest.raises(ValueError, match="underflow"):
        p_ksr.shift_timesteps(torch.tensor([1.0, 0.25, 0.0], dtype=torch.float32), 1e-45)
    with pytest.raises(ValueError, match="float32"):
        p_ksr.PiflowScheduler(shift=1e-45, eps=1e-50)
    with pytest.raises(ValueError, match="float32"):
        p_ksr.PiflowScheduler(shift=1e-45, eps=1e-6).set_timesteps(2)
    with pytest.raises(ValueError, match="float32"):
        p_ksr.DXPolicy(
            torch.zeros((1, 2, 4, 1, 1, 1)),
            torch.zeros((1, 4, 1, 1, 1)),
            torch.tensor([0.5], dtype=torch.float32),
            shift=1e-45,
            eps=1e-50,
        )
    d_under = tmp_path / "bad_shift_underflow"
    dit_under = _make_vsr_dit_ckpt(d_under / "kandinsky_vsr_teacher.safetensors", out_ch=64)
    (d_under / "scheduler_config.json").write_text('{"shift": 1e-50}', encoding="utf-8")
    with pytest.raises(ValueError, match="float32"):
        m_ksr.validate_kandinsky_vsr_checkpoint(dit_under)
    d_eps_under = tmp_path / "bad_eps_underflow"
    dit_eps = _make_vsr_dit_ckpt(d_eps_under / "kandinsky_vsr_dist.safetensors", out_ch=640)
    (d_eps_under / "scheduler_config.json").write_text('{"shift": 5.0, "eps": 1e-50}', encoding="utf-8")
    with pytest.raises(ValueError, match="float32"):
        m_ksr.validate_kandinsky_vsr_checkpoint(dit_eps)

    # Teacher Euler loop with shift=1e-8 produces finite sigmas & finite latents
    d_t = tmp_path / "teacher_small_shift"
    dit_t = _make_vsr_dit_ckpt(d_t / "kandinsky_vsr_teacher.safetensors", out_ch=64)
    (d_t / "scheduler_config.json").write_text('{"shift": 1e-8}', encoding="utf-8")
    kvae_t = _make_kvae3d_ckpt(tmp_path / "kvae_teacher_shift.safetensors")
    t_xfm = m_ksr.QuantFuncKandinskyVideoSRTransformer.from_pretrained(
        dit_t, vae_path=kvae_t, _auto_load_lib=False
    )
    seen_sigs: list[float] = []
    t_pipe = p_ksr.QuantFuncKandinskyVideoSRPipeline(
        transformer=t_xfm,
        runner={
            "dit": lambda x, sig, _i, _n: (seen_sigs.append(float(sig)), torch.zeros_like(x))[1],
        },
        _auto_load_lib=False,
    )
    out_lat = t_pipe._denoise_tile_latent(
        torch.zeros((1, 64, 1, 2, 2), dtype=torch.float32),
        base_h=32,
        base_w=32,
        num_inference_steps=4,
        tile_seed=7,
        warned_steps=[False],
        torch_mod=torch,
    )
    assert len(seen_sigs) == 3 and all(math.isfinite(s) for s in seen_sigs)
    assert seen_sigs[0] == pytest.approx(1.0, abs=1e-6)
    assert bool(torch.isfinite(out_lat).all().item())

    # dit_step rejects NaN / Inf / negative / FP32-overflow (1e39, 3.4028236e38) / FP32-underflow (1e-50), allows 0.0 & 1e-8
    seen_f32_sigmas: list[float] = []
    t_xfm._xfm_ctx = SimpleNamespace(device_id=0, step=lambda sp: seen_f32_sigmas.append(float(sp.sigma)))
    t_xfm._lib = SimpleNamespace(_qf_requires_device_ptrs=False)
    for bad_sig in (float("nan"), float("inf"), -0.1, True, 1e39, 3.4028236e38, 1e-50):
        with pytest.raises(ValueError, match="sigma"):
            t_xfm.dit_step(
                torch.zeros((1, 64, 1, 1, 1), dtype=torch.float32),
                sigma=bad_sig,  # type: ignore[arg-type]
                step_index=0,
                total_steps=1,
                torch_mod=torch,
            )
    for ok_sig in (0.0, 1e-8):
        t_xfm.dit_step(
            torch.zeros((1, 64, 1, 1, 1), dtype=torch.float32),
            sigma=ok_sig,
            step_index=0,
            total_steps=1,
            torch_mod=torch,
        )
    assert seen_f32_sigmas == [0.0, pytest.approx(1e-8, rel=1e-5)]

    # 4. Item #6b: validate_kandinsky_imagesr_checkpoint rejects mismatched time_embed_table row count
    for bad_rows in (10, 27):
        bad_te = _write_st(
            tmp_path / f"bad_te_{bad_rows}.safetensors",
            {
                "time_embed_table": ("F32", [bad_rows, 4]),
                "visual_embeddings.in_layer.weight": ("BF16", [4, 64]),
                "out_layer.out_layer.weight": ("BF16", [64, 4]),
                "visual_transformer_blocks.0.self_attention.to_query.weight": ("BF16", [4, 4]),
            },
        )
        with pytest.raises(ValueError, match="row count mismatch"):
            m_ksr.validate_kandinsky_imagesr_checkpoint(bad_te)

    # 5. Item #6b: QuantFuncKandinskyImageSRTransformer.apply_color_fix accepts & forwards native_wavelet_min_side
    img_ckpt = _make_imagesr_4b_ckpt(tmp_path / "img_cf_sig.safetensors")
    fvae_cf = _make_flux1_vae_ckpt(tmp_path / "fvae_cf_sig.safetensors")
    img_xfm = m_ksr.QuantFuncKandinskyImageSRTransformer.from_pretrained(
        img_ckpt, vae_path=fvae_cf, _auto_load_lib=False
    )
    cf_seen: dict[str, Any] = {}
    with monkeypatch.context() as mp:
        mp.setattr(
            m_vsr,
            "apply_vsr_color_fix_streaming",
            lambda src, ref, **kw: (cf_seen.update(kw), src)[1],
        )
        buf = torch.zeros((1, 16, 16, 3), dtype=torch.float32)
        res_cf = img_xfm.apply_color_fix(
            buf,
            buf,
            mode="wavelet",
            luminance_weight=0.8,
            fidelity_blend=1.0,
            wavelet_levels=5,
            strict_dilations=True,
            native_wavelet_min_side=128,
            use_native=False,
            torch_mod=torch,
        )
    assert res_cf is buf
    assert cf_seen["native_wavelet_min_side"] == 128
    assert cf_seen["strict_dilations"] is True


def test_ut20_to_ut24_vsr_shared_noise_feathering_and_mutations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """UT-20..24 & M8/M9: shared eps_full, narrow-band cosine feathering, weakref release, boundaries, mutations."""
    import ast
    import inspect
    import weakref

    # Shared helpers and deleted dead function checks (UT-24)
    assert not hasattr(p_ksr, "_hann_window_2d_nonzero")
    assert not hasattr(p_ksr, "vsr_hann_window_2d")
    assert hasattr(p_ksr, "_boundary_aware_window")
    assert "min_weight" not in inspect.signature(p_ksr._vsr_feather_window_2d).parameters
    assert p_ksr._FEATHER_MIN_WEIGHT == 1e-6

    # AST hygiene check: _run_spatial_window has no lingering eps_tile binding and deletes eps_full before accumulators
    src_win = inspect.getsource(p_ksr.QuantFuncKandinskyVideoSRPipeline._run_spatial_window)
    assert "eps_tile" not in src_win
    tree_win = ast.parse(inspect.cleandoc(src_win))
    fn_node = tree_win.body[0]
    assert isinstance(fn_node, ast.FunctionDef)
    del_line = next(
        n.lineno
        for n in ast.walk(fn_node)
        if isinstance(n, ast.Delete) and any(isinstance(t, ast.Name) and t.id == "eps_full" for t in n.targets)
    )
    acc_lines = [
        n.lineno
        for n in ast.walk(fn_node)
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id in ("acc_lat", "acc_px") for t in n.targets)
    ]
    assert acc_lines and all(del_line < ln for ln in acc_lines)

    # Setup PiFlow (n_grid > 1) & Teacher (n_grid == 1) VSR models
    kvae_ckpt = _make_kvae3d_ckpt(tmp_path / "kvae_ut20.safetensors")
    piflow_ckpt = _make_vsr_dit_ckpt(tmp_path / "vsr_pf_ut20.safetensors", out_ch=640, in_ch=129)
    teacher_ckpt = _make_vsr_dit_ckpt(tmp_path / "vsr_tc_ut20.safetensors", out_ch=64, in_ch=129)
    xfm_pf = m_ksr.QuantFuncKandinskyVideoSRTransformer(dit_path=piflow_ckpt, vae_path=kvae_ckpt, _auto_load_lib=False)
    xfm_tc = m_ksr.QuantFuncKandinskyVideoSRTransformer(dit_path=teacher_ckpt, vae_path=kvae_ckpt, _auto_load_lib=False)

    def _make_pipe(xfm: Any, *, use_lu: bool) -> p_ksr.QuantFuncKandinskyVideoSRPipeline:
        runner: dict[str, Any] = {
            "encode": lambda p: torch.full((1, 64, 1, p.shape[2] // 16, p.shape[3] // 16), 0.3),
            "dit": lambda x, _sig, _idx, _tot: torch.zeros_like(x) if xfm.n_grid == 1 else torch.zeros((1, 640, x.shape[2], x.shape[3], x.shape[4])),
            "decode": lambda z, out_frames: torch.full((1, out_frames, z.shape[3] * 16, z.shape[4] * 16, 3), 0.5),
        }
        if use_lu:
            runner["upscale_latent"] = lambda z, scale: F.interpolate(
                z.float(), scale_factor=(1, scale, scale), mode="nearest"
            )
        return p_ksr.QuantFuncKandinskyVideoSRPipeline(xfm, runner=runner, _auto_load_lib=False)

    def _assert_shared_canvas_slices(
        captured: list[torch.Tensor],
        tops: list[int],
        lefts: list[int],
        *,
        t_scale: int,
        base_h: int,
        base_w: int,
        pad_h: int,
        pad_w: int,
        seed: int,
    ) -> None:
        out_lh = (pad_h * t_scale) // 16
        out_lw = (pad_w * t_scale) // 16
        lh = base_h // 16
        lw = base_w // 16
        eps_ref = torch.randn(
            (1, 64, 1, out_lh, out_lw),
            generator=torch.Generator(device="cpu").manual_seed(int(seed) & 0x7FFFFFFF),
            dtype=torch.float32,
        )
        n_r, n_c = len(tops), len(lefts)
        assert len(captured) == n_r * n_c
        for r, top in enumerate(tops):
            for c, left in enumerate(lefts):
                idx = r * n_c + c
                r0 = (top * t_scale) // 16
                c0 = (left * t_scale) // 16
                assert torch.equal(captured[idx], eps_ref[:, :, :, r0 : r0 + lh, c0 : c0 + lw]), (
                    f"Tile ({r}, {c}) does not match independent full-canvas eps_full slice"
                )
                if c + 1 < n_c:
                    c0_next = (lefts[c + 1] * t_scale) // 16
                    ov = c0 + lw - c0_next
                    if ov > 0:
                        right = r * n_c + (c + 1)
                        assert float((captured[idx][..., :, lw - ov : lw] - captured[right][..., :, :ov]).abs().max().item()) == 0.0
                if r + 1 < n_r:
                    r0_next = (tops[r + 1] * t_scale) // 16
                    ov = r0 + lh - r0_next
                    if ov > 0:
                        below = (r + 1) * n_c + c
                        assert float((captured[idx][..., lh - ov : lh, :] - captured[below][..., :ov, :]).abs().max().item()) == 0.0

    # UT-20(a)(g): 2x2 & 3x2 overlap slices exact max_abs == 0.0 + full-canvas slice parity, randn_calls == 1, weakref released before acc alloc
    for in_hw, n_rows, n_cols in (((48, 48), 2, 2), ((64, 48), 3, 2)):
        for smode in ("latent", "pixels"):
            pipe = _make_pipe(xfm_pf, use_lu=False)
            monkeypatch.setitem(pipe.vsr_config, "base_resolutions", [[64, 64]])
            captured_noise: list[torch.Tensor] = []
            orig_dn = pipe._denoise_tile_latent

            def _spy_dn(lq: Any, _cap: list[torch.Tensor] = captured_noise, _od: Any = orig_dn, **kw: Any) -> Any:
                _cap.append(kw["noise"].detach().clone())
                return _od(lq, **kw)

            randn_holder: dict[str, Any] = {
                "calls": 0,
                "ref": None,
                "alive_during_dit": None,
                "released_before_acc": None,
            }
            orig_randn = torch.randn
            orig_zeros = torch.zeros
            acc_shape = (1, 64, 1, 2 * n_rows + 2, 2 * n_cols + 2) if smode == "latent" else (1, (n_rows + 1) * 32, (n_cols + 1) * 32, 3)

            def _spy_randn(*a: Any, _rh: dict[str, Any] = randn_holder, _or: Any = orig_randn, **kw: Any) -> torch.Tensor:
                _rh["calls"] += 1
                t = _or(*a, **kw)
                _rh["ref"] = weakref.ref(t)
                return t

            def _spy_zeros(
                shape: Any,
                *a: Any,
                _rh: dict[str, Any] = randn_holder,
                _oz: Any = orig_zeros,
                _acc_shape: tuple[int, ...] = acc_shape,
                **kw: Any,
            ) -> torch.Tensor:
                if _rh["ref"] is not None:
                    if isinstance(shape, tuple) and len(shape) == 5 and shape[1] == 640 and _rh["alive_during_dit"] is None:
                        _rh["alive_during_dit"] = _rh["ref"]() is not None
                    elif shape == _acc_shape and _rh["released_before_acc"] is None:
                        _rh["released_before_acc"] = _rh["ref"]() is None
                return _oz(shape, *a, **kw)

            with monkeypatch.context() as mp:
                mp.setattr(pipe, "_denoise_tile_latent", _spy_dn)
                mp.setattr(torch, "randn", _spy_randn)
                mp.setattr(torch, "zeros", _spy_zeros)
                pipe._run_spatial_window(
                    torch.full((1, in_hw[0], in_hw[1], 3), 0.2),
                    tiling_scale=2,
                    pre_upscale=1.0,
                    seed=77,
                    num_inference_steps=2,
                    overlap=0.5,
                    stitch_mode=smode,
                    warned_steps=[False],
                    torch_mod=torch,
                )

            assert randn_holder["calls"] == 1
            assert randn_holder["alive_during_dit"] is True
            assert randn_holder["released_before_acc"] is True
            tops_a = p_ksr._vsr_tile_positions(in_hw[0], 32, 0.5, 16)
            lefts_a = p_ksr._vsr_tile_positions(in_hw[1], 32, 0.5, 16)
            _assert_shared_canvas_slices(
                captured_noise,
                tops_a,
                lefts_a,
                t_scale=2,
                base_h=64,
                base_w=64,
                pad_h=in_hw[0],
                pad_w=in_hw[1],
                seed=77,
            )

    # UT-20(b): single-tile bit-exact match with direct randn of tile shape
    pipe_1t = _make_pipe(xfm_pf, use_lu=False)
    monkeypatch.setitem(pipe_1t.vsr_config, "base_resolutions", [[64, 64]])
    nz_1t: list[torch.Tensor] = []
    orig_dn_1t = pipe_1t._denoise_tile_latent
    with monkeypatch.context() as mp:
        mp.setattr(pipe_1t, "_denoise_tile_latent", lambda lq, **kw: (nz_1t.append(kw["noise"].clone()), orig_dn_1t(lq, **kw))[1])
        pipe_1t._run_spatial_window(
            torch.zeros((1, 32, 32, 3)),
            tiling_scale=2,
            pre_upscale=1.0,
            seed=123,
            num_inference_steps=2,
            overlap=0.2,
            stitch_mode="pixels",
            warned_steps=[False],
            torch_mod=torch,
        )
    exp_1t = torch.randn((1, 64, 1, 4, 4), generator=torch.Generator(device="cpu").manual_seed(123), dtype=torch.float32)
    assert torch.equal(nz_1t[0], exp_1t)

    # UT-20(c): explicit noise takes precedence over tile_seed
    seen_x: list[torch.Tensor] = []
    pipe_prec = p_ksr.QuantFuncKandinskyVideoSRPipeline(
        xfm_pf,
        runner={"dit": lambda x, _s, _i, _n: (seen_x.append(x.clone()), torch.zeros((1, 640, *x.shape[2:])))[1]},
        _auto_load_lib=False,
    )
    explicit_nz = torch.full((1, 64, 1, 2, 2), 3.0, dtype=torch.float32)
    lq_zero = torch.zeros((1, 64, 1, 2, 2), dtype=torch.float32)
    pipe_prec._denoise_tile_latent(
        lq_zero, base_h=32, base_w=32, num_inference_steps=2, tile_seed=999, noise=explicit_nz, warned_steps=[False], torch_mod=torch
    )
    assert torch.allclose(seen_x[0], 0.7 * explicit_nz, atol=1e-6)

    # UT-20(d): lq_noise_scale in {0.0, 0.7, 1.0} for DDPM
    lq_sample = torch.full((1, 64, 1, 2, 2), 2.0, dtype=torch.float32)
    nz_sample = torch.full((1, 64, 1, 2, 2), -1.0, dtype=torch.float32)
    for ns in (0.0, 0.7, 1.0):
        got = p_ksr.degrade_lq_latent(lq_sample, nz_sample, noise_scale=ns, noise_type="ddpm")
        exp = math.sqrt(max(0.0, 1.0 - ns * ns)) * lq_sample + ns * nz_sample
        assert torch.allclose(got, exp, atol=1e-6)

    # UT-20(e): 2x / 2.25x (exercising pre_upscale 80->96!) / 4x, LU & Pixel routes, PiFlow & Teacher
    for xfm_cur in (xfm_pf, xfm_tc):
        for use_lu in (False, True):
            for scale_str, base_hw, in_hw in (("2x", [64, 64], (48, 48)), ("2.25x", [64, 64], (80, 80)), ("4x", [128, 128], (48, 48))):
                t_scale, _frac, pre_up = p_ksr.parse_vsr_scale(scale_str)
                pre_h = in_hw[0] if pre_up == 1.0 else max(16, round(in_hw[0] * pre_up / 16) * 16)
                pre_w = in_hw[1] if pre_up == 1.0 else max(16, round(in_hw[1] * pre_up / 16) * 16)
                if scale_str == "2.25x":
                    assert (pre_h, pre_w) == (96, 96) and (pre_h, pre_w) != in_hw
                tile_h = base_hw[0] // t_scale
                tile_w = base_hw[1] // t_scale
                tops_m = p_ksr._vsr_tile_positions(pre_h, tile_h, 0.5, 16)
                lefts_m = p_ksr._vsr_tile_positions(pre_w, tile_w, 0.5, 16)

                pipe_m = _make_pipe(xfm_cur, use_lu=use_lu)
                monkeypatch.setitem(pipe_m.vsr_config, "base_resolutions", [base_hw])
                captured_m: list[torch.Tensor] = []
                orig_dn_m = pipe_m._denoise_tile_latent
                n_randn_box = [0]
                orig_rn_m = torch.randn

                def _count_rn(*a: Any, _box: list[int] = n_randn_box, _orn: Any = orig_rn_m, **kw: Any) -> torch.Tensor:
                    _box[0] += 1
                    return _orn(*a, **kw)

                def _cap_dn_m(lq: Any, _cm: list[torch.Tensor] = captured_m, _od: Any = orig_dn_m, **kw: Any) -> Any:
                    _cm.append(kw["noise"].clone())
                    return _od(lq, **kw)

                with monkeypatch.context() as mp:
                    mp.setattr(pipe_m, "_denoise_tile_latent", _cap_dn_m)
                    mp.setattr(torch, "randn", _count_rn)
                    pipe_m._run_spatial_window(
                        torch.zeros((1, in_hw[0], in_hw[1], 3)),
                        tiling_scale=t_scale,
                        pre_upscale=pre_up,
                        seed=55,
                        num_inference_steps=2,
                        overlap=0.5,
                        stitch_mode="latent",
                        warned_steps=[False],
                        torch_mod=torch,
                    )
                assert n_randn_box[0] == 1
                assert len(captured_m) >= 2
                _assert_shared_canvas_slices(
                    captured_m,
                    tops_m,
                    lefts_m,
                    t_scale=t_scale,
                    base_h=base_hw[0],
                    base_w=base_hw[1],
                    pad_h=pre_h,
                    pad_w=pre_w,
                    seed=55,
                )

    # UT-20(f): SDK-only noise_type="linear" regression
    got_lin = p_ksr.degrade_lq_latent(lq_sample, nz_sample, noise_scale=0.35, noise_type="linear")
    assert torch.allclose(got_lin, 0.65 * lq_sample + 0.35 * nz_sample, atol=1e-6)

    # UT-21: negative noise/seed guards & internal seed mask (& 0x7FFFFFFF)
    with pytest.raises(ValueError, match="noise shape"):
        pipe_prec._denoise_tile_latent(
            lq_zero, base_h=32, base_w=32, num_inference_steps=2, noise=torch.zeros((1, 64, 1, 3, 2)), warned_steps=[False], torch_mod=torch
        )
    with pytest.raises(ValueError, match="noise or tile_seed"):
        pipe_prec._denoise_tile_latent(
            lq_zero, base_h=32, base_w=32, num_inference_steps=2, warned_steps=[False], torch_mod=torch
        )
    with pytest.raises(ValueError, match="tile_seed"):
        pipe_prec._denoise_tile_latent(
            lq_zero, base_h=32, base_w=32, num_inference_steps=2, tile_seed=True, warned_steps=[False], torch_mod=torch  # type: ignore[arg-type]
        )
    for bad_seed in (1 << 31, -1, True):
        with pytest.raises(ValueError, match="seed"):
            pipe_1t(torch.zeros((1, 32, 32, 3)), scale="2x", num_inference_steps=2, seed=bad_seed)  # type: ignore[arg-type]

    masked_nz: list[torch.Tensor] = []
    with monkeypatch.context() as mp:
        mp.setattr(pipe_1t, "_denoise_tile_latent", lambda lq, **kw: (masked_nz.append(kw["noise"].clone()), orig_dn_1t(lq, **kw))[1])
        for s_val in (7, (1 << 31) + 7):
            pipe_1t._run_spatial_window(
                torch.zeros((1, 32, 32, 3)),
                tiling_scale=2,
                pre_upscale=1.0,
                seed=s_val,
                num_inference_steps=2,
                overlap=0.2,
                stitch_mode="pixels",
                warned_steps=[False],
                torch_mod=torch,
            )
    assert torch.equal(masked_nz[0], masked_nz[1])

    # UT-22 (M8): Real mutations through _run_spatial_window caught by _assert_shared_canvas_slices oracle
    m8_in_hw = (64, 48)
    m8_tops = p_ksr._vsr_tile_positions(m8_in_hw[0], 32, 0.5, 16)
    m8_lefts = p_ksr._vsr_tile_positions(m8_in_hw[1], 32, 0.5, 16)
    m8_eps = torch.randn((1, 64, 1, 8, 6), generator=torch.Generator(device="cpu").manual_seed(77), dtype=torch.float32)

    # M8(a): per-tile RNG (seed + tile_idx) -> randn_calls > 1 AND oracle catches mismatch
    pipe_m8 = _make_pipe(xfm_pf, use_lu=False)
    monkeypatch.setitem(pipe_m8.vsr_config, "base_resolutions", [[64, 64]])
    orig_dn_m8 = pipe_m8._denoise_tile_latent
    m8a_seen: list[torch.Tensor] = []
    m8a_calls = [0]
    orig_rn_m8 = torch.randn

    def _spy_rn_m8(*a: Any, **kw: Any) -> torch.Tensor:
        m8a_calls[0] += 1
        return orig_rn_m8(*a, **kw)

    def _mut_m8a_dn(lq: Any, **kw: Any) -> Any:
        t_idx = len(m8a_seen)
        bad_nz = torch.randn(
            tuple(int(d) for d in lq.shape),
            generator=torch.Generator(device="cpu").manual_seed(77 + t_idx),
            dtype=torch.float32,
        )
        m8a_seen.append(bad_nz.clone())
        kw["noise"] = bad_nz
        return orig_dn_m8(lq, **kw)

    with monkeypatch.context() as mp:
        mp.setattr(pipe_m8, "_denoise_tile_latent", _mut_m8a_dn)
        mp.setattr(torch, "randn", _spy_rn_m8)
        pipe_m8._run_spatial_window(
            torch.zeros((1, m8_in_hw[0], m8_in_hw[1], 3)),
            tiling_scale=2,
            pre_upscale=1.0,
            seed=77,
            num_inference_steps=2,
            overlap=0.5,
            stitch_mode="latent",
            warned_steps=[False],
            torch_mod=torch,
        )
    assert m8a_calls[0] > 1
    with pytest.raises(AssertionError):
        _assert_shared_canvas_slices(
            m8a_seen, m8_tops, m8_lefts, t_scale=2, base_h=64, base_w=64, pad_h=m8_in_hw[0], pad_w=m8_in_hw[1], seed=77
        )

    # M8(b): single interior tile (row 1, col 0 -> idx 2) shifted by r0_lat += 1 with headroom (same shape)
    m8b_seen: list[torch.Tensor] = []

    def _mut_m8b_dn(lq: Any, **kw: Any) -> Any:
        idx = len(m8b_seen)
        nz_cur = m8_eps[:, :, :, 3:7, 0:4] if idx == 2 else kw["noise"]
        m8b_seen.append(nz_cur.detach().clone())
        kw["noise"] = nz_cur
        return orig_dn_m8(lq, **kw)

    with monkeypatch.context() as mp:
        mp.setattr(pipe_m8, "_denoise_tile_latent", _mut_m8b_dn)
        pipe_m8._run_spatial_window(
            torch.zeros((1, m8_in_hw[0], m8_in_hw[1], 3)),
            tiling_scale=2,
            pre_upscale=1.0,
            seed=77,
            num_inference_steps=2,
            overlap=0.5,
            stitch_mode="latent",
            warned_steps=[False],
            torch_mod=torch,
        )
    with pytest.raises(AssertionError):
        _assert_shared_canvas_slices(
            m8b_seen, m8_tops, m8_lefts, t_scale=2, base_h=64, base_w=64, pad_h=m8_in_hw[0], pad_w=m8_in_hw[1], seed=77
        )

    # M8(c): uniform +1 row shift keeps pairwise overlaps 0.0 yet fails full-canvas oracle vs independent eps_full
    m8c_seen: list[torch.Tensor] = []
    m8c_rolled = torch.roll(m8_eps, shifts=-1, dims=3)

    def _mut_m8c_dn(lq: Any, **kw: Any) -> Any:
        idx = len(m8c_seen)
        r_i, c_i = divmod(idx, len(m8_lefts))
        r0 = (m8_tops[r_i] * 2) // 16
        c0 = (m8_lefts[c_i] * 2) // 16
        nz_cur = m8c_rolled[:, :, :, r0 : r0 + 4, c0 : c0 + 4]
        m8c_seen.append(nz_cur.detach().clone())
        kw["noise"] = nz_cur
        return orig_dn_m8(lq, **kw)

    with monkeypatch.context() as mp:
        mp.setattr(pipe_m8, "_denoise_tile_latent", _mut_m8c_dn)
        pipe_m8._run_spatial_window(
            torch.zeros((1, m8_in_hw[0], m8_in_hw[1], 3)),
            tiling_scale=2,
            pre_upscale=1.0,
            seed=77,
            num_inference_steps=2,
            overlap=0.5,
            stitch_mode="latent",
            warned_steps=[False],
            torch_mod=torch,
        )
    # Pairwise overlap still matches (0.0), proving the full-canvas oracle is strictly necessary
    assert float((m8c_seen[0][..., 2:4, :] - m8c_seen[2][..., 0:2, :]).abs().max().item()) == 0.0
    assert float((m8c_seen[2][..., 2:4, :] - m8c_seen[4][..., 0:2, :]).abs().max().item()) == 0.0
    with pytest.raises(AssertionError, match="full-canvas"):
        _assert_shared_canvas_slices(
            m8c_seen, m8_tops, m8_lefts, t_scale=2, base_h=64, base_w=64, pad_h=m8_in_hw[0], pad_w=m8_in_hw[1], seed=77
        )

    # UT-23: all 6 narrow-band cosine feathering geometries vs independent pure-PyTorch reference
    def _ref_feather_1d(n: int, ov_s: int, ov_e: int) -> torch.Tensor:
        w_s = torch.ones(n, dtype=torch.float32)
        if ov_s > 0:
            ts = (torch.arange(ov_s, dtype=torch.float32) + 0.5) / float(ov_s)
            w_s[:ov_s] = (0.5 - 0.5 * torch.cos(math.pi * ts)).clamp(min=1e-6)
        w_e = torch.ones(n, dtype=torch.float32)
        if ov_e > 0:
            te = (torch.arange(ov_e, dtype=torch.float32) + 0.5) / float(ov_e)
            w_e[n - ov_e :] = (0.5 + 0.5 * torch.cos(math.pi * te)).clamp(min=1e-6)
        return (w_s * w_e).clamp(min=1e-6)

    # (a) 1-tile flat 1.0
    w_1 = p_ksr._vsr_feather_window_2d(32, 32, ov_top=0, ov_bottom=0, ov_left=0, ov_right=0, device="cpu", torch_mod=torch)
    assert torch.equal(w_1, torch.ones((32, 32), dtype=torch.float32))

    # (b) 2-tile 1D
    pos_b = p_ksr._vsr_tile_positions(1024, 768, 0.2, 16)
    ovs_b = p_ksr._tile_axis_overlaps(pos_b, 768)
    wt_b = torch.zeros(1024, dtype=torch.float32)
    for p0, (os0, oe0) in zip(pos_b, ovs_b, strict=True):
        w_got = p_ksr._vsr_feather_weights_1d(768, os0, oe0, device="cpu", torch_mod=torch)
        assert float((w_got - _ref_feather_1d(768, os0, oe0)).abs().max().item()) == 0.0
        wt_b[p0 : p0 + 768] += w_got
    assert float((wt_b - 1.0).abs().max().item()) <= 1e-6

    # (c) 2x2: interior == 1.0, corners > 0, raw sum == 1.0 +/- 1e-6
    pos_c = p_ksr._vsr_tile_positions(512, 384, 0.2, 16)
    ovs_c = p_ksr._tile_axis_overlaps(pos_c, 384)
    wt_c = torch.zeros((512, 512), dtype=torch.float32)
    for py, (ot, ob) in zip(pos_c, ovs_c, strict=True):
        for px, (ol, or_) in zip(pos_c, ovs_c, strict=True):
            wc = p_ksr._vsr_feather_window_2d(384, 384, ov_top=ot, ov_bottom=ob, ov_left=ol, ov_right=or_, device="cpu", torch_mod=torch)
            assert float(wc[0, 0].item()) > 0.0 and float(wc[-1, -1].item()) > 0.0
            assert float(wc[0, -1].item()) > 0.0 and float(wc[-1, 0].item()) > 0.0
            wt_c[py : py + 384, px : px + 384] += wc
    assert float(wt_c[0, 0].item()) == 1.0 and float(wt_c[-1, -1].item()) == 1.0
    assert float((wt_c - 1.0).abs().max().item()) <= 1e-6

    # (d) overlap=0.0 dual forms: (768,384,0,16) flat 1.0 vs (512,384,0,16) smooth feather on [128,384)
    pos_d0 = p_ksr._vsr_tile_positions(768, 384, 0.0, 16)
    ovs_d0 = p_ksr._tile_axis_overlaps(pos_d0, 384)
    assert ovs_d0 == [(0, 0), (0, 0)]
    for os0, oe0 in ovs_d0:
        assert torch.equal(
            p_ksr._vsr_feather_weights_1d(384, os0, oe0, device="cpu", torch_mod=torch),
            torch.ones(384, dtype=torch.float32),
        )
    pos_d1 = p_ksr._vsr_tile_positions(512, 384, 0.0, 16)
    ovs_d1 = p_ksr._tile_axis_overlaps(pos_d1, 384)
    assert pos_d1 == [0, 128] and ovs_d1 == [(0, 256), (256, 0)]
    w_d1_0 = p_ksr._vsr_feather_weights_1d(384, 0, 256, device="cpu", torch_mod=torch)
    w_d1_1 = p_ksr._vsr_feather_weights_1d(384, 256, 0, device="cpu", torch_mod=torch)
    assert torch.equal(w_d1_0[:128], torch.ones(128))
    assert float(w_d1_0[256].item()) < 0.99 and float(w_d1_0[256].item()) > 0.01
    assert float((w_d1_0[128:384] + w_d1_1[0:256] - 1.0).abs().max().item()) <= 1e-6

    # (e) 3x3 asymmetric last tile
    pos_e = p_ksr._vsr_tile_positions(800, 384, 0.2, 16)
    assert len(pos_e) == 3
    ovs_e = p_ksr._tile_axis_overlaps(pos_e, 384)
    wt_e = torch.zeros((800, 800), dtype=torch.float32)
    for py, (ot, ob) in zip(pos_e, ovs_e, strict=True):
        for px, (ol, or_) in zip(pos_e, ovs_e, strict=True):
            we = p_ksr._vsr_feather_window_2d(384, 384, ov_top=ot, ov_bottom=ob, ov_left=ol, ov_right=or_, device="cpu", torch_mod=torch)
            wt_e[py : py + 384, px : px + 384] += we
    assert float((wt_e - 1.0).abs().max().item()) <= 1e-6

    # (f) >= 3 overlapping tiles (384, 256, 0.75, 16): non-constant field acc / wt vs independent reference
    pos_f = p_ksr._vsr_tile_positions(384, 256, 0.75, 16)
    assert len(pos_f) >= 3
    ovs_f = p_ksr._tile_axis_overlaps(pos_f, 256)
    acc_f = torch.zeros(384, dtype=torch.float32)
    wt_f = torch.zeros(384, dtype=torch.float32)
    acc_fr = torch.zeros(384, dtype=torch.float32)
    wt_fr = torch.zeros(384, dtype=torch.float32)
    for idx, (p0, (os0, oe0)) in enumerate(zip(pos_f, ovs_f, strict=True)):
        tile_val = torch.linspace(float(idx) + 0.1, float(idx) + 1.1, 256, dtype=torch.float32)
        wf = p_ksr._vsr_feather_weights_1d(256, os0, oe0, device="cpu", torch_mod=torch)
        wfr = _ref_feather_1d(256, os0, oe0)
        acc_f[p0 : p0 + 256] += tile_val * wf
        wt_f[p0 : p0 + 256] += wf
        acc_fr[p0 : p0 + 256] += tile_val * wfr
        wt_fr[p0 : p0 + 256] += wfr
    assert torch.allclose(acc_f / wt_f, acc_fr / wt_fr, atol=1e-6)

    # UT-24: ov=1, ov=1024, length<=0, _StrictDevTorch, and M9 mutations
    w_ov1_s = p_ksr._vsr_feather_weights_1d(16, 1, 0, device="cpu", torch_mod=torch)
    w_ov1_e = p_ksr._vsr_feather_weights_1d(16, 0, 1, device="cpu", torch_mod=torch)
    assert float(w_ov1_s[0].item()) == pytest.approx(0.5, abs=1e-6)
    assert float(w_ov1_e[-1].item()) == pytest.approx(0.5, abs=1e-6)
    w_ov1024_s = p_ksr._vsr_feather_weights_1d(1024, 1024, 0, device="cpu", torch_mod=torch)
    w_ov1024_e = p_ksr._vsr_feather_weights_1d(1024, 0, 1024, device="cpu", torch_mod=torch)
    f32_min_w = float(torch.tensor(p_ksr._FEATHER_MIN_WEIGHT, dtype=torch.float32).item())
    assert float(w_ov1024_s.min().item()) >= f32_min_w and float(w_ov1024_e.min().item()) >= f32_min_w
    assert float((w_ov1024_s + w_ov1024_e - 1.0).abs().max().item()) <= 1e-6
    for bad_len in (0, -4):
        with pytest.raises(ValueError, match="length"):
            p_ksr._vsr_feather_weights_1d(bad_len, 0, 0, device="cpu", torch_mod=torch)

    tr_fw: list[tuple[torch.device, torch.device]] = []
    ft_fw = _make_strict_dev_torch(tr_fw)
    w_strict = p_ksr._vsr_feather_window_2d(
        32, 32, ov_top=8, ov_bottom=8, ov_left=8, ov_right=8, device=torch.device("cuda", 0), torch_mod=ft_fw
    )
    assert w_strict.device == torch.device("cuda", 0) and float(w_strict._data.min().item()) > 0.0

    # UT-23(d) end-to-end _run_spatial_window(overlap=0.0) on forced-overlap geometry with distinct tile outputs (0.2, 0.8)
    dec_seq = [0.2, 0.8]
    dec_idx = [0]

    def _make_forced_ov_pipe() -> p_ksr.QuantFuncKandinskyVideoSRPipeline:
        dec_idx[0] = 0
        return p_ksr.QuantFuncKandinskyVideoSRPipeline(
            xfm_pf,
            runner={
                "encode": lambda p: torch.zeros((1, 64, 1, p.shape[2] // 16, p.shape[3] // 16)),
                "dit": lambda x, _s, _i, _n: torch.zeros((1, 640, *x.shape[2:])),
                "decode": lambda z, out_frames: (
                    val := dec_seq[dec_idx[0]],
                    dec_idx.__setitem__(0, dec_idx[0] + 1),
                    torch.full((1, out_frames, z.shape[3] * 16, z.shape[4] * 16, 3), val, dtype=torch.float32),
                )[2],
            },
            _auto_load_lib=False,
        )

    pipe_ov0 = _make_forced_ov_pipe()
    monkeypatch.setitem(pipe_ov0.vsr_config, "base_resolutions", [[64, 96]])
    out_ov0 = pipe_ov0._run_spatial_window(
        torch.zeros((1, 32, 64, 3), dtype=torch.float32),
        tiling_scale=2,
        pre_upscale=1.0,
        seed=9,
        num_inference_steps=2,
        overlap=0.0,
        stitch_mode="pixels",
        warned_steps=[False],
        torch_mod=torch,
    )
    assert tuple(out_ov0.shape) == (1, 64, 128, 3)
    assert float(out_ov0[0, 32, 16, 0].item()) == pytest.approx(0.2, abs=1e-5)
    assert float(out_ov0[0, 32, 112, 0].item()) == pytest.approx(0.8, abs=1e-5)
    # Overlap region [32, 96) transitions smoothly (NOT a hard 0.5 flat step)
    assert float(out_ov0[0, 32, 40, 0].item()) < 0.3
    assert float(out_ov0[0, 32, 88, 0].item()) > 0.7
    w_ov0_ref0 = _ref_feather_1d(96, 0, 64)
    w_ov0_ref1 = _ref_feather_1d(96, 64, 0)
    acc_ov0_ref = torch.zeros(128, dtype=torch.float32)
    wt_ov0_ref = torch.zeros(128, dtype=torch.float32)
    acc_ov0_ref[0:96] += 0.2 * w_ov0_ref0
    wt_ov0_ref[0:96] += w_ov0_ref0
    acc_ov0_ref[32:128] += 0.8 * w_ov0_ref1
    wt_ov0_ref[32:128] += w_ov0_ref1
    assert torch.allclose(out_ov0[0, 32, :, 0], acc_ov0_ref / wt_ov0_ref, atol=1e-6)

    # M9(a): periodic Hann injected via _vsr_feather_window_2d fails strict corner > 0 check
    def _mut_periodic_hann(height: int, width: int, *, device: Any, torch_mod: Any, **_kw: Any) -> torch.Tensor:
        return torch_mod.hann_window(height, periodic=True, device=device, dtype=torch_mod.float32)[:, None] * (
            torch_mod.hann_window(width, periodic=True, device=device, dtype=torch_mod.float32)[None, :]
        )

    with monkeypatch.context() as mp:
        mp.setattr(p_ksr, "_vsr_feather_window_2d", _mut_periodic_hann)
        w_m9a = p_ksr._vsr_feather_window_2d(32, 32, ov_top=8, ov_bottom=8, ov_left=8, ov_right=8, device="cpu", torch_mod=torch)
    assert float(w_m9a[0, 0].item()) == 0.0

    # M9(b): disabling 1e-6 clamp + endpoint cos(0) in _vsr_feather_weights_1d makes _vsr_feather_window_2d hit 0.0
    def _mut_unclamped_1d(length: int, ov_start: int, ov_end: int, *, device: Any, torch_mod: Any) -> torch.Tensor:
        w = torch_mod.ones(length, device=device, dtype=torch_mod.float32)
        if ov_start > 0:
            ts = torch_mod.arange(ov_start, device=device, dtype=torch_mod.float32) / float(ov_start)
            w[:ov_start] = 0.5 - 0.5 * torch_mod.cos(math.pi * ts)
        if ov_end > 0:
            te = torch_mod.arange(ov_end, device=device, dtype=torch_mod.float32) / float(ov_end)
            w[length - ov_end :] = 0.5 + 0.5 * torch_mod.cos(math.pi * te)
        return w

    with monkeypatch.context() as mp:
        mp.setattr(p_ksr, "_vsr_feather_weights_1d", _mut_unclamped_1d)
        w_m9b = p_ksr._vsr_feather_window_2d(256, 256, ov_top=256, ov_bottom=0, ov_left=256, ov_right=0, device="cpu", torch_mod=torch)
    assert float(w_m9b.min().item()) == 0.0 and float(w_m9b.min().item()) < f32_min_w

    # M9(c): forcing flat ones when overlap==0.0 collapses forced-overlap blend pixel 40 to 0.5 (breaks < 0.3)
    pipe_m9c = _make_forced_ov_pipe()
    monkeypatch.setitem(pipe_m9c.vsr_config, "base_resolutions", [[64, 96]])
    with monkeypatch.context() as mp:
        mp.setattr(
            p_ksr,
            "_vsr_feather_window_2d",
            lambda h, w, *, device, torch_mod, **_kw: torch_mod.ones((h, w), device=device, dtype=torch_mod.float32),
        )
        out_m9c = pipe_m9c._run_spatial_window(
            torch.zeros((1, 32, 64, 3), dtype=torch.float32),
            tiling_scale=2,
            pre_upscale=1.0,
            seed=9,
            num_inference_steps=2,
            overlap=0.0,
            stitch_mode="pixels",
            warned_steps=[False],
            torch_mod=torch,
        )
    assert float(out_m9c[0, 32, 40, 0].item()) == pytest.approx(0.5, abs=1e-5)
    assert float(out_m9c[0, 32, 40, 0].item()) >= 0.3

    # Shared noise & tile_seed noise stay on CPU even under non-CPU default device context (torch.device("meta"))
    seen_randn_devs: list[Any] = []
    seen_dit_x_devs: list[tuple[bool, torch.device]] = []
    orig_meta_randn = torch.randn

    class _GotCpuNoise(RuntimeError):
        pass

    def _meta_spy_randn(*a: Any, **kw: Any) -> torch.Tensor:
        seen_randn_devs.append(kw.get("device"))
        return orig_meta_randn(*a, **kw)

    def _capture_dit_noise(x: Any, _s: Any, _i: Any, _n: Any) -> Any:
        seen_dit_x_devs.append((bool(x.is_meta), x.device))
        raise _GotCpuNoise("captured")

    pipe_meta = p_ksr.QuantFuncKandinskyVideoSRPipeline(
        xfm_pf,
        runner={
            "encode": lambda p: torch.zeros((1, 64, 1, p.shape[2] // 16, p.shape[3] // 16), device="cpu"),
            "dit": _capture_dit_noise,
            "decode": lambda z, out_frames: torch.zeros(
                (1, out_frames, z.shape[3] * 16, z.shape[4] * 16, 3), device="cpu", dtype=torch.float32
            ),
        },
        _auto_load_lib=False,
    )
    monkeypatch.setitem(pipe_meta.vsr_config, "base_resolutions", [[64, 96]])
    with monkeypatch.context() as mp:
        mp.setattr(torch, "randn", _meta_spy_randn)
        with torch.device("meta"):
            with pytest.raises(_GotCpuNoise):
                pipe_meta._run_spatial_window(
                    torch.zeros((1, 32, 64, 3), device="cpu", dtype=torch.float32),
                    tiling_scale=2,
                    pre_upscale=1.0,
                    seed=9,
                    num_inference_steps=2,
                    overlap=0.0,
                    stitch_mode="pixels",
                    warned_steps=[False],
                    torch_mod=torch,
                )
            with pytest.raises(_GotCpuNoise):
                pipe_meta._denoise_tile_latent(
                    torch.zeros((1, 64, 1, 4, 6), device="cpu", dtype=torch.float32),
                    base_h=64,
                    base_w=96,
                    tile_seed=17,
                    num_inference_steps=2,
                    warned_steps=[False],
                    torch_mod=torch,
                )
    assert seen_randn_devs == ["cpu", "cpu"]
    assert seen_dit_x_devs == [(False, torch.device("cpu")), (False, torch.device("cpu"))]





