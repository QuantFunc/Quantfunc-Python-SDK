"""Pure-CPU unit tests for Track D3 Phase 1-B SDK exclusive files:
  - quantfunc/presets/{ideogram46,zimage}/{preset.json,transformer/config.json}
  - quantfunc/models/{ideogram46,zimage}.py
  - quantfunc/pipelines/{ideogram46,zimage}.py
  - examples/{ideogram46_t2i,zimage_t2i}.py
"""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import struct
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from quantfunc.core.checkpoint import PresetMetadata
from quantfunc.models.ideogram46 import (
    QuantFuncIdeogram46Transformer2DModel,
    load_ideogram46_preset_doc,
    validate_ideogram46_checkpoint,
)
from quantfunc.models.zimage import (
    QuantFuncZImageTransformer2DModel,
    validate_zimage_checkpoint,
)
from quantfunc.native.errors import UnsupportedError
from quantfunc.pipelines.ideogram46 import (
    IDEOGRAM46_DEFAULT_ALPHA,
    IDEOGRAM46_DEFAULT_MU,
    IDEOGRAM46_DEFAULT_STD,
    IDEOGRAM46_DEFAULT_STEPS,
    QuantFuncIdeogram46Pipeline,
    build_ideogram46_sigmas,
    decode_ideogram46_latent,
    encode_ideogram46_latent,
)
from quantfunc.pipelines.zimage import (
    ZIMAGE_DEFAULT_SHIFT,
    ZIMAGE_TURBO_DEFAULT_STEPS,
    QuantFuncZImagePipeline,
    build_zimage_sigmas,
    decode_zimage_latent,
    encode_zimage_latent,
)
from quantfunc.sampling import sigmas as sampling_sigmas

REPO_ROOT = Path(__file__).resolve().parent.parent
_DUMMY_KEY = "qf_" + ("a" * 64)


def _write_mini_safetensors(path: Path, tensors: dict[str, tuple[str, list[int]]], metadata: dict[str, str] | None = None) -> Path:
    header: dict[str, Any] = {}
    if metadata is not None:
        header["__metadata__"] = metadata
    offset = 0
    for name, (dtype, shape) in tensors.items():
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset]}
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)
    return path


def _ideo46_tensors(prefix: str = "") -> dict[str, tuple[str, list[int]]]:
    return {
        f"{prefix}ref_latent_proj.weight": ("BF16", [4608, 512]),
        f"{prefix}reference_latent_indicator.weight": ("BF16", [2, 4608]),
        f"{prefix}embed_image_indicator.weight": ("BF16", [2, 4608]),
        f"{prefix}input_proj.weight": ("BF16", [4608, 128]),
    }


def _zimage_tensors(prefix: str = "", diffusers_attn: bool = False) -> dict[str, tuple[str, list[int]]]:
    attn_key = f"{prefix}layers.0.attention.to_q.weight" if diffusers_attn else f"{prefix}layers.0.attention.qkv.weight"
    return {
        f"{prefix}cap_pad_token": ("F32", [1, 3840]),
        f"{prefix}x_pad_token": ("F32", [1, 3840]),
        f"{prefix}cap_embedder.1.weight": ("F32", [3840, 2560]),
        f"{prefix}t_embedder.mlp.0.weight": ("F32", [1024, 256]),
        f"{prefix}noise_refiner.0.attention.qkv.weight": ("I8", [11520, 3840]),
        f"{prefix}context_refiner.0.attention.qkv.weight": ("I8", [11520, 3840]),
        attn_key: ("I8", [11520, 3840]),
    }


def _ref_build_logit_normal_sigmas(
    num_steps: int,
    width: int,
    height: int,
    mu: float,
    std: float,
    alpha: float,
) -> list[float]:
    logsnr_min = -15.0
    logsnr_max = 18.0
    mean = mu + alpha * math.log((width * height) / (512 * 512))
    u = torch.linspace(0.0, 1.0, num_steps + 1, dtype=torch.float64)
    t = 1.0 - torch.special.expit(mean + std * torch.special.ndtri(u))
    t_min = 1.0 / (1.0 + math.exp(0.5 * logsnr_max))
    t_max = 1.0 / (1.0 + math.exp(0.5 * logsnr_min))
    t = t.clamp(t_min, t_max)
    sigmas = (1.0 - t).flip(0)
    sigmas[-1] = 0.0
    return [float(v) for v in sigmas.to(torch.float32).tolist()]


@pytest.fixture()
def fake_v027_lib(fake_qf_lib: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Patch local FakeQFLib arches and engine version to 0.0.27 without editing shared conftest.py."""
    import sys

    conftest_mod = sys.modules[fake_qf_lib.__class__.__module__]
    monkeypatch.setattr(
        conftest_mod,
        "_VALID_MODEL_ARCHES",
        conftest_mod._VALID_MODEL_ARCHES | {"ideogram46", "zimage"},
    )
    monkeypatch.setattr(
        conftest_mod,
        "_STEP_REFS_SUPPORTED_ARCHES",
        conftest_mod._STEP_REFS_SUPPORTED_ARCHES | {"ideogram46", "zimage"},
    )
    monkeypatch.setattr(fake_qf_lib, "_qf_version", lambda: b"0.0.27")
    monkeypatch.setattr(fake_qf_lib, "qf_version", conftest_mod._FakeSym(lambda: b"0.0.27"))
    return fake_qf_lib


class _FakeFlux2VAE(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(latent_channels=32, batch_norm_eps=1e-4)
        self.bn = SimpleNamespace(
            running_mean=torch.zeros(128, dtype=torch.float32),
            running_var=torch.ones(128, dtype=torch.float32),
            eps=1e-4,
        )

    def encode(self, x: torch.Tensor) -> SimpleNamespace:
        b, _, h, w = x.shape
        lat = torch.ones((b, 32, h // 8, w // 8), dtype=x.dtype, device=x.device) * 0.25
        return SimpleNamespace(latents=lat)

    def decode(self, z: torch.Tensor) -> SimpleNamespace:
        b, _, h, w = z.shape
        return SimpleNamespace(sample=torch.zeros((b, 3, h * 8, w * 8), dtype=z.dtype, device=z.device))


class _FakeFluxVAE(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(scaling_factor=0.3611, shift_factor=0.1159)

    def encode(self, x: torch.Tensor) -> SimpleNamespace:
        b, _, h, w = x.shape
        lat = torch.ones((b, 16, h // 8, w // 8), dtype=x.dtype, device=x.device) * 0.5
        return SimpleNamespace(latents=lat)

    def decode(self, z: torch.Tensor) -> SimpleNamespace:
        b, _, h, w = z.shape
        return SimpleNamespace(sample=torch.zeros((b, 3, h * 8, w * 8), dtype=z.dtype, device=z.device))


# ── Presets & Version Gate ───────────────────────────────────────────────────


def test_presets_schema_and_min_engine_version():
    ideo_path = REPO_ROOT / "quantfunc" / "presets" / "ideogram46" / "preset.json"
    ideo_raw = json.loads(ideo_path.read_text(encoding="utf-8"))
    assert ideo_raw["arch"] == "ideogram46"
    assert ideo_raw["min_engine_version"] == "0.0.27"
    assert ideo_raw["require_header_check"] is True
    assert ideo_raw["required_tensor_hints"] == [
        "ref_latent_proj.weight",
        "reference_latent_indicator.weight",
        "embed_image_indicator.weight",
        "input_proj.weight",
    ]
    assert ideo_raw["assistant_prompt_tokens"] == 3
    assert ideo_raw["ref_patch_size"] == 2
    assert len(ideo_raw["latent_format_scale"]) == 128
    assert len(ideo_raw["latent_format_shift"]) == 128
    assert ideo_raw["latent_format_scale"][0] == pytest.approx(1.0997508)
    assert ideo_raw["latent_format_shift"][-1] == pytest.approx(0.01660836)
    ideo_meta = PresetMetadata.from_file(ideo_path)
    assert ideo_meta.arch == "ideogram46"
    assert ideo_meta.min_engine_version == "0.0.27"

    zimg_path = REPO_ROOT / "quantfunc" / "presets" / "zimage" / "preset.json"
    zimg_raw = json.loads(zimg_path.read_text(encoding="utf-8"))
    assert zimg_raw["arch"] == "zimage"
    assert zimg_raw["min_engine_version"] == "0.0.27"
    assert zimg_raw["require_header_check"] is True
    assert zimg_raw["required_tensor_hints"] == ["cap_pad_token", "x_pad_token"]
    for ex in ("dec_net.cond_embed.weight", "clip_text_pooled_proj.0.weight", "__ming_image__"):
        assert ex in zimg_raw["exclude_tensor_hints"]
    assert zimg_raw["sampling_settings"]["shift"] == pytest.approx(3.0)
    zimg_meta = PresetMetadata.from_file(zimg_path)
    assert zimg_meta.arch == "zimage"
    assert zimg_meta.min_engine_version == "0.0.27"


def test_min_engine_version_0027_rejects_0026(fake_qf_lib: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(fake_qf_lib, "_qf_engine_version", (0, 0, 26))
    p_ideo = _write_mini_safetensors(tmp_path / "ideogram46-convrot.safetensors", _ideo46_tensors())
    with pytest.raises(UnsupportedError, match="0.0.27"):
        QuantFuncIdeogram46Transformer2DModel.from_pretrained(p_ideo, lib=fake_qf_lib, api_key=_DUMMY_KEY)

    p_zimg = _write_mini_safetensors(tmp_path / "zimage-convrot.safetensors", _zimage_tensors())
    with pytest.raises(UnsupportedError, match="0.0.27"):
        QuantFuncZImageTransformer2DModel.from_pretrained(p_zimg, lib=fake_qf_lib, api_key=_DUMMY_KEY)


# ── Fail-Closed Checkpoint Header Validation ─────────────────────────────────


def test_checkpoint_validation_ideogram46_and_zimage(tmp_path: Path):
    # Ideogram 4.6 valid (with and without source_config)
    p1 = _write_mini_safetensors(tmp_path / "ideo46_nosc.safetensors", _ideo46_tensors())
    validate_ideogram46_checkpoint(str(p1), expected_in_channels=128)
    p2 = _write_mini_safetensors(
        tmp_path / "ideo46_sc.safetensors",
        _ideo46_tensors(prefix="model.diffusion_model."),
        metadata={"source_config": json.dumps({"_class_name": "Ideogram46Transformer2DModel"})},
    )
    validate_ideogram46_checkpoint(str(p2), expected_in_channels=128)

    # Disguised legacy 4.0 rejected
    bad_t = _ideo46_tensors()
    bad_t.pop("ref_latent_proj.weight")
    p_bad = _write_mini_safetensors(tmp_path / "ideogram-4.6-dev-spoof.safetensors", bad_t)
    with pytest.raises(ValueError, match="missing required tensor"):
        validate_ideogram46_checkpoint(str(p_bad), expected_in_channels=128)

    # Wrong source_config class rejected
    p_cls = _write_mini_safetensors(
        tmp_path / "ideogram-4.6-wrongcls.safetensors",
        _ideo46_tensors(),
        metadata={"source_config": json.dumps({"_class_name": "Ideogram4Transformer2DModel"})},
    )
    with pytest.raises(ValueError, match="_class_name"):
        validate_ideogram46_checkpoint(str(p_cls), expected_in_channels=128)

    # Z-Image valid (ComfyUI + Diffusers)
    cfg = json.loads((REPO_ROOT / "quantfunc" / "presets" / "zimage" / "transformer" / "config.json").read_text())
    pz1 = _write_mini_safetensors(tmp_path / "zimage_comfy.safetensors", _zimage_tensors())
    validate_zimage_checkpoint(str(pz1), config=cfg)
    pz2 = _write_mini_safetensors(
        tmp_path / "zimage_diff.safetensors",
        _zimage_tensors(prefix="transformer.", diffusers_attn=True),
    )
    validate_zimage_checkpoint(str(pz2), config=cfg)

    # Lumina-2.0 disguised as zimage rejected
    lumina = _zimage_tensors()
    lumina.pop("cap_pad_token")
    p_lum = _write_mini_safetensors(tmp_path / "z_image_spoof_lumina.safetensors", lumina)
    with pytest.raises(ValueError, match="missing required tensor"):
        validate_zimage_checkpoint(str(p_lum), config=cfg)

    # ZImagePixelSpace / NewBie / MingImage rejected
    for bad_key in ("dec_net.cond_embed.weight", "clip_text_pooled_proj.0.weight", "__ming_image__.w"):
        t_ex = _zimage_tensors()
        t_ex[bad_key] = ("F32", [16, 16])
        p_ex = _write_mini_safetensors(tmp_path / f"zimage_ex_{abs(hash(bad_key))}.safetensors", t_ex)
        with pytest.raises(ValueError, match="excluded variant"):
            validate_zimage_checkpoint(str(p_ex), config=cfg)


# ── Ideogram 4.6 Model & Condition Select (ref_patch_size=2) ─────────────────


def test_ideogram46_model_forward_mask_image_only_attn_backend_and_cond_select(
    fake_v027_lib: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    weights = _write_mini_safetensors(tmp_path / "ideogram46-convrot.safetensors", _ideo46_tensors())
    model = QuantFuncIdeogram46Transformer2DModel.from_pretrained(
        weights,
        lib=fake_v027_lib,
        api_key=_DUMMY_KEY,
        torch_dtype=torch.bfloat16,
    )
    assert model._supports_condition_select is True
    assert model.ref_patch_size == 2
    assert model.assistant_prompt_tokens == 3
    assert model.in_channels == 128
    assert model.llm_features_dim == 53248

    # attention_backend: auto -> fp16, explicit i4xi8/int8/int4 forwarded verbatim
    assert model._build_base_session_options()["attention_backend"] == "fp16"
    for explicit in ("fp16", "i4xi8", "int8", "int4"):
        model.set_attention_backend(explicit)
        assert model._build_base_session_options()["attention_backend"] == explicit
    model.set_attention_backend("auto")

    x = torch.randn(1, 128, 4, 4, dtype=torch.bfloat16)
    ctx = torch.randn(1, 8, 53248, dtype=torch.bfloat16)

    # Trailing-zero mask trim: 8 -> 5
    mask_trim = torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0]], dtype=torch.int64)
    out = model(x, ctx, timestep=0.9, encoder_attention_mask=mask_trim)
    assert tuple(out.sample.shape) == (1, 128, 4, 4)
    assert fake_v027_lib.steps[-1]["kind"] == "step"
    assert fake_v027_lib.steps[-1]["context_dims"] == [1, 5, 53248]

    # All-zero mask (eff_len==0) without refs -> image-only
    model.reset_request_state()
    mask_zero = torch.zeros((1, 8), dtype=torch.int64)
    out_zero = model(x, ctx, timestep=0.9, encoder_attention_mask=mask_zero)
    assert tuple(out_zero.sample.shape) == (1, 128, 4, 4)
    assert fake_v027_lib.steps[-1]["context_dims"] == [0, 0, 0]

    # Pure encoder_hidden_states=None -> image-only
    model.reset_request_state()
    out_img = model(x, None, timestep=0.9)
    assert tuple(out_img.sample.shape) == (1, 128, 4, 4)
    assert fake_v027_lib.steps[-1]["context_dims"] == [0, 0, 0]

    # Non-trailing middle zero hole -> fail-closed
    mask_hole = torch.tensor([[1, 1, 0, 1, 1, 0, 0, 0]], dtype=torch.int64)
    with pytest.raises(ValueError, match="non-trailing zero hole"):
        model(x, ctx, timestep=0.9, encoder_attention_mask=mask_hole)

    # Edit guards: eff_len <= 3 rejected, all-zero / None ctx with refs rejected, non-zero image_slots rejected
    ref = torch.randn(1, 128, 5, 7, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="assistant_prompt_tokens"):
        model(x, ctx, timestep=0.9, encoder_attention_mask=torch.tensor([[1, 1, 1, 0, 0, 0, 0, 0]]), ref_latents=[ref])
    with pytest.raises(ValueError, match="eff_len=0"):
        model(x, ctx, timestep=0.9, encoder_attention_mask=mask_zero, ref_latents=[ref])
    with pytest.raises(ValueError, match="require encoder_hidden_states"):
        model(x, None, timestep=0.9, ref_latents=[ref])
    with pytest.raises(ValueError, match="slotless"):
        model(x, ctx, timestep=0.9, ref_latents=[ref], image_slots=[4])

    # Multi-ref edit with eff_len=4 + cond_select spy verifying ref_patch_size=2
    captured: dict[str, Any] = {}

    def _spy_resolve(**kw: Any) -> tuple[None, None]:
        captured.update(kw)
        return None, None

    monkeypatch.setattr(model, "_resolve_step_ref_select_options", _spy_resolve)
    model.reset_request_state()
    model.set_refs_speedup(True)
    out_edit = model(
        x,
        ctx,
        timestep=0.9,
        encoder_attention_mask=torch.tensor([[1, 1, 1, 1, 0, 0, 0, 0]]),
        ref_latents=[ref],
    )
    assert tuple(out_edit.sample.shape) == (1, 128, 4, 4)
    assert captured["ref_patch_size"] == 2
    assert fake_v027_lib.steps[-1]["kind"] == "step_refs"
    assert fake_v027_lib.steps[-1]["num_refs"] == 1
    assert fake_v027_lib.steps[-1]["image_slots"] == [0]
    model.close()


# ── Z-Image Model (4D + Diffusers List + Omni Fail-Closed) ───────────────────


def test_zimage_model_4d_diffusers_list_and_fail_closed(
    fake_v027_lib: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    weights = _write_mini_safetensors(tmp_path / "zimage-turbo-convrot.safetensors", _zimage_tensors())
    model = QuantFuncZImageTransformer2DModel.from_pretrained(
        weights,
        lib=fake_v027_lib,
        api_key=_DUMMY_KEY,
        torch_dtype=torch.bfloat16,
    )
    assert model._supports_condition_select is True
    assert model.ref_patch_size == 2
    assert model.in_channels == 16
    assert model.cap_feat_dim == 2560
    assert model.set_refs_speedup(True) is True
    model.set_refs_speedup(False)

    # 4D Base CFG (B=2) + odd spatial (17, 19)
    x = torch.randn(2, 16, 17, 19, dtype=torch.bfloat16)
    ctx = torch.randn(2, 10, 2560, dtype=torch.bfloat16)
    out = model(x, ctx, timestep=0.8)
    assert tuple(out.sample.shape) == (2, 16, 17, 19)
    assert fake_v027_lib.sessions[-1]["width"] == 19 * 8
    assert fake_v027_lib.sessions[-1]["height"] == 17 * 8

    # Omni ref_latents (16ch) with zero image_slots + refs_speedup ref_patch_size=2 wiring
    captured_cs: dict[str, Any] = {}

    def _spy_resolve(**kw: Any) -> tuple[None, None]:
        captured_cs.update(kw)
        return None, None

    model.reset_request_state()
    ref = torch.randn(1, 16, 8, 8, dtype=torch.bfloat16)
    with monkeypatch.context() as mp:
        mp.setattr(model, "_resolve_step_ref_select_options", _spy_resolve)
        model.set_refs_speedup(True)
        out_omni = model(x[:1], ctx[:1], timestep=0.8, ref_latents=[ref])
    model.set_refs_speedup(False)
    assert tuple(out_omni.sample.shape) == (1, 16, 17, 19)
    assert captured_cs["ref_patch_size"] == 2
    assert fake_v027_lib.steps[-1]["kind"] == "step_refs"
    assert fake_v027_lib.steps[-1]["num_refs"] == 1
    assert fake_v027_lib.steps[-1]["image_slots"] == [0]

    # Diffusers ZImagePipeline list mode (t = 1 - sigma, output negated)
    model.reset_request_state()
    x_list = [torch.randn(16, 1, 8, 8, dtype=torch.bfloat16)]
    cap_list = [torch.randn(10, 2560, dtype=torch.bfloat16)]
    (out_list,) = model(x_list, torch.tensor([0.25]), cap_list, return_dict=False)
    assert isinstance(out_list, list) and len(out_list) == 1
    assert tuple(out_list[0].shape) == (16, 1, 8, 8)
    assert fake_v027_lib.steps[-1]["sigma"] == pytest.approx(0.75)
    # FakeQFLib echoes input * echo_scale (1.0); diffusers list mode negates output to match ZImagePipeline sign
    assert torch.allclose(out_list[0], -x_list[0], atol=1e-2)

    # Fail-closed unsupported kwargs
    for bad_key in (
        "siglip_feats",
        "ref_contexts",
        "clip_vision_outputs",
        "unclip_conditioning",
        "reference_latents_text_embeds",
        "pooled_output",
        "control",
    ):
        with pytest.raises(ValueError, match=bad_key):
            model(x[:1], ctx[:1], timestep=0.8, **{bad_key: [torch.zeros(1)]})
    model.close()


# ── Pipelines, Sigmas & Examples ─────────────────────────────────────────────


def test_ideogram46_pipeline_sigmas_vae_and_dry_run(
    fake_v027_lib: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    # Phase 1: fails cleanly if build_logit_normal_sigmas is absent
    monkeypatch.delattr(sampling_sigmas, "build_logit_normal_sigmas", raising=False)
    with pytest.raises(ImportError, match="build_logit_normal_sigmas"):
        build_ideogram46_sigmas()

    # Phase 2 delegation parity check
    monkeypatch.setattr(sampling_sigmas, "build_logit_normal_sigmas", _ref_build_logit_normal_sigmas, raising=False)
    sigs = build_ideogram46_sigmas(
        num_steps=IDEOGRAM46_DEFAULT_STEPS,
        width=1024,
        height=1024,
        mu=IDEOGRAM46_DEFAULT_MU,
        std=IDEOGRAM46_DEFAULT_STD,
        alpha=IDEOGRAM46_DEFAULT_ALPHA,
    )
    assert len(sigs) == 13
    assert sigs[-1] == 0.0
    assert all(a > b for a, b in zip(sigs, sigs[1:], strict=False))
    expected = _ref_build_logit_normal_sigmas(12, 1024, 1024, 1.25, 2.25, 0.25)
    assert torch.allclose(torch.tensor(sigs), torch.tensor(expected), atol=1e-6)

    # Flux2 + 128-dim affine VAE encode/decode roundtrip
    vae = _FakeFlux2VAE()
    img = torch.rand(1, 3, 64, 64)
    lat = encode_ideogram46_latent(vae, img)
    assert tuple(lat.shape) == (1, 128, 4, 4)
    doc = load_ideogram46_preset_doc()
    assert float(lat[0, 0, 0, 0]) == pytest.approx(0.25 * doc["latent_format_scale"][0] + doc["latent_format_shift"][0], rel=1e-3)
    dec = decode_ideogram46_latent(vae, lat)
    assert tuple(dec.shape) == (1, 3, 64, 64)

    # Pipeline dry run
    weights = _write_mini_safetensors(tmp_path / "ideogram46-pipe.safetensors", _ideo46_tensors())
    xfm = QuantFuncIdeogram46Transformer2DModel.from_pretrained(
        weights, lib=fake_v027_lib, api_key=_DUMMY_KEY, torch_dtype=torch.bfloat16
    )
    pipe = QuantFuncIdeogram46Pipeline(transformer=xfm, vae=vae)
    res = pipe(
        prompt_embeds=torch.randn(1, 8, 53248, dtype=torch.bfloat16),
        width=64,
        height=64,
        num_inference_steps=2,
        output_type="pt",
    )
    assert tuple(res.images.shape) == (1, 3, 64, 64)
    xfm.close()


def test_zimage_pipeline_sigmas_vae_and_dry_run(fake_v027_lib: Any, tmp_path: Path):
    sigs = build_zimage_sigmas(num_steps=ZIMAGE_TURBO_DEFAULT_STEPS, shift=ZIMAGE_DEFAULT_SHIFT)
    assert len(sigs) == 9
    assert sigs[-1] == 0.0
    assert all(a > b for a, b in zip(sigs, sigs[1:], strict=False))
    assert sigs == sampling_sigmas.build_linear_sigmas(8, shift=3.0)

    vae = _FakeFluxVAE()
    img = torch.rand(1, 3, 64, 64)
    lat = encode_zimage_latent(vae, img)
    assert tuple(lat.shape) == (1, 16, 8, 8)
    assert float(lat[0, 0, 0, 0]) == pytest.approx((0.5 - 0.1159) * 0.3611, rel=1e-4)
    dec = decode_zimage_latent(vae, lat)
    assert tuple(dec.shape) == (1, 3, 64, 64)

    weights = _write_mini_safetensors(tmp_path / "zimage-pipe.safetensors", _zimage_tensors())
    xfm = QuantFuncZImageTransformer2DModel.from_pretrained(
        weights, lib=fake_v027_lib, api_key=_DUMMY_KEY, torch_dtype=torch.bfloat16
    )
    pipe = QuantFuncZImagePipeline(transformer=xfm, vae=vae)
    # Odd spatial (136x152 = 17*8 x 19*8) + Base CFG
    res = pipe(
        prompt_embeds=torch.randn(1, 8, 2560, dtype=torch.bfloat16),
        negative_prompt_embeds=torch.randn(1, 8, 2560, dtype=torch.bfloat16),
        width=152,
        height=136,
        num_inference_steps=2,
        guidance_scale=4.0,
        output_type="latent",
    )
    assert tuple(res.images.shape) == (1, 16, 17, 19)
    pipe.close()
    pipe.close()
    assert xfm._closed is True


def test_ideogram46_and_zimage_pipelines_idempotent_close(tmp_path: Path, fake_v027_lib: Any):
    vae_closed = 0

    class _ClosableVae:
        def close(self) -> None:
            nonlocal vae_closed
            vae_closed += 1

    p_ideo = _write_mini_safetensors(tmp_path / "ideo_close.safetensors", _ideo46_tensors())
    x_ideo = QuantFuncIdeogram46Transformer2DModel.from_pretrained(
        p_ideo, lib=fake_v027_lib, api_key=_DUMMY_KEY, torch_dtype=torch.bfloat16
    )
    pipe_ideo = QuantFuncIdeogram46Pipeline(transformer=x_ideo, vae=_ClosableVae())
    pipe_ideo.close()
    pipe_ideo.close()
    assert x_ideo._closed is True and vae_closed == 2

    p_z = _write_mini_safetensors(tmp_path / "zimg_close.safetensors", _zimage_tensors())
    x_z = QuantFuncZImageTransformer2DModel.from_pretrained(
        p_z, lib=fake_v027_lib, api_key=_DUMMY_KEY, torch_dtype=torch.bfloat16
    )
    pipe_z = QuantFuncZImagePipeline(transformer=x_z, vae=_ClosableVae())
    pipe_z.close()
    assert x_z._closed is True and vae_closed == 3


def test_examples_and_sdk_hygiene_gates():
    import sys

    hy_path = REPO_ROOT / "tests" / "test_layering_and_hygiene.py"
    hy_spec = importlib.util.spec_from_file_location("_sdk_hygiene_mod", hy_path)
    assert hy_spec is not None and hy_spec.loader is not None
    hy = importlib.util.module_from_spec(hy_spec)
    sys.modules[hy_spec.name] = hy
    hy_spec.loader.exec_module(hy)

    # Verify both new examples parse cleanly and import quantfunc.*
    for ex_name in ("ideogram46_t2i.py", "zimage_t2i.py"):
        ex_path = REPO_ROOT / "examples" / ex_name
        tree = ast.parse(ex_path.read_text(encoding="utf-8"), filename=str(ex_path))
        has_qf = any(
            isinstance(n, ast.ImportFrom) and n.module and n.module.startswith("quantfunc.")
            for n in ast.walk(tree)
        )
        assert has_qf, f"{ex_name} missing quantfunc.* import"

        spec = importlib.util.spec_from_file_location(f"_test_{ex_path.stem}", ex_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        ns = mod.parse_args(["--transformer", "dummy.safetensors"])
        assert ns.transformer == "dummy.safetensors"

    assert hy.check_layering_dag(REPO_ROOT) == []
    assert hy.check_no_hardcoded_model_geometry(REPO_ROOT) == []
    assert hy.check_no_real_api_keys(REPO_ROOT) == []
    assert hy.check_public_opsec_ip_hygiene(REPO_ROOT) == []


def test_ideogram46_and_zimage_prompt_encoding_and_loader_auto_text_components(
    tmp_path: Path,
    fake_v027_lib: Any,
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify Ideogram 4.6 & Z-Image encode `prompt=` into non-None encoder_hidden_states and auto-load text components."""
    from types import SimpleNamespace

    import quantfunc.pipelines.ideogram46 as ideo_mod
    import quantfunc.pipelines.zimage as zimg_mod

    class _FakeTokenizer:
        def __call__(self, texts: list[str], **_kw: Any) -> dict[str, torch.Tensor]:
            return {
                "input_ids": torch.ones((len(texts), 10), dtype=torch.long),
                "attention_mask": torch.ones((len(texts), 10), dtype=torch.long),
            }

    class _FakeTextEncoder:
        def __init__(self, hidden: int) -> None:
            self.hidden = hidden
            self.calls = 0

        def __call__(self, **inputs: Any) -> Any:
            self.calls += 1
            b, seq = inputs["input_ids"].shape
            return SimpleNamespace(last_hidden_state=torch.randn(b, seq, self.hidden, dtype=torch.bfloat16))

    # 1. Ideogram 4.6 positive prompt encoding (never passes encoder_hidden_states=None!)
    p_ideo = _write_mini_safetensors(tmp_path / "ideo_enc.safetensors", _ideo46_tensors())
    x_ideo = QuantFuncIdeogram46Transformer2DModel.from_pretrained(
        p_ideo, lib=fake_v027_lib, api_key=_DUMMY_KEY, torch_dtype=torch.bfloat16
    )
    te_ideo = _FakeTextEncoder(53248)
    pipe_ideo = QuantFuncIdeogram46Pipeline(transformer=x_ideo, tokenizer=_FakeTokenizer(), text_encoder=te_ideo)
    res_ideo = pipe_ideo(prompt="crisp studio poster", width=64, height=64, num_inference_steps=2, output_type="latent")
    assert tuple(res_ideo.images.shape) == (1, 128, 4, 4)
    assert te_ideo.calls == 1
    assert fake_v027_lib.steps[-1]["context_dims"] == [1, 10, 53248]

    # Ideogram 4.6 negative: missing both prompt_embeds and tokenizer+text_encoder raises ValueError
    pipe_ideo_missing = QuantFuncIdeogram46Pipeline(transformer=x_ideo)
    with pytest.raises(ValueError, match="tokenizer.*text_encoder"):
        pipe_ideo_missing(prompt="missing encoder", width=64, height=64, num_inference_steps=2, output_type="latent")

    # Loader auto-loads optional tokenizer/text_encoder from model_id_or_path via _common.load_optional_text_components
    fake_tok_obj = _FakeTokenizer()
    monkeypatch.setattr(
        ideo_mod,
        "load_optional_text_components",
        lambda model_id, **_kw: (te_ideo, fake_tok_obj) if model_id == "org/ideo-repo" else (None, None),
    )
    loaded_ideo = ideo_mod.load_ideogram46_pipeline(
        "org/ideo-repo", transformer=x_ideo, attach_hooks=False, scheduler=None
    )
    assert loaded_ideo.text_encoder is te_ideo and loaded_ideo.tokenizer is fake_tok_obj
    pipe_ideo.close()

    # 2. Z-Image positive prompt encoding (CFG positive + negative)
    p_z = _write_mini_safetensors(tmp_path / "zimg_enc.safetensors", _zimage_tensors())
    x_z = QuantFuncZImageTransformer2DModel.from_pretrained(
        p_z, lib=fake_v027_lib, api_key=_DUMMY_KEY, torch_dtype=torch.bfloat16
    )
    te_z = _FakeTextEncoder(2560)
    pipe_z = QuantFuncZImagePipeline(transformer=x_z, tokenizer=_FakeTokenizer(), text_encoder=te_z)
    res_z = pipe_z(
        prompt="sunlit ceramic workshop",
        negative_prompt="blurry",
        width=64,
        height=64,
        num_inference_steps=2,
        guidance_scale=3.0,
        output_type="latent",
    )
    assert tuple(res_z.images.shape) == (1, 16, 8, 8)
    assert te_z.calls == 2
    assert fake_v027_lib.steps[-1]["context_dims"] == [1, 10, 2560]

    # Z-Image negative: missing tokenizer+text_encoder raises ValueError
    pipe_z_missing = QuantFuncZImagePipeline(transformer=x_z)
    with pytest.raises(ValueError, match="tokenizer.*text_encoder"):
        pipe_z_missing(prompt="missing encoder", width=64, height=64, num_inference_steps=2, output_type="latent")

    # Loader auto-loads optional tokenizer/text_encoder
    monkeypatch.setattr(
        zimg_mod,
        "load_optional_text_components",
        lambda model_id, **_kw: (te_z, fake_tok_obj) if model_id == "org/zimg-repo" else (None, None),
    )
    loaded_z = zimg_mod.load_zimage_pipeline(
        "org/zimg-repo", transformer=x_z, attach_hooks=False, scheduler=None
    )
    assert loaded_z.text_encoder is te_z and loaded_z.tokenizer is fake_tok_obj
    pipe_z.close()


def test_zimage_pipeline_fp32_interstep_latents_and_precision(
    fake_v027_lib: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S1/S2/S3: Z-Image keeps inter-step latents FP32 while cond/refs stay BF16, matches exact ODE math, and fails closed."""
    from quantfunc.pipelines import zimage as zimg_mod

    p_z = _write_mini_safetensors(tmp_path / "zimg_fp32.safetensors", _zimage_tensors())
    x_z = QuantFuncZImageTransformer2DModel.from_pretrained(
        p_z, lib=fake_v027_lib, api_key=_DUMMY_KEY, torch_dtype=torch.bfloat16
    )

    seen_calls: list[dict[str, Any]] = []

    def _spy_const_v(hidden_states: torch.Tensor, **kw: Any) -> tuple[torch.Tensor]:
        refs = kw.get("ref_latents")
        seen_calls.append(
            {
                "x_dtype": hidden_states.dtype,
                "ctx_dtype": kw["encoder_hidden_states"].dtype,
                "ref_dtypes": [r.dtype for r in refs] if refs is not None else [],
            }
        )
        return (torch.full_like(hidden_states, 1e-3, dtype=torch.bfloat16),)

    monkeypatch.setattr(x_z, "forward", _spy_const_v)
    vae = _FakeFluxVAE()
    pos = torch.randn(1, 8, 2560, dtype=torch.bfloat16)
    neg = torch.randn(1, 8, 2560, dtype=torch.bfloat16)
    img_ref = torch.rand(1, 3, 64, 64, dtype=torch.float32)
    sigs_8 = build_zimage_sigmas(num_steps=8, shift=ZIMAGE_DEFAULT_SHIFT)

    try:
        # S1/S2: euler & res_multistep exact ODE integration (x_0=1.0, v=1e-3, sum(dt)=-1.0 -> 0.999)
        for sched_name in ("euler", "res_multistep", "keep"):
            pipe = zimg_mod.load_zimage_pipeline(
                transformer=x_z, vae=vae, attach_hooks=False, scheduler=sched_name
            )
            cb_dtypes: list[torch.dtype] = []
            seen_calls.clear()
            x0 = torch.ones((1, 16, 8, 8), dtype=torch.float32)
            out = pipe(
                prompt_embeds=pos,
                negative_prompt_embeds=neg,
                latents=x0,
                image=img_ref,
                width=64,
                height=64,
                sigmas=sigs_8,
                guidance_scale=4.0,
                output_type="latent",
                callback_on_step_end=lambda _p, _i, _t, kw: cb_dtypes.append(kw["latents"].dtype),
            )
            assert out.images.dtype == torch.float32
            assert cb_dtypes == [torch.float32] * 8
            assert len(seen_calls) == 16  # 8 steps * CFG (cond + uncond)
            assert all(c["x_dtype"] == torch.float32 for c in seen_calls)
            assert all(c["ctx_dtype"] == torch.bfloat16 for c in seen_calls)
            assert all(c["ref_dtypes"] == [torch.bfloat16] for c in seen_calls)
            err = float((out.images - 0.999).abs().max().item())
            assert err < 1e-5, f"scheduler={sched_name} err={err}"

        # S1/S2: real diffusers.FlowMatchEulerDiscreteScheduler must NOT collapse FP32 latents to BF16 pred dtype
        diffusers_mod = pytest.importorskip("diffusers")
        pipe_df = zimg_mod.load_zimage_pipeline(
            transformer=x_z, vae=vae, attach_hooks=False, scheduler="keep"
        )
        pipe_df.scheduler = diffusers_mod.FlowMatchEulerDiscreteScheduler()
        cb_df: list[torch.dtype] = []
        seen_calls.clear()
        out_df = pipe_df(
            prompt_embeds=pos,
            ref_latents=[torch.randn((1, 16, 8, 8), dtype=torch.bfloat16)],
            latents=torch.ones((1, 16, 8, 8), dtype=torch.float32),
            width=64,
            height=64,
            sigmas=sigs_8,
            guidance_scale=1.0,
            output_type="latent",
            callback_on_step_end=lambda _p, _i, _t, kw: cb_df.append(kw["latents"].dtype),
        )
        assert out_df.images.dtype == torch.float32
        assert cb_df == [torch.float32] * 8
        assert all(c["ref_dtypes"] == [torch.bfloat16] for c in seen_calls)
        assert float((out_df.images - 0.999).abs().max().item()) < 1e-5

        # S1: latents=None and BF16 latents both yield FP32 inter-step & output latents while keeping refs/embeds BF16
        pipe_def = QuantFuncZImagePipeline(transformer=x_z, vae=vae)
        for init_lat in (None, torch.ones((1, 16, 8, 8), dtype=torch.bfloat16)):
            cb_dtypes = []
            seen_calls.clear()
            out_lat = pipe_def(
                prompt_embeds=pos,
                latents=init_lat,
                image=img_ref,
                width=64,
                height=64,
                sigmas=sigs_8,
                guidance_scale=1.0,
                output_type="latent",
                callback_on_step_end=lambda _p, _i, _t, kw: cb_dtypes.append(kw["latents"].dtype),
            )
            assert out_lat.images.dtype == torch.float32
            assert cb_dtypes == [torch.float32] * 8
            assert all(c["ctx_dtype"] == torch.bfloat16 for c in seen_calls)
            assert all(c["ref_dtypes"] == [torch.bfloat16] for c in seen_calls)

        # S2: decode_zimage_latent passes exact (z / 0.3611) + 0.1159 to vae.decode
        decoded_in: list[torch.Tensor] = []

        class _SpyFluxVAE:
            config = SimpleNamespace(scaling_factor=0.3611, shift_factor=0.1159)

            def decode(self, z: torch.Tensor) -> SimpleNamespace:
                decoded_in.append(z.detach().clone())
                return SimpleNamespace(sample=torch.zeros((1, 3, 8, 8), dtype=z.dtype))

        z_probe = torch.linspace(-1.0, 2.0, 16, dtype=torch.float32).reshape(1, 16, 1, 1)
        decode_zimage_latent(_SpyFluxVAE(), z_probe)
        assert len(decoded_in) == 1
        assert torch.allclose(decoded_in[0], (z_probe / 0.3611) + 0.1159, atol=1e-6)

        # S3: fail-closed on non-floating / bool / non-tensor latents, 3D latents, and invalid scheduler
        for bad_lat in (
            torch.zeros((1, 16, 8, 8), dtype=torch.int64),
            torch.zeros((1, 16, 8, 8), dtype=torch.bool),
            "bad",
            [1.0],
        ):
            with pytest.raises(ValueError):
                pipe_def(
                    prompt_embeds=pos,
                    latents=bad_lat,  # type: ignore[arg-type]
                    width=64,
                    height=64,
                    num_inference_steps=2,
                    output_type="latent",
                )
        with pytest.raises(ValueError, match="4D"):
            pipe_def(
                prompt_embeds=pos,
                latents=torch.zeros((16, 8, 8), dtype=torch.float32),
                width=64,
                height=64,
                num_inference_steps=2,
                output_type="latent",
            )
        with pytest.raises(ValueError, match="scheduler"):
            zimg_mod.load_zimage_pipeline(transformer=x_z, attach_hooks=False, scheduler="bad")
    finally:
        x_z.close()


def test_ideogram46_pipeline_fp32_interstep_latents_and_precision(
    fake_v027_lib: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S4: Ideogram 4.6 keeps inter-step latents FP32, cond/refs BF16, matches exact ODE math, and rejects int latents."""
    p_ideo = _write_mini_safetensors(tmp_path / "ideo_fp32.safetensors", _ideo46_tensors())
    x_ideo = QuantFuncIdeogram46Transformer2DModel.from_pretrained(
        p_ideo, lib=fake_v027_lib, api_key=_DUMMY_KEY, torch_dtype=torch.bfloat16
    )

    seen_calls: list[dict[str, Any]] = []

    def _spy_const_v(hidden_states: torch.Tensor, **kw: Any) -> tuple[torch.Tensor]:
        refs = kw.get("ref_latents")
        seen_calls.append(
            {
                "x_dtype": hidden_states.dtype,
                "ctx_dtype": kw["encoder_hidden_states"].dtype,
                "ref_dtypes": [r.dtype for r in refs] if refs is not None else [],
            }
        )
        return (torch.full_like(hidden_states, 1e-3, dtype=torch.bfloat16),)

    monkeypatch.setattr(x_ideo, "forward", _spy_const_v)
    pipe = QuantFuncIdeogram46Pipeline(transformer=x_ideo, vae=_FakeFlux2VAE())
    pos = torch.randn(1, 8, 53248, dtype=torch.bfloat16)
    img_ref = torch.rand(1, 3, 64, 64, dtype=torch.float32)
    sigs_8 = [1.0 - i / 8.0 for i in range(9)]

    try:
        for init_lat in (
            None,
            torch.ones((1, 128, 4, 4), dtype=torch.bfloat16),
            torch.ones((1, 128, 4, 4), dtype=torch.float32),
        ):
            cb_dtypes: list[torch.dtype] = []
            seen_calls.clear()
            out = pipe(
                prompt_embeds=pos,
                latents=init_lat,
                image=img_ref,
                width=64,
                height=64,
                sigmas=sigs_8,
                output_type="latent",
                callback_on_step_end=lambda _p, _i, _t, kw: cb_dtypes.append(kw["latents"].dtype),
            )
            assert out.images.dtype == torch.float32
            assert cb_dtypes == [torch.float32] * 8
            assert all(c["x_dtype"] == torch.float32 for c in seen_calls)
            assert all(c["ctx_dtype"] == torch.bfloat16 for c in seen_calls)
            assert all(c["ref_dtypes"] == [torch.bfloat16] for c in seen_calls)
            if init_lat is not None:
                assert float((out.images - 0.999).abs().max().item()) < 1e-5

        diffusers_mod = pytest.importorskip("diffusers")
        pipe_df = QuantFuncIdeogram46Pipeline(
            transformer=x_ideo, vae=_FakeFlux2VAE(), scheduler=diffusers_mod.FlowMatchEulerDiscreteScheduler()
        )
        cb_df: list[torch.dtype] = []
        out_df = pipe_df(
            prompt_embeds=pos,
            latents=torch.ones((1, 128, 4, 4), dtype=torch.float32),
            width=64,
            height=64,
            sigmas=sigs_8,
            output_type="latent",
            callback_on_step_end=lambda _p, _i, _t, kw: cb_df.append(kw["latents"].dtype),
        )
        assert out_df.images.dtype == torch.float32
        assert cb_df == [torch.float32] * 8
        assert float((out_df.images - 0.999).abs().max().item()) < 1e-5

        for bad_lat in (
            torch.zeros((1, 128, 4, 4), dtype=torch.int64),
            torch.zeros((1, 128, 4, 4), dtype=torch.bool),
            "bad",
            [1.0],
        ):
            with pytest.raises(ValueError):
                pipe(
                    prompt_embeds=pos,
                    latents=bad_lat,  # type: ignore[arg-type]
                    width=64,
                    height=64,
                    num_inference_steps=2,
                    output_type="latent",
                )
    finally:
        pipe.close()


def test_load_optional_vae_single_file_16ch_vs_4ch_and_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """load_optional_vae infers pure topology overrides without polluting SD3/SD/SDXL/dir/Flux2 loads."""
    import inspect
    import json
    import os
    import sys

    from quantfunc.core import checkpoint as ckpt_mod
    from quantfunc.pipelines import _common as common_mod
    from quantfunc.pipelines import zimage as zimage_pipe
    from quantfunc.pipelines._common import _single_file_vae_config_kwargs, load_optional_vae

    def _write_hdr(path: Path, entries: dict[str, Any]) -> Path:
        hdr_map = {k: {"dtype": "BF16", "shape": shp, "data_offsets": [0, 0]} for k, shp in entries.items()}
        raw = json.dumps(hdr_map).encode("utf-8")
        path.write_bytes(len(raw).to_bytes(8, "little") + raw)
        return path

    calls: list[tuple[str, str, dict[str, Any]]] = []

    class _FakeKL:
        @classmethod
        def from_single_file(cls, path: str, **kw: Any) -> Any:
            calls.append(("kl_single", path, dict(kw)))
            return ("kl_single", kw)

        @classmethod
        def from_pretrained(cls, path: str, **kw: Any) -> Any:
            calls.append(("kl_dir", path, dict(kw)))
            return ("kl_dir", kw)

    class _FakeKLFlux2:
        @classmethod
        def from_single_file(cls, path: str, **kw: Any) -> Any:
            calls.append(("f2_single", path, dict(kw)))
            return ("f2_single", kw)

        @classmethod
        def from_pretrained(cls, path: str, **kw: Any) -> Any:
            calls.append(("f2_dir", path, dict(kw)))
            return ("f2_dir", kw)

    monkeypatch.setitem(
        sys.modules,
        "diffusers",
        SimpleNamespace(AutoencoderKL=_FakeKL, AutoencoderKLFlux2=_FakeKLFlux2),
    )

    flux1_overrides = {"scaling_factor": 0.3611, "shift_factor": 0.1159, "sample_size": 1024}

    # 1. Bare load_optional_vae(16-ch without quant_conv) infers ONLY pure topology (NO implicit 0.3611/0.1159/1024!)
    ae16 = _write_hdr(tmp_path / "ae.safetensors", {"encoder.conv_out.weight": [32, 512, 3, 3]})
    load_optional_vae(ae16, torch_dtype=torch.bfloat16, prefer_flux2=False, label="Generic 16ch VAE")
    assert calls[-1] == (
        "kl_single",
        str(ae16),
        {
            "torch_dtype": torch.bfloat16,
            "latent_channels": 16,
            "use_quant_conv": False,
            "use_post_quant_conv": False,
        },
    )

    # 2. Explicit single_file_config_overrides merges on 16-ch without quant_conv (explicit wins on conflict)
    load_optional_vae(
        ae16,
        torch_dtype=torch.bfloat16,
        prefer_flux2=False,
        single_file_config_overrides={**flux1_overrides, "sample_size": 512},
    )
    assert calls[-1] == (
        "kl_single",
        str(ae16),
        {
            "torch_dtype": torch.bfloat16,
            "latent_channels": 16,
            "use_quant_conv": False,
            "use_post_quant_conv": False,
            "scaling_factor": 0.3611,
            "shift_factor": 0.1159,
            "sample_size": 512,
        },
    )

    # 3. zimage.load_zimage_pipeline explicitly forwards FLUX.1/Z-Image overrides for single-file 16-ch ae.safetensors
    zimage_pipe.load_zimage_pipeline(
        None,
        transformer=SimpleNamespace(),
        vae_path=ae16,
        text_encoder=SimpleNamespace(),
        tokenizer=SimpleNamespace(),
        torch_dtype=torch.bfloat16,
        attach_hooks=False,
        scheduler="keep",
    )
    assert calls[-1] == (
        "kl_single",
        str(ae16),
        {
            "torch_dtype": torch.bfloat16,
            "latent_channels": 16,
            "use_quant_conv": False,
            "use_post_quant_conv": False,
            "scaling_factor": 0.3611,
            "shift_factor": 0.1159,
            "sample_size": 1024,
        },
    )

    # 4. Prefixed 16-ch single-file VAEs without quant_conv (first_stage_model. and vae.) — full dict assertions
    for fname, key in (
        ("ae_pfx.safetensors", "first_stage_model.encoder.conv_out.weight"),
        ("ae_vae_pfx.safetensors", "vae.encoder.conv_out.weight"),
    ):
        fp = _write_hdr(tmp_path / fname, {key: [32, 512, 3, 3]})
        load_optional_vae(fp, torch_dtype=None, prefer_flux2=False)
        assert calls[-1] == (
            "kl_single",
            str(fp),
            {"latent_channels": 16, "use_quant_conv": False, "use_post_quant_conv": False},
        )

    # 5. 16-ch WITH quant_conv.weight OR post_quant_conv.weight-only keeps quant_conv enabled & ignores flux1 overrides
    ae16_qc = _write_hdr(
        tmp_path / "ae_16ch_with_quant_conv.safetensors",
        {"encoder.conv_out.weight": [32, 512, 3, 3], "quant_conv.weight": [32, 32, 1, 1]},
    )
    load_optional_vae(ae16_qc, torch_dtype=torch.float16, prefer_flux2=False, single_file_config_overrides=flux1_overrides)
    assert calls[-1] == ("kl_single", str(ae16_qc), {"torch_dtype": torch.float16, "latent_channels": 16})

    ae16_pqc = _write_hdr(
        tmp_path / "ae_16ch_post_quant_only.safetensors",
        {"vae.encoder.conv_out.weight": [32, 512, 3, 3], "vae.post_quant_conv.weight": [16, 16, 1, 1]},
    )
    load_optional_vae(ae16_pqc, torch_dtype=torch.float16, prefer_flux2=False, single_file_config_overrides=flux1_overrides)
    assert calls[-1] == ("kl_single", str(ae16_pqc), {"torch_dtype": torch.float16, "latent_channels": 16})

    # 6. 4-ch SD/SDXL & 32-ch single-file VAEs -> ZERO extra overrides even if single_file_config_overrides is supplied
    ae4 = _write_hdr(tmp_path / "sdxl_vae.safetensors", {"encoder.conv_out.weight": [8, 512, 3, 3]})
    load_optional_vae(ae4, torch_dtype=torch.float16, prefer_flux2=False, single_file_config_overrides=flux1_overrides)
    assert calls[-1] == ("kl_single", str(ae4), {"torch_dtype": torch.float16})
    ae32 = _write_hdr(tmp_path / "vae32.safetensors", {"encoder.conv_out.weight": [64, 512, 3, 3]})
    load_optional_vae(ae32, torch_dtype=torch.bfloat16, prefer_flux2=False, single_file_config_overrides=flux1_overrides)
    assert calls[-1] == ("kl_single", str(ae32), {"torch_dtype": torch.bfloat16})

    # 7. Malformed shapes & empty {} header -> {}
    for idx, bad_shape in enumerate(
        ([], [32, 512], [33, 512, 3, 3], [0, 512, 3, 3], [-32, 512, 3, 3], [True, 512, 3, 3], [32.0, 512, 3, 3])
    ):
        bp = _write_hdr(tmp_path / f"bad_shp_{idx}.safetensors", {"encoder.conv_out.weight": bad_shape})
        assert _single_file_vae_config_kwargs(bp) == {}, bad_shape
    empty_st = _write_hdr(tmp_path / "empty.safetensors", {})
    assert _single_file_vae_config_kwargs(empty_st) == {}

    # 8. Non-safetensors single file, corrupt safetensors, and OSError/PermissionError -> {}
    ae_pt = tmp_path / "vae.pt"
    ae_pt.write_bytes(b"pt")
    load_optional_vae(ae_pt, torch_dtype=None, prefer_flux2=False)
    assert calls[-1] == ("kl_single", str(ae_pt), {})
    ae_bad = tmp_path / "bad.safetensors"
    ae_bad.write_bytes(b"bad")
    load_optional_vae(ae_bad, torch_dtype=None, prefer_flux2=False)
    assert calls[-1] == ("kl_single", str(ae_bad), {})
    with monkeypatch.context() as mp:
        mp.setattr(
            ckpt_mod,
            "sniff_safetensors_header",
            lambda *_a, **_kw: (_ for _ in ()).throw(PermissionError("denied")),
        )
        assert _single_file_vae_config_kwargs(ae16) == {}

    # 9. Extensionless HF Hub blob & symlink ae.safetensors -> blobs/<sha256> both sniff cleanly
    blobs_dir = tmp_path / "blobs"
    blobs_dir.mkdir()
    extless_blob = _write_hdr(blobs_dir / "a1b2c3d4e5f6", {"encoder.conv_out.weight": [32, 512, 3, 3]})
    load_optional_vae(extless_blob, torch_dtype=torch.bfloat16, prefer_flux2=False)
    assert calls[-1] == (
        "kl_single",
        str(extless_blob),
        {
            "torch_dtype": torch.bfloat16,
            "latent_channels": 16,
            "use_quant_conv": False,
            "use_post_quant_conv": False,
        },
    )
    snap_link = tmp_path / "ae_link.safetensors"
    os.symlink(extless_blob, snap_link)
    load_optional_vae(snap_link, torch_dtype=torch.bfloat16, prefer_flux2=False)
    assert calls[-1] == (
        "kl_single",
        str(snap_link),
        {
            "torch_dtype": torch.bfloat16,
            "latent_channels": 16,
            "use_quant_conv": False,
            "use_post_quant_conv": False,
        },
    )

    # 10. prefer_flux2=True with AutoencoderKLFlux2 present & directory load -> untouched
    load_optional_vae(ae16, torch_dtype=torch.bfloat16, prefer_flux2=True, single_file_config_overrides=flux1_overrides)
    assert calls[-1] == ("f2_single", str(ae16), {"torch_dtype": torch.bfloat16})
    vae_dir = tmp_path / "vae_dir"
    vae_dir.mkdir()
    load_optional_vae(vae_dir, torch_dtype=torch.bfloat16, prefer_flux2=False, single_file_config_overrides=flux1_overrides)
    assert calls[-1] == ("kl_dir", str(vae_dir), {"torch_dtype": torch.bfloat16})

    # 11. Missing path -> FileNotFoundError
    with pytest.raises(FileNotFoundError):
        load_optional_vae(tmp_path / "nonexistent.safetensors", torch_dtype=None, prefer_flux2=False)

    # 12. Real source mutation probes
    fn_src = inspect.getsource(_single_file_vae_config_kwargs)
    mut_ns: dict[str, Any] = dict(common_mod.__dict__)
    # (a) Emptying helper drops latent_channels=16 on 16-ch ae.safetensors
    exec(compile("def _single_file_vae_config_kwargs(vp):\n    return {}\n", "<mut_empty>", "exec"), mut_ns)
    assert mut_ns["_single_file_vae_config_kwargs"](ae16) == {}
    assert _single_file_vae_config_kwargs(ae16)["latent_channels"] == 16
    # (b) Removing latent_ch == 16 guard mis-injects latent_channels=16 on 4-ch SD/SDXL VAE
    guard = "if latent_ch != _SINGLE_FILE_16CH_LATENTS:"
    assert fn_src.count(guard) == 1
    mut_src = fn_src.replace(guard, "if False:", 1)
    exec(compile(mut_src, "<mut_no_ch16>", "exec"), mut_ns)
    assert mut_ns["_single_file_vae_config_kwargs"](ae4)["latent_channels"] == 16
    assert _single_file_vae_config_kwargs(ae4) == {}



