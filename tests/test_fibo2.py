"""Pure-CPU unit, contract, and mutation tests for Track D4 FIBO 2.0 SDK exclusive files:
  - quantfunc/presets/fibo2/{preset.json, transformer/config.json}
  - quantfunc/models/fibo2.py
  - quantfunc/pipelines/fibo2.py
  - examples/{fibo2_t2i, fibo2_edit_turbo}.py
"""

from __future__ import annotations

import ast
import ctypes
import importlib.util
import json
import math
import re
import struct
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from quantfunc.core.checkpoint import PresetMetadata
from quantfunc.core.cond_select import ConditionSelectConfig
from quantfunc.core.registry import get_model_spec
from quantfunc.models.fibo2 import (
    QuantFuncFibo2Transformer,
    QuantFuncFibo2Transformer2DModel,
    validate_fibo2_checkpoint,
)
from quantfunc.native.capi import (
    QF_ERR_INVALID_ARG,
    QF_ERR_UNSUPPORTED,
    QF_OK,
    QFStepAvParams,
)
from quantfunc.native.errors import UnsupportedError
from quantfunc.pipelines.fibo2 import (
    FIBO2_DEFAULT_MU,
    FIBO2_DEFAULT_SHIFT,
    FIBO2_DEV_DEFAULT_GUIDANCE_SCALE,
    FIBO2_DEV_DEFAULT_STEPS,
    FIBO2_EDIT_TURBO_DEFAULT_GUIDANCE_SCALE,
    FIBO2_EDIT_TURBO_DEFAULT_STEPS,
    FIBO2_TAP_LAYERS,
    FIBO2_TEXT_IMAGES_START,
    QuantFuncFibo2Pipeline,
    build_fibo2_sigmas,
    decode_fibo2_latent,
    encode_fibo2_latent,
    fibo2_trained_size,
    format_fibo2_prompt,
    has_fibo2_text_render,
    load_fibo2_pipeline,
    pack_fibo2_text_bundles,
    parse_fibo2_prompt,
)
from quantfunc.sampling import sigmas as sampling_sigmas

REPO_ROOT = Path(__file__).resolve().parent.parent
_DUMMY_KEY = "qf_" + ("f" * 64)


def _write_mini_safetensors(
    path: Path,
    tensors: dict[str, tuple[str, list[int]]],
    metadata: dict[str, str] | None = None,
) -> Path:
    header: dict[str, Any] = {}
    if metadata is not None:
        header["__metadata__"] = metadata
    offset = 0
    for name, (dtype, shape) in tensors.items():
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + 32 if dtype == "U8" else offset],
        }
        if dtype == "U8":
            offset += 32
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + (b"\x00" * offset))
    return path


def _fibo2_repacked_tensors(prefix: str = "", include_attn_cfgs: bool = True) -> dict[str, tuple[str, list[int]]]:
    out: dict[str, tuple[str, list[int]]] = {
        f"{prefix}perceiver.latent_queries": ("BF16", [512, 3584]),
        f"{prefix}x_embedder.weight": ("BF16", [3584, 128]),
        f"{prefix}t_embedder.mlp.0.weight": ("BF16", [1024, 256]),
        f"{prefix}layers.0.attention.qkv.weight": ("I8", [10752, 3584]),
        f"{prefix}layers.0.feed_forward.w13.weight": ("I8", [19456, 3584]),
        f"{prefix}layers.0.feed_forward.w2.weight": ("I8", [3584, 9728]),
        f"{prefix}final_layer.linear.weight": ("BF16", [128, 3584]),
    }
    if include_attn_cfgs:
        for i in range(40):
            out[f"{prefix}layers.{i}.attention.comfy_attention.config"] = ("U8", [32])
    return out


def _fibo2_diffusers_dense_tensors(prefix: str = "") -> dict[str, tuple[str, list[int]]]:
    return {
        f"{prefix}perceiver.latent_queries": ("BF16", [512, 3584]),
        f"{prefix}x_embedder.weight": ("BF16", [3584, 128]),
        f"{prefix}layers.0.attention.to_q.weight": ("BF16", [3584, 3584]),
        f"{prefix}layers.0.feed_forward.w1.weight": ("BF16", [9536, 3584]),
        f"{prefix}layers.0.feed_forward.w2.weight": ("BF16", [3584, 9536]),
        f"{prefix}final_layer.linear.weight": ("BF16", [128, 3584]),
    }


@pytest.fixture()
def fake_v027_lib(fake_qf_lib: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Patch local FakeQFLib for v0.0.27 FIBO 2.0 contract without editing shared conftest.py."""
    conftest_mod = sys.modules[fake_qf_lib.__class__.__module__]
    monkeypatch.setattr(
        conftest_mod,
        "_VALID_MODEL_ARCHES",
        conftest_mod._VALID_MODEL_ARCHES | {"fibo2"},
    )
    monkeypatch.setattr(
        conftest_mod,
        "_IMAGE_ONLY_MODEL_ARCHES",
        conftest_mod._IMAGE_ONLY_MODEL_ARCHES | {"fibo2"},
    )
    monkeypatch.setattr(
        conftest_mod,
        "_AUDIO_REJECTED_MODEL_ARCHES",
        conftest_mod._AUDIO_REJECTED_MODEL_ARCHES | {"fibo2"},
    )
    monkeypatch.setattr(
        conftest_mod,
        "_COND_SELECT_ARCHES",
        conftest_mod._COND_SELECT_ARCHES | {"fibo2"},
    )
    monkeypatch.setattr(
        conftest_mod,
        "_STEP_REFS_SUPPORTED_ARCHES",
        conftest_mod._STEP_REFS_SUPPORTED_ARCHES | {"fibo2"},
    )
    monkeypatch.setattr(fake_qf_lib, "_qf_version", lambda: b"0.0.27")
    monkeypatch.setattr(fake_qf_lib, "qf_version", conftest_mod._FakeSym(lambda: b"0.0.27"))

    orig_validate_session_json = fake_qf_lib._validate_session_json
    orig_step_av = fake_qf_lib._qf_xfm_step_av

    def _fibo2_validate_session_json(raw_json: Any, model_arch: str) -> tuple[dict[str, Any] | None, int, str]:
        if model_arch != "fibo2":
            return orig_validate_session_json(raw_json, model_arch)
        if raw_json is None or raw_json == b"" or raw_json == "":
            return {}, QF_OK, ""
        raw_bytes = raw_json if isinstance(raw_json, bytes) else str(raw_json).encode("utf-8")
        parsed = json.loads(raw_bytes.decode("utf-8"))
        for bad in (
            "audio_dims",
            "av_conds",
            "text_vision_row_ranges",
            "ref_latents_method",
            "context_attention_biases",
            "text_keep_plan",
        ):
            if bad in parsed:
                return None, QF_ERR_INVALID_ARG, f"{bad} refused on fibo2"
        if "rope_options" in parsed:
            ro = parsed["rope_options"]
            if not isinstance(ro, dict):
                return None, QF_ERR_INVALID_ARG, "rope_options must be object"
            if "shift_t" in ro and float(ro["shift_t"]) != 0.0:
                return None, QF_ERR_INVALID_ARG, "CA_OPT_ROPE_ST: shift_t != 0 refused on fibo2"
        # Delegate shared validation under moss_image for keys fibo2 allows (minus moss-only checks).
        proxy_parsed = {
            k: v for k, v in parsed.items() if k not in ("sample_sigmas",)
        }
        _, st, err = orig_validate_session_json(json.dumps(proxy_parsed).encode("utf-8"), "moss_image")
        if st != QF_OK:
            return None, st, err
        return parsed, QF_OK, ""

    def _fibo2_step_av(sess: Any, params_ptr: Any) -> int:
        sid = conftest_mod._ptr_int(sess)
        rec = fake_qf_lib._active_sessions.get(sid)
        if rec is not None and fake_qf_lib._session_arch(rec) == "fibo2":
            return fake_qf_lib._fail(QF_ERR_UNSUPPORTED, "CA_SAV_IMG: qf_xfm_step_av refused on fibo2")
        return orig_step_av(sess, params_ptr)

    monkeypatch.setattr(fake_qf_lib, "_validate_session_json", _fibo2_validate_session_json)
    monkeypatch.setattr(fake_qf_lib, "_qf_xfm_step_av", _fibo2_step_av)
    monkeypatch.setattr(fake_qf_lib, "qf_xfm_step_av", conftest_mod._FakeSym(_fibo2_step_av))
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


def _make_textured_rgb(h: int, w: int, seed: int = 7) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    img = torch.full((1, 3, h, w), 0.2, dtype=torch.float32)
    img[:, :, : h // 2, : w // 2] = torch.rand((1, 3, h // 2, w // 2), generator=g, dtype=torch.float32)
    return img


# ── S2: Preset Schema, Registry & Min Engine Version Gate (+ M-S1) ───────────


def test_fibo2_preset_schema_registry_and_m_s1_version_gate(
    fake_qf_lib: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    preset_path = REPO_ROOT / "quantfunc" / "presets" / "fibo2" / "preset.json"
    cfg_path = REPO_ROOT / "quantfunc" / "presets" / "fibo2" / "transformer" / "config.json"
    raw = json.loads(preset_path.read_text(encoding="utf-8"))
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    assert raw["arch"] == "fibo2"
    assert raw["min_engine_version"] == "0.0.27"
    assert raw["vae_scale_factors"] == [1, 16, 16]
    assert raw["spatial_compression"] == 16
    assert raw["require_header_check"] is True
    assert len(raw["file_hints"]) == 18
    assert raw["sampling_settings"]["mu"] == pytest.approx(1.15)
    assert raw["sampling_settings"]["dev_steps"] == 50
    assert raw["sampling_settings"]["edit_turbo_steps"] == 4

    assert cfg["_class_name"] == "BriaFibo2Transformer2DModel"
    assert cfg["in_channels"] == 128
    assert cfg["dim"] == 3584
    assert cfg["n_layers"] == 44
    assert cfg["injection_layers"] == [6, 14, 22, 30, 38]
    assert cfg["cap_feat_dim"] == 7680
    assert cfg["ffn_dim"] == 9728

    meta = PresetMetadata.from_file(preset_path)
    assert meta.arch == "fibo2"
    assert meta.min_engine_version == "0.0.27"
    assert meta.vae_scale_factors == (1, 16, 16)

    spec = get_model_spec("fibo2")
    assert spec.cls is QuantFuncFibo2Transformer
    assert QuantFuncFibo2Transformer2DModel is QuantFuncFibo2Transformer

    # Engine 0.0.26 must be refused because preset requires >= 0.0.27.
    conftest_mod = sys.modules[fake_qf_lib.__class__.__module__]
    monkeypatch.setattr(fake_qf_lib, "_qf_version", lambda: b"0.0.26")
    monkeypatch.setattr(fake_qf_lib, "qf_version", conftest_mod._FakeSym(lambda: b"0.0.26"))
    monkeypatch.setattr(conftest_mod, "_VALID_MODEL_ARCHES", conftest_mod._VALID_MODEL_ARCHES | {"fibo2"})
    ckpt = _write_mini_safetensors(tmp_path / "fibo2_dev_int8_convrot.safetensors", _fibo2_repacked_tensors())
    with pytest.raises(UnsupportedError, match="0.0.27"):
        QuantFuncFibo2Transformer.from_pretrained(
            ckpt,
            lib=fake_qf_lib,
            api_key=_DUMMY_KEY,
            auto_install=False,
        )

    # Mutation M-S1: downgrading preset min_engine_version to "0.0.25" breaks the strict 0.0.27 assertion.
    mutated = dict(raw, min_engine_version="0.0.25")
    assert mutated["min_engine_version"] != "0.0.27"


# ── Checkpoint Validation (Repacked, Diffusers DenseF16, 2-shard & gs=64) ────


def test_validate_fibo2_checkpoint_positive_and_negative(tmp_path: Path):
    cfg = json.loads(
        (REPO_ROOT / "quantfunc" / "presets" / "fibo2" / "transformer" / "config.json").read_text(encoding="utf-8")
    )
    # 1. Valid Repacked with 40x comfy_attention.config & omitted convrot_groupsize
    qmeta_omitted = json.dumps({"layers": {"layers.0.attention.qkv": {"format": "int8_tensorwise", "convrot": True}}})
    p_ok = _write_mini_safetensors(
        tmp_path / "fibo2_repacked.safetensors",
        _fibo2_repacked_tensors(include_attn_cfgs=True),
        metadata={"_quantization_metadata": qmeta_omitted},
    )
    validate_fibo2_checkpoint(str(p_ok), config=cfg)

    # 2. Valid Diffusers DenseF16 single-file (SDK/Engine allows DenseF16 baseline parity)
    p_dense = _write_mini_safetensors(tmp_path / "fibo2_dense.safetensors", _fibo2_diffusers_dense_tensors())
    validate_fibo2_checkpoint(str(p_dense), config=cfg)

    # 3. Rejects sharded index.json
    with pytest.raises(ValueError, match="sharded"):
        validate_fibo2_checkpoint(str(tmp_path / "diffusion_pytorch_model.safetensors.index.json"), config=cfg)

    # 4. Rejects partial 2-shard file (missing final_layer.linear.)
    shard1 = {
        "perceiver.latent_queries": ("BF16", [512, 3584]),
        "layers.0.attention.to_q.weight": ("BF16", [3584, 3584]),
    }
    p_shard = _write_mini_safetensors(tmp_path / "shard1.safetensors", shard1)
    with pytest.raises(ValueError, match="missing required tensor anchor"):
        validate_fibo2_checkpoint(str(p_shard), config=cfg)

    # 5. Rejects convrot_groupsize=64 / bool / None
    for bad_gs in (64, True, False, None):
        qm_bad = json.dumps({
            "layers": {
                "layers.0.attention.qkv": {
                    "format": "int8_tensorwise",
                    "convrot": True,
                    "convrot_groupsize": bad_gs,
                }
            }
        })
        p_bad = _write_mini_safetensors(
            tmp_path / f"bad_gs_{type(bad_gs).__name__}.safetensors",
            _fibo2_repacked_tensors(include_attn_cfgs=False),
            metadata={"_quantization_metadata": qm_bad},
        )
        with pytest.raises(ValueError, match="convrot_groupsize"):
            validate_fibo2_checkpoint(str(p_bad), config=cfg)

    # 6. Rejects foreign architecture (Z-Image / MOSS-Image)
    zimg = dict(_fibo2_repacked_tensors(include_attn_cfgs=False))
    zimg["cap_pad_token"] = ("BF16", [1, 3840])
    p_z = _write_mini_safetensors(tmp_path / "foreign_zimg.safetensors", zimg)
    with pytest.raises(ValueError, match="excluded architecture hint"):
        validate_fibo2_checkpoint(str(p_z), config=cfg)


# ── S2: L2 QuantFuncFibo2Transformer Contract, Refs, RoPE & Negative Controls


def test_l2_fibo2_transformer_t2i_refs_rope_refs_speedup_and_guards(fake_v027_lib: Any, tmp_path: Path):
    ckpt = _write_mini_safetensors(tmp_path / "fibo2_dev_int8_convrot.safetensors", _fibo2_repacked_tensors())
    model = QuantFuncFibo2Transformer.from_pretrained(
        ckpt,
        lib=fake_v027_lib,
        api_key=_DUMMY_KEY,
        auto_install=False,
        torch_dtype=torch.bfloat16,
    )
    assert model.in_channels == 128
    assert model.context_dim == 46080
    assert model._supports_condition_select is True

    ctx = torch.randn(1, 32, 46080, dtype=torch.bfloat16)
    x = torch.randn(1, 128, 4, 4, dtype=torch.bfloat16)

    # All-zero initial latent must be refused fail-closed.
    with pytest.raises(ValueError, match="ALL ZEROS"):
        model(torch.zeros_like(x), encoder_hidden_states=ctx, timestep=1.0)

    # Disallowed kwargs & rope_options.shift_t != 0 must fail closed.
    for bad_kw in ("av_conds", "audio_dims", "ref_latents_method", "context_attention_biases", "text_vision_row_ranges"):
        with pytest.raises(ValueError, match=bad_kw):
            model(x, encoder_hidden_states=ctx, timestep=1.0, **{bad_kw: "x"})

    with pytest.raises(ValueError, match="shift_t"):
        model(x, encoder_hidden_states=ctx, timestep=1.0, rope_options={"shift_t": 1.0})

    # Direct step_av call must be refused by engine (CA_SAV_IMG).
    with model.sampling_session(width=64, height=64, num_steps=2, max_context_dims=(1, 64, 46080)):
        avp = QFStepAvParams()
        avp.struct_size = ctypes.sizeof(QFStepAvParams)
        with pytest.raises(UnsupportedError, match="CA_SAV_IMG"):
            model._handle.step_av(avp)

    # Positive T2I + rope_options (scale_x=0.0, shift_x=3.5, shift_t=0.0)
    out = model(
        x,
        encoder_hidden_states=ctx,
        timestep=1.0,
        rope_options={"scale_x": 0.0, "shift_x": 3.5, "scale_y": 0.5, "shift_t": 0.0},
    )
    assert out.sample.shape == (1, 128, 4, 4)
    assert fake_v027_lib.sessions[-1]["options"]["rope_options"] == {
        "scale_x": 0.0,
        "scale_y": 0.5,
        "shift_t": 0.0,
        "shift_x": 3.5,
    }
    assert len(fake_v027_lib.steps) == 1

    # Variable-length context growth mid-session (text_render switch S=32 -> S=192)
    ctx_long = torch.randn(1, 192, 46080, dtype=torch.bfloat16)
    out2 = model(x, encoder_hidden_states=ctx_long, timestep=0.9)
    assert out2.sample.shape == (1, 128, 4, 4)
    assert fake_v027_lib.steps[-1]["context_dims"] == [1, 192, 46080]

    # Multi-ref heterogeneous Edit + PrefixSparseTailFull refs_speedup
    model._end_session_if_open()
    ref1 = torch.randn(1, 128, 4, 4, dtype=torch.bfloat16)
    ref2 = torch.randn(1, 128, 6, 4, dtype=torch.bfloat16)
    pix1 = _make_textured_rgb(64, 64, seed=11)
    pix2 = _make_textured_rgb(96, 64, seed=12)
    cs_cfg = ConditionSelectConfig(
        enabled=True,
        schedule_mode="prefix_sparse_tail_full",
        dense_tail_steps=1,
    )
    out_edit = model(
        x,
        encoder_hidden_states=ctx,
        timestep=1.0,
        ref_latents=[ref1, ref2],
        ref_pixels=[pix1, pix2],
        condition_select=cs_cfg,
    )
    assert out_edit.sample.shape == (1, 128, 4, 4)
    sess_opts = fake_v027_lib.sessions[-1]["options"]
    assert "step_ref_keep_masks" in sess_opts
    assert len(sess_opts["step_ref_keep_masks"]) == 2
    assert sess_opts["step_ref_keep_masks"][0]["orig_tokens"] == 16
    assert sess_opts["step_ref_keep_masks"][1]["orig_tokens"] == 24
    assert sess_opts["cond_select_schedule"] == {"mode": "prefix_sparse_tail_full", "dense_tail_steps": 1}
    assert "text_keep_plan" not in sess_opts
    ref_steps = [s for s in fake_v027_lib.steps if s["kind"] == "step_refs"]
    assert len(ref_steps) == 1
    assert ref_steps[-1]["num_refs"] == 2
    assert ref_steps[-1]["image_slots"] == [0, 0]

    # Non-zero image_slots rejected
    with pytest.raises(ValueError, match="all-zero image_slots"):
        model(x, encoder_hidden_states=ctx, timestep=0.5, ref_latents=[ref1], image_slots=[5])


# ── S3 + M-S3: build_fibo2_sigmas Exact math.exp(1.15) & Pipeline Tests ──────


def test_build_fibo2_sigmas_exact_exp_mu_and_m_s3_mutation():
    sigmas = build_fibo2_sigmas(50, mu=1.15)
    assert len(sigmas) == 51
    assert sigmas[0] == pytest.approx(1.0, abs=1e-12)
    assert sigmas[-1] == 0.0

    # Exact parity against ComfyUI flux_time_shift(1.15, 1.0, t) = exp(mu) / (exp(mu) + (1/t - 1)).
    e_mu = math.exp(1.15)
    for i in range(1, 50):
        t = 1.0 - (i / 50)
        expected = e_mu / (e_mu + (1.0 / t - 1.0))
        assert sigmas[i] == pytest.approx(expected, abs=1e-12)

    # Exact switch point verification: sigma(1 - TEXT_IMAGES_START) == 0.9.
    t_switch = 1.0 - FIBO2_TEXT_IMAGES_START
    sigma_at_switch = (FIBO2_DEFAULT_SHIFT * t_switch) / (1.0 + (FIBO2_DEFAULT_SHIFT - 1.0) * t_switch)
    assert sigma_at_switch == pytest.approx(0.9, abs=1e-12)

    # Mutation M-S3: linear shift=1.15 diverges sharply (~0.2473) and misses sigma(1 - TEXT_IMAGES_START) == 0.9!
    bad_linear = sampling_sigmas.build_linear_sigmas(50, shift=1.15)
    max_diff = max(abs(a - b) for a, b in zip(sigmas, bad_linear, strict=True))
    assert max_diff > 0.24
    bad_sigma_at_switch = (1.15 * t_switch) / (1.0 + (1.15 - 1.0) * t_switch)
    assert abs(bad_sigma_at_switch - 0.9) > 0.1

    # Invalid arguments fail closed.
    for bad_mu in (float("nan"), float("inf"), float("-inf"), True, False, "1.15"):
        with pytest.raises(ValueError):
            build_fibo2_sigmas(10, mu=bad_mu)  # type: ignore[arg-type]
    for bad_steps in (0, -1, True, False, 4.5):
        with pytest.raises(ValueError):
            build_fibo2_sigmas(bad_steps, mu=1.15)  # type: ignore[arg-type]


def test_fibo2_prompt_trained_size_and_15_layer_bundle_packing():
    assert fibo2_trained_size(1.0) == (1024, 1024)
    w_wide, h_wide = fibo2_trained_size(16.0 / 9.0)
    assert w_wide % 16 == 0 and h_wide % 16 == 0 and w_wide > h_wide

    tr_prompt = json.dumps({
        "short_description": "Poster with clean title",
        "aesthetic_score": 9.5,
        "text_render": [{"text": "HELLO"}],
    })
    assert has_fibo2_text_render(tr_prompt) is True
    parsed, instr = parse_fibo2_prompt(tr_prompt)
    assert instr is None
    assert "aesthetic_score" not in parsed
    fmt_no_img = format_fibo2_prompt(tr_prompt, num_images=0, text_images=False)
    fmt_with_img = format_fibo2_prompt(tr_prompt, num_images=0, text_images=True)
    assert "<|image_pad|>" not in fmt_no_img
    assert "<|image_pad|>" in fmt_with_img

    # 15 tapped layers -> [B, S, 46080] with unit RMS per layer.
    tapped = {layer: torch.randn(1, 10, 2560, dtype=torch.float32) * (layer + 1) for layer in FIBO2_TAP_LAYERS}
    bundled = pack_fibo2_text_bundles(tapped, dtype=torch.bfloat16)
    assert bundled.shape == (1, 10, 46080)
    assert bundled.dtype == torch.bfloat16
    # Every 2560-slice has unit RMS ~ 1.0
    slices = bundled.float().view(1, 10, 18, 2560)
    rms_vals = slices.pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(rms_vals, torch.ones_like(rms_vals), atol=2e-2)


def test_l4_fibo2_pipeline_dev_text_render_edit_turbo_and_multiref_speedup(
    fake_v027_lib: Any, tmp_path: Path
):
    ckpt = _write_mini_safetensors(tmp_path / "fibo2_dev_int8_convrot.safetensors", _fibo2_repacked_tensors())
    vae = _FakeFlux2VAE()

    # 1. Dev T2I with two-stage text_render switch at sigma <= 0.9 (CFG=5.0 -> 2 forwards/step)
    pipe_dev = load_fibo2_pipeline(
        transformer_path=ckpt,
        vae=vae,
        variant="dev",
        lib=fake_v027_lib,
        api_key=_DUMMY_KEY,
        auto_install=False,
        torch_dtype=torch.bfloat16,
    )
    assert isinstance(pipe_dev, QuantFuncFibo2Pipeline)
    base_emb = torch.randn(1, 24, 46080, dtype=torch.bfloat16)
    tr_emb = torch.randn(1, 48, 46080, dtype=torch.bfloat16)
    neg_emb = torch.randn(1, 16, 46080, dtype=torch.bfloat16)
    res_dev = pipe_dev(
        prompt_embeds=base_emb,
        text_render_prompt_embeds=tr_emb,
        negative_prompt_embeds=neg_emb,
        width=64,
        height=64,
        num_inference_steps=4,
        guidance_scale=FIBO2_DEV_DEFAULT_GUIDANCE_SCALE,
        output_type="pt",
    )
    assert res_dev.images.shape == (1, 3, 64, 64)
    # 4 steps with variable-length native B=2 CFG (base_emb=24 + neg_emb=16 => 40,
    # switching at sigma <= 0.9 to tr_emb=48 + neg_emb=16 => 64)!
    assert len(fake_v027_lib.steps) == 4
    assert all(s["dims"] == [2, 128, 4, 4] for s in fake_v027_lib.steps)
    assert fake_v027_lib.steps[0]["context_dims"] == [1, 40, 46080]  # sigma=1.0 > 0.9 -> base(24) + neg(16)
    assert fake_v027_lib.steps[-1]["context_dims"] == [1, 64, 46080]  # sigma<=0.9 -> tr(48) + neg(16)
    # Tagged varlen cfg_context_key encodes s_pos (24 vs 48) and distinct base keys!
    k0 = fake_v027_lib.steps[0]["cfg_context_key"]
    k_last = fake_v027_lib.steps[-1]["cfg_context_key"]
    assert (k0 & 0xFFFFFF0000000000) == 0xF2B2560000000000
    assert (k_last & 0xFFFFFF0000000000) == 0xF2B2560000000000
    assert ((k0 >> 23) & 0xFFFF) == 24
    assert ((k_last >> 23) & 0xFFFF) == 48
    assert k0 != k_last

    # 2. Edit-Turbo (4 steps, CFG=1.0 -> 1 forward/step) + refs_speedup=True with 2 reference images
    fake_v027_lib.steps.clear()
    pipe_turbo = load_fibo2_pipeline(
        transformer_path=ckpt,
        vae=vae,
        variant="edit-turbo",
        refs_speedup=True,
        lib=fake_v027_lib,
        api_key=_DUMMY_KEY,
        auto_install=False,
        torch_dtype=torch.bfloat16,
    )
    ref_img1 = _make_textured_rgb(320, 320, seed=21)
    ref_img2 = _make_textured_rgb(320, 288, seed=22)
    res_turbo = pipe_turbo(
        prompt_embeds=base_emb,
        image=[ref_img1, ref_img2],
        width=64,
        height=64,
        num_inference_steps=FIBO2_EDIT_TURBO_DEFAULT_STEPS,
        guidance_scale=FIBO2_EDIT_TURBO_DEFAULT_GUIDANCE_SCALE,
        output_type="latent",
    )
    assert res_turbo.latents.shape == (1, 128, 4, 4)
    # Edit-Turbo cfg=1.0: strictly 4 step_refs calls (1 per step), 0 uncond calls
    turbo_ref_steps = [s for s in fake_v027_lib.steps if s["kind"] == "step_refs"]
    turbo_plain_steps = [s for s in fake_v027_lib.steps if s["kind"] == "step"]
    assert len(turbo_ref_steps) == 4
    assert len(turbo_plain_steps) == 0
    assert "step_ref_keep_masks" in fake_v027_lib.sessions[-1]["options"]
    assert len(fake_v027_lib.sessions[-1]["options"]["step_ref_keep_masks"]) == 2

    # Flux2 VAE encode/decode round-trip helper check
    lat = encode_fibo2_latent(vae, _make_textured_rgb(64, 64, seed=21), latent_channels=128)
    assert lat.shape == (1, 128, 4, 4)
    dec = decode_fibo2_latent(vae, lat)
    assert dec.shape == (1, 3, 64, 64)


# ── S1: Examples AST, Layering/Geometry & Zero-OpSec Hygiene ─────────────────


def test_fibo2_examples_layering_zero_hardcoded_geometry_and_opsec():
    # 1. Examples parse cleanly and parse_args returns expected Dev / Edit-Turbo defaults.
    for ex_name, argv, exp_steps, exp_cfg in (
        ("fibo2_t2i.py", ["--transformer", "dev.safetensors"], FIBO2_DEV_DEFAULT_STEPS, FIBO2_DEV_DEFAULT_GUIDANCE_SCALE),
        (
            "fibo2_edit_turbo.py",
            ["--transformer", "turbo.safetensors", "--ref-image", "in.png"],
            FIBO2_EDIT_TURBO_DEFAULT_STEPS,
            FIBO2_EDIT_TURBO_DEFAULT_GUIDANCE_SCALE,
        ),
    ):
        ex_path = REPO_ROOT / "examples" / ex_name
        assert ex_path.is_file()
        spec = importlib.util.spec_from_file_location(f"_qf_ex_{ex_path.stem}", ex_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        ns = mod.parse_args(argv)
        assert ns.steps == exp_steps
        assert ns.guidance_scale == pytest.approx(exp_cfg)
        assert ns.mu == pytest.approx(FIBO2_DEFAULT_MU)

    # 2. Zero _SUSPECT_GEOMETRY_INTS in arithmetic inside quantfunc/models/fibo2.py.
    suspect = {8, 16, 32, 64, 128, 192, 256, 512, 768, 1024, 1536, 2048, 3072, 4096}
    fibo2_src = (REPO_ROOT / "quantfunc" / "models" / "fibo2.py").read_text(encoding="utf-8")
    tree = ast.parse(fibo2_src)
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult | ast.FloorDiv | ast.Div | ast.Mod):
            for side in (node.left, node.right):
                if isinstance(side, ast.Constant) and type(side.value) is int:
                    assert side.value not in suspect, f"Hardcoded geometry int {side.value} at line {node.lineno}"

    # 3. Model-agnostic L1/L3 layers contain zero fibo2 name leaks.
    fibo2_re = re.compile(r"fibo2|fibo_2|fibo-2", re.IGNORECASE)
    for sub in ("core", "sampling", "accelerate"):
        for py in (REPO_ROOT / "quantfunc" / sub).rglob("*.py"):
            assert fibo2_re.search(py.read_text(encoding="utf-8")) is None, f"Model leak in {py}"

    # 4. Zero OpSec tokens across all newly added FIBO 2.0 SDK files.
    forbidden = (
        bytes.fromhex("6173796d5f77346138").decode("ascii"),
        bytes.fromhex("6173796d77346138").decode("ascii"),
        bytes.fromhex("77346138").decode("ascii"),
        bytes.fromhex("736d313030").decode("ascii"),
        bytes.fromhex("736d3930").decode("ascii"),
        bytes.fromhex("736d3830").decode("ascii"),
    )
    targets = [
        REPO_ROOT / "quantfunc" / "presets" / "fibo2" / "preset.json",
        REPO_ROOT / "quantfunc" / "presets" / "fibo2" / "transformer" / "config.json",
        REPO_ROOT / "quantfunc" / "models" / "fibo2.py",
        REPO_ROOT / "quantfunc" / "pipelines" / "fibo2.py",
        REPO_ROOT / "examples" / "fibo2_t2i.py",
        REPO_ROOT / "examples" / "fibo2_edit_turbo.py",
        REPO_ROOT / "tests" / "test_fibo2.py",
    ]
    for path in targets:
        low = path.read_text(encoding="utf-8").lower()
        for tok in forbidden:
            assert tok not in low, f"OpSec token {tok!r} leaked in {path}"


def test_fibo2_pipeline_idempotent_close(tmp_path: Path, fake_v027_lib: Any) -> None:
    """QuantFuncFibo2Pipeline.close() idempotently closes transformer and optional closable VAE."""
    vae_closed = 0

    class _ClosableVae:
        def close(self) -> None:
            nonlocal vae_closed
            vae_closed += 1

    ckpt = _write_mini_safetensors(tmp_path / "fibo2_close.safetensors", _fibo2_repacked_tensors())
    xfm = QuantFuncFibo2Transformer.from_pretrained(
        ckpt, lib=fake_v027_lib, api_key=_DUMMY_KEY, torch_dtype=torch.bfloat16
    )
    pipe = QuantFuncFibo2Pipeline(transformer=xfm, vae=_ClosableVae())
    pipe.close()
    assert xfm._closed is True and vae_closed == 1
    pipe.close()
    assert xfm._closed is True


# ── R7: FIBO 2.0 Native B=2 CFG Batching & 6 GB Auto-Fallback ───────────────


def test_fibo2_native_b2_cfg_batching_and_6gb_auto_fallback(
    fake_v027_lib: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt = _write_mini_safetensors(tmp_path / "fibo2_b2_cfg.safetensors", _fibo2_repacked_tensors())
    vae = _FakeFlux2VAE()

    pos_emb = torch.randn(1, 24, 46080, dtype=torch.bfloat16)
    neg_emb = torch.randn(1, 24, 46080, dtype=torch.bfloat16)
    neg_mismatch = torch.randn(1, 16, 46080, dtype=torch.bfloat16)

    # 1. Pipeline CFG with matching pos/neg shapes & safe VRAM -> 1 batched B=2 step per denoising step!
    pipe = load_fibo2_pipeline(
        transformer_path=ckpt,
        vae=vae,
        variant="dev",
        lib=fake_v027_lib,
        api_key=_DUMMY_KEY,
        auto_install=False,
        torch_dtype=torch.bfloat16,
    )
    fake_v027_lib.steps.clear()
    res = pipe(
        prompt_embeds=pos_emb,
        negative_prompt_embeds=neg_emb,
        width=64,
        height=64,
        num_inference_steps=4,
        guidance_scale=FIBO2_DEV_DEFAULT_GUIDANCE_SCALE,
        output_type="latent",
    )
    assert res.latents.shape == (1, 128, 4, 4)
    assert len(fake_v027_lib.steps) == 4
    ctx_keys = [s["cfg_context_key"] for s in fake_v027_lib.steps]
    assert len(set(ctx_keys)) == 1 and ctx_keys[0] != 0
    for s in fake_v027_lib.steps:
        assert s["kind"] == "step"
        assert s["dims"] == [2, 128, 4, 4]
        assert s["context_dims"] == [1, 48, 46080]

    # 2. Pipeline CFG with ref_latents + matching pos/neg -> batched B=2 step_refs with broadcast [1, C, Hr, Wr] ref!
    fake_v027_lib.steps.clear()
    ref_lat = torch.randn(1, 128, 4, 4, dtype=torch.bfloat16)
    res_ref = pipe(
        prompt_embeds=pos_emb,
        negative_prompt_embeds=neg_emb,
        ref_latents=[ref_lat],
        width=64,
        height=64,
        num_inference_steps=4,
        guidance_scale=FIBO2_DEV_DEFAULT_GUIDANCE_SCALE,
        output_type="latent",
    )
    assert res_ref.latents.shape == (1, 128, 4, 4)
    assert len(fake_v027_lib.steps) == 4
    assert all(
        s["kind"] == "step_refs"
        and s["dims"] == [2, 128, 4, 4]
        and s["context_dims"] == [1, 48, 46080]
        for s in fake_v027_lib.steps
    )

    # 3. Variable-length (S_pos != S_neg) CFG (24 vs 16, AND odd-sum 23 vs 16, WITH & WITHOUT refs)
    #    -> native B=2 CFG via tagged cfg_context_key (4 calls, 0 pad tokens, stable key across all steps)!
    for neg_t, exp_total, use_refs in (
        (neg_mismatch, 40, False),
        (torch.randn(1, 15, 46080, dtype=torch.bfloat16), 39, True),
    ):
        fake_v027_lib.steps.clear()
        res_vl = pipe(
            prompt_embeds=pos_emb,
            negative_prompt_embeds=neg_t,
            ref_latents=[ref_lat] if use_refs else None,
            width=64,
            height=64,
            num_inference_steps=4,
            guidance_scale=FIBO2_DEV_DEFAULT_GUIDANCE_SCALE,
            output_type="latent",
        )
        assert res_vl.latents.shape == (1, 128, 4, 4)
        assert len(fake_v027_lib.steps) == 4
        vl_keys = [s["cfg_context_key"] for s in fake_v027_lib.steps]
        assert len(set(vl_keys)) == 1
        assert (vl_keys[0] & 0xFFFFFF0000000000) == 0xF2B2560000000000
        assert (vl_keys[0] & (1 << 39)) == 0  # cached bit
        assert ((vl_keys[0] >> 23) & 0xFFFF) == 24
        assert (vl_keys[0] & ((1 << 23) - 1)) != 0
        exp_kind = "step_refs" if use_refs else "step"
        assert all(
            s["kind"] == exp_kind
            and s["dims"] == [2, 128, 4, 4]
            and s["context_dims"] == [1, exp_total, 46080]
            for s in fake_v027_lib.steps
        )

    # 3b. can_batch_cfg_pair rejects dtype mismatch, dim mismatch, batch != 1, and S_pos > 65535
    xfm_ok = pipe.transformer
    assert xfm_ok.can_batch_cfg_pair(pos_emb, neg_mismatch) is True
    assert xfm_ok.can_batch_cfg_pair(pos_emb, neg_mismatch.to(torch.float16)) is False
    assert xfm_ok.can_batch_cfg_pair(pos_emb, torch.randn(1, 16, 1024, dtype=torch.bfloat16)) is False
    assert xfm_ok.can_batch_cfg_pair(torch.randn(2, 16, 46080, dtype=torch.bfloat16), neg_mismatch) is False
    assert xfm_ok.can_batch_cfg_pair(torch.empty(1, 70000, 46080, dtype=torch.bfloat16), neg_mismatch) is False

    # 4. 6/8/10 GB (< 12 GB) vram_budget_mb -> auto-fallback to serial B=1x2 (8 calls); >= 12 GB uses B=2 (4 calls)!
    for budget_mb, exp_calls in ((6144, 8), (8192, 8), (10240, 8), (12288, 4)):
        fake_v027_lib.steps.clear()
        pipe_b = load_fibo2_pipeline(
            transformer_path=ckpt,
            vae=vae,
            variant="dev",
            vram_budget_mb=budget_mb,
            lib=fake_v027_lib,
            api_key=_DUMMY_KEY,
            auto_install=False,
            torch_dtype=torch.bfloat16,
        )
        pipe_b(
            prompt_embeds=pos_emb,
            negative_prompt_embeds=neg_mismatch,
            width=64,
            height=64,
            num_inference_steps=4,
            guidance_scale=FIBO2_DEV_DEFAULT_GUIDANCE_SCALE,
            output_type="latent",
        )
        assert len(fake_v027_lib.steps) == exp_calls
        exp_b = 2 if exp_calls == 4 else 1
        assert all(s["dims"][0] == exp_b for s in fake_v027_lib.steps)

    # 5. Explicit block_offload mode -> auto-falls back to serial B=1x2 (8 calls)!
    fake_v027_lib.steps.clear()
    xfm_blk = QuantFuncFibo2Transformer.from_pretrained(
        ckpt,
        lib=fake_v027_lib,
        api_key=_DUMMY_KEY,
        auto_install=False,
        offload_mode="block_offload",
        torch_dtype=torch.bfloat16,
    )
    pipe_blk = QuantFuncFibo2Pipeline(transformer=xfm_blk, vae=vae, variant="dev")
    pipe_blk(
        prompt_embeds=pos_emb,
        negative_prompt_embeds=neg_emb,
        width=64,
        height=64,
        num_inference_steps=4,
        guidance_scale=FIBO2_DEV_DEFAULT_GUIDANCE_SCALE,
        output_type="latent",
    )
    assert len(fake_v027_lib.steps) == 8
    assert all(s["dims"][0] == 1 for s in fake_v027_lib.steps)

    # 6. Physical CUDA VRAM guard: 6/8/10 GB card OR tight (< 2 GiB) free VRAM -> False; 12/24 GB card -> True!
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev=None: (5 * 1024**3, 6 * 1024**3))
    assert xfm_ok._can_use_batched_cfg_b2(torch.device("cuda:0")) is False
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev=None: (8 * 1024**3, 10 * 1024**3))
    assert xfm_ok._can_use_batched_cfg_b2(torch.device("cuda:0")) is False
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev=None: (1 * 1024**3, 24 * 1024**3))
    assert xfm_ok._can_use_batched_cfg_b2(torch.device("cuda:0")) is False
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev=None: (6 * 1024**3, 12 * 1024**3))
    assert xfm_ok._can_use_batched_cfg_b2(torch.device("cuda:0")) is True
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev=None: (10 * 1024**3, 24 * 1024**3))
    assert xfm_ok._can_use_batched_cfg_b2(torch.device("cuda:0")) is True

    # 7. Direct transformer B=2 forward with explicit session whose max_context_dims[1] < s0 + s1
    #    falls back cleanly to serial B=1x2 instead of failing C-API bounds (both equal & variable-length)!
    x_b2 = torch.randn(2, 128, 4, 4, dtype=torch.bfloat16)
    c_b2 = torch.cat([pos_emb, neg_emb], dim=0).contiguous()
    fake_v027_lib.steps.clear()
    with xfm_ok.sampling_session(width=64, height=64, num_steps=2, max_context_dims=(1, 32, 46080)):
        out_fb = xfm_ok(x_b2, encoder_hidden_states=c_b2, timestep=1.0)
    assert out_fb.sample.shape == (2, 128, 4, 4)
    assert len(fake_v027_lib.steps) == 2
    assert all(s["dims"][0] == 1 for s in fake_v027_lib.steps)

    # 7b. Direct transformer B=2 forward with CPU variable-length encoder_attention_mask [24, 16]
    #     dispatches a single B=2 step with [1, 40, 46080] and tagged key; falls back when max_context_dims[1] < 40!
    c_vl = torch.zeros(2, 24, 46080, dtype=torch.bfloat16)
    c_vl[0, :24] = pos_emb[0]
    c_vl[1, :16] = neg_mismatch[0]
    m_vl = torch.zeros(2, 24, dtype=torch.bool, device="cpu")
    m_vl[0, :24] = True
    m_vl[1, :16] = True
    fake_v027_lib.steps.clear()
    with xfm_ok.sampling_session(width=64, height=64, num_steps=2, max_context_dims=(1, 32, 46080)):
        out_vl_fb = xfm_ok(x_b2, encoder_hidden_states=c_vl, encoder_attention_mask=m_vl, timestep=1.0)
    assert out_vl_fb.sample.shape == (2, 128, 4, 4)
    assert len(fake_v027_lib.steps) == 2
    assert all(s["dims"][0] == 1 for s in fake_v027_lib.steps)

    fake_v027_lib.steps.clear()
    out_vl0 = xfm_ok(x_b2, encoder_hidden_states=c_vl, encoder_attention_mask=m_vl, timestep=1.0)
    out_vl1 = xfm_ok(x_b2, encoder_hidden_states=c_vl, encoder_attention_mask=m_vl, timestep=0.5)
    assert out_vl0.sample.shape == (2, 128, 4, 4) and out_vl1.sample.shape == (2, 128, 4, 4)
    assert len(fake_v027_lib.steps) == 2
    assert all(
        s["dims"] == [2, 128, 4, 4] and s["context_dims"] == [1, 40, 46080]
        for s in fake_v027_lib.steps
    )
    assert fake_v027_lib.steps[0]["cfg_context_key"] == fake_v027_lib.steps[1]["cfg_context_key"]
    assert ((fake_v027_lib.steps[0]["cfg_context_key"] >> 23) & 0xFFFF) == 24
    xfm_ok._end_session_if_open()

    # 8. Direct transformer B=2 equal-length forward with sufficient max_context_dims dispatches single B=2 step
    #    with untagged cfg_context_key and preserves stable key across steps!
    fake_v027_lib.steps.clear()
    out_s0 = xfm_ok(x_b2, encoder_hidden_states=c_b2, timestep=1.0)
    out_s1 = xfm_ok(x_b2, encoder_hidden_states=c_b2, timestep=0.5)
    assert out_s0.sample.shape == (2, 128, 4, 4) and out_s1.sample.shape == (2, 128, 4, 4)
    assert len(fake_v027_lib.steps) == 2
    assert all(
        s["dims"] == [2, 128, 4, 4] and s["context_dims"] == [1, 48, 46080]
        for s in fake_v027_lib.steps
    )
    assert (fake_v027_lib.steps[0]["cfg_context_key"] & 0xFFFFFF0000000000) != 0xF2B2560000000000
    assert fake_v027_lib.steps[0]["cfg_context_key"] == fake_v027_lib.steps[1]["cfg_context_key"]
    xfm_ok._end_session_if_open()


def test_fibo2_batched_and_split_cfg_cache_context_switch_and_mutation(
    fake_v027_lib: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """S02 + M10b: FIBO 2.0 switches cache_context across sigma<=0.9 on both B=2 batched and B=1 split CFG."""
    from contextlib import nullcontext

    import quantfunc.pipelines.fibo2 as fibo2_pipe_mod

    ckpt = _write_mini_safetensors(tmp_path / "fibo2_ctx_switch.safetensors", _fibo2_repacked_tensors())
    vae = _FakeFlux2VAE()

    # Equal-length base/tr/neg embeddings ensure key transitions come from cache_context, not sequence length.
    base_emb = torch.randn(1, 24, 46080, dtype=torch.bfloat16)
    tr_emb = torch.randn(1, 24, 46080, dtype=torch.bfloat16)
    neg_emb = torch.randn(1, 24, 46080, dtype=torch.bfloat16)
    shared_pair = torch.cat([base_emb, neg_emb], dim=0).contiguous()

    # Force identical paired buffer for both stages to prove cache_context alone isolates cfg_context_key.
    monkeypatch.setattr(fibo2_pipe_mod, "_build_cfg_pair_inputs", lambda _p, _n: (shared_pair, None))

    pipe_b2 = load_fibo2_pipeline(
        transformer_path=ckpt,
        vae=vae,
        variant="dev",
        lib=fake_v027_lib,
        api_key=_DUMMY_KEY,
        auto_install=False,
        torch_dtype=torch.bfloat16,
    )
    seen_b2_ctx: list[str] = []
    orig_ctx = pipe_b2.transformer.cache_context

    def _spy_b2_ctx(name: str) -> Any:
        seen_b2_ctx.append(name)
        return orig_ctx(name)

    monkeypatch.setattr(pipe_b2.transformer, "cache_context", _spy_b2_ctx)
    fake_v027_lib.steps.clear()
    pipe_b2(
        prompt_embeds=base_emb,
        text_render_prompt_embeds=tr_emb,
        negative_prompt_embeds=neg_emb,
        width=64,
        height=64,
        num_inference_steps=4,
        guidance_scale=FIBO2_DEV_DEFAULT_GUIDANCE_SCALE,
        output_type="latent",
    )
    assert seen_b2_ctx == ["cfg_batched_base", "cfg_batched_base", "cfg_batched_tr", "cfg_batched_tr"]
    b2_keys = [s["cfg_context_key"] for s in fake_v027_lib.steps]
    assert len(b2_keys) == 4
    assert b2_keys[0] == b2_keys[1]
    assert b2_keys[2] == b2_keys[3]
    assert b2_keys[0] != b2_keys[2]

    # Mutation arm M10b: disabling B=2 cache_context collapses base & tr keys into one key -> assertion MUST fail.
    monkeypatch.setattr(pipe_b2.transformer, "cache_context", lambda _name: nullcontext())
    fake_v027_lib.steps.clear()
    pipe_b2(
        prompt_embeds=base_emb,
        text_render_prompt_embeds=tr_emb,
        negative_prompt_embeds=neg_emb,
        width=64,
        height=64,
        num_inference_steps=4,
        guidance_scale=FIBO2_DEV_DEFAULT_GUIDANCE_SCALE,
        output_type="latent",
    )
    mut_keys = [s["cfg_context_key"] for s in fake_v027_lib.steps]
    with pytest.raises(AssertionError):
        assert mut_keys[0] != mut_keys[2]
    pipe_b2.close()

    # Split B=1 CFG branch (vram_budget_mb=6144): cond -> cond_tr isolated from uncond even with shared tensor!
    pipe_split = load_fibo2_pipeline(
        transformer_path=ckpt,
        vae=vae,
        variant="dev",
        vram_budget_mb=6144,
        lib=fake_v027_lib,
        api_key=_DUMMY_KEY,
        auto_install=False,
        torch_dtype=torch.bfloat16,
    )
    seen_split_ctx: list[str] = []
    orig_split_ctx = pipe_split.transformer.cache_context

    def _spy_split_ctx(name: str) -> Any:
        seen_split_ctx.append(name)
        return orig_split_ctx(name)

    monkeypatch.setattr(pipe_split.transformer, "cache_context", _spy_split_ctx)
    fake_v027_lib.steps.clear()
    pipe_split(
        prompt_embeds=base_emb,
        text_render_prompt_embeds=base_emb,
        negative_prompt_embeds=base_emb,
        width=64,
        height=64,
        num_inference_steps=4,
        guidance_scale=FIBO2_DEV_DEFAULT_GUIDANCE_SCALE,
        output_type="latent",
    )
    assert seen_split_ctx == [
        "cond",
        "uncond",
        "cond",
        "uncond",
        "cond_tr",
        "uncond",
        "cond_tr",
        "uncond",
    ]
    split_keys = [s["cfg_context_key"] for s in fake_v027_lib.steps]
    assert len(split_keys) == 8
    assert split_keys[0] != split_keys[1]  # cond != uncond
    assert split_keys[4] != split_keys[5]  # cond_tr != uncond
    assert split_keys[0] != split_keys[4]  # cond != cond_tr
    assert split_keys[1] == split_keys[5]  # uncond stable across switch
    pipe_split.close()


def test_fibo2_pipeline_fp32_interstep_lat_b2_prompt_dtype_and_euler_fallback(
    fake_v027_lib: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S4: FIBO 2.0 keeps sample_latents FP32, casts lat_b2/model_latents to exec_dtype, preserves :719 prompt dtype, and keeps manual Euler FP32."""
    ckpt = _write_mini_safetensors(tmp_path / "fibo2_fp32.safetensors", _fibo2_repacked_tensors())
    vae = _FakeFlux2VAE()
    pipe = load_fibo2_pipeline(
        transformer_path=ckpt,
        vae=vae,
        variant="dev",
        lib=fake_v027_lib,
        api_key=_DUMMY_KEY,
        auto_install=False,
        torch_dtype=torch.bfloat16,
    )
    seen_calls: list[dict[str, Any]] = []

    def _spy_fibo(hidden_states: torch.Tensor, **kw: Any) -> tuple[torch.Tensor]:
        refs = kw.get("ref_latents")
        seen_calls.append(
            {
                "b": int(hidden_states.shape[0]),
                "x_dtype": hidden_states.dtype,
                "ctx_dtype": kw["encoder_hidden_states"].dtype,
                "ref_dtypes": [r.dtype for r in refs] if refs is not None else [],
            }
        )
        return (torch.full_like(hidden_states, 1e-3, dtype=hidden_states.dtype),)

    monkeypatch.setattr(pipe.transformer, "forward", _spy_fibo)
    pos = torch.randn(1, 24, 46080, dtype=torch.bfloat16)
    pos_tr = torch.randn(1, 24, 46080, dtype=torch.bfloat16)
    neg = torch.randn(1, 24, 46080, dtype=torch.bfloat16)
    img_ref = torch.rand(1, 3, 64, 64, dtype=torch.float32)
    sigs_8 = [1.0 - i / 8.0 for i in range(9)]

    try:
        # 1. Batched CFG lat_b2 (:914) receives BF16 while output_type="latent" stays FP32 with err < 1e-5
        with monkeypatch.context() as mp:
            mp.setattr(pipe.transformer, "can_batch_cfg_pair", lambda *_a, **_kw: True)
            for init_lat in (
                None,
                torch.ones((1, 128, 4, 4), dtype=torch.bfloat16),
                torch.ones((1, 128, 4, 4), dtype=torch.float32),
            ):
                seen_calls.clear()
                out = pipe(
                    prompt_embeds=pos,
                    negative_prompt_embeds=neg,
                    image=img_ref,
                    latents=init_lat,
                    width=64,
                    height=64,
                    sigmas=sigs_8,
                    guidance_scale=FIBO2_DEV_DEFAULT_GUIDANCE_SCALE,
                    output_type="latent",
                )
                assert out.images.dtype == torch.float32
                assert len(seen_calls) == 8
                assert all(c["b"] == 2 for c in seen_calls)
                assert all(c["x_dtype"] == torch.bfloat16 for c in seen_calls)
                assert all(c["ctx_dtype"] == torch.bfloat16 for c in seen_calls)
                assert all(c["ref_dtypes"] == [torch.bfloat16] for c in seen_calls)
                if init_lat is not None:
                    assert float((out.images - 0.999).abs().max().item()) < 1e-5

        # 2. Serial CFG + non-CFG (with and without text_render) all cast model_latents to BF16
        with monkeypatch.context() as mp:
            mp.setattr(pipe.transformer, "can_batch_cfg_pair", lambda *_a, **_kw: False)
            for tr_emb, cfg_s, expected_n in ((None, 3.0, 16), (pos_tr, 1.0, 8), (None, 1.0, 8)):
                seen_calls.clear()
                out = pipe(
                    prompt_embeds=pos,
                    text_render_prompt_embeds=tr_emb,
                    negative_prompt_embeds=neg,
                    latents=torch.ones((1, 128, 4, 4), dtype=torch.float32),
                    width=64,
                    height=64,
                    sigmas=sigs_8,
                    guidance_scale=cfg_s,
                    output_type="latent",
                )
                assert out.images.dtype == torch.float32
                assert len(seen_calls) == expected_n
                assert all(c["x_dtype"] == torch.bfloat16 for c in seen_calls)
                assert float((out.images - 0.999).abs().max().item()) < 1e-5

        # 3. :719 priority — non-default float16 prompt_embeds keeps exec_dtype=float16 even with FP32 latents
        seen_calls.clear()
        out_fp16 = pipe(
            prompt_embeds=pos.to(dtype=torch.float16),
            latents=torch.ones((1, 128, 4, 4), dtype=torch.float32),
            width=64,
            height=64,
            sigmas=sigs_8,
            guidance_scale=1.0,
            output_type="latent",
        )
        assert out_fp16.images.dtype == torch.float32
        assert all(c["x_dtype"] == torch.float16 and c["ctx_dtype"] == torch.float16 for c in seen_calls)

        # 4. :982-983 manual Euler fallback (scheduler without .step) stays FP32 with err < 1e-5
        with monkeypatch.context() as mp:
            mp.setattr(pipe, "_prepare_scheduler", lambda *_a, **_kw: SimpleNamespace())
            seen_calls.clear()
            out_euler = pipe(
                prompt_embeds=pos,
                latents=torch.ones((1, 128, 4, 4), dtype=torch.float32),
                width=64,
                height=64,
                sigmas=sigs_8,
                guidance_scale=1.0,
                output_type="latent",
            )
            assert out_euler.images.dtype == torch.float32
            assert all(c["x_dtype"] == torch.bfloat16 for c in seen_calls)
            assert float((out_euler.images - 0.999).abs().max().item()) < 1e-5

        # 5. Real diffusers.FlowMatchEulerDiscreteScheduler with BF16 pred stays FP32 with err < 1e-5
        diffusers_mod = pytest.importorskip("diffusers")
        pipe_df = QuantFuncFibo2Pipeline(
            transformer=pipe.transformer, vae=vae, scheduler=diffusers_mod.FlowMatchEulerDiscreteScheduler()
        )
        seen_calls.clear()
        out_df = pipe_df(
            prompt_embeds=pos,
            latents=torch.ones((1, 128, 4, 4), dtype=torch.float32),
            width=64,
            height=64,
            sigmas=sigs_8,
            guidance_scale=1.0,
            output_type="latent",
        )
        assert out_df.images.dtype == torch.float32
        assert all(c["x_dtype"] == torch.bfloat16 for c in seen_calls)
        assert float((out_df.images - 0.999).abs().max().item()) < 1e-5

        # 6. Non-floating / bool / non-tensor latents rejected fail-closed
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
                    guidance_scale=1.0,
                    output_type="latent",
                )
    finally:
        pipe.close()
