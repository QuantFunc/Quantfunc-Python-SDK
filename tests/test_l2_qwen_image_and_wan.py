"""Pure-CPU unit, boundary, hygiene, and mutation tests for Track D1 Phase 1-B SDK exclusive files:
  - quantfunc/presets/{qwen_image,wan}/{preset.json,transformer/config.json}
  - quantfunc/models/{qwen_image,wan}.py
  - quantfunc/pipelines/{qwen_image,wan}.py
"""

from __future__ import annotations

import importlib.util
import json
import math
import struct
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from quantfunc.core.checkpoint import PresetMetadata
from quantfunc.core.cond_select import pack_keep_mask_b64
from quantfunc.core.registry import detect_model_arch, get_model_class
from quantfunc.models.qwen_image import (
    QWEN_IMAGE_REF_LATENTS_METHODS,
    QuantFuncQwenImageTransformer2DModel,
    validate_qwen_image_checkpoint,
)
from quantfunc.models.wan import (
    WAN_ROPE_OPTION_SUBKEYS,
    QuantFuncWanTransformer3DModel,
    Wan22DualExpertRouter,
    validate_wan22_checkpoint,
)
from quantfunc.native import handle as native_handle
from quantfunc.native.errors import UnsupportedError
from quantfunc.pipelines.qwen_image import (
    QWEN_IMAGE_DEFAULT_SHIFT,
    QuantFuncQwenImagePipeline,
    build_qwen_image_sigmas,
    decode_qwen_image_latent,
    encode_qwen_image_latent,
)
from quantfunc.pipelines.wan import (
    WAN22_A14B_DEFAULT_BOUNDARY_RATIO,
    WAN22_DEFAULT_SHIFT,
    QuantFuncWanPipeline,
    build_wan22_sigmas,
    decode_wan22_latent,
    encode_wan22_latent,
)
from quantfunc.sampling import sigmas as sampling_sigmas

REPO_ROOT = Path(__file__).resolve().parent.parent
_DUMMY_KEY = "qf_" + ("b" * 64)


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
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset]}
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)
    return path


def _qi_tensors(prefix: str = "", *, zero_cond_t: bool = False, layered: bool = False) -> dict[str, tuple[str, list[int]]]:
    out: dict[str, tuple[str, list[int]]] = {
        f"{prefix}img_in.weight": ("BF16", [3072, 64]),
        f"{prefix}txt_norm.weight": ("BF16", [3584]),
        f"{prefix}txt_in.weight": ("BF16", [3072, 3584]),
        f"{prefix}transformer_blocks.0.img_mod.1.weight": ("I8", [18432, 3072]),
        f"{prefix}transformer_blocks.0.attn.to_q.weight": ("I8", [3072, 3072]),
        f"{prefix}norm_out.linear.weight": ("BF16", [6144, 3072]),
        f"{prefix}proj_out.weight": ("BF16", [64, 3072]),
    }
    if zero_cond_t:
        out[f"{prefix}__index_timestep_zero__"] = ("BF16", [1])
    if layered:
        out[f"{prefix}time_text_embed.addition_t_embedding.weight"] = ("BF16", [2, 3072])
    return out


def _wan_tensors(
    *,
    dim: int = 5120,
    in_dim: int = 16,
    out_dim: int = 16,
    ffn_dim: int = 13824,
    naming: str = "comfy",
    prefix: str = "",
    num_blocks: int = 1,
) -> dict[str, tuple[str, list[int]]]:
    out: dict[str, tuple[str, list[int]]] = {
        f"{prefix}patch_embedding.weight": ("F32", [dim, in_dim, 1, 2, 2]),
    }
    if naming == "comfy":
        out[f"{prefix}head.modulation"] = ("BF16", [1, 2, dim])
        out[f"{prefix}head.head.weight"] = ("BF16", [out_dim * 4, dim])
        for b in range(num_blocks):
            out[f"{prefix}blocks.{b}.self_attn.q.weight"] = ("I8", [dim, dim])
            out[f"{prefix}blocks.{b}.ffn.0.weight"] = ("I8", [ffn_dim, dim])
    else:
        out[f"{prefix}scale_shift_table"] = ("BF16", [1, 2, dim])
        out[f"{prefix}proj_out.weight"] = ("BF16", [out_dim * 4, dim])
        for b in range(num_blocks):
            out[f"{prefix}blocks.{b}.attn1.to_q.weight"] = ("I8", [dim, dim])
            out[f"{prefix}blocks.{b}.ffn.net.0.proj.weight"] = ("I8", [ffn_dim, dim])
    return out


@pytest.fixture()
def fake_v027_lib(fake_qf_lib: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Locally patch FakeQFLib & native_handle session allowlists for v0.0.27 Phase 1-B tests (zero shared edits)."""
    conftest_mod = sys.modules[fake_qf_lib.__class__.__module__]
    monkeypatch.setattr(
        conftest_mod,
        "_VALID_MODEL_ARCHES",
        conftest_mod._VALID_MODEL_ARCHES | {"qwen_image", "wan"},
    )
    monkeypatch.setattr(
        conftest_mod,
        "_STEP_REFS_SUPPORTED_ARCHES",
        conftest_mod._STEP_REFS_SUPPORTED_ARCHES | {"qwen_image"},
    )
    monkeypatch.setattr(
        conftest_mod,
        "_COND_SELECT_ARCHES",
        conftest_mod._COND_SELECT_ARCHES | {"qwen_image"},
    )
    monkeypatch.setattr(fake_qf_lib, "_qf_version", lambda: b"0.0.27")
    monkeypatch.setattr(fake_qf_lib, "qf_version", conftest_mod._FakeSym(lambda: b"0.0.27"))

    # Locally extend allowlists strictly within this test fixture (Phase 2 wires per-arch handle.py & conftest.py).
    monkeypatch.setattr(
        native_handle,
        "SESSION_OPTIONS_ALLOWLIST",
        native_handle.SESSION_OPTIONS_ALLOWLIST | {"additional_t_cond"},
    )
    monkeypatch.setattr(
        native_handle,
        "REF_LATENTS_METHODS",
        native_handle.REF_LATENTS_METHODS | QWEN_IMAGE_REF_LATENTS_METHODS,
    )
    monkeypatch.setattr(
        native_handle,
        "ROPE_OPTIONS_SUBKEY_ALLOWLIST",
        native_handle.ROPE_OPTIONS_SUBKEY_ALLOWLIST | WAN_ROPE_OPTION_SUBKEYS,
    )

    orig_output_dims = conftest_mod._output_dims_for_step

    def _patched_output_dims(model_arch: str, dims: list[int]) -> list[int]:
        if model_arch == "wan" and len(dims) == 5 and dims[1] == 36:
            return [dims[0], 16, dims[2], dims[3], dims[4]]
        return orig_output_dims(model_arch, dims)

    monkeypatch.setattr(conftest_mod, "_output_dims_for_step", _patched_output_dims)

    orig_validate = fake_qf_lib._validate_session_json

    def _patched_validate(raw_json: bytes | None, model_arch: str) -> tuple[dict[str, Any] | None, int, str]:
        if model_arch in ("qwen_image", "wan"):
            if not raw_json:
                return {}, 0, ""
            parsed = json.loads(raw_json.decode("utf-8"))
            return parsed, 0, ""
        return orig_validate(raw_json, model_arch)

    monkeypatch.setattr(fake_qf_lib, "_validate_session_json", _patched_validate)
    return fake_qf_lib


class _FakeWanVAE(torch.nn.Module):
    def __init__(self, channels: int = 16, spatial: int = 8) -> None:
        super().__init__()
        self._channels = channels
        self._spatial = spatial
        self.config = SimpleNamespace(scaling_factor=1.0)

    def encode(self, x: torch.Tensor) -> SimpleNamespace:
        b, _, f, h, w = x.shape
        t = (f - 1) // 4 + 1
        lat = torch.ones((b, self._channels, t, h // self._spatial, w // self._spatial), dtype=x.dtype, device=x.device)
        return SimpleNamespace(latents=lat)

    def decode(self, z: torch.Tensor) -> SimpleNamespace:
        b, _, t, h, w = z.shape
        f = (t - 1) * 4 + 1
        return SimpleNamespace(sample=torch.zeros((b, 3, f, h * self._spatial, w * self._spatial), dtype=z.dtype, device=z.device))


# ── Presets, Version Gate, Registry & Global Whitelist Isolation ─────────────


def test_presets_min_engine_version_0027_and_global_whitelist_decoupling(
    fake_qf_lib: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    qi_path = REPO_ROOT / "quantfunc" / "presets" / "qwen_image" / "preset.json"
    wan_path = REPO_ROOT / "quantfunc" / "presets" / "wan" / "preset.json"
    qi_meta = PresetMetadata.from_file(qi_path)
    wan_meta = PresetMetadata.from_file(wan_path)
    assert qi_meta.arch == "qwen_image"
    assert qi_meta.min_engine_version == "0.0.27"
    assert wan_meta.arch == "wan"
    assert wan_meta.min_engine_version == "0.0.27"

    # Global handle allowlists MUST remain unpolluted so moss_image still rejects offset/negative_index/scale_t.
    assert "offset" not in native_handle.REF_LATENTS_METHODS
    assert "negative_index" not in native_handle.REF_LATENTS_METHODS
    assert "scale_t" not in native_handle.ROPE_OPTIONS_SUBKEY_ALLOWLIST

    # Registered model classes
    assert get_model_class("qwen_image") is QuantFuncQwenImageTransformer2DModel
    assert get_model_class("wan") is QuantFuncWanTransformer3DModel

    # Auto-detection from config dict, filename, and safetensors headers
    assert detect_model_arch({"image_model": "qwen_image"}) == "qwen_image"
    assert detect_model_arch({"image_model": "wan"}) == "wan"
    p_qi_hdr = _write_mini_safetensors(tmp_path / "renamed_model_a.safetensors", _qi_tensors())
    assert detect_model_arch(p_qi_hdr) == "qwen_image"
    p_wan_hdr = _write_mini_safetensors(tmp_path / "renamed_model_b.safetensors", _wan_tensors(naming="diffusers"))
    assert detect_model_arch(p_wan_hdr) == "wan"

    # Version gate rejects v0.0.26 fail-closed
    conftest_mod = sys.modules[fake_qf_lib.__class__.__module__]
    monkeypatch.setattr(fake_qf_lib, "_qf_version", lambda: b"0.0.26")
    monkeypatch.setattr(fake_qf_lib, "qf_version", conftest_mod._FakeSym(lambda: b"0.0.26"))
    monkeypatch.setattr(
        conftest_mod,
        "_VALID_MODEL_ARCHES",
        conftest_mod._VALID_MODEL_ARCHES | {"qwen_image", "wan"},
    )
    with pytest.raises(UnsupportedError, match="0.0.27"):
        QuantFuncQwenImageTransformer2DModel.from_pretrained(p_qi_hdr, lib=fake_qf_lib, api_key=_DUMMY_KEY)
    with pytest.raises(UnsupportedError, match="0.0.27"):
        QuantFuncWanTransformer3DModel.from_pretrained(p_wan_hdr, lib=fake_qf_lib, api_key=_DUMMY_KEY)


def test_checkpoint_validation_and_lora_isolation(fake_v027_lib: Any, tmp_path: Path):
    # Qwen-Image variants + exclusion of Qwen-Image-2.1
    p_2512 = _write_mini_safetensors(tmp_path / "qi_2512.safetensors", _qi_tensors())
    assert validate_qwen_image_checkpoint(str(p_2512))["default_ref_method"] == "index"

    p_2511 = _write_mini_safetensors(tmp_path / "qi_2511.safetensors", _qi_tensors(zero_cond_t=True))
    assert validate_qwen_image_checkpoint(str(p_2511))["default_ref_method"] == "index_timestep_zero"

    p_2511_meta = _write_mini_safetensors(
        tmp_path / "qi_2511_meta.safetensors",
        _qi_tensors(),
        metadata={"config": json.dumps({"zero_cond_t": True})},
    )
    assert validate_qwen_image_checkpoint(str(p_2511_meta))["default_ref_method"] == "index_timestep_zero"

    p_lay = _write_mini_safetensors(tmp_path / "qi_lay.safetensors", _qi_tensors(layered=True))
    lay_info = validate_qwen_image_checkpoint(str(p_lay))
    assert lay_info["default_ref_method"] == "negative_index"
    assert lay_info["use_additional_t_cond"] is True

    t_21 = _qi_tensors()
    t_21["txt_in.text_norm.weight"] = ("BF16", [4096])
    p_21 = _write_mini_safetensors(tmp_path / "qi_spoof21.safetensors", t_21)
    with pytest.raises(ValueError, match="excluded Qwen-Image-2.1"):
        validate_qwen_image_checkpoint(str(p_21))

    # Wan 2.2 ONLY: accepts A14B T2V/I2V & TI2V-5B across Comfy/Diffusers; rejects Wan 2.1 1.3B / CLIP / extensions
    for var, dim, ind, outd, ffn, naming in (
        ("a14b_t2v", 5120, 16, 16, 13824, "comfy"),
        ("a14b_i2v", 5120, 36, 16, 13824, "diffusers"),
        ("ti2v_5b", 3072, 48, 48, 14336, "diffusers"),
    ):
        pw = _write_mini_safetensors(
            tmp_path / f"wan_{var}_{naming}.safetensors",
            _wan_tensors(dim=dim, in_dim=ind, out_dim=outd, ffn_dim=ffn, naming=naming),
        )
        assert validate_wan22_checkpoint(str(pw))["variant"] == var

    p_13b = _write_mini_safetensors(
        tmp_path / "wan21_13b.safetensors",
        _wan_tensors(dim=1536, in_dim=16, out_dim=16, ffn_dim=8960),
    )
    with pytest.raises(ValueError, match="Wan 2.1 1.3B"):
        validate_wan22_checkpoint(str(p_13b))

    for bad_key in (
        "img_emb.proj.0.weight",
        "blocks.0.cross_attn.k_img.weight",
        "condition_embedder.image_embedder.proj.weight",
        "blocks.0.attn2.add_k_proj.weight",
        "blocks.0.attn2.norm_added_k.weight",
        "vace_patch_embedding.weight",
        "double_blocks.0.weight",
    ):
        tb = _wan_tensors(dim=5120, in_dim=36, out_dim=16, ffn_dim=13824)
        tb[bad_key] = ("BF16", [16, 16])
        pb = _write_mini_safetensors(tmp_path / f"wan_bad_{abs(hash(bad_key))}.safetensors", tb)
        with pytest.raises(ValueError, match="unsupported Wan 2.1 / extension"):
            validate_wan22_checkpoint(str(pb))

    # LoRA isolation: qwen_image flags qwenimage21 LoRA; wan flags wan2.1 LoRA
    qi_model = QuantFuncQwenImageTransformer2DModel.from_pretrained(p_2512, lib=fake_v027_lib, api_key=_DUMMY_KEY)
    lora_ok_qi = _write_mini_safetensors(
        tmp_path / "qwen-image-edit-style.safetensors",
        {"transformer_blocks.0.attn.to_q.lora_A.weight": ("BF16", [16, 3072])},
        metadata={"base_model": "qwen-image-edit-2511"},
    )
    lora_bad_qi21 = _write_mini_safetensors(
        tmp_path / "qwen_image_21_style.safetensors",
        {"transformer_blocks.0.attn.to_q.lora_A.weight": ("BF16", [16, 3072])},
        metadata={"base_model": "qwen-image-2.1"},
    )
    assert qi_model.preflight_lora(lora_ok_qi) == []
    warns_qi = qi_model.preflight_lora(lora_bad_qi21)
    assert any("mismatch" in w.lower() for w in warns_qi)
    qi_model.close()

    p_wan_ok = _write_mini_safetensors(tmp_path / "wan22_a14b.safetensors", _wan_tensors())
    wan_model = QuantFuncWanTransformer3DModel.from_pretrained(p_wan_ok, lib=fake_v027_lib, api_key=_DUMMY_KEY)
    lora_ok_wan = _write_mini_safetensors(
        tmp_path / "wan2.2-a14b-4steps.safetensors",
        {"blocks.0.self_attn.q.lora_A.weight": ("BF16", [16, 5120])},
        metadata={"base_model": "wan2.2-a14b"},
    )
    lora_bad_wan21 = _write_mini_safetensors(
        tmp_path / "wan2.1-i2v-lora.safetensors",
        {"blocks.0.self_attn.q.lora_A.weight": ("BF16", [16, 5120])},
        metadata={"base_model": "wan2.1"},
    )
    assert wan_model.preflight_lora(lora_ok_wan) == []
    warns_wan = wan_model.preflight_lora(lora_bad_wan21)
    assert any("mismatch" in w.lower() for w in warns_wan)
    wan_model.close()


# ── Qwen-Image 60L Forward, attention_mask, Layered & 5D 2x2 CodecOPSD ──────


def test_qwen_image_forward_attention_mask_layered_and_5d_2x2_cond_select(fake_v027_lib: Any, tmp_path: Path):
    p_lay = _write_mini_safetensors(tmp_path / "qwen-image-layered-convrot.safetensors", _qi_tensors(layered=True))
    model = QuantFuncQwenImageTransformer2DModel.from_pretrained(
        p_lay, lib=fake_v027_lib, api_key=_DUMMY_KEY, torch_dtype=torch.bfloat16
    )
    assert model._supports_condition_select is True
    assert model._ref_patch_hw == (2, 2)
    assert model.default_ref_method == "negative_index"
    assert model.use_additional_t_cond is True

    # 1) Layered 5D T=5 + odd spatial 15x17 + additional_t_cond=1
    x_lay = torch.randn(1, 16, 5, 15, 17, dtype=torch.bfloat16)
    ctx = torch.randn(1, 6, 3584, dtype=torch.bfloat16)
    out = model(x_lay, ctx, timestep=0.9, additional_t_cond=1)
    assert tuple(out.sample.shape) == (1, 16, 5, 15, 17)
    assert fake_v027_lib.sessions[-1]["width"] == 17 * 8
    assert fake_v027_lib.sessions[-1]["height"] == 15 * 8
    assert fake_v027_lib.sessions[-1]["options"]["additional_t_cond"] == 1
    assert fake_v027_lib.steps[-1]["dims"] == [1, 16, 5, 15, 17]

    # 2) attention_mask: bool conversion, -inf saturation, all-1 omitted, dual conflict & float64 -1e300 rejected
    model.reset_request_state()
    x_4d = torch.randn(1, 16, 15, 17, dtype=torch.bfloat16)
    mask_bool = torch.tensor([[True, True, False, False, True, False]], dtype=torch.bool)
    model(x_4d, ctx, timestep=0.8, attention_mask=mask_bool)
    biases = fake_v027_lib.sessions[-1]["options"]["context_attention_biases"]
    neg_bf16 = -float(torch.finfo(torch.bfloat16).max)
    assert biases[0]["bias"] == [0.0, 0.0, pytest.approx(neg_bf16), pytest.approx(neg_bf16), 0.0, pytest.approx(neg_bf16)]

    # All-1 mask omitted
    model.reset_request_state()
    model(x_4d, ctx, timestep=0.8, attention_mask=torch.ones(1, 6, dtype=torch.int64))
    assert "context_attention_biases" not in fake_v027_lib.sessions[-1]["options"]

    # Negative controls (M-P2): dual conflict, float64 -1e300, NaN/+inf, int 2, 3D mask
    with pytest.raises(ValueError, match="cannot both be provided"):
        model(x_4d, ctx, timestep=0.8, attention_mask=mask_bool, context_attention_bias=torch.zeros(1, 6))
    with pytest.raises(ValueError, match="exceeding float32 range"):
        model(x_4d, ctx, timestep=0.8, attention_mask=torch.tensor([[0.0, -1e300, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float64))
    with pytest.raises(ValueError, match="NaN or \\+inf"):
        model(x_4d, ctx, timestep=0.8, attention_mask=torch.tensor([[0.0, float("nan"), 0.0, 0.0, 0.0, 0.0]]))
    with pytest.raises(ValueError, match="strictly 0 or 1"):
        model(x_4d, ctx, timestep=0.8, attention_mask=torch.tensor([[1, 2, 1, 1, 1, 1]], dtype=torch.int64))
    with pytest.raises(ValueError, match="1D \\[S\\] or 2D"):
        model(x_4d, ctx, timestep=0.8, attention_mask=torch.ones(1, 1, 6))

    # 3) 5D [1, 16, 1, 15, 17] ref latent + 2x2 patched CodecOPSD (ceil(15/2)*ceil(17/2) = 72 tokens)
    ref_5d = torch.randn(1, 16, 1, 15, 17, dtype=torch.bfloat16)
    ref_5d_bad = torch.randn(1, 16, 2, 15, 17, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="temporal dim T=2 must be 1"):
        model(x_4d, ctx, timestep=0.8, ref_latents=[ref_5d_bad])

    # Mutation arm M-P2: unpatched 15*17=255 token mask MUST be rejected; patched 72-token mask MUST pass
    unpatched_b64 = pack_keep_mask_b64([True] * (15 * 17))
    with pytest.raises(ValueError, match="72"):
        model(
            x_4d, ctx, timestep=0.8, ref_latents=[ref_5d],
            ref_keep_masks=[{"orig_tokens": 15 * 17, "keep_mask_b64": unpatched_b64}],
        )

    patched_bits = [True if idx % 2 == 0 else False for idx in range(72)]
    patched_b64 = pack_keep_mask_b64(patched_bits)
    model.reset_request_state()
    model(
        x_4d, ctx, timestep=0.8, ref_latents=[ref_5d], ref_latents_method="offset",
        ref_keep_masks=[{"orig_tokens": 72, "keep_mask_b64": patched_b64}],
    )
    sess_opts = fake_v027_lib.sessions[-1]["options"]
    assert sess_opts["ref_latents_method"] == "offset"
    assert sess_opts["step_ref_keep_masks"] == [{"orig_tokens": 72, "keep_mask_b64": patched_b64}]
    assert fake_v027_lib.steps[-1]["kind"] == "step_refs"
    assert fake_v027_lib.steps[-1]["image_slots"] == [0]

    # Foreign kwargs rejected fail-closed
    for bad_k in ("rope_options", "frame_t_scales", "audio_frame_t_scales", "control", "concat_latent_image"):
        with pytest.raises(ValueError, match=bad_k):
            model(x_4d, ctx, timestep=0.8, **{bad_k: [1.0]})

    # Unsupported ref_latents_method rejected
    with pytest.raises(ValueError, match="Unsupported Qwen-Image ref_latents_method"):
        model(x_4d, ctx, timestep=0.8, ref_latents_method="index_timestep_zero_isolated")

    model.close()


# ── Wan 2.2 Forward (A14B T2V/I2V, TI2V-5B, Dual-Expert Router) & Pipelines ──


def test_wan22_variants_rope_frame_scales_dual_expert_and_pipelines(fake_v027_lib: Any, tmp_path: Path):
    # 1) A14B T2V + rope_options.scale_t + _supports_condition_select == False
    p_t2v = _write_mini_safetensors(tmp_path / "wan22-a14b-t2v-high-convrot.safetensors", _wan_tensors())
    m_high = QuantFuncWanTransformer3DModel.from_pretrained(
        p_t2v, lib=fake_v027_lib, api_key=_DUMMY_KEY, torch_dtype=torch.bfloat16
    )
    assert m_high._supports_condition_select is False
    assert m_high.variant == "a14b_t2v"
    assert m_high._spatial_scale() == 8
    with pytest.raises(UnsupportedError):
        m_high.set_refs_speedup(True)

    x_16 = torch.randn(1, 16, 3, 15, 17, dtype=torch.bfloat16)
    ctx = torch.randn(1, 10, 4096, dtype=torch.bfloat16)
    out_t2v = m_high(x_16, ctx, timestep=0.95, rope_options={"scale_t": 1.25, "scale_x": 0.0, "shift_y": 1.5})
    assert tuple(out_t2v.sample.shape) == (1, 16, 3, 15, 17)
    assert fake_v027_lib.sessions[-1]["width"] == 17 * 8
    assert fake_v027_lib.sessions[-1]["height"] == 15 * 8
    assert fake_v027_lib.sessions[-1]["options"]["num_frames"] == 9
    assert fake_v027_lib.sessions[-1]["options"]["rope_options"] == {"scale_t": 1.25, "scale_x": 0.0, "shift_y": 1.5}

    # 2) A14B I2V 36->16ch via concat_latent_image (20ch) and pre-concat (36ch)
    p_i2v = _write_mini_safetensors(
        tmp_path / "wan22-a14b-i2v-convrot.safetensors",
        _wan_tensors(dim=5120, in_dim=36, out_dim=16, ffn_dim=13824, naming="diffusers"),
    )
    m_i2v = QuantFuncWanTransformer3DModel.from_pretrained(
        p_i2v, lib=fake_v027_lib, api_key=_DUMMY_KEY, torch_dtype=torch.bfloat16
    )
    assert m_i2v.variant == "a14b_i2v"
    assert m_i2v.naming == "diffusers"
    out_i2v = m_i2v(x_16, ctx, timestep=0.8, concat_latent_image=torch.randn(1, 20, 3, 15, 17, dtype=torch.bfloat16))
    assert tuple(out_i2v.sample.shape) == (1, 16, 3, 15, 17)
    assert fake_v027_lib.steps[-1]["dims"] == [1, 36, 3, 15, 17]
    m_i2v.close()

    # 3) TI2V-5B 48->48ch + spatial_scale=16 + frame_t_scales / denoise_mask
    p_ti2v = _write_mini_safetensors(
        tmp_path / "wan22-ti2v-5b-a8w4.safetensors",
        _wan_tensors(dim=3072, in_dim=48, out_dim=48, ffn_dim=14336),
    )
    m_ti2v = QuantFuncWanTransformer3DModel.from_pretrained(
        p_ti2v, lib=fake_v027_lib, api_key=_DUMMY_KEY, torch_dtype=torch.bfloat16
    )
    assert m_ti2v.variant == "ti2v_5b"
    assert m_ti2v._spatial_scale() == 16
    x_48 = torch.randn(1, 48, 3, 8, 10, dtype=torch.bfloat16)
    dm = torch.ones(1, 1, 3, 8, 10, dtype=torch.float32)
    dm[:, :, 0] = 0.0
    out_ti2v = m_ti2v(x_48, ctx, timestep=0.7, denoise_mask=dm)
    assert tuple(out_ti2v.sample.shape) == (1, 48, 3, 8, 10)
    assert fake_v027_lib.sessions[-1]["width"] == 10 * 16
    assert fake_v027_lib.sessions[-1]["height"] == 8 * 16
    assert fake_v027_lib.sessions[-1]["options"]["frame_t_scales"] == [0.0, 1.0, 1.0]

    # Reject all unsupported foreign kwargs on Wan 2.2
    for bad_k, bad_v in (
        ("clip_vision_output", object()),
        ("clip_fea", torch.zeros(1, 257, 1280)),
        ("time_dim_concat", torch.zeros(1, 16, 1, 8, 8)),
        ("reference_latents", [torch.zeros(1, 16, 1, 8, 8)]),
        ("context_latents", [torch.zeros(1, 16, 3, 8, 8)]),
        ("concat_mask_index", 16),
        ("vace_context", torch.zeros(1, 96, 3, 8, 8)),
        ("camera_conditions", torch.zeros(1, 6, 3, 8, 8)),
        ("audio_embed", torch.zeros(1, 16, 1024)),
        ("control", object()),
        ("context_attention_bias", torch.zeros(1, 10)),
        ("ref_latents_method", "index"),
        ("additional_t_cond", 0),
        ("condition_select", {"enabled": True}),
    ):
        with pytest.raises(ValueError, match=bad_k):
            m_ti2v(x_48, ctx, timestep=0.7, **{bad_k: bad_v})

    # 4) Dual-expert router & native pipelines dry-run
    p_low = _write_mini_safetensors(tmp_path / "wan22-a14b-t2v-low-convrot.safetensors", _wan_tensors())
    m_low = QuantFuncWanTransformer3DModel.from_pretrained(
        p_low, lib=fake_v027_lib, api_key=_DUMMY_KEY, torch_dtype=torch.bfloat16
    )
    router = Wan22DualExpertRouter(m_high, m_low, boundary_ratio=WAN22_A14B_DEFAULT_BOUNDARY_RATIO)
    assert router.select_expert(0.95) is m_high
    assert router.select_expert(0.50) is m_low

    vae_16 = _FakeWanVAE(channels=16, spatial=8)
    vae_48 = _FakeWanVAE(channels=48, spatial=16)
    assert len(build_wan22_sigmas(4, shift=WAN22_DEFAULT_SHIFT)) == 5
    sigmas_qi = build_qwen_image_sigmas(8, shift=QWEN_IMAGE_DEFAULT_SHIFT)
    assert len(sigmas_qi) == 9
    assert sigmas_qi[0] == pytest.approx(1.0, abs=1e-12)
    assert sigmas_qi[-1] == 0.0
    e_qi = math.exp(QWEN_IMAGE_DEFAULT_SHIFT)
    for i in range(1, 8):
        t = 1.0 - (i / 8)
        assert sigmas_qi[i] == pytest.approx(e_qi / (e_qi + (1.0 / t - 1.0)), abs=1e-12)
    assert sigmas_qi[1] == pytest.approx(0.9567236446368635, abs=1e-6)
    # Mutation arm: unexponentiated shift=1.15 yields ~0.8895 at step 1 (>2.5x oversized step-0 dt)
    bad_qi = sampling_sigmas.build_linear_sigmas(8, shift=QWEN_IMAGE_DEFAULT_SHIFT)
    assert abs(sigmas_qi[1] - bad_qi[1]) > 0.06
    assert abs(bad_qi[0] - bad_qi[1]) / abs(sigmas_qi[0] - sigmas_qi[1]) > 2.5
    # Boundary shift=0.0 -> exp(0.0) == 1.0 (unshifted linear sigmas)
    assert build_qwen_image_sigmas(8, shift=0.0) == pytest.approx(
        sampling_sigmas.build_linear_sigmas(8, shift=1.0), abs=1e-12
    )
    # Negative / NaN / inf / bool / overflow shifts & bad num_steps fail closed
    for bad_shift in (-0.1, -1.0, float("nan"), float("inf"), float("-inf"), True, False, "1.15", 10000.0):
        with pytest.raises(ValueError):
            build_qwen_image_sigmas(8, shift=bad_shift)  # type: ignore[arg-type]
    for bad_steps in (0, -1, True, False, 4.5):
        with pytest.raises(ValueError):
            build_qwen_image_sigmas(bad_steps, shift=QWEN_IMAGE_DEFAULT_SHIFT)  # type: ignore[arg-type]

    enc_48 = encode_wan22_latent(vae_48, torch.rand(1, 3, 9, 128, 160))
    assert tuple(enc_48.shape) == (1, 48, 3, 8, 10)
    assert tuple(decode_wan22_latent(vae_48, enc_48).shape) == (1, 3, 9, 128, 160)

    wan_pipe = QuantFuncWanPipeline(transformer=m_high, transformer_2=m_low, vae=vae_16)
    wan_res = wan_pipe(
        prompt_embeds=ctx,
        width=64,
        height=64,
        num_frames=9,
        num_inference_steps=2,
        guidance_scale=1.0,
        output_type="pt",
    )
    assert tuple(wan_res.frames.shape) == (1, 3, 9, 64, 64)
    wan_pipe.close()
    m_ti2v.close()

    # Qwen-Image pipeline + VAE dry-run
    p_qi = _write_mini_safetensors(tmp_path / "qi_pipe.safetensors", _qi_tensors())
    qi_xfm = QuantFuncQwenImageTransformer2DModel.from_pretrained(
        p_qi, lib=fake_v027_lib, api_key=_DUMMY_KEY, torch_dtype=torch.bfloat16
    )
    enc_qi = encode_qwen_image_latent(vae_16, torch.rand(1, 3, 64, 64))
    assert tuple(enc_qi.shape) == (1, 16, 1, 8, 8)
    assert tuple(decode_qwen_image_latent(vae_16, enc_qi).shape) == (1, 3, 1, 64, 64)
    qi_pipe = QuantFuncQwenImagePipeline(transformer=qi_xfm, vae=vae_16)
    assert qi_pipe.scheduler.config["shift"] == pytest.approx(math.exp(QWEN_IMAGE_DEFAULT_SHIFT), abs=1e-12)
    qi_res = qi_pipe(
        prompt_embeds=torch.randn(1, 6, 3584, dtype=torch.bfloat16),
        width=64,
        height=64,
        num_inference_steps=8,
        guidance_scale=1.0,
        output_type="pt",
    )
    assert tuple(qi_res.images.shape) == (1, 3, 1, 64, 64)
    assert qi_pipe.scheduler.sigmas.tolist() == pytest.approx(
        build_qwen_image_sigmas(8, shift=QWEN_IMAGE_DEFAULT_SHIFT), abs=1e-6
    )
    qi_pipe.close()


def test_qwen_image_pipeline_ref_pixels_preservation_and_close(
    tmp_path: Path, fake_v027_lib: Any
) -> None:
    """Qwen-Image pipeline preserves pre-set set_ref_pixels, accepts ref_pixels/ref_keep_masks, and closes VAE idempotently."""
    from quantfunc.accelerate.hooks import attach_session_hooks

    p_qi = _write_mini_safetensors(tmp_path / "qi_refpix.safetensors", _qi_tensors())
    qi_xfm = QuantFuncQwenImageTransformer2DModel.from_pretrained(
        p_qi, lib=fake_v027_lib, api_key=_DUMMY_KEY, torch_dtype=torch.bfloat16, refs_speedup=True
    )

    vae_close_calls = 0

    class _ClosableVae:
        def close(self) -> None:
            nonlocal vae_close_calls
            vae_close_calls += 1

    qi_pipe = QuantFuncQwenImagePipeline(transformer=qi_xfm, vae=_ClosableVae())
    attach_session_hooks(qi_pipe)

    ref_lat = torch.randn(1, 16, 1, 20, 20, dtype=torch.bfloat16)
    ref_pix = torch.zeros(1, 3, 320, 320, dtype=torch.float32)
    ref_pix[..., :160, :160] = torch.rand(1, 3, 160, 160, dtype=torch.float32)
    pe = torch.randn(1, 6, 3584, dtype=torch.bfloat16)

    # 1. Pre-injected xfm.set_ref_pixels(...) MUST survive pipeline __call__ (not wiped by reset_request_state)
    qi_xfm.set_ref_pixels([ref_pix])
    seen_staged: list[Any] = []
    qi_pipe(
        prompt_embeds=pe,
        ref_latents=[ref_lat],
        width=64,
        height=64,
        num_inference_steps=2,
        guidance_scale=1.0,
        output_type="latent",
        callback_on_step_end=lambda _i, _s, _l: seen_staged.append(qi_xfm._staged_schedule),
    )
    assert qi_xfm._active_ref_pixels is not None
    assert all(s is not None for s in seen_staged)
    sess_opts_1 = fake_v027_lib.sessions[-1]["options"]
    assert "step_ref_keep_masks" in sess_opts_1 and "cond_select_schedule" in sess_opts_1

    # 2. Direct ref_pixels & ref_keep_masks kwargs forwarded cleanly on both non-CFG and CFG paths
    qi_xfm.set_ref_pixels(None)
    qi_pipe(
        prompt_embeds=pe,
        negative_prompt_embeds=pe,
        ref_latents=[ref_lat],
        ref_pixels=[ref_pix],
        width=64,
        height=64,
        num_inference_steps=2,
        guidance_scale=3.0,
        output_type="latent",
    )
    sess_opts_2 = fake_v027_lib.sessions[-1]["options"]
    assert "step_ref_keep_masks" in sess_opts_2 and "cond_select_schedule" in sess_opts_2

    # Explicit ref_keep_masks (all-True 16 tokens for 8x8 latent with patch_size=2 -> 4x4=16 tokens)
    ref_lat_small = torch.randn(1, 16, 1, 8, 8, dtype=torch.bfloat16)
    qi_pipe(
        prompt_embeds=pe,
        ref_latents=[ref_lat_small],
        ref_keep_masks=[[True] * 16],
        width=64,
        height=64,
        num_inference_steps=2,
        guidance_scale=1.0,
        output_type="latent",
    )
    sess_opts_3 = fake_v027_lib.sessions[-1]["options"]
    assert sess_opts_3["step_ref_keep_masks"][0]["orig_tokens"] == 16

    # 3. Idempotent close() releases both transformer and optional closable VAE
    qi_pipe.close()
    assert qi_xfm._closed is True
    assert vae_close_calls == 1
    qi_pipe.close()
    assert qi_xfm._closed is True


def test_wan_pipeline_reset_order_and_immediate_dual_expert_boundary_close(
    tmp_path: Path,
) -> None:
    """Wan pipeline resets BEFORE set_timesteps (preserving staged_schedule) and closes High expert immediately at boundary."""
    from conftest import FakeQFLib

    from quantfunc.accelerate.hooks import attach_session_hooks

    p_hi = _write_mini_safetensors(tmp_path / "wan_hi_handoff.safetensors", _wan_tensors(in_dim=16))
    p_lo = _write_mini_safetensors(tmp_path / "wan_lo_handoff.safetensors", _wan_tensors(in_dim=16))
    lib_hi = FakeQFLib(engine_version=(0, 0, 27))
    lib_lo = FakeQFLib(engine_version=(0, 0, 27))
    hi_xfm = QuantFuncWanTransformer3DModel.from_pretrained(
        p_hi, lib=lib_hi, api_key=_DUMMY_KEY, torch_dtype=torch.bfloat16
    )
    lo_xfm = QuantFuncWanTransformer3DModel.from_pretrained(
        p_lo, lib=lib_lo, api_key=_DUMMY_KEY, torch_dtype=torch.bfloat16
    )

    vae_close_calls = 0

    class _ClosableVae:
        def close(self) -> None:
            nonlocal vae_close_calls
            vae_close_calls += 1

    wan_pipe = QuantFuncWanPipeline(
        transformer=hi_xfm,
        transformer_2=lo_xfm,
        vae=_ClosableVae(),
        boundary_ratio=0.75,
    )
    attach_session_hooks(wan_pipe)

    # Sigmas: step 0 (1.0 >= 0.75 -> hi), step 1 (0.8 >= 0.75 -> hi, LAST hi step!),
    # step 2 (0.5 < 0.75 -> lo), step 3 (0.2 < 0.75 -> lo)
    step_snapshots: list[dict[str, Any]] = []

    def _on_step(step_idx: int, sig: float, _lat: torch.Tensor) -> None:
        step_snapshots.append(
            {
                "step": step_idx,
                "sig": sig,
                "hi_sched": hi_xfm._staged_schedule is not None,
                "lo_sched": lo_xfm._staged_schedule is not None,
                "hi_ended": lib_hi.sessions[-1]["ended"] if lib_hi.sessions else None,
                "lo_sessions": len(lib_lo.sessions),
            }
        )

    pe = torch.randn(1, 8, 4096, dtype=torch.bfloat16)
    wan_pipe(
        prompt_embeds=pe,
        width=64,
        height=64,
        num_frames=5,
        sigmas=[1.0, 0.8, 0.5, 0.2, 0.0],
        guidance_scale=1.0,
        output_type="latent",
        callback_on_step_end=_on_step,
    )

    assert len(step_snapshots) == 4
    # reset_request_state() ran BEFORE set_timesteps(), so hook-staged schedules stayed intact!
    assert all(s["hi_sched"] and s["lo_sched"] for s in step_snapshots)
    # Step 0 (hi, followed by hi): hi session still open
    assert step_snapshots[0]["hi_ended"] is False and step_snapshots[0]["lo_sessions"] == 0
    # Step 1 (hi, followed by lo): hi session closed IMMEDIATELY at boundary BEFORE lo opened!
    assert step_snapshots[1]["hi_ended"] is True and step_snapshots[1]["lo_sessions"] == 0
    # Steps 2..3 (lo): lo ran and all sessions closed cleanly at completion
    assert len(lib_lo.sessions) >= 1
    assert all(s["ended"] for s in lib_hi.sessions)
    assert all(s["ended"] for s in lib_lo.sessions)

    # Single-expert zero regression + idempotent close()
    lib_single = FakeQFLib(engine_version=(0, 0, 27))
    single_xfm = QuantFuncWanTransformer3DModel.from_pretrained(
        p_hi, lib=lib_single, api_key=_DUMMY_KEY, torch_dtype=torch.bfloat16
    )
    single_pipe = QuantFuncWanPipeline(transformer=single_xfm)
    single_pipe(
        prompt_embeds=pe,
        width=64,
        height=64,
        num_frames=5,
        num_inference_steps=2,
        guidance_scale=1.0,
        output_type="latent",
    )
    assert len(lib_single.sessions) == 1 and lib_single.sessions[0]["ended"] is True
    single_pipe.close()
    single_pipe.close()
    assert single_xfm._closed is True

    wan_pipe.close()
    assert hi_xfm._closed is True and lo_xfm._closed is True
    assert vae_close_calls == 1
    wan_pipe.close()


def test_wan22_native_b2_cfg_batching_ti2v_a14b_i2v_and_vram_guard(
    tmp_path: Path, fake_v027_lib: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R8: Wan 2.2 native B=2 CFG (TI2V-5B 48ch, A14B dual-expert T2V, A14B I2V 36->16ch) + <12 GB VRAM guard."""
    from conftest import FakeQFLib

    pos_emb = torch.randn(1, 16, 4096, dtype=torch.bfloat16)
    neg_emb = torch.randn(1, 16, 4096, dtype=torch.bfloat16)
    neg_mismatch = torch.randn(1, 12, 4096, dtype=torch.bfloat16)

    # 1. TI2V-5B 48ch with CFG=5.0 + denoise_mask -> 4 native B=2 steps (packed context [1, 32, 4096], stable key)!
    p_ti2v = _write_mini_safetensors(
        tmp_path / "wan_ti2v_b2.safetensors",
        _wan_tensors(dim=3072, in_dim=48, out_dim=48, ffn_dim=14336),
    )
    m_ti2v = QuantFuncWanTransformer3DModel.from_pretrained(
        p_ti2v, lib=fake_v027_lib, api_key=_DUMMY_KEY, torch_dtype=torch.bfloat16
    )
    pipe_ti2v = QuantFuncWanPipeline(transformer=m_ti2v)
    dm = torch.ones(1, 1, 3, 8, 10, dtype=torch.float32)
    dm[:, :, 0] = 0.0
    fake_v027_lib.steps.clear()
    res_ti2v = pipe_ti2v(
        prompt_embeds=pos_emb,
        negative_prompt_embeds=neg_emb,
        denoise_mask=dm,
        width=160,
        height=128,
        num_frames=9,
        num_inference_steps=4,
        guidance_scale=5.0,
        output_type="latent",
    )
    assert tuple(res_ti2v.frames.shape) == (1, 48, 3, 8, 10)
    assert len(fake_v027_lib.steps) == 4
    ti2v_keys = [s["cfg_context_key"] for s in fake_v027_lib.steps]
    assert len(set(ti2v_keys)) == 1 and ti2v_keys[0] != 0
    assert all(
        s["dims"] == [2, 48, 3, 8, 10] and s["context_dims"] == [1, 32, 4096]
        for s in fake_v027_lib.steps
    )
    assert fake_v027_lib.sessions[-1]["options"]["frame_t_scales"] == [0.0, 1.0, 1.0]

    # 2. A14B dual-expert T2V with CFG=5.0 -> 2 batched B=2 calls on High, 2 batched B=2 calls on Low!
    p_hi = _write_mini_safetensors(tmp_path / "wan_a14b_hi_b2.safetensors", _wan_tensors(in_dim=16, out_dim=16))
    p_lo = _write_mini_safetensors(tmp_path / "wan_a14b_lo_b2.safetensors", _wan_tensors(in_dim=16, out_dim=16))
    lib_hi = FakeQFLib(engine_version=(0, 0, 27))
    lib_lo = FakeQFLib(engine_version=(0, 0, 27))
    m_hi = QuantFuncWanTransformer3DModel.from_pretrained(
        p_hi, lib=lib_hi, api_key=_DUMMY_KEY, torch_dtype=torch.bfloat16
    )
    m_lo = QuantFuncWanTransformer3DModel.from_pretrained(
        p_lo, lib=lib_lo, api_key=_DUMMY_KEY, torch_dtype=torch.bfloat16
    )
    pipe_dual = QuantFuncWanPipeline(transformer=m_hi, transformer_2=m_lo, boundary_ratio=0.75)
    res_dual = pipe_dual(
        prompt_embeds=pos_emb,
        negative_prompt_embeds=neg_emb,
        width=64,
        height=64,
        num_frames=5,
        sigmas=[1.0, 0.8, 0.5, 0.2, 0.0],
        guidance_scale=5.0,
        output_type="latent",
    )
    assert tuple(res_dual.frames.shape) == (1, 16, 2, 8, 8)
    assert len(lib_hi.steps) == 2 and len(lib_lo.steps) == 2
    assert all(s["dims"] == [2, 16, 2, 8, 8] and s["context_dims"] == [1, 32, 4096] for s in lib_hi.steps)
    assert all(s["dims"] == [2, 16, 2, 8, 8] and s["context_dims"] == [1, 32, 4096] for s in lib_lo.steps)
    assert all(s["ended"] for s in lib_hi.sessions) and all(s["ended"] for s in lib_lo.sessions)
    pipe_dual.close()

    # 3. A14B I2V 36->16ch with broadcast [1, 20, T, H, W] concat_latent_image -> native B=2 CFG!
    p_i2v = _write_mini_safetensors(tmp_path / "wan_i2v_b2.safetensors", _wan_tensors(in_dim=36, out_dim=16))
    m_i2v = QuantFuncWanTransformer3DModel.from_pretrained(
        p_i2v, lib=fake_v027_lib, api_key=_DUMMY_KEY, torch_dtype=torch.bfloat16
    )
    pipe_i2v = QuantFuncWanPipeline(transformer=m_i2v)
    c_img = torch.randn(1, 20, 2, 8, 8, dtype=torch.bfloat16)
    fake_v027_lib.steps.clear()
    res_i2v = pipe_i2v(
        prompt_embeds=pos_emb,
        negative_prompt_embeds=neg_emb,
        concat_latent_image=c_img,
        width=64,
        height=64,
        num_frames=5,
        num_inference_steps=3,
        guidance_scale=5.0,
        output_type="latent",
    )
    assert tuple(res_i2v.frames.shape) == (1, 16, 2, 8, 8)
    assert len(fake_v027_lib.steps) == 3
    assert all(
        s["dims"] == [2, 36, 2, 8, 8] and s["context_dims"] == [1, 32, 4096]
        for s in fake_v027_lib.steps
    )
    pipe_i2v.close()

    # 4. Mismatched pos/neg shapes -> auto-falls back to serial B=1x2 (8 calls)!
    fake_v027_lib.steps.clear()
    pipe_ti2v(
        prompt_embeds=pos_emb,
        negative_prompt_embeds=neg_mismatch,
        width=160,
        height=128,
        num_frames=9,
        num_inference_steps=4,
        guidance_scale=5.0,
        output_type="latent",
    )
    assert len(fake_v027_lib.steps) == 8
    assert all(s["dims"][0] == 1 for s in fake_v027_lib.steps)

    # 5. < 12 GB vram_budget_mb (6/8/10 GB) & block_offload -> auto-fallback to serial B=1x2; >= 12 GB -> B=2!
    for budget_mb, exp_calls in ((6144, 8), (8192, 8), (10240, 8), (12288, 4)):
        fake_v027_lib.steps.clear()
        m_b = QuantFuncWanTransformer3DModel.from_pretrained(
            p_ti2v,
            lib=fake_v027_lib,
            api_key=_DUMMY_KEY,
            vram_budget_mb=budget_mb,
            torch_dtype=torch.bfloat16,
        )
        pipe_b = QuantFuncWanPipeline(transformer=m_b)
        pipe_b(
            prompt_embeds=pos_emb,
            negative_prompt_embeds=neg_emb,
            width=160,
            height=128,
            num_frames=9,
            num_inference_steps=4,
            guidance_scale=5.0,
            output_type="latent",
        )
        assert len(fake_v027_lib.steps) == exp_calls
        exp_b = 2 if exp_calls == 4 else 1
        assert all(s["dims"][0] == exp_b for s in fake_v027_lib.steps)
        pipe_b.close()

    fake_v027_lib.steps.clear()
    m_blk = QuantFuncWanTransformer3DModel.from_pretrained(
        p_ti2v,
        lib=fake_v027_lib,
        api_key=_DUMMY_KEY,
        offload_mode="block_offload",
        torch_dtype=torch.bfloat16,
    )
    pipe_blk = QuantFuncWanPipeline(transformer=m_blk)
    pipe_blk(
        prompt_embeds=pos_emb,
        negative_prompt_embeds=neg_emb,
        width=160,
        height=128,
        num_frames=9,
        num_inference_steps=4,
        guidance_scale=5.0,
        output_type="latent",
    )
    assert len(fake_v027_lib.steps) == 8
    assert all(s["dims"][0] == 1 for s in fake_v027_lib.steps)
    pipe_blk.close()

    # 6. Physical CUDA VRAM guard: 6/10 GB or < 2 GiB free -> False; 12/24 GB -> True!
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev=None: (5 * 1024**3, 6 * 1024**3))
    assert m_ti2v._can_use_batched_cfg_b2(torch.device("cuda:0")) is False
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev=None: (8 * 1024**3, 10 * 1024**3))
    assert m_ti2v._can_use_batched_cfg_b2(torch.device("cuda:0")) is False
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev=None: (1 * 1024**3, 24 * 1024**3))
    assert m_ti2v._can_use_batched_cfg_b2(torch.device("cuda:0")) is False
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev=None: (6 * 1024**3, 12 * 1024**3))
    assert m_ti2v._can_use_batched_cfg_b2(torch.device("cuda:0")) is True

    # 7. Explicit session max_context_dims[1] < 2 * S_txt & B=3 direct calls fall back to serial B=1 cleanly!
    x_b2 = torch.randn(2, 48, 3, 8, 10, dtype=torch.bfloat16)
    c_b2 = torch.cat([pos_emb, neg_emb], dim=0).contiguous()
    fake_v027_lib.steps.clear()
    with m_ti2v.sampling_session(width=160, height=128, num_steps=2, max_context_dims=(1, 24, 4096)):
        out_fb = m_ti2v(x_b2, c_b2, timestep=0.7)
    assert tuple(out_fb.sample.shape) == (2, 48, 3, 8, 10)
    assert len(fake_v027_lib.steps) == 2
    assert all(s["dims"][0] == 1 for s in fake_v027_lib.steps)

    fake_v027_lib.steps.clear()
    x_b3 = torch.randn(3, 48, 3, 8, 10, dtype=torch.bfloat16)
    c_b3 = torch.randn(3, 16, 4096, dtype=torch.bfloat16)
    out_b3 = m_ti2v(x_b3, c_b3, timestep=0.7)
    assert tuple(out_b3.sample.shape) == (3, 48, 3, 8, 10)
    assert len(fake_v027_lib.steps) == 3
    assert all(s["dims"][0] == 1 for s in fake_v027_lib.steps)
    pipe_ti2v.close()


# ── SDK Static Layering, Zero-Geometry & OpSec Gates ─────────────────────────


def test_sdk_layering_zero_geometry_and_opsec_hygiene():
    hy_path = REPO_ROOT / "tests" / "test_layering_and_hygiene.py"
    hy_spec = importlib.util.spec_from_file_location("_sdk_d1_hygiene_mod", hy_path)
    assert hy_spec is not None and hy_spec.loader is not None
    hy = importlib.util.module_from_spec(hy_spec)
    sys.modules[hy_spec.name] = hy
    hy_spec.loader.exec_module(hy)

    assert hy.check_layering_dag(REPO_ROOT) == []
    assert hy.check_no_hardcoded_model_geometry(REPO_ROOT) == []
    assert hy.check_no_real_api_keys(REPO_ROOT) == []
    assert hy.check_public_opsec_ip_hygiene(REPO_ROOT) == []


def test_wan22_dual_expert_router_polymorphic_accel_forwarding(fake_v027_lib: Any, tmp_path: Path) -> None:
    """S03: Wan22DualExpertRouter forwards canonical methods/properties/cache_context atomically to both experts."""
    from quantfunc.core.sol import SolConfig

    p_hi = _write_mini_safetensors(tmp_path / "wan_router_hi.safetensors", _wan_tensors(dim=5120, in_dim=16, out_dim=16))
    p_lo = _write_mini_safetensors(tmp_path / "wan_router_lo.safetensors", _wan_tensors(dim=5120, in_dim=16, out_dim=16))
    hi = QuantFuncWanTransformer3DModel.from_pretrained(p_hi, lib=fake_v027_lib, api_key=_DUMMY_KEY, torch_dtype=torch.bfloat16)
    lo = QuantFuncWanTransformer3DModel.from_pretrained(p_lo, lib=fake_v027_lib, api_key=_DUMMY_KEY, torch_dtype=torch.bfloat16)
    router = Wan22DualExpertRouter(hi, lo, boundary_ratio=0.875)
    try:
        # Canonical methods forward to both experts
        router.set_cache(block_cache=0.03, step_cache=0.05)
        assert router.block_cache == pytest.approx(0.03)
        assert router.step_cache == pytest.approx(0.05)
        assert hi.block_cache == pytest.approx(0.03) and lo.block_cache == pytest.approx(0.03)
        assert hi.step_cache == pytest.approx(0.05) and lo.step_cache == pytest.approx(0.05)

        router.set_sol("balanced")
        assert isinstance(router.sol_config, SolConfig) and router.sol_config.enabled is True
        assert hi.sol_config == lo.sol_config == router.sol_config

        router.set_attention_backend("int8")
        assert router.attention_backend == hi.attention_backend == lo.attention_backend == "int8"

        router.set_quality_enhance(True)
        assert router.quality_enhance is True and hi.quality_enhance is True and lo.quality_enhance is True

        # Canonical properties mirror setter forwarding to both experts
        router.step_cache = 0.02
        router.block_cache = 0.04
        router.sol_config = SolConfig.from_profile("off")
        router.attention_backend = "fp16"
        router.quality_enhance = False
        assert hi.step_cache == pytest.approx(0.02) and lo.step_cache == pytest.approx(0.02)
        assert hi.block_cache == pytest.approx(0.04) and lo.block_cache == pytest.approx(0.04)
        assert hi.sol_config is not None and not hi.sol_config.enabled
        assert lo.sol_config is not None and not lo.sol_config.enabled
        assert hi.attention_backend == "fp16" and lo.attention_backend == "fp16"
        assert hi.quality_enhance is False and lo.quality_enhance is False

        # cache_context isolates and restores both experts cleanly (including on exception)
        assert hi._active_cache_context is None and lo._active_cache_context is None
        with router.cache_context("cond"):
            assert hi._active_cache_context == "cond" and lo._active_cache_context == "cond"
            with router.cache_context("uncond"):
                assert hi._active_cache_context == "uncond" and lo._active_cache_context == "uncond"
            assert hi._active_cache_context == "cond" and lo._active_cache_context == "cond"
        assert hi._active_cache_context is None and lo._active_cache_context is None

        with pytest.raises(RuntimeError, match="boom"):
            with router.cache_context("transient"):
                assert hi._active_cache_context == "transient" and lo._active_cache_context == "transient"
                raise RuntimeError("boom")
        assert hi._active_cache_context is None and lo._active_cache_context is None

        # Negative: invalid values fail closed and never desync the two experts
        with pytest.raises(ValueError):
            router.set_cache(step_cache=-0.1)
        with pytest.raises(ValueError):
            router.set_cache(block_cache=float("nan"))
        with pytest.raises(ValueError):
            router.set_sol("nonexistent_profile")
        with pytest.raises(ValueError):
            router.set_attention_backend("invalid_backend")
        with pytest.raises(ValueError):
            router.set_quality_enhance("yes")  # type: ignore[arg-type]
        assert hi.step_cache == lo.step_cache == pytest.approx(0.02)
        assert hi.block_cache == lo.block_cache == pytest.approx(0.04)
        assert hi.attention_backend == lo.attention_backend == "fp16"
        assert hi.quality_enhance is False and lo.quality_enhance is False

        # Non-canonical setter names must NOT exist on the router
        for bad_attr in ("set_step_cache", "set_block_cache", "set_sol_config"):
            assert not hasattr(router, bad_attr)
    finally:
        router.close()


def test_dual_expert_router_refine_atomic_and_no_sibling_erase(
    fake_v027_lib: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """S06 + M-S3: Wan22DualExpertRouter atomic set_refine_options rollback & non-clobbering single-property setters."""
    p_hi = _write_mini_safetensors(tmp_path / "wan_ref_hi.safetensors", _wan_tensors(dim=5120, in_dim=16, out_dim=16))
    p_lo = _write_mini_safetensors(tmp_path / "wan_ref_lo.safetensors", _wan_tensors(dim=5120, in_dim=16, out_dim=16))
    hi = QuantFuncWanTransformer3DModel.from_pretrained(p_hi, lib=fake_v027_lib, api_key=_DUMMY_KEY, torch_dtype=torch.bfloat16)
    lo = QuantFuncWanTransformer3DModel.from_pretrained(p_lo, lib=fake_v027_lib, api_key=_DUMMY_KEY, torch_dtype=torch.bfloat16)
    router = Wan22DualExpertRouter(hi, lo, boundary_ratio=0.875)
    try:
        assert not hasattr(router, "refine_algo")
        with pytest.raises(TypeError, match="refine_algo"):
            router.set_refine_options(refine_step_pct=20.0, refine_algo="2xq4", refine_step_anchor="last")  # type: ignore[call-arg]

        router.set_refine_options(refine_step_pct=20.0, refine_step_anchor="last")
        assert hi._snapshot_refine_options() == (20.0, "last")
        assert lo._snapshot_refine_options() == (20.0, "last")
        assert (router.refine_step_pct, router.refine_step_anchor) == (20.0, "last")

        # Single-property setters MUST preserve sibling fields on both experts
        router.refine_step_pct = 10.0
        assert hi._snapshot_refine_options() == (10.0, "last")
        assert lo._snapshot_refine_options() == (10.0, "last")

        router.refine_step_anchor = "first"
        assert hi._snapshot_refine_options() == (10.0, "first")
        assert lo._snapshot_refine_options() == (10.0, "first")

        # Atomic rollback: when low expert raises, high expert rolls back ALL fields
        with monkeypatch.context() as mp:
            mp.setattr(
                lo,
                "set_refine_options",
                lambda **_kw: (_ for _ in ()).throw(RuntimeError("low expert failed")),
            )
            with pytest.raises(RuntimeError, match="low expert failed"):
                router.set_refine_options(refine_step_pct=35.0, refine_step_anchor="last")
        assert hi._snapshot_refine_options() == (10.0, "first")
        assert lo._snapshot_refine_options() == (10.0, "first")

        # Mutation M-S3: naive setter passing None for siblings erases refine_step_anchor -> RED!
        router.set_refine_options(refine_step_pct=20.0, refine_step_anchor="last")
        naive_prop = property(
            fget=Wan22DualExpertRouter.refine_step_pct.fget,
            fset=lambda self_r, val: self_r.set_refine_options(refine_step_pct=val),
        )
        with monkeypatch.context() as mp:
            mp.setattr(Wan22DualExpertRouter, "refine_step_pct", naive_prop)
            router.refine_step_pct = 10.0
            with pytest.raises(AssertionError):
                assert hi._snapshot_refine_options() == (10.0, "last")
    finally:
        router.close()


def test_qwen_image_and_wan_fp32_interstep_latents_and_precision(
    fake_v027_lib: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S4: Qwen-Image and Wan keep inter-step latents FP32 (incl. Wan batched CFG lat_b2), cond/refs BF16, and fail closed."""
    sigs_8 = [1.0 - i / 8.0 for i in range(9)]

    # 1. Qwen-Image
    p_qi = _write_mini_safetensors(tmp_path / "qi_fp32.safetensors", _qi_tensors())
    qi_xfm = QuantFuncQwenImageTransformer2DModel.from_pretrained(
        p_qi, lib=fake_v027_lib, api_key=_DUMMY_KEY, torch_dtype=torch.bfloat16
    )
    qi_pipe = QuantFuncQwenImagePipeline(transformer=qi_xfm)
    qi_seen: list[dict[str, Any]] = []

    def _spy_qi(hidden_states: torch.Tensor, prompt_embeds: torch.Tensor, **kw: Any) -> SimpleNamespace:
        refs = kw.get("ref_latents")
        qi_seen.append(
            {
                "x_dtype": hidden_states.dtype,
                "ctx_dtype": prompt_embeds.dtype,
                "ref_dtypes": [r.dtype for r in refs] if refs is not None else [],
            }
        )
        return SimpleNamespace(sample=torch.full_like(hidden_states, 1e-3, dtype=torch.bfloat16))

    monkeypatch.setattr(qi_xfm, "forward", _spy_qi)
    qi_pos = torch.randn(1, 6, 3584, dtype=torch.bfloat16)
    qi_neg = torch.randn(1, 6, 3584, dtype=torch.bfloat16)
    qi_ref = torch.randn(1, 16, 1, 8, 8, dtype=torch.bfloat16)
    try:
        for init_lat in (
            None,
            torch.ones((1, 16, 1, 8, 8), dtype=torch.bfloat16),
            torch.ones((1, 16, 1, 8, 8), dtype=torch.float32),
        ):
            cb_dtypes: list[torch.dtype] = []
            qi_seen.clear()
            out_qi = qi_pipe(
                prompt_embeds=qi_pos,
                negative_prompt_embeds=qi_neg,
                ref_latents=[qi_ref],
                latents=init_lat,
                width=64,
                height=64,
                sigmas=sigs_8,
                guidance_scale=3.0,
                output_type="latent",
                callback_on_step_end=lambda _i, _s, lat: cb_dtypes.append(lat.dtype),
            )
            assert out_qi.images.dtype == torch.float32
            assert cb_dtypes == [torch.float32] * 8
            assert len(qi_seen) == 16
            assert all(c["x_dtype"] == torch.float32 for c in qi_seen)
            assert all(c["ctx_dtype"] == torch.bfloat16 for c in qi_seen)
            assert all(c["ref_dtypes"] == [torch.bfloat16] for c in qi_seen)
            if init_lat is not None:
                assert float((out_qi.images - 0.999).abs().max().item()) < 1e-5

        for bad_lat in (
            torch.zeros((1, 16, 1, 8, 8), dtype=torch.int64),
            torch.zeros((1, 16, 1, 8, 8), dtype=torch.bool),
            "bad",
            [1.0],
        ):
            with pytest.raises(ValueError, match="floating-point"):
                qi_pipe(
                    prompt_embeds=qi_pos,
                    latents=bad_lat,  # type: ignore[arg-type]
                    width=64,
                    height=64,
                    num_inference_steps=2,
                    output_type="latent",
                )
    finally:
        qi_xfm.close()

    # 2. Wan (both batched CFG lat_b2 and serial CFG paths)
    p_wan = _write_mini_safetensors(
        tmp_path / "wan_fp32.safetensors", _wan_tensors(dim=3072, in_dim=48, out_dim=48, ffn_dim=14336)
    )
    wan_xfm = QuantFuncWanTransformer3DModel.from_pretrained(
        p_wan, lib=fake_v027_lib, api_key=_DUMMY_KEY, torch_dtype=torch.bfloat16
    )
    wan_pipe = QuantFuncWanPipeline(transformer=wan_xfm)
    wan_seen: list[dict[str, Any]] = []

    def _spy_wan(hidden_states: torch.Tensor, prompt_embeds: torch.Tensor, **kw: Any) -> SimpleNamespace:
        concat_lat = kw.get("concat_latent_image")
        wan_seen.append(
            {
                "b": int(hidden_states.shape[0]),
                "x_dtype": hidden_states.dtype,
                "ctx_dtype": prompt_embeds.dtype,
                "concat_dtype": concat_lat.dtype if torch.is_tensor(concat_lat) else None,
            }
        )
        return SimpleNamespace(sample=torch.full_like(hidden_states, 1e-3, dtype=torch.bfloat16))

    monkeypatch.setattr(wan_xfm, "forward", _spy_wan)
    wan_pos = torch.randn(1, 16, 4096, dtype=torch.bfloat16)
    wan_neg = torch.randn(1, 16, 4096, dtype=torch.bfloat16)
    wan_concat = torch.randn(1, 48, 3, 8, 10, dtype=torch.bfloat16)
    try:
        for allow_batch in (True, False):
            with monkeypatch.context() as mp:
                mp.setattr(wan_xfm, "can_batch_cfg_pair", lambda *_a, _v=allow_batch, **_kw: _v)
                for init_lat in (
                    None,
                    torch.ones((1, 48, 3, 8, 10), dtype=torch.bfloat16),
                    torch.ones((1, 48, 3, 8, 10), dtype=torch.float32),
                ):
                    cb_dtypes = []
                    wan_seen.clear()
                    out_wan = wan_pipe(
                        prompt_embeds=wan_pos,
                        negative_prompt_embeds=wan_neg,
                        concat_latent_image=wan_concat,
                        latents=init_lat,
                        width=160,
                        height=128,
                        num_frames=9,
                        sigmas=sigs_8,
                        guidance_scale=5.0,
                        output_type="latent",
                        callback_on_step_end=lambda _i, _s, lat: cb_dtypes.append(lat.dtype),
                    )
                    assert out_wan.frames.dtype == torch.float32
                    assert cb_dtypes == [torch.float32] * 8
                    if allow_batch:
                        assert len(wan_seen) == 8
                        assert all(c["b"] == 2 for c in wan_seen)
                    else:
                        assert len(wan_seen) == 16
                        assert all(c["b"] == 1 for c in wan_seen)
                    assert all(
                        c["x_dtype"] == (torch.bfloat16 if allow_batch else torch.float32) for c in wan_seen
                    )
                    assert all(c["ctx_dtype"] == torch.bfloat16 for c in wan_seen)
                    assert all(c["concat_dtype"] == torch.bfloat16 for c in wan_seen)
                    if init_lat is not None:
                        assert float((out_wan.frames - 0.999).abs().max().item()) < 1e-5

        for bad_lat in (
            torch.zeros((1, 48, 3, 8, 10), dtype=torch.int64),
            torch.zeros((1, 48, 3, 8, 10), dtype=torch.bool),
            "bad",
            [1.0],
        ):
            with pytest.raises(ValueError, match="floating-point"):
                wan_pipe(
                    prompt_embeds=wan_pos,
                    latents=bad_lat,  # type: ignore[arg-type]
                    width=160,
                    height=128,
                    num_frames=9,
                    num_inference_steps=2,
                    output_type="latent",
                )
    finally:
        wan_xfm.close()
