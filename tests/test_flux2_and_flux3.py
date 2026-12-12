"""Pure-CPU unit tests for Track D2 Phase 1-B SDK exclusive files:
  - quantfunc/presets/{flux2,flux3}/{preset.json,transformer/config.json}
  - quantfunc/models/{flux2,flux3}.py
  - quantfunc/pipelines/{flux2,flux3}.py
"""

from __future__ import annotations

import fnmatch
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
from quantfunc.core.cond_select import ConditionSelectConfig
from quantfunc.models import flux2 as flux2_mod
from quantfunc.models.flux2 import (
    QuantFuncFlux2Transformer2DModel,
    load_flux2_preset_doc,
    pad_flux2_text_embeddings,
    probe_flux2_header_metadata,
    validate_flux2_checkpoint,
)
from quantfunc.models.flux3 import (
    QuantFuncFlux3Transformer2DModel,
    load_flux3_preset_doc,
    probe_flux3_header_metadata,
    validate_flux3_checkpoint,
)
from quantfunc.native import handle as native_handle_mod
from quantfunc.native.capi import QF_DTYPE_BF16, QF_DTYPE_FP32, QF_ERR_INVALID_ARG, QF_OK
from quantfunc.native.errors import UnsupportedError
from quantfunc.pipelines.flux2 import (
    FLUX2_DEFAULT_GUIDANCE,
    FLUX2_DEFAULT_MU,
    FLUX2_DEFAULT_STEPS,
    FLUX2_DEV_DEFAULT_STEPS,
    QuantFuncFlux2Pipeline,
    build_flux2_sigmas,
    decode_flux2_latent,
    encode_flux2_latent,
)
from quantfunc.pipelines.flux3 import (
    FLUX3_BASE_DEFAULT_STEPS,
    FLUX3_DEFAULT_MU,
    FLUX3_DISTILLED_DEFAULT_STEPS,
    QuantFuncFlux3Pipeline,
    build_flux3_sigmas,
    decode_flux3_latent,
    encode_flux3_latent,
)
from quantfunc.sampling.sigmas import build_linear_sigmas

REPO_ROOT = Path(__file__).resolve().parent.parent
_DUMMY_KEY = "qf_" + ("a" * 64)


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


def _flux2_bfl_tensors(
    *,
    prefix: str = "",
    hidden: int = 3072,
    ctx_dim: int = 7680,
    guidance_embed: bool = False,
) -> dict[str, tuple[str, list[int]]]:
    t: dict[str, tuple[str, list[int]]] = {
        f"{prefix}img_in.weight": ("BF16", [hidden, 128]),
        f"{prefix}txt_in.weight": ("BF16", [hidden, ctx_dim]),
        f"{prefix}time_in.in_layer.weight": ("BF16", [hidden, 256]),
        f"{prefix}double_stream_modulation_img.lin.weight": ("BF16", [hidden * 6, hidden]),
        f"{prefix}double_stream_modulation_txt.lin.weight": ("BF16", [hidden * 6, hidden]),
        f"{prefix}single_stream_modulation.lin.weight": ("BF16", [hidden * 3, hidden]),
        f"{prefix}double_blocks.0.img_attn.qkv.weight": ("I8", [hidden * 3, hidden]),
        f"{prefix}single_blocks.0.linear1.weight": ("I8", [hidden * 9, hidden]),
    }
    if guidance_embed:
        t[f"{prefix}guidance_in.in_layer.weight"] = ("BF16", [hidden, 256])
    return t


def _flux2_diffusers_quant_tensors(
    *,
    prefix: str = "",
    hidden: int = 3072,
    ctx_dim: int = 7680,
) -> dict[str, tuple[str, list[int]]]:
    """Real-world Diffusers FLUX.2 layout with .to_add_out., to_out_0, time_in, and quantized modulation slots."""
    return {
        f"{prefix}x_embedder.weight": ("BF16", [hidden, 128]),
        f"{prefix}context_embedder.weight": ("BF16", [hidden, ctx_dim]),
        f"{prefix}time_in.in_layer.weight": ("BF16", [hidden, 256]),
        f"{prefix}double_stream_modulation_img.linear._qweight": ("U8", [hidden * 6, hidden // 2]),
        f"{prefix}double_stream_modulation_txt.linear._qweight": ("U8", [hidden * 6, hidden // 2]),
        f"{prefix}single_stream_modulation.linear._qweight": ("U8", [hidden * 3, hidden // 2]),
        f"{prefix}transformer_blocks.0.attn.to_out_0.weight": ("BF16", [hidden, hidden]),
        f"{prefix}transformer_blocks.0.attn.to_add_out.weight": ("BF16", [hidden, hidden]),
        f"{prefix}single_transformer_blocks.0.attn.to_qkv_mlp_proj.weight": ("I8", [hidden * 9, hidden]),
        f"{prefix}norm_out.linear.weight": ("BF16", [hidden * 2, hidden]),
    }


def _flux3_tensors(
    *,
    prefix: str = "",
    hidden: int = 3072,
    ctx_dim: int = 20480,
    flow_map: bool = False,
    fused_qkv: bool = False,
) -> dict[str, tuple[str, list[int]]]:
    t: dict[str, tuple[str, list[int]]] = {
        f"{prefix}img_in.weight": ("BF16", [hidden, 128]),
        f"{prefix}txt_in.weight": ("BF16", [hidden, ctx_dim]),
        f"{prefix}time_in.in_layer.weight": ("BF16", [hidden, 256]),
        f"{prefix}content_mode_blocks.image.0.mlp.w1.weight": ("I8", [hidden * 3, hidden]),
        f"{prefix}content_mode_blocks.image_cond.0.mlp.w1.weight": ("I8", [hidden * 3, hidden]),
        f"{prefix}txt_mode_blocks.0.mlp.w1.weight": ("I8", [hidden * 3, hidden]),
        f"{prefix}single_stream_modulations.txt.lin.weight": ("BF16", [hidden * 3, hidden]),
        f"{prefix}single_blocks.0.mlp.w1.weight": ("I8", [hidden * 3, hidden]),
    }
    if fused_qkv:
        t[f"{prefix}content_mode_blocks.image.0.attn.qkv.weight"] = ("I8", [hidden * 3, hidden])
        t[f"{prefix}single_blocks.0.attn.qkv.weight"] = ("I8", [hidden * 3, hidden])
    else:
        t[f"{prefix}content_mode_blocks.image.0.attn.q_proj.weight"] = ("I8", [hidden, hidden])
        t[f"{prefix}content_mode_blocks.image.0.attn.k_proj.weight"] = ("I8", [hidden, hidden])
        t[f"{prefix}content_mode_blocks.image.0.attn.v_proj.weight"] = ("I8", [hidden, hidden])
        t[f"{prefix}single_blocks.0.attn.q_proj.weight"] = ("I8", [hidden, hidden])
    if flow_map:
        t[f"{prefix}target_time_in.in_layer.weight"] = ("BF16", [hidden, 256])
    return t


def _flux_time_shift_ref(mu: float, sigma_exp: float, t: float) -> float:
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return 1.0
    em = math.exp(mu)
    return em / (em + (1.0 / t - 1.0) ** sigma_exp)


def _match_conjunctive_groups(keys: list[str], groups: list[list[str]]) -> bool:
    valid_tails = {"weight", "qweight", "qweight_n64", "comfy_quant"}
    for grp in groups:
        ok = False
        for pfx in grp:
            for k in keys:
                if k.startswith(pfx):
                    tail = k[len(pfx) :]
                    if tail and "." not in tail and (tail in valid_tails or tail.startswith(("_qweight", "qweight"))):
                        ok = True
                        break
                    if not tail or "." in tail:
                        # Non-modulation block prefixes such as content_mode_blocks.image.0.
                        ok = True
                        break
            if ok:
                break
        if not ok:
            return False
    return True


def _load_hygiene_module() -> Any:
    mod_path = REPO_ROOT / "tests" / "test_layering_and_hygiene.py"
    spec = importlib.util.spec_from_file_location("_qf_hygiene_gate", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_qf_hygiene_gate"] = mod
    spec.loader.exec_module(mod)
    return mod


class _FakeFlux2VAE(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(latent_channels=32, batch_norm_eps=1e-4)
        self.bn = SimpleNamespace(
            running_mean=torch.linspace(-0.2, 0.2, 128, dtype=torch.float32),
            running_var=torch.linspace(0.5, 1.5, 128, dtype=torch.float32),
            eps=1e-4,
        )
        self.last_decoded_z: torch.Tensor | None = None

    def encode(self, x: torch.Tensor) -> SimpleNamespace:
        b, _, h, w = x.shape
        lat = torch.arange(b * 32 * (h // 8) * (w // 8), dtype=torch.float32, device=x.device).reshape(
            b, 32, h // 8, w // 8
        )
        lat = (lat % 17.0) * 0.05 - 0.4
        return SimpleNamespace(latents=lat.to(dtype=x.dtype))

    def decode(self, z: torch.Tensor) -> SimpleNamespace:
        self.last_decoded_z = z.detach().clone()
        b, _, h, w = z.shape
        return SimpleNamespace(sample=torch.zeros((b, 3, h * 8, w * 8), dtype=z.dtype, device=z.device))


@pytest.fixture()
def fake_v027_flux_lib(fake_qf_lib: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Locally extend FakeQFLib and L0 allowlists for v0.0.27 flux2/flux3 without editing shared files."""
    conftest_mod = sys.modules[fake_qf_lib.__class__.__module__]

    monkeypatch.setattr(
        conftest_mod,
        "_VALID_MODEL_ARCHES",
        conftest_mod._VALID_MODEL_ARCHES | {"flux2", "flux3"},
    )
    monkeypatch.setattr(
        conftest_mod,
        "_IMAGE_ONLY_MODEL_ARCHES",
        conftest_mod._IMAGE_ONLY_MODEL_ARCHES | {"flux2", "flux3"},
    )
    monkeypatch.setattr(
        conftest_mod,
        "_AUDIO_REJECTED_MODEL_ARCHES",
        conftest_mod._AUDIO_REJECTED_MODEL_ARCHES | {"flux2", "flux3"},
    )
    monkeypatch.setattr(
        conftest_mod,
        "_COND_SELECT_ARCHES",
        conftest_mod._COND_SELECT_ARCHES | {"flux2", "flux3"},
    )
    monkeypatch.setattr(
        conftest_mod,
        "_STEP_REFS_SUPPORTED_ARCHES",
        conftest_mod._STEP_REFS_SUPPORTED_ARCHES | {"flux2", "flux3"},
    )
    monkeypatch.setattr(
        conftest_mod,
        "_REF_LATENTS_METHODS",
        conftest_mod._REF_LATENTS_METHODS | {"offset", "uxo"},
    )
    monkeypatch.setattr(
        conftest_mod,
        "SESSION_OPTIONS_ALLOWLIST",
        conftest_mod.SESSION_OPTIONS_ALLOWLIST | {"guidance"},
    )
    monkeypatch.setattr(
        native_handle_mod,
        "SESSION_OPTIONS_ALLOWLIST",
        native_handle_mod.SESSION_OPTIONS_ALLOWLIST | {"guidance"},
    )
    monkeypatch.setattr(
        native_handle_mod,
        "REF_LATENTS_METHODS",
        native_handle_mod.REF_LATENTS_METHODS | {"offset", "uxo"},
    )
    monkeypatch.setattr(fake_qf_lib, "_qf_version", lambda: b"0.0.27")
    monkeypatch.setattr(fake_qf_lib, "qf_version", conftest_mod._FakeSym(lambda: b"0.0.27"))

    orig_validate_opts = fake_qf_lib._validate_session_json

    def _flux_validate_session_json(
        raw_json: Any,
        model_arch: str,
    ) -> tuple[dict[str, Any] | None, int, str]:
        if model_arch not in ("flux2", "flux3"):
            return orig_validate_opts(raw_json, model_arch)
        if raw_json is None or raw_json == b"" or raw_json == "":
            return {}, QF_OK, ""
        raw_bytes = raw_json if isinstance(raw_json, bytes) else str(raw_json).encode("utf-8")
        parsed = json.loads(raw_bytes.decode("utf-8"))
        if not isinstance(parsed, dict):
            return None, QF_ERR_INVALID_ARG, "options_json must be object"
        for k, v in parsed.items():
            if k in ("audio_dims", "av_conds", "text_vision_row_ranges", "text_keep_plan"):
                return None, QF_ERR_INVALID_ARG, f"{k} refused on {model_arch}"
            if k == "guidance":
                if model_arch != "flux2":
                    return None, QF_ERR_INVALID_ARG, f"guidance refused on {model_arch}"
                if isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(float(v)):
                    return None, QF_ERR_INVALID_ARG, "invalid guidance"
            if k == "rope_options" and model_arch != "flux2":
                return None, QF_ERR_INVALID_ARG, f"rope_options refused on {model_arch}"
            if k == "ref_latents_method":
                if model_arch == "flux2":
                    allowed_rm = ("index", "index_timestep_zero", "offset", "uxo")
                elif model_arch == "flux3":
                    allowed_rm = ("index", "index_timestep_zero_isolated")
                else:
                    return None, QF_ERR_INVALID_ARG, f"ref_latents_method refused on {model_arch}"
                if v not in allowed_rm:
                    return None, QF_ERR_INVALID_ARG, f"unsupported ref_latents_method: {v}"
            if k == "sample_sigmas" and model_arch != "flux3":
                return None, QF_ERR_INVALID_ARG, f"sample_sigmas refused on {model_arch}"
        return parsed, QF_OK, ""

    monkeypatch.setattr(fake_qf_lib, "_validate_session_json", _flux_validate_session_json)

    # Allow FakeQFLib step_refs to accept slotless 128-channel refs for flux2 & flux3.
    orig_step_refs = fake_qf_lib._qf_xfm_step_refs

    def _flux_step_refs(session: Any, params_ptr: Any) -> int:
        sid = conftest_mod._ptr_int(session)
        sess_rec = fake_qf_lib._active_sessions.get(sid)
        if sess_rec is not None and fake_qf_lib._session_arch(sess_rec) in ("flux2", "flux3"):
            params = conftest_mod._deref(params_ptr)
            dims, st, err = fake_qf_lib._validate_base_step(sess_rec, params.base)
            if st != QF_OK or dims is None:
                return fake_qf_lib._fail(st, err)
            nrefs = int(params.num_refs)
            ref_dims_list = [[int(params.ref_dims[4 * i + j]) for j in range(4)] for i in range(nrefs)]
            slots_list = [int(params.image_slots[i]) if params.image_slots else 0 for i in range(nrefs)]
            if any(rd[1] != 128 for rd in ref_dims_list):
                return fake_qf_lib._fail(QF_ERR_INVALID_ARG, "ref_dims[1] must be 128")
            if any(s != 0 for s in slots_list):
                return fake_qf_lib._fail(QF_ERR_INVALID_ARG, "image_slots must be 0")
            conftest_mod._echo_cpu_buffer(
                conftest_mod._ptr_int(params.base.latent_in),
                conftest_mod._ptr_int(params.base.velocity_out),
                math.prod(dims),
                int(params.base.dtype),
                fake_qf_lib.echo_scale,
            )
            fake_qf_lib.steps.append(
                {
                    "kind": "step_refs",
                    "session": sid,
                    "dims": list(dims),
                    "dtype": int(params.base.dtype),
                    "sigma": float(params.base.sigma),
                    "step_index": int(params.base.step_index),
                    "total_steps": int(params.base.total_steps),
                    "context_dims": [int(params.base.context_dims[i]) for i in range(3)],
                    "context_dtype": int(params.base.context_dtype),
                    "cfg_context_key": int(params.base.cfg_context_key),
                    "num_refs": nrefs,
                    "ref_dims": ref_dims_list,
                    "image_slots": slots_list,
                }
            )
            return fake_qf_lib._ok()
        return orig_step_refs(session, params_ptr)

    monkeypatch.setattr(fake_qf_lib, "_qf_xfm_step_refs", _flux_step_refs)
    monkeypatch.setattr(fake_qf_lib, "qf_xfm_step_refs", conftest_mod._FakeSym(_flux_step_refs))

    return fake_qf_lib


# ── 1. Presets, Conjunctive Hints & Priority (Rev 5 #35 + M26) ──────────────


def test_preset_all_tensor_hints_and_registry_priority() -> None:
    f2_path = REPO_ROOT / "quantfunc" / "presets" / "flux2" / "preset.json"
    f3_path = REPO_ROOT / "quantfunc" / "presets" / "flux3" / "preset.json"
    f2_raw = json.loads(f2_path.read_text(encoding="utf-8"))
    f3_raw = json.loads(f3_path.read_text(encoding="utf-8"))
    assert load_flux2_preset_doc() == f2_raw
    assert load_flux3_preset_doc() == f3_raw

    assert f2_raw["arch"] == "flux2"
    assert f3_raw["arch"] == "flux3"
    assert f2_raw["min_engine_version"] == "0.0.27"
    assert f3_raw["min_engine_version"] == "0.0.27"
    assert f3_raw["detect_priority"] == 20
    assert f2_raw["detect_priority"] == 15
    assert f3_raw["detect_priority"] > f2_raw["detect_priority"]

    # Empty tensor_hints + non-empty conjunctive all_tensor_hints
    assert f2_raw["tensor_hints"] == []
    assert f3_raw["tensor_hints"] == []
    assert len(f2_raw["all_tensor_hints"]) == 3
    assert len(f3_raw["all_tensor_hints"]) == 3
    assert f2_raw["all_tensor_hints"] == [
        ["double_stream_modulation_img.lin.", "double_stream_modulation_img.linear."],
        ["double_stream_modulation_txt.lin.", "double_stream_modulation_txt.linear."],
        ["single_stream_modulation.lin.", "single_stream_modulation.linear."],
    ]

    # Critical exclusion invariant: NEVER exclude to_add_out. or time_in.in_layer.weight!
    f2_ex = f2_raw["exclude_tensor_hints"]
    assert "vector_in." in f2_ex
    assert ".img_mod." in f2_ex
    assert ".txt_mod." in f2_ex
    assert "single_blocks.0.modulation." in f2_ex
    assert ".norm1.linear." in f2_ex
    assert "single_transformer_blocks.0.norm.linear." in f2_ex
    assert "time_text_embed." in f2_ex
    assert "to_add_out." not in f2_ex
    assert ".to_add_out." not in f2_ex
    assert "time_in.in_layer.weight" not in f2_ex

    # PresetMetadata.from_file backward compatibility (ignores extra keys cleanly)
    f2_meta = PresetMetadata.from_file(f2_path)
    f3_meta = PresetMetadata.from_file(f3_path)
    assert f2_meta.arch == "flux2" and f2_meta.min_engine_version == "0.0.27"
    assert f3_meta.arch == "flux3" and f3_meta.min_engine_version == "0.0.27"
    assert f2_raw["target_text_len"] == 512
    assert f2_raw["sampling_settings"]["mu"] == pytest.approx(2.02)
    assert f3_raw["sampling_settings"]["mu"] == pytest.approx(1.93586)

    # Filename hint isolation via exclude_file_hints
    def _matches_file(name: str, preset_doc: dict[str, Any]) -> bool:
        low = name.lower()
        if any(fnmatch.fnmatch(low, pat.lower()) for pat in preset_doc["exclude_file_hints"]):
            return False
        return any(fnmatch.fnmatch(low, pat.lower()) for pat in preset_doc["file_hints"])

    assert _matches_file("flux-2-klein-base-4b-nvfp4.safetensors", f2_raw)
    assert not _matches_file("flux-2-klein-base-4b-nvfp4.safetensors", f3_raw)
    assert _matches_file("flux3-image-klein-int8-convrot.safetensors", f3_raw)
    assert not _matches_file("flux3-image-klein-int8-convrot.safetensors", f2_raw)
    assert not _matches_file("flux1-dev-a8w4.safetensors", f2_raw)
    assert not _matches_file("flux2-vae-convrot.safetensors", f2_raw)

    # M26 conjunctive outer AND / inner OR check
    bfl_keys = list(_flux2_bfl_tensors().keys())
    diff_keys = list(_flux2_diffusers_quant_tensors().keys())
    partial_keys = ["double_stream_modulation_img.lin.weight", "double_blocks.0.img_attn.qkv.weight"]
    assert _match_conjunctive_groups(bfl_keys, f2_raw["all_tensor_hints"]) is True
    assert _match_conjunctive_groups(diff_keys, f2_raw["all_tensor_hints"]) is True
    assert _match_conjunctive_groups(partial_keys, f2_raw["all_tensor_hints"]) is False
    # Mutation check: flattening outer AND into OR would falsely admit partial_keys
    flat_or = [p for grp in f2_raw["all_tensor_hints"] for p in grp]
    assert any(k.startswith(p) for k in partial_keys for p in flat_or) is True

    # Transformer config schemas match canonical parameters
    f2_cfg = json.loads((REPO_ROOT / "quantfunc" / "presets" / "flux2" / "transformer" / "config.json").read_text(encoding="utf-8"))
    f3_cfg = json.loads((REPO_ROOT / "quantfunc" / "presets" / "flux3" / "transformer" / "config.json").read_text(encoding="utf-8"))
    assert f2_cfg["in_channels"] == 128 and f2_cfg["theta"] == 2000 and f2_cfg["target_text_len"] == 512
    assert f2_cfg["qk_norm_eps"] == pytest.approx(1.1920929e-7)
    assert f3_cfg["in_channels"] == 128 and f3_cfg["theta"] == 10000 and f3_cfg["image_rope_scale"] == pytest.approx(0.5)
    assert f3_cfg["qk_norm_eps"] == pytest.approx(1e-6)


# ── 2. Engine Version Fail-Closed Negative Gate (0.0.26 rejected) ───────────


def test_v026_engine_fail_closed_negative_gate(
    fake_qf_lib: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conftest_mod = sys.modules[fake_qf_lib.__class__.__module__]
    monkeypatch.setattr(
        conftest_mod,
        "_VALID_MODEL_ARCHES",
        conftest_mod._VALID_MODEL_ARCHES | {"flux2", "flux3"},
    )
    # Explicitly pin simulated native engine to 0.0.26
    monkeypatch.setattr(fake_qf_lib, "_qf_version", lambda: b"0.0.26")
    monkeypatch.setattr(fake_qf_lib, "qf_version", conftest_mod._FakeSym(lambda: b"0.0.26"))

    p_f2 = _write_mini_safetensors(tmp_path / "flux2-klein-4b-a8w4.safetensors", _flux2_bfl_tensors())
    with pytest.raises(UnsupportedError, match="0.0.27"):
        QuantFuncFlux2Transformer2DModel.from_pretrained(p_f2, lib=fake_qf_lib, api_key=_DUMMY_KEY)

    p_f3 = _write_mini_safetensors(tmp_path / "flux3-image-a8w4.safetensors", _flux3_tensors())
    with pytest.raises(UnsupportedError, match="0.0.27"):
        QuantFuncFlux3Transformer2DModel.from_pretrained(p_f3, lib=fake_qf_lib, api_key=_DUMMY_KEY)


# ── 3. Checkpoint Validation (FLUX.2 & FLUX.3) ──────────────────────────────


def test_checkpoint_validation_flux2_and_flux3(tmp_path: Path) -> None:
    # FLUX.2 valid variants: Klein 4B, Klein 9B, Dev 32B, Diffusers quantized with .to_add_out. & to_out_0
    p_4b = _write_mini_safetensors(tmp_path / "f2_4b.safetensors", _flux2_bfl_tensors(hidden=3072, ctx_dim=7680))
    info_4b = validate_flux2_checkpoint(str(p_4b), expected_in_channels=128)
    assert info_4b["context_in_dim"] == 7680 and info_4b["guidance_embed"] is False

    p_9b = _write_mini_safetensors(tmp_path / "f2_9b.safetensors", _flux2_bfl_tensors(hidden=4096, ctx_dim=12288))
    info_9b = validate_flux2_checkpoint(str(p_9b), expected_in_channels=128)
    assert info_9b["context_in_dim"] == 12288 and info_9b["guidance_embed"] is False

    p_dev = _write_mini_safetensors(
        tmp_path / "f2_dev.safetensors",
        _flux2_bfl_tensors(prefix="model.diffusion_model.", hidden=6144, ctx_dim=15360, guidance_embed=True),
    )
    info_dev = validate_flux2_checkpoint(str(p_dev), expected_in_channels=128)
    assert info_dev["context_in_dim"] == 15360 and info_dev["guidance_embed"] is True

    p_diff = _write_mini_safetensors(tmp_path / "f2_diff.safetensors", _flux2_diffusers_quant_tensors())
    info_diff = validate_flux2_checkpoint(str(p_diff), expected_in_channels=128)
    assert info_diff["in_channels"] == 128

    # FLUX.1 legacy rejected: with vector_in, stripped single-key, Diffusers FLUX.1
    p_f1_vec = _write_mini_safetensors(
        tmp_path / "f1_vec.safetensors",
        {"vector_in.in_layer.weight": ("BF16", [3072, 768]), "double_blocks.0.img_attn.qkv.weight": ("BF16", [9216, 3072])},
    )
    with pytest.raises(ValueError, match="legacy"):
        validate_flux2_checkpoint(str(p_f1_vec))

    p_f1_stripped = _write_mini_safetensors(
        tmp_path / "f1_stripped.safetensors",
        {"double_blocks.0.img_attn.qkv.weight": ("BF16", [9216, 3072])},
    )
    with pytest.raises(ValueError, match="legacy"):
        validate_flux2_checkpoint(str(p_f1_stripped))

    p_f1_diff = _write_mini_safetensors(
        tmp_path / "f1_diff.safetensors",
        {
            "transformer_blocks.0.norm1.linear.weight": ("BF16", [18432, 3072]),
            "time_text_embed.timestep_embedder.linear_1.weight": ("BF16", [3072, 256]),
        },
    )
    with pytest.raises(ValueError, match="legacy"):
        validate_flux2_checkpoint(str(p_f1_diff))

    # Mixed BFL + Diffusers rejected
    mixed_t = _flux2_bfl_tensors()
    mixed_t["transformer_blocks.0.attn.to_out.0.weight"] = ("BF16", [3072, 3072])
    p_mixed = _write_mini_safetensors(tmp_path / "f2_mixed.safetensors", mixed_t)
    with pytest.raises(ValueError, match="mixes BFL and Diffusers"):
        validate_flux2_checkpoint(str(p_mixed))

    # FLUX.3 valid Base, Distilled flow_map, fused QKV
    p_f3_base = _write_mini_safetensors(tmp_path / "f3_base.safetensors", _flux3_tensors(flow_map=False, fused_qkv=False))
    info_f3_base = validate_flux3_checkpoint(str(p_f3_base), expected_in_channels=128)
    assert info_f3_base["flow_map"] is False and info_f3_base["fused_qkv"] is False

    p_f3_dist = _write_mini_safetensors(
        tmp_path / "f3_dist.safetensors",
        _flux3_tensors(prefix="model.diffusion_model.", flow_map=True, fused_qkv=True),
    )
    info_f3_dist = validate_flux3_checkpoint(str(p_f3_dist), expected_in_channels=128)
    assert info_f3_dist["flow_map"] is True and info_f3_dist["fused_qkv"] is True
    assert probe_flux3_header_metadata(str(p_f3_dist))["flow_map"] is True
    assert probe_flux2_header_metadata(str(p_dev))["guidance_embed"] is True

    # FLUX.3 mixed fused .qkv + split .q_proj in same block rejected
    bad_qkv = _flux3_tensors(fused_qkv=True)
    bad_qkv["single_blocks.0.attn.q_proj.weight"] = ("I8", [3072, 3072])
    p_f3_mixed = _write_mini_safetensors(tmp_path / "f3_mixed_qkv.safetensors", bad_qkv)
    with pytest.raises(ValueError, match="mixes fused .qkv and split"):
        validate_flux3_checkpoint(str(p_f3_mixed))


# ── 4. SDK Models Contracts: FLUX.2 (Rev 5 #36 + M21 + SM75 FP32 IO) ────────


def test_sdk_models_flux2_contracts(
    fake_v027_flux_lib: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p_klein = _write_mini_safetensors(tmp_path / "flux2-klein-4b-a8w4.safetensors", _flux2_bfl_tensors())
    model = QuantFuncFlux2Transformer2DModel.from_pretrained(
        p_klein,
        lib=fake_v027_flux_lib,
        api_key=_DUMMY_KEY,
        torch_dtype=torch.bfloat16,
    )
    assert model.target_text_len == 512
    assert model.guidance_embed is False
    assert model._supports_condition_select is True

    x = torch.randn(1, 128, 4, 4, dtype=torch.bfloat16)

    # Text padding guard: L=77 < 512 -> left-padded to 512
    ctx_short = torch.randn(1, 77, 7680, dtype=torch.bfloat16)
    padded_short = pad_flux2_text_embeddings(ctx_short, 512)
    assert tuple(padded_short.shape) == (1, 512, 7680)
    assert torch.equal(padded_short[:, :435, :], torch.zeros(1, 435, 7680, dtype=torch.bfloat16))
    assert torch.equal(padded_short[:, 435:, :], ctx_short)

    out_short = model(x, encoder_hidden_states=ctx_short, timestep=torch.tensor([1.0]))
    assert tuple(out_short.sample.shape) == (1, 128, 4, 4)
    assert fake_v027_flux_lib.steps[-1]["context_dims"] == [1, 512, 7680]
    assert "guidance" not in fake_v027_flux_lib.sessions[-1]["options"]

    # L=512 -> unchanged
    ctx_512 = torch.randn(1, 512, 7680, dtype=torch.bfloat16)
    model(x, encoder_hidden_states=ctx_512, timestep=torch.tensor([0.8]))
    assert fake_v027_flux_lib.steps[-1]["context_dims"] == [1, 512, 7680]

    # L=640 > 512 -> NO truncation (M21)
    ctx_long = torch.randn(1, 640, 7680, dtype=torch.bfloat16)
    assert pad_flux2_text_embeddings(ctx_long, 512).shape[1] == 640
    # M21 mutation check: naive [:512] truncation loses 128 tokens
    assert ctx_long[:, :512, :].shape[1] != pad_flux2_text_embeddings(ctx_long, 512).shape[1]
    model(x, encoder_hidden_states=ctx_long, timestep=torch.tensor([0.6]))
    assert fake_v027_flux_lib.steps[-1]["context_dims"] == [1, 640, 7680]

    # All 4 ref_latents_method values + guidance + rope_options + refs_speedup
    refs = [torch.randn(1, 128, 4, 4, dtype=torch.bfloat16) for _ in range(3)]
    ref_px = [torch.rand(1, 3, 64, 64, dtype=torch.float32) for _ in range(3)]
    model.set_refs_speedup(True)
    for m_idx, method in enumerate(("index", "index_timestep_zero", "offset", "uxo")):
        model(
            x,
            encoder_hidden_states=ctx_short,
            timestep=torch.tensor([1.0 - m_idx * 0.2]),
            guidance=4.0,
            ref_latents=refs,
            ref_latents_method=method,
            rope_options={"scale_x": 1.25, "scale_y": 0.75, "shift_x": 2.0},
            ref_pixels=ref_px,
        )
        opts = fake_v027_flux_lib.sessions[-1]["options"]
        assert opts["ref_latents_method"] == method
        assert opts["guidance"] == pytest.approx(4.0)
        assert opts["rope_options"] == {"scale_x": 1.25, "scale_y": 0.75, "shift_x": 2.0}
        assert len(opts["step_ref_keep_masks"]) == 3
        assert fake_v027_flux_lib.steps[-1]["kind"] == "step_refs"
        assert fake_v027_flux_lib.steps[-1]["num_refs"] == 3
        assert fake_v027_flux_lib.steps[-1]["image_slots"] == [0, 0, 0]

    # Invalid ref_latents_method / image_slots / rope_options / cross-arch kwargs fail closed
    with pytest.raises(ValueError, match="Unsupported FLUX.2 ref_latents_method"):
        model(x, encoder_hidden_states=ctx_short, timestep=1.0, ref_latents=refs, ref_latents_method="invalid")
    with pytest.raises(ValueError, match="slotless"):
        model(x, encoder_hidden_states=ctx_short, timestep=1.0, ref_latents=refs, image_slots=[0, 1, 2])
    with pytest.raises(ValueError, match="rope_options"):
        model(x, encoder_hidden_states=ctx_short, timestep=1.0, rope_options={"scale_x": 1e-6})
    for bad_kw in ("sample_sigmas", "audio_hidden_states", "av_conds", "context_attention_bias", "pooled_output"):
        with pytest.raises(ValueError, match="does not support"):
            model(x, encoder_hidden_states=ctx_short, timestep=1.0, **{bad_kw: [1.0, 0.0]})

    # Dev 32B default guidance emission (guidance_embed=True)
    p_dev = _write_mini_safetensors(
        tmp_path / "flux2-dev-32b-a8w4.safetensors",
        _flux2_bfl_tensors(hidden=6144, ctx_dim=15360, guidance_embed=True),
    )
    dev_model = QuantFuncFlux2Transformer2DModel.from_pretrained(
        p_dev,
        lib=fake_v027_flux_lib,
        api_key=_DUMMY_KEY,
        torch_dtype=torch.bfloat16,
    )
    assert dev_model.guidance_embed is True
    dev_model(x, encoder_hidden_states=torch.randn(1, 32, 15360, dtype=torch.bfloat16), timestep=1.0)
    assert fake_v027_flux_lib.sessions[-1]["options"]["guidance"] == pytest.approx(FLUX2_DEFAULT_GUIDANCE)

    # SM75 (arch_code=75) FP32 IO: x, ctx, and ref_latents all promoted to FP32, output returned in caller dtype
    def _fake_sm75_caps(dev_id: int, caps_ptr: Any) -> int:
        _ = dev_id
        caps = caps_ptr._obj if hasattr(caps_ptr, "_obj") else caps_ptr.contents
        caps.arch_code = 75
        return QF_OK

    monkeypatch.setattr(fake_v027_flux_lib, "qf_query_device_caps", _fake_sm75_caps, raising=False)
    out_sm75 = model(x, encoder_hidden_states=ctx_short, timestep=0.5, ref_latents=refs)
    assert out_sm75.sample.dtype == torch.bfloat16
    assert fake_v027_flux_lib.steps[-1]["dtype"] == QF_DTYPE_FP32
    assert fake_v027_flux_lib.steps[-1]["context_dtype"] == QF_DTYPE_FP32

    # Native BF16 emulation trap check on mocked CUDA device
    seen_kw: dict[str, Any] = {}

    def _mock_is_bf16(**kw: Any) -> bool:
        seen_kw.update(kw)
        return False if kw.get("including_emulation") is False else True

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", _mock_is_bf16)
    assert flux2_mod.device_supports_native_bf16(torch.device("cuda:0")) is False
    assert seen_kw.get("including_emulation") is False

    model.close()
    dev_model.close()


# ── 5. SDK Models Contracts: FLUX.3 (Rev 5 #36 + M22 + 10 Refs + SM75) ──────


def test_sdk_models_flux3_contracts(
    fake_v027_flux_lib: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p_base = _write_mini_safetensors(
        tmp_path / "flux3-image-base-a8w4.safetensors",
        _flux3_tensors(flow_map=False, fused_qkv=False),
    )
    base_model = QuantFuncFlux3Transformer2DModel.from_pretrained(
        p_base,
        lib=fake_v027_flux_lib,
        api_key=_DUMMY_KEY,
        torch_dtype=torch.bfloat16,
    )
    assert base_model.flow_map is False
    assert base_model._supports_condition_select is True

    x = torch.randn(1, 128, 4, 4, dtype=torch.bfloat16)

    # NO 512 zero-padding (M22): variable-length Base CFG (L=80 and L=160 preserved verbatim)
    ctx_80 = torch.randn(1, 80, 20480, dtype=torch.bfloat16)
    ctx_160 = torch.randn(1, 160, 20480, dtype=torch.bfloat16)
    base_model(x, encoder_hidden_states=ctx_80, timestep=1.0)
    assert fake_v027_flux_lib.steps[-1]["context_dims"] == [1, 80, 20480]
    assert fake_v027_flux_lib.steps[-1]["dtype"] == QF_DTYPE_BF16
    base_model(x, encoder_hidden_states=ctx_160, timestep=1.0)
    assert fake_v027_flux_lib.steps[-1]["context_dims"] == [1, 160, 20480]

    # 10 reference latents + ConditionSelect / refs_speedup
    refs10 = [torch.randn(1, 128, 4, 4, dtype=torch.bfloat16) for _ in range(10)]
    px10 = [torch.rand(1, 3, 64, 64, dtype=torch.float32) for _ in range(10)]
    base_model(
        x,
        encoder_hidden_states=ctx_80,
        timestep=0.75,
        ref_latents=refs10,
        ref_pixels=px10,
        condition_select=ConditionSelectConfig(
            enabled=True,
            schedule_mode="prefix_sparse_tail_full",
            dense_tail_steps=2,
        ),
    )
    opts_r10 = fake_v027_flux_lib.sessions[-1]["options"]
    assert len(opts_r10["step_ref_keep_masks"]) == 10
    assert opts_r10["cond_select_schedule"] == {"mode": "prefix_sparse_tail_full", "dense_tail_steps": 2}
    assert fake_v027_flux_lib.steps[-1]["num_refs"] == 10
    assert fake_v027_flux_lib.steps[-1]["image_slots"] == [0] * 10

    # FLUX.3 supports ref_latents_method in {"index", "index_timestep_zero_isolated"} matching Engine C++
    for ok_rm in ("index", "index_timestep_zero_isolated"):
        base_model(x, encoder_hidden_states=ctx_80, timestep=0.5, ref_latents_method=ok_rm)
        assert fake_v027_flux_lib.sessions[-1]["options"]["ref_latents_method"] == ok_rm
    for bad_rm in ("offset", "uxo", "negative_index", "index_timestep_zero"):
        with pytest.raises(ValueError, match="ref_latents_method"):
            base_model(x, encoder_hidden_states=ctx_80, timestep=0.5, ref_latents_method=bad_rm)

    # Cross-arch kwargs fail closed (guidance, rope_options, audio/AV)
    for bad_kw, bad_val in (
        ("guidance", 3.5),
        ("rope_options", {"scale_x": 1.0}),
        ("audio_hidden_states", x),
        ("av_conds", []),
        ("pooled_output", x),
    ):
        with pytest.raises(ValueError, match="does not support"):
            base_model(x, encoder_hidden_states=ctx_80, timestep=0.5, **{bad_kw: bad_val})

    # Distilled flow_map=True: missing sample_sigmas fails closed with F3_SSIG_REQ
    p_dist = _write_mini_safetensors(
        tmp_path / "flux3-image-distilled-a8w4.safetensors",
        _flux3_tensors(flow_map=True, fused_qkv=True),
    )
    dist_model = QuantFuncFlux3Transformer2DModel.from_pretrained(
        p_dist,
        lib=fake_v027_flux_lib,
        api_key=_DUMMY_KEY,
        torch_dtype=torch.bfloat16,
    )
    assert dist_model.flow_map is True
    assert dist_model.fused_qkv is True
    with pytest.raises(ValueError, match="F3_SSIG_REQ"):
        dist_model(x, encoder_hidden_states=ctx_80, timestep=1.0)

    sigmas4 = build_flux3_sigmas(4)
    dist_model(x, encoder_hidden_states=ctx_80, timestep=sigmas4[0], sample_sigmas=sigmas4)
    assert fake_v027_flux_lib.sessions[-1]["options"]["sample_sigmas"] == pytest.approx(sigmas4, abs=1e-6)
    assert fake_v027_flux_lib.steps[-1]["context_dims"] == [1, 80, 20480]

    # SM75 FP32 IO check on FLUX.3
    def _fake_sm75_caps(dev_id: int, caps_ptr: Any) -> int:
        _ = dev_id
        caps = caps_ptr._obj if hasattr(caps_ptr, "_obj") else caps_ptr.contents
        caps.arch_code = 75
        return QF_OK

    monkeypatch.setattr(fake_v027_flux_lib, "qf_query_device_caps", _fake_sm75_caps, raising=False)
    out_sm75 = dist_model(x, encoder_hidden_states=ctx_80, timestep=sigmas4[1], sample_sigmas=sigmas4, ref_latents=refs10[:2])
    assert out_sm75.sample.dtype == torch.bfloat16
    assert fake_v027_flux_lib.steps[-1]["dtype"] == QF_DTYPE_FP32
    assert fake_v027_flux_lib.steps[-1]["context_dtype"] == QF_DTYPE_FP32

    base_model.close()
    dist_model.close()


# ── 6. Golden Sigma Parity (Rev 5 #37 + M27) ────────────────────────────────


def test_flux_sigmas_exp_mu_golden() -> None:
    assert FLUX2_DEFAULT_MU == pytest.approx(2.02)
    assert FLUX2_DEFAULT_STEPS == 4
    assert FLUX2_DEV_DEFAULT_STEPS == 28
    assert FLUX3_DEFAULT_MU == pytest.approx(1.93586)
    assert FLUX3_BASE_DEFAULT_STEPS == 28
    assert FLUX3_DISTILLED_DEFAULT_STEPS == 4

    for steps in (4, 28, 50):
        s2 = build_flux2_sigmas(steps)
        ref2 = [_flux_time_shift_ref(2.02, 1.0, 1.0 - i / steps) for i in range(steps + 1)]
        assert len(s2) == steps + 1
        assert max(abs(a - b) for a, b in zip(s2, ref2, strict=True)) < 1e-14

        s3 = build_flux3_sigmas(steps)
        ref3 = [_flux_time_shift_ref(1.93586, 1.0, 1.0 - i / steps) for i in range(steps + 1)]
        assert len(s3) == steps + 1
        assert max(abs(a - b) for a, b in zip(s3, ref3, strict=True)) < 1e-14

    # M27 mutation: un-exponentiated shift=2.02 diverges from flux_time_shift(2.02, 1.0, t) by > 0.1
    wrong_s2 = build_linear_sigmas(28, shift=2.02)
    good_s2 = build_flux2_sigmas(28, mu=2.02)
    assert max(abs(a - b) for a, b in zip(wrong_s2, good_s2, strict=True)) > 0.1


# ── 7. Pipelines Dry Runs & Flux2 VAE Roundtrip ─────────────────────────────


def test_pipelines_flux2_and_flux3_dry_runs(fake_v027_flux_lib: Any, tmp_path: Path) -> None:
    vae = _FakeFlux2VAE()
    img_in = torch.rand(1, 3, 64, 64, dtype=torch.float32)

    # Flux2 VAE 32ch -> 128ch BN roundtrip (exact inverse before vae.decode)
    z2 = encode_flux2_latent(vae, img_in)
    assert tuple(z2.shape) == (1, 128, 4, 4)
    dec2 = decode_flux2_latent(vae, z2)
    assert tuple(dec2.shape) == (1, 3, 64, 64)
    orig_raw = vae.encode(img_in * 2.0 - 1.0).latents
    assert vae.last_decoded_z is not None
    assert torch.allclose(vae.last_decoded_z, orig_raw, atol=1e-5)

    z3 = encode_flux3_latent(vae, img_in)
    assert torch.allclose(z3, z2, atol=1e-6)
    dec3 = decode_flux3_latent(vae, z3)
    assert tuple(dec3.shape) == (1, 3, 64, 64)

    # FLUX.2 Pipeline T2I + multi-ref
    p_f2 = _write_mini_safetensors(tmp_path / "flux2-pipe-a8w4.safetensors", _flux2_bfl_tensors())
    t2 = QuantFuncFlux2Transformer2DModel.from_pretrained(
        p_f2, lib=fake_v027_flux_lib, api_key=_DUMMY_KEY, torch_dtype=torch.bfloat16
    )
    pipe2 = QuantFuncFlux2Pipeline(transformer=t2, vae=vae)
    res2 = pipe2(
        prompt_embeds=torch.randn(1, 48, 7680, dtype=torch.bfloat16),
        width=64,
        height=64,
        num_inference_steps=2,
        image=[img_in, img_in],
        ref_latents_method="index_timestep_zero",
        output_type="pt",
    )
    assert tuple(res2.images.shape) == (1, 3, 64, 64)
    assert fake_v027_flux_lib.steps[-1]["context_dims"] == [1, 512, 7680]
    assert fake_v027_flux_lib.steps[-1]["num_refs"] == 2

    # FLUX.3 Pipeline Base CFG (variable length L_pos=80 vs L_neg=160, zero 512 padding!)
    p_f3_base = _write_mini_safetensors(tmp_path / "flux3-pipe-base-a8w4.safetensors", _flux3_tensors(flow_map=False))
    t3_base = QuantFuncFlux3Transformer2DModel.from_pretrained(
        p_f3_base, lib=fake_v027_flux_lib, api_key=_DUMMY_KEY, torch_dtype=torch.bfloat16
    )
    pipe3_base = QuantFuncFlux3Pipeline(transformer=t3_base, vae=vae)
    before_steps = len(fake_v027_flux_lib.steps)
    res3_base = pipe3_base(
        prompt_embeds=torch.randn(1, 80, 20480, dtype=torch.bfloat16),
        negative_prompt_embeds=torch.randn(1, 160, 20480, dtype=torch.bfloat16),
        guidance_scale=3.5,
        width=64,
        height=64,
        num_inference_steps=2,
        output_type="latent",
    )
    assert tuple(res3_base.images.shape) == (1, 128, 4, 4)
    new_steps = fake_v027_flux_lib.steps[before_steps:]
    assert len(new_steps) == 4  # 2 steps * (cond + uncond)
    assert [s["context_dims"][1] for s in new_steps] == [80, 160, 80, 160]

    # FLUX.3 Pipeline Distilled flow_map=True automatically forwards sample_sigmas
    p_f3_dist = _write_mini_safetensors(tmp_path / "flux3-pipe-dist-a8w4.safetensors", _flux3_tensors(flow_map=True))
    t3_dist = QuantFuncFlux3Transformer2DModel.from_pretrained(
        p_f3_dist, lib=fake_v027_flux_lib, api_key=_DUMMY_KEY, torch_dtype=torch.bfloat16
    )
    pipe3_dist = QuantFuncFlux3Pipeline(transformer=t3_dist, vae=vae)
    res3_dist = pipe3_dist(
        prompt_embeds=torch.randn(1, 64, 20480, dtype=torch.bfloat16),
        width=64,
        height=64,
        num_inference_steps=3,
        image=img_in,
        output_type="pil",
    )
    assert len(res3_dist.images) == 1 and res3_dist.images[0].size == (64, 64)
    assert len(fake_v027_flux_lib.sessions[-1]["options"]["sample_sigmas"]) == 4

    pipe2.close()
    pipe2.close()
    assert t2._closed is True
    pipe3_base.close()
    pipe3_base.close()
    assert t3_base._closed is True
    pipe3_dist.close()
    pipe3_dist.close()
    assert t3_dist._closed is True

    # Also verify optional closable VAE is closed cleanly alongside transformer
    vae_closed = 0

    class _ClosableVae:
        def close(self) -> None:
            nonlocal vae_closed
            vae_closed += 1

    t2_v = QuantFuncFlux2Transformer2DModel.from_pretrained(
        p_f2, lib=fake_v027_flux_lib, api_key=_DUMMY_KEY, torch_dtype=torch.bfloat16
    )
    p2_v = QuantFuncFlux2Pipeline(transformer=t2_v, vae=_ClosableVae())
    p2_v.close()
    assert t2_v._closed is True and vae_closed == 1

    t3_v = QuantFuncFlux3Transformer2DModel.from_pretrained(
        p_f3_dist, lib=fake_v027_flux_lib, api_key=_DUMMY_KEY, torch_dtype=torch.bfloat16
    )
    p3_v = QuantFuncFlux3Pipeline(transformer=t3_v, vae=_ClosableVae())
    p3_v.close()
    assert t3_v._closed is True and vae_closed == 2


def test_flux2_and_flux3_pipelines_prompt_encoding_with_text_encoder(
    fake_v027_flux_lib: Any,
    tmp_path: Path,
) -> None:
    """Verify FLUX.2 & FLUX.3 pipelines encode `prompt=` when tokenizer+text_encoder are set and fail cleanly when missing."""
    from types import SimpleNamespace

    class _FakeTokenizer:
        def __call__(self, texts: list[str], **_kw: Any) -> dict[str, torch.Tensor]:
            return {
                "input_ids": torch.ones((len(texts), 12), dtype=torch.long),
                "attention_mask": torch.ones((len(texts), 12), dtype=torch.long),
            }

    class _FakeTextEncoder:
        def __init__(self, hidden: int) -> None:
            self.hidden = hidden
            self.calls: int = 0

        def __call__(self, **inputs: Any) -> Any:
            self.calls += 1
            b, seq = inputs["input_ids"].shape
            return SimpleNamespace(last_hidden_state=torch.randn(b, seq, self.hidden, dtype=torch.bfloat16))

    p_f2 = _write_mini_safetensors(tmp_path / "flux2_te.safetensors", _flux2_bfl_tensors())
    t2 = QuantFuncFlux2Transformer2DModel.from_pretrained(
        p_f2, lib=fake_v027_flux_lib, api_key=_DUMMY_KEY, torch_dtype=torch.bfloat16
    )
    te2 = _FakeTextEncoder(7680)
    pipe2 = QuantFuncFlux2Pipeline(transformer=t2, tokenizer=_FakeTokenizer(), text_encoder=te2)
    res2 = pipe2(
        prompt="a golden lighthouse at dawn",
        negative_prompt="blurry",
        width=64,
        height=64,
        num_inference_steps=2,
        guidance_scale=2.0,
        output_type="latent",
    )
    assert res2.images.shape == (1, 128, 4, 4)
    assert te2.calls == 2
    # FLUX.2 pads text context to 512 tokens while FLUX.3 preserves variable length
    assert fake_v027_flux_lib.steps[-1]["context_dims"] == [1, 512, 7680]

    # Negative: missing both prompt_embeds and tokenizer+text_encoder raises ValueError
    pipe2_no_te = QuantFuncFlux2Pipeline(transformer=t2)
    with pytest.raises(ValueError, match="tokenizer.*text_encoder"):
        pipe2_no_te(prompt="no encoder", width=64, height=64, num_inference_steps=2, output_type="latent")
    pipe2.close()

    p_f3 = _write_mini_safetensors(tmp_path / "flux3_te.safetensors", _flux3_tensors(flow_map=False))
    t3 = QuantFuncFlux3Transformer2DModel.from_pretrained(
        p_f3, lib=fake_v027_flux_lib, api_key=_DUMMY_KEY, torch_dtype=torch.bfloat16
    )
    te3 = _FakeTextEncoder(20480)
    pipe3 = QuantFuncFlux3Pipeline(transformer=t3, tokenizer=_FakeTokenizer(), text_encoder=te3)
    res3 = pipe3(
        prompt="an obsidian chess piece",
        width=64,
        height=64,
        num_inference_steps=2,
        ref_latents_method="index_timestep_zero_isolated",
        output_type="latent",
    )
    assert res3.images.shape == (1, 128, 4, 4)
    assert te3.calls == 1
    assert fake_v027_flux_lib.steps[-1]["context_dims"] == [1, 12, 20480]
    assert fake_v027_flux_lib.sessions[-1]["options"]["ref_latents_method"] == "index_timestep_zero_isolated"

    pipe3_no_te = QuantFuncFlux3Pipeline(transformer=t3)
    with pytest.raises(ValueError, match="tokenizer.*text_encoder"):
        pipe3_no_te(prompt="no encoder", width=64, height=64, num_inference_steps=2, output_type="latent")
    pipe3.close()


# ── 8. SDK Static Layering, Geometry & OpSec Hygiene Gates ──────────────────


def test_sdk_static_hygiene_gates_zero_violations() -> None:
    hygiene = _load_hygiene_module()
    assert hygiene.check_layering_dag(REPO_ROOT) == []
    assert hygiene.check_no_hardcoded_model_geometry(REPO_ROOT) == []
    assert hygiene.check_no_real_api_keys(REPO_ROOT) == []
    assert hygiene.check_public_opsec_ip_hygiene(REPO_ROOT) == []
    assert hygiene.check_docs_and_skill_hygiene(REPO_ROOT) == []
