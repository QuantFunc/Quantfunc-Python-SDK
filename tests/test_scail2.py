"""Phase 1 unit, boundary, negative, and mutation tests for SCAIL-2 Python SDK integration.

Tests that depend on Phase 2 ``quantfunc/native/_handle/wire_transport.py`` updates
(``"scail2"`` in ``VALID_MODEL_ARCHES`` / ``_ARCH_SESSION_CAPS`` and ``"ref_mask_flag"`` in
``SESSION_OPTIONS_ALLOWLIST``) are explicitly isolated at the bottom and gated via
``@pytest.mark.skipif`` until Phase 2 merges.
"""

from __future__ import annotations

import ast
import inspect
import json
import struct
import textwrap
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

import quantfunc
from quantfunc.core.checkpoint import PresetMetadata, clear_safetensors_header_cache
from quantfunc.core.config import EngineConfig, ParallelConfig
from quantfunc.core.registry import detect_model_arch, get_model_spec
from quantfunc.core.session import AutoSessionTracker
from quantfunc.models import auto as auto_mod
from quantfunc.models import scail2 as scail2_model_mod
from quantfunc.models.scail2 import (
    QuantFuncScail2Transformer3DModel,
    load_scail2_preset_doc,
    validate_scail2_checkpoint,
    validate_scail2_rope_options,
)
from quantfunc.native.errors import UnsupportedError
from quantfunc.native._handle import wire_transport as _wt
from quantfunc.pipelines import scail2 as scail2_pipe_mod
from quantfunc.pipelines.scail2 import (
    SCAIL2_CLIP_CACHE_MAX_ENTRIES,
    SCAIL2_CLIP_CACHE_MAX_ENTRY_BYTES,
    SCAIL2_DEFAULT_HEIGHT,
    SCAIL2_DEFAULT_LENGTH,
    SCAIL2_DEFAULT_SHIFT,
    SCAIL2_DEFAULT_STEPS,
    SCAIL2_DEFAULT_WIDTH,
    ClipVisionFeatureCache,
    QuantFuncScail2Pipeline,
    build_scail2_sigmas,
    extract_scail2_mask_to_28ch,
    load_scail2_pipeline,
    prepare_scail2_replacement_refs,
    truncate_scail2_pose_and_mask,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _write_safetensors_header(
    path: Path,
    tensors: dict[str, tuple[str, list[int]]],
    metadata: dict[str, str] | None = None,
) -> Path:
    hdr: dict[str, Any] = {}
    if metadata is not None:
        hdr["__metadata__"] = metadata
    offset = 0
    for name, (dtype, shape) in tensors.items():
        hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset]}
    raw = json.dumps(hdr).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)
    clear_safetensors_header_cache()
    return path


def _scail2_minimal_tensors(prefix: str = "", *, full_blocks: bool = False) -> dict[str, tuple[str, list[int]]]:
    t: dict[str, tuple[str, list[int]]] = {
        f"{prefix}patch_embedding.weight": ("F32", [5120, 20, 1, 2, 2]),
        f"{prefix}patch_embedding_pose.weight": ("F32", [5120, 20, 1, 2, 2]),
        f"{prefix}patch_embedding_mask.weight": ("F32", [5120, 28, 1, 2, 2]),
        f"{prefix}head.modulation": ("F16", [1, 2, 5120]),
        f"{prefix}head.head.weight": ("F16", [64, 5120]),
        f"{prefix}img_emb.proj.1.weight": ("F16", [1280, 1280]),
        f"{prefix}blocks.0.cross_attn.k_img.weight": ("F16", [5120, 5120]),
        f"{prefix}blocks.0.ffn.0.weight": ("F16", [13824, 5120]),
    }
    if full_blocks:
        for i in range(1, 40):
            t[f"{prefix}blocks.{i}.cross_attn.k_img.weight"] = ("F16", [5120, 5120])
            t[f"{prefix}blocks.{i}.ffn.0.weight"] = ("F16", [13824, 5120])
    return t


class _FakeScail2Handle:
    """Minimal pure-Python stand-in handle capturing session_begin options and step params."""

    def __init__(self, *, lib: Any = None) -> None:
        self.lib = lib
        self.current_session: object | None = None
        self.begins: list[dict[str, Any]] = []
        self.steps: list[dict[str, Any]] = []
        self.ends: int = 0
        self.destroys: int = 0
        self._sess_seq: int = 0

    def session_begin(
        self,
        width: int,
        height: int,
        num_steps: int,
        max_context_dims: tuple[int, int, int],
        cond_dtype: int,
        options: dict[str, Any] | None,
        *,
        producer_stream: int = 0,
    ) -> object:
        self._sess_seq += 1
        sess = object()
        self.current_session = sess
        self.begins.append(
            {
                "id": self._sess_seq,
                "width": width,
                "height": height,
                "num_steps": num_steps,
                "max_context_dims": tuple(max_context_dims),
                "cond_dtype": cond_dtype,
                "options": json.loads(json.dumps(options)) if options is not None else None,
                "producer_stream": producer_stream,
            }
        )
        return sess

    def step(self, params: Any) -> None:
        self.steps.append(
            {
                "dims": tuple(int(params.dims[i]) for i in range(5)),
                "sigma": float(params.sigma),
                "step_index": int(params.step_index),
                "total_steps": int(params.total_steps),
                "cfg_context_key": int(params.cfg_context_key),
                "producer_stream": int(params.producer_stream),
                "latent_in_ptr": int(params.latent_in),
            }
        )
        # Zero output deterministically
        # (caller allocates empty buffer; leave untouched for pure-CPU speed unless inspected)

    def end_session_if_open(self) -> tuple[bool, bool]:
        if self.current_session is not None:
            self.current_session = None
            self.ends += 1
            return (True, True)
        return (False, True)

    def destroy(self) -> None:
        self.end_session_if_open()
        self.destroys += 1

    def resident_vram_bytes(self) -> int:
        return 0

    def unload_vram(self, _req: int = 0, **_kw: Any) -> int:
        return 0


class _FakeVersionedLib:
    def __init__(self, version: tuple[int, int, int]) -> None:
        self._ver_str = ".".join(str(x) for x in version)
        self._qf_marker_version = self._ver_str

    def qf_version(self) -> bytes:
        return self._ver_str.encode("utf-8")


def _make_model(
    *,
    parallel: ParallelConfig | None = None,
    lib: Any = None,
    default_rope_options: dict[str, float] | None = None,
    default_steps: int = 10,
) -> tuple[QuantFuncScail2Transformer3DModel, _FakeScail2Handle]:
    handle = _FakeScail2Handle(lib=lib)
    preset_doc = load_scail2_preset_doc()
    preset = PresetMetadata.from_arch("scail2")
    cfg = json.loads(
        (REPO_ROOT / "quantfunc" / "presets" / "scail2" / "transformer" / "config.json").read_text(
            encoding="utf-8"
        )
    )
    eng_cfg = EngineConfig(parallel=parallel) if parallel is not None else EngineConfig()
    model = QuantFuncScail2Transformer3DModel(
        handle=handle,
        lib=lib,
        config=cfg,
        preset=preset,
        engine_config=eng_cfg,
        torch_dtype=torch.float32,
        default_rope_options=default_rope_options,
    )
    model._session_tracker = AutoSessionTracker(
        handle,
        default_steps=default_steps,
        on_session_reset=model._clear_session_ctx_caches,
    )
    assert model.in_channels == int(preset_doc["allowed_geometries"][0]["in_dim"])
    assert model.mask_channels == int(preset_doc["allowed_geometries"][0]["mask_dim"])
    assert model.out_channels == int(preset_doc["allowed_geometries"][0]["out_dim"])
    return model, handle


class _FakeVae:
    """Tiny deterministic 4x8x8 16-channel video VAE mock."""

    def __init__(self) -> None:
        self.encode_calls: list[tuple[int, ...]] = []
        self.encoded_inputs: list[torch.Tensor] = []
        self.decode_calls: list[tuple[int, ...]] = []

    def encode(self, video_bcthw: torch.Tensor) -> SimpleNamespace:
        self.encode_calls.append(tuple(int(d) for d in video_bcthw.shape))
        self.encoded_inputs.append(video_bcthw.detach().clone())
        b, _, f, h, w = video_bcthw.shape
        t_lat = (f - 1) // 4 + 1
        h_lat = max(1, h // 8)
        w_lat = max(1, w // 8)
        fill = float(video_bcthw.mean().item())
        lat = torch.full((b, 16, t_lat, h_lat, w_lat), fill, dtype=torch.float32, device=video_bcthw.device)
        return SimpleNamespace(latents=lat)

    def decode(self, z_bcthw: torch.Tensor) -> SimpleNamespace:
        self.decode_calls.append(tuple(int(d) for d in z_bcthw.shape))
        b, _, t_lat, h_lat, w_lat = z_bcthw.shape
        f = (t_lat - 1) * 4 + 1
        vid = torch.zeros((b, 3, f, h_lat * 8, w_lat * 8), dtype=torch.float32, device=z_bcthw.device)
        return SimpleNamespace(sample=vid)


# ── 1. Registration, exports, auto-detection, and hygiene ──────────────────


def test_exports_auto_registration_and_arch_detection(tmp_path: Path) -> None:
    assert "scail2" in auto_mod._BUILTIN_ARCH_MODULES
    assert auto_mod._BUILTIN_ARCH_MODULES["scail2"] == "quantfunc.models.scail2"
    assert quantfunc.QuantFuncScail2Transformer3DModel is QuantFuncScail2Transformer3DModel
    assert quantfunc.QuantFuncScail2Pipeline is QuantFuncScail2Pipeline
    assert quantfunc.load_scail2_pipeline is load_scail2_pipeline
    assert quantfunc.extract_scail2_mask_to_28ch is extract_scail2_mask_to_28ch
    assert quantfunc.build_scail2_sigmas is build_scail2_sigmas

    spec = get_model_spec("scail2")
    assert spec.engine_arch == "scail2"
    assert spec.supports_vae_path is True
    assert spec.supports_rope_scale is True
    assert spec.supports_refs_speedup is False
    assert spec.supports_ref_latents_method is False

    # Config and class-name detection
    assert detect_model_arch({"_class_name": "SCAIL2WanModel"}) == "scail2"
    assert detect_model_arch({"_class_name": "WanSCAILModel"}) == "scail2"
    assert detect_model_arch({"image_model": "scail2"}) == "scail2"

    # Filename detection: 5 disjoint hints match; excluded hints rejected
    preset_doc = load_scail2_preset_doc()
    assert len(preset_doc["file_hints"]) == 5
    for sample in (
        "wan2.1_14B_SCAIL_2_int8_convrot.safetensors",
        "wan2.1_14B_SCAIL_2_fp8_scaled.safetensors",
        "wan2.1_14B_SCAIL_2_fp16.safetensors",
        "scail2_nvfp4.safetensors",
        "scail-2_quantfunc.safetensors",
    ):
        assert detect_model_arch(sample) == "scail2", sample

    # Header detection with 6 anchors (with wrapper prefix)
    ckpt = _write_safetensors_header(
        tmp_path / "model.safetensors",
        _scail2_minimal_tensors(prefix="model.diffusion_model.", full_blocks=True),
    )
    assert detect_model_arch(ckpt) == "scail2"

    # SCAIL-Preview missing patch_embedding_mask.weight must NOT detect as scail2
    prev_tensors = _scail2_minimal_tensors()
    del prev_tensors["patch_embedding_mask.weight"]
    prev_ckpt = _write_safetensors_header(tmp_path / "preview.safetensors", prev_tensors)
    with pytest.raises(ValueError):
        detect_model_arch(prev_ckpt)


def test_models_scail2_zero_hardcoded_geometry_and_pipeline_no_lib() -> None:
    model_src = (REPO_ROOT / "quantfunc" / "models" / "scail2.py").read_text(encoding="utf-8")
    tree = ast.parse(model_src)
    # M15b: no hardcoded 14B geometry literals in quantfunc/models/scail2.py
    forbidden_ints = {5120, 20, 28, 16, 40, 1280, 4096, 13824}
    found = [
        (node.lineno, node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and type(node.value) is int and node.value in forbidden_ints
    ]
    assert found == [], f"Hardcoded geometry int(s) in quantfunc/models/scail2.py: {found}"

    pipe_src = (REPO_ROOT / "quantfunc" / "pipelines" / "scail2.py").read_text(encoding="utf-8")
    pipe_tree = ast.parse(pipe_src)
    for node in ast.walk(pipe_tree):
        assert not (isinstance(node, ast.Import) and any(a.name == "ctypes" for a in node.names))
        assert not (isinstance(node, ast.Attribute) and node.attr == "_lib")


# ── 2. Checkpoint validation (6 anchors, missing block key, mxfp8, geometry) ─


def test_validate_scail2_checkpoint_positive_and_negative(tmp_path: Path) -> None:
    # Positive: full 40 blocks with wrapper prefix
    ok_path = _write_safetensors_header(
        tmp_path / "scail2_full.safetensors",
        _scail2_minimal_tensors(prefix="diffusion_model.", full_blocks=True),
    )
    info = validate_scail2_checkpoint(str(ok_path))
    assert info["dim"] == 5120
    assert info["in_dim"] == 20
    assert info["mask_dim"] == 28
    assert info["out_dim"] == 16
    assert info["num_layers"] == 40

    # Negative: missing each of the 6 anchors
    for missing_key in (
        "patch_embedding_mask.weight",
        "patch_embedding_pose.weight",
        "patch_embedding.weight",
        "head.modulation",
        "img_emb.proj.1.weight",
        "blocks.0.cross_attn.k_img.weight",
    ):
        bad = _scail2_minimal_tensors()
        del bad[missing_key]
        p = _write_safetensors_header(tmp_path / f"miss_{missing_key.replace('.', '_')}.safetensors", bad)
        with pytest.raises(ValueError, match="anchor"):
            validate_scail2_checkpoint(str(p))

    # Negative: missing per-block k_img weight inside block 23
    miss_blk = _scail2_minimal_tensors(full_blocks=True)
    del miss_blk["blocks.23.cross_attn.k_img.weight"]
    p_blk = _write_safetensors_header(tmp_path / "miss_blk23.safetensors", miss_blk)
    with pytest.raises(ValueError, match=r"blocks\.23\.cross_attn\.k_img"):
        validate_scail2_checkpoint(str(p_blk))

    # Negative: wrong block count (missing block 39)
    short_blk = _scail2_minimal_tensors(full_blocks=True)
    del short_blk["blocks.39.cross_attn.k_img.weight"]
    del short_blk["blocks.39.ffn.0.weight"]
    p_short = _write_safetensors_header(tmp_path / "short_blk.safetensors", short_blk)
    with pytest.raises(ValueError, match="block indices"):
        validate_scail2_checkpoint(str(p_short))

    # Negative: mxfp8 / mixed mxfp8 rejected fail-closed
    mx_meta = {
        "_quantization_metadata": json.dumps(
            {"layers": {"blocks.0.self_attn.v": {"format": "mxfp8", "block_size": 32}}}
        )
    }
    p_mx = _write_safetensors_header(tmp_path / "mxfp8.safetensors", _scail2_minimal_tensors(), metadata=mx_meta)
    with pytest.raises(ValueError, match="LD_FMT_UNS"):
        validate_scail2_checkpoint(str(p_mx))

    # Negative: 1.3B / non-14B geometry rejected
    small_t = _scail2_minimal_tensors()
    small_t["patch_embedding.weight"] = ("F32", [1536, 20, 1, 2, 2])
    small_t["patch_embedding_pose.weight"] = ("F32", [1536, 20, 1, 2, 2])
    small_t["patch_embedding_mask.weight"] = ("F32", [1536, 28, 1, 2, 2])
    small_t["head.head.weight"] = ("F16", [64, 1536])
    p_small = _write_safetensors_header(tmp_path / "small.safetensors", small_t)
    with pytest.raises(ValueError, match="unsupported geometry"):
        validate_scail2_checkpoint(str(p_small))

    # Negative: forbidden Wan 2.2 / extension key rejected
    ext_t = _scail2_minimal_tensors()
    ext_t["vace_blocks.0.weight"] = ("F16", [5120, 5120])
    p_ext = _write_safetensors_header(tmp_path / "ext.safetensors", ext_t)
    with pytest.raises(ValueError, match="forbidden extension"):
        validate_scail2_checkpoint(str(p_ext))


# ── 3. RoPE options (strict scale > 0 scoped to scail2 only) ───────────────


def test_scail2_rope_options_strict_positive_scale() -> None:
    assert validate_scail2_rope_options(None) is None
    opts = validate_scail2_rope_options({"scale_t": 1.0, "scale_x": 2.0, "shift_x": 120.5})
    assert opts == {"scale_t": 1.0, "scale_x": 2.0, "shift_x": 120.5}

    for k in ("scale_t", "scale_x", "scale_y"):
        with pytest.raises(ValueError, match="strictly positive"):
            validate_scail2_rope_options({k: 0.0})
        with pytest.raises(ValueError, match="strictly positive"):
            validate_scail2_rope_options({k: -1.0})
        with pytest.raises(ValueError, match="strictly positive"):
            validate_scail2_rope_options({k: 1001.0})

    for bad in (float("nan"), float("inf"), True, "1.0"):
        with pytest.raises(ValueError):
            validate_scail2_rope_options({"shift_y": bad})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="unsupported key"):
        validate_scail2_rope_options({"scale_z": 1.0})


# ── 4. Transformer forward: ref_mask_flag, pose toggle, av_conds, multi-GPU ─


def test_forward_ref_mask_flag_false_and_pose_toggle_preserves_cursor() -> None:
    model, handle = _make_model(lib=_FakeVersionedLib((0, 0, 31)), default_steps=6)
    x = torch.randn(1, 16, 2, 8, 8)
    ctx = torch.randn(1, 4, 4096)
    ref_lat = torch.randn(1, 20, 1, 8, 8)
    ref_mask = torch.zeros(1, 28, 3, 8, 8)
    pose_lat = torch.randn(1, 20, 2, 4, 4)
    drv_mask = torch.zeros(1, 28, 2, 4, 4)
    clip_fea = torch.randn(1, 257, 1280)

    with torch.inference_mode():
        # Step 0: pose + driving_mask active, explicit ref_mask_flag=False (Replacement)
        out0 = model(
            x,
            ctx,
            timestep=0.9,
            reference_latent=ref_lat,
            ref_mask_28ch=ref_mask,
            pose_latents=pose_lat,
            driving_mask_28ch=drv_mask,
            clip_fea=clip_fea,
            ref_mask_flag=False,
        )
        assert out0.sample.shape == (1, 16, 2, 8, 8)
        opts0 = handle.begins[-1]["options"]
        assert opts0["ref_mask_flag"] is False
        assert [c["kind"] for c in opts0["av_conds"]] == [
            "ref_latent",
            "ref_mask",
            "pose_latent",
            "driving_mask",
            "clip_vision_fea",
        ]
        assert handle.steps[-1]["step_index"] == 0
        cfg_key_0 = handle.steps[-1]["cfg_context_key"]

        # Step 1: pose_latents=None while driving_mask_28ch is STILL passed -> MUST strip driving_mask
        # AND preserve step_index=1 & cfg_context_key via options_only_rotate!
        model(
            x,
            ctx,
            timestep=0.7,
            reference_latent=ref_lat,
            ref_mask_28ch=ref_mask,
            pose_latents=None,
            driving_mask_28ch=drv_mask,
            clip_fea=clip_fea,
            ref_mask_flag=False,
        )
        assert len(handle.begins) == 2
        opts1 = handle.begins[-1]["options"]
        assert opts1["ref_mask_flag"] is False
        assert [c["kind"] for c in opts1["av_conds"]] == [
            "ref_latent",
            "ref_mask",
            "clip_vision_fea",
        ]
        assert handle.steps[-1]["step_index"] == 1
        assert handle.steps[-1]["cfg_context_key"] == cfg_key_0

        # Step 2: pose returns -> re-opens session with driving_mask restored & step_index=2
        model(
            x,
            ctx,
            timestep=0.5,
            reference_latent=ref_lat,
            ref_mask_28ch=ref_mask,
            pose_latents=pose_lat,
            driving_mask_28ch=drv_mask,
            clip_fea=clip_fea,
            ref_mask_flag=False,
        )
        assert len(handle.begins) == 3
        assert [c["kind"] for c in handle.begins[-1]["options"]["av_conds"]] == [
            "ref_latent",
            "ref_mask",
            "pose_latent",
            "driving_mask",
            "clip_vision_fea",
        ]
        assert handle.steps[-1]["step_index"] == 2
        assert handle.steps[-1]["cfg_context_key"] == cfg_key_0

    # Mutation M13: stripping driving_mask removed -> driving_mask would leak when pose_latents is None
    src = textwrap.dedent(inspect.getsource(QuantFuncScail2Transformer3DModel._validate_and_prepare_inputs))
    mut_src = src.replace("    if pose_latents is None:\n        eff_sam = None\n", "    if pose_latents is None:\n        pass\n", 1)
    assert mut_src != src
    ns: dict[str, Any] = {}
    exec(mut_src, scail2_model_mod.__dict__, ns)
    mut_res = ns["_validate_and_prepare_inputs"](
        model,
        hidden_states=x,
        encoder_hidden_states=ctx,
        timestep=0.7,
        history_mask=None,
        clip_fea=None,
        clip_vision_output=None,
        reference_latent=None,
        pose_latents=None,
        ref_mask_latents=None,
        sam_latents=None,
        driving_mask_28ch=drv_mask,
        ref_mask_28ch=None,
        ref_mask_flag=True,
    )
    assert mut_res["eff_sam"] is not None


def test_forward_rejects_old_engine_and_invalid_inputs() -> None:
    # Engine < 0.0.31 rejected for SCAIL-2 / ref_mask_flag
    old_model, _ = _make_model(lib=_FakeVersionedLib((0, 0, 30)))
    x = torch.randn(1, 20, 2, 8, 8)
    ctx = torch.randn(1, 4, 4096)
    with pytest.raises(UnsupportedError, match="0.0.31"):
        old_model(x, ctx, timestep=0.9, ref_mask_flag=False)

    model, handle = _make_model(lib=_FakeVersionedLib((0, 0, 31)))

    # Non-bool ref_mask_flag rejected
    for bad_flag in (0, 1, "false", None):
        with pytest.raises(ValueError, match="strict bool"):
            model(x, ctx, timestep=0.9, ref_mask_flag=bad_flag)  # type: ignore[arg-type]

    # Disallowed Wan/H3 kwargs rejected
    for kw in (
        {"frame_t_scales": [1.0, 1.0]},
        {"denoise_mask": torch.ones(1, 1, 2, 8, 8)},
        {"audio_embed": torch.zeros(1, 2, 4)},
        {"ref_latents_method": "index"},
        {"sample_sigmas": [1.0, 0.0]},
        {"guidance": 4.0},
        {"additional_t_cond": 1},
    ):
        with pytest.raises(ValueError, match="does not support"):
            model(x, ctx, timestep=0.9, **kw)

    # Bad shapes: channels, context dim, ref_mask channel count, driving_mask mismatch, clip dim
    with pytest.raises(ValueError, match="channels"):
        model(torch.randn(1, 12, 2, 8, 8), ctx, timestep=0.9)
    with pytest.raises(ValueError, match="history_mask"):
        model(x, ctx, timestep=0.9, history_mask=torch.zeros(1, 4, 2, 8, 8))
    with pytest.raises(ValueError, match="encoder_hidden_states"):
        model(x, torch.randn(1, 4, 2048), timestep=0.9)
    with pytest.raises(ValueError, match="ref_mask_latents"):
        model(x, ctx, timestep=0.9, ref_mask_latents=torch.zeros(1, 16, 2, 8, 8))
    with pytest.raises(ValueError, match="driving_mask"):
        model(
            x,
            ctx,
            timestep=0.9,
            pose_latents=torch.zeros(1, 20, 2, 4, 4),
            driving_mask_28ch=torch.zeros(1, 28, 3, 4, 4),
        )
    with pytest.raises(ValueError, match="clip_fea"):
        model(x, ctx, timestep=0.9, clip_fea=torch.zeros(1, 257, 768))
    with pytest.raises(ValueError, match="at most one"):
        model(
            x,
            ctx,
            timestep=0.9,
            clip_fea=torch.zeros(1, 257, 1280),
            clip_vision_output={"last_hidden_state": torch.zeros(1, 257, 1280)},
        )

    # Single-GPU B=2 runs two serial B=1 native steps (never B=2 on single card)
    x2 = torch.randn(2, 20, 2, 8, 8)
    ctx2 = torch.randn(2, 4, 4096)
    out2 = model(x2, ctx2, timestep=0.8)
    assert out2.sample.shape == (2, 16, 2, 8, 8)
    assert all(s["dims"][0] == 1 for s in handle.steps)

    # clip_vision_output dict compatibility (ComfyUI style)
    model(x, ctx, timestep=0.6, clip_vision_output={"penultimate_hidden_states": torch.randn(1, 257, 1280)})
    assert handle.begins[-1]["options"]["av_conds"][-1]["kind"] == "clip_vision_fea"


def test_multigpu_cfg_parallel_strict_2gpu_only_boundaries() -> None:
    x2 = torch.randn(2, 20, 2, 8, 8)
    ctx2 = torch.randn(2, 4, 4096)
    x1 = torch.randn(1, 20, 2, 8, 8)
    ctx1 = torch.randn(1, 4, 4096)

    # 2-GPU cfg_parallel allowed for B=2
    m2, _ = _make_model(parallel=ParallelConfig(devices=(0, 1), strategy="cfg_parallel"))
    assert m2.supports_cfg_parallel() is True

    # 4-GPU hybrid_cfg_sp rejected fail-closed
    m_hyb, _ = _make_model(parallel=ParallelConfig(devices=(0, 1, 2, 3), strategy="hybrid_cfg_sp"))
    assert m_hyb.supports_cfg_parallel() is False
    with pytest.raises(ValueError, match="hybrid_cfg_sp"):
        m_hyb(x2, ctx2, timestep=0.9)

    # 3-GPU odd world auto rejected for B=2, allowed for B=1 stage_split
    m_odd, _ = _make_model(parallel=ParallelConfig(devices=(0, 1, 2), strategy="auto"))
    assert m_odd.supports_cfg_parallel() is False
    with pytest.raises(ValueError, match="odd world_size"):
        m_odd(x2, ctx2, timestep=0.9)

    m_stage3, h_stage3 = _make_model(parallel=ParallelConfig(devices=(0, 1, 2), strategy="stage_split"))
    assert m_stage3.supports_cfg_parallel() is False
    m_stage3(x1, ctx1, timestep=0.9)
    assert h_stage3.steps[-1]["dims"][0] == 1

    # 4-GPU ulysses_sp does NOT enable B=2 cfg_parallel
    m_sp4, _ = _make_model(parallel=ParallelConfig(devices=(0, 1, 2, 3), strategy="ulysses_sp"))
    assert m_sp4.supports_cfg_parallel() is False


# ── 5. Pipeline helpers: 28ch mask, replacement cutout, truncation, cache ──


def test_extract_scail2_mask_to_28ch_exact_colors_and_strict_bounds() -> None:
    # Build 5-frame 16x16 RGB mask: frame 0 red, frames 1..4 blue
    rgb = torch.zeros(5, 16, 16, 3)
    rgb[0, :, :, 0] = 1.0  # red -> ch 1
    rgb[1:, :, :, 2] = 1.0  # blue -> ch 3
    out = extract_scail2_mask_to_28ch(rgb, strict=True)
    # BCTHW: [1, 28, T_lat=2, H_lat=2, W_lat=2]
    assert out.shape == (1, 28, 2, 2, 2)
    # Latent frame 0 stacks 4 copies of frame 0 (red -> channel 1 in each 7ch group)
    for g in range(4):
        assert torch.allclose(out[0, g * 7 + 1, 0], torch.ones(2, 2))
        assert torch.allclose(out[0, g * 7 + 3, 0], torch.zeros(2, 2))
    # Latent frame 1 stacks frames 1..4 (blue -> channel 3 in each 7ch group)
    for g in range(4):
        assert torch.allclose(out[0, g * 7 + 3, 1], torch.ones(2, 2))
        assert torch.allclose(out[0, g * 7 + 1, 1], torch.zeros(2, 2))

    # Strict mode rejects (T-1) % 4 != 0 and out-of-range values
    with pytest.raises(ValueError, match="% 4"):
        extract_scail2_mask_to_28ch(torch.zeros(4, 16, 16, 3), strict=True)
    with pytest.raises(ValueError, match=r"\[0\.0, 1\.0\]"):
        extract_scail2_mask_to_28ch(torch.full((5, 16, 16, 3), 1.5), strict=True)
    with pytest.raises(ValueError, match="NaN"):
        bad = torch.zeros(5, 16, 16, 3)
        bad[0, 0, 0, 0] = float("nan")
        extract_scail2_mask_to_28ch(bad, strict=False)
    # Non-strict mode handles arbitrary T safely by truncating tail
    assert extract_scail2_mask_to_28ch(torch.zeros(6, 16, 16, 3), strict=False).shape == (1, 28, 2, 2, 2)


def test_replacement_cutout_tail_repeat_and_joint_truncation() -> None:
    # 3 reference images, only 2 masks -> index mapping MUST be [0, 1, 1]!
    ref_imgs = torch.ones(3, 32, 32, 3)
    ref_masks = torch.zeros(2, 32, 32, 3)
    ref_masks[0, :, :16, 0] = 0.5  # > 0.1 on left half only
    ref_masks[1, :, 16:, 2] = 0.11  # > 0.1 on right half only (reused for img 2!)

    # Animation mode keeps images untouched
    anim = prepare_scail2_replacement_refs(
        ref_imgs, ref_masks, width=32, height=32, replacement_mode=False
    )
    assert torch.equal(anim, ref_imgs)

    # Replacement mode applies exact mask matte with repeat-tail [0, 1, 1]
    rep = prepare_scail2_replacement_refs(
        ref_imgs, ref_masks, width=32, height=32, replacement_mode=True
    )
    assert torch.all(rep[0, :, :16] == 1.0) and torch.all(rep[0, :, 16:] == 0.0)
    assert torch.all(rep[1, :, :16] == 0.0) and torch.all(rep[1, :, 16:] == 1.0)
    assert torch.all(rep[2, :, :16] == 0.0) and torch.all(rep[2, :, 16:] == 1.0)

    # Threshold boundary: exactly 0.1 is NOT > 0.1 -> masked out to black
    edge_mask = torch.full((1, 32, 32, 3), 0.1)
    edge_out = prepare_scail2_replacement_refs(
        ref_imgs[:1], edge_mask, width=32, height=32, replacement_mode=True
    )
    assert torch.all(edge_out == 0.0)

    # Joint truncation: ((min(min(ts), length) - 1) // 4) * 4 + 1
    pv = torch.zeros(100, 32, 32, 3)
    pm = torch.zeros(90, 32, 32, 3)
    # Offset 76 -> remaining pv=24, pm=14 -> min=14 -> ((14-1)//4)*4+1 = 13
    pv_t, pm_t = truncate_scail2_pose_and_mask(pv, pm, video_frame_offset=76, length=81)
    assert pv_t is not None and pm_t is not None
    assert pv_t.shape[0] == 13 and pm_t.shape[0] == 13

    # Offset >= length -> None
    pv_n, pm_n = truncate_scail2_pose_and_mask(pv, pm, video_frame_offset=100, length=81)
    assert pv_n is None and pm_n is None


def test_clip_vision_feature_cache_bounds_sha256_and_clone_mutation() -> None:
    cache = ClipVisionFeatureCache()
    assert cache._max_entries == SCAIL2_CLIP_CACHE_MAX_ENTRIES

    img_a = torch.zeros(1, 16, 16, 3)
    img_b = torch.zeros(1, 16, 16, 3)
    img_b[0, 15, 15, 2] = 1.0  # differs only at final byte -> full-byte SHA-256 MUST distinguish
    assert cache.key_for(img_a) != cache.key_for(img_b)

    calls = 0

    def _compute() -> torch.Tensor:
        nonlocal calls
        calls += 1
        return torch.ones(1, 257, 1280)

    feat1 = cache.get_or_compute(img_a, _compute)
    assert calls == 1
    feat1.fill_(999.0)  # caller mutates returned tensor!
    feat2 = cache.get_or_compute(img_a, _compute)
    assert calls == 1  # cache hit
    assert torch.all(feat2 == 1.0)  # .clone() protected cached copy

    # Mutation M16: dropping .clone() allows caller mutation to corrupt cache
    src = textwrap.dedent(inspect.getsource(ClipVisionFeatureCache.get))
    mut_src = src.replace("return hit[0].clone()", "return hit[0]", 1)
    assert mut_src != src
    ns: dict[str, Any] = {}
    exec(mut_src, scail2_pipe_mod.__dict__, ns)
    leaked = ns["get"](cache, img_a)
    leaked.fill_(-7.0)
    assert torch.all(cache.get(img_a) == -7.0)

    # LRU eviction at 4 entries
    cache.clear()
    for idx in range(5):
        img = torch.full((1, 4, 4, 3), float(idx))
        cache.put(img, torch.full((1, 4, 8), float(idx)))
    assert cache.entry_count == 4
    assert cache.get(torch.full((1, 4, 4, 3), 0.0)) is None  # evicted
    assert cache.get(torch.full((1, 4, 4, 3), 4.0)) is not None

    # Entry exceeding 4 MiB is returned cloned without polluting cache
    cache.clear()
    huge = torch.zeros(1, (SCAIL2_CLIP_CACHE_MAX_ENTRY_BYTES // 4) + 1, dtype=torch.float32)
    ret_huge = cache.put("huge", huge)
    assert ret_huge.shape == huge.shape and ret_huge.data_ptr() != huge.data_ptr()
    assert cache.entry_count == 0


def test_pipeline_replacement_multiref_pose_window_extension_and_loader() -> None:
    model, handle = _make_model(lib=_FakeVersionedLib((0, 0, 31)), default_steps=10)
    vae = _FakeVae()
    clip_calls = 0

    def _clip_enc(img: torch.Tensor) -> torch.Tensor:
        nonlocal clip_calls
        clip_calls += 1
        return torch.full((1, 257, 1280), float(img.mean().item()) + 1.0)

    pipe = load_scail2_pipeline(
        "dummy",
        transformer=model,
        vae=vae,
        clip_vision_encoder=_clip_enc,
        attach_hooks=False,
    )
    assert isinstance(pipe, QuantFuncScail2Pipeline)
    assert build_scail2_sigmas(SCAIL2_DEFAULT_STEPS, shift=SCAIL2_DEFAULT_SHIFT)[-1] == 0.0
    assert SCAIL2_DEFAULT_WIDTH == 512 and SCAIL2_DEFAULT_HEIGHT == 896 and SCAIL2_DEFAULT_LENGTH == 81

    # Multi-ref (2 images) + pose_start=0.0, pose_end=0.5 (4 steps -> steps 0,1,2 active; step 3 stripped)
    # Replacement mode -> ref_mask_flag=False straight through
    ref_imgs = torch.zeros(2, 64, 64, 3)
    ref_imgs[0] = 0.2  # primary
    ref_imgs[1] = 0.8  # additional (must be ordered BEFORE primary!)
    ref_masks = torch.ones(2, 64, 64, 3)
    pose_vid = torch.zeros(5, 64, 64, 3)
    pose_msk = torch.zeros(5, 64, 64, 3)
    prev = torch.full((5, 64, 64, 3), 0.5)
    pos = torch.randn(1, 4, 4096)
    neg = torch.randn(1, 4, 4096)

    captured_ref_lats: list[torch.Tensor] = []

    with torch.inference_mode():
        res1 = pipe(
            prompt_embeds=pos,
            negative_prompt_embeds=neg,
            reference_image=ref_imgs,
            reference_image_mask=ref_masks,
            pose_video=pose_vid,
            pose_video_mask=pose_msk,
            previous_frames=prev,
            previous_frame_count=5,
            video_frame_offset=5,  # 5 - 5 = 0 -> next_offset = 0 + 5 = 5
            replacement_mode=True,
            pose_start=0.0,
            pose_end=0.5,
            width=64,
            height=64,
            length=5,
            num_inference_steps=4,
            guidance_scale=5.0,
            callback_on_step_end=lambda _i, _s, _l: captured_ref_lats.append(
                model._scail2_cond_keepalive["ref_latent"].detach().clone()
            ),
            output_type="latent",
        )
        assert res1.frames.shape == (1, 16, 2, 8, 8)
        assert res1.video_frame_offset == 5
        assert clip_calls == 1
        assert handle.begins[0]["options"]["ref_mask_flag"] is False
        # Step 0 includes pose+driving_mask; Step 3 (frac=0.75 > 0.5) strips pose+driving_mask
        kinds_first = [c["kind"] for c in handle.begins[0]["options"]["av_conds"]]
        kinds_last = [c["kind"] for c in handle.begins[-1]["options"]["av_conds"]]
        assert "pose_latent" in kinds_first and "driving_mask" in kinds_first
        assert "pose_latent" not in kinds_last and "driving_mask" not in kinds_last

        # Multi-ref reordering assertion: additional ref (0.8 -> +0.6 in [-1,1]) MUST precede primary ref (0.2 -> -0.6)
        # in the concatenated ref_latent passed to the transformer (deleting reorder flips frame 0 < frame 1!).
        assert len(captured_ref_lats) == 4
        ref_lat_sent = captured_ref_lats[0]
        assert int(ref_lat_sent.shape[2]) == 2
        ref_t0_mean = float(ref_lat_sent[0, :16, 0].float().mean().item())
        ref_t1_mean = float(ref_lat_sent[0, :16, 1].float().mean().item())
        assert ref_t0_mean > ref_t1_mean + 0.5

        # Run 2 with same reference image -> CLIP vision cache HIT (clip_calls stays 1!)
        res2 = pipe(
            prompt_embeds=pos,
            reference_image=ref_imgs,
            width=64,
            height=64,
            length=5,
            num_inference_steps=2,
            guidance_scale=1.0,
            output_type="pt",
        )
        assert clip_calls == 1
        assert res2.frames.shape == (1, 3, 5, 64, 64)

    # Reject vae/vae_path conflict & verify gpu_devices / parallel_config passthrough
    with pytest.raises(ValueError, match="Cannot pass both"):
        load_scail2_pipeline("dummy", transformer=model, vae=vae, vae_path="x.safetensors", attach_hooks=False)

    captured: dict[str, Any] = {}
    orig_fp = QuantFuncScail2Transformer3DModel.from_pretrained
    from quantfunc.core import _gpu_combos as gpu_combos_mod
    from quantfunc.core import config as cfg_mod

    orig_probe = gpu_combos_mod.probe_gpu_inventory
    fake_inv = (
        gpu_combos_mod.GpuInfo(index=0, name="MockGPU", sm=89, total_vram_bytes=24 * (1 << 30)),
        gpu_combos_mod.GpuInfo(index=1, name="MockGPU", sm=89, total_vram_bytes=24 * (1 << 30)),
    )

    @classmethod  # type: ignore[misc]
    def _fake_fp(cls: Any, path: Any, **kw: Any) -> Any:
        captured["path"] = path
        captured.update(kw)
        return model

    QuantFuncScail2Transformer3DModel.from_pretrained = _fake_fp  # type: ignore[method-assign]
    gpu_combos_mod.probe_gpu_inventory = lambda **_kw: fake_inv  # type: ignore[assignment]
    cfg_mod.probe_gpu_inventory = lambda **_kw: fake_inv  # type: ignore[assignment]
    try:
        load_scail2_pipeline("dummy", gpu_devices=(0, 1), attach_hooks=False)
        assert isinstance(captured["parallel"], ParallelConfig)
        assert captured["parallel"].devices == (0, 1)
        captured.clear()
        par_cfg = ParallelConfig(devices=(0, 1), strategy="cfg_parallel")
        load_scail2_pipeline("dummy", parallel=par_cfg, attach_hooks=False)
        assert captured["parallel"] is par_cfg
    finally:
        QuantFuncScail2Transformer3DModel.from_pretrained = orig_fp  # type: ignore[method-assign]
        gpu_combos_mod.probe_gpu_inventory = orig_probe  # type: ignore[assignment]
        cfg_mod.probe_gpu_inventory = orig_probe  # type: ignore[assignment]


# ── 6. Phase 2 wire_transport integration (active after Phase 2 merge) ─────


def test_phase2_wire_transport_scail2_allowlist_and_ref_mask_flag() -> None:
    assert "scail2" in _wt.VALID_MODEL_ARCHES
    assert len(_wt.VALID_MODEL_ARCHES - {"auto"}) == 20
    assert "ref_mask_flag" in _wt.SESSION_OPTIONS_ALLOWLIST
    assert "step_cache_diff_beta" in _wt.SESSION_OPTIONS_ALLOWLIST
    assert len(_wt.SESSION_OPTIONS_ALLOWLIST) == 50
    encoded = _wt.validate_session_options(
        {"ref_mask_flag": False, "rope_options": {"scale_t": 1.0, "shift_x": 120.5}},
        model_arch="scail2",
        engine_version=(0, 0, 31),
    )
    assert encoded is not None and json.loads(encoded)["ref_mask_flag"] is False
    with pytest.raises(Exception):
        _wt.validate_session_options(
            {"frame_t_scales": [1.0, 1.0]},
            model_arch="scail2",
            engine_version=(0, 0, 31),
        )
    with pytest.raises(Exception):
        _wt.validate_session_options(
            {"ref_mask_flag": False},
            model_arch="wan",
            engine_version=(0, 0, 31),
        )


def test_mixed_precision_noncontig_conds_keep_stable_ptr_and_single_session() -> None:
    """CR P1: bfloat16 model fed identical fp32/non-contiguous cond slices across 4 steps reuses one session & stable data_ptrs."""
    handle = _FakeScail2Handle(lib=_FakeVersionedLib((0, 0, 31)))
    preset = PresetMetadata.from_arch("scail2")
    cfg = json.loads(
        (REPO_ROOT / "quantfunc" / "presets" / "scail2" / "transformer" / "config.json").read_text(
            encoding="utf-8"
        )
    )
    model = QuantFuncScail2Transformer3DModel(
        handle=handle,
        lib=handle.lib,
        config=cfg,
        preset=preset,
        engine_config=EngineConfig(),
        torch_dtype=torch.bfloat16,
    )
    model._session_tracker = AutoSessionTracker(
        handle,
        default_steps=4,
        on_session_reset=model._clear_session_ctx_caches,
    )

    x = torch.randn(1, 20, 2, 8, 8, dtype=torch.bfloat16)
    ctx = torch.randn(1, 4, 4096, dtype=torch.bfloat16)
    # Deliberately non-contiguous fp32 slices (strided along spatial / sequence dim)
    ref_base = torch.randn(1, 20, 1, 8, 16, dtype=torch.float32)
    ref_lat = ref_base[..., ::2]
    assert not ref_lat.is_contiguous() and ref_lat.dtype == torch.float32
    clip_base = torch.randn(1, 514, 1280, dtype=torch.float32)
    clip_fea = clip_base[:, ::2, :]
    assert not clip_fea.is_contiguous() and clip_fea.dtype == torch.float32

    ref_ptrs: list[int] = []
    clip_ptrs: list[int] = []
    with torch.inference_mode():
        for sig in (0.9, 0.7, 0.5, 0.2):
            model(
                x,
                ctx,
                timestep=sig,
                reference_latent=ref_lat,
                clip_fea=clip_fea,
            )
            ref_ptrs.append(model._scail2_cond_keepalive["ref_latent"].data_ptr())
            clip_ptrs.append(model._scail2_cond_keepalive["clip_vision_fea"].data_ptr())

    assert len(handle.begins) == 1
    assert handle.ends == 0
    assert len(handle.steps) == 4
    assert len(set(ref_ptrs)) == 1
    assert len(set(clip_ptrs)) == 1
    assert model._scail2_cond_keepalive["ref_latent"].dtype == torch.bfloat16
    assert model._scail2_cond_keepalive["clip_vision_fea"].dtype == torch.bfloat16


# ── 7. R1 Closures: timestep 0..N-1, scheduler modes, B=2 CFG, zero-NumPy, inference_mode, 1L/patch, LoRA ──


def test_r1_pipeline_timestep_indices_0_to_n_minus_1_and_scheduler_modes() -> None:
    """R1 #3a/3b: Hooked pipeline hits step_index=0..N-1 (not all N-1) and euler/res_multistep/lcm diverge."""
    from quantfunc.accelerate.hooks import attach_session_hooks
    from quantfunc.sampling.res_multistep import FlowMatchResMultistepScheduler

    # 1. With attach_session_hooks active, 40 steps MUST hit exact step_index = 0, 1, ..., 39
    model, handle = _make_model(lib=_FakeVersionedLib((0, 0, 31)), default_steps=40)
    pipe = QuantFuncScail2Pipeline(transformer=model, vae=_FakeVae())
    attach_session_hooks(pipe)
    prompt = torch.randn(1, 4, 4096)
    init_lat = torch.randn(1, 16, 2, 4, 4)
    pipe(
        prompt_embeds=prompt,
        width=32,
        height=32,
        length=5,
        num_inference_steps=40,
        guidance_scale=1.0,
        latents=init_lat.clone(),
        output_type="latent",
    )
    assert len(handle.steps) == 40
    assert [s["step_index"] for s in handle.steps] == list(range(40))
    assert handle.steps[0]["sigma"] == pytest.approx(1.0, abs=1e-5)
    assert handle.steps[-1]["sigma"] > 0.01

    # 2. Scheduler modes (euler vs res_multistep vs lcm) MUST execute scheduler.step() and produce distinct trajectories
    class _DeterministicVelocityXfm:
        in_channels = 20
        out_channels = 16
        dtype = torch.float32
        device = torch.device("cpu")

        def _spatial_scale(self) -> int:
            return 8

        def _temporal_scale(self) -> int:
            return 4

        def reset_request_state(self) -> None:
            pass

        def end_session_if_open(self) -> None:
            pass

        def __call__(self, latents: torch.Tensor, _ctx: torch.Tensor, *, timestep: Any, **_kw: Any) -> Any:
            t_f = float(timestep.item()) if torch.is_tensor(timestep) else float(timestep)
            s = t_f / 1000.0
            # Nonlinear time-varying velocity so 1st-order Euler, 2nd-order res_multistep, and stochastic LCM diverge
            vel = 0.35 * latents + (0.25 * s * s - 0.1)
            return SimpleNamespace(sample=vel)

    lat0 = torch.linspace(-1.0, 1.0, 16 * 2 * 4 * 4, dtype=torch.float32).reshape(1, 16, 2, 4, 4)
    outputs: dict[str, torch.Tensor] = {}
    for mode in ("euler", "res_multistep", "lcm"):
        sched = FlowMatchResMultistepScheduler(num_train_timesteps=1000, shift=5.0, sampler_mode=mode)
        p_mode = QuantFuncScail2Pipeline(
            transformer=_DeterministicVelocityXfm(),  # type: ignore[arg-type]
            scheduler=sched,
        )
        gen = torch.Generator(device="cpu").manual_seed(12345)
        out = p_mode(
            prompt_embeds=prompt,
            width=32,
            height=32,
            length=5,
            num_inference_steps=6,
            guidance_scale=1.0,
            latents=lat0.clone(),
            generator=gen,
            output_type="latent",
        ).frames
        outputs[mode] = out

    assert not torch.allclose(outputs["euler"], outputs["res_multistep"], atol=1e-4)
    assert not torch.allclose(outputs["euler"], outputs["lcm"], atol=1e-4)
    assert not torch.allclose(outputs["res_multistep"], outputs["lcm"], atol=1e-4)

    # 3. Public load_scail2_pipeline default & explicit scheduler modes MUST NOT degenerate res_multistep to Euler
    loader_outputs: dict[str, torch.Tensor] = {}
    for label, sched_arg in (
        ("default", "__OMIT__"),
        ("res_multistep", "res_multistep"),
        ("euler", "euler"),
        ("lcm", "lcm"),
    ):
        kw_ld: dict[str, Any] = {
            "transformer": _DeterministicVelocityXfm(),
            "attach_hooks": False,
        }
        if sched_arg != "__OMIT__":
            kw_ld["scheduler"] = sched_arg
        p_ld = load_scail2_pipeline("dummy", **kw_ld)
        gen = torch.Generator(device="cpu").manual_seed(12345)
        loader_outputs[label] = p_ld(
            prompt_embeds=prompt,
            width=32,
            height=32,
            length=5,
            num_inference_steps=6,
            guidance_scale=1.0,
            latents=lat0.clone(),
            generator=gen,
            output_type="latent",
        ).frames
    assert torch.allclose(loader_outputs["default"], loader_outputs["res_multistep"], atol=1e-6)
    assert not torch.allclose(loader_outputs["default"], loader_outputs["euler"], atol=1e-4)
    assert not torch.allclose(loader_outputs["res_multistep"], loader_outputs["euler"], atol=1e-4)
    assert not torch.allclose(loader_outputs["res_multistep"], loader_outputs["lcm"], atol=1e-4)
    assert not torch.allclose(loader_outputs["euler"], loader_outputs["lcm"], atol=1e-4)

    # 4. Non-1000 num_train_timesteps (e.g. 500) normalizes model timestep to 1000-scale -> hits step_index 0..N-1
    model_500, handle_500 = _make_model(lib=_FakeVersionedLib((0, 0, 31)), default_steps=8)
    sched_500 = FlowMatchResMultistepScheduler(num_train_timesteps=500, shift=5.0, sampler_mode="res_multistep")
    pipe_500 = QuantFuncScail2Pipeline(transformer=model_500, vae=_FakeVae(), scheduler=sched_500)
    attach_session_hooks(pipe_500)
    pipe_500(
        prompt_embeds=prompt,
        width=32,
        height=32,
        length=5,
        num_inference_steps=8,
        guidance_scale=1.0,
        latents=init_lat.clone(),
        output_type="latent",
    )
    assert [s["step_index"] for s in handle_500.steps] == list(range(8))
    assert handle_500.steps[0]["sigma"] == pytest.approx(1.0, abs=1e-5)


def test_r1_cfg_parallel_b2_pipeline_require_shared_and_serial_b2_zero_rotation() -> None:
    """R1 #3c/3d: 2-GPU CFG-parallel batches B=2 in pipeline, rejects mismatched B=2 conds, serial B=2 zero-rotates."""
    from quantfunc.sampling.res_multistep import FlowMatchResMultistepScheduler

    # 1. 2-GPU cfg_parallel pipeline forward batches B=2 per step via _run_cfg_parallel_b2
    #    AND preserves exact [pos, neg] branch ordering (swapping pos/neg MUST fail!)
    par2 = ParallelConfig(devices=(0, 1), strategy="cfg_parallel")
    model2, handle2 = _make_model(parallel=par2, lib=_FakeVersionedLib((0, 0, 31)), default_steps=4)
    pos = torch.full((1, 6, 4096), 2.0)
    neg = torch.full((1, 6, 4096), -1.0)
    assert model2.can_batch_cfg_pair(pos, neg) is True

    orig_run_step = model2._run_step

    def _branch_writing_run_step(*, velocity_out: torch.Tensor, context: torch.Tensor, **kw: Any) -> None:
        orig_run_step(velocity_out=velocity_out, context=context, **kw)
        for bi in range(int(velocity_out.shape[0])):
            velocity_out[bi].fill_(float(context[bi].float().mean().item()))

    model2._run_step = _branch_writing_run_step  # type: ignore[method-assign]

    pipe2 = QuantFuncScail2Pipeline(
        transformer=model2,
        vae=_FakeVae(),
        scheduler=FlowMatchResMultistepScheduler(num_train_timesteps=1000, shift=5.0, sampler_mode="euler"),
    )
    ref_lat = torch.randn(1, 20, 1, 4, 4)
    lat_start = torch.zeros(1, 16, 2, 4, 4)
    res_b2 = pipe2(
        prompt_embeds=pos,
        negative_prompt_embeds=neg,
        reference_latent=ref_lat,
        latents=lat_start.clone(),
        width=32,
        height=32,
        length=5,
        num_inference_steps=3,
        guidance_scale=5.0,
        output_type="latent",
    )
    # 3 denoising steps -> 3 B=2 native steps (NOT 6 B=1 steps!) and 1 native session!
    assert len(handle2.begins) == 1
    assert len(handle2.steps) == 3
    assert all(s["dims"][0] == 2 for s in handle2.steps)
    # pos=+2.0, neg=-1.0, cfg=5.0 -> pred = -1 + 5*(2 - (-1)) = +14.0; Euler integrates from sigma=1.0 -> 0.0:
    # lat_final = 0 + (0 - 1) * (+14.0) = -14.0 (swapping pos/neg would give pred=-13.0 -> lat_final=+13.0!)
    assert float(res_b2.frames.mean().item()) == pytest.approx(-14.0, abs=1e-4)

    res_swapped = pipe2(
        prompt_embeds=neg,
        negative_prompt_embeds=pos,
        reference_latent=ref_lat,
        latents=lat_start.clone(),
        width=32,
        height=32,
        length=5,
        num_inference_steps=3,
        guidance_scale=5.0,
        output_type="latent",
    )
    assert float(res_swapped.frames.mean().item()) == pytest.approx(13.0, abs=1e-4)
    assert not torch.allclose(res_b2.frames, res_swapped.frames)

    # Negative: require_shared_across_b2 rejects differing B=2 condition slices
    x_b2 = torch.randn(2, 20, 2, 4, 4)
    ctx_b2 = torch.cat([pos, neg], dim=0)
    bad_ref_b2 = torch.stack([torch.zeros(20, 1, 4, 4), torch.ones(20, 1, 4, 4)], dim=0)
    with pytest.raises(ValueError, match="identical across CFG branches"):
        model2(x_b2, ctx_b2, timestep=torch.tensor([900.0, 900.0]), reference_latent=bad_ref_b2)

    # 2. 1-GPU serial B=2 with shared raw_t.shape[0]==1 (fp32 -> bf16 cast) MUST NOT rotate session per branch
    handle_s = _FakeScail2Handle(lib=_FakeVersionedLib((0, 0, 31)))
    preset = PresetMetadata.from_arch("scail2")
    cfg = json.loads(
        (REPO_ROOT / "quantfunc" / "presets" / "scail2" / "transformer" / "config.json").read_text(
            encoding="utf-8"
        )
    )
    model_s = QuantFuncScail2Transformer3DModel(
        handle=handle_s,
        lib=handle_s.lib,
        config=cfg,
        preset=preset,
        engine_config=EngineConfig(),
        torch_dtype=torch.bfloat16,
    )
    model_s._session_tracker = AutoSessionTracker(
        handle_s,
        default_steps=4,
        on_session_reset=model_s._clear_session_ctx_caches,
    )
    assert model_s.can_batch_cfg_pair(pos.bfloat16(), neg.bfloat16()) is False
    x_s = torch.randn(2, 20, 2, 4, 4, dtype=torch.bfloat16)
    ctx_s = torch.randn(2, 4, 4096, dtype=torch.bfloat16)
    shared_ref_fp32 = torch.randn(1, 20, 1, 4, 4, dtype=torch.float32)
    shared_clip_fp32 = torch.randn(1, 16, 1280, dtype=torch.float32)
    for sig in (0.9, 0.6, 0.3):
        model_s(
            x_s,
            ctx_s,
            timestep=sig,
            reference_latent=shared_ref_fp32,
            clip_fea=shared_clip_fp32,
        )
    # Single native session across all 3 steps × 2 serial branches = 6 steps (0 session rotations!)
    assert len(handle_s.begins) == 1
    assert handle_s.ends == 0
    assert len(handle_s.steps) == 6


def test_r1_clip_cache_zero_numpy_encoder_isolation_and_custom_pipeline_cls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R1 #3e: ClipVisionFeatureCache has zero NumPy dependency, isolates encoders by id(), forwards encoder to pipeline_cls."""
    import sys

    # 1. Zero-NumPy hashing for fp32 and bf16 tensors
    cache = ClipVisionFeatureCache()
    img_fp32 = torch.randn(1, 16, 16, 3, dtype=torch.float32)
    img_bf16 = img_fp32.to(dtype=torch.bfloat16)
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "numpy", None)
        mp.setattr(torch.Tensor, "numpy", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("no numpy")))
        k1 = cache.key_for(img_fp32)
        k2 = cache.key_for(img_bf16)
        assert len(k1) == 64 and len(k2) == 64 and k1 != k2
        feat = torch.ones(1, 4, 1280)
        cache.put(img_fp32, feat)
        got = cache.get(img_fp32)
        assert got is not None and torch.equal(got, feat)

    # 2. Dual-encoder cache key isolation on identical reference image
    model, _ = _make_model(lib=_FakeVersionedLib((0, 0, 31)))
    calls_a = 0
    calls_b = 0

    def _enc_a(_img: torch.Tensor) -> torch.Tensor:
        nonlocal calls_a
        calls_a += 1
        return torch.full((1, 4, 1280), 1.0)

    def _enc_b(_img: torch.Tensor) -> torch.Tensor:
        nonlocal calls_b
        calls_b += 1
        return torch.full((1, 4, 1280), 9.0)

    pipe = QuantFuncScail2Pipeline(
        transformer=model,
        clip_vision_encoder=_enc_a,
        clip_vision_cache=ClipVisionFeatureCache(),
    )
    ref_img = torch.rand(1, 32, 32, 3)
    fa1 = pipe._resolve_clip_fea(clip_fea=None, reference_image=ref_img, device=torch.device("cpu"), act_dtype=torch.float32)
    fa2 = pipe._resolve_clip_fea(clip_fea=None, reference_image=ref_img, device=torch.device("cpu"), act_dtype=torch.float32)
    assert calls_a == 1
    assert fa1 is not None and fa2 is not None and float(fa2.mean().item()) == pytest.approx(1.0)

    pipe.clip_vision_encoder = _enc_b
    fb1 = pipe._resolve_clip_fea(clip_fea=None, reference_image=ref_img, device=torch.device("cpu"), act_dtype=torch.float32)
    assert calls_b == 1
    assert fb1 is not None and float(fb1.mean().item()) == pytest.approx(9.0)

    # 2b. R2 #4: Unloading & recreating encoders returning constants 1..5 MUST never collide on recycled id() or retain refs
    import gc
    import weakref

    shared_cache = ClipVisionFeatureCache()
    pipe_rot = QuantFuncScail2Pipeline(transformer=model, clip_vision_cache=shared_cache)
    for idx in range(1, 6):
        val = float(idx)
        call_count = 0

        class _EphemeralEnc:
            def __init__(self, c: float) -> None:
                self.c = c

            def __call__(self, _img: torch.Tensor) -> torch.Tensor:
                nonlocal call_count
                call_count += 1
                return torch.full((1, 4, 1280), self.c)

        enc = _EphemeralEnc(val)
        wref = weakref.ref(enc)
        pipe_rot.clip_vision_encoder = enc
        f_first = pipe_rot._resolve_clip_fea(
            clip_fea=None, reference_image=ref_img, device=torch.device("cpu"), act_dtype=torch.float32
        )
        f_second = pipe_rot._resolve_clip_fea(
            clip_fea=None, reference_image=ref_img, device=torch.device("cpu"), act_dtype=torch.float32
        )
        assert call_count == 1
        assert f_first is not None and f_second is not None
        assert float(f_first.mean().item()) == pytest.approx(val)
        assert float(f_second.mean().item()) == pytest.approx(val)
        pipe_rot.clip_vision_encoder = None
        del enc
        gc.collect()
        assert wref() is None

    # 3. Custom pipeline_cls receives explicit clip_vision_encoder
    received: dict[str, Any] = {}

    class _CustomScailPipe:
        @classmethod
        def from_pretrained(cls, model_id: str, **kw: Any) -> Any:
            received["model_id"] = model_id
            received.update(kw)
            return SimpleNamespace(transformer=kw["transformer"], scheduler=None)

    load_scail2_pipeline(
        "dummy/repo",
        transformer=model,
        clip_vision_encoder=_enc_b,
        pipeline_cls=_CustomScailPipe,
        attach_hooks=False,
        scheduler=None,
    )
    assert received["clip_vision_encoder"] is _enc_b


def test_r1_inference_mode_inplace_mutation_1block_patch_size_single_parse_and_symmetric_lora(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R1 #3f/3g/3h/3i: inference_mode in-place update freshness, 1-block & [1,1,4] reject, single parse, symmetric LoRA."""
    from conftest import FakeQFLib
    from quantfunc.models import base as base_mod

    # 1. Inference tensor mutated in-place inside torch.inference_mode() MUST NOT reuse stale converted copy
    handle = _FakeScail2Handle(lib=_FakeVersionedLib((0, 0, 31)))
    preset = PresetMetadata.from_arch("scail2")
    cfg = json.loads(
        (REPO_ROOT / "quantfunc" / "presets" / "scail2" / "transformer" / "config.json").read_text(
            encoding="utf-8"
        )
    )
    model = QuantFuncScail2Transformer3DModel(
        handle=handle,
        lib=handle.lib,
        config=cfg,
        preset=preset,
        engine_config=EngineConfig(),
        torch_dtype=torch.bfloat16,
    )
    model._session_tracker = AutoSessionTracker(
        handle,
        default_steps=4,
        on_session_reset=model._clear_session_ctx_caches,
    )
    with torch.inference_mode():
        x = torch.randn(1, 20, 2, 4, 4, dtype=torch.bfloat16)
        ctx = torch.randn(1, 4, 4096, dtype=torch.bfloat16)
        # fp32 inference tensor -> requires bf16 conversion copy; _version is untracked (is_inference() == True)
        inf_ref = torch.full((1, 20, 1, 4, 4), 1.0, dtype=torch.float32)
        assert inf_ref.is_inference() is True
        model(x, ctx, timestep=0.9, reference_latent=inf_ref)
        assert float(model._scail2_cond_keepalive["ref_latent"].float().mean().item()) == pytest.approx(1.0)
        inf_ref.fill_(7.0)
        model(x, ctx, timestep=0.5, reference_latent=inf_ref)
        assert float(model._scail2_cond_keepalive["ref_latent"].float().mean().item()) == pytest.approx(7.0)

        # 1b. R2 P2-5: Inside inference_mode(), single serial B=2 forward reuses B=1 converted cond across both branches
        #     (1 conversion, 1 native session) while next forward still re-converts on in-place mutation!
        handle.begins.clear()
        handle.steps.clear()
        handle.ends = 0
        model.end_session_if_open()
        handle.ends = 0
        x_b2_inf = torch.randn(2, 20, 2, 4, 4, dtype=torch.bfloat16)
        ctx_b2_inf = torch.randn(2, 4, 4096, dtype=torch.bfloat16)
        shared_inf_ref = torch.full((1, 20, 1, 4, 4), 2.0, dtype=torch.float32)
        assert shared_inf_ref.is_inference() is True
        model(x_b2_inf, ctx_b2_inf, timestep=0.8, reference_latent=shared_inf_ref)
        assert len(handle.begins) == 1
        assert handle.ends == 0
        assert len(handle.steps) == 2
        assert float(model._scail2_cond_keepalive["ref_latent"].float().mean().item()) == pytest.approx(2.0)

        shared_inf_ref.fill_(9.0)
        model(x_b2_inf, ctx_b2_inf, timestep=0.4, reference_latent=shared_inf_ref)
        assert float(model._scail2_cond_keepalive["ref_latent"].float().mean().item()) == pytest.approx(9.0)

    # 2. Truncated 1-layer checkpoint (full_blocks=False) MUST be rejected fail-closed
    p_1blk = _write_safetensors_header(
        tmp_path / "scail2_1block.safetensors",
        _scail2_minimal_tensors(full_blocks=False),
    )
    with pytest.raises(ValueError, match="block indices"):
        validate_scail2_checkpoint(str(p_1blk))

    # 3. Wrong per-axis patch_size [1, 1, 4] (same product 4 as [1, 2, 2]) MUST be rejected fail-closed
    bad_ps = _scail2_minimal_tensors(full_blocks=True)
    bad_ps["patch_embedding.weight"] = ("F32", [5120, 20, 1, 1, 4])
    bad_ps["patch_embedding_pose.weight"] = ("F32", [5120, 20, 1, 1, 4])
    bad_ps["patch_embedding_mask.weight"] = ("F32", [5120, 28, 1, 1, 4])
    p_bad_ps = _write_safetensors_header(tmp_path / "scail2_bad_patch.safetensors", bad_ps)
    with pytest.raises(ValueError, match="unsupported geometry"):
        validate_scail2_checkpoint(str(p_bad_ps))

    # 4. Single from_pretrained() parses header & preset ONCE (not duplicated between _build_extra_create_config & __init__)
    ok_path = _write_safetensors_header(
        tmp_path / "scail2_single_parse.safetensors",
        _scail2_minimal_tensors(full_blocks=True),
    )
    orig_sniff = scail2_model_mod.sniff_safetensors_header
    orig_preset = scail2_model_mod.load_scail2_preset_doc
    sniff_calls = 0
    preset_calls = 0

    def _spy_sniff(*a: Any, **kw: Any) -> Any:
        nonlocal sniff_calls
        sniff_calls += 1
        return orig_sniff(*a, **kw)

    def _spy_preset(*a: Any, **kw: Any) -> Any:
        nonlocal preset_calls
        preset_calls += 1
        return orig_preset(*a, **kw)

    fake_lib = FakeQFLib(engine_version=(0, 0, 31))
    with monkeypatch.context() as mp:
        mp.setattr(scail2_model_mod, "sniff_safetensors_header", _spy_sniff)
        mp.setattr(scail2_model_mod, "load_scail2_preset_doc", _spy_preset)
        m_fp = QuantFuncScail2Transformer3DModel.from_pretrained(str(ok_path), lib=fake_lib)
        try:
            assert sniff_calls == 1
            assert preset_calls == 1
        finally:
            m_fp.close()

    # 5. Symmetric bidirectional preflight_lora mismatch interception across all 14 families (incl. scail2)
    from quantfunc.core.lora import preflight_lora_compatibility

    assert "scail2" in base_mod._LORA_FAMILY_ALIASES
    assert len(base_mod._LORA_FAMILY_ALIASES) == 14
    scail2_lora = tmp_path / "my_scail2_style_lora.safetensors"
    wan22_lora = tmp_path / "my_wan2.2_style_lora.safetensors"
    flux2_lora = tmp_path / "my_flux2_style_lora.safetensors"
    _write_safetensors_header(
        scail2_lora,
        {"lora_unet_blocks_0.lora_down.weight": ("F16", [16, 16])},
        metadata={"ss_base_model_version": "scail2"},
    )
    _write_safetensors_header(
        wan22_lora,
        {"lora_unet_blocks_0.lora_down.weight": ("F16", [16, 16])},
        metadata={"ss_base_model_version": "wan2.2"},
    )
    _write_safetensors_header(
        flux2_lora,
        {"lora_unet_blocks_0.lora_down.weight": ("F16", [16, 16])},
        metadata={"ss_base_model_version": "flux2"},
    )

    wan_policy = base_mod._build_lora_compatibility_policy("wan", "wan22_a14b.safetensors")
    flux2_policy = base_mod._build_lora_compatibility_policy("flux2", "flux2_dev.safetensors")
    scail2_policy = base_mod._build_lora_compatibility_policy("scail2", "scail2_14b.safetensors")

    assert wan_policy is not None and flux2_policy is not None and scail2_policy is not None
    # scail2 LoRA flagged on Wan 2.2 and FLUX.2
    w_wan = preflight_lora_compatibility(str(scail2_lora), policy=wan_policy)
    w_flux = preflight_lora_compatibility(str(scail2_lora), policy=flux2_policy)
    assert any("mismatch" in m.lower() and "scail2" in m.lower() for m in w_wan)
    assert any("mismatch" in m.lower() and "scail2" in m.lower() for m in w_flux)
    # Wan 2.2 and FLUX.2 LoRAs flagged on SCAIL-2; SCAIL-2 LoRA accepted cleanly on SCAIL-2
    w_s_wan = preflight_lora_compatibility(str(wan22_lora), policy=scail2_policy)
    w_s_flux = preflight_lora_compatibility(str(flux2_lora), policy=scail2_policy)
    w_s_ok = preflight_lora_compatibility(str(scail2_lora), policy=scail2_policy)
    assert any("mismatch" in m.lower() for m in w_s_wan)
    assert any("mismatch" in m.lower() for m in w_s_flux)
    assert w_s_ok == []
    # Live model.preflight_lora() on QuantFuncScail2Transformer3DModel also matches symmetrically
    assert model.preflight_lora(str(scail2_lora)) == []
    assert any("mismatch" in m.lower() for m in model.preflight_lora(str(wan22_lora)))


def test_r3b_clip_cache_identity_keying_idempotent_res_and_500step_cfg_t_model() -> None:
    """R3b #2/#3/#4: Identity-keyed ClipVisionFeatureCache, idempotent RES sampler_mode, 500-step CFG t_model."""
    import gc
    from dataclasses import dataclass
    from quantfunc.pipelines._common import finalize_pipeline_load
    from quantfunc.pipelines.scail2 import ClipVisionFeatureCache
    from quantfunc.sampling.res_multistep import (
        FlowMatchResMultistepScheduler,
        use_res_multistep_scheduler,
    )

    # 1. ClipVisionFeatureCache: two equal frozen-dataclass encoders alive simultaneously MUST get distinct tokens;
    #    non-weakrefable encoders get fresh monotonic tokens; GC'd encoder id reuse never collides.
    @dataclass(frozen=True)
    class _FrozenEnc:
        tag: str

    cache = ClipVisionFeatureCache()
    e1 = _FrozenEnc("same")
    e2 = _FrozenEnc("same")
    assert e1 == e2 and hash(e1) == hash(e2) and e1 is not e2
    tok1 = cache.namespace_for(e1)
    tok2 = cache.namespace_for(e2)
    assert tok1 != tok2
    assert cache.namespace_for(e1) == tok1
    assert cache.namespace_for(e2) == tok2

    # Non-weakrefable objects (dict / int / __slots__ without __weakref__) get fresh monotonic tokens
    class _NoWeakRef:
        __slots__ = ("v",)

        def __init__(self, v: int) -> None:
            self.v = v

    nw = _NoWeakRef(1)
    t_nw1 = cache.namespace_for(nw)
    t_nw2 = cache.namespace_for(nw)
    t_dict1 = cache.namespace_for({"k": 1})
    t_dict2 = cache.namespace_for({"k": 1})
    assert t_nw1 < t_nw2 < t_dict1 < t_dict2

    # Weakref cleanup removes dead entry upon GC
    e_tmp = _FrozenEnc("ephemeral")
    tok_tmp = cache.namespace_for(e_tmp)
    assert id(e_tmp) in cache._encoder_tokens
    del e_tmp
    gc.collect()
    e_new = _FrozenEnc("ephemeral")
    assert cache.namespace_for(e_new) > tok_tmp

    # 2. Direct QuantFuncScail2Pipeline default RES + use_res_multistep_scheduler switching Euler & reentrant idempotency
    model_def, _ = _make_model(lib=_FakeVersionedLib((0, 0, 31)), default_steps=4)
    pipe_def = QuantFuncScail2Pipeline(transformer=model_def, vae=_FakeVae())
    assert isinstance(pipe_def.scheduler, FlowMatchResMultistepScheduler)
    assert pipe_def.scheduler.sampler_mode == "res_multistep"

    # Existing FlowMatchResMultistepScheduler(sampler_mode="euler") is preserved under force=False and switches under force=True
    euler_sched = FlowMatchResMultistepScheduler(num_train_timesteps=1000, shift=5.0, sampler_mode="euler")
    pipe_sw = QuantFuncScail2Pipeline(transformer=model_def, vae=_FakeVae(), scheduler=euler_sched)
    assert use_res_multistep_scheduler(pipe_sw) is euler_sched
    assert euler_sched.sampler_mode == "euler"
    out_sched = use_res_multistep_scheduler(pipe_sw, force=True)
    assert out_sched is euler_sched
    assert euler_sched.sampler_mode == "res_multistep"

    # Mid-sampling re-entry into use_res_multistep_scheduler & finalize_pipeline_load MUST NOT clear multistep history!
    euler_sched.set_timesteps(4)
    sentinel_hist = torch.ones((1, 16, 2, 4, 4))
    euler_sched._old_denoised = sentinel_hist
    euler_sched._prev_sigma = 0.75
    assert use_res_multistep_scheduler(pipe_sw) is euler_sched
    assert euler_sched._old_denoised is sentinel_hist
    assert euler_sched._prev_sigma == pytest.approx(0.75)

    finalize_pipeline_load(pipe_sw, attach_hooks=False, scheduler="res_multistep")
    assert euler_sched._old_denoised is sentinel_hist
    assert euler_sched._prev_sigma == pytest.approx(0.75)

    # 3. 500-step scheduler with CFG enabled: verify t_model normalization (sigma starts at 1.0, not 0.5)
    #    across all 3 CFG branches: (a) 2-GPU B=2 cfg_parallel, (b) serial positive, (c) serial negative.
    pos = torch.full((1, 6, 4096), 1.0)
    neg = torch.full((1, 6, 4096), -0.5)
    init_lat = torch.randn(1, 16, 2, 4, 4)

    # (a) 2-GPU B=2 cfg_parallel
    par2 = ParallelConfig(devices=(0, 1), strategy="cfg_parallel")
    m_b2, h_b2 = _make_model(parallel=par2, lib=_FakeVersionedLib((0, 0, 31)), default_steps=4)
    p_b2 = QuantFuncScail2Pipeline(
        transformer=m_b2,
        vae=_FakeVae(),
        scheduler=FlowMatchResMultistepScheduler(num_train_timesteps=500, shift=5.0, sampler_mode="euler"),
    )
    p_b2(
        prompt_embeds=pos,
        negative_prompt_embeds=neg,
        width=32,
        height=32,
        length=5,
        num_inference_steps=4,
        guidance_scale=5.0,
        latents=init_lat.clone(),
        output_type="latent",
    )
    assert len(h_b2.steps) == 4
    assert all(s["dims"][0] == 2 for s in h_b2.steps)
    assert h_b2.steps[0]["sigma"] == pytest.approx(1.0, abs=1e-5)

    # (b) & (c) Single-GPU serial CFG (positive & negative calls both receive normalized 1000-scale t_model)
    m_ser, h_ser = _make_model(lib=_FakeVersionedLib((0, 0, 31)), default_steps=4)
    p_ser = QuantFuncScail2Pipeline(
        transformer=m_ser,
        vae=_FakeVae(),
        scheduler=FlowMatchResMultistepScheduler(num_train_timesteps=500, shift=5.0, sampler_mode="euler"),
    )
    p_ser(
        prompt_embeds=pos,
        negative_prompt_embeds=neg,
        width=32,
        height=32,
        length=5,
        num_inference_steps=4,
        guidance_scale=5.0,
        latents=init_lat.clone(),
        output_type="latent",
    )
    assert len(h_ser.steps) == 8
    assert all(s["dims"][0] == 1 for s in h_ser.steps)
    # Step 0 positive AND step 0 negative both see sigma == 1.0 (NOT 0.5!)
    assert h_ser.steps[0]["sigma"] == pytest.approx(1.0, abs=1e-5)
    assert h_ser.steps[1]["sigma"] == pytest.approx(1.0, abs=1e-5)
    for pair_idx in range(4):
        assert h_ser.steps[2 * pair_idx]["sigma"] == pytest.approx(
            h_ser.steps[2 * pair_idx + 1]["sigma"], abs=1e-6
        )

    # 4. SCAIL-2 latents shape validation: reject wrong T_lat, wrong H_lat, and non-5D latents fail-closed!
    for bad_lat in (
        torch.randn(1, 16, 1, 4, 4),   # wrong T_lat (expected 2 for length=5)
        torch.randn(1, 16, 2, 8, 4),   # wrong H_lat (expected 4 for height=32)
        torch.randn(1, 16, 4, 4),      # 4D instead of 5D
    ):
        with pytest.raises(ValueError, match="5D shape"):
            p_ser(
                prompt_embeds=pos,
                width=32,
                height=32,
                length=5,
                num_inference_steps=2,
                guidance_scale=1.0,
                latents=bad_lat,
                output_type="latent",
            )


def test_scail2_rejects_empty_and_zero_only_sigmas_without_advancing_offset() -> None:
    """Empty, [0.0], and [0.0, 0.0] sigma schedules must raise ValueError and execute zero steps."""
    model, handle = _make_model(lib=_FakeVersionedLib((0, 0, 31)), default_steps=4)
    pipe = QuantFuncScail2Pipeline(transformer=model, vae=_FakeVae())
    pos = torch.full((1, 6, 4096), 1.0)
    for bad_sigmas in ([], [0.0], [0.0, 0.0]):
        with pytest.raises(ValueError, match="active denoising step"):
            pipe(
                prompt_embeds=pos,
                width=32,
                height=32,
                length=5,
                video_frame_offset=12,
                sigmas=bad_sigmas,
                guidance_scale=1.0,
                output_type="latent",
            )
    assert len(handle.steps) == 0


def test_scail2_example_cli_compile_ast_and_entrypoint_symbols(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """examples/scail2_animate.py compiles, parses, and runs main() end-to-end across offload/output modes."""
    import ast
    import importlib.util
    import py_compile

    import av

    from quantfunc.core import _pipe_hooks as hooks_mod
    from quantfunc.models import vae as vae_mod
    from quantfunc.pipelines import _common as common_mod

    example_path = Path(__file__).resolve().parent.parent / "examples" / "scail2_animate.py"
    assert example_path.is_file()
    py_compile.compile(str(example_path), doraise=True)
    src = example_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(example_path))
    fn_names = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    assert {"parse_args", "main"}.issubset(fn_names)
    assert "qf_" not in src

    spec = importlib.util.spec_from_file_location("_scail2_example_mod", example_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ns = mod.parse_args(["--dit-path", "scail2.safetensors", "--steps", "8", "--replacement-mode"])
    assert ns.dit_path == "scail2.safetensors"
    assert ns.steps == 8
    assert ns.replacement_mode is True
    assert ns.offload is None
    assert ns.output is None

    assert not hasattr(QuantFuncScail2Pipeline, "enable_model_cpu_offload")
    assert not hasattr(QuantFuncScail2Pipeline, "enable_sequential_cpu_offload")

    for bad_mode in ("model", "auto", "resident", "block_offload"):
        with pytest.raises(SystemExit):
            mod.parse_args(["--dit-path", "scail2.safetensors", "--offload", bad_mode])

    offload_calls: list[tuple[str, bool]] = []
    events: list[str] = []
    orig_enable_offload = common_mod.enable_offload
    orig_unload_vram = QuantFuncScail2Transformer3DModel.unload_vram

    def _spy_enable_offload(pipe: Any, mode: str = "model") -> Any:
        out_pipe = orig_enable_offload(pipe, mode=mode)
        st = hooks_mod._get_hook_state(out_pipe)
        offload_calls.append((mode, bool(st.low_vram) if st is not None else False))
        return out_pipe

    def _spy_unload_vram(self: Any, *args: Any, **kwargs: Any) -> Any:
        events.append("unload_vram")
        return orig_unload_vram(self, *args, **kwargs)

    class _SpyVae(_FakeVae):
        def decode(self, z_bcthw: torch.Tensor) -> SimpleNamespace:
            events.append("vae_decode")
            return super().decode(z_bcthw)

    monkeypatch.setattr(common_mod, "enable_offload", _spy_enable_offload)
    monkeypatch.setattr(QuantFuncScail2Transformer3DModel, "unload_vram", _spy_unload_vram)
    monkeypatch.setattr(
        QuantFuncScail2Transformer3DModel,
        "from_pretrained",
        classmethod(lambda cls, *_a, **_kw: _make_model(lib=_FakeVersionedLib((0, 0, 31)), default_steps=4)[0]),
    )
    monkeypatch.setattr(vae_mod, "load_vae", lambda *_a, **_kw: _SpyVae())

    # 1. Default --offload (omitted), no VAE, default --output -> writes scail2_output.pt (not .mp4)
    d1 = tmp_path / "case_default_latent"
    d1.mkdir()
    monkeypatch.chdir(d1)
    mod.main(["--dit-path", "scail2.safetensors", "--width", "32", "--height", "32", "--length", "5", "--steps", "2"])
    out1 = capsys.readouterr().out
    assert "falling back" in out1 and "latent" in out1
    assert offload_calls == [] and events == []
    assert (d1 / "scail2_output.pt").is_file()
    assert not (d1 / "scail2_output.mp4").exists()
    saved_lat = torch.load(d1 / "scail2_output.pt", map_location="cpu", weights_only=True)
    assert tuple(saved_lat.shape) == (1, 16, 2, 4, 4)

    # 2. --offload none + --output-type np without VAE -> falls back to latent .pt with log
    d2 = tmp_path / "case_none_np_no_vae"
    d2.mkdir()
    monkeypatch.chdir(d2)
    mod.main(
        [
            "--dit-path", "scail2.safetensors",
            "--offload", "none",
            "--output-type", "np",
            "--width", "32", "--height", "32", "--length", "5", "--steps", "2",
        ]
    )
    out2 = capsys.readouterr().out
    assert "'np'" in out2 and "latent" in out2
    assert offload_calls == [] and events == []
    assert (d2 / "scail2_output.pt").is_file()
    assert not (d2 / "scail2_output.mp4").exists()

    # 3. --offload none + VAE + --output-type pt -> 0 unload_vram before decode, writes real MP4 (5 frames)
    d3 = tmp_path / "case_none_pt"
    d3.mkdir()
    monkeypatch.chdir(d3)
    mod.main(
        [
            "--dit-path", "scail2.safetensors",
            "--vae-path", "vae.safetensors",
            "--offload", "none",
            "--output-type", "pt",
            "--width", "32", "--height", "32", "--length", "5", "--steps", "2",
        ]
    )
    assert offload_calls == []
    assert events == ["vae_decode"]
    mp4_none_pt = d3 / "scail2_output.mp4"
    assert mp4_none_pt.is_file() and mp4_none_pt.stat().st_size > 0
    with av.open(str(mp4_none_pt)) as ctr:
        dec_none_pt = [f for f in ctr.decode(video=0)]
    assert len(dec_none_pt) == 5

    # 4. --offload low_vram + VAE + --output-type pt -> unload_vram strictly before vae_decode, real MP4 (5 frames)
    offload_calls.clear()
    events.clear()
    d4 = tmp_path / "case_low_vram_pt"
    d4.mkdir()
    monkeypatch.chdir(d4)
    mod.main(
        [
            "--dit-path", "scail2.safetensors",
            "--vae-path", "vae.safetensors",
            "--offload", "low_vram",
            "--output-type", "pt",
            "--width", "32", "--height", "32", "--length", "5", "--steps", "2",
        ]
    )
    assert offload_calls == [("low_vram", True)]
    assert "unload_vram" in events and "vae_decode" in events
    assert events.index("unload_vram") < events.index("vae_decode")
    mp4_pt = d4 / "scail2_output.mp4"
    assert mp4_pt.is_file() and mp4_pt.stat().st_size > 0
    with av.open(str(mp4_pt)) as ctr:
        dec_pt = [f for f in ctr.decode(video=0)]
    assert len(dec_pt) == 5

    # 5. --offload low_vram + VAE + --output-type np -> unload_vram strictly before vae_decode, real MP4 (5 frames)
    offload_calls.clear()
    events.clear()
    d5 = tmp_path / "case_low_vram_np"
    d5.mkdir()
    monkeypatch.chdir(d5)
    mp4_np = d5 / "out_np.mp4"
    mod.main(
        [
            "--dit-path", "scail2.safetensors",
            "--vae-path", "vae.safetensors",
            "--offload", "low_vram",
            "--output-type", "np",
            "--output", str(mp4_np),
            "--width", "32", "--height", "32", "--length", "5", "--steps", "2",
        ]
    )
    assert offload_calls == [("low_vram", True)]
    assert "unload_vram" in events and "vae_decode" in events
    assert events.index("unload_vram") < events.index("vae_decode")
    assert mp4_np.is_file() and mp4_np.stat().st_size > 0
    with av.open(str(mp4_np)) as ctr:
        dec_np = [f for f in ctr.decode(video=0)]
    assert len(dec_np) == 5


def test_scail2_small_custom_sigmas_no_1000x_amplification() -> None:
    """CR R1 #6a: Custom sigmas <= 0.001 (t_model <= 1.0) must NOT be misread as normalized (no 1000x jump)."""
    from quantfunc.accelerate import attach_session_hooks
    from quantfunc.sampling.res_multistep import FlowMatchResMultistepScheduler

    prompt = torch.full((1, 6, 4096), 0.5)
    init_lat = torch.randn(1, 16, 2, 4, 4)
    tiny_sigmas = [0.001, 0.0005, 0.0]

    for attach_hooks in (False, True):
        for n_train in (1000, 500):
            model, handle = _make_model(lib=_FakeVersionedLib((0, 0, 31)), default_steps=2)
            sched = FlowMatchResMultistepScheduler(
                num_train_timesteps=n_train, shift=5.0, sampler_mode="euler"
            )
            pipe = QuantFuncScail2Pipeline(transformer=model, vae=_FakeVae(), scheduler=sched)
            if attach_hooks:
                attach_session_hooks(pipe)
            pipe(
                prompt_embeds=prompt,
                width=32,
                height=32,
                length=5,
                guidance_scale=1.0,
                sigmas=tiny_sigmas,
                latents=init_lat.clone(),
                output_type="latent",
            )
            assert len(handle.steps) == 2
            assert handle.steps[0]["sigma"] == pytest.approx(0.001, abs=1e-7)
            assert handle.steps[1]["sigma"] == pytest.approx(0.0005, abs=1e-7)

    # Direct transformer explicit timestep_is_normalized=True / False & non-bool validation
    model_dir, handle_dir = _make_model(lib=_FakeVersionedLib((0, 0, 31)), default_steps=4)
    x = torch.randn(1, 16, 2, 4, 4)
    model_dir(x, prompt, timestep=1.0, timestep_is_normalized=False)
    model_dir(x, prompt, timestep=0.5, timestep_is_normalized=False)
    model_dir(x, prompt, timestep=0.25, timestep_is_normalized=True)
    assert handle_dir.steps[0]["sigma"] == pytest.approx(0.001, abs=1e-7)
    assert handle_dir.steps[1]["sigma"] == pytest.approx(0.0005, abs=1e-7)
    assert handle_dir.steps[2]["sigma"] == pytest.approx(0.25, abs=1e-7)
    with pytest.raises(ValueError, match="timestep_is_normalized"):
        model_dir(x, prompt, timestep=0.5, timestep_is_normalized="no")  # type: ignore[arg-type]


def test_ut19_scail2_sol_config_5_states_and_cfg_swap(monkeypatch: pytest.MonkeyPatch) -> None:
    """UT-19: Verify all 5 sol_config states on native session sparse payload and effective CFG swap."""
    from quantfunc.sampling.res_multistep import FlowMatchResMultistepScheduler

    prompt_pos = torch.full((1, 4, 4096), 0.75, dtype=torch.float32)
    prompt_neg = torch.full((1, 4, 4096), -0.25, dtype=torch.float32)
    init_lat = torch.zeros((1, 16, 2, 4, 4), dtype=torch.float32)

    def _run_and_capture_opts(pipe: QuantFuncScail2Pipeline) -> dict[str, Any]:
        pipe(
            prompt_embeds=prompt_pos,
            width=32,
            height=32,
            length=5,
            num_inference_steps=8,
            guidance_scale=1.0,
            latents=init_lat.clone(),
            output_type="latent",
        )
        return pipe.transformer._handle.begins[-1]["options"] or {}

    @classmethod  # type: ignore[misc]
    def _fake_fp(cls: Any, _path: Any, **kw: Any) -> QuantFuncScail2Transformer3DModel:
        m, _h = _make_model(lib=_FakeVersionedLib((0, 0, 31)), default_steps=8)
        m.set_sol(kw.get("sol_config"))
        return m

    monkeypatch.setattr(QuantFuncScail2Transformer3DModel, "from_pretrained", _fake_fp)

    # (a) Newly created loader with default sol_config=None -> dense (no 'sparse' key)
    pipe_default = load_scail2_pipeline("dummy", vae=_FakeVae(), attach_hooks=False)
    opts_default = _run_and_capture_opts(pipe_default)
    assert "sparse" not in opts_default

    # (b) Pre-injected 'fast' model with sol_config=None -> preserves 'fast' (last_steps_dense == 0)
    model_fast, _ = _make_model(lib=_FakeVersionedLib((0, 0, 31)), default_steps=8)
    model_fast.set_sol("fast")
    pipe_fast_keep = load_scail2_pipeline("dummy", transformer=model_fast, vae=_FakeVae(), sol_config=None, attach_hooks=False)
    opts_fast = _run_and_capture_opts(pipe_fast_keep)
    assert "sparse" in opts_fast
    assert opts_fast["sparse"]["profile"] == "fast"
    assert opts_fast["sparse"]["last_steps_dense"] == 0

    # (c) Explicit sol_config='balanced' -> first_steps_dense=1, last_steps_dense=1
    model_bal, _ = _make_model(lib=_FakeVersionedLib((0, 0, 31)), default_steps=8)
    pipe_bal = load_scail2_pipeline("dummy", transformer=model_bal, vae=_FakeVae(), sol_config="balanced", attach_hooks=False)
    opts_bal = _run_and_capture_opts(pipe_bal)
    assert "sparse" in opts_bal
    assert opts_bal["sparse"]["profile"] == "balanced"
    assert opts_bal["sparse"]["first_steps_dense"] == 1
    assert opts_bal["sparse"]["last_steps_dense"] == 1

    # (d) Explicit sol_config='off' overrides pre-injected 'fast' -> no 'sparse' key
    pipe_off = load_scail2_pipeline("dummy", transformer=model_fast, vae=_FakeVae(), sol_config="off", attach_hooks=False)
    opts_off = _run_and_capture_opts(pipe_off)
    assert "sparse" not in opts_off

    # (e) Invalid sol_config values fail closed (ValueError for unknown profile, TypeError for non-str/SolConfig)
    with pytest.raises(ValueError, match="sol_config|Sol|profile"):
        load_scail2_pipeline("dummy", transformer=model_bal, sol_config="unknown_profile", attach_hooks=False)
    with pytest.raises(TypeError, match="sol_config"):
        load_scail2_pipeline("dummy", transformer=model_bal, sol_config=123, attach_hooks=False)  # type: ignore[arg-type]

    # (f) Effective CFG with guidance_scale=5.0 + negative_prompt_embeds + pos/neg swap
    class _CtxEchoXfm:
        in_channels = 20
        out_channels = 16
        dtype = torch.float32
        device = torch.device("cpu")

        def _spatial_scale(self) -> int:
            return 8

        def _temporal_scale(self) -> int:
            return 4

        def cache_context(self, _name: str) -> Any:
            import contextlib

            return contextlib.nullcontext()

        def reset_request_state(self) -> None:
            pass

        def end_session_if_open(self) -> None:
            pass

        def __call__(self, latents: torch.Tensor, ctx: torch.Tensor, **_kw: Any) -> Any:
            return SimpleNamespace(sample=torch.full_like(latents, float(ctx.mean().item())))

    sched_a = FlowMatchResMultistepScheduler(num_train_timesteps=1000, shift=5.0, sampler_mode="euler")
    sched_b = FlowMatchResMultistepScheduler(num_train_timesteps=1000, shift=5.0, sampler_mode="euler")
    pipe_cfg_a = QuantFuncScail2Pipeline(transformer=_CtxEchoXfm(), scheduler=sched_a)  # type: ignore[arg-type]
    pipe_cfg_b = QuantFuncScail2Pipeline(transformer=_CtxEchoXfm(), scheduler=sched_b)  # type: ignore[arg-type]
    out_ab = pipe_cfg_a(
        prompt_embeds=prompt_pos,
        negative_prompt_embeds=prompt_neg,
        width=32,
        height=32,
        length=5,
        num_inference_steps=2,
        guidance_scale=5.0,
        latents=init_lat.clone(),
        output_type="latent",
    ).frames
    out_ba = pipe_cfg_b(
        prompt_embeds=prompt_neg,
        negative_prompt_embeds=prompt_pos,
        width=32,
        height=32,
        length=5,
        num_inference_steps=2,
        guidance_scale=5.0,
        latents=init_lat.clone(),
        output_type="latent",
    ).frames
    # Over full sigma span [1.0 -> 0.0], Euler integrates -(pred) from init_lat=0:
    # ab: pred = -0.25 + 5.0 * (0.75 - (-0.25)) = 4.75 -> final latent = -4.75
    # ba: pred = 0.75 + 5.0 * (-0.25 - 0.75) = -4.25 -> final latent = +4.25
    assert float(out_ab.mean().item()) == pytest.approx(-4.75, abs=1e-4)
    assert float(out_ba.mean().item()) == pytest.approx(4.25, abs=1e-4)
    assert not torch.allclose(out_ab, out_ba, atol=1.0)

