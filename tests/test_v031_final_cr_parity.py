"""Comprehensive P0 + P1 Final Pre-Release CR & SDK<->ComfyUI Parity unit tests (v0.1.13).

Covers positive, negative, boundary, and mutation arms for every confirmed fix:
- P0-1: VSR (SeedVR2/RelayVSR/FlashVSR) multi-tile/chunk session hoisting + (step_index, total_steps)
- P0-2: Kandinsky ImageSR 2.0 Phase-2 multi-tile session hoisting
- P0-3: allow_empty_ref_step=True emission for refs / RefOnly LoRA on engine >= 0.0.30
- P0-4: FastClipEncoder Run-2 bounded CPU embedding cache + stat4 header inspect cache
- P1-1: Kandinsky release_all Run-2 transparent handle reload + VAE/LU target device (devices=[1])
- P1-2: SCAIL-2 hooks-disabled LCM stochastic guard + total_steps + duplicate FP32 leading sigmas
- P1-3: memory.py unload_vram(release_all=...) + 5 global CPU caches + H3 upscaler cleaner/device
- P1-4: config.py + wire_transport.py explicit auth source & fallback_endpoints=() preservation
- P1-5: _pipe_hooks.py & _pipe_serving.py shared sentinel cache rollback (no step_cache_diff_beta leak)
- P1-6: 14 DiT loaders parity, from_pretrained(step_cache_diff_beta), load_optional_vae native-first,
        wire_transport free_wm notice across VAE/AudioVAE/Upscaler/FastClip, QF_DTYPE_FP4_E2M1_PACKED=7,
        presets/pssr/preset.json alignment, docs parity, and kandinsky_vsr_video_upscale.py --input/--no-audio.
"""

from __future__ import annotations

import copy
import ctypes
import dataclasses
import importlib.util
import inspect
import json
import logging
import os
import struct
import textwrap
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from conftest import FakeQFLib

REPO_ROOT = Path(__file__).resolve().parent.parent


def _write_mini_safetensors(
    path: Path,
    tensors: dict[str, tuple[str, list[int]]] | None = None,
    *,
    metadata: dict[str, str] | None = None,
) -> Path:
    specs = tensors or {"weight": ("F32", [2, 2])}
    hdr: dict[str, Any] = {}
    if metadata:
        hdr["__metadata__"] = dict(metadata)
    dtype_sizes = {"F32": 4, "F16": 2, "BF16": 2, "I8": 1, "U8": 1}
    offset = 0
    for name, (dt, shape) in specs.items():
        n_elem = 1
        for d in shape:
            n_elem *= int(d)
        nbytes = n_elem * dtype_sizes.get(dt, 4)
        hdr[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    hdr_bytes = json.dumps(hdr).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + (b"\x00" * offset))
    return path


def _make_fake_vsr_handles() -> tuple[Any, Any, list[dict[str, Any]]]:
    """Create recording xfm_ctx and vae_ctx pair matching execute_native_vsr_step."""
    events: list[dict[str, Any]] = []

    class _FakeXfm:
        device_id = 0
        current_session: Any = None
        _lib: Any = None

        def session_begin(self, *args: Any, **kwargs: Any) -> Any:
            events.append({"op": "session_begin", "args": args, "kwargs": dict(kwargs)})
            sess = SimpleNamespace(args=args, kwargs=dict(kwargs))
            self.current_session = sess
            return sess

        def step(self, params: Any, **kwargs: Any) -> None:
            events.append(
                {
                    "op": "step",
                    "step_index": int(params.step_index),
                    "total_steps": int(params.total_steps),
                    "kwargs": dict(kwargs),
                }
            )

        def step_vsr(self, sp: Any, **kwargs: Any) -> None:
            events.append(
                {
                    "op": "step",
                    "step_index": int(sp.base.step_index),
                    "total_steps": int(sp.base.total_steps),
                    "tile_index": int(sp.tile_index),
                    "kwargs": dict(kwargs),
                }
            )

        def session_end(self) -> None:
            events.append({"op": "session_end"})
            self.current_session = None

        def end_session_if_open(self) -> None:
            if self.current_session is not None:
                self.session_end()

        def unload_vram(self, _req: int) -> int:
            return 0

    class _FakeVae:
        device_id = 0
        vae = ctypes.c_void_p(77)

        def new_decode_params(self) -> Any:
            from quantfunc.native import capi

            return capi.QFVaeDecodeParams()

        def query_encode_output_shape(self, _ep: Any) -> tuple[tuple[int, ...], int]:
            return ((0, 0, 0, 0, 0), 0)

        def encode(self, _ep: Any = None, **kwargs: Any) -> None:
            events.append({"op": "vae_encode", "dims": kwargs.get("dims")})

        def decode(self, params: Any = None, **kwargs: Any) -> None:
            events.append({"op": "vae_decode", "dims": kwargs.get("dims") if params is None else tuple(params.dims)})

        def decode_with_cond(self, *args: Any, **kwargs: Any) -> None:
            events.append({"op": "vae_decode_with_cond"})

        def unload_vram(self, _req: int) -> int:
            return 0

    return _FakeXfm(), _FakeVae(), events


# ── P0-1: VSR multi-tile/chunk session hoisting + (step_index, total_steps) ──


def test_p0_1_vsr_session_hoisting_and_step_progress(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from quantfunc.models import vsr as mvsr
    from quantfunc.pipelines import vsr as pvsr

    monkeypatch.setattr(mvsr, "bind_vsr_capi", lambda _lib: True)
    monkeypatch.setattr(mvsr._loader, "has_native_vae_api", lambda _lib: True)

    # Positive: _resolve_vsr_step_progress across tiles, chunks, and combined chunk*tile grid
    assert mvsr._resolve_vsr_step_progress(0, 1) == (0, 1)
    assert [mvsr._resolve_vsr_step_progress(0, 1, tile_index=i, total_tiles=4) for i in range(4)] == [
        (0, 4),
        (1, 4),
        (2, 4),
        (3, 4),
    ]
    assert [mvsr._resolve_vsr_step_progress(c, 3, tile_index=0, total_tiles=1) for c in range(3)] == [
        (0, 3),
        (1, 3),
        (2, 3),
    ]
    assert mvsr._resolve_vsr_step_progress(1, 2, tile_index=2, total_tiles=3) == (5, 6)

    # Negative / boundary: out-of-range or invalid indices fail closed
    with pytest.raises(ValueError):
        mvsr._resolve_vsr_step_progress(-1, 2)
    with pytest.raises(ValueError):
        mvsr._resolve_vsr_step_progress(2, 2)
    with pytest.raises(ValueError):
        mvsr._resolve_vsr_step_progress(0, 1, tile_index=3, total_tiles=3)
    with pytest.raises(ValueError):
        mvsr._resolve_vsr_step_progress(True, 2)  # type: ignore[arg-type]

    # Positive: vsr_session_scope hoists ONE session across 4 tiles with step_index=0..3, total_steps=4
    vsr_lib = FakeQFLib(engine_version=(0, 0, 31))
    vsr_lib.qf_vae_create = lambda *_a, **_kw: 0
    vsr_lib.qf_default_step_vsr_params = lambda: mvsr.QFStepVsrParams()
    vsr_lib.qf_default_vae_decode_cond_params = lambda: mvsr.QFVaeDecodeCondParams()
    vsr_lib.qf_vae_decode_cond = lambda *_a, **_kw: 0
    vsr_lib.qf_vae_decode = lambda *_a, **_kw: 0
    xfm_ctx, vae_ctx, events = _make_fake_vsr_handles()
    tile = torch.zeros((1, 32, 32, 3), dtype=torch.float32)
    with mvsr.vsr_session_scope(max_tile_w=32, max_tile_h=32):
        for t_idx in range(4):
            mvsr.execute_native_vsr_step(
                vsr_lib,
                xfm_ctx=xfm_ctx,
                vae_ctx=vae_ctx,
                tile_rgb=tile,
                out_h=32,
                out_w=32,
                sigma=1.0,
                seed=7,
                arch="seedvr2",
                stream_chunk_index=0,
                total_stream_chunks=1,
                tile_index=t_idx,
                total_tiles=4,
                reuse_session=True,
                torch_mod=torch,
            )

    begins = [e for e in events if e["op"] == "session_begin"]
    steps = [e for e in events if e["op"] == "step"]
    ends = [e for e in events if e["op"] == "session_end"]
    assert len(begins) == 1, f"Expected 1 hoisted session_begin, got {len(begins)}"
    assert len(ends) == 1, f"Expected 1 hoisted session_end, got {len(ends)}"
    assert [(s["step_index"], s["total_steps"]) for s in steps] == [(0, 4), (1, 4), (2, 4), (3, 4)]
    begin_opts = begins[0]["args"][5] if len(begins[0]["args"]) >= 6 else begins[0]["kwargs"].get("options")
    assert begin_opts is None or isinstance(begin_opts, dict)
    assert "vsr_tile_index" not in (begin_opts or {})

    # Negative: exception mid-tile still cleans up hoisted session via session_end
    xfm_err, vae_err, err_events = _make_fake_vsr_handles()
    orig_step_vsr = xfm_err.step_vsr

    def _boom_step_vsr(sp: Any, **kwargs: Any) -> None:
        orig_step_vsr(sp, **kwargs)
        if int(sp.base.step_index) == 1:
            raise RuntimeError("tile boom")

    xfm_err.step_vsr = _boom_step_vsr  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="tile boom"):
        with mvsr.vsr_session_scope(max_tile_w=32, max_tile_h=32):
            for t_idx in range(3):
                mvsr.execute_native_vsr_step(
                    vsr_lib,
                    xfm_ctx=xfm_err,
                    vae_ctx=vae_err,
                    tile_rgb=tile,
                    out_h=32,
                    out_w=32,
                    sigma=1.0,
                    seed=7,
                    arch="relayvsr",
                    tile_index=t_idx,
                    total_tiles=3,
                    reuse_session=True,
                    torch_mod=torch,
                )
    assert len([e for e in err_events if e["op"] == "session_begin"]) == 1
    assert len([e for e in err_events if e["op"] == "session_end"]) == 1
    assert xfm_err.current_session is None

    # Positive: SeedVR2 / RelayVSR / FlashVSR pipelines propagate tile/chunk progress & hoist session
    dit_s = _write_mini_safetensors(
        tmp_path / "seedvr2_3b.safetensors",
        {
            "vid_in.proj.weight": ("F32", [4, 4]),
            "txt_in.weight": ("F32", [4, 4]),
            "vid_out.proj.weight": ("F32", [4, 4]),
            "positive_conditioning": ("F32", [4, 4]),
        },
    )
    vae_s = _write_mini_safetensors(tmp_path / "seedvr2_vae.safetensors")
    dit_r = _write_mini_safetensors(
        tmp_path / "relayvsr_x2.safetensors",
        {"lq_proj_in.conv1.weight": ("F32", [4, 192]), "positive_conditioning": ("F32", [4, 4]), "patch_embedding.weight": ("F32", [4, 4])},
    )
    vae_r = _write_mini_safetensors(tmp_path / "relayvsr_vae.safetensors")
    dit_f = _write_mini_safetensors(
        tmp_path / "flashvsr_1_3b.safetensors",
        {"patch_embedding.weight": ("F32", [4, 4]), "blocks.0.self_attn.q.weight": ("F32", [4, 4])},
    )
    tcd_f = tmp_path / "TCDecoder.pth"
    prm_f = tmp_path / "posi_prompt_emb.pth"
    torch.save({"dec.w": torch.ones((2, 2))}, tcd_f, _use_new_zipfile_serialization=False)
    torch.save(torch.ones((1, 4, 16)), prm_f, _use_new_zipfile_serialization=False)

    seen_progress: list[tuple[str, int, int, tuple[int, int] | None, bool]] = []

    def _spy_native_tile(*, arch: str, **kwargs: Any) -> torch.Tensor:
        tile_ctx = mvsr._VSR_TILE_STEP_CTX.get()
        sess_scope = mvsr._current_vsr_session_scope()
        seen_progress.append(
            (
                str(arch),
                int(kwargs.get("stream_chunk_index", 0)),
                int(kwargs.get("total_stream_chunks") or 0),
                tile_ctx,
                sess_scope is not None,
            )
        )
        t_in = kwargs["tile_rgb"]
        out_h, out_w = int(kwargs["out_h"]), int(kwargs["out_w"])
        return torch.zeros((int(t_in.shape[0]), out_h, out_w, 3), dtype=torch.float32)

    _noop_runner = lambda **_kw: None  # noqa: E731

    # SeedVR2 multi-chunk (batch_size=5 on 9 frames -> 2 chunks)
    with pvsr.QuantFuncSeedVR2Pipeline.from_pretrained(
        dit_s, vae_s, runner=_noop_runner, cache_dir=tmp_path / "cache"
    ) as spipe:
        spipe._runner = None
        monkeypatch.setattr(spipe._runtime, "run_native_vsr_tile", _spy_native_tile)
        spipe(
            torch.zeros((9, 64, 64, 3), dtype=torch.float32),
            target_resolution=128,
            batch_size=5,
            tile_size=0,
            tile_overlap=0,
        )
    s_recs = [r for r in seen_progress if r[0] == "seedvr2"]
    assert [(r[1], r[2], r[4]) for r in s_recs] == [(0, 2, True), (1, 2, True)]

    # RelayVSR multi-tile
    seen_progress.clear()
    with pvsr.QuantFuncRelayVSRPipeline.from_pretrained(
        dit_r, vae_r, upscale_factor=2, runner=_noop_runner, cache_dir=tmp_path / "cache"
    ) as rpipe:
        rpipe._runner = None
        monkeypatch.setattr(rpipe._runtime, "run_native_vsr_tile", _spy_native_tile)
        rpipe(torch.zeros((1, 128, 128, 3), dtype=torch.float32), tile_size=128, tile_overlap=32)
    assert len(seen_progress) > 1
    assert all(r[0] == "relayvsr" and r[2] == 1 and r[4] is True for r in seen_progress)
    assert [r[3] for r in seen_progress] == [(i, len(seen_progress)) for i in range(len(seen_progress))]

    # FlashVSR multi-tile
    seen_progress.clear()
    with pvsr.QuantFuncFlashVSRPipeline.from_pretrained(
        dit_f, tcd_f, prompt_emb_path=prm_f, runner=_noop_runner, cache_dir=tmp_path / "cache"
    ) as fpipe:
        fpipe._runner = None
        monkeypatch.setattr(fpipe._runtime, "run_native_vsr_tile", _spy_native_tile)
        fpipe(torch.zeros((1, 256, 256, 3), dtype=torch.float32), tile_size=512, tile_overlap=128)
    assert len(seen_progress) > 1
    assert all(r[0] == "flashvsr" and r[2] == 1 and r[4] is True for r in seen_progress)
    assert [r[3] for r in seen_progress] == [(i, len(seen_progress)) for i in range(len(seen_progress))]

    # Mutation: reuse_session=False opens/closes a session per tile (contrast with hoisted path)
    xfm_mut, vae_mut, mut_events = _make_fake_vsr_handles()
    for t_idx in range(3):
        mvsr.execute_native_vsr_step(
            vsr_lib,
            xfm_ctx=xfm_mut,
            vae_ctx=vae_mut,
            tile_rgb=tile,
            out_h=32,
            out_w=32,
            sigma=1.0,
            seed=7,
            arch="seedvr2",
            tile_index=t_idx,
            total_tiles=3,
            reuse_session=False,
            torch_mod=torch,
        )
    assert len([e for e in mut_events if e["op"] == "session_begin"]) == 3


# ── P0-2: Kandinsky ImageSR 2.0 Phase-2 multi-tile session hoisting ──


def test_p0_2_kandinsky_imagesr_phase2_session_hoisting(tmp_path: Path) -> None:
    from quantfunc.models import kandinsky_sr as mksr
    from quantfunc.pipelines import kandinsky_sr as pksr

    dit_p = _write_mini_safetensors(
        tmp_path / "kandinsky_imagesr_4b.safetensors",
        {
            "time_embed_table": ("F32", [26, 4]),
            "visual_embeddings.in_layer.weight": ("F32", [4, 4]),
            "out_layer.out_layer.weight": ("F32", [4, 4]),
            "blocks.0.self_attention.to_query.weight": ("F32", [4, 4]),
        },
    )
    vae_p = _write_mini_safetensors(
        tmp_path / "flux1_vae.safetensors",
        {
            "encoder.conv_in.weight": ("F32", [128, 3, 3, 3]),
            "encoder.conv_out.weight": ("F32", [32, 128, 3, 3]),
            "decoder.conv_in.weight": ("F32", [128, 16, 3, 3]),
            "decoder.conv_out.weight": ("F32", [3, 128, 3, 3]),
        },
    )

    xfm_ctx, vae_ctx, events = _make_fake_vsr_handles()
    model = mksr.QuantFuncKandinskyImageSRTransformer(
        dit_path=dit_p,
        vae_path=vae_p,
        variant="base_4b",
        lib=None,
    )
    model._xfm_ctx = xfm_ctx
    model._vae_ctx = vae_ctx

    # Positive: direct begin_dit_session / step_dit(reuse_session=True) / end_dit_session
    lat = torch.zeros((1, 16, 1, 8, 8), dtype=torch.float32)
    with model.dit_session(width_px=64, height_px=64, num_steps=3, dtype=torch.float32):
        for i in range(3):
            out = model.step_dit(lat, timestep=0.5, step_index=i, total_steps=3, reuse_session=True)
            assert out.shape == lat.shape

    assert len([e for e in events if e["op"] == "session_begin"]) == 1
    assert len([e for e in events if e["op"] == "session_end"]) == 1
    assert [(e["step_index"], e["total_steps"]) for e in events if e["op"] == "step"] == [
        (0, 3),
        (1, 3),
        (2, 3),
    ]

    # Negative / boundary: invalid num_steps rejected
    with pytest.raises(ValueError, match="num_steps"):
        model.begin_dit_session(width_px=64, height_px=64, num_steps=0, dtype=torch.float32)
    with pytest.raises(ValueError, match="num_steps"):
        model.begin_dit_session(width_px=64, height_px=64, num_steps=True, dtype=torch.float32)  # type: ignore[arg-type]

    # Positive: Phase-2 multi-tile loop in QuantFuncKandinskyImageSRPipeline hoists ONE session
    events.clear()
    pipe = pksr.QuantFuncKandinskyImageSRPipeline(
        model,
        runner=None,
        _auto_load_lib=False,
    )
    # Trigger multi-tile Phase-2 (upscale_factor=4 on 512x512 -> 2048x2048 tiled at 1024)
    img = torch.zeros((1, 512, 512, 3), dtype=torch.float32)
    res = pipe(img, upscale_factor=4, tile_size=1024, tile_overlap=128)
    assert res.shape == (1, 2048, 2048, 3)

    begins = [e for e in events if e["op"] == "session_begin"]
    steps = [e for e in events if e["op"] == "step"]
    ends = [e for e in events if e["op"] == "session_end"]
    # All Phase-2 tiles are hoisted into ONE single session!
    assert len(steps) > 1, f"Expected multi-tile Phase-2 steps, got {len(steps)}"
    n_phase2_tiles = len(steps)
    assert len(begins) == 1, f"Expected 1 hoisted Phase-2 session, got {len(begins)}"
    assert len(ends) == 1
    assert begins[0]["kwargs"]["num_steps"] == n_phase2_tiles
    assert [(s["step_index"], s["total_steps"]) for s in steps] == [
        (i, n_phase2_tiles) for i in range(n_phase2_tiles)
    ]

    # Negative: exception mid-Phase-2 tile still closes hoisted session cleanly
    events.clear()
    orig_step = xfm_ctx.step

    def _fail_tile_2(params: Any, **kwargs: Any) -> None:
        orig_step(params, **kwargs)
        if int(params.total_steps) > 1 and int(params.step_index) == 1:
            raise RuntimeError("phase2 tile fail")

    xfm_ctx.step = _fail_tile_2  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="phase2 tile fail"):
        pipe(img, upscale_factor=4, tile_size=1024, tile_overlap=128)
    assert xfm_ctx.current_session is None
    assert len([e for e in events if e["op"] == "session_begin"]) == len(
        [e for e in events if e["op"] == "session_end"]
    )

    # Mutation: step_dit(..., reuse_session=False) opens & closes a session per call
    xfm_ctx.step = orig_step  # type: ignore[method-assign]
    events.clear()
    for i in range(2):
        model.step_dit(lat, timestep=0.5, step_index=i, total_steps=2, reuse_session=False)
    assert len([e for e in events if e["op"] == "session_begin"]) == 2


# ── P0-3: allow_empty_ref_step=True emission ──


def test_p0_3_allow_empty_ref_step_emission(tmp_path: Path) -> None:
    from quantfunc.models import base as base_mod
    from quantfunc.native import handle as qf_handle

    assert "allow_empty_ref_step" in qf_handle.SESSION_OPTIONS_ALLOWLIST
    ckpt = _write_mini_safetensors(tmp_path / "dummy_h3.safetensors")

    def _make_stub_model(ver: tuple[int, int, int], *, active_loras: list[dict[str, Any]] | None = None) -> Any:
        m = base_mod.QuantFuncBaseTransformer.__new__(base_mod.QuantFuncBaseTransformer)
        m._lib = FakeQFLib(engine_version=ver)
        m._handle = SimpleNamespace(lib=m._lib)
        m._weights_path = str(ckpt)
        m._arch = "minimax_h3"
        m._attention_backend = "auto"
        m._quality_enhance = False
        m._cache_config = SimpleNamespace(step_cache=0.0, block_cache=0.0, step_cache_diff_beta=0.0)
        m._step_cache = 0.0
        m._block_cache = 0.0
        m._step_cache_diff_beta = 0.0
        m._sol_config = None
        m._refs_speedup = False
        m._condition_select = None
        m._condition_keep_plan = None
        m._refine_steps = None
        m._refine_step_pct = None
        m._refine_step_anchor = None
        m._prefix_2x = None
        m._cuda_graph_mode = None
        m._lora_manager = SimpleNamespace(
            resolved_lora_scopes=tuple(entry.get("scope", "all") for entry in (active_loras or []))
        )
        m._bound_scheduler = None
        m._default_steps = None
        m._parallel = None
        m._preset = None
        return m

    # Positive (a): has_refs=True on engine >= 0.0.30 -> allow_empty_ref_step=True
    for ver in ((0, 0, 30), (0, 0, 31)):
        m = _make_stub_model(ver)
        opts = m._build_base_session_options(has_refs=True)
        assert opts.get("allow_empty_ref_step") is True

    # Positive (b): RefOnly LoRA with has_refs=False on engine >= 0.0.30 -> allow_empty_ref_step=True
    for scope in ("ref_only", "ref_visual_only", "ref_audio_only"):
        m_ref_lora = _make_stub_model((0, 0, 31), active_loras=[{"path": "x.safetensors", "scope": scope}])
        opts = m_ref_lora._build_base_session_options(has_refs=False)
        assert opts.get("allow_empty_ref_step") is True

    # Negative (a): no refs & regular LoRA -> omitted
    m_plain = _make_stub_model((0, 0, 31), active_loras=[{"path": "x.safetensors", "scope": "all"}])
    assert "allow_empty_ref_step" not in m_plain._build_base_session_options(has_refs=False)

    # Negative (b): pre-0.0.30 engine NEVER emits allow_empty_ref_step even with refs or RefOnly LoRA
    m_old = _make_stub_model((0, 0, 29), active_loras=[{"path": "x.safetensors", "scope": "ref_only"}])
    assert "allow_empty_ref_step" not in m_old._build_base_session_options(has_refs=True)
    assert "allow_empty_ref_step" not in m_old._build_base_session_options(has_refs=False)

    # Mutation: removing allow_empty_ref_step assignment breaks positive emission check
    src = textwrap.dedent(inspect.getsource(base_mod.QuantFuncBaseTransformer._build_base_session_options))
    assert 'opts["allow_empty_ref_step"] = True' in src
    mut_src = src.replace('opts["allow_empty_ref_step"] = True', "pass", 1)
    assert mut_src != src
    ns: dict[str, Any] = {}
    exec(mut_src, base_mod.__dict__, ns)
    m_mut = _make_stub_model((0, 0, 31))
    mut_opts = ns["_build_base_session_options"](m_mut, has_refs=True)
    assert "allow_empty_ref_step" not in mut_opts


# ── P0-4: FastClipEncoder bounded CPU embedding cache + stat4 header cache ──


class _FakeClipLib:
    """Minimal fake C library for FastClipEncoder caching tests."""

    def __init__(self, *, hidden_size: int = 8, num_layers: int = 4) -> None:
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.encode_calls: int = 0
        self.unload_calls: list[int] = []
        self._next_ptr = 100

    def qf_version(self) -> bytes:
        return b"0.0.31"

    def qf_last_error(self) -> bytes:
        return b""

    def qf_clip_create(self, _path_b: bytes, _cfg_ptr: Any, out_ctx: Any) -> int:
        self._next_ptr += 1
        out_ctx._obj.value = self._next_ptr
        return 0

    def qf_clip_destroy(self, _ctx: Any) -> None:
        return None

    def qf_clip_get_info(self, _ctx: Any, out_info: Any) -> int:
        info = out_info._obj
        info.arch = 1  # QWEN3
        info.hidden_size = self.hidden_size
        info.num_layers = self.num_layers
        info.vocab_size = 1024
        info.max_seq_len = 64
        info.has_pooled_output = 0
        info.supports_tap_layers = 1
        info.active_dtype = 0
        return 0

    def qf_clip_encode(self, _ctx: Any, params_ptr: Any) -> int:
        self.encode_calls += 1
        p = params_ptr._obj
        b_sz = int(p.batch_size)
        s_len = int(p.seq_len)
        n_taps = max(1, int(p.num_taps))
        n_floats = b_sz * s_len * self.hidden_size * n_taps
        # Fill deterministic float32 values tagged with encode_calls so we can detect hits vs misses
        buf = (ctypes.c_float * n_floats).from_address(int(p.out_hidden_dev))
        fill_val = float(self.encode_calls) + 0.25
        for i in range(n_floats):
            buf[i] = fill_val + (i % 7) * 0.01
        return 0

    def qf_clip_unload_vram(self, _ctx: Any, out_freed: Any) -> int:
        self.unload_calls.append(1)
        out_freed._obj.value = 1024
        return 0

    def qf_clip_probe(self, _path_b: bytes, _cfg_ptr: Any, out_info: Any) -> int:
        return self.qf_clip_get_info(None, out_info)

    def qf_clip_set_runtime_options(self, _ctx: Any, *_args: Any) -> int:
        return 0

    def qf_clip_resident_vram_bytes(self, _ctx: Any, out_res: Any) -> int:
        out_res._obj.value = 0
        return 0

    def qf_clip_get_stats(self, _ctx: Any, *_args: Any) -> int:
        return 0


def test_p0_4_fast_clip_cpu_embed_cache_and_header_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import quantfunc
    from quantfunc.models import clip

    clip.clear_clip_header_cache()
    w_path = _write_mini_safetensors(
        tmp_path / "qwen3_clip.safetensors",
        {"model.layers.0.self_attn.q_norm.weight": ("F32", [128])},
    )

    # 1. Header inspect stat4 cache: second call avoids re-sniffing; file change invalidates
    sniff_count = 0
    real_sniff = clip.sniff_safetensors_header

    def _counting_sniff(*args: Any, **kwargs: Any) -> Any:
        nonlocal sniff_count
        sniff_count += 1
        return real_sniff(*args, **kwargs)

    monkeypatch.setattr(clip, "sniff_safetensors_header", _counting_sniff)
    r1 = clip._inspect_clip_header_for_attn(str(w_path))
    r2 = clip._inspect_clip_header_for_attn(str(w_path))
    assert r1 == r2
    assert sniff_count == 1
    # Modify weights file size/mtime -> stat4 changes -> re-sniff!
    _write_mini_safetensors(
        w_path,
        {
            "model.layers.0.self_attn.q_norm.weight": ("F32", [256]),
            "model.layers.0.post_feedforward_layernorm.weight": ("F32", [256]),
        },
    )
    r3 = clip._inspect_clip_header_for_attn(str(w_path))
    assert r3["is_gemma"] is True and r3["max_qk_norm_dim"] == 256
    assert sniff_count == 2

    # 2. Run-2 CPU embedding cache hit, mutation isolation, offload_to_ram preservation, release_all clear
    lib = _FakeClipLib(hidden_size=8, num_layers=4)
    ids = torch.tensor([[1, 2, 3, 0]], dtype=torch.int32)
    mask = torch.tensor([[1, 1, 1, 0]], dtype=torch.int32)

    with clip.FastClipEncoder(w_path, lib=lib) as enc:
        out1 = enc.encode(ids, attention_mask=mask)
        assert lib.encode_calls == 1
        expected_v = out1.clone()
        # Mutate caller's tensor in-place -> cached copy must stay untouched!
        out1.fill_(-999.0)

        out2 = enc.encode(ids, attention_mask=mask)
        assert lib.encode_calls == 1, "Run-2 identical prompt must hit CPU embedding cache"
        assert torch.equal(out2, expected_v)

        # Offload to RAM (instance AND global) preserves CPU embedding cache
        enc.unload_vram(mode="offload_to_ram")
        quantfunc.unload_vram(mode="offload_to_ram")
        out3 = enc.encode(ids, attention_mask=mask)
        assert lib.encode_calls == 1
        assert torch.equal(out3, expected_v)

        # Cache misses on different mask / different tap_layers / different ids
        mask2 = torch.tensor([[1, 1, 0, 0]], dtype=torch.int32)
        enc.encode(ids, attention_mask=mask2)
        assert lib.encode_calls == 2
        enc.encode(ids, attention_mask=mask, tap_layers=(1, 2))
        assert lib.encode_calls == 3

        # Global release_all clears embed cache & header cache via registered cleaners
        assert len(enc._embed_cache) > 0
        quantfunc.unload_vram(mode="release_all")
        assert len(enc._embed_cache) == 0
        assert len(clip._CLIP_HEADER_CACHE) == 0

    # 3. LRU entry eviction boundary (16 entries -> 17th evicts oldest) & byte-budget cap
    lib2 = _FakeClipLib(hidden_size=8, num_layers=4)
    with clip.FastClipEncoder(w_path, lib=lib2) as enc2:
        prompts = [torch.tensor([[10 + i, 20 + i, 30, 0]], dtype=torch.int32) for i in range(17)]
        for p in prompts:
            enc2.encode(p, attention_mask=mask)
        assert lib2.encode_calls == 17
        # Prompts 1..16 still hit (0 extra encode calls)
        for p in prompts[1:]:
            enc2.encode(p, attention_mask=mask)
        assert lib2.encode_calls == 17
        # Prompt 0 was evicted -> misses (+1)
        enc2.encode(prompts[0], attention_mask=mask)
        assert lib2.encode_calls == 18

        # 4. Byte-budget cap boundary: oversized single entry not cached; cap evicts old entries
        monkeypatch.setattr(clip, "_CLIP_EMBED_CACHE_MAX_BYTES", 200)
        enc2.clear_embed_cache()
        # One entry is 1*4*8*4 = 128 bytes <= 200 (fits 1 entry, 2nd evicts 1st)
        p_a = torch.tensor([[100, 1, 2, 0]], dtype=torch.int32)
        p_b = torch.tensor([[200, 1, 2, 0]], dtype=torch.int32)
        c0 = lib2.encode_calls
        enc2.encode(p_a, attention_mask=mask)
        enc2.encode(p_a, attention_mask=mask)
        assert lib2.encode_calls == c0 + 1
        enc2.encode(p_b, attention_mask=mask)
        assert lib2.encode_calls == c0 + 2
        # p_a evicted by 200B budget
        enc2.encode(p_a, attention_mask=mask)
        assert lib2.encode_calls == c0 + 3
        # Entry > budget (2 taps -> 256B > 200B) is not cached
        c1 = lib2.encode_calls
        enc2.encode(p_a, attention_mask=mask, tap_layers=(0, 1))
        enc2.encode(p_a, attention_mask=mask, tap_layers=(0, 1))
        assert lib2.encode_calls == c1 + 2

    # close() clears embed cache
    assert len(enc2._embed_cache) == 0

    # Instance unload_vram(mode="release_all") clears embed cache & closes handle
    lib3 = _FakeClipLib(hidden_size=8, num_layers=4)
    enc3 = clip.FastClipEncoder(w_path, lib=lib3)
    enc3.encode(ids, attention_mask=mask)
    assert len(enc3._embed_cache) == 1
    enc3.unload_vram(mode="release_all")
    assert len(enc3._embed_cache) == 0


# ── P1-1: Kandinsky release_all Run-2 reload + VAE/LU target device (devices=[1]) ──


def test_p1_1_kandinsky_release_all_run2_reload_and_target_device(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from quantfunc.models import kandinsky_sr as mksr
    from quantfunc.models import vsr as mvsr
    from quantfunc.pipelines import kandinsky_sr as pksr

    dit_img = _write_mini_safetensors(
        tmp_path / "k_img_2b.safetensors",
        {
            "time_embed_table": ("F32", [26, 4]),
            "visual_embeddings.in_layer.weight": ("F32", [4, 4]),
            "out_layer.out_layer.weight": ("F32", [4, 4]),
            "bridge.weight": ("F32", [4, 4]),
        },
    )
    vae_img = _write_mini_safetensors(
        tmp_path / "flux1_vae.safetensors",
        {
            "encoder.conv_in.weight": ("F32", [128, 3, 3, 3]),
            "encoder.conv_out.weight": ("F32", [32, 128, 3, 3]),
            "decoder.conv_in.weight": ("F32", [128, 16, 3, 3]),
            "decoder.conv_out.weight": ("F32", [3, 128, 3, 3]),
        },
    )
    dit_vid = _write_mini_safetensors(
        tmp_path / "k_vsr_distilled.safetensors",
        {
            "pooled_bias": ("F32", [4]),
            "visual_embeddings.in_layer.weight": ("F32", [4, 129]),
            "out_layer.out_layer.weight": ("F32", [640, 4]),
        },
    )
    vae_vid = _write_mini_safetensors(
        tmp_path / "kvae_3d.safetensors",
        {
            "encoder.conv_in.weight": ("F32", [128, 3, 3, 3, 3]),
            "encoder.conv_out.weight": ("F32", [128, 128, 3, 3, 3]),
            "decoder.conv_in.weight": ("F32", [128, 64, 3, 3, 3]),
            "decoder.conv_out.weight": ("F32", [3, 128, 3, 3, 3]),
            "decoder.up.0.norm.conv_y.weight": ("F32", [16, 16, 1, 1, 1]),
            "decoder.up.0.norm.conv_b.weight": ("F32", [16, 16, 1, 1, 1]),
        },
    )
    lu_vid = _write_mini_safetensors(
        tmp_path / "k_lu_x2.safetensors",
        {
            "x2_branch.input_proj.0.weight": ("F32", [64, 64, 3, 3, 3]),
            "mid_input_proj.0.weight": ("F32", [64, 64, 3, 3, 3]),
        },
    )

    # 1. ImageSR Run-1 -> unload_vram(mode="release_all") -> Run-2 transparent recreate; close() fails closed
    create_counts = {"xfm": 0, "vae": 0, "lu": 0}

    def _make_recreatable_ctx(kind: str) -> Any:
        create_counts[kind] += 1
        xfm_h, vae_h, _ = _make_fake_vsr_handles()
        if kind == "xfm":
            xfm_h.destroy = lambda: None
            return xfm_h
        if kind == "vae":
            vae_h.destroy = lambda: None
            return vae_h

        class _FakeLu:
            device_id = 0

            def new_run_params(self) -> Any:
                from quantfunc.native import capi

                return capi.QFUpscalerRunParams()

            def run(self, _params: Any = None, **kwargs: Any) -> None:
                return None

            def unload_vram(self, _req: int) -> int:
                return 0

            def destroy(self) -> None:
                return None

        return _FakeLu()

    monkeypatch.setattr(mksr._cfg, "sync_native_auth_config", lambda *a, **k: None)
    monkeypatch.setattr(
        mksr.QuantFuncKandinskyImageSRTransformer,
        "_create_xfm_handle",
        lambda self: setattr(self, "_xfm_ctx", _make_recreatable_ctx("xfm")),
    )
    monkeypatch.setattr(
        mksr.QuantFuncKandinskyImageSRTransformer,
        "_create_vae_handle",
        lambda self: setattr(self, "_vae_ctx", _make_recreatable_ctx("vae")),
    )

    fake_lib = FakeQFLib(engine_version=(0, 0, 31))
    img_model = mksr.QuantFuncKandinskyImageSRTransformer(
        dit_path=dit_img, vae_path=vae_img, variant="flash_2b", lib=fake_lib
    )
    img_pipe = pksr.QuantFuncKandinskyImageSRPipeline(img_model, lib=fake_lib, _auto_load_lib=False)
    sample_img = torch.zeros((1, 64, 64, 3), dtype=torch.float32)

    out1 = img_pipe(sample_img, upscale_factor=1)
    assert out1.shape == (1, 64, 64, 3)
    assert create_counts["xfm"] == 1 and create_counts["vae"] == 1

    # release_all destroys handles & marks _released_for_reload=True
    img_model.unload_vram(mode="release_all")
    assert img_model._xfm_ctx is None and img_model._vae_ctx is None
    assert img_model._released_for_reload is True

    # Run-2 transparently recreates handles!
    out2 = img_pipe(sample_img, upscale_factor=1)
    assert out2.shape == (1, 64, 64, 3)
    assert create_counts["xfm"] == 2 and create_counts["vae"] == 2

    # Explicit close() clears _released_for_reload and fails closed on Run-3
    img_pipe.close()
    assert img_model._released_for_reload is False
    with pytest.raises(RuntimeError):
        img_pipe(sample_img, upscale_factor=1)

    # 2. VideoSR with Latent Upscaler route: release_all -> _has_lu_route() stays True & recreates LU!
    monkeypatch.setattr(
        mksr.QuantFuncKandinskyVideoSRTransformer,
        "_create_xfm_handle",
        lambda self: setattr(self, "_xfm_ctx", _make_recreatable_ctx("xfm")),
    )
    monkeypatch.setattr(
        mksr.QuantFuncKandinskyVideoSRTransformer,
        "_create_vae_handle",
        lambda self: setattr(self, "_vae_ctx", _make_recreatable_ctx("vae")),
    )
    monkeypatch.setattr(
        mksr.QuantFuncKandinskyVideoSRTransformer,
        "_create_upscaler_handle",
        lambda self: setattr(self, "_upscaler_ctx", _make_recreatable_ctx("lu")),
    )
    vid_model = mksr.QuantFuncKandinskyVideoSRTransformer(
        dit_path=dit_vid,
        vae_path=vae_vid,
        latent_upscaler_path=lu_vid,
        lib=fake_lib,
    )
    vid_pipe = pksr.QuantFuncKandinskyVideoSRPipeline(vid_model, lib=fake_lib, _auto_load_lib=False)
    assert create_counts["lu"] == 1
    assert vid_pipe._has_lu_route() is True

    vid_model.unload_vram(mode="release_all")
    assert vid_model._upscaler_ctx is None
    assert vid_pipe._has_lu_route() is True  # Still recognized as reloadable LU route!
    up_out = vid_model.upscale_latent(torch.zeros((1, 64, 1, 4, 4), dtype=torch.float32), scale=2)
    assert up_out.shape == (1, 64, 1, 8, 8)
    assert create_counts["lu"] == 2
    vid_pipe.close()
    assert vid_pipe._has_lu_route() is False

    # 3. VAE headroom check / allocation / stream submission target devices=[1] (NOT input cuda:0!)
    dev_events: list[tuple[str, str]] = []

    class _FakeCudaTensor:
        def __init__(self, shape: tuple[int, ...], device: torch.device, dtype: torch.dtype = torch.float32) -> None:
            self._buf = torch.zeros(shape, dtype=dtype)
            self.device = device
            self.dtype = dtype
            self.shape = shape

        def element_size(self) -> int:
            return self._buf.element_size()

        def numel(self) -> int:
            return self._buf.numel()

        def data_ptr(self) -> int:
            return int(self._buf.data_ptr())

        def contiguous(self) -> _FakeCudaTensor:
            return self

        def to(self, *, device: Any = None, dtype: Any = None) -> _FakeCudaTensor:
            d = device if device is not None else self.device
            if isinstance(d, str):
                d = torch.device(d)
            dt = dtype if dtype is not None else self.dtype
            dev_events.append(("to", str(d)))
            return _FakeCudaTensor(self.shape, d, dt)

        def float(self) -> _FakeCudaTensor:
            return _FakeCudaTensor(self.shape, self.device, torch.float32)

        def __mul__(self, _other: float) -> _FakeCudaTensor:
            return self

        def __truediv__(self, _other: float) -> _FakeCudaTensor:
            return self

        def __sub__(self, _other: float) -> _FakeCudaTensor:
            return self

        def __add__(self, _other: float) -> _FakeCudaTensor:
            return self

    class _FakeCudaTorch:
        device = torch.device

        class cuda:
            @staticmethod
            def is_available() -> bool:
                return True

            @staticmethod
            def current_stream(dev: Any) -> Any:
                dev_events.append(("stream", str(dev)))
                return SimpleNamespace(cuda_stream=1111 if getattr(dev, "index", 0) == 1 else 2222)

            @staticmethod
            def mem_get_info(dev: Any) -> tuple[int, int]:
                dev_events.append(("mem_get_info", str(dev)))
                return (16 << 30, 24 << 30)

        @staticmethod
        def empty(shape: tuple[int, ...], *, device: Any, dtype: torch.dtype) -> _FakeCudaTensor:
            dev_events.append(("empty", str(device)))
            return _FakeCudaTensor(shape, device, dtype)

    enc_streams: list[int] = []
    from quantfunc.native import capi as _capi

    vae_dev1 = SimpleNamespace(
        device_id=1,
        new_decode_params=lambda: _capi.QFVaeDecodeParams(),
        encode=lambda **kw: enc_streams.append(int(kw["producer_stream"])),
        decode=lambda dp=None, **kw: enc_streams.append(
            int(dp.producer_stream) if dp is not None else int(kw["producer_stream"])
        ),
    )
    in_cuda0 = _FakeCudaTensor((1, 1, 16, 16, 3), torch.device("cuda", 0), torch.float32)
    res_enc = mksr._native_vae_encode_5d(
        vae_dev1,
        in_cuda0,
        c_lat=16,
        t_lat=1,
        h_lat=2,
        w_lat=2,
        scaling_factor=1.0,
        torch_mod=_FakeCudaTorch,
    )
    assert ("mem_get_info", "cuda:1") in dev_events
    assert ("empty", "cuda:1") in dev_events
    assert ("stream", "cuda:1") in dev_events
    assert enc_streams == [1111]
    assert res_enc.device == torch.device("cuda", 0)

    # Decode also targets cuda:1 and returns on cuda:0
    dev_events.clear()
    enc_streams.clear()
    lat_cuda0 = _FakeCudaTensor((1, 16, 1, 2, 2), torch.device("cuda", 0), torch.float32)
    res_dec = mksr._native_vae_decode_5d(
        vae_dev1,
        lat_cuda0,
        out_t=1,
        out_h=16,
        out_w=16,
        scaling_factor=1.0,
        torch_mod=_FakeCudaTorch,
    )
    assert ("mem_get_info", "cuda:1") in dev_events
    assert ("empty", "cuda:1") in dev_events
    assert ("stream", "cuda:1") in dev_events
    assert enc_streams == [1111]
    assert res_dec.device == torch.device("cuda", 0)

    # Negative / boundary: CPU input when CUDA unavailable preserves HOST flags
    host_flags: list[int] = []
    vae_cpu_chk = SimpleNamespace(
        device_id=1,
        encode=lambda **kw: host_flags.append(int(kw["flags"])),
    )

    class _NoCudaTorch:
        device = torch.device
        empty = staticmethod(torch.empty)

        class cuda:
            @staticmethod
            def is_available() -> bool:
                return False

    mksr._native_vae_encode_5d(
        vae_cpu_chk,
        torch.zeros((1, 1, 16, 16, 3), dtype=torch.float32),
        c_lat=16,
        t_lat=1,
        h_lat=2,
        w_lat=2,
        scaling_factor=1.0,
        torch_mod=_NoCudaTorch,
    )
    assert host_flags == [
        mksr._capi.QF_VAE_ENC_FLAG_PIXELS_IS_HOST | mksr._capi.QF_VAE_ENC_FLAG_OUTPUT_IS_HOST
    ]

    # Mutation: bypassing _resolve_vae_stage_devices to return orig_dev would hit cuda:0 instead of cuda:1
    h_dev, io_dev = mksr._resolve_vae_stage_devices(vae_dev1, torch.device("cuda", 0), _FakeCudaTorch)
    assert (h_dev, io_dev) == (torch.device("cuda", 1), torch.device("cuda", 1))
    assert mvsr._current_cuda_stream_ptr(io_dev, _FakeCudaTorch) == 1111


# ── P1-2: SCAIL-2 hooks-disabled LCM + total_steps + duplicate FP32 sigmas ──


def test_p1_2_scail2_hooks_disabled_lcm_total_steps_and_dup_sigmas() -> None:
    from quantfunc.pipelines import scail2 as p_scail2
    from quantfunc.sampling.lcm import FlowMatchLCMScheduler

    recorded: dict[str, Any] = {
        "bound_scheduler": None,
        "default_steps": [],
        "sol_sigmas": [],
        "cursors": [],
        "steps_seen": 0,
    }

    class _StubScailXfm:
        _is_quantfunc_transformer_base = True
        in_channels = 20
        out_channels = 16
        latent_channels = 16
        dtype = torch.float32
        device = torch.device("cpu")

        def _spatial_scale(self) -> int:
            return 8

        def _temporal_scale(self) -> int:
            return 4

        def reset_request_state(self) -> None:
            return None

        def end_session_if_open(self) -> None:
            return None

        def set_bound_scheduler(self, sched: Any) -> None:
            recorded["bound_scheduler"] = sched

        def set_default_steps(self, n: int) -> None:
            recorded["default_steps"].append(int(n))

        def set_sol_sigmas(self, sigmas: Any) -> None:
            recorded["sol_sigmas"].append(list(sigmas))

        def set_hook_step_cursor(self, idx: int | None) -> None:
            if idx is not None:
                recorded["cursors"].append(int(idx))

        def __call__(self, lat: torch.Tensor, *_args: Any, **_kwargs: Any) -> Any:
            recorded["steps_seen"] += 1
            return SimpleNamespace(sample=torch.zeros_like(lat))

    xfm = _StubScailXfm()
    pipe = p_scail2.load_scail2_pipeline(
        None,
        transformer=xfm,
        attach_hooks=False,
        scheduler="lcm",
    )
    # Positive (a): even with attach_hooks=False, LCM scheduler is active & bound on transformer!
    from quantfunc.sampling.policy import is_stochastic_scheduler

    assert getattr(pipe.scheduler, "sampler_mode", None) == "lcm"
    assert is_stochastic_scheduler(pipe.scheduler)[0] is True
    assert recorded["bound_scheduler"] is pipe.scheduler

    # Positive (b): duplicate / FP32-collapsed leading custom sigmas succeed without IndexError
    # AND set actual total_steps & advance step cursor 0..N-1!
    for dup_sigmas in (
        [1.0, 1.0 - 1e-9, 0.5, 0.0],
        [1.0, 1.0, 0.5, 0.0],
    ):
        recorded["default_steps"].clear()
        recorded["cursors"].clear()
        recorded["steps_seen"] = 0
        out = pipe(
            prompt_embeds=torch.zeros((1, 4, 16), dtype=torch.float32),
            height=64,
            width=64,
            length=5,
            sigmas=dup_sigmas,
            guidance_scale=1.0,
            output_type="latent",
        )
        assert out.frames.shape[0] == 1
        assert recorded["default_steps"] == [3]
        assert recorded["cursors"] == [0, 1, 2, 0]  # 0..2 during steps + cleanup reset to 0
        assert recorded["steps_seen"] == 3

    # Boundary: single-step custom sigmas [1.0, 0.0]
    recorded["default_steps"].clear()
    recorded["cursors"].clear()
    pipe(
        prompt_embeds=torch.zeros((1, 4, 16), dtype=torch.float32),
        height=64,
        width=64,
        length=5,
        sigmas=[1.0, 0.0],
        guidance_scale=1.0,
        output_type="latent",
    )
    assert recorded["default_steps"] == [1]
    assert recorded["cursors"] == [0, 0]

    # Negative: empty / all-zero sigmas rejected fail-closed
    for bad_sigmas in ([], [0.0], [0.0, 0.0]):
        with pytest.raises(ValueError, match="active denoising step"):
            pipe(
                prompt_embeds=torch.zeros((1, 4, 16), dtype=torch.float32),
                height=64,
                width=64,
                length=5,
                sigmas=bad_sigmas,
                guidance_scale=1.0,
                output_type="latent",
            )

    # Mutation: without set_begin_index(0), duplicate leading sigmas [1.0, 1.0, 0.5, 0.0] hit IndexError!
    sched = FlowMatchLCMScheduler(shift=5.0)
    sched.set_timesteps(sigmas=[1.0, 1.0, 0.5, 0.0], device=torch.device("cpu"))
    # Without set_begin_index(0), init_step_index jumps to index 1 (last match of 1.0) -> 3rd step overflows!
    sample = torch.zeros((1, 4, 2, 2))
    with pytest.raises(IndexError):
        for t in sched.timesteps:
            sample = sched.step(torch.zeros_like(sample), t, sample).prev_sample


# ── P1-3: memory.py release_all + 5 global CPU caches + H3 upscaler cleaner/device ──


def test_p1_3_memory_release_all_5_caches_and_h3_upscaler_device(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import quantfunc
    from quantfunc.core import checkpoint, config, memory
    from quantfunc.core._cond_select import audio_provider, ycbcra_dct
    from quantfunc.models.upscalers import h3_latent_upscaler as h3u
    from quantfunc.native._handle import introspection
    from quantfunc.pipelines import h3_upscaler as ph3u

    # 1. Pooled H3 upscaler cleaner forwards positive bytes_requested (NOT 0!) and handles 0
    seen_reqs: list[int] = []

    class _FakePooledHandle:
        device_id = 0

        def unload_vram(self, req: int) -> int:
            seen_reqs.append(int(req))
            return min(int(req), 10 << 20)

    import threading

    monkeypatch.setattr(h3u, "_NATIVE_UPSCALER_CACHE", {})
    h1 = _FakePooledHandle()
    h2 = _FakePooledHandle()
    with h3u._NATIVE_UPSCALER_CACHE_LOCK:
        h3u._NATIVE_UPSCALER_CACHE[("k1", 0)] = h3u._NativeUpscalerPoolEntry(
            handle=h1, device_id=0, lock=threading.Lock()
        )
        h3u._NATIVE_UPSCALER_CACHE[("k2", 0)] = h3u._NativeUpscalerPoolEntry(
            handle=h2, device_id=0, lock=threading.Lock()
        )

    # bytes_requested=0 -> no-op, returns 0, never calls unload_vram(0)
    assert h3u._clean_native_upscaler_cache("offload_to_ram", None, 0) == 0
    assert seen_reqs == []

    # Explicit positive budget 25 MiB -> forwards 25 MiB to h1 (frees 10 MiB), then remaining 15 MiB to h2
    freed = h3u._clean_native_upscaler_cache("offload_to_ram", None, 25 << 20)
    assert freed == 20 << 20
    assert seen_reqs == [25 << 20, 15 << 20]

    # Full offload_to_ram (QF_UINT64_MAX) -> forwards 0 (C-API fullEvict, preserving CPU RAM backup!)
    seen_reqs.clear()
    freed_full = h3u._clean_native_upscaler_cache("offload_to_ram", None, h3u.QF_UINT64_MAX)
    assert freed_full == 0  # mock returns min(req, 10MiB) == 0 when req==0
    assert seen_reqs == [0, 0]

    # 2. unload_vram(release_all=...) backward-compatible validation
    with pytest.raises(ValueError, match="Conflicting"):
        memory.unload_vram(mode="offload_to_ram", release_all=True)
    with pytest.raises(ValueError, match="Conflicting"):
        memory.unload_vram(mode="release_all", release_all=False)
    with pytest.raises(ValueError, match="bool"):
        memory.unload_vram(release_all="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        memory.unload_vram(mode=None)  # explicit mode=None still fails closed!

    # 3. All 5 newly registered global CPU caches are cleared on release_all and preserved on offload/device_id
    with checkpoint._ST_HEADER_CACHE_LOCK:
        checkpoint._ST_HEADER_CACHE[("fake", 1, 1, 1, 1)] = ({"a": {}}, 10)
    with introspection._INTROSPECTION_CACHE_LOCK:
        introspection._PROBE_CAP_CACHE[(1, "k")] = {"ok": True}
        introspection._POLICY_CACHE[(1, "k")] = {"ok": True}
    with config._CONFIG_JSON_CACHE_LOCK:
        config._CONFIG_JSON_CACHE[("fake.json", 1, 1)] = {"api_key": "x"}
    with audio_provider._NATIVE_AUDIO_CACHE_LOCK:
        audio_provider._NATIVE_AUDIO_SCORE_CACHE[("a",)] = (0.5,)
    with ycbcra_dct._NATIVE_MB_CACHE_LOCK:
        ycbcra_dct._NATIVE_MB_SCORE_CACHE[("m",)] = (0.5,)

    # offload_to_ram & device_id-scoped release_all MUST preserve global CPU caches
    quantfunc.unload_vram(release_all=False)
    quantfunc.unload_vram(mode="release_all", device_id=0)
    assert len(checkpoint._ST_HEADER_CACHE) >= 1
    assert len(introspection._PROBE_CAP_CACHE) >= 1
    assert len(introspection._POLICY_CACHE) >= 1
    assert len(config._CONFIG_JSON_CACHE) >= 1
    assert len(audio_provider._NATIVE_AUDIO_SCORE_CACHE) >= 1
    assert len(ycbcra_dct._NATIVE_MB_SCORE_CACHE) >= 1

    # Global release_all=True clears ALL 5 caches!
    quantfunc.unload_vram(release_all=True)
    assert len(checkpoint._ST_HEADER_CACHE) == 0
    assert len(introspection._PROBE_CAP_CACHE) == 0
    assert len(introspection._POLICY_CACHE) == 0
    assert len(config._CONFIG_JSON_CACHE) == 0
    assert len(audio_provider._NATIVE_AUDIO_SCORE_CACHE) == 0
    assert len(ycbcra_dct._NATIVE_MB_SCORE_CACHE) == 0

    # 4. MiniMaxH3NeuralLatentUpscaler resolves BF16 capability, device, and stream against devices[0] (cuda:1)
    ckpt = _write_mini_safetensors(tmp_path / "h3_lu.safetensors")
    up = ph3u.MiniMaxH3NeuralLatentUpscaler(
        ckpt,
        device="cuda",
        parallel=config.ParallelConfig(devices=(1,)),
        backend="python",
    )
    resolved_dev = up._resolve_target_run_device(torch.device("cuda"))
    assert resolved_dev == torch.device("cuda", 1)

    bf16_devs: list[int] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda dev=0: (bf16_devs.append(int(dev.index if isinstance(dev, torch.device) else dev)) or (8, 6)),
    )
    dt = up._resolve_compute_dtype(resolved_dev)
    assert dt == torch.bfloat16
    assert bf16_devs == [1], f"Expected BF16 probe on device 1, got {bf16_devs}"

    # Verify _try_run_native normalizes unindexed device="cuda" to cuda:1 for handle, BF16 cap, & CUDA stream
    from quantfunc.native import capi as _capi
    from quantfunc.native import handle as _qf_handle
    from quantfunc.native import loader as _qf_loader

    stream_devs: list[Any] = []
    created_dev_ids: list[int] = []
    seen_run_streams: list[int] = []
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda dev=None: (stream_devs.append(dev) or SimpleNamespace(cuda_stream=999)),
    )
    monkeypatch.setattr(_qf_loader, "has_native_upscaler_api", lambda _l: True)

    class _FakeRunHandle:
        def new_run_params(self) -> Any:
            return _capi.QFUpscalerRunParams()

        def run(self, params: Any) -> None:
            seen_run_streams.append(int(params.producer_stream))

        def destroy(self) -> None:
            return None

    def _fake_up_create(_lib: Any, *, device_id: int = 0, **_kw: Any) -> Any:
        created_dev_ids.append(int(device_id))
        return _FakeRunHandle()

    monkeypatch.setattr(_qf_handle.NativeUpscalerHandle, "create", staticmethod(_fake_up_create))

    class _FakeGpuBuf:
        def __init__(self, shape: tuple[int, ...], dev: torch.device, dt: torch.dtype = torch.bfloat16) -> None:
            self._t = torch.zeros(shape, dtype=dt)
            self.device = dev
            self.dtype = dt
            self.shape = shape
            self.is_cuda = dev.type == "cuda"

        def contiguous(self) -> _FakeGpuBuf:
            return self

        def data_ptr(self) -> int:
            return int(self._t.data_ptr())

        def numel(self) -> int:
            return self._t.numel()

        def element_size(self) -> int:
            return self._t.element_size()

        def float(self) -> _FakeGpuBuf:
            return _FakeGpuBuf(self.shape, self.device, torch.float32)

        def to(self, *, device: Any = None, dtype: Any = None) -> _FakeGpuBuf:
            d = device if device is not None else self.device
            dt = dtype if dtype is not None else self.dtype
            if isinstance(d, torch.device) and d.type == "cpu":
                return torch.zeros(self.shape, dtype=dt)
            return _FakeGpuBuf(self.shape, d, dt)

        def __sub__(self, _other: Any) -> _FakeGpuBuf:
            return self

        def __truediv__(self, _other: Any) -> _FakeGpuBuf:
            return self

        def __mul__(self, _other: Any) -> _FakeGpuBuf:
            return self

        def __add__(self, _other: Any) -> _FakeGpuBuf:
            return self

    real_empty = torch.empty
    real_isfinite = torch.isfinite
    monkeypatch.setattr(
        torch,
        "empty",
        lambda shape, *, device=None, dtype=None: (
            _FakeGpuBuf(tuple(shape), device, dtype or torch.bfloat16)
            if isinstance(device, torch.device) and device.type == "cuda"
            else real_empty(shape, device=device, dtype=dtype)
        ),
    )
    monkeypatch.setattr(
        torch,
        "isfinite",
        lambda x: torch.tensor([True]) if isinstance(x, _FakeGpuBuf) else real_isfinite(x),
    )
    up_nat = ph3u.MiniMaxH3NeuralLatentUpscaler(
        ckpt,
        device="cuda",
        parallel=config.ParallelConfig(devices=(1,)),
        backend="native",
        _lib=FakeQFLib(engine_version=(0, 0, 31)),
    )
    fake_in = _FakeGpuBuf((1, 24, 1, 4, 4), torch.device("cuda", 1), torch.bfloat16)
    mean_b = _FakeGpuBuf((1, 24, 1, 1, 1), torch.device("cpu"), torch.float32)
    std_b = _FakeGpuBuf((1, 24, 1, 1, 1), torch.device("cpu"), torch.float32)
    out_nat = up_nat._try_run_native(
        fake_in,
        ckpt_path=ckpt,
        run_dev=torch.device("cuda"),  # unindexed cuda -> must resolve to cuda:1!
        target_hw=(8, 8),
        norm_stats=(mean_b, std_b),
    )
    assert out_nat is not None
    assert created_dev_ids == [1]
    assert stream_devs == [torch.device("cuda", 1)]
    assert seen_run_streams == [999]


# ── P1-4: Auth source tracking & explicit fallback_endpoints=() preservation ──


def test_p1_4_auth_source_tracking_and_fallback_endpoints(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from quantfunc.core import config as qf_cfg
    from quantfunc.native._handle import wire_transport as wt

    monkeypatch.delenv("QUANTFUNC_API_KEY", raising=False)
    monkeypatch.delenv("QUANTFUNC_SERVER_URL", raising=False)
    monkeypatch.delenv("QF_SERVER_URL", raising=False)
    monkeypatch.delenv("QUANTFUNC_FALLBACK_ENDPOINTS", raising=False)
    monkeypatch.delenv("QUANTFUNC_CACHE_DIR", raising=False)

    # 1. AuthConfig distinguishes explicit fallback_endpoints=() from omitted
    a_default = qf_cfg.AuthConfig(api_key="qf_" + "1" * 64)
    a_empty = qf_cfg.AuthConfig(api_key="qf_" + "1" * 64, fallback_endpoints=())
    assert a_default._explicit_fallback_endpoints is None
    assert a_empty._explicit_fallback_endpoints == ()
    # dataclasses.replace, copy.deepcopy, and inspect.signature all work cleanly
    assert "fallback_endpoints" in inspect.signature(qf_cfg.AuthConfig).parameters
    assert copy.deepcopy(a_empty)._explicit_fallback_endpoints == ()
    assert dataclasses.replace(a_empty, server_url="https://example.invalid")._explicit_fallback_endpoints == ()
    assert dataclasses.replace(a_default, server_url="https://example.invalid")._explicit_fallback_endpoints is None

    # 2. Direct configure_native_auth records explicit source state & survives save_api_key/clear_api_key
    cfg_file = tmp_path / "default_cfg.json"
    monkeypatch.setattr(qf_cfg, "default_config_path", lambda: cfg_file)
    lib_direct = FakeQFLib(engine_version=(0, 0, 31))
    explicit_key = "qf_" + "a" * 64
    wt.configure_native_auth(
        lib_direct,
        api_key=explicit_key,
        server_url="https://custom-direct.quantfunc.example",
        fallback_endpoints=(),
    )
    st_direct = wt.get_lib_auth_state(lib_direct)
    assert st_direct is not None
    assert st_direct["explicit_api_key"] is True
    assert st_direct["explicit_server_url"] == "https://custom-direct.quantfunc.example"
    assert st_direct["explicit_fallback_endpoints"] == ()

    # save_api_key / clear_api_key MUST NOT overwrite explicit configure_native_auth state!
    other_key = "qf_" + "b" * 64
    qf_cfg.save_api_key(other_key, keyfile=cfg_file)
    assert lib_direct.auth_configs[-1]["api_key"] == explicit_key
    assert lib_direct.auth_configs[-1]["server_url"] == "https://custom-direct.quantfunc.example"
    qf_cfg.clear_api_key(keyfile=cfg_file)
    assert lib_direct.auth_configs[-1]["api_key"] == explicit_key

    # 3. sync_native_auth_config with AuthConfig(fallback_endpoints=()) never re-enables fallback relay
    lib_no_fb = FakeQFLib(engine_version=(0, 0, 31))
    qf_cfg.save_api_key(explicit_key, keyfile=cfg_file)
    auth_no_fb = qf_cfg.AuthConfig(api_key="", fallback_endpoints=())
    qf_cfg.sync_native_auth_config(lib_no_fb, auth_no_fb)
    assert lib_no_fb.auth_configs[-1]["fallback_endpoints"] == "[]"
    qf_cfg.save_api_key(other_key, keyfile=cfg_file)
    assert lib_no_fb.auth_configs[-1]["fallback_endpoints"] == "[]"
    qf_cfg.clear_api_key(keyfile=cfg_file)
    assert lib_no_fb.auth_configs[-1]["fallback_endpoints"] == "[]"

    # 4. Custom keyfile endpoints survive save_api_key/clear_api_key EVEN WHEN QUANTFUNC_API_KEY env var is set!
    custom_kf = tmp_path / "custom_keyfile.json"
    custom_cache = tmp_path / "custom_cache"
    custom_kf.write_text(
        json.dumps(
            {
                "api_key": "qf_" + "c" * 64,
                "server_url": "https://keyfile-custom.quantfunc.example",
                "cache_dir": str(custom_cache),
                "fallback_endpoints": ["https://kf-fb.quantfunc.example"],
            }
        ),
        encoding="utf-8",
    )
    env_key = "qf_" + "e" * 64
    monkeypatch.setenv("QUANTFUNC_API_KEY", env_key)
    resolved = qf_cfg.resolve_auth(keyfile=custom_kf)
    assert resolved.source == "env"
    assert resolved.server_url == "https://keyfile-custom.quantfunc.example"
    assert resolved._explicit_server_url == "https://keyfile-custom.quantfunc.example"
    assert resolved._explicit_fallback_endpoints == ("https://kf-fb.quantfunc.example",)

    lib_kf = FakeQFLib(engine_version=(0, 0, 31))
    qf_cfg.sync_native_auth_config(lib_kf, resolved)
    assert lib_kf.auth_configs[-1]["server_url"] == "https://keyfile-custom.quantfunc.example"
    assert lib_kf.auth_configs[-1]["fallback_endpoints"] == '["https://kf-fb.quantfunc.example"]'

    # Saving/clearing default config must NOT touch custom keyfile endpoints or env key!
    qf_cfg.save_api_key(other_key, keyfile=cfg_file)
    assert lib_kf.auth_configs[-1]["api_key"] == env_key
    assert lib_kf.auth_configs[-1]["server_url"] == "https://keyfile-custom.quantfunc.example"
    assert lib_kf.auth_configs[-1]["fallback_endpoints"] == '["https://kf-fb.quantfunc.example"]'
    qf_cfg.clear_api_key(keyfile=cfg_file)
    assert lib_kf.auth_configs[-1]["server_url"] == "https://keyfile-custom.quantfunc.example"


# ── P1-5: Shared sentinel cache rollback helper (no step_cache_diff_beta leak) ──


def test_p1_5_shared_cache_rollback_no_diff_beta_leak() -> None:
    from quantfunc.core import _pipe_hooks, _pipe_serving

    # Shared helper identity between _pipe_hooks and _pipe_serving
    assert _pipe_hooks._snapshot_cache_full is _pipe_serving._snapshot_cache_full
    assert _pipe_hooks._restore_cache_snapshot is _pipe_serving._restore_cache_snapshot

    class _GoodXfm:
        _is_quantfunc_transformer_base = True

        def __init__(self, *, has_beta: bool = True, init_beta: float = 0.0) -> None:
            self.step_cache = 0.05
            self.block_cache = 0.02
            if has_beta:
                self.step_cache_diff_beta = init_beta

        def set_cache(
            self,
            *,
            step_cache: float | None = None,
            block_cache: float | None = None,
            step_cache_diff_beta: float | None = None,
        ) -> None:
            if step_cache is not None:
                self.step_cache = float(step_cache)
            if block_cache is not None:
                self.block_cache = float(block_cache)
            if step_cache_diff_beta is not None:
                self.step_cache_diff_beta = float(step_cache_diff_beta)

    class _RejectXfm:
        _is_quantfunc_transformer_base = True
        step_cache = 0.0
        block_cache = 0.0
        step_cache_diff_beta = 0.0

        def set_cache(self, **_kwargs: Any) -> None:
            raise ValueError("second component rejected")

    # Positive (a): xfm1 has explicit initial step_cache_diff_beta=0.15 -> rolled back cleanly on xfm2 failure
    xfm1 = _GoodXfm(has_beta=True, init_beta=0.15)
    pipe = SimpleNamespace(transformer=xfm1, transformer_2=_RejectXfm())
    with pytest.raises(ValueError, match="second component rejected"):
        _pipe_hooks.apply_cache_on_pipe(pipe, step_cache=0.4, block_cache=0.3, step_cache_diff_beta=0.7)
    assert xfm1.step_cache == 0.05
    assert xfm1.block_cache == 0.02
    assert xfm1.step_cache_diff_beta == 0.15

    # Positive (b): xfm1 had NO step_cache_diff_beta attribute initially -> attribute deleted on rollback!
    xfm1_nobeta = _GoodXfm(has_beta=False)
    pipe2 = SimpleNamespace(transformer=xfm1_nobeta, transformer_2=_RejectXfm())
    with pytest.raises(ValueError, match="second component rejected"):
        _pipe_hooks.apply_cache_on_pipe(pipe2, step_cache=0.4, block_cache=0.3, step_cache_diff_beta=0.7)
    assert xfm1_nobeta.step_cache == 0.05
    assert xfm1_nobeta.block_cache == 0.02
    assert not hasattr(xfm1_nobeta, "step_cache_diff_beta")

    # Boundary: transformer whose set_cache does NOT accept step_cache_diff_beta rolls back without TypeError
    class _LegacySetCacheXfm:
        step_cache = 0.01
        block_cache = 0.02
        step_cache_diff_beta = 0.25

        def set_cache(self, *, step_cache: float | None = None, block_cache: float | None = None) -> None:
            if step_cache is not None:
                self.step_cache = float(step_cache)
            if block_cache is not None:
                self.block_cache = float(block_cache)

    legacy = _LegacySetCacheXfm()
    snap = _pipe_hooks._snapshot_cache_full(legacy)
    legacy.step_cache = 0.9
    legacy.step_cache_diff_beta = 0.8
    _pipe_hooks._restore_cache_snapshot(legacy, snap)
    assert legacy.step_cache == 0.01
    assert legacy.step_cache_diff_beta == 0.25


# ── P1-6: Parity across 14 DiT loaders, FastVAE, free_wm, C-API, PSSR preset, docs, example ──


def test_p1_6_parity_loaders_fastvae_free_wm_capi_pssr_docs_example(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import quantfunc
    from quantfunc.core import registry
    from quantfunc.models import base as base_mod
    from quantfunc.models import clip
    from quantfunc.models import vae as vae_mod
    from quantfunc.native import capi, loader
    from quantfunc.native._handle import (
        vae_audio_handle as vah,
        vsr_upscaler_handle as vuh,
        wire_transport as wt,
    )
    from quantfunc.pipelines import (
        _common,
        fibo2,
        flux2,
        flux3,
        ideogram46,
        krea2,
        ltx25,
        minimax_h3,
        minimax_h3_image,
        moss_image,
        qwen_image,
        qwenimage21,
        scail2,
        wan,
        zimage,
    )

    # 1. All 14 DiT load_*_pipeline expose the 6 canonical accel + VRAM kwargs
    required_loader_params = {
        "vram_budget_mb",
        "step_cache_diff_beta",
        "step_cache",
        "block_cache",
        "sol_config",
        "quality_enhance",
    }
    all_14_loaders = [
        fibo2.load_fibo2_pipeline,
        flux2.load_flux2_pipeline,
        flux3.load_flux3_pipeline,
        ideogram46.load_ideogram46_pipeline,
        krea2.load_krea2_pipeline,
        ltx25.load_ltx25_pipeline,
        minimax_h3.load_minimax_h3_pipeline,
        minimax_h3_image.load_minimax_h3_image_pipeline,
        moss_image.load_moss_image_pipeline,
        qwen_image.load_qwen_image_pipeline,
        qwenimage21.load_qwenimage21_pipeline,
        scail2.load_scail2_pipeline,
        wan.load_wan_pipeline,
        zimage.load_zimage_pipeline,
    ]
    assert len(all_14_loaders) == 14
    for fn in all_14_loaders:
        params = set(inspect.signature(fn).parameters)
        missing = required_loader_params - params
        assert not missing, f"{fn.__name__} missing canonical params: {missing}"

    # krea2 and qwenimage21 expose vae_path and reject passing both vae and vae_path
    assert "vae_path" in inspect.signature(krea2.load_krea2_pipeline).parameters
    assert "vae_path" in inspect.signature(qwenimage21.load_qwenimage21_pipeline).parameters
    with pytest.raises(ValueError, match="Cannot pass both 'vae' and 'vae_path'"):
        krea2.load_krea2_pipeline("dummy", vae=object(), vae_path="x.safetensors")
    with pytest.raises(ValueError, match="Cannot pass both 'vae' and 'vae_path'"):
        qwenimage21.load_qwenimage21_pipeline("dummy", vae=object(), vae_path="x.safetensors")

    # QuantFuncBaseTransformer.from_pretrained exposes & validates step_cache_diff_beta
    assert "step_cache_diff_beta" in inspect.signature(base_mod.QuantFuncBaseTransformer.from_pretrained).parameters
    dummy_ckpt = _write_mini_safetensors(tmp_path / "dummy_xfm.safetensors")
    for bad_beta in (-0.1, 1.5, True, float("nan")):
        with pytest.raises(ValueError, match="step_cache_diff_beta"):
            base_mod.QuantFuncBaseTransformer.from_pretrained(
                dummy_ckpt,
                arch="minimax_h3",
                lib=FakeQFLib(engine_version=(0, 0, 31)),
                step_cache_diff_beta=bad_beta,  # type: ignore[arg-type]
            )

    # krea2 / qwenimage21 / ltx25 / minimax_h3 / wan forward vram_budget_mb & step_cache_diff_beta
    seen_xfm_kw: list[dict[str, Any]] = []

    class _DummyPipeCls:
        @classmethod
        def from_pretrained(cls, *_a: Any, transformer: Any = None, vae: Any = None, transformer_2: Any = None, **_kw: Any) -> Any:
            return SimpleNamespace(transformer=transformer, transformer_2=transformer_2, vae=vae, scheduler=None)

    def _capture_from_pretrained(cls_self: Any, *_a: Any, **kw: Any) -> Any:
        seen_xfm_kw.append(dict(kw))
        return SimpleNamespace(dtype=torch.float32, device=torch.device("cpu"))

    monkeypatch.setattr(krea2.QuantFuncKrea2Transformer2DModel, "from_pretrained", classmethod(_capture_from_pretrained))
    monkeypatch.setattr(_common, "finalize_pipeline_load", lambda pipe, **_kw: pipe)
    monkeypatch.setattr(krea2, "finalize_pipeline_load", lambda pipe, **_kw: pipe)
    vae_st = _write_mini_safetensors(tmp_path / "test_vae.safetensors")
    native_vae_sentinel = object()
    monkeypatch.setattr(vae_mod, "load_vae", lambda path, *, backend="auto", **_kw: (native_vae_sentinel if backend == "native" else None))
    p_k2 = krea2.load_krea2_pipeline(
        "dummy_krea2",
        pipeline_cls=_DummyPipeCls,
        vram_budget_mb=4096,
        step_cache_diff_beta=0.35,
        step_cache=0.1,
        vae_path=vae_st,
        attach_hooks=False,
    )
    assert p_k2.vae is native_vae_sentinel
    assert seen_xfm_kw[-1]["vram_budget_mb"] == 4096
    assert seen_xfm_kw[-1]["step_cache_diff_beta"] == 0.35
    assert seen_xfm_kw[-1]["step_cache"] == 0.1

    # 2. load_optional_vae routes .safetensors via native load_vae first and falls back to Diffusers on error
    assert _common.load_optional_vae(vae_st, torch_dtype=torch.float16) is native_vae_sentinel
    monkeypatch.setattr(vae_mod, "load_vae", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("unsupported")))
    diffusers_vae_sentinel = object()
    fake_diffusers = SimpleNamespace(
        AutoencoderKL=SimpleNamespace(
            from_single_file=staticmethod(lambda _p, **_kw: diffusers_vae_sentinel),
            from_pretrained=staticmethod(lambda _p, **_kw: diffusers_vae_sentinel),
        )
    )
    real_import_module = _common.importlib.import_module
    monkeypatch.setattr(
        _common.importlib,
        "import_module",
        lambda name, package=None: fake_diffusers if name == "diffusers" else real_import_module(name, package),
    )
    assert _common.load_optional_vae(vae_st, torch_dtype=torch.float16, prefer_flux2=False) is diffusers_vae_sentinel
    with pytest.raises(FileNotFoundError):
        _common.load_optional_vae(tmp_path / "does_not_exist.safetensors", torch_dtype=torch.float16)

    # 3. _maybe_emit_free_wm_notice lives in wire_transport and is invoked by VAE, AudioVAE, Upscaler, FastClip
    assert wt._maybe_emit_free_wm_notice.__module__ == "quantfunc.native._handle.wire_transport"
    emitted_calls: list[Any] = []
    monkeypatch.setattr(wt, "_maybe_emit_free_wm_notice", lambda lib, **_kw: emitted_calls.append(lib) or True)

    class _FakeNativeCreateLib:
        def qf_version(self) -> bytes:
            return b"0.0.31"

        def qf_last_error(self) -> bytes:
            return b""

        def qf_vae_create(self, _params_ptr: Any, out_h: Any) -> int:
            out_h._obj.value = 11
            return 0

        def qf_vae_destroy(self, _h: Any) -> None:
            return None

        def qf_audio_vae_create(self, _params_ptr: Any, out_h: Any) -> int:
            out_h._obj.value = 22
            return 0

        def qf_audio_vae_destroy(self, _h: Any) -> None:
            return None

        def qf_upscaler_create(self, _params_ptr: Any, out_h: Any) -> int:
            out_h._obj.value = 33
            return 0

        def qf_upscaler_destroy(self, _h: Any) -> None:
            return None

    clib = _FakeNativeCreateLib()
    monkeypatch.setattr(vah, "has_native_vae_api", lambda _l: True)
    monkeypatch.setattr(vah, "bind_optional_audio_vae", lambda _l: True)
    monkeypatch.setattr(vuh, "bind_optional_upscaler", lambda _l: True)
    monkeypatch.setattr(vuh, "has_native_upscaler_api", lambda _l: True)

    vh = vah.NativeVaeHandle.create(clib, weights_path=vae_st)
    ah = vah.NativeAudioVaeHandle.create(clib, weights_path=vae_st)
    uh = vuh.NativeUpscalerHandle.create(clib, weights_path=vae_st)
    vh.destroy()
    ah.destroy()
    uh.destroy()
    assert len(emitted_calls) == 3

    # Also invoked by FastClipEncoder.__init__
    clip_lib = _FakeClipLib()
    with clip.FastClipEncoder(vae_st, lib=clip_lib):
        pass
    assert len(emitted_calls) == 4

    # 4. QF_DTYPE_FP4_E2M1_PACKED == 7 in capi and native
    assert capi.QF_DTYPE_FP4_E2M1_PACKED == 7
    assert quantfunc.native.QF_DTYPE_FP4_E2M1_PACKED == 7

    # 5. quantfunc/presets/pssr/preset.json aligned with PSSR config and never steals Wan 2.2 / SCAIL-2
    pssr_preset_path = REPO_ROOT / "quantfunc" / "presets" / "pssr" / "preset.json"
    assert pssr_preset_path.is_file()
    pssr_raw = json.loads(pssr_preset_path.read_text(encoding="utf-8"))
    pssr_meta = registry.PresetMetadata.from_file(pssr_preset_path)
    assert pssr_meta.arch == "pssr"
    assert pssr_meta.detect_priority == 5
    pcfg = pssr_raw["pssr_config"]
    assert pcfg["in_dim"] == 32
    assert pcfg["out_dim"] == 16
    assert pcfg["dim"] == 1536
    assert pcfg["ffn_dim"] == 8960
    assert pcfg["num_base_layers"] == 30
    assert pcfg["num_draft_layers"] == 10
    assert pcfg["flow_shift"] == 5.0
    assert pcfg["vae_arch"] == "wan21_causal3d"
    # Does NOT match Wan 2.2 A14B (has blocks.30.) or SCAIL-2 (has patch_embedding_pose./patch_embedding_mask.)
    assert not registry._preset_matches_tensor_keys(
        pssr_meta,
        ["patch_embedding.weight", "blocks.0.self_attn.q.weight", "time_embedding.0.weight", "blocks.30.self_attn.q.weight"],
    )
    assert not registry._preset_matches_tensor_keys(
        pssr_meta,
        ["patch_embedding.weight", "blocks.0.self_attn.q.weight", "time_embedding.0.weight", "patch_embedding_pose.weight"],
    )
    assert registry._preset_matches_tensor_keys(
        pssr_meta,
        ["patch_embedding.weight", "blocks.0.self_attn.q.weight", "time_embedding.0.weight"],
    )

    # 6. Docs parity assertions
    ckpt_doc = (REPO_ROOT / "docs" / "checkpoint-convert.md").read_text(encoding="utf-8")
    ckpt_cfg = json.loads((REPO_ROOT / "quantfunc" / "presets" / "checkpoint_convert.json").read_text(encoding="utf-8"))
    assert len(ckpt_cfg["families"]) == 18
    assert "Supported 8 Model Families" not in ckpt_doc
    assert "支持的 8 个模型家族" not in ckpt_doc
    for fam in ckpt_cfg["families"]:
        assert f"`{fam}`" in ckpt_doc, f"docs/checkpoint-convert.md missing target `{fam}`"

    for doc_rel in ("README.md", "README_zh.md", "docs/RUNTIME_DEPS_INSTALL.md"):
        txt = (REPO_ROOT / doc_rel).read_text(encoding="utf-8")
        assert "--version 0.0.28" not in txt, f"{doc_rel} still references stale --version 0.0.28"
        assert "--version 0.0.31" in txt, f"{doc_rel} missing --version 0.0.31"

    readme_en = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    readme_zh = (REPO_ROOT / "README_zh.md").read_text(encoding="utf-8")
    assert "14/14 `QuantFuncFastVAE`" in readme_en
    assert "14/14 `QuantFuncFastVAE`" in readme_zh
    assert "13/13 `QuantFuncFastVAE`" not in readme_en
    assert "13/13 `QuantFuncFastVAE`" not in readme_zh

    # 7. Example CLI test: examples/kandinsky_vsr_video_upscale.py --input and --no-audio forwarding
    ex_path = REPO_ROOT / "examples" / "kandinsky_vsr_video_upscale.py"
    spec = importlib.util.spec_from_file_location("_kandinsky_vsr_example_cli", ex_path)
    assert spec is not None and spec.loader is not None
    ex_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ex_mod)

    cli_calls: list[dict[str, Any]] = []
    closed_count = 0

    class _FakeCliPipe:
        vsr_config = {"target_fps": 24.0}

        def upscale_video(self, src: str, dst: str, **kw: Any) -> None:
            cli_calls.append({"src": src, "dst": dst, **kw})

        def close(self) -> None:
            nonlocal closed_count
            closed_count += 1

    monkeypatch.setattr(ex_mod, "load_kandinsky_vsr_pipeline", lambda *_a, **_kw: _FakeCliPipe())
    ex_mod.main(["--dit-path", "dit.st", "--vae-path", "vae.st", "--input", "in.mp4", "--output", "out1.mp4"])
    ex_mod.main(["--dit-path", "dit.st", "--vae-path", "vae.st", "--input", "in.mp4", "--no-audio", "--output", "out2.mp4"])
    assert len(cli_calls) == 2
    assert cli_calls[0]["src"] == "in.mp4" and cli_calls[0]["dst"] == "out1.mp4"
    assert cli_calls[0]["preserve_audio"] is True
    assert cli_calls[1]["src"] == "in.mp4" and cli_calls[1]["dst"] == "out2.mp4"
    assert cli_calls[1]["preserve_audio"] is False
    assert closed_count == 2


# ══════════════════════════════════════════════════════════════════════════════
# Round 2 CR Hardening & Mutation-Killing Tests (C.2 .. C.10)
# ══════════════════════════════════════════════════════════════════════════════


def test_r2_c2_vsr_raw_capi_hoist_dimgrowth_reuse_false_busy_headroom_and_reload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import quantfunc
    from quantfunc.models import kandinsky_sr as mksr
    from quantfunc.models import vsr as mvsr
    from quantfunc.native import capi

    monkeypatch.setattr(mvsr, "bind_vsr_capi", lambda _lib: True)
    monkeypatch.setattr(mvsr._loader, "has_native_vae_api", lambda _lib: True)

    vsr_lib = FakeQFLib(engine_version=(0, 0, 31))
    vsr_lib.qf_vae_create = lambda *_a, **_kw: 0
    vsr_lib.qf_default_step_vsr_params = lambda: mvsr.QFStepVsrParams()
    vsr_lib.qf_default_vae_decode_cond_params = lambda: mvsr.QFVaeDecodeCondParams()
    vsr_lib.qf_vae_decode_cond = lambda *_a, **_kw: 0
    vsr_lib.qf_vae_decode = lambda *_a, **_kw: 0

    # 1. Verify dead parameters low_vram_mode / hoist_flashvsr_low_vram are removed from vsr_session_scope
    scope_sig = inspect.signature(mvsr.vsr_session_scope)
    assert "low_vram_mode" not in scope_sig.parameters
    assert "hoist_flashvsr_low_vram" not in scope_sig.parameters

    # 2. Raw C-API (use_handle_api=False) multi-tile hoist + non-QF_OK session_end propagation
    raw_events: list[tuple[str, Any]] = []
    sess_counter = [100]
    end_rc = [capi.QF_OK]

    def _raw_begin(_xfm_ptr: Any, bpx_ptr: Any, out_ptr: Any) -> int:
        bpx = bpx_ptr._obj
        sess_counter[0] += 1
        out_ptr._obj.value = sess_counter[0]
        raw_events.append(("begin", int(bpx.width), int(bpx.height), int(bpx.num_steps)))
        return capi.QF_OK

    def _raw_step(sess_ptr: Any, sp_ptr: Any) -> int:
        sp = sp_ptr._obj
        raw_events.append(("step", int(sess_ptr.value), int(sp.base.step_index), int(sp.base.total_steps)))
        return capi.QF_OK

    def _raw_end(sess_ptr: Any) -> int:
        raw_events.append(("end", int(sess_ptr.value)))
        return end_rc[0]

    vsr_lib.qf_xfm_session_begin = _raw_begin
    vsr_lib.qf_xfm_step_vsr = _raw_step
    vsr_lib.qf_xfm_session_end = _raw_end
    raw_xfm = SimpleNamespace(xfm=ctypes.c_void_p(55), device_id=0)
    raw_vae = SimpleNamespace(vae=ctypes.c_void_p(66), device_id=0)
    tile32 = torch.zeros((1, 32, 32, 3), dtype=torch.float32)

    with mvsr.vsr_session_scope(max_tile_w=32, max_tile_h=32):
        for i in range(3):
            mvsr.execute_native_vsr_step(
                vsr_lib,
                xfm_ctx=raw_xfm,
                vae_ctx=raw_vae,
                tile_rgb=tile32,
                out_h=32,
                out_w=32,
                sigma=1.0,
                seed=7,
                arch="seedvr2",
                tile_index=i,
                total_tiles=3,
                torch_mod=torch,
            )
    assert [e[0] for e in raw_events] == ["begin", "step", "step", "step", "end"]
    assert [(e[2], e[3]) for e in raw_events if e[0] == "step"] == [(0, 3), (1, 3), (2, 3)]

    # Raw C-API non-QF_OK session_end MUST propagate on scope exit
    end_rc[0] = capi.QF_ERR_BUSY
    with pytest.raises(RuntimeError, match="qf_xfm_session_end failed"):
        with mvsr.vsr_session_scope(max_tile_w=32, max_tile_h=32):
            mvsr.execute_native_vsr_step(
                vsr_lib,
                xfm_ctx=raw_xfm,
                vae_ctx=raw_vae,
                tile_rgb=tile32,
                out_h=32,
                out_w=32,
                sigma=1.0,
                seed=7,
                arch="seedvr2",
                torch_mod=torch,
            )
    end_rc[0] = capi.QF_OK

    # 3. Handle-API: dim-growth (32x32 -> 64x64), external session close mid-scope, reuse_key switch,
    #    explicit reuse_session=False inside scope, and low-VRAM Tile 1 VAE headroom reclaim!
    xfm_h, vae_h, h_events = _make_fake_vsr_handles()
    headroom_calls: list[dict[str, Any]] = []
    orig_headroom = mvsr.ensure_stage_cuda_headroom

    def _spy_headroom(lib: Any, **kw: Any) -> bool:
        headroom_calls.append(dict(kw))
        return orig_headroom(lib, **kw)

    monkeypatch.setattr(mvsr, "ensure_stage_cuda_headroom", _spy_headroom)
    tile64 = torch.zeros((1, 64, 64, 3), dtype=torch.float32)

    with mvsr.vsr_session_scope(max_tile_w=32, max_tile_h=32):
        # Tile 0: opens 32x32
        mvsr.execute_native_vsr_step(
            vsr_lib, xfm_ctx=xfm_h, vae_ctx=vae_h, tile_rgb=tile32, out_h=32, out_w=32,
            sigma=1.0, seed=7, arch="seedvr2", tile_index=0, total_tiles=4, torch_mod=torch,
        )
        # Tile 1: same 32x32 -> hoist hit! STILL runs ensure_stage_cuda_headroom for peer vae_ctx!
        mvsr.execute_native_vsr_step(
            vsr_lib, xfm_ctx=xfm_h, vae_ctx=vae_h, tile_rgb=tile32, out_h=32, out_w=32,
            sigma=1.0, seed=7, arch="seedvr2", tile_index=1, total_tiles=4, torch_mod=torch,
        )
        assert len([e for e in h_events if e["op"] == "session_begin"]) == 1
        assert len(headroom_calls) == 2, "Tile 1 hoisted hit MUST still reclaim peer VAE headroom!"
        assert headroom_calls[1]["peer_handles"] == (("vae", vae_h),)

        # Tile 2: dim grows to 64x64 (> active_sess_w=32) -> MUST reopen session at 64x64!
        mvsr.execute_native_vsr_step(
            vsr_lib, xfm_ctx=xfm_h, vae_ctx=vae_h, tile_rgb=tile64, out_h=64, out_w=64,
            sigma=1.0, seed=7, arch="seedvr2", tile_index=2, total_tiles=4, torch_mod=torch,
        )
        begins_now = [e for e in h_events if e["op"] == "session_begin"]
        assert len(begins_now) == 2
        assert begins_now[-1]["args"][0] == 64 and begins_now[-1]["args"][1] == 64

        # Simulate external close of current_session mid-scope -> MUST detect & reopen cleanly!
        xfm_h.current_session = None
        mvsr.execute_native_vsr_step(
            vsr_lib, xfm_ctx=xfm_h, vae_ctx=vae_h, tile_rgb=tile32, out_h=32, out_w=32,
            sigma=1.0, seed=7, arch="seedvr2", tile_index=3, total_tiles=4, torch_mod=torch,
        )
        assert len([e for e in h_events if e["op"] == "session_begin"]) == 3

        # Explicit reuse_session=False inside vsr_session_scope -> MUST close hoisted & run standalone!
        mvsr.execute_native_vsr_step(
            vsr_lib, xfm_ctx=xfm_h, vae_ctx=vae_h, tile_rgb=tile32, out_h=32, out_w=32,
            sigma=1.0, seed=7, arch="seedvr2", tile_index=0, total_tiles=1, reuse_session=False, torch_mod=torch,
        )
        assert len([e for e in h_events if e["op"] == "session_begin"]) == 4
        assert xfm_h.current_session is None

    # 4. end_session_if_open() returning (True, False) (QF_ERR_BUSY) MUST propagate in BOTH vsr & kandinsky_sr
    xfm_busy, vae_busy, _ = _make_fake_vsr_handles()
    xfm_busy.end_session_if_open = lambda: (True, False)  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="Failed to end active VSR DiT session"):
        with mvsr.vsr_session_scope(max_tile_w=32, max_tile_h=32):
            mvsr.execute_native_vsr_step(
                vsr_lib, xfm_ctx=xfm_busy, vae_ctx=vae_busy, tile_rgb=tile32, out_h=32, out_w=32,
                sigma=1.0, seed=7, arch="seedvr2", torch_mod=torch,
            )
    with pytest.raises(RuntimeError, match="Failed to end active VSR DiT session"):
        mvsr.execute_native_vsr_step(
            vsr_lib, xfm_ctx=xfm_busy, vae_ctx=vae_busy, tile_rgb=tile32, out_h=32, out_w=32,
            sigma=1.0, seed=7, arch="seedvr2", reuse_session=False, torch_mod=torch,
        )

    # Kandinsky ImageSR end_dit_session (True, False) propagation
    img_m = object.__new__(mksr.QuantFuncKandinskyImageSRTransformer)
    img_m._lib = vsr_lib
    img_m._xfm_ctx = SimpleNamespace(end_session_if_open=lambda: (True, False))
    with pytest.raises(RuntimeError, match="Failed to end active Kandinsky ImageSR DiT session"):
        img_m.end_dit_session()

    # 5. QuantFuncVsrRuntime reload after transformer.unload_vram(release_all) AND global unload_vram(release_all=True)
    dit_s = _write_mini_safetensors(
        tmp_path / "seedvr2_r2.safetensors",
        {
            "vid_in.proj.weight": ("F32", [4, 4]),
            "txt_in.weight": ("F32", [4, 4]),
            "vid_out.proj.weight": ("F32", [4, 4]),
            "positive_conditioning": ("F32", [4, 4]),
        },
    )
    vae_s = _write_mini_safetensors(tmp_path / "seedvr2_r2_vae.safetensors")
    created_xfms: list[Any] = []
    created_vaes: list[Any] = []

    class _TrackedCtx:
        def __init__(self, kind: str) -> None:
            self.kind = kind
            self.device_id = 0
            self.current_session: Any = None
            if kind == "xfm":
                self.xfm = ctypes.c_void_p(len(created_xfms) + 1)
            else:
                self.vae = ctypes.c_void_p(len(created_vaes) + 1)

        def destroy(self) -> None:
            if self.kind == "xfm":
                self.xfm = None
            else:
                self.vae = None

        def session_begin(self, *_a: Any, **_kw: Any) -> Any:
            self.current_session = object()
            return self.current_session

        def step_vsr(self, *_a: Any, **_kw: Any) -> None:
            pass

        def end_session_if_open(self) -> tuple[bool, bool]:
            was = self.current_session is not None
            self.current_session = None
            return (was, True)

        def new_decode_params(self) -> Any:
            return capi.QFVaeDecodeParams()

        def decode(self, *_a: Any, **_kw: Any) -> None:
            pass

        def resident_vram_bytes(self) -> int:
            return 1024

    def _mk_xfm(*_a: Any, **_kw: Any) -> Any:
        c = _TrackedCtx("xfm")
        created_xfms.append(c)
        return c

    def _mk_vae(*_a: Any, **_kw: Any) -> Any:
        c = _TrackedCtx("vae")
        created_vaes.append(c)
        return c

    monkeypatch.setattr(mvsr._handle.QFEngineHandle, "create", classmethod(lambda _c, *a, **kw: _mk_xfm(*a, **kw)))
    monkeypatch.setattr(mvsr._handle.NativeVaeHandle, "create", classmethod(lambda _c, *a, **kw: _mk_vae(*a, **kw)))

    seed_m = mvsr.QuantFuncSeedVR2Transformer(dit_path=str(dit_s), vae_path=str(vae_s), lib=vsr_lib)
    rt = mvsr.QuantFuncVsrRuntime(transformer=seed_m, explicit_lib=vsr_lib)
    assert len(created_xfms) == 1 and len(created_vaes) == 1

    # Local release_all -> runtime transparently recreates
    seed_m.unload_vram(mode="release_all")
    assert seed_m._xfm_ctx is None and seed_m._vae_ctx is None
    rt.run_native_vsr_tile(arch="seedvr2", tile_rgb=tile32, out_h=32, out_w=32, sigma=1.0, seed=1, torch_mod=torch)
    assert len(created_xfms) == 2 and len(created_vaes) == 2

    # Simulated global release_all destroying live handles directly (without setting _released_for_reload)
    seed_m._released_for_reload = False
    seed_m._xfm_ctx.destroy()
    seed_m._vae_ctx.destroy()
    assert seed_m._xfm_ctx.xfm is None and seed_m._vae_ctx.vae is None
    rt.run_native_vsr_tile(arch="seedvr2", tile_rgb=tile32, out_h=32, out_w=32, sigma=1.0, seed=2, torch_mod=torch)
    assert len(created_xfms) == 3 and len(created_vaes) == 3

    # Explicit close() MUST refuse to reopen!
    seed_m.close()
    with pytest.raises(RuntimeError, match="not initialized"):
        rt.run_native_vsr_tile(arch="seedvr2", tile_rgb=tile32, out_h=32, out_w=32, sigma=1.0, seed=3, torch_mod=torch)


def test_r2_c3_clip_header_cache_64_to_65_eviction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from quantfunc.models import clip as mclip

    mclip.clear_clip_header_cache()
    assert mclip._CLIP_HEADER_CACHE_MAX_ENTRIES == 64

    sniff_calls: list[str] = []
    orig_sniff = mclip.sniff_safetensors_header

    def _spy_sniff(path: Any, **kw: Any) -> dict[str, Any]:
        sniff_calls.append(str(path))
        return orig_sniff(path, **kw)

    monkeypatch.setattr(mclip, "sniff_safetensors_header", _spy_sniff)

    files = [
        _write_mini_safetensors(tmp_path / f"clip_hdr_{i:02d}.safetensors", {"layers.0.weight": ("BF16", [2, 2])})
        for i in range(65)
    ]
    for fp in files[:64]:
        mclip._inspect_clip_header_for_attn(str(fp))
    assert len(mclip._CLIP_HEADER_CACHE) == 64
    assert len(sniff_calls) == 64

    # Cache hit on file 0 BEFORE 65th insert
    mclip._inspect_clip_header_for_attn(str(files[0]))
    assert len(sniff_calls) == 64

    # Touch file 1..63 so file 1 becomes oldest? Wait: file 0 was just moved to MRU, so file 1 is LRU!
    # Insert 65th file -> evicts LRU (file 1), keeping exact cap 64!
    mclip._inspect_clip_header_for_attn(str(files[64]))
    assert len(mclip._CLIP_HEADER_CACHE) == 64
    assert len(sniff_calls) == 65

    # File 0 is still cached (MRU); File 1 was evicted and MUST re-read header (kills 64->65 mutation!)
    mclip._inspect_clip_header_for_attn(str(files[0]))
    assert len(sniff_calls) == 65
    mclip._inspect_clip_header_for_attn(str(files[1]))
    assert len(sniff_calls) == 66
    mclip.clear_clip_header_cache()


def test_r2_c4_load_optional_vae_real_quantfunc_vae_zimage_flux2_diffusers_and_auth_reraise(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from quantfunc.models import vae as mvae
    from quantfunc.native.errors import AuthError, OutOfMemoryError, UnsupportedError
    from quantfunc.pipelines import _common as pcommon
    from quantfunc.pipelines import fibo2, flux2, flux3, ideogram46, moss_image, zimage

    # Build a real 16ch Z-Image / FLUX.1 single-file safetensors (no quant_conv / post_quant_conv)
    zimg_vae_file = _write_mini_safetensors(
        tmp_path / "zimage_ae.safetensors",
        {
            "encoder.conv_in.weight": ("BF16", [128, 3, 3, 3]),
            "encoder.conv_out.weight": ("BF16", [32, 512, 3, 3]),
            "decoder.conv_in.weight": ("BF16", [512, 16, 3, 3]),
            "decoder.conv_out.weight": ("BF16", [3, 128, 3, 3]),
        },
    )

    def _make_real_qf_vae(
        *,
        arch: str = "flux1_kl2d",
        family: str = "kl_2d",
        latent_channels: int = 16,
        spatial_ratio: int = 8,
        patch_size: int = 1,
        has_bn: bool = False,
        scaling_factor: float = 1.0,
        shift_factor: float = 0.0,
        sample_size: int | None = None,
    ) -> mvae.QuantFuncVAE:
        info = mvae.FastVAECheckpointInfo(
            path=str(zimg_vae_file),
            arch=arch,
            family=family,
            key_style="ldm",
            quant="dense",
            latent_channels=latent_channels,
            in_channels=3,
            out_channels=3,
            spatial_compression_ratio=spatial_ratio,
            temporal_compression_ratio=1,
            patch_size=patch_size,
            temporal_kernel=1,
            latent_dim=4,
            is_video=False,
            truncates_unaligned_video_frames=False,
            pad_channel_value=None,
            has_encoder=True,
            has_quant_conv=False,
            has_post_quant_conv=False,
            has_bn=has_bn,
            checkpoint_dtype="bf16",
        )
        fake_nh = SimpleNamespace(
            vae=None,
            lib=FakeQFLib(engine_version=(0, 0, 31)),
            device_id=1,
            materialized=False,
            destroy=lambda: None,
        )
        return mvae.QuantFuncVAE(
            info,
            native_handle=fake_nh,  # type: ignore[arg-type]
            compute_dtype=torch.bfloat16,
            device=torch.device("cpu"),
            scaling_factor=scaling_factor,
            shift_factor=shift_factor,
            sample_size=sample_size,
        )

    # 1. Z-Image single-file overrides MUST forward scaling_factor=0.3611, shift_factor=0.1159, sample_size=1024
    captured_native_kw: list[dict[str, Any]] = []

    def _real_style_load_vae(vp: Any, **kw: Any) -> mvae.QuantFuncVAE:
        captured_native_kw.append({"path": str(vp), **kw})
        return _make_real_qf_vae(
            scaling_factor=float(kw.get("scaling_factor", 1.0)),
            shift_factor=float(kw.get("shift_factor", 0.0)),
            sample_size=kw.get("sample_size"),
        )

    monkeypatch.setattr(mvae, "load_vae", _real_style_load_vae)
    z_vae = pcommon.load_optional_vae(
        zimg_vae_file,
        torch_dtype=torch.bfloat16,
        prefer_flux2=False,
        label="Z-Image VAE",
        single_file_config_overrides={"scaling_factor": 0.3611, "shift_factor": 0.1159, "sample_size": 1024},
        parallel={"devices": [1]},
        devices=[1],
        license_path="/tmp/lic.json",
        vram_budget_mb=4096,
    )
    assert isinstance(z_vae, mvae.QuantFuncVAE)
    assert captured_native_kw[-1]["scaling_factor"] == pytest.approx(0.3611)
    assert captured_native_kw[-1]["shift_factor"] == pytest.approx(0.1159)
    assert captured_native_kw[-1]["sample_size"] == 1024
    assert captured_native_kw[-1]["devices"] == [1]
    assert captured_native_kw[-1]["license_path"] == "/tmp/lic.json"
    assert captured_native_kw[-1]["vram_budget_mb"] == 4096
    assert z_vae.config.scaling_factor == pytest.approx(0.3611)
    assert z_vae.config.shift_factor == pytest.approx(0.1159)
    assert z_vae.config.sample_size == 1024
    # Diffusers FluxPipeline / QwenImagePipeline compat: block_out_channels derives exact vae_scale_factor=8!
    assert list(z_vae.config.block_out_channels) == [128, 256, 512, 512]
    assert (1 << (len(z_vae.config.block_out_channels) - 1)) == 8

    # Verify decode_zimage_latent actually uses 0.3611 / 0.1159 (no 2.77x corruption!)
    seen_decode_in: list[torch.Tensor] = []
    monkeypatch.setattr(
        z_vae,
        "decode",
        lambda z, **_kw: (seen_decode_in.append(z.detach().clone()), mvae.DecoderOutput(sample=torch.zeros((1, 3, 16, 16))))[1],
    )
    z_pipe = SimpleNamespace(vae=z_vae)
    z_in = torch.ones((1, 16, 2, 2), dtype=torch.float32) * 0.3611
    zimage.decode_zimage_latent(z_pipe, z_in)
    # (0.3611 / 0.3611) + 0.1159 == 1.1159
    assert torch.allclose(seen_decode_in[0].float(), torch.full_like(z_in, 1.1159), atol=1e-2)

    # 2. Sibling config.json takes precedence over single_file_config_overrides
    sib_dir = tmp_path / "with_sibling_cfg"
    sib_dir.mkdir()
    sib_vae = _write_mini_safetensors(
        sib_dir / "ae.safetensors",
        {"encoder.conv_out.weight": ("BF16", [32, 512, 3, 3])},
    )
    (sib_dir / "config.json").write_text(json.dumps({"scaling_factor": 0.5}), encoding="utf-8")
    pcommon.load_optional_vae(
        sib_vae,
        torch_dtype=torch.bfloat16,
        prefer_flux2=False,
        single_file_config_overrides={"scaling_factor": 0.3611, "shift_factor": 0.1159, "sample_size": 1024},
    )
    assert "scaling_factor" not in captured_native_kw[-1]
    assert captured_native_kw[-1]["shift_factor"] == pytest.approx(0.1159)

    # 3. Flux.2-BN QuantFuncVAE contract across all 5 Flux2-BN pipelines: NO .bn, NO double patchify/unpatchify!
    f2_vae = _make_real_qf_vae(
        arch="flux2_kl2d",
        latent_channels=128,
        spatial_ratio=16,
        patch_size=2,
        has_bn=True,
    )
    assert not hasattr(f2_vae, "bn")
    assert pcommon.vae_bn_stats(f2_vae) is None
    assert (1 << (len(f2_vae.config.block_out_channels) - 1)) == 8
    f2_decoded: list[tuple[int, ...]] = []
    monkeypatch.setattr(
        f2_vae,
        "decode",
        lambda z, **_kw: (f2_decoded.append(tuple(z.shape)), mvae.DecoderOutput(sample=torch.zeros((1, 3, 32, 32))))[1],
    )
    f2_lat = torch.zeros((1, 128, 2, 2), dtype=torch.bfloat16)
    f2_pipe_ns = SimpleNamespace(vae=f2_vae, transformer=SimpleNamespace(dtype=torch.bfloat16))
    flux2.decode_flux2_latent(f2_pipe_ns, f2_lat)
    flux3.decode_flux3_latent(f2_pipe_ns, f2_lat)
    fibo2.decode_fibo2_latent(f2_pipe_ns, f2_lat)
    ideogram46.decode_ideogram46_latent(f2_pipe_ns, f2_lat)
    moss_image.decode_moss_image_latent(f2_pipe_ns, f2_lat)
    # Every single one passes [1, 128, 2, 2] directly to QuantFuncVAE.decode (never double-unpatchified to 32ch!)
    assert f2_decoded == [(1, 128, 2, 2)] * 5

    # 4. AuthError / OutOfMemoryError / ValueError MUST NOT fall back silently to Diffusers!
    diffusers_touched = [False]

    class _BoomDiffusers:
        class AutoencoderKL:
            @classmethod
            def from_single_file(cls, *_a: Any, **_kw: Any) -> Any:
                diffusers_touched[0] = True
                return SimpleNamespace(kind="diffusers")

    orig_import = pcommon.importlib.import_module
    monkeypatch.setattr(
        pcommon.importlib,
        "import_module",
        lambda name: _BoomDiffusers if name == "diffusers" else orig_import(name),
    )

    for exc_to_raise in (AuthError("invalid API key"), OutOfMemoryError("oom"), ValueError("invalid license_path")):
        monkeypatch.setattr(mvae, "load_vae", lambda *_a, _e=exc_to_raise, **_kw: (_ for _ in ()).throw(_e))
        with pytest.raises(type(exc_to_raise)):
            pcommon.load_optional_vae(zimg_vae_file, torch_dtype=torch.bfloat16, prefer_flux2=False)
        assert diffusers_touched[0] is False

    # UnsupportedError DOES fall back cleanly to Diffusers
    monkeypatch.setattr(mvae, "load_vae", lambda *_a, **_kw: (_ for _ in ()).throw(UnsupportedError("cpu")))
    fb_vae = pcommon.load_optional_vae(zimg_vae_file, torch_dtype=torch.bfloat16, prefer_flux2=False)
    assert fb_vae.kind == "diffusers" and diffusers_touched[0] is True


def test_r2_c5_all_14_dit_loaders_forwarded_kwargs_and_preinjected_vram_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from quantfunc.models import (
        fibo2 as mfibo2,
        flux2 as mflux2,
        flux3 as mflux3,
        ideogram46 as mideo,
        krea2 as mkrea2,
        ltx25 as mltx25,
        minimax_h3 as mh3,
        minimax_h3_image as mh3i,
        moss_image as mmoss,
        qwen_image as mqimg,
        qwenimage21 as mq21,
        scail2 as mscail2,
        wan as mwan,
        zimage as mzimg,
    )
    from quantfunc.pipelines import (
        _common as pcommon,
        fibo2 as pfibo2,
        flux2 as pflux2,
        flux3 as pflux3,
        ideogram46 as pideo,
        krea2 as pkrea2,
        ltx25 as pltx25,
        minimax_h3 as ph3,
        minimax_h3_image as ph3i,
        moss_image as pmoss,
        qwen_image as pqimg,
        qwenimage21 as pq21,
        scail2 as pscail2,
        wan as pwan,
        zimage as pzimg,
    )

    dummy_ckpt = _write_mini_safetensors(tmp_path / "dummy_dit.safetensors")
    dummy_ckpt2 = _write_mini_safetensors(tmp_path / "dummy_dit2.safetensors")

    class _StubPipe:
        def __init__(self, **kw: Any) -> None:
            self.kw = kw
            self.transformer = kw.get("transformer")

        @classmethod
        def from_pretrained(cls, _path: Any, **kw: Any) -> Any:
            return cls(**kw)

    loaders_14: list[tuple[str, Any, Any, dict[str, Any]]] = [
        ("flux2", pflux2.load_flux2_pipeline, mflux2.QuantFuncFlux2Transformer2DModel, {"pipeline_cls": _StubPipe}),
        ("flux3", pflux3.load_flux3_pipeline, mflux3.QuantFuncFlux3Transformer2DModel, {"pipeline_cls": _StubPipe}),
        ("fibo2", pfibo2.load_fibo2_pipeline, mfibo2.QuantFuncFibo2Transformer, {"pipeline_cls": _StubPipe}),
        ("ideogram46", pideo.load_ideogram46_pipeline, mideo.QuantFuncIdeogram46Transformer2DModel, {"pipeline_cls": _StubPipe}),
        ("zimage", pzimg.load_zimage_pipeline, mzimg.QuantFuncZImageTransformer2DModel, {"pipeline_cls": _StubPipe}),
        ("moss_image", pmoss.load_moss_image_pipeline, mmoss.QuantFuncMOSSImageTransformer2DModel, {"pipeline_cls": _StubPipe}),
        ("minimax_h3_image", ph3i.load_minimax_h3_image_pipeline, mh3i.QuantFuncMiniMaxH3ImageTransformer2DModel, {"pipeline_cls": _StubPipe}),
        ("minimax_h3", ph3.load_minimax_h3_pipeline, mh3.QuantFuncMiniMaxH3Transformer3DModel, {"pipeline_cls": _StubPipe}),
        ("ltx25", pltx25.load_ltx25_pipeline, mltx25.QuantFuncLTX25Transformer3DModel, {"pipeline_cls": _StubPipe}),
        ("qwen_image", pqimg.load_qwen_image_pipeline, mqimg.QuantFuncQwenImageTransformer2DModel, {"pipeline_cls": _StubPipe}),
        ("qwenimage21", pq21.load_qwenimage21_pipeline, mq21.QuantFuncQwenImage21Transformer2DModel, {"pipeline_cls": _StubPipe}),
        ("krea2", pkrea2.load_krea2_pipeline, mkrea2.QuantFuncKrea2Transformer2DModel, {"pipeline_cls": _StubPipe}),
        ("wan", pwan.load_wan_pipeline, mwan.QuantFuncWanTransformer3DModel, {"pipeline_cls": _StubPipe, "transformer_2_path": str(dummy_ckpt2)}),
        ("scail2", pscail2.load_scail2_pipeline, mscail2.QuantFuncScail2Transformer3DModel, {"pipeline_cls": _StubPipe}),
    ]
    assert len(loaders_14) == 14

    for name, loader_fn, xfm_cls, extra_kw in loaders_14:
        seen_calls: list[dict[str, Any]] = []

        def _cap(_cls: Any, _path: Any, *, _sink: list[dict[str, Any]] = seen_calls, **kw: Any) -> Any:
            _sink.append(dict(kw))
            return SimpleNamespace(
                _is_quantfunc_transformer=True,
                device=torch.device("cpu"),
                dtype=torch.bfloat16,
                config=SimpleNamespace(),
            )

        monkeypatch.setattr(xfm_cls, "from_pretrained", classmethod(_cap))
        loader_fn(
            str(dummy_ckpt),
            vram_budget_mb=6144,
            step_cache=0.15,
            block_cache=0.1,
            step_cache_diff_beta=0.35,
            quality_enhance=True,
            attach_hooks=False,
            scheduler="keep",
            **extra_kw,
        )
        expected_calls = 2 if name == "wan" else 1
        assert len(seen_calls) == expected_calls, name
        for call in seen_calls:
            assert call["vram_budget_mb"] == 6144, f"{name} dropped vram_budget_mb!"
            assert call["step_cache"] == pytest.approx(0.15), name
            assert call["block_cache"] == pytest.approx(0.1), name
            assert call["step_cache_diff_beta"] == pytest.approx(0.35), name
            assert call["quality_enhance"] is True, name

    # Pre-injected transformer + non-zero vram_budget_mb validation
    pre_xfm_zero = SimpleNamespace(vram_budget_mb=0)
    with pytest.raises(ValueError, match="Cannot apply non-zero vram_budget_mb=4096"):
        pcommon.apply_loader_accel_options(pre_xfm_zero, vram_budget_mb=4096)

    pre_xfm_match = SimpleNamespace(vram_budget_mb=4096)
    pcommon.apply_loader_accel_options(pre_xfm_match, vram_budget_mb=4096)

    budget_applied: list[int] = []
    pre_xfm_setter = SimpleNamespace(set_vram_budget_mb=lambda mb: budget_applied.append(mb))
    pcommon.apply_loader_accel_options(pre_xfm_setter, vram_budget_mb=4096)
    assert budget_applied == [4096]


def test_r2_c6_pssr_detect_model_arch_end_to_end_and_spec_preset_equality(
    tmp_path: Path,
) -> None:
    from quantfunc.core import registry
    from quantfunc.models.pssr import PSSR_SPEC
    from quantfunc.pipelines.pssr import _AUTO_BYTES_PER_OUT_PX

    # 1. Real PSSR 30L safetensors header (no __metadata__.arch) MUST detect as 'pssr' under strict=False & True!
    pssr_file = _write_mini_safetensors(
        tmp_path / "pssr_30l.safetensors",
        {
            "patch_embedding.weight": ("BF16", [1536, 32, 1, 2, 2]),
            "blocks.0.self_attn.q.weight": ("BF16", [1536, 1536]),
            "time_embedding.0.weight": ("BF16", [1536, 256]),
            "head.modulation": ("BF16", [1, 2, 1536]),
        },
    )
    assert registry.detect_model_arch(pssr_file) == "pssr"
    assert registry.detect_model_arch(pssr_file, strict_header=True) == "pssr"

    # 2. Spoofed PSSR files MUST fail verification!
    pssr_spoof_flux = _write_mini_safetensors(
        tmp_path / "pssr_spoof_flux.safetensors",
        {"double_blocks.0.img_attn.qkv.weight": ("BF16", [4, 4])},
    )
    with pytest.raises(ValueError, match="failed verification"):
        registry.detect_model_arch(pssr_spoof_flux)

    pssr_spoof_wan14b = _write_mini_safetensors(
        tmp_path / "pssr_spoof_wan14b.safetensors",
        {
            "patch_embedding.weight": ("BF16", [4, 4]),
            "blocks.0.self_attn.q.weight": ("BF16", [4, 4]),
            "time_embedding.0.weight": ("BF16", [4, 4]),
            "blocks.30.self_attn.q.weight": ("BF16", [4, 4]),
        },
    )
    with pytest.raises(ValueError, match="failed verification"):
        registry.detect_model_arch(pssr_spoof_wan14b)

    pssr_conflict_meta = _write_mini_safetensors(
        tmp_path / "pssr_meta_conflict.safetensors",
        {
            "patch_embedding.weight": ("BF16", [4, 4]),
            "blocks.0.self_attn.q.weight": ("BF16", [4, 4]),
            "time_embedding.0.weight": ("BF16", [4, 4]),
        },
        metadata={"arch": "flashvsr"},
    )
    with pytest.raises(ValueError, match="failed verification"):
        registry.detect_model_arch(pssr_conflict_meta)

    # 3. Non-PSSR checkpoints still resolve to their exact architectures cleanly!
    wan14b_file = _write_mini_safetensors(
        tmp_path / "wan22_quantfunc_14b.safetensors",
        {
            "patch_embedding.weight": ("BF16", [4, 4]),
            "blocks.0.self_attn.q.weight": ("BF16", [4, 4]),
            "blocks.30.self_attn.q.weight": ("BF16", [4, 4]),
            "head.modulation": ("BF16", [4, 4]),
        },
    )
    assert registry.detect_model_arch(wan14b_file) == "wan"

    flashvsr_file = _write_mini_safetensors(
        tmp_path / "flashvsr_1.3b.safetensors",
        {
            "patch_embedding.weight": ("BF16", [4, 4]),
            "blocks.0.self_attn.q.weight": ("BF16", [4, 4]),
        },
    )
    assert registry.detect_model_arch(flashvsr_file) == "flashvsr"

    scail2_file = _write_mini_safetensors(
        tmp_path / "scail2_quantfunc_14b.safetensors",
        {
            "patch_embedding.weight": ("BF16", [4, 4]),
            "patch_embedding_pose.weight": ("BF16", [4, 4]),
            "patch_embedding_mask.weight": ("BF16", [4, 4]),
            "head.modulation": ("BF16", [4, 4]),
            "img_emb.proj.1.weight": ("BF16", [4, 4]),
            "blocks.0.cross_attn.k_img.weight": ("BF16", [4, 4]),
            "blocks.0.self_attn.q.weight": ("BF16", [4, 4]),
        },
    )
    assert registry.detect_model_arch(scail2_file) == "scail2"

    # 4. Single-source equality between PSSR_SPEC, pipelines/pssr.py, and presets/pssr/preset.json
    pssr_preset = json.loads((REPO_ROOT / "quantfunc" / "presets" / "pssr" / "preset.json").read_text(encoding="utf-8"))
    pcfg = pssr_preset["pssr_config"]
    assert pcfg["default_tile_size"] == PSSR_SPEC["default_tile_size"] == 1024
    assert pcfg["bytes_per_out_px"] == _AUTO_BYTES_PER_OUT_PX == 64
    assert tuple(pcfg["patch_size"]) == (PSSR_SPEC["patch_t"], PSSR_SPEC["patch_h"], PSSR_SPEC["patch_w"])
    for key, spec_val in PSSR_SPEC.items():
        if key in pcfg:
            actual = tuple(pcfg[key]) if isinstance(spec_val, tuple) else pcfg[key]
            assert actual == spec_val, f"PSSR preset drift on key {key!r}: {actual!r} != {spec_val!r}"


def test_r2_c7_scail2_hooks_disabled_step_index_and_default_steps_restore() -> None:
    from quantfunc.core.session import AutoSessionTracker
    from quantfunc.pipelines import scail2 as pscail2
    from quantfunc.sampling.lcm import FlowMatchLCMScheduler
    from quantfunc.sampling.res_multistep import FlowMatchResMultistepScheduler

    for sched_kind in ("lcm", "euler", "res_multistep"):
        if sched_kind == "lcm":
            sched: Any = FlowMatchLCMScheduler(num_train_timesteps=1000, shift=5.0)
        else:
            sched = FlowMatchResMultistepScheduler(num_train_timesteps=1000, shift=5.0, sampler_mode=sched_kind)

        recorded_steps: list[tuple[int, int]] = []

        class _TrackerHandle:
            current_session: Any = None

            def session_begin(self, *_a: Any, **_kw: Any) -> Any:
                self.current_session = object()
                return self.current_session

            def end_session_if_open(self) -> tuple[bool, bool]:
                was = self.current_session is not None
                self.current_session = None
                return (was, True)

        hdl = _TrackerHandle()
        tracker = AutoSessionTracker(hdl, default_steps=40)

        class _TrackerXfm:
            device = torch.device("cpu")
            dtype = torch.float32
            in_channels = 20
            out_channels = 16
            latent_channels = 16
            config = SimpleNamespace(in_channels=20, out_channels=16)

            def _spatial_scale(self) -> int:
                return 8

            def _temporal_scale(self) -> int:
                return 4

            def __init__(self) -> None:
                self._default_steps = 40
                self._staged_schedule = None
                self._sol_sigmas = None
                self._session_tracker = tracker

            def reset_request_state(self) -> None:
                pass

            def set_bound_scheduler(self, s: Any) -> None:
                self._session_tracker.set_bound_scheduler(s)

            def set_default_steps(self, n: int) -> None:
                self._default_steps = int(n)
                self._session_tracker.set_default_steps(int(n))

            def set_staged_schedule(self, s: Any) -> None:
                self._staged_schedule = s
                self._session_tracker.set_schedule(s)

            def set_sol_sigmas(self, sigs: Any) -> None:
                self._sol_sigmas = list(sigs) if sigs is not None else None

            def set_hook_step_cursor(self, idx: int) -> None:
                self._session_tracker.set_step_cursor(idx)

            def end_session_if_open(self) -> None:
                hdl.end_session_if_open()
                self._session_tracker.on_session_closed()

            def __call__(self, hidden: torch.Tensor, _ctx: Any, *, timestep: Any, **_kw: Any) -> Any:
                sig = float(timestep.item()) / 1000.0 if torch.is_tensor(timestep) else float(timestep) / 1000.0
                s_idx, s_tot, _ck = self._session_tracker.resolve_step_and_session(
                    sig,
                    geom_key=(1, 16, 1, 2, 2),
                    ctx_seq=4,
                    options={},
                    open_fn=lambda _n, _o: hdl.session_begin(),
                )
                recorded_steps.append((s_idx, s_tot))
                return SimpleNamespace(sample=torch.zeros_like(hidden))

        xfm = _TrackerXfm()
        pipe = pscail2.QuantFuncScail2Pipeline(transformer=xfm, scheduler=sched)
        # Test near-duplicate leading sigmas [1.0, 1.0 - 1e-9, 0.5, 0.0] with attach_hooks=False!
        out = pipe(
            prompt_embeds=torch.zeros((1, 4, 16), dtype=torch.float32),
            height=32,
            width=32,
            length=5,
            sigmas=[1.0, 1.0 - 1e-9, 0.5, 0.0],
            guidance_scale=1.0,
            output_type="latent",
            generator=torch.Generator().manual_seed(42),
        )
        assert out.frames.shape == (1, 16, 2, 4, 4)
        assert recorded_steps == [(0, 3), (1, 3), (2, 3)], f"{sched_kind} produced wrong step indices: {recorded_steps}"
        # Both transformer._default_steps AND tracker.default_steps MUST be restored to 40!
        assert xfm._default_steps == 40
        assert tracker.default_steps == 40
        assert xfm._staged_schedule is None
        assert tracker.staged_schedule is None


def test_r2_c8_global_release_all_kandinsky_reopen_close_upscaler_cross_gpu_and_sync_lib(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import quantfunc
    from quantfunc.models import kandinsky_sr as mksr
    from quantfunc.models import vsr as mvsr
    from quantfunc.native import capi, handle as nhandle

    monkeypatch.setattr(mvsr, "assert_kandinsky_sr_engine_version", lambda _lib: None)
    monkeypatch.setattr(mvsr._loader, "has_native_vae_api", lambda _lib: True)

    img_dit = _write_mini_safetensors(
        tmp_path / "kandinsky_imagesr_4b.safetensors",
        {
            "time_embed_table": ("F32", [26, 4]),
            "visual_embeddings.in_layer.weight": ("F32", [4, 4]),
            "out_layer.out_layer.weight": ("F32", [4, 4]),
            "blocks.0.self_attention.to_query.weight": ("F32", [4, 4]),
        },
    )
    vsr_dit = _write_mini_safetensors(
        tmp_path / "kandinsky_vsr_6b.safetensors",
        {
            "pooled_bias": ("F32", [4]),
            "visual_embeddings.in_layer.weight": ("F32", [4, 129]),
            "out_layer.out_layer.weight": ("F32", [640, 4]),
        },
    )
    fvae = _write_mini_safetensors(
        tmp_path / "flux_vae.safetensors",
        {
            "encoder.conv_in.weight": ("F32", [128, 3, 3, 3]),
            "encoder.conv_out.weight": ("F32", [32, 128, 3, 3]),
            "decoder.conv_in.weight": ("F32", [128, 16, 3, 3]),
            "decoder.conv_out.weight": ("F32", [3, 128, 3, 3]),
        },
    )
    kvae = _write_mini_safetensors(
        tmp_path / "kvae_3d.safetensors",
        {
            "encoder.conv_in.weight": ("F32", [128, 3, 3, 3, 3]),
            "encoder.conv_out.weight": ("F32", [128, 128, 3, 3, 3]),
            "decoder.conv_in.weight": ("F32", [128, 64, 3, 3, 3]),
            "decoder.conv_out.weight": ("F32", [3, 128, 3, 3, 3]),
            "decoder.up.0.norm.conv_y.weight": ("F32", [16, 16, 1, 1, 1]),
            "decoder.up.0.norm.conv_b.weight": ("F32", [16, 16, 1, 1, 1]),
        },
    )
    lu_file = _write_mini_safetensors(
        tmp_path / "kandinsky_lu.safetensors",
        {
            "x2_branch.input_proj.0.weight": ("F32", [64, 64, 3, 3, 3]),
            "mid_input_proj.0.weight": ("F32", [64, 64, 3, 3, 3]),
        },
    )

    fake_lib = FakeQFLib(engine_version=(0, 0, 31))
    fake_lib.qf_vae_create = lambda *_a, **_kw: 0
    fake_lib.qf_upscaler_create = lambda *_a, **_kw: 0
    created: dict[str, int] = {"xfm": 0, "vae": 0, "up": 0}
    live_objs: list[Any] = []

    class _LiveMockCtx:
        def __init__(self, kind: str, device_id: int = 0) -> None:
            self.kind = kind
            self.device_id = int(device_id)
            self.current_session: Any = None
            if kind == "xfm":
                self.xfm = ctypes.c_void_p(100 + created["xfm"])
            elif kind == "vae":
                self.vae = ctypes.c_void_p(200 + created["vae"])
            else:
                self.upscaler = ctypes.c_void_p(300 + created["up"])
            live_objs.append(self)

        def destroy(self) -> None:
            if self.kind == "xfm":
                self.xfm = None
            elif self.kind == "vae":
                self.vae = None
            else:
                self.upscaler = None

        def resident_vram_bytes(self) -> int:
            return 2048

        def unload_vram(self, _req: int = 0) -> int:
            return 0

        def new_encode_params(self) -> Any:
            return capi.QFVaeEncodeParams()

        def encode(self, *_a: Any, **_kw: Any) -> None:
            pass

        def new_decode_params(self) -> Any:
            return capi.QFVaeDecodeParams()

        def decode(self, *_a: Any, **_kw: Any) -> None:
            pass

        def session_begin(self, *_a: Any, **_kw: Any) -> Any:
            self.current_session = object()
            return self.current_session

        def step(self, *_a: Any, **_kw: Any) -> None:
            pass

        def session_end(self) -> None:
            self.current_session = None

        def end_session_if_open(self) -> tuple[bool, bool]:
            was = self.current_session is not None
            self.current_session = None
            return (was, True)

        def new_run_params(self) -> Any:
            return capi.QFUpscalerRunParams()

        def run(self, *_a: Any, **_kw: Any) -> None:
            pass

    monkeypatch.setattr(
        nhandle.QFEngineHandle,
        "create",
        classmethod(lambda _c, _l, **kw: (created.__setitem__("xfm", created["xfm"] + 1), _LiveMockCtx("xfm", kw.get("device_id", 0)))[1]),
    )
    monkeypatch.setattr(
        nhandle.NativeVaeHandle,
        "create",
        classmethod(lambda _c, _l, **kw: (created.__setitem__("vae", created["vae"] + 1), _LiveMockCtx("vae", kw.get("device_id", 0)))[1]),
    )
    monkeypatch.setattr(
        nhandle.NativeUpscalerHandle,
        "create",
        classmethod(lambda _c, _l, **kw: (created.__setitem__("up", created["up"] + 1), _LiveMockCtx("up", kw.get("device_id", 0)))[1]),
    )
    monkeypatch.setattr(
        "quantfunc.core.memory.iter_live_handles",
        lambda: list(live_objs),
    )

    # 1. Global quantfunc.unload_vram(release_all=True) destroys ImageSR + VideoSR handles -> Run 2 reopens transparently!
    img_m = mksr.QuantFuncKandinskyImageSRTransformer(dit_path=img_dit, vae_path=fvae, variant="base_4b", lib=fake_lib)
    vsr_m = mksr.QuantFuncKandinskyVideoSRTransformer(
        dit_path=vsr_dit,
        vae_path=kvae,
        latent_upscaler_path=lu_file,
        parallel_config={"devices": [1]},
        sm_probe=lambda _d: 89,
        device_count_probe=lambda: 2,
        lib=fake_lib,
    )
    assert created == {"xfm": 2, "vae": 2, "up": 1}

    quantfunc.unload_vram(release_all=True)
    assert img_m._xfm_ctx.xfm is None and img_m._vae_ctx.vae is None
    assert vsr_m._upscaler_ctx.upscaler is None

    # Run 2 transparently recreates destroyed handles!
    pix = torch.zeros((1, 1, 16, 16, 3), dtype=torch.float32)
    z_img = img_m.encode_image_latent(pix, torch_mod=torch)
    assert z_img.shape == (1, 16, 1, 2, 2)
    img_m.step_dit(z_img, timestep=0.5, torch_mod=torch)
    assert created["xfm"] == 3 and created["vae"] == 3

    z_vsr = torch.zeros((1, 64, 1, 2, 2), dtype=torch.float32)
    up_out = vsr_m.upscale_latent(z_vsr, scale=2, torch_mod=torch)
    assert up_out.shape == (1, 64, 1, 4, 4)
    assert created["up"] == 2

    # 2. Cross-GPU out_buf validation on Kandinsky VideoSR upscale_latent (upscaler pinned to device_id=1)
    fake_cuda0 = SimpleNamespace(
        ndim=5,
        shape=(1, 64, 1, 4, 4),
        dtype=torch.float32,
        device=torch.device("cuda", 0),
        is_contiguous=lambda: True,
        numel=lambda: 64 * 16,
        element_size=lambda: 4,
    )
    fake_torch_check = SimpleNamespace(
        Tensor=(torch.Tensor, type(fake_cuda0)),
        device=torch.device,
        cuda=SimpleNamespace(is_available=lambda: False),
        float32=torch.float32,
        float16=torch.float16,
        bfloat16=torch.bfloat16,
    )
    with pytest.raises(ValueError, match="mismatches native upscaler device cuda:1"):
        vsr_m.upscale_latent(z_vsr, scale=2, out_buf=fake_cuda0, torch_mod=fake_torch_check)

    # 3. sync_runtime_lib binds runtime.lib when _lib is None after release_all, and refuses after close()
    img_m.unload_vram(mode="release_all")
    img_m._lib = None
    img_m.sync_runtime_lib(SimpleNamespace(lib=fake_lib))
    assert img_m._lib is fake_lib

    # Explicit close() MUST stay closed (no reopen and no sync_runtime_lib!)
    img_m.close()
    img_m._lib = None
    img_m.sync_runtime_lib(SimpleNamespace(lib=fake_lib))
    assert img_m._lib is None
    with pytest.raises(RuntimeError, match="not initialized"):
        img_m.step_dit(z_img, timestep=0.5, torch_mod=torch)


def test_r2_c9_fast_clip_concurrency_unload_hit_bytecap_pooled_and_inputs_hashing(
    tmp_path: Path,
) -> None:
    import hashlib
    from quantfunc.models import clip as mclip
    from quantfunc.native import capi

    # 1. _hash_tensor_into rejects oversized tensor BEFORE calling .to(device="cpu")!
    class _SpyHugeTensor:
        def numel(self) -> int:
            return mclip._CLIP_EMBED_CACHE_MAX_BYTES + 1

        def element_size(self) -> int:
            return 1

        def detach(self) -> Any:
            raise AssertionError("_hash_tensor_into must check byte cap BEFORE .detach()/.to('cpu')!")

    assert mclip._hash_tensor_into(hashlib.sha256(), b"emb", _SpyHugeTensor(), max_bytes=mclip._CLIP_EMBED_CACHE_MAX_BYTES) is False

    # Build a mock FastClipEncoder with controllable qf_clip_encode callback
    w_file = _write_mini_safetensors(tmp_path / "fast_clip_r2.safetensors", {"layers.0.weight": ("BF16", [4, 4])})
    clip_lib = FakeQFLib(engine_version=(0, 0, 31))
    clip_lib._qf_mock_cpu = True
    encode_calls = [0]
    unload_calls = [0]
    on_encode_hook: list[Any] = [None]

    def _create(_w: Any, _cfg: Any, out_h: Any) -> int:
        out_h._obj.value = 909
        return capi.QF_OK

    def _get_info(_h: Any, info_p: Any) -> int:
        info = info_p._obj
        info.arch_id = capi.QF_CLIP_ARCH_QWEN3
        info.hidden_size = 8
        info.num_layers = 4
        info.vocab_size = 128
        info.max_seq_len = 64
        info.act_dtype_id = capi.QF_DTYPE_FP32
        return capi.QF_OK

    def _encode(_h: Any, params_p: Any) -> int:
        encode_calls[0] += 1
        p = params_p._obj
        # Write unique value per call so stale vs fresh entries are distinguishable!
        val = float(encode_calls[0])
        h_n = int(p.out_hidden_bytes) // 4
        arr = (ctypes.c_float * h_n).from_address(int(p.out_hidden_dev))
        for i in range(h_n):
            arr[i] = val
        if p.out_pooled_dev and p.out_pooled_bytes:
            p_n = int(p.out_pooled_bytes) // 4
            parr = (ctypes.c_float * p_n).from_address(int(p.out_pooled_dev))
            for i in range(p_n):
                parr[i] = val + 0.5
        if on_encode_hook[0] is not None:
            cb = on_encode_hook[0]
            on_encode_hook[0] = None
            cb()
        return capi.QF_OK

    def _unload(_h: Any, freed_p: Any) -> int:
        unload_calls[0] += 1
        freed_p._obj.value = 4096
        return capi.QF_OK

    clip_lib.qf_clip_probe = lambda *_a: capi.QF_OK
    clip_lib.qf_clip_create = _create
    clip_lib.qf_clip_destroy = lambda _h: capi.QF_OK
    clip_lib.qf_clip_get_info = _get_info
    clip_lib.qf_clip_encode = _encode
    clip_lib.qf_clip_unload_vram = _unload
    clip_lib.qf_clip_resident_vram_bytes = lambda _h, out_p: (setattr(out_p._obj, "value", 4096), capi.QF_OK)[1]
    clip_lib.qf_clip_set_runtime_options = lambda *_a: capi.QF_OK
    clip_lib.qf_clip_get_stats = lambda *_a: capi.QF_OK
    clip_lib.qf_clip_convert_checkpoint = lambda *_a: capi.QF_OK

    enc = mclip.FastClipEncoder(str(w_file), attention_backend="auto", lib=clip_lib)
    ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.int32)

    # 2. return_pooled=True cache hit + cache hit honors explicit unload_after_encode=True!
    h1, p1 = enc.encode(ids, return_pooled=True, output_fp32=True)
    assert encode_calls[0] == 1 and unload_calls[0] == 0
    h2, p2 = enc.encode(ids, return_pooled=True, output_fp32=True, unload_after_encode=True)
    assert encode_calls[0] == 1, "Expected cache hit on identical return_pooled=True call!"
    assert unload_calls[0] == 1, "Cache hit MUST honor explicit unload_after_encode=True!"
    assert torch.allclose(h1, h2) and torch.allclose(p1, p2)

    # 3. inputs_embeds, deepstack_embeds, position_ids, visual_pos_mask all distinguish cache keys
    emb_a = torch.zeros((1, 4, 8), dtype=torch.bfloat16)
    emb_b = torch.ones((1, 4, 8), dtype=torch.bfloat16)
    pos_a = torch.arange(4, dtype=torch.int32).view(1, 4)
    pos_b = torch.arange(4, dtype=torch.int32).view(1, 4) + 1
    vis_a = torch.tensor([[1, 0, 0, 0]], dtype=torch.uint8)
    vis_b = torch.tensor([[0, 1, 0, 0]], dtype=torch.uint8)
    ds_a = [torch.zeros((1, 8), dtype=torch.bfloat16)]
    ds_b = [torch.ones((1, 8), dtype=torch.bfloat16)]

    enc.encode(inputs_embeds=emb_a, position_ids=pos_a, visual_pos_mask=vis_a, deepstack_embeds=ds_a, output_fp32=True)
    c_base = encode_calls[0]
    # Exact repeat -> cache hit
    enc.encode(inputs_embeds=emb_a, position_ids=pos_a, visual_pos_mask=vis_a, deepstack_embeds=ds_a, output_fp32=True)
    assert encode_calls[0] == c_base
    # Change each extra tensor one at a time -> MUST miss cache every time!
    enc.encode(inputs_embeds=emb_b, position_ids=pos_a, visual_pos_mask=vis_a, deepstack_embeds=ds_a, output_fp32=True)
    assert encode_calls[0] == c_base + 1
    enc.encode(inputs_embeds=emb_a, position_ids=pos_b, visual_pos_mask=vis_a, deepstack_embeds=ds_a, output_fp32=True)
    assert encode_calls[0] == c_base + 2
    enc.encode(inputs_embeds=emb_a, position_ids=pos_a, visual_pos_mask=vis_b, deepstack_embeds=ds_a, output_fp32=True)
    assert encode_calls[0] == c_base + 3
    enc.encode(inputs_embeds=emb_a, position_ids=pos_a, visual_pos_mask=vis_a, deepstack_embeds=ds_b, output_fp32=True)
    assert encode_calls[0] == c_base + 4

    # 4. set_runtime_options changes mode -> misses old cache key!
    c_before_opt = encode_calls[0]
    enc.set_runtime_options(sparse_attn="balanced")
    enc.encode(ids, return_pooled=True, output_fp32=True)
    assert encode_calls[0] == c_before_opt + 1

    # 5. Concurrent mode switch during in-flight encode MUST NOT store stale output under new mode!
    ids_race = torch.tensor([[9, 8, 7, 6]], dtype=torch.int32)
    on_encode_hook[0] = lambda: enc.set_runtime_options(sparse_attn="off")
    enc.encode(ids_race, output_fp32=True)
    c_after_race = encode_calls[0]
    # Now encoding ids_race under sparse_attn='off' MUST miss (stale balanced result was NOT stored!)
    enc.encode(ids_race, output_fp32=True)
    assert encode_calls[0] == c_after_race + 1

    # 6. Concurrent close() during in-flight encode MUST NOT write back into closed instance's cache!
    ids_close = torch.tensor([[5, 5, 5, 5]], dtype=torch.int32)
    on_encode_hook[0] = lambda: enc.close()
    enc.encode(ids_close, output_fp32=True)
    assert len(enc._embed_cache) == 0 and enc._embed_cache_bytes == 0


def test_r2_c10_h3_pool_budget_deduction_estimator_isolation_rollback_and_auth_edges(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import quantfunc
    from quantfunc.core import _pipe_hooks, _pipe_serving, config as qf_cfg, memory as qf_mem
    from quantfunc.models import vsr as mvsr, wan as mwan
    from quantfunc.native._handle import wire_transport as wt
    from quantfunc.pipelines import h3_upscaler, minimax_h3
    from quantfunc.sampling.bundle import LatentBundle

    # 1. Global unload_vram(15 MiB) with regular handle freeing 10 MiB passes remaining 5 MiB to H3 pool!
    mib = 1 << 20
    cleaner_reqs: list[int] = []

    class _RegHandle:
        device_id = 0

        def unload_vram(self, req: int) -> int:
            return min(req, 10 * mib)

    monkeypatch.setattr(qf_mem, "iter_live_handles", lambda: [_RegHandle()])
    monkeypatch.setattr(
        qf_mem,
        "_GLOBAL_VRAM_CACHE_CLEANERS",
        {
            "h3_native_upscaler": lambda mode, dev_id, bytes_requested=0: (
                cleaner_reqs.append(int(bytes_requested)),
                min(int(bytes_requested), 5 * mib),
            )[1]
            if mode == "offload_to_ram"
            else 0
        },
    )
    freed_15 = quantfunc.unload_vram(bytes_requested=15 * mib, mode="offload_to_ram")
    assert cleaner_reqs == [5 * mib]
    assert freed_15 == 15 * mib

    # When regular handle satisfies full 8 MiB request, H3 pool MUST NOT be called!
    cleaner_reqs.clear()
    freed_8 = quantfunc.unload_vram(bytes_requested=8 * mib, mode="offload_to_ram")
    assert cleaner_reqs == []
    assert freed_8 == 8 * mib

    # 2. Two H3 two-stage pipelines sharing ONE external MiniMaxH3NeuralLatentUpscaler MUST NOT clobber estimator!
    seen_needs: list[int | None] = []
    shared_up = object.__new__(h3_upscaler.MiniMaxH3NeuralLatentUpscaler)
    shared_up.spatial_compression = 16
    shared_up.upscale_tensor = lambda vid, **kw: (seen_needs.append(kw.get("_next_stage_vram_need_bytes")), vid)[1]

    stages_a = minimax_h3.make_minimax_h3_two_stage_stages(
        width=512, height=512, num_frames=5, scale_by=2.0, upscaler=shared_up,
    )
    stages_b = minimax_h3.make_minimax_h3_two_stage_stages(
        width=1024, height=1024, num_frames=5, scale_by=2.0, upscaler=shared_up,
    )
    assert getattr(shared_up, "_next_stage_vram_need_getter", None) is None
    # Simulate Pipeline A computing its estimate (smaller capacity) and Pipeline B computing a larger one!
    fake_pipe_a = SimpleNamespace(
        run_denoise=lambda **_kw: {"latents": torch.zeros((1, 24, 2, 16, 16))},
        transformer=SimpleNamespace(dtype=torch.bfloat16, _handle=SimpleNamespace(capacity_bytes=100)),
    )
    fake_pipe_b = SimpleNamespace(
        run_denoise=lambda **_kw: {"latents": torch.zeros((1, 24, 2, 16, 16))},
        transformer=SimpleNamespace(dtype=torch.bfloat16, _handle=SimpleNamespace(capacity_bytes=2000)),
    )
    stages_a[0].stage_call_adapter(fake_pipe_a, stages_a[0], None, {"width": 256, "height": 256})
    stages_b[0].stage_call_adapter(fake_pipe_b, stages_b[0], None, {"width": 256, "height": 256})
    bnd = LatentBundle(video_or_image=torch.zeros((1, 24, 2, 16, 16)))
    stages_a[1].upscaler(bnd)
    stages_b[1].upscaler(bnd)
    assert len(seen_needs) == 2 and seen_needs[0] is not None and seen_needs[1] is not None
    assert seen_needs[0] < seen_needs[1], f"Shared upscaler estimators clobbered each other: {seen_needs}"

    # 3. Rollback: __slots__-only object, apply_cache_on_pipe mid-setter throw, _pipe_serving, & Wan dual-expert
    class _SlotsXfm:
        __slots__ = ("step_cache", "block_cache", "step_cache_diff_beta")

        def __init__(self) -> None:
            self.step_cache = 0.0
            self.block_cache = 0.0

        def set_cache(self, *, step_cache: float | None = None, block_cache: float | None = None, step_cache_diff_beta: float | None = None) -> None:
            if step_cache is not None:
                self.step_cache = step_cache
            if block_cache is not None:
                self.block_cache = block_cache
            if step_cache_diff_beta is not None:
                self.step_cache_diff_beta = step_cache_diff_beta

    slotted = _SlotsXfm()
    snap_sl = _pipe_hooks._snapshot_cache_full(slotted)
    slotted.set_cache(step_cache=0.2, step_cache_diff_beta=0.5)
    _pipe_hooks._restore_cache_snapshot(slotted, snap_sl, touched_override=frozenset({"step_cache", "step_cache_diff_beta"}))
    assert slotted.step_cache == 0.0 and not hasattr(slotted, "step_cache_diff_beta")

    # apply_cache_on_pipe mid-setter-throw rollback (mutates beta then raises!)
    class _MutateThenThrowXfm:
        _is_quantfunc_transformer = True

        def __init__(self) -> None:
            self.step_cache = 0.0
            self.block_cache = 0.0

        def set_cache(self, *, step_cache: float | None = None, block_cache: float | None = None, step_cache_diff_beta: float | None = None) -> None:
            if step_cache_diff_beta is not None:
                self.step_cache_diff_beta = step_cache_diff_beta
            if step_cache is not None and step_cache > 0.0:
                raise ValueError("reject mid-setter")

    xfm_mtt = _MutateThenThrowXfm()
    with pytest.raises(ValueError, match="reject mid-setter"):
        _pipe_hooks.apply_cache_on_pipe(SimpleNamespace(transformer=xfm_mtt), step_cache=0.2, step_cache_diff_beta=0.4)
    assert not hasattr(xfm_mtt, "step_cache_diff_beta")

    # _pipe_serving rollback when 2nd component rejects
    class _GoodXfm:
        _is_quantfunc_transformer = True

        def __init__(self) -> None:
            self.step_cache = 0.0
            self.block_cache = 0.0

        def set_cache(self, **kw: Any) -> None:
            for k, v in kw.items():
                if v is not None:
                    setattr(self, k, v)

    g1 = _GoodXfm()
    b2 = _MutateThenThrowXfm()
    with pytest.raises(ValueError, match="reject mid-setter"):
        _pipe_serving.apply_runtime_overrides(
            SimpleNamespace(transformer=g1, transformer_2=b2),
            {"step_cache": 0.25, "step_cache_diff_beta": 0.55},
        )
    assert g1.step_cache == 0.0 and not hasattr(g1, "step_cache_diff_beta")
    assert not hasattr(b2, "step_cache_diff_beta")

    # Wan22DualExpertRouter.set_cache atomic rollback using _MISSING sentinel
    hi = _GoodXfm()
    lo = _MutateThenThrowXfm()
    router = mwan.Wan22DualExpertRouter(hi, lo)
    with pytest.raises(ValueError, match="reject mid-setter"):
        router.set_cache(step_cache=0.2, step_cache_diff_beta=0.45)
    assert hi.step_cache == 0.0 and not hasattr(hi, "step_cache_diff_beta")
    assert not hasattr(lo, "step_cache_diff_beta")

    # 4. vsr.py cache_dir-only does NOT freeze stale server_url across save_api_key() refreshes!
    monkeypatch.delenv("QUANTFUNC_API_KEY", raising=False)
    monkeypatch.delenv("QUANTFUNC_SERVER_URL", raising=False)
    monkeypatch.delenv("QF_SERVER_URL", raising=False)
    monkeypatch.delenv("QUANTFUNC_FALLBACK_ENDPOINTS", raising=False)
    cfg_path = tmp_path / "vsr_cfg.json"
    monkeypatch.setattr(qf_cfg, "default_config_path", lambda: str(cfg_path))
    url_old = "https://old-vsr.quantfunc.example"
    url_new = "https://new-vsr.quantfunc.example"
    key_old = "qf_" + "1" * 64
    key_new = "qf_" + "2" * 64
    cfg_path.write_text(json.dumps({"api_key": key_old, "server_url": url_old}), encoding="utf-8")
    qf_cfg.clear_config_json_cache()

    dit_f = _write_mini_safetensors(
        tmp_path / "seedvr2_auth.safetensors",
        {
            "vid_in.proj.weight": ("F32", [4, 4]),
            "txt_in.weight": ("F32", [4, 4]),
            "vid_out.proj.weight": ("F32", [4, 4]),
            "positive_conditioning": ("F32", [4, 4]),
        },
    )
    vae_f = _write_mini_safetensors(tmp_path / "seedvr2_auth_vae.safetensors")
    vsr_cache = tmp_path / "vsr_only_cache"
    lib_vsr = FakeQFLib(engine_version=(0, 0, 31))
    monkeypatch.setattr(qf_cfg, "snapshot_auth_synced_libs", lambda: [lib_vsr])
    monkeypatch.setattr(mvsr, "bind_vsr_capi", lambda _l: True)
    monkeypatch.setattr(mvsr._handle.QFEngineHandle, "create", classmethod(lambda _c, *_a, **_kw: SimpleNamespace(xfm=ctypes.c_void_p(1), destroy=lambda: None)))
    monkeypatch.setattr(mvsr._handle.NativeVaeHandle, "create", classmethod(lambda _c, *_a, **_kw: SimpleNamespace(vae=ctypes.c_void_p(2), destroy=lambda: None)))

    xfm_cd = mvsr.QuantFuncSeedVR2Transformer(dit_path=str(dit_f), vae_path=str(vae_f), cache_dir=vsr_cache, lib=lib_vsr)
    assert lib_vsr.auth_configs[-1]["server_url"] == url_old
    assert lib_vsr.auth_configs[-1]["cache_dir"] == str(vsr_cache.resolve())

    qf_cfg.save_api_key(key_new, server_url=url_new)
    assert lib_vsr.auth_configs[-1]["api_key"] == key_new
    assert lib_vsr.auth_configs[-1]["server_url"] == url_new
    assert lib_vsr.auth_configs[-1]["cache_dir"] == str(vsr_cache.resolve())

    # After release_all -> Run 2 handle reload MUST NOT revert server_url back to url_old!
    xfm_cd.unload_vram(mode="release_all")
    xfm_cd._ensure_native_handles(need_xfm=True, need_vae=True)
    assert lib_vsr.auth_configs[-1]["api_key"] == key_new
    assert lib_vsr.auth_configs[-1]["server_url"] == url_new
    assert lib_vsr.auth_configs[-1]["cache_dir"] == str(vsr_cache.resolve())

    # 5. dataclasses.replace(cfg, fallback_endpoints=()) sets _explicit_fallback_endpoints == ()
    cfg_with_fb = qf_cfg.resolve_auth(required=False)
    assert len(cfg_with_fb.fallback_endpoints) > 0
    assert cfg_with_fb._explicit_fallback_endpoints is None
    cfg_replaced_empty = dataclasses.replace(cfg_with_fb, fallback_endpoints=())
    assert cfg_replaced_empty.fallback_endpoints == ()
    assert cfg_replaced_empty._explicit_fallback_endpoints == ()

    cfg_direct_fb = qf_cfg.AuthConfig(api_key=key_old, fallback_endpoints=("https://fb.quantfunc.example",))
    cfg_direct_cleared = dataclasses.replace(cfg_direct_fb, fallback_endpoints=())
    assert cfg_direct_cleared._explicit_fallback_endpoints == ()

    # 6. configure_native_auth(..., api_key="") records explicit_api_key=False + cached_hit=True records state!
    lib_empty = FakeQFLib(engine_version=(0, 0, 31))
    wt.configure_native_auth(lib_empty, api_key="", server_url="https://only-url.quantfunc.example", fallback_endpoints=())
    st_empty = wt.get_lib_auth_state(lib_empty)
    assert st_empty is not None
    assert st_empty["explicit_api_key"] is False
    assert st_empty["explicit_server_url"] == "https://only-url.quantfunc.example"
    assert st_empty["explicit_fallback_endpoints"] == ()

    # Simulate CDLL cached_hit=True path in configure_native_auth
    class _FakeCdlib(ctypes.CDLL):
        qf_last_error = None

        def __init__(self) -> None:
            self.calls = 0

        def qf_auth_configure(self, _cfg_p: Any) -> int:
            self.calls += 1
            return 0

    cdlib = _FakeCdlib()
    monkeypatch.setattr(wt, "resolve_effective_engine_version", lambda _l: (0, 0, 31))
    wt.configure_native_auth(cdlib, api_key=key_old, server_url=url_old, fallback_endpoints=(), _record_explicit=False)
    assert cdlib.calls == 1
    assert wt.get_lib_auth_state(cdlib) is None
    # Second identical call hits cached_hit=True with _record_explicit=True -> STILL records explicit state!
    wt.configure_native_auth(cdlib, api_key=key_old, server_url=url_old, fallback_endpoints=(), _record_explicit=True)
    assert cdlib.calls == 1
    st_cached = wt.get_lib_auth_state(cdlib)
    assert st_cached is not None and st_cached["explicit_api_key"] is True and st_cached["explicit_fallback_endpoints"] == ()


def test_final_cr_r1_four_dit_loaders_vram_budget_vae_and_skill_hygiene(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Final CR R1->R2 parity:
    1. All 4 DiT loaders (qwen_image, wan, ltx25 video+audio, scail2) forward vram_budget_mb to load_vae(...).
    2. test_layering_and_hygiene._MODEL_NAME_PATTERN covers scail2/kandinsky/pssr/seedvr2/relayvsr/flashvsr.
    3. skills/quantfunc/SKILL.md documents bfloat16-default compute on SM >= 8.0 with Engine >= 0.0.31.
    """
    import quantfunc.models.vae as vae_mod
    import quantfunc.pipelines.ltx25 as ltx25_pipe_mod
    import quantfunc.pipelines.qwen_image as qimg_pipe_mod
    import quantfunc.pipelines.scail2 as scail2_pipe_mod
    import quantfunc.pipelines.wan as wan_pipe_mod

    load_vae_calls: list[tuple[str, dict[str, Any]]] = []

    def _spy_load_vae(path: Any, **kw: Any) -> Any:
        load_vae_calls.append((str(path), dict(kw)))
        return SimpleNamespace(kind="stub_vae", path=str(path))

    monkeypatch.setattr(vae_mod, "load_vae", _spy_load_vae)

    class _StubPipeCls:
        @classmethod
        def from_pretrained(cls, _model_id: str, **kw: Any) -> Any:
            return SimpleNamespace(**kw)

    stub_xfm = SimpleNamespace(
        set_refs_speedup=lambda *_a, **_kw: None,
        set_vram_budget_mb=lambda *_a, **_kw: None,
    )
    p_vae = tmp_path / "vae.safetensors"
    p_avae = tmp_path / "audio_vae.safetensors"
    p_vae.write_bytes(b"v")
    p_avae.write_bytes(b"a")

    qimg_pipe_mod.load_qwen_image_pipeline(
        "Qwen/Qwen-Image",
        vae_path=str(p_vae),
        transformer=stub_xfm,
        pipeline_cls=_StubPipeCls,
        vram_budget_mb=4096,
        attach_hooks=False,
        scheduler=None,
    )
    assert load_vae_calls[-1][1]["vram_budget_mb"] == 4096

    wan_pipe_mod.load_wan_pipeline(
        "Wan-AI/Wan2.2-T2V-A14B",
        vae_path=str(p_vae),
        transformer=stub_xfm,
        pipeline_cls=_StubPipeCls,
        vram_budget_mb=6144,
        attach_hooks=False,
        scheduler=None,
    )
    assert load_vae_calls[-1][1]["vram_budget_mb"] == 6144

    load_vae_calls.clear()
    ltx25_pipe_mod.load_ltx25_pipeline(
        "Lightricks/LTX-2.5",
        vae_path=str(p_vae),
        audio_vae_path=str(p_avae),
        transformer=stub_xfm,
        pipeline_cls=_StubPipeCls,
        vram_budget_mb=8192,
        attach_hooks=False,
        scheduler=None,
        deterministic_scheduler=False,
    )
    assert len(load_vae_calls) == 2
    assert load_vae_calls[0][0] == str(p_vae) and load_vae_calls[0][1]["vram_budget_mb"] == 8192
    assert load_vae_calls[1][0] == str(p_avae) and load_vae_calls[1][1]["vram_budget_mb"] == 8192

    scail2_pipe_mod.load_scail2_pipeline(
        "SCAIL/SCAIL-2",
        vae_path=str(p_vae),
        transformer=stub_xfm,
        pipeline_cls=_StubPipeCls,
        vram_budget_mb=5120,
        attach_hooks=False,
        scheduler=None,
    )
    assert load_vae_calls[-1][1]["vram_budget_mb"] == 5120

    # Default vram_budget_mb=0 also forwards cleanly as 0
    qimg_pipe_mod.load_qwen_image_pipeline(
        "Qwen/Qwen-Image",
        vae_path=str(p_vae),
        transformer=stub_xfm,
        pipeline_cls=_StubPipeCls,
        attach_hooks=False,
        scheduler=None,
    )
    assert load_vae_calls[-1][1]["vram_budget_mb"] == 0

    # Layering hygiene pattern includes all 6 added model families
    import tests.test_layering_and_hygiene as _hyg

    for fam in ("scail2", "kandinsky", "pssr", "seedvr2", "relayvsr", "flashvsr"):
        assert _hyg._MODEL_NAME_PATTERN.search(fam) is not None, f"Missing {fam!r} in _MODEL_NAME_PATTERN"

    # SKILL.md reflects bfloat16-default compute on SM >= 8.0 with Engine >= 0.0.31
    skill_text = (Path(__file__).resolve().parent.parent / "skills" / "quantfunc" / "SKILL.md").read_text(
        encoding="utf-8"
    )
    assert "FP32-default compute" not in skill_text
    assert "`bfloat16`-default compute on SM >= 8.0" in skill_text
    assert "Engine `>= 0.0.31`" in skill_text


def test_v031_vae_latent_stats_unification_and_refine_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exhaustive L1/L2/L4 tests for latent stat unification, refine adapters, RGBA RGB slicing, and LTX-2.5 timestep guards."""
    import ast  # noqa: PLC0415
    import importlib  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415
    from test_fast_vae_sdk import (  # noqa: PLC0415
        FakeV027VaeLib,
        _qwen_image21_tensors,
        _wan21_tensors,
        _write_safetensors,
    )

    import tests.test_layering_and_hygiene as lh  # noqa: PLC0415
    from quantfunc._enhance import region_refine as rr_mod  # noqa: PLC0415
    from quantfunc.core import _vae_latent_norm as norm_mod  # noqa: PLC0415
    from quantfunc.enhance import FaceRefineConfig, RegionTrackBundle  # noqa: PLC0415
    from quantfunc.models import vae as vae_mod  # noqa: PLC0415
    from quantfunc.native.errors import UnsupportedError  # noqa: PLC0415
    from quantfunc.pipelines import _common as common_mod  # noqa: PLC0415
    from quantfunc.pipelines import krea2 as krea2_mod  # noqa: PLC0415
    from quantfunc.pipelines import ltx25 as ltx25_mod  # noqa: PLC0415
    from quantfunc.pipelines import qwenimage21 as q21_mod  # noqa: PLC0415

    # 1. Single-source exports in _common.__all__
    assert "scale_vae_latents" in common_mod.__all__
    assert "unscale_vae_latents" in common_mod.__all__
    assert common_mod.scale_vae_latents is norm_mod.scale_vae_latents
    assert common_mod.unscale_vae_latents is norm_mod.unscale_vae_latents

    # 2. Single-direction exact values (M7), negative/zero mean parity, channelwise precedence, negative sf, identity
    m_vals = [-2.5, 0.0, 1.25, -0.5]
    s_vals = [4.0, 2.0, 0.5, 1.5]
    z_asym = torch.tensor([[[[1.5]], [[-3.0]], [[2.0]], [[0.25]]]], dtype=torch.float32)
    exp_scale = torch.tensor(
        [[[[(1.5 - (-2.5)) / 4.0]], [[(-3.0 - 0.0) / 2.0]], [[(2.0 - 1.25) / 0.5]], [[(0.25 - (-0.5)) / 1.5]]]],
        dtype=torch.float32,
    )
    exp_unscale = torch.tensor(
        [[[[1.5 * 4.0 - 2.5]], [[-3.0 * 2.0 + 0.0]], [[2.0 * 0.5 + 1.25]], [[0.25 * 1.5 - 0.5]]]],
        dtype=torch.float32,
    )
    # Channelwise beats valid scalar (sf=0.5, sh=0.2); list vs 1D/4D/5D tensor stats match identically
    for cfg_obj in (
        SimpleNamespace(latents_mean=m_vals, latents_std=s_vals, scaling_factor=0.5, shift_factor=0.2),
        {"latents_mean": m_vals, "latents_std": s_vals, "scaling_factor": 0.5, "shift_factor": 0.2},
        SimpleNamespace(
            latents_mean=torch.tensor(m_vals, dtype=torch.float32),
            latents_std=torch.tensor(s_vals, dtype=torch.float32),
        ),
        SimpleNamespace(
            latents_mean=torch.tensor(m_vals, dtype=torch.float32).view(1, 4, 1, 1),
            latents_std=torch.tensor(s_vals, dtype=torch.float32).view(1, 4, 1, 1),
        ),
        SimpleNamespace(
            latents_mean=torch.tensor(m_vals, dtype=torch.float32).view(1, 4, 1, 1, 1),
            latents_std=torch.tensor(s_vals, dtype=torch.float32).view(1, 4, 1, 1, 1),
        ),
    ):
        v_stub = SimpleNamespace(config=cfg_obj)
        assert torch.allclose(norm_mod.scale_vae_latents(v_stub, z_asym), exp_scale, atol=1e-6)
        assert torch.allclose(norm_mod.unscale_vae_latents(v_stub, z_asym), exp_unscale, atol=1e-6)

    # Scalar exact single-direction, negative sf, 0D valid tensor, FP64/FP32/FP16/BF16, identity fast-path
    v_id = SimpleNamespace(config=SimpleNamespace(scaling_factor=1.0, shift_factor=0.0))
    assert norm_mod.scale_vae_latents(v_id, z_asym) is z_asym
    assert norm_mod.unscale_vae_latents(v_id, z_asym) is z_asym
    v_neg_sf = SimpleNamespace(
        config={"scaling_factor": torch.tensor(-0.5, dtype=torch.float32), "shift_factor": 0.25}
    )
    for dt in (torch.float64, torch.float32, torch.float16, torch.bfloat16):
        z_dt = z_asym.to(dtype=dt)
        sc_ref = ((z_dt.float() - 0.25) * -0.5).to(dtype=dt)
        un_ref = (z_dt.float() / -0.5 + 0.25).to(dtype=dt)
        assert torch.equal(norm_mod.scale_vae_latents(v_neg_sf, z_dt), sc_ref)
        assert torch.equal(norm_mod.unscale_vae_latents(v_neg_sf, z_dt), un_ref)

    # 3. Pair-atomic config vs vae attr lookup (NO cross-splicing!)
    # config has both mean/std -> beats vae
    v_cfg_wins = SimpleNamespace(
        config={"latents_mean": m_vals, "latents_std": s_vals},
        latents_mean=[99.0] * 4,
        latents_std=[99.0] * 4,
    )
    assert torch.allclose(norm_mod.scale_vae_latents(v_cfg_wins, z_asym), exp_scale, atol=1e-6)
    # config has mean=None, std=None -> falls back to vae
    v_fb_ch = SimpleNamespace(
        config=SimpleNamespace(latents_mean=None, latents_std=None),
        latents_mean=m_vals,
        latents_std=s_vals,
    )
    assert torch.allclose(norm_mod.scale_vae_latents(v_fb_ch, z_asym), exp_scale, atol=1e-6)
    # config=None -> falls back to vae
    v_no_cfg = SimpleNamespace(config=None, latents_mean=m_vals, latents_std=s_vals)
    assert torch.allclose(norm_mod.scale_vae_latents(v_no_cfg, z_asym), exp_scale, atol=1e-6)
    # _read_vae_direct_attr: real nn.Module register_buffer (zero FutureWarning) and __slots__/@property class
    import warnings  # noqa: PLC0415

    class _BufferVae(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("latents_mean", torch.tensor(m_vals, dtype=torch.float32))
            self.register_buffer("latents_std", torch.tensor(s_vals, dtype=torch.float32))

    class _SlottedPropVae:
        __slots__ = ("_m", "_s")

        def __init__(self) -> None:
            self._m = list(m_vals)
            self._s = list(s_vals)

        @property
        def latents_mean(self) -> list[float]:
            return self._m

        @property
        def latents_std(self) -> list[float]:
            return self._s

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert torch.allclose(norm_mod.scale_vae_latents(_BufferVae(), z_asym), exp_scale, atol=1e-6)
        assert torch.allclose(norm_mod.scale_vae_latents(_SlottedPropVae(), z_asym), exp_scale, atol=1e-6)
    assert not [w for w in caught if issubclass(w.category, FutureWarning)]
    # config has sf=None, sh=None -> falls back to vae.sf=0.5
    v_fb_sc = SimpleNamespace(
        config=SimpleNamespace(scaling_factor=None, shift_factor=None),
        scaling_factor=0.5,
        shift_factor=0.0,
    )
    assert torch.allclose(norm_mod.scale_vae_latents(v_fb_sc, z_asym), z_asym * 0.5, atol=1e-6)
    # config has sf=0.5, sh=None with stale vae.sh=0.9 -> MUST use (0.5, 0.0), NOT (0.5, 0.9)!
    v_no_splice_sc = SimpleNamespace(
        config=SimpleNamespace(scaling_factor=0.5, shift_factor=None),
        scaling_factor=0.25,
        shift_factor=0.9,
    )
    assert torch.allclose(norm_mod.scale_vae_latents(v_no_splice_sc, z_asym), z_asym * 0.5, atol=1e-6)
    # config has mean only, vae has std -> MUST fail closed (no cross-splicing!)
    v_no_splice_ch = SimpleNamespace(
        config=SimpleNamespace(latents_mean=m_vals, latents_std=None),
        latents_mean=[0.0] * 4,
        latents_std=s_vals,
    )
    with pytest.raises(ValueError, match="latents_mean.*latents_std"):
        norm_mod.scale_vae_latents(v_no_splice_ch, z_asym)

    # Unconditional scalar validation even when valid channel stats exist
    for bad_sf in (0.0, False, True, float("nan"), 1e-46, 1e40):
        v_mixed = SimpleNamespace(
            config=SimpleNamespace(latents_mean=m_vals, latents_std=s_vals, scaling_factor=bad_sf, shift_factor=0.0)
        )
        with pytest.raises(ValueError, match="scaling_factor"):
            norm_mod.scale_vae_latents(v_mixed, z_asym)
        with pytest.raises(ValueError, match="scaling_factor"):
            norm_mod.unscale_vae_latents(v_mixed, z_asym)

    # 4. Meta default device context still succeeds for CPU latents & Python/CPU stats
    with torch.device("meta"):
        assert norm_mod.validate_vae_scalar_stats(0.3611, 0.1159) == (0.3611, 0.1159)
        assert norm_mod.validate_vae_channel_stats(m_vals, s_vals, 4) == (m_vals, s_vals)
        assert torch.allclose(norm_mod.scale_vae_latents(v_cfg_wins, z_asym), exp_scale, atol=1e-6)
        assert torch.allclose(norm_mod.unscale_vae_latents(v_cfg_wins, z_asym), exp_unscale, atol=1e-6)

    # 5. Exhaustive L1 negative validation (channels, vectors, scalars, 0D tensors, 12 invalid z classes)
    for bad_ch in (True, 0, -1, 16.0):
        with pytest.raises(ValueError, match="channels"):
            norm_mod.validate_vae_channel_stats(None, None, bad_ch)  # type: ignore[arg-type]

    for bad_vec in (
        [],
        "1234",
        b"1234",
        bytearray(b"1234"),
        {0: 1.0},
        1.0,
        [[1.0, 2.0], [3.0, 4.0]],
        torch.tensor(1.0),
        torch.zeros((2, 2)),
        torch.zeros((1, 4, 1)),
        torch.zeros((2, 4, 1, 1)),
        torch.zeros((1, 4, 2, 1)),
        torch.zeros((1, 4, 1, 1, 2)),
        torch.ones(4, dtype=torch.bool),
        torch.zeros(4, dtype=torch.complex64),
        [10**400, 1.0, 1.0, 1.0],
        [1e40, 1.0, 1.0, 1.0],
        [float("nan"), 1.0, 1.0, 1.0],
        [float("inf"), 1.0, 1.0, 1.0],
        [True, 1.0, 1.0, 1.0],
    ):
        with pytest.raises(ValueError, match="latents_mean"):
            norm_mod.validate_vae_channel_stats(bad_vec, [1.0] * 4, 4)

    for bad_std in (
        [0.0, 1.0, 1.0, 1.0],
        [-0.0, 1.0, 1.0, 1.0],
        [-1.5, 1.0, 1.0, 1.0],
        [1e-46, 1.0, 1.0, 1.0],
        [1e-50, 1.0, 1.0, 1.0],
        [1e-40, 1.0, 1.0, 1.0],
        torch.tensor([1e-46, 1.0, 1.0, 1.0], dtype=torch.float64),
        torch.tensor([1e-40, 1.0, 1.0, 1.0], dtype=torch.float64),
        torch.tensor([1e40, 1.0, 1.0, 1.0], dtype=torch.float64),
    ):
        with pytest.raises(ValueError, match="latents_std"):
            norm_mod.validate_vae_channel_stats([0.0] * 4, bad_std, 4)

    # FP32 subnormal reciprocal overflow in scale_vae_latents / unscale_vae_latents + safe boundary 3e-39
    v_sub_std_list = SimpleNamespace(config=SimpleNamespace(latents_mean=[0.0] * 4, latents_std=[1e-40, 1.0, 1.0, 1.0]))
    v_sub_std_t64 = SimpleNamespace(
        config=SimpleNamespace(
            latents_mean=torch.zeros(4, dtype=torch.float64),
            latents_std=torch.tensor([1e-40, 1.0, 1.0, 1.0], dtype=torch.float64),
        )
    )
    for v_sub in (v_sub_std_list, v_sub_std_t64):
        with pytest.raises(ValueError, match="latents_std"):
            norm_mod.scale_vae_latents(v_sub, z_asym)

    for sub_sf in (1e-40, -1e-40):
        with pytest.raises(ValueError, match="scaling_factor"):
            norm_mod.validate_vae_scalar_stats(sub_sf, 0.0)
        with pytest.raises(ValueError, match="scaling_factor"):
            norm_mod.unscale_vae_latents(
                SimpleNamespace(config=SimpleNamespace(scaling_factor=sub_sf, shift_factor=0.0)), z_asym
            )

    assert norm_mod.validate_vae_scalar_stats(3e-39, 0.0) == (3e-39, 0.0)
    assert norm_mod.validate_vae_channel_stats([0.0] * 4, [3e-39, 1.0, 1.0, 1.0], 4) is not None
    out_sc_ok = norm_mod.unscale_vae_latents(
        SimpleNamespace(config=SimpleNamespace(scaling_factor=3e-39, shift_factor=0.0)),
        torch.full((1, 4, 1, 1), 0.1, dtype=torch.float32),
    )
    out_ch_ok = norm_mod.scale_vae_latents(
        SimpleNamespace(config=SimpleNamespace(latents_mean=[0.0] * 4, latents_std=[3e-39, 1.0, 1.0, 1.0])),
        torch.full((1, 4, 1, 1), 0.1, dtype=torch.float32),
    )
    assert bool(torch.isfinite(out_sc_ok).all().item())
    assert bool(torch.isfinite(out_ch_ok).all().item())

    for bad_shift in (
        True,
        False,
        "0.0",
        [0.0],
        1 + 2j,
        10**400,
        1e40,
        float("nan"),
        float("inf"),
        float("-inf"),
        torch.tensor(True),
        torch.tensor(float("nan")),
        torch.tensor(1e40, dtype=torch.float64),
        torch.tensor([0.0]),
    ):
        with pytest.raises(ValueError, match="shift_factor"):
            norm_mod.validate_vae_scalar_stats(1.0, bad_shift)

    for bad_scalar in (
        True,
        False,
        "0.5",
        [0.0],
        1 + 2j,
        10**400,
        1e40,
        1e-46,
        1e-50,
        0.0,
        -0.0,
        float("nan"),
        float("inf"),
        float("-inf"),
        torch.tensor([1.0, 2.0]),
        torch.tensor(True),
        torch.tensor(1 + 2j, dtype=torch.complex64),
        torch.tensor(float("nan")),
        torch.tensor(float("inf")),
        torch.tensor(1e40, dtype=torch.float64),
        torch.tensor(1e-46, dtype=torch.float64),
    ):
        with pytest.raises(ValueError, match="scaling_factor"):
            norm_mod.validate_vae_scalar_stats(bad_scalar, 0.0)

    invalid_z_list: list[Any] = [
        None,
        [1.0],
        np.zeros((1, 4, 2, 2), dtype=np.float32),
        torch.tensor(1.0),
        torch.zeros(4),
        torch.zeros((1, 4)),
        torch.zeros((1, 4, 2)),
        torch.zeros((1, 4, 1, 1, 2, 2)),
        torch.zeros((1, 0, 2, 2)),
        torch.zeros((1, 4, 2, 2), dtype=torch.bool),
        torch.zeros((1, 4, 2, 2), dtype=torch.int32),
        torch.zeros((1, 4, 2, 2), dtype=torch.int64),
        torch.zeros((1, 4, 2, 2), dtype=torch.uint8),
        torch.zeros((1, 4, 2, 2), dtype=torch.complex64),
    ]
    for z_bad in invalid_z_list:
        with pytest.raises(ValueError):
            norm_mod.scale_vae_latents(v_cfg_wins, z_bad)
        with pytest.raises(ValueError):
            norm_mod.unscale_vae_latents(v_cfg_wins, z_bad)

    # 6. load_optional_vae fail-closed on bad overrides (native & Diffusers fallback) + 5 ValueError re-raise tokens
    p_st = _write_safetensors(tmp_path / "opt_w21.safetensors", _wan21_tensors())
    orig_load_vae = vae_mod.load_vae
    diff_calls: list[str] = []

    class _FakeAutoKL:
        @classmethod
        def from_single_file(cls, path: str, **_kw: Any) -> Any:
            diff_calls.append(f"single:{path}")
            return "diffusers_vae"

        @classmethod
        def from_pretrained(cls, path: str, **_kw: Any) -> Any:
            diff_calls.append(f"dir:{path}")
            return "diffusers_vae"

    orig_import = importlib.import_module

    def _fake_import(name: str, *args: Any, **kw: Any) -> Any:
        if name == "diffusers":
            return SimpleNamespace(AutoencoderKL=_FakeAutoKL, AutoencoderKLFlux2=_FakeAutoKL)
        return orig_import(name, *args, **kw)

    monkeypatch.setattr(importlib, "import_module", _fake_import)
    monkeypatch.setattr(
        vae_mod,
        "load_vae",
        lambda *_a, **_kw: (_ for _ in ()).throw(UnsupportedError("unsupported")),
    )
    for prefer_f2 in (False, True):
        for bad_ov in (
            {"scaling_factor": 0.0},
            {"scaling_factor": True},
            {"shift_factor": float("nan")},
            {"latents_mean": [0.0] * 16},
            {"latents_mean": [0.0] * 16, "latents_std": [0.0] * 16},
        ):
            diff_calls.clear()
            with pytest.raises(ValueError):
                common_mod.load_optional_vae(
                    p_st,
                    torch_dtype=torch.float32,
                    prefer_flux2=prefer_f2,
                    single_file_config_overrides=bad_ov,
                )
            assert diff_calls == [], f"Diffusers fallback called on bad override {bad_ov} (prefer_flux2={prefer_f2})"

    for tok in ("latents_mean", "latents_std", "scaling_factor", "shift_factor", "timestep_conditioning"):
        diff_calls.clear()
        monkeypatch.setattr(
            vae_mod,
            "load_vae",
            lambda *_a, _t=tok, **_kw: (_ for _ in ()).throw(ValueError(f"bad {_t}")),
        )
        with pytest.raises(ValueError, match=tok):
            common_mod.load_optional_vae(p_st, torch_dtype=torch.float32, prefer_flux2=False)
        assert diff_calls == [], f"Diffusers fallback called for ValueError token {tok}"

    # _infer_override_channels & _validate_single_file_stat_overrides: 1D/4D/5D tensors, explicit latent_channels, real 16-ch inferred
    monkeypatch.setattr(
        vae_mod,
        "load_vae",
        lambda *_a, **_kw: (_ for _ in ()).throw(UnsupportedError("unsupported")),
    )
    for ov_ok in (
        {"latents_mean": torch.zeros(16), "latents_std": torch.ones(16)},
        {"latents_mean": torch.zeros((1, 16, 1, 1)), "latents_std": torch.ones((1, 16, 1, 1))},
        {"latents_mean": torch.zeros((1, 16, 1, 1, 1)), "latents_std": torch.ones((1, 16, 1, 1, 1))},
        {"latent_channels": 16, "latents_mean": torch.zeros(16), "latents_std": torch.ones(16)},
    ):
        diff_calls.clear()
        assert common_mod.load_optional_vae(
            p_st, torch_dtype=torch.float32, prefer_flux2=False, single_file_config_overrides=ov_ok
        ) == "diffusers_vae"
        assert len(diff_calls) == 1
    for ov_bad in (
        {"latents_mean": torch.zeros(16), "latents_std": torch.ones(15)},
        {"latents_mean": torch.zeros((1, 16, 1, 1)), "latents_std": torch.ones((1, 15, 1, 1))},
        {"latents_mean": torch.zeros((1, 16, 1, 1, 1)), "latents_std": torch.ones((1, 15, 1, 1, 1))},
        {"latent_channels": 8, "latents_mean": torch.zeros(16), "latents_std": torch.ones(16)},
        {"latent_channels": True, "latents_mean": torch.zeros(16), "latents_std": torch.ones(16)},
    ):
        diff_calls.clear()
        with pytest.raises(ValueError):
            common_mod.load_optional_vae(
                p_st, torch_dtype=torch.float32, prefer_flux2=False, single_file_config_overrides=ov_bad
            )
        assert diff_calls == []
    # Real 4D 16-ch single-file checkpoint triggers `if "latent_channels" in inferred:` branch
    p_ae16 = _write_safetensors(
        tmp_path / "ae16_4d.safetensors",
        {
            "encoder.conv_in.weight": ("F32", [8, 3, 3, 3]),
            "encoder.conv_out.weight": ("F32", [32, 8, 3, 3]),
            "decoder.conv_in.weight": ("F32", [8, 16, 3, 3]),
            "decoder.conv_out.weight": ("F32", [3, 8, 3, 3]),
        },
    )
    diff_calls.clear()
    with pytest.raises(ValueError, match="channels 16"):
        common_mod.load_optional_vae(
            p_ae16,
            torch_dtype=torch.float32,
            prefer_flux2=False,
            single_file_config_overrides={"latents_mean": [0.0] * 15, "latents_std": [1.0] * 15},
        )
    assert diff_calls == []
    assert common_mod.load_optional_vae(
        p_ae16,
        torch_dtype=torch.float32,
        prefer_flux2=False,
        single_file_config_overrides={"latents_mean": [0.0] * 16, "latents_std": [1.0] * 16},
    ) == "diffusers_vae"
    assert len(diff_calls) == 1
    monkeypatch.setattr(importlib, "import_module", orig_import)
    monkeypatch.setattr(vae_mod, "load_vae", orig_load_vae)

    # 7. Qwen-Image-2.1 & Krea-2 refine backends: channelwise + scalar, 5D->4D / T=2, RGBA 4-ch->3-ch through real refine_regions
    def _make_refine_stub(
        *,
        channels: int,
        channelwise: bool,
        encode_5d_t: int | None = None,
        decode_ch: int = 3,
        decode_5d: bool = False,
    ) -> tuple[Any, dict[str, Any]]:
        rec: dict[str, Any] = {"decode_in": [], "xfm_in": []}
        m = [round(-0.5 + 0.03 * i, 4) for i in range(channels)]
        s = [round(1.5 + 0.02 * i, 4) for i in range(channels)]
        raw_enc = torch.linspace(-0.8, 0.8, channels * 16, dtype=torch.float32).view(1, channels, 4, 4)

        class _StubVae:
            def __init__(self) -> None:
                if channelwise:
                    self.config = SimpleNamespace(latents_mean=m, latents_std=s, scaling_factor=0.5, shift_factor=0.2)
                else:
                    self.config = SimpleNamespace(
                        latents_mean=None, latents_std=None, scaling_factor=0.3611, shift_factor=0.1159
                    )

            def encode(self, _x: torch.Tensor) -> Any:
                lat = raw_enc.clone() if encode_5d_t is None else raw_enc.unsqueeze(2).expand(1, channels, encode_5d_t, 4, 4).clone()
                return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: lat))

            def decode(self, z: torch.Tensor) -> Any:
                rec["decode_in"].append(z.detach().clone())
                # Distinct RGB + distinct alpha sentinel in [-1, 1] to catch any [:, 1:] channel-shift bug
                vals = [-0.6, -0.2, 0.2, 0.8][:decode_ch]
                px = torch.zeros((1, decode_ch, 64, 64), dtype=torch.float32)
                for c_i, v in enumerate(vals):
                    px[:, c_i] = v
                if decode_5d:
                    px = px.unsqueeze(2)
                return SimpleNamespace(sample=px)

        class _StubXfm:
            dtype = torch.float32
            device = torch.device("cpu")

            def __call__(self, x_cur: torch.Tensor, **_kw: Any) -> torch.Tensor:
                rec["xfm_in"].append(x_cur.detach().clone())
                return torch.zeros_like(x_cur)

        rec["raw_enc"] = raw_enc
        rec["m"] = m
        rec["s"] = s
        return SimpleNamespace(vae=_StubVae(), transformer=_StubXfm()), rec

    # Channelwise + scalar and explicit 4D + 5D T=1 encode for both Qwen-Image-2.1 (64-ch) & Krea-2 (16-ch)
    for builder, ch in (
        (q21_mod.build_qwenimage21_refine_backend, 64),
        (krea2_mod.build_krea2_refine_backend, 16),
    ):
        for enc_t in (None, 1):
            for cw in (True, False):
                pipe_s, rec = _make_refine_stub(channels=ch, channelwise=cw, encode_5d_t=enc_t)
                bk = builder(pipe_s, prompt_embeds=torch.zeros((1, 2, 4)), _skip_prompt_encode=True)
                enc_list = bk.encode_crops(np.zeros((1, 64, 64, 3), dtype=np.float32))
                assert enc_list[0].ndim == 4 and tuple(enc_list[0].shape) == (1, ch, 4, 4)
                if cw:
                    m_t = torch.tensor(rec["m"], dtype=torch.float32).view(1, ch, 1, 1)
                    s_t = torch.tensor(rec["s"], dtype=torch.float32).view(1, ch, 1, 1)
                    assert torch.allclose(enc_list[0], (rec["raw_enc"] - m_t) / s_t, atol=1e-5)
                    bk.decode_crops(enc_list, 1)
                    assert torch.allclose(rec["decode_in"][-1], enc_list[0] * s_t + m_t, atol=1e-5)
                else:
                    assert torch.allclose(enc_list[0], (rec["raw_enc"] - 0.1159) * 0.3611, atol=1e-5)
                    bk.decode_crops(enc_list, 1)
                    assert torch.allclose(rec["decode_in"][-1], enc_list[0] / 0.3611 + 0.1159, atol=1e-5)

        # T=2 5D encode fails closed
        pipe_t2, _ = _make_refine_stub(channels=ch, channelwise=True, encode_5d_t=2)
        bk_t2 = builder(pipe_t2, prompt_embeds=torch.zeros((1, 2, 4)), _skip_prompt_encode=True)
        with pytest.raises(ValueError, match="T=1"):
            bk_t2.encode_crops(np.zeros((1, 64, 64, 3), dtype=np.float32))

    # 4D and 5D 4-ch RGBA outputs from Qwen-Image-2.1 refine flow cleanly through _decode_and_slice_chunk
    # AND through real refine_regions preserving exact RGB (catching [:, 1:] shift) AND non-uniform alpha!
    exp_rgb = np.array([0.2, 0.4, 0.6], dtype=np.float32)  # (-0.6,-0.2,0.2) * 0.5 + 0.5
    monkeypatch.setattr(rr_mod._abi, "_require_enhance_lib", lambda _lib: SimpleNamespace())
    monkeypatch.setattr(rr_mod._abi, "_supports_enhance_v2_extensions", lambda _lib: False)
    monkeypatch.setattr(rr_mod._abi, "_get_free_vram_bytes", lambda: None)
    monkeypatch.setattr(
        rr_mod,
        "_crop_region_native",
        lambda **kw: np.zeros((1, kw["canvas_h"], kw["canvas_w"], 3), dtype=np.float32),
    )

    def _stub_stitch(**kw: Any) -> None:
        kw["out_seg"][:] = kw["refined_crops"][: kw["out_seg"].shape[0]]

    monkeypatch.setattr(rr_mod, "_stitch_region_native", _stub_stitch)
    non_uniform_alpha = np.linspace(0.1, 0.9, 64 * 64, dtype=np.float32).reshape(1, 64, 64, 1)
    rgba_in = np.concatenate([np.zeros((1, 64, 64, 3), dtype=np.float32), non_uniform_alpha], axis=-1)
    bundle = RegionTrackBundle.from_dict(
        {
            "schema_version": 1,
            "kind": "face",
            "src_size": (64, 64),
            "num_frames": 1,
            "num_tracks": 1,
            "crop_boxes": [[[0.0, 0.0, 64.0, 64.0]]],
            "region_rects_norm": [[[0.0, 0.0, 1.0, 1.0]]],
            "frame_weights": [[1.0]],
            "track_areas": [4096.0],
        }
    )
    for dec_5d in (False, True):
        pipe_rgba, _ = _make_refine_stub(channels=64, channelwise=True, decode_ch=4, decode_5d=dec_5d)
        bk_rgba = q21_mod.build_qwenimage21_refine_backend(
            pipe_rgba, prompt_embeds=torch.zeros((1, 2, 4)), _skip_prompt_encode=True
        )
        sliced = rr_mod._decode_and_slice_chunk(
            bk_rgba,
            [torch.zeros((1, 64, 4, 4), dtype=torch.float32)],
            expected_frames=1,
            canvas_h=64,
            canvas_w=64,
        )
        assert sliced.shape == (1, 64, 64, 3)
        assert np.allclose(sliced[0, 0, 0], exp_rgb, atol=1e-5)
        refined_rgba = rr_mod.refine_regions(
            rgba_in,
            bundle,
            backend=bk_rgba,
            config=FaceRefineConfig(enabled=True, steps=1, denoise=0.35, canvas_size=64, adaptive_denoise=False),
            lib=object(),
        )
        assert refined_rgba.shape == (1, 64, 64, 4)
        assert np.allclose(refined_rgba[0, 0, 0, :3], exp_rgb, atol=1e-5)
        assert np.allclose(refined_rgba[..., 3:4], non_uniform_alpha, atol=0.0)

    # load_qwenimage21_pipeline & load_krea2_pipeline load real QuantFuncVAE with 64-ch / 16-ch stats
    fake_lib = FakeV027VaeLib(version=b"0.0.28")
    monkeypatch.setattr(vae_mod, "load_lib", lambda **_kw: fake_lib)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    p_q21_real = _write_safetensors(tmp_path / "q21_pipe.safetensors", _qwen_image21_tensors())
    p_k2_real = _write_safetensors(tmp_path / "k2_pipe.safetensors", _wan21_tensors())

    class _StubPipeCls:
        @classmethod
        def from_pretrained(cls, _m: str, **kw: Any) -> Any:
            return SimpleNamespace(**kw)

    stub_xfm = SimpleNamespace(set_refs_speedup=lambda *_a, **_kw: None, set_vram_budget_mb=lambda *_a, **_kw: None)
    pipe_q21 = q21_mod.load_qwenimage21_pipeline(
        "Qwen/Qwen-Image-2.1",
        vae_path=str(p_q21_real),
        transformer=stub_xfm,
        pipeline_cls=_StubPipeCls,
        attach_hooks=False,
        scheduler=None,
    )
    pipe_k2 = krea2_mod.load_krea2_pipeline(
        "krea/krea-2",
        vae_path=str(p_k2_real),
        transformer=stub_xfm,
        pipeline_cls=_StubPipeCls,
        attach_hooks=False,
        scheduler=None,
    )
    try:
        assert isinstance(pipe_q21.vae, vae_mod.QuantFuncVAE) and len(pipe_q21.vae.config.latents_mean) == 64
        assert isinstance(pipe_k2.vae, vae_mod.QuantFuncVAE) and len(pipe_k2.vae.config.latents_mean) == 16
    finally:
        pipe_q21.vae.close()
        pipe_k2.vae.close()

    # 8. _decode_ltx25_outputs exact tensor values on conv vs omission on na + upfront validation on BOTH
    for tc_flag in (False, True):
        calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

        class _LtxVae:
            dtype = torch.bfloat16
            config = SimpleNamespace(timestep_conditioning=tc_flag)

            def decode(self, *args: Any, _calls: list[Any] = calls, **kw: Any) -> Any:
                _calls.append((args, kw))
                return (torch.zeros((1, 3, 1, 8, 8), dtype=torch.bfloat16),)

        p_ltx = SimpleNamespace(vae=_LtxVae())
        z_ltx = torch.zeros((2, 128, 1, 2, 2), dtype=torch.bfloat16)
        for valid_dt in (0.0, 0.05, 1.0):
            calls.clear()
            ltx25_mod._decode_ltx25_outputs(p_ltx, z_ltx, None, output_type="pt", decode_timestep=valid_dt)
            assert len(calls) == 1
            if tc_flag:
                assert len(calls[0][0]) == 2
                ts_arg = calls[0][0][1]
                assert ts_arg.dtype == torch.bfloat16 and tuple(ts_arg.shape) == (2,)
                assert torch.equal(ts_arg, torch.full((2,), valid_dt, dtype=torch.bfloat16))
            else:
                assert len(calls[0][0]) == 1

        for bad_dt in (True, False, "0.0", 10**400, -0.1, 1.001, 1.5, float("nan"), float("inf"), float("-inf")):
            calls.clear()
            with pytest.raises(ValueError, match="decode_timestep"):
                ltx25_mod._decode_ltx25_outputs(p_ltx, z_ltx, None, output_type="pt", decode_timestep=bad_dt)  # type: ignore[arg-type]
            assert calls == []

    # 9. Full-text L1 model-name scan (including comments!) + arithmetic-geometry AST scan + negative mutations
    def _has_model_name(src: str) -> bool:
        return lh._MODEL_NAME_PATTERN.search(src) is not None

    def _has_arith_geom_int(src: str) -> bool:
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult | ast.FloorDiv | ast.Div | ast.Mod):
                for side in (node.left, node.right):
                    if isinstance(side, ast.Constant) and type(side.value) is int and side.value in lh._SUSPECT_GEOMETRY_INTS:
                        return True
        return False

    norm_src = (REPO_ROOT / "quantfunc" / "core" / "_vae_latent_norm.py").read_text(encoding="utf-8")
    assert not _has_model_name(norm_src), "model name leaked into quantfunc/core/_vae_latent_norm.py"
    assert not _has_arith_geom_int(norm_src), "geometry int arithmetic leaked into quantfunc/core/_vae_latent_norm.py"
    assert _has_model_name("# qwen_image21_causal3d\n")
    assert _has_arith_geom_int("def f(n):\n    return n * 64\n")
