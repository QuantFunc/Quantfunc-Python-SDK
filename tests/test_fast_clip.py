"""Tests for Universal Fast CLIP SDK wrapper, C-API #86..#94 bindings, and loader compatibility."""

from __future__ import annotations

import ctypes
import json
from types import SimpleNamespace
from typing import Any

import pytest


class _MockClipLib:
    """In-memory C-API #86..#94 mock library with strict struct & pointer checks."""

    _qf_engine_version = (0, 0, 28)
    _qf_mock_cpu = True

    def __init__(self, *, sm_arch: int = 89) -> None:
        self.sm_arch = sm_arch
        self.last_error_msg: bytes = b""
        self.auth_configs: list[dict[str, Any]] = []
        self.call_order: list[str] = []
        self.probe_cfgs: list[dict[str, Any]] = []
        self.create_cfgs: list[dict[str, Any]] = []
        self.encode_calls: list[dict[str, Any]] = []
        self.runtime_updates: list[tuple[int, int, int, int]] = []
        self.destroyed_handles: list[int] = []
        self.unload_calls: int = 0
        self.fail_get_info_once: bool = False
        self.info_arch: int = 1
        self.info_fmt: int = 2
        self.info_hidden: int = 128
        self.info_layers: int = 12
        self.info_act_dtype: int = 2
        self.resident_bytes: int = 1024 * 1024 * 256
        self.stats_payload: dict[str, Any] = {
            "encodes": 3,
            "sparse_mode": 0,
            "resident_vram_bytes": 268435456,
        }
        self.next_handle: int = 0x9001

    def qf_version(self) -> bytes:
        return b"0.0.28"

    def qf_last_error(self) -> bytes:
        return self.last_error_msg

    def qf_auth_configure(self, cfg_ptr: Any) -> int:
        from quantfunc.native import capi

        cfg = cfg_ptr._obj
        assert int(cfg.struct_size) == ctypes.sizeof(capi.QFAuthConfig)
        assert int(cfg.device_id) >= 0
        self.auth_configs.append(
            {
                "server_url": cfg.server_url.decode("utf-8") if cfg.server_url else "",
                "api_key": cfg.api_key.decode("utf-8") if cfg.api_key else "",
                "cache_dir": cfg.cache_dir.decode("utf-8") if cfg.cache_dir else "",
                "device_id": int(cfg.device_id),
            }
        )
        self.call_order.append("qf_auth_configure")
        return capi.QF_OK

    @staticmethod
    def _decode_cfg(cfg_ptr: Any) -> dict[str, Any]:
        cfg = cfg_ptr._obj
        from quantfunc.native import capi

        assert int(cfg.struct_size) == ctypes.sizeof(capi.QFClipConfig)
        raw_json = cfg.config_json_utf8.decode("utf-8") if cfg.config_json_utf8 else None
        return {
            "device_id": int(cfg.device_id),
            "attn_mode": int(cfg.attn_mode),
            "sparse_mode": int(cfg.sparse_mode),
            "vram_budget_mb": int(cfg.vram_budget_mb),
            "graph_mode": int(cfg.graph_mode),
            "arch_hint": int(cfg.arch_hint),
            "flags": int(cfg.flags),
            "config_json": json.loads(raw_json) if raw_json else None,
        }

    def _fill_info(self, out_info_ptr: Any) -> int:
        from quantfunc.native import capi

        info = out_info_ptr._obj
        assert int(info.struct_size) == ctypes.sizeof(capi.QFClipInfo)
        supports_sm = 1 if (self.info_fmt != capi.QF_CLIP_FMT_NVFP4 or self.sm_arch >= 120) else 0
        info.arch = self.info_arch
        info.weight_fmt = self.info_fmt
        info.hidden_size = self.info_hidden
        info.num_layers = self.info_layers
        info.num_q_heads = 16
        info.num_kv_heads = 8
        info.head_dim = 64
        info.vocab_size = 151936
        info.act_dtype = self.info_act_dtype
        info.has_vision_tower = 1 if self.info_arch in (1, 2) else 0
        info.supports_current_sm = supports_sm
        info.estimated_weight_bytes = 512 * 1024 * 1024
        return capi.QF_OK

    def qf_clip_probe(self, weights_path: bytes, cfg_ptr: Any, out_info_ptr: Any) -> int:
        from quantfunc.native import capi

        self.call_order.append("qf_clip_probe")
        assert isinstance(weights_path, bytes) and len(weights_path) > 0
        cfg_d = self._decode_cfg(cfg_ptr)
        self.probe_cfgs.append(cfg_d)
        if self.info_fmt == capi.QF_CLIP_FMT_NVFP4 and self.sm_arch < 120:
            self.last_error_msg = b"K_NVFP4_SM: NVFP4 requires SM120"
            return capi.QF_ERR_UNSUPPORTED
        return self._fill_info(out_info_ptr)

    def qf_clip_create(self, weights_path: bytes, cfg_ptr: Any, out_clip_ptr: Any) -> int:
        from quantfunc.native import capi

        self.call_order.append("qf_clip_create")
        assert isinstance(weights_path, bytes) and len(weights_path) > 0
        cfg_d = self._decode_cfg(cfg_ptr)
        self.create_cfgs.append(cfg_d)
        if self.info_fmt == capi.QF_CLIP_FMT_NVFP4 and self.sm_arch < 120:
            self.last_error_msg = b"K_NVFP4_SM: NVFP4 requires SM120"
            return capi.QF_ERR_UNSUPPORTED
        hdl = self.next_handle
        self.next_handle += 1
        out_clip_ptr._obj.value = hdl
        return capi.QF_OK

    def qf_clip_destroy(self, clip: Any) -> None:
        val = clip.value if hasattr(clip, "value") else int(clip)
        self.destroyed_handles.append(val)

    def qf_clip_get_info(self, _clip: Any, out_info_ptr: Any) -> int:
        from quantfunc.native import capi

        if self.fail_get_info_once:
            self.fail_get_info_once = False
            self.last_error_msg = b"TE_ARCH_UNSUP: mocked info failure"
            return capi.QF_ERR_UNSUPPORTED
        return self._fill_info(out_info_ptr)

    def qf_clip_encode(self, _clip: Any, params_ptr: Any) -> int:
        import torch

        from quantfunc.native import capi

        p = params_ptr._obj
        assert int(p.struct_size) == ctypes.sizeof(capi.QFClipEncodeParams)
        assert (int(p.flags) & ~capi.QF_CLIP_FLAG_KNOWN_MASK) == 0
        has_ids = bool(p.input_ids_host)
        has_emb = bool(p.inputs_embeds_dev)
        assert has_ids != has_emb
        assert int(p.out_hidden_dev or 0) != 0 and int(p.out_hidden_bytes) > 0
        if (int(p.flags) & capi.QF_CLIP_FLAG_RETURN_POOLED) != 0:
            assert int(p.out_pooled_dev or 0) != 0 and int(p.out_pooled_bytes) > 0
            assert int(p.out_pooled_dev) != int(p.out_hidden_dev)

        tap_vals: list[int] = []
        if int(p.num_taps) > 0 and p.tap_layers_host:
            tap_vals = [int(p.tap_layers_host[i]) for i in range(int(p.num_taps))]

        pos_vals: list[int] = []
        if p.position_ids_host:
            axes = 3 if (int(p.flags) & capi.QF_CLIP_FLAG_HAS_MROPE_3D) != 0 else 1
            cnt = axes * int(p.batch_size) * int(p.seq_len)
            pos_vals = [int(p.position_ids_host[i]) for i in range(cnt)]

        ds_ptrs: list[int] = []
        ds_bytes: list[bytes] = []
        if int(p.num_deepstack) > 0 and p.deepstack_embeds_dev:
            ds_ptrs = [int(p.deepstack_embeds_dev[i]) for i in range(int(p.num_deepstack))]
            if self._qf_mock_cpu:
                ds_eb = 4 if self.info_act_dtype == capi.QF_DTYPE_FP32 else 2
                ds_nbytes = int(p.num_visual_tokens) * int(self.info_hidden) * ds_eb
                ds_bytes = [ctypes.string_at(ptr, ds_nbytes) for ptr in ds_ptrs]

        if not self._qf_mock_cpu:
            self.encode_calls.append(
                {
                    "flags": int(p.flags),
                    "batch_size": int(p.batch_size),
                    "seq_len": int(p.seq_len),
                    "out_hidden_bytes": int(p.out_hidden_bytes),
                    "out_pooled_bytes": int(p.out_pooled_bytes),
                    "tap_vals": tap_vals,
                    "single_int_pre_norm": int(p.single_int_pre_norm),
                    "pos_vals": pos_vals,
                    "ds_ptrs": ds_ptrs,
                    "num_visual_tokens": int(p.num_visual_tokens),
                    "stream_native": int(p.stream_native or 0),
                }
            )
            return capi.QF_OK

        out_dt = (
            torch.float32
            if (int(p.flags) & capi.QF_CLIP_FLAG_OUTPUT_FP32) != 0
            else (torch.float16 if self.info_act_dtype == capi.QF_DTYPE_FP16 else torch.bfloat16)
        )
        eb = 4 if out_dt == torch.float32 else 2
        n_hid = int(p.out_hidden_bytes) // eb
        hid_fill = torch.full((n_hid,), 0.75, dtype=out_dt)
        ctypes.memmove(int(p.out_hidden_dev), hid_fill.data_ptr(), int(p.out_hidden_bytes))
        if (int(p.flags) & capi.QF_CLIP_FLAG_RETURN_POOLED) != 0:
            n_pool = int(p.out_pooled_bytes) // eb
            pool_fill = torch.full((n_pool,), 0.25, dtype=out_dt)
            ctypes.memmove(int(p.out_pooled_dev), pool_fill.data_ptr(), int(p.out_pooled_bytes))

        self.encode_calls.append(
            {
                "flags": int(p.flags),
                "batch_size": int(p.batch_size),
                "seq_len": int(p.seq_len),
                "has_ids": has_ids,
                "has_emb": has_emb,
                "emb_dtype": int(p.inputs_embeds_dtype),
                "out_hidden_bytes": int(p.out_hidden_bytes),
                "out_pooled_bytes": int(p.out_pooled_bytes),
                "tap_vals": tap_vals,
                "single_int_pre_norm": int(p.single_int_pre_norm),
                "pos_vals": pos_vals,
                "ds_ptrs": ds_ptrs,
                "ds_bytes": ds_bytes,
                "num_visual_tokens": int(p.num_visual_tokens),
                "stream_native": int(p.stream_native or 0),
            }
        )
        return capi.QF_OK

    def qf_clip_set_runtime_options(
        self, _clip: Any, attn: int, sparse: int, graph: int, budget: int
    ) -> int:
        from quantfunc.native import capi

        self.runtime_updates.append((int(attn), int(sparse), int(graph), int(budget)))
        return capi.QF_OK

    def qf_clip_unload_vram(self, _clip: Any, out_freed: Any) -> int:
        from quantfunc.native import capi

        self.unload_calls += 1
        freed = self.resident_bytes
        self.resident_bytes = 0
        out_freed._obj.value = freed
        return capi.QF_OK

    def qf_clip_resident_vram_bytes(self, _clip: Any, out_bytes: Any) -> int:
        from quantfunc.native import capi

        out_bytes._obj.value = self.resident_bytes
        return capi.QF_OK

    def qf_clip_get_stats(self, _clip: Any, out_json: Any, cap: int, out_len: Any) -> int:
        from quantfunc.native import capi

        raw = json.dumps(self.stats_payload).encode("utf-8") + b"\x00"
        if out_len is not None:
            out_len._obj.value = len(raw)
        if out_json is None:
            return capi.QF_OK
        ptr = out_json.value if hasattr(out_json, "value") else int(out_json)
        if int(cap) < len(raw):
            if int(cap) > 0 and ptr:
                ctypes.memmove(ptr, raw[: int(cap) - 1] + b"\x00", int(cap))
            self.last_error_msg = b"CA_CLPS_CAP: out_json_capacity too small"
            return capi.QF_ERR_INVALID_ARG
        ctypes.memmove(ptr, raw, len(raw))
        return capi.QF_OK


def test_clip_capi_abi_layouts_and_legacy_loader_compat(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify exact #86..#94 signatures, enum constants, lazy exports, and legacy engine degradation."""
    import quantfunc
    from quantfunc.models import FastClipEncoder
    from quantfunc.native import capi, errors, loader

    names = [sym for sym, _, _ in capi._OPTIONAL_CLIP_CAPI_SIGNATURES]
    assert names == [
        "qf_clip_probe",
        "qf_clip_create",
        "qf_clip_destroy",
        "qf_clip_get_info",
        "qf_clip_encode",
        "qf_clip_set_runtime_options",
        "qf_clip_unload_vram",
        "qf_clip_resident_vram_bytes",
        "qf_clip_get_stats",
    ]
    assert capi.QF_CLIP_ATTN_AUTO == 0 and capi.QF_CLIP_ATTN_INT4 == 3
    assert capi.QF_CLIP_SPARSE_OFF == 0 and capi.QF_CLIP_SPARSE_BALANCED == 1 and capi.QF_CLIP_SPARSE_FAST == 2
    assert capi.QF_CLIP_FMT_UNKNOWN == 0 and capi.QF_CLIP_FMT_NVFP4 == 1
    assert capi.QF_CLIP_FMT_INT8_CONVROT == 2 and capi.QF_CLIP_FMT_A8W4 == 3
    assert capi.QF_CLIP_FMT_MIXED == 4 and capi.QF_CLIP_FMT_CONVROT_W4A8 == 5
    assert capi.QF_CLIP_FMT_SYM_INT4 == 6 and capi.QF_CLIP_FMT_FP8 == 7 and capi.QF_CLIP_FMT_DENSE == 8
    assert capi.QF_CLIP_ARCH_UNKNOWN == 0 and capi.QF_CLIP_ARCH_UMT5 == 6
    assert capi.QF_CLIP_CFG_FLAG_NVFP4_W4A16_EXEC == (1 << 1)
    assert capi.QF_CLIP_CFG_FLAG_NVFP4_MXFP8_EXEC == (1 << 2)
    assert capi.QF_CLIP_CFG_FLAG_KNOWN_MASK == 0x7
    assert capi.QF_CLIP_FLAG_VISION_ENCODE == (1 << 7)
    assert capi.QF_CLIP_FLAG_KNOWN_MASK == 0xFF

    assert [f[0] for f in capi.QFClipConfig._fields_] == [
        "struct_size",
        "device_id",
        "attn_mode",
        "sparse_mode",
        "vram_budget_mb",
        "graph_mode",
        "arch_hint",
        "flags",
        "config_json_utf8",
    ]
    assert [f[0] for f in capi.QFClipInfo._fields_] == [
        "struct_size",
        "arch",
        "weight_fmt",
        "hidden_size",
        "num_layers",
        "num_q_heads",
        "num_kv_heads",
        "head_dim",
        "vocab_size",
        "act_dtype",
        "has_vision_tower",
        "supports_current_sm",
        "estimated_weight_bytes",
    ]
    assert [f[0] for f in capi.QFClipEncodeParams._fields_] == [
        "struct_size",
        "flags",
        "batch_size",
        "seq_len",
        "input_ids_host",
        "inputs_embeds_dev",
        "inputs_embeds_dtype",
        "attention_mask_host",
        "position_ids_host",
        "visual_pos_mask_host",
        "deepstack_embeds_dev",
        "num_deepstack",
        "num_visual_tokens",
        "tap_layers_host",
        "num_taps",
        "single_int_pre_norm",
        "out_hidden_dev",
        "out_hidden_bytes",
        "out_pooled_dev",
        "out_pooled_bytes",
        "stream_native",
    ]
    if ctypes.sizeof(ctypes.c_void_p) == 8:
        assert ctypes.sizeof(capi.QFClipInfo) == 56
        assert ctypes.sizeof(capi.QFClipEncodeParams) == 136
        assert ctypes.sizeof(capi.QFClipEncodeParamsV2) == 200

    # Lazy facade exports match quantfunc.models.clip
    assert quantfunc.FastClipEncoder is FastClipEncoder
    assert quantfunc.has_native_clip_api is loader.has_native_clip_api
    assert callable(quantfunc.load_fast_clip)

    # Removing any 1 of the 9 CLIP symbols leaves loader._bind passing cleanly and has_native_clip_api False
    for missing_sym in names:
        legacy = SimpleNamespace()
        for cname, _, _ in capi._CAPI_SIGNATURES:
            fn = lambda *_a, **_kw: 0  # noqa: E731
            fn.restype = None  # type: ignore[attr-defined]
            fn.argtypes = None  # type: ignore[attr-defined]
            setattr(legacy, cname, fn)
        for sname, _, _ in capi._OPTIONAL_CLIP_CAPI_SIGNATURES:
            if sname == missing_sym:
                continue
            fn = lambda *_a, **_kw: 0  # noqa: E731
            fn.restype = None  # type: ignore[attr-defined]
            fn.argtypes = None  # type: ignore[attr-defined]
            setattr(legacy, sname, fn)
        loader._bind(legacy)
        assert loader.has_native_clip_api(legacy) is False
        with pytest.raises(errors.UnsupportedError, match="Fast CLIP"):
            FastClipEncoder.probe("clip.safetensors", lib=legacy)

    monkeypatch.setattr(loader, "load_lib", lambda **_kw: _MockClipLib())
    info = FastClipEncoder.probe("clip.safetensors")
    assert info.arch == "qwen3" and info.weight_format == "int8_convrot"


def test_fast_clip_probe_formats_sm120_nvfp4_and_lifecycle(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify probe, default sparse_attn='off'/attn='auto', NVFP4 <SM120 rejection, stats, and leak-free close."""
    from quantfunc.models.clip import FastClipEncoder, load_fast_clip
    from quantfunc.native import capi, errors, loader

    lib = _MockClipLib(sm_arch=89)
    info = FastClipEncoder.probe(
        "qwen3.safetensors",
        device_id=0,
        attention_backend="auto",
        sparse_attn="off",
        respect_full_prec_mm=False,
        config_json={"num_hidden_layers": 12},
        lib=lib,
    )
    assert info.arch == "qwen3"
    assert info.weight_format == "int8_convrot"
    assert info.hidden_size == 128
    assert info.supports_current_sm is True
    assert lib.probe_cfgs[-1]["attn_mode"] == capi.QF_CLIP_ATTN_AUTO
    assert lib.probe_cfgs[-1]["sparse_mode"] == capi.QF_CLIP_SPARSE_OFF
    assert lib.probe_cfgs[-1]["flags"] == 0
    assert lib.probe_cfgs[-1]["config_json"] == {"num_hidden_layers": 12}

    # Default constructor MUST keep sparse_mode=OFF and default attn_mode=INT8
    with load_fast_clip("qwen3.safetensors", lib=lib) as enc:
        assert lib.create_cfgs[-1]["sparse_mode"] == capi.QF_CLIP_SPARSE_OFF
        assert lib.create_cfgs[-1]["attn_mode"] == capi.QF_CLIP_ATTN_INT8
        assert enc.resident_vram_bytes() == 268435456
        stats = enc.stats()
        assert stats["encodes"] == 3 and stats["resident_vram_bytes"] == 268435456
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(
                lib,
                "qf_clip_get_stats",
                lambda _h, buf, cap, out_len: (
                    setattr(out_len._obj, "value", 1),
                    ctypes.memset(int(buf.value), 0, 1) if buf is not None and int(cap) >= 1 else None,
                    capi.QF_OK,
                )[-1],
            )
            assert enc.stats() == {}
        with pytest.MonkeyPatch.context() as mp:
            def _trunc_stats(_h: Any, buf: Any, _cap: int, out_len: Any) -> int:
                out_len._obj.value = 64
                if buf is None:
                    return capi.QF_OK
                lib.last_error_msg = b"CA_CLPS_CAP: truncated stats buffer"
                return capi.QF_ERR_INVALID_ARG

            mp.setattr(lib, "qf_clip_get_stats", _trunc_stats)
            with pytest.raises(errors.InvalidArgError, match="CA_CLPS_CAP"):
                enc.stats()
        enc.set_runtime_options(attention_backend="int8", sparse_attn="balanced", graph_mode="on", vram_budget_mb=4096)
        assert lib.runtime_updates[-1] == (capi.QF_CLIP_ATTN_INT8, capi.QF_CLIP_SPARSE_BALANCED, 2, 4096)
        freed = enc.unload_vram()
        assert freed == 268435456 and enc.resident_vram_bytes() == 0
    # Double close is idempotent; qf_clip_destroy called only once
    enc.close()
    assert len(lib.destroyed_handles) == 1 and enc.is_closed
    with pytest.raises(RuntimeError, match="closed"):
        enc.resident_vram_bytes()

    # M08 / respect_full_prec_mm config flag bit + SM<120 NVFP4 fail-closed
    FastClipEncoder.probe("qwen3.safetensors", respect_full_prec_mm=True, lib=lib)
    assert lib.probe_cfgs[-1]["flags"] == capi.QF_CLIP_CFG_FLAG_RESPECT_FULL_PREC_MM

    lib.info_fmt = capi.QF_CLIP_FMT_NVFP4
    with pytest.raises(errors.UnsupportedError, match="K_NVFP4_SM"):
        FastClipEncoder.probe("qwen_nvfp4.safetensors", lib=lib)
    with pytest.raises(errors.UnsupportedError, match="K_NVFP4_SM"):
        FastClipEncoder("qwen_nvfp4.safetensors", lib=lib)

    lib_sm120 = _MockClipLib(sm_arch=120)
    lib_sm120.info_fmt = capi.QF_CLIP_FMT_NVFP4
    assert FastClipEncoder.probe("qwen_nvfp4.safetensors", lib=lib_sm120).supports_current_sm is True

    # get_info failure during __init__ destroys created handle (zero leak)
    lib.info_fmt = capi.QF_CLIP_FMT_A8W4
    lib.fail_get_info_once = True
    destroyed_before = len(lib.destroyed_handles)
    with pytest.raises(errors.UnsupportedError, match="TE_ARCH_UNSUP"):
        FastClipEncoder("bad_arch.safetensors", lib=lib)
    assert len(lib.destroyed_handles) == destroyed_before + 1

    # Auto-discovery when lib=None
    monkeypatch.setattr(loader, "load_lib", lambda **_kw: lib)
    with FastClipEncoder.from_pretrained("auto_disc.safetensors") as enc_auto:
        assert enc_auto.info.weight_format == "a8w4"


def test_fast_clip_encode_all_7_flags_taps_mrope_deepstack_and_right_pad_truncation() -> None:
    """Cover all 7 QF_CLIP_FLAG_* bits (M23..M28), tap shapes, M-RoPE, DeepStack, embeds XOR, and unload."""
    torch = pytest.importorskip("torch")
    from quantfunc.models.clip import FastClipEncoder
    from quantfunc.native import capi

    lib = _MockClipLib()
    with FastClipEncoder("qwen3_vl.safetensors", offload_mode="resident", lib=lib) as enc:
        # 1) Default encode: bf16 [B, S, H]
        out_def = enc.encode(torch.tensor([[1, 2, 3, 4]], dtype=torch.int32))
        assert tuple(out_def.shape) == (1, 4, 128) and out_def.dtype == torch.bfloat16
        assert lib.encode_calls[-1]["flags"] == 0

        # 2) M23 (OUTPUT_FP32) + M24 (RETURN_POOLED) + M25 (FORCE_DENSE) + FINAL_NORM_TAPS + single int tap
        hid_f32, pooled_f32 = enc(
            torch.tensor([[10, 20, 30]], dtype=torch.int32),
            tap_layers=-2,
            final_norm_taps=True,
            output_fp32=True,
            return_pooled=True,
            force_dense=True,
            unload_after_encode=True,
        )
        assert tuple(hid_f32.shape) == (1, 3, 128) and hid_f32.dtype == torch.float32
        assert tuple(pooled_f32.shape) == (1, 128) and pooled_f32.dtype == torch.float32
        assert torch.allclose(hid_f32, torch.full_like(hid_f32, 0.75))
        assert torch.allclose(pooled_f32, torch.full_like(pooled_f32, 0.25))
        rec = lib.encode_calls[-1]
        assert rec["single_int_pre_norm"] == 1 and rec["tap_vals"] == [-2]
        assert rec["flags"] == (
            capi.QF_CLIP_FLAG_FINAL_NORM_TAPS
            | capi.QF_CLIP_FLAG_OUTPUT_FP32
            | capi.QF_CLIP_FLAG_RETURN_POOLED
            | capi.QF_CLIP_FLAG_FORCE_DENSE
        )
        assert lib.unload_calls == 1

        # 3) Multi-tap list & "all" stack (L+1 = 13)
        out_list = enc.encode(torch.tensor([[1, 2], [3, 4]], dtype=torch.int32), tap_layers=[2, 6, 10])
        assert tuple(out_list.shape) == (2, 3, 2, 128)
        assert lib.encode_calls[-1]["single_int_pre_norm"] == 0 and lib.encode_calls[-1]["tap_vals"] == [2, 6, 10]

        out_all = enc.encode(torch.tensor([[1, 2]], dtype=torch.int32), tap_layers="all")
        assert tuple(out_all.shape) == (1, 13, 2, 128)
        assert (lib.encode_calls[-1]["flags"] & capi.QF_CLIP_FLAG_OUTPUT_ALL_STACK) != 0

        # 4) M28: TRUNCATE_RIGHT_PAD trims right zeros ([1,1,1,0,0] -> 3) while STRICTLY preserving left pad ([0,0,1,1,1] -> 5)
        right_pad_out = enc.encode(
            torch.tensor([[1, 2, 3, 0, 0]], dtype=torch.int32),
            attention_mask=torch.tensor([[1, 1, 1, 0, 0]], dtype=torch.int32),
            truncate_right_pad=True,
        )
        assert tuple(right_pad_out.shape) == (1, 3, 128)
        assert (lib.encode_calls[-1]["flags"] & capi.QF_CLIP_FLAG_TRUNCATE_RIGHT_PAD) != 0

        left_pad_out = enc.encode(
            torch.tensor([[0, 0, 10, 11, 12]], dtype=torch.int32),
            attention_mask=torch.tensor([[0, 0, 1, 1, 1]], dtype=torch.int32),
            truncate_right_pad=True,
        )
        assert tuple(left_pad_out.shape) == (1, 5, 128)

        # Mixed batch retains max active end across rows; all-zero mask keeps s_eff == 1
        mixed_out = enc.encode(
            torch.tensor([[1, 2, 0, 0, 0], [3, 4, 5, 6, 0]], dtype=torch.int32),
            attention_mask=torch.tensor([[1, 1, 0, 0, 0], [1, 1, 1, 1, 0]], dtype=torch.int32),
            truncate_right_pad=True,
        )
        assert tuple(mixed_out.shape) == (2, 4, 128)
        all_zero_out = enc.encode(
            torch.tensor([[0, 0, 0, 0]], dtype=torch.int32),
            attention_mask=torch.tensor([[0, 0, 0, 0]], dtype=torch.int32),
            truncate_right_pad=True,
        )
        assert tuple(all_zero_out.shape) == (1, 1, 128)

        # 5) M26 (3D M-RoPE position_ids) + Qwen3-VL DeepStack + inputs_embeds XOR
        pos_3d = torch.arange(3 * 1 * 4, dtype=torch.int32).reshape(3, 1, 4)
        vis_mask = torch.tensor([[1, 0, 1, 0]], dtype=torch.uint8)
        ds = [torch.randn((2, 128), dtype=torch.bfloat16) for _ in range(2)]
        embeds = torch.randn((1, 4, 128), dtype=torch.bfloat16)
        out_emb = enc.encode(
            inputs_embeds=embeds,
            position_ids=pos_3d,
            visual_pos_mask=vis_mask,
            deepstack_embeds=ds,
        )
        assert tuple(out_emb.shape) == (1, 4, 128)
        rec_emb = lib.encode_calls[-1]
        assert rec_emb["has_emb"] is True and rec_emb["has_ids"] is False
        assert rec_emb["emb_dtype"] == capi.QF_DTYPE_BF16
        assert (rec_emb["flags"] & capi.QF_CLIP_FLAG_HAS_MROPE_3D) != 0
        assert len(rec_emb["ds_ptrs"]) == 2 and rec_emb["num_visual_tokens"] == 2
        assert len(rec_emb["pos_vals"]) == 12


def test_fast_clip_negative_validation_and_engine_errors() -> None:
    """Verify strict client & engine error boundaries (enum checks, XOR, DeepStack, QF_ERR_BUSY)."""
    torch = pytest.importorskip("torch")
    from quantfunc.models.clip import FastClipEncoder
    from quantfunc.native import capi, errors

    lib = _MockClipLib()
    with pytest.raises(ValueError, match="attention_backend"):
        FastClipEncoder("w.safetensors", attention_backend="fp8", lib=lib)
    with pytest.raises(ValueError, match="sparse_attn"):
        FastClipEncoder("w.safetensors", sparse_attn="ultra", lib=lib)
    with pytest.raises(ValueError, match="graph_mode"):
        FastClipEncoder("w.safetensors", graph_mode="always", lib=lib)
    with pytest.raises(ValueError, match="offload_mode"):
        FastClipEncoder("w.safetensors", offload_mode="disk", lib=lib)
    with pytest.raises(ValueError, match="arch"):
        FastClipEncoder("w.safetensors", arch="gpt2", lib=lib)
    with pytest.raises(ValueError, match="device_id"):
        FastClipEncoder("w.safetensors", device_id=-1, lib=lib)
    with pytest.raises(ValueError, match="1 MiB"):
        FastClipEncoder("w.safetensors", config_json="x" * ((1 << 20) + 1), lib=lib)
    with pytest.raises(ValueError, match="NUL"):
        FastClipEncoder("bad\x00.safetensors", lib=lib)
    with pytest.raises(ValueError, match="NUL"):
        FastClipEncoder("w.safetensors", config_json='{"k":"v\x00"}', lib=lib)
    with pytest.raises(ValueError, match="NUL"):
        FastClipEncoder("w.safetensors", config_json={"k": "v\x00"}, lib=lib)

    with FastClipEncoder("w.safetensors", lib=lib) as enc:
        with pytest.raises(ValueError, match="Exactly one"):
            enc.encode()
        with pytest.raises(ValueError, match="Exactly one"):
            enc.encode(torch.ones((1, 2), dtype=torch.int32), inputs_embeds=torch.zeros((1, 2, 128), dtype=torch.bfloat16))
        with pytest.raises(ValueError, match="batch_size and seq_len"):
            enc.encode(torch.empty((0, 2), dtype=torch.int32))
        with pytest.raises(ValueError, match="batch_size and seq_len"):
            enc.encode(torch.empty((1, 0), dtype=torch.int32))
        for bad_ids in (
            torch.ones((1, 2), dtype=torch.float32),
            torch.ones((1, 2), dtype=torch.bool),
            [[1.5, 2.0]],
            [[True, False]],
        ):
            with pytest.raises(TypeError, match="integer"):
                enc.encode(bad_ids)
        for bad_taps in ([True], b"0", bytearray(b"0")):
            with pytest.raises(TypeError, match="tap_layers"):
                enc.encode(torch.ones((1, 2), dtype=torch.int32), tap_layers=bad_taps)
        with pytest.raises(ValueError, match="bfloat16 or torch.float16"):
            enc.encode(inputs_embeds=torch.zeros((1, 2, 128), dtype=torch.float32))
        with pytest.raises(ValueError, match="128"):
            enc.encode(inputs_embeds=torch.zeros((1, 2, 64), dtype=torch.bfloat16))
        with pytest.raises(ValueError, match="attention_mask"):
            enc.encode(torch.ones((1, 3), dtype=torch.int32), attention_mask=torch.ones((1, 2), dtype=torch.int32))
        with pytest.raises(ValueError, match="position_ids"):
            enc.encode(torch.ones((1, 3), dtype=torch.int32), position_ids=torch.zeros((2, 1, 3), dtype=torch.int32))
        with pytest.raises(ValueError, match="has_mrope_3d"):
            enc.encode(
                torch.ones((1, 3), dtype=torch.int32),
                position_ids=torch.zeros((3, 1, 3), dtype=torch.int32),
                has_mrope_3d=False,
            )
        with pytest.raises(ValueError, match="visual_pos_mask"):
            enc.encode(
                torch.ones((1, 3), dtype=torch.int32),
                deepstack_embeds=[torch.zeros((1, 128), dtype=torch.bfloat16)],
            )
        with pytest.raises(ValueError, match="at most 3"):
            enc.encode(
                torch.ones((1, 3), dtype=torch.int32),
                visual_pos_mask=torch.tensor([[1, 0, 0]], dtype=torch.uint8),
                deepstack_embeds=[torch.zeros((1, 128), dtype=torch.bfloat16) for _ in range(4)],
            )
        with pytest.raises(ValueError, match="must not be empty"):
            enc.encode(torch.ones((1, 2), dtype=torch.int32), tap_layers=[])

        # Engine QF_ERR_BUSY -> EngineBusyError & qf_last_error propagation
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(lib, "qf_last_error", lambda: b"CA_CLP_BUSY: concurrent encode blocked")
            mp.setattr(lib, "qf_clip_encode", lambda _h, _p: capi.QF_ERR_BUSY)
            with pytest.raises(errors.EngineBusyError, match="CA_CLP_BUSY"):
                enc.encode(torch.ones((1, 2), dtype=torch.int32))


def test_fast_clip_cuda_stream_and_device_staging() -> None:
    """Verify CUDA stream_native propagation, device output allocation, and missing-CUDA guard."""
    torch = pytest.importorskip("torch")
    from quantfunc.models.clip import FastClipEncoder

    lib = _MockClipLib()
    lib._qf_mock_cpu = False
    lib._qf_requires_device_ptrs = True

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: False)
        with FastClipEncoder("w.safetensors", lib=lib) as enc_nocuda:
            with pytest.raises(RuntimeError, match="requires a CUDA device"):
                enc_nocuda.encode(torch.ones((1, 2), dtype=torch.int32))

    # CPU-safe check: CUDA default stream (cuda_stream == 0) MUST map to legacy sentinel 1; CPU -> 0/None
    lib_cpu = _MockClipLib()
    with FastClipEncoder("w.safetensors", lib=lib_cpu) as enc_cpu:
        enc_cpu.encode(torch.ones((1, 2), dtype=torch.int32))
        assert lib_cpu.encode_calls[-1]["stream_native"] == 0

    from types import SimpleNamespace

    orig_empty_cpu = torch.empty
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: True)
        mp.setattr(torch.cuda, "device_count", lambda: 1)
        mp.setattr(torch.cuda, "current_stream", lambda _d=None: SimpleNamespace(cuda_stream=0))
        mp.setattr(
            torch,
            "empty",
            lambda *a, **kw: orig_empty_cpu(
                *a, **{**kw, "device": torch.device("cpu")} if isinstance(kw.get("device"), torch.device) else kw
            ),
        )
        with FastClipEncoder("w.safetensors", lib=lib) as enc_def_mock:
            enc_def_mock.encode(torch.ones((1, 2), dtype=torch.int32))
            assert lib.encode_calls[-1]["stream_native"] == 1

    if torch.cuda.is_available():
        cuda_s = torch.cuda.Stream()
        with FastClipEncoder("w.safetensors", lib=lib) as enc_cuda:
            with torch.cuda.stream(cuda_s):
                hid, pool = enc_cuda.encode(
                    inputs_embeds=torch.randn((1, 4, 128), dtype=torch.bfloat16),
                    return_pooled=True,
                )
            assert hid.is_cuda and pool.is_cuda
            assert tuple(hid.shape) == (1, 4, 128) and tuple(pool.shape) == (1, 128)
            assert lib.encode_calls[-1]["stream_native"] == int(cuda_s.cuda_stream) != 0

            with torch.cuda.stream(torch.cuda.default_stream()):
                _ = enc_cuda.encode(inputs_embeds=torch.randn((1, 4, 128), dtype=torch.bfloat16))
            assert lib.encode_calls[-1]["stream_native"] == 1

        bad_dev = int(torch.cuda.device_count()) + 1
        with FastClipEncoder("w.safetensors", device_id=bad_dev, lib=lib) as enc_bad:
            with pytest.raises(RuntimeError, match="unavailable"):
                enc_bad.encode(torch.ones((1, 2), dtype=torch.int32))

        # Cross-GPU staging: cuda:0 inputs passed to device_id=1 encoder must align to cuda:1
        to_targets: list[Any] = []
        empty_targets: list[Any] = []
        stream_targets: list[Any] = []
        orig_to = torch.Tensor.to
        orig_empty = torch.empty
        orig_cur_stream = torch.cuda.current_stream

        def _fake_to(self: Any, *args: Any, **kwargs: Any) -> Any:
            dev = kwargs.get("device")
            if dev is None and args and isinstance(args[0], torch.device):
                dev = args[0]
            if isinstance(dev, torch.device) and dev == torch.device("cuda:1"):
                to_targets.append(dev)
                return orig_to(self, device=torch.device("cuda:0"))
            return orig_to(self, *args, **kwargs)

        def _fake_empty(*args: Any, **kwargs: Any) -> Any:
            dev = kwargs.get("device")
            if isinstance(dev, torch.device) and dev == torch.device("cuda:1"):
                empty_targets.append(dev)
                return orig_empty(*args, **{**kwargs, "device": torch.device("cuda:0")})
            return orig_empty(*args, **kwargs)

        def _fake_stream(device: Any = None) -> Any:
            if isinstance(device, torch.device) and device == torch.device("cuda:1"):
                stream_targets.append(device)
                return cuda_s
            return orig_cur_stream(device)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(torch.cuda, "device_count", lambda: 2)
            mp.setattr(torch.Tensor, "to", _fake_to)
            mp.setattr(torch, "empty", _fake_empty)
            mp.setattr(torch.cuda, "current_stream", _fake_stream)
            with FastClipEncoder("w.safetensors", device_id=1, lib=lib) as enc_gpu1:
                emb0 = torch.randn((1, 4, 128), dtype=torch.bfloat16, device="cuda:0")
                ds0 = [torch.randn((2, 128), dtype=torch.bfloat16, device="cuda:0")]
                vis0 = torch.tensor([[1, 0, 1, 0]], dtype=torch.uint8)
                hid1 = enc_gpu1.encode(inputs_embeds=emb0, visual_pos_mask=vis0, deepstack_embeds=ds0)
                assert tuple(hid1.shape) == (1, 4, 128)
        assert to_targets == [torch.device("cuda:1"), torch.device("cuda:1")]
        assert empty_targets == [torch.device("cuda:1")]
        assert stream_targets == [torch.device("cuda:1")]


def test_gemma3_arch_enum_and_config_json() -> None:
    """T30: Verify QF_CLIP_ARCH_GEMMA3=7, native __all__ symmetry, bidirectional mapping, config_json, and mutations."""
    import quantfunc.native as qf_native
    from quantfunc.models import clip
    from quantfunc.native import capi, errors

    # 1. Positive: enum values frozen (existing 0..6 unchanged, GEMMA3 appended at 7) & __all__ symmetry
    assert capi.QF_CLIP_ARCH_UNKNOWN == 0
    assert capi.QF_CLIP_ARCH_QWEN3 == 1
    assert capi.QF_CLIP_ARCH_QWEN25_VL == 2
    assert capi.QF_CLIP_ARCH_MISTRAL == 3
    assert capi.QF_CLIP_ARCH_LLAMA == 4
    assert capi.QF_CLIP_ARCH_GEMMA4 == 5
    assert capi.QF_CLIP_ARCH_UMT5 == 6
    assert capi.QF_CLIP_ARCH_GEMMA3 == 7
    assert qf_native.QF_CLIP_ARCH_GEMMA3 == 7
    assert qf_native.QF_CLIP_ARCH_GEMMA3 == capi.QF_CLIP_ARCH_GEMMA3
    assert "QF_CLIP_ARCH_GEMMA3" in capi.__all__
    assert "QF_CLIP_ARCH_GEMMA3" in qf_native.__all__
    assert set(capi.__all__).issubset(set(qf_native.__all__))
    assert len(capi._OPTIONAL_CLIP_CAPI_SIGNATURES) == 9

    # 2. Positive: bidirectional mapping ("gemma3" <-> 7) & config_json passthrough on probe + create
    assert clip.CLIP_ARCH_MAP["gemma3"] == capi.QF_CLIP_ARCH_GEMMA3 == 7
    assert clip._CLIP_ARCH_NAMES[capi.QF_CLIP_ARCH_GEMMA3] == "gemma3"
    assert clip.CLIP_ARCH_MAP["gemma4"] == capi.QF_CLIP_ARCH_GEMMA4 == 5
    assert clip.CLIP_ARCH_MAP["umt5"] == capi.QF_CLIP_ARCH_UMT5 == 6

    lib = _MockClipLib(sm_arch=89)
    lib.info_arch = capi.QF_CLIP_ARCH_GEMMA3
    gemma3_cfg = {
        "model_type": "gemma3",
        "rms_norm_add": True,
        "sliding_window": 1024,
        "rope_parameters": {
            "full_attention": {"rope_theta": 1000000.0},
            "sliding_attention": {"rope_theta": 10000.0},
        },
        "rope_scaling": {"factor": 8.0},
    }

    info = clip.FastClipEncoder.probe(
        "gemma3_12b.safetensors",
        arch="gemma3",
        config_json=gemma3_cfg,
        lib=lib,
    )
    assert info.arch == "gemma3"
    assert info.arch_id == capi.QF_CLIP_ARCH_GEMMA3 == 7
    assert lib.probe_cfgs[-1]["arch_hint"] == capi.QF_CLIP_ARCH_GEMMA3
    assert lib.probe_cfgs[-1]["config_json"] == gemma3_cfg

    # Case/whitespace normalization & JSON string config_json passthrough
    info_norm = clip.FastClipEncoder.probe(
        "gemma3_12b.safetensors",
        arch="  Gemma3  ",
        config_json=json.dumps(gemma3_cfg),
        lib=lib,
    )
    assert info_norm.arch == "gemma3" and info_norm.arch_id == 7
    assert lib.probe_cfgs[-1]["arch_hint"] == 7
    assert lib.probe_cfgs[-1]["config_json"] == gemma3_cfg

    with clip.load_fast_clip(
        "gemma3_12b.safetensors",
        arch="gemma3",
        config_json=gemma3_cfg,
        lib=lib,
    ) as enc:
        assert enc.info.arch == "gemma3"
        assert enc.info.arch_id == 7
        assert lib.create_cfgs[-1]["arch_hint"] == 7
        assert lib.create_cfgs[-1]["config_json"] == gemma3_cfg
        refreshed = enc.get_info()
        assert refreshed.arch == "gemma3" and refreshed.arch_id == 7

    # 3. Negative: unknown arch strings fail closed; out-of-range arch_id does not mislabel as gemma3
    for bad_arch in ("gemma99", "gemma", ""):
        with pytest.raises(ValueError, match="arch"):
            clip.FastClipEncoder.probe("gemma3_12b.safetensors", arch=bad_arch, lib=lib)
        with pytest.raises(ValueError, match="arch"):
            clip.FastClipEncoder("gemma3_12b.safetensors", arch=bad_arch, lib=lib)

    lib_unknown_arch = _MockClipLib(sm_arch=89)
    lib_unknown_arch.info_arch = 8
    unknown_info = clip.FastClipEncoder.probe("future_arch.safetensors", arch="auto", lib=lib_unknown_arch)
    assert unknown_info.arch == "unknown(8)" and unknown_info.arch_id == 8

    # Engine-side config_json rejection propagates InvalidArgError
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(lib, "qf_last_error", lambda: b"TE_CFG_RNG: rope_scaling.factor out of range")
        mp.setattr(lib, "qf_clip_probe", lambda _p, _c, _i: capi.QF_ERR_INVALID_ARG)
        with pytest.raises(errors.InvalidArgError, match="TE_CFG_RNG"):
            clip.FastClipEncoder.probe(
                "gemma3_12b.safetensors",
                arch="gemma3",
                config_json={"rope_scaling": {"factor": 0.0}},
                lib=lib,
            )

    # 4. Mutation guards: breaking any mapping or export rule flips the corresponding invariant red
    with pytest.MonkeyPatch.context() as mp:
        mp.delitem(clip.CLIP_ARCH_MAP, "gemma3")
        with pytest.raises(ValueError, match="arch"):
            clip._normalize_arch_hint("gemma3")

    with pytest.MonkeyPatch.context() as mp:
        mp.delitem(clip._CLIP_ARCH_NAMES, capi.QF_CLIP_ARCH_GEMMA3)
        raw_info = capi.QFClipInfo(struct_size=ctypes.sizeof(capi.QFClipInfo), arch=capi.QF_CLIP_ARCH_GEMMA3)
        assert clip._info_from_cstruct(raw_info).arch == "unknown(7)"

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(qf_native, "__all__", [sym for sym in qf_native.__all__ if sym != "QF_CLIP_ARCH_GEMMA3"])
        assert not set(capi.__all__).issubset(set(qf_native.__all__))

    # Auth sync occurs strictly before qf_clip_probe and qf_clip_create; QF_ERR_AUTH propagates as AuthError
    lib_auth = _MockClipLib(sm_arch=89)
    _ = clip.FastClipEncoder.probe("gemma3_12b.safetensors", arch="gemma3", lib=lib_auth)
    assert lib_auth.call_order[:2] == ["qf_auth_configure", "qf_clip_probe"]
    lib_auth.call_order.clear()
    with clip.load_fast_clip("gemma3_12b.safetensors", arch="gemma3", lib=lib_auth):
        pass
    assert lib_auth.call_order[:2] == ["qf_auth_configure", "qf_clip_create"]

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            lib_auth,
            "qf_last_error",
            lambda: (
                b"[QF_GUIDANCE:TRIAL_EXPIRED_SUBSCRIBE_REQUIRED] Trial ended. "
                b"(pricing: https://www.quantfunc.com/#pricing | account: https://www.quantfunc.com/account)"
            ),
        )
        mp.setattr(lib_auth, "qf_clip_probe", lambda _p, _c, _i: capi.QF_ERR_AUTH)
        with pytest.raises(errors.AuthError) as exc_probe:
            clip.FastClipEncoder.probe("gemma3_12b.safetensors", arch="gemma3", lib=lib_auth)
        assert exc_probe.value.error_code == "TRIAL_EXPIRED_SUBSCRIBE_REQUIRED"
        mp.setattr(lib_auth, "qf_clip_create", lambda _p, _c, _h: capi.QF_ERR_AUTH)
        with pytest.raises(errors.AuthError) as exc_create:
            clip.FastClipEncoder("gemma3_12b.safetensors", arch="gemma3", lib=lib_auth)
        assert exc_create.value.error_code == "TRIAL_EXPIRED_SUBSCRIBE_REQUIRED"


def test_mistral3_pruned_final_norm_config_json_passthrough() -> None:
    """FastClipEncoder forwards explicit final_norm=False and passes None cleanly for Engine auto-clear."""
    from quantfunc.models import clip
    from quantfunc.native import capi

    lib = _MockClipLib(sm_arch=89)
    lib.info_arch = capi.QF_CLIP_ARCH_MISTRAL
    lib.info_layers = 30
    cfg_pruned = {
        "model_type": "mistral",
        "num_hidden_layers": 30,
        "rope_theta": 1000000000.0,
        "final_norm": False,
    }

    info_exp = clip.FastClipEncoder.probe("mistral3_30l.safetensors", arch="mistral", config_json=cfg_pruned, lib=lib)
    assert info_exp.arch == "mistral" and info_exp.num_layers == 30
    assert lib.probe_cfgs[-1]["config_json"] == cfg_pruned

    with clip.load_fast_clip("mistral3_30l.safetensors", arch="mistral", config_json=cfg_pruned, lib=lib) as enc:
        assert enc.info.arch == "mistral" and enc.info.num_layers == 30
        assert lib.create_cfgs[-1]["config_json"] == cfg_pruned

    # Omitting config_json passes None directly (Engine clip_arch_spec auto-clears final_norm for <40L Mistral3-24B)
    _ = clip.FastClipEncoder.probe("mistral3_30l.safetensors", arch="mistral", lib=lib)
    assert lib.probe_cfgs[-1]["config_json"] is None
    with clip.load_fast_clip("mistral3_30l.safetensors", arch="mistral", lib=lib):
        assert lib.create_cfgs[-1]["config_json"] is None


def test_fast_clip_deepstack_embeds_dtype_cast_and_validation() -> None:
    """CR #2 DEFECT-1: deepstack_embeds must cast floating tensors to engine act_dt and reject non-floating/bad-ndim."""
    torch = pytest.importorskip("torch")
    from quantfunc.models.clip import FastClipEncoder
    from quantfunc.native import capi

    vis_mask = torch.tensor([[1, 0, 1, 0]], dtype=torch.uint8)
    ids = torch.tensor([[10, 20, 30, 40]], dtype=torch.int32)

    # 1. BF16 encoder: float32 deepstack_embeds -> cast cleanly to bfloat16 before C-API pointer extraction
    lib_bf16 = _MockClipLib()
    lib_bf16.info_act_dtype = capi.QF_DTYPE_BF16
    with FastClipEncoder("w.safetensors", lib=lib_bf16) as enc_bf16:
        ds_fp32 = torch.linspace(-2.0, 2.0, 2 * 128, dtype=torch.float32).reshape(2, 128)
        expected_bf16 = ds_fp32.to(dtype=torch.bfloat16).contiguous()
        expected_bf16_bytes = ctypes.string_at(int(expected_bf16.data_ptr()), expected_bf16.numel() * 2)

        _ = enc_bf16.encode(ids, visual_pos_mask=vis_mask, deepstack_embeds=[ds_fp32])
        rec = lib_bf16.encode_calls[-1]
        assert len(rec["ds_ptrs"]) == 1
        assert rec["ds_ptrs"][0] != int(ds_fp32.data_ptr())
        assert rec["ds_bytes"][0] == expected_bf16_bytes

        # Reject non-floating dtypes (uint8 / int8 / int32 / bool) fail-closed
        for bad_dt in (torch.uint8, torch.int8, torch.int32, torch.bool):
            with pytest.raises(ValueError, match="floating-point"):
                enc_bf16.encode(
                    ids,
                    visual_pos_mask=vis_mask,
                    deepstack_embeds=[torch.zeros((2, 128), dtype=bad_dt)],
                )

        # Reject wrong ndim / wrong shape fail-closed
        for bad_shape in ((256,), (1, 2, 128), (3, 128), (2, 64)):
            with pytest.raises(ValueError, match="shape"):
                enc_bf16.encode(
                    ids,
                    visual_pos_mask=vis_mask,
                    deepstack_embeds=[torch.zeros(bad_shape, dtype=torch.float32)],
                )

    # 2. SM75 FP16 encoder: bfloat16 deepstack_embeds -> cast cleanly to float16
    lib_fp16 = _MockClipLib(sm_arch=75)
    lib_fp16.info_act_dtype = capi.QF_DTYPE_FP16
    with FastClipEncoder("w.safetensors", lib=lib_fp16) as enc_fp16:
        ds_bf16 = torch.linspace(-1.5, 1.5, 2 * 128, dtype=torch.bfloat16).reshape(2, 128)
        expected_fp16 = ds_bf16.to(dtype=torch.float16).contiguous()
        expected_fp16_bytes = ctypes.string_at(int(expected_fp16.data_ptr()), expected_fp16.numel() * 2)

        _ = enc_fp16.encode(ids, visual_pos_mask=vis_mask, deepstack_embeds=[ds_bf16])
        rec16 = lib_fp16.encode_calls[-1]
        assert len(rec16["ds_ptrs"]) == 1
        assert rec16["ds_ptrs"][0] != int(ds_bf16.data_ptr())
        assert rec16["ds_bytes"][0] == expected_fp16_bytes


def test_clip_fmt_extended_and_nvfp4_exec_mode() -> None:
    """Verify extended CLIP format enums (4..8), native re-exports, and nvfp4_exec_mode flag mapping."""
    from quantfunc import native as qf_native
    from quantfunc.models import clip
    from quantfunc.native import capi

    expected_fmts = {
        capi.QF_CLIP_FMT_UNKNOWN: "unknown",
        capi.QF_CLIP_FMT_NVFP4: "nvfp4",
        capi.QF_CLIP_FMT_INT8_CONVROT: "int8_convrot",
        capi.QF_CLIP_FMT_A8W4: "a8w4",
        capi.QF_CLIP_FMT_MIXED: "mixed",
        capi.QF_CLIP_FMT_CONVROT_W4A8: "convrot_w4a8",
        capi.QF_CLIP_FMT_SYM_INT4: "sym_int4",
        capi.QF_CLIP_FMT_FP8: "fp8",
        capi.QF_CLIP_FMT_DENSE: "dense",
    }
    assert list(expected_fmts.keys()) == list(range(9))
    assert clip.CLIP_WEIGHT_FMT_NAMES == expected_fmts

    new_syms = (
        "QF_CLIP_FMT_MIXED",
        "QF_CLIP_FMT_CONVROT_W4A8",
        "QF_CLIP_FMT_SYM_INT4",
        "QF_CLIP_FMT_FP8",
        "QF_CLIP_FMT_DENSE",
        "QF_CLIP_CFG_FLAG_NVFP4_W4A16_EXEC",
        "QF_CLIP_CFG_FLAG_NVFP4_MXFP8_EXEC",
    )
    for sym in new_syms:
        assert sym in capi.__all__
        assert sym in qf_native.__all__
        assert getattr(qf_native, sym) == getattr(capi, sym)
    assert set(capi.__all__).issubset(set(qf_native.__all__))
    assert capi.QF_CLIP_CFG_FLAG_KNOWN_MASK == 0x7

    lib = _MockClipLib(sm_arch=120)
    for fmt_id, fmt_name in expected_fmts.items():
        lib.info_fmt = fmt_id
        assert clip.FastClipEncoder.probe("m.safetensors", lib=lib).weight_format == fmt_name

    mode_expected = (
        ("auto", 0),
        ("fp4", 0),
        ("mxfp8", capi.QF_CLIP_CFG_FLAG_NVFP4_MXFP8_EXEC),
        ("w4a16", capi.QF_CLIP_CFG_FLAG_NVFP4_W4A16_EXEC),
        (" W4A16 ", capi.QF_CLIP_CFG_FLAG_NVFP4_W4A16_EXEC),
        ("respect_full_prec_mm", capi.QF_CLIP_CFG_FLAG_RESPECT_FULL_PREC_MM),
    )
    lib.info_fmt = capi.QF_CLIP_FMT_NVFP4
    for mode_str, expected_flag in mode_expected:
        clip.FastClipEncoder.probe("m.safetensors", nvfp4_exec_mode=mode_str, lib=lib)
        assert lib.probe_cfgs[-1]["flags"] == expected_flag
        with clip.load_fast_clip("m.safetensors", nvfp4_exec_mode=mode_str, lib=lib):
            assert lib.create_cfgs[-1]["flags"] == expected_flag

    # Combining legacy respect_full_prec_mm=True with auto/w4a16/mxfp8 preserves bit 0 (0x1, 0x3, 0x5)
    for mode_str, expected_flag in (
        ("auto", capi.QF_CLIP_CFG_FLAG_RESPECT_FULL_PREC_MM),
        ("w4a16", capi.QF_CLIP_CFG_FLAG_RESPECT_FULL_PREC_MM | capi.QF_CLIP_CFG_FLAG_NVFP4_W4A16_EXEC),
        ("mxfp8", capi.QF_CLIP_CFG_FLAG_RESPECT_FULL_PREC_MM | capi.QF_CLIP_CFG_FLAG_NVFP4_MXFP8_EXEC),
    ):
        clip.FastClipEncoder.probe("m.safetensors", respect_full_prec_mm=True, nvfp4_exec_mode=mode_str, lib=lib)
        assert lib.probe_cfgs[-1]["flags"] == expected_flag
        with clip.load_fast_clip("m.safetensors", respect_full_prec_mm=True, nvfp4_exec_mode=mode_str, lib=lib):
            assert lib.create_cfgs[-1]["flags"] == expected_flag

    # Negative: invalid strings/non-strings and non-bool respect_full_prec_mm fail closed BEFORE touching native lib
    probes_before = len(lib.probe_cfgs)
    creates_before = len(lib.create_cfgs)
    for bad_mode in ("bogus", "", "int4", 123, None, True):
        with pytest.raises(ValueError, match="nvfp4_exec_mode"):
            clip.FastClipEncoder.probe("m.safetensors", nvfp4_exec_mode=bad_mode, lib=lib)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="nvfp4_exec_mode"):
            clip.FastClipEncoder("m.safetensors", nvfp4_exec_mode=bad_mode, lib=lib)  # type: ignore[arg-type]
    for bad_flag in ("false", "true", 1, 0, None):
        with pytest.raises(ValueError, match="respect_full_prec_mm"):
            clip.FastClipEncoder.probe("m.safetensors", respect_full_prec_mm=bad_flag, lib=lib)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="respect_full_prec_mm"):
            clip.FastClipEncoder("m.safetensors", respect_full_prec_mm=bad_flag, lib=lib)  # type: ignore[arg-type]
    assert len(lib.probe_cfgs) == probes_before
    assert len(lib.create_cfgs) == creates_before


def test_default_int8_attention_safe_downgrade_and_retries(tmp_path: Any) -> None:
    """FastClipEncoder & H3 pipelines default to 'int8' and safely downgrade to 'auto' where unsupported."""
    import inspect
    import struct

    import torch

    from quantfunc.models import clip
    from quantfunc.native import capi, errors
    from quantfunc.pipelines import minimax_h3, minimax_h3_image

    assert "ltxv" not in clip._INT8_UNSUPPORTED_ARCH_NAMES
    assert "wan" not in clip._INT8_UNSUPPORTED_ARCH_NAMES

    assert inspect.signature(clip.FastClipEncoder.__init__).parameters["attention_backend"].default == "int8"
    assert inspect.signature(clip.FastClipEncoder.probe).parameters["attention_backend"].default == "int8"
    assert inspect.signature(clip.load_fast_clip).parameters["attention_backend"].default == "int8"
    assert (
        inspect.signature(minimax_h3.load_minimax_h3_pipeline).parameters["text_encoder_attention_backend"].default
        == "int8"
    )
    assert (
        inspect.signature(minimax_h3_image.load_minimax_h3_image_pipeline)
        .parameters["text_encoder_attention_backend"]
        .default
        == "int8"
    )

    def _write_hdr(name: str, header: dict[str, Any]) -> str:
        p = tmp_path / name
        hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
        p.write_bytes(struct.pack("<Q", len(hb)) + hb)
        return str(p)

    class _CapsClipLib(_MockClipLib):
        def __init__(self, *, sm_arch: int = 89) -> None:
            super().__init__(sm_arch=sm_arch)
            self.probe_fail_once_msg: bytes | None = None
            self.create_fail_once_msg: bytes | None = None
            self.encode_fail_once_msg: bytes | None = None
            self.info_head_dim: int = 128

        def qf_device_query_caps(self, _dev: int, out_caps_ptr: Any) -> int:
            out_caps_ptr._obj.arch_code = self.sm_arch
            return capi.QF_OK

        def _fill_info(self, out_info_ptr: Any) -> int:
            rc = super()._fill_info(out_info_ptr)
            out_info_ptr._obj.head_dim = self.info_head_dim
            return rc

        def qf_clip_probe(self, weights_path: bytes, cfg_ptr: Any, out_info_ptr: Any) -> int:
            self.probe_cfgs.append(self._decode_cfg(cfg_ptr))
            if self.probe_fail_once_msg is not None:
                self.last_error_msg = self.probe_fail_once_msg
                self.probe_fail_once_msg = None
                return capi.QF_ERR_UNSUPPORTED
            return self._fill_info(out_info_ptr)

        def qf_clip_create(self, weights_path: bytes, cfg_ptr: Any, out_clip_ptr: Any) -> int:
            self.create_cfgs.append(self._decode_cfg(cfg_ptr))
            if self.create_fail_once_msg is not None:
                self.last_error_msg = self.create_fail_once_msg
                self.create_fail_once_msg = None
                return capi.QF_ERR_UNSUPPORTED
            hdl = self.next_handle
            self.next_handle += 1
            out_clip_ptr._obj.value = hdl
            return capi.QF_OK

        def qf_clip_encode(self, clip_h: Any, params_ptr: Any) -> int:
            self.encode_calls.append({"clip": clip_h})
            if self.encode_fail_once_msg is not None:
                self.last_error_msg = self.encode_fail_once_msg
                self.encode_fail_once_msg = None
                return capi.QF_ERR_UNSUPPORTED
            return capi.QF_OK

    q3_p = _write_hdr("qwen3.safetensors", {"model.layers.0.self_attn.q_norm.weight": {"shape": [128]}})
    g4_p = _write_hdr(
        "gemma4.safetensors",
        {
            "model.layers.0.post_feedforward_layernorm.weight": {"shape": [256]},
            "model.layers.0.self_attn.q_norm.weight": {"shape": [256]},
            "model.layers.0.layer_scalar": {"shape": [1]},
        },
    )
    umt5_p = _write_hdr(
        "umt5.safetensors",
        {
            "shared.weight": {"shape": [64, 256]},
            "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight": {"shape": [32, 8]},
        },
    )
    q25_p = _write_hdr("qwen25.safetensors", {"model.layers.0.self_attn.k_proj.bias": {"shape": [512]}})

    # Qwen3 keeps INT8 on all 4 SMs
    for sm in (75, 86, 89, 120):
        lib = _CapsClipLib(sm_arch=sm)
        clip.FastClipEncoder.probe(q3_p, lib=lib)
        assert lib.probe_cfgs[-1]["attn_mode"] == capi.QF_CLIP_ATTN_INT8
        with clip.FastClipEncoder(q3_p, lib=lib):
            assert lib.create_cfgs[-1]["attn_mode"] == capi.QF_CLIP_ATTN_INT8

    # Gemma-4, Gemma-3, UMT5, config_json head_dim>128 downgrade to AUTO on SM89/86
    for path, arch, cfg_j in (
        (g4_p, "auto", None),
        (q3_p, "gemma4", None),
        (q3_p, "gemma3", None),
        (umt5_p, "auto", None),
        (q3_p, "umt5", None),
        (q3_p, "auto", {"head_dim": 256}),
        (q3_p, "auto", {"model_type": "gemma4_text"}),
    ):
        for sm in (86, 89):
            lib = _CapsClipLib(sm_arch=sm)
            clip.FastClipEncoder.probe(path, arch=arch, config_json=cfg_j, lib=lib)
            assert lib.probe_cfgs[-1]["attn_mode"] == capi.QF_CLIP_ATTN_AUTO
            with clip.FastClipEncoder(path, arch=arch, config_json=cfg_j, lib=lib):
                assert lib.create_cfgs[-1]["attn_mode"] == capi.QF_CLIP_ATTN_AUTO

    # Track 3 v2.2: Qwen2.5-VL keeps INT8 across all SMs (no false k_proj.bias / non-SM89 downgrade)
    for sm, expect in (
        (75, capi.QF_CLIP_ATTN_INT8),
        (86, capi.QF_CLIP_ATTN_INT8),
        (120, capi.QF_CLIP_ATTN_INT8),
        (0, capi.QF_CLIP_ATTN_INT8),
        (89, capi.QF_CLIP_ATTN_INT8),
    ):
        lib = _CapsClipLib(sm_arch=sm)
        with pytest.MonkeyPatch.context() as mp:
            if sm == 0:
                mp.setattr(torch.cuda, "is_available", lambda: False)
            clip.FastClipEncoder.probe(q25_p, lib=lib)
            assert lib.probe_cfgs[-1]["attn_mode"] == expect
            with clip.FastClipEncoder(q25_p, lib=lib):
                assert lib.create_cfgs[-1]["attn_mode"] == expect

    # Probe / create / post-info / encode TE_ATTN_D & TE_ATTN_BIAS retry guards
    lib_pr = _CapsClipLib(sm_arch=89)
    lib_pr.probe_fail_once_msg = b"TE_ATTN_D: unsupported head_dim"
    clip.FastClipEncoder.probe(q3_p, lib=lib_pr)
    assert [c["attn_mode"] for c in lib_pr.probe_cfgs] == [capi.QF_CLIP_ATTN_INT8, capi.QF_CLIP_ATTN_AUTO]

    lib_cr = _CapsClipLib(sm_arch=89)
    lib_cr.create_fail_once_msg = b"TE_ATTN_BIAS: key_bias requires SM89"
    with clip.FastClipEncoder(q3_p, lib=lib_cr):
        assert [c["attn_mode"] for c in lib_cr.create_cfgs] == [capi.QF_CLIP_ATTN_INT8, capi.QF_CLIP_ATTN_AUTO]

    lib_unrel = _CapsClipLib(sm_arch=89)
    lib_unrel.create_fail_once_msg = b"TE_FMT_UNSUP: invalid format"
    with pytest.raises(errors.UnsupportedError, match="TE_FMT_UNSUP"):
        clip.FastClipEncoder(q3_p, lib=lib_unrel)
    assert [c["attn_mode"] for c in lib_unrel.create_cfgs] == [capi.QF_CLIP_ATTN_INT8]

    lib_post = _CapsClipLib(sm_arch=89)
    lib_post.info_head_dim = 256
    with clip.FastClipEncoder(q3_p, lib=lib_post):
        assert lib_post.runtime_updates == [(capi.QF_CLIP_ATTN_AUTO, capi.QF_CLIP_SPARSE_OFF, 0, 0)]

    lib_enc = _CapsClipLib(sm_arch=86)
    lib_enc.encode_fail_once_msg = b"TE_ATTN_BIAS: key_bias requires SM89"
    with clip.FastClipEncoder(q3_p, lib=lib_enc) as enc:
        enc.encode(
            torch.tensor([[1, 2, 0, 0]], dtype=torch.int32),
            attention_mask=torch.tensor([[1, 1, 0, 0]], dtype=torch.int32),
        )
        assert len(lib_enc.encode_calls) == 2
        assert lib_enc.runtime_updates == [(capi.QF_CLIP_ATTN_AUTO, capi.QF_CLIP_SPARSE_OFF, 0, 0)]


def _write_st_hdr(tmp_path: Any, name: str, raw_header: dict[str, Any] | bytes) -> str:
    import struct

    p = tmp_path / name
    hb = raw_header if isinstance(raw_header, bytes) else json.dumps(raw_header, separators=(",", ":")).encode("utf-8")
    p.write_bytes(struct.pack("<Q", len(hb)) + hb)
    return str(p)


class _R4CapsClipLib(_MockClipLib):
    def __init__(self, *, sm_arch: int = 89, expose_caps: bool = True) -> None:
        super().__init__(sm_arch=sm_arch)
        self._expose_caps = expose_caps
        self.probe_failures: list[tuple[int, bytes]] = []
        self.create_failures: list[tuple[int, bytes, int | None]] = []
        self.create_null_on_success: bool = False
        self.encode_failures: list[tuple[int, bytes]] = []
        self.opt_error_rc: int | None = None
        self.opt_error_msg: bytes = b""
        self.opt_exc: BaseException | None = None
        self.info_head_dim: int = 128

    def __getattribute__(self, name: str) -> Any:
        if name == "qf_device_query_caps" and not object.__getattribute__(self, "_expose_caps"):
            raise AttributeError(name)
        return super().__getattribute__(name)

    def qf_device_query_caps(self, _dev: int, out_caps_ptr: Any) -> int:
        from quantfunc.native import capi

        out_caps_ptr._obj.arch_code = self.sm_arch
        return capi.QF_OK

    def _fill_info(self, out_info_ptr: Any) -> int:
        rc = super()._fill_info(out_info_ptr)
        out_info_ptr._obj.head_dim = self.info_head_dim
        return rc

    def qf_clip_probe(self, weights_path: bytes, cfg_ptr: Any, out_info_ptr: Any) -> int:
        self.probe_cfgs.append(self._decode_cfg(cfg_ptr))
        if self.probe_failures:
            rc, msg = self.probe_failures.pop(0)
            self.last_error_msg = msg
            return rc
        return self._fill_info(out_info_ptr)

    def qf_clip_create(self, weights_path: bytes, cfg_ptr: Any, out_clip_ptr: Any) -> int:
        from quantfunc.native import capi

        self.create_cfgs.append(self._decode_cfg(cfg_ptr))
        if self.create_failures:
            rc, msg, stale_hdl = self.create_failures.pop(0)
            self.last_error_msg = msg
            if stale_hdl is not None:
                out_clip_ptr._obj.value = stale_hdl
            return rc
        if self.create_null_on_success:
            return capi.QF_OK
        hdl = self.next_handle
        self.next_handle += 1
        out_clip_ptr._obj.value = hdl
        return capi.QF_OK

    def qf_clip_encode(self, clip_h: Any, params_ptr: Any) -> int:
        from quantfunc.native import capi

        self.encode_calls.append({"clip": clip_h})
        if self.encode_failures:
            rc, msg = self.encode_failures.pop(0)
            self.last_error_msg = msg
            return rc
        return capi.QF_OK

    def qf_clip_set_runtime_options(
        self, _clip: Any, attn: int, sparse: int, graph: int, budget: int
    ) -> int:
        from quantfunc.native import capi

        self.runtime_updates.append((int(attn), int(sparse), int(graph), int(budget)))
        if self.opt_exc is not None:
            exc = self.opt_exc
            self.opt_exc = None
            raise exc
        if self.opt_error_rc is not None:
            self.last_error_msg = self.opt_error_msg
            return self.opt_error_rc
        return capi.QF_OK


def test_int8_attn_header_config_and_cache_guards(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Header/config downgrade edges, RecursionError safety, warm cache reuse, and pipeline pass-through."""
    import os

    import torch

    from quantfunc.core import checkpoint
    from quantfunc.models import clip
    from quantfunc.native import capi
    from quantfunc.pipelines import minimax_h3, minimax_h3_image

    # Non-Gemma q_norm head_dim > 128 downgrades; head_dim == 128 boundary keeps INT8
    non_gemma_256 = _write_st_hdr(
        tmp_path, "nongemma_256.safetensors", {"model.layers.0.self_attn.q_norm.weight": {"shape": [256]}}
    )
    non_gemma_128 = _write_st_hdr(
        tmp_path, "nongemma_128.safetensors", {"model.layers.0.self_attn.q_norm.weight": {"shape": [128]}}
    )
    assert clip._resolve_effective_clip_attn_backend("int8", weights_path=non_gemma_256, lib=_R4CapsClipLib()) == "auto"
    assert clip._resolve_effective_clip_attn_backend("int8", weights_path=non_gemma_128, lib=_R4CapsClipLib()) == "int8"

    # Visual tower q_norm shape=[256] must NOT trigger downgrade
    vis_keys = (
        "visual.blocks.0.self_attn.q_norm.weight",
        "model.visual.blocks.0.self_attn.q_norm.weight",
        "vision_model.layers.0.self_attn.q_norm.weight",
        "model.vision_model.layers.0.self_attn.q_norm.weight",
        "vision_tower.layers.0.self_attn.q_norm.weight",
        "model.vision_tower.layers.0.self_attn.q_norm.weight",
        "backbone.vision_tower.0.self_attn.q_norm.weight",
        "backbone.vision_model.0.self_attn.q_norm.weight",
        "backbone.visual.0.self_attn.q_norm.weight",
    )
    vis_p = _write_st_hdr(tmp_path, "vision_256.safetensors", {k: {"shape": [256]} for k in vis_keys})
    lib_vis = _R4CapsClipLib(sm_arch=86)
    clip.FastClipEncoder.probe(vis_p, lib=lib_vis)
    assert lib_vis.probe_cfgs[-1]["attn_mode"] == capi.QF_CLIP_ATTN_INT8

    # config_json string, global_head_dim, bool guard, nested text_config, qwen2_5_vl, and RecursionError safety
    q3_p = _write_st_hdr(tmp_path, "q3_r4.safetensors", {"model.layers.0.self_attn.q_norm.weight": {"shape": [128]}})
    assert clip._resolve_effective_clip_attn_backend("int8", weights_path=q3_p, config_json='{"head_dim": 256}') == "auto"
    assert clip._resolve_effective_clip_attn_backend("int8", weights_path=q3_p, config_json={"global_head_dim": 256}) == "auto"
    assert clip._resolve_effective_clip_attn_backend("int8", weights_path=q3_p, config_json={"head_dim": True}) == "int8"
    assert (
        clip._resolve_effective_clip_attn_backend(
            "int8", weights_path=q3_p, config_json={"model_type": "multimodal", "text_config": {"model_type": "gemma3_text"}}
        )
        == "auto"
    )
    assert (
        clip._resolve_effective_clip_attn_backend(
            "int8", weights_path=q3_p, config_json={"text_config": {"head_dim": 256}}
        )
        == "auto"
    )
    assert (
        clip._resolve_effective_clip_attn_backend(
            "int8", weights_path=q3_p, config_json={"text_config": {"global_head_dim": 256}}
        )
        == "auto"
    )
    assert (
        clip._resolve_effective_clip_attn_backend(
            "int8", weights_path=q3_p, config_json={"model_type": "qwen2_5_vl"}, lib=_R4CapsClipLib(sm_arch=86)
        )
        == "int8"
    )
    assert (
        clip._resolve_effective_clip_attn_backend(
            "int8", weights_path=q3_p, config_json={"model_type": "qwen2_5_vl"}, lib=_R4CapsClipLib(sm_arch=89)
        )
        == "int8"
    )
    assert (
        clip._resolve_effective_clip_attn_backend(
            "int8",
            weights_path=q3_p,
            config_json={"model_type": "multimodal", "text_config": {"model_type": "qwen2_5_vl"}},
            lib=_R4CapsClipLib(sm_arch=86),
        )
        == "int8"
    )
    assert (
        clip._resolve_effective_clip_attn_backend(
            "int8",
            weights_path=q3_p,
            config_json={"model_type": "multimodal", "text_config": {"model_type": "qwen2_5_vl"}},
            lib=_R4CapsClipLib(sm_arch=89),
        )
        == "int8"
    )
    deep_nested_json = b"[" * 2500 + b"]" * 2500
    assert clip._parse_config_json_dict(deep_nested_json.decode("ascii")) is None

    # Track 3 v2.2: Qwen2.5-VL k_proj.bias stays INT8 across SM89 and SM120 even without caps symbol
    q25_p = _write_st_hdr(tmp_path, "q25_r4.safetensors", {"model.layers.0.self_attn.k_proj.bias": {"shape": [512]}})
    lib_nocaps = _R4CapsClipLib(sm_arch=86, expose_caps=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (8, 9))
    assert clip._resolve_effective_clip_attn_backend("int8", weights_path=q25_p, lib=lib_nocaps) == "int8"
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 0))
    assert clip._resolve_effective_clip_attn_backend("int8", weights_path=q25_p, lib=lib_nocaps) == "int8"

    # Deeply nested JSON header in safetensors, missing path, and directory fail gracefully ({})
    deep_p = _write_st_hdr(tmp_path, "deep.safetensors", deep_nested_json)
    assert clip._inspect_clip_header_for_attn(deep_p) == {}
    assert clip._inspect_clip_header_for_attn(str(tmp_path / "does_not_exist.safetensors")) == {}
    assert clip._inspect_clip_header_for_attn(str(tmp_path)) == {}
    assert clip._inspect_clip_header_for_attn(None) == {}
    lib_deep = _R4CapsClipLib(sm_arch=89)
    clip.FastClipEncoder.probe(deep_p, lib=lib_deep)
    assert lib_deep.probe_cfgs[-1]["attn_mode"] == capi.QF_CLIP_ATTN_INT8

    # _ST_HEADER_CACHE warm-cache reuse across probe() + FastClipEncoder(): exactly 1 open/json.loads
    cache_p = _write_st_hdr(tmp_path, "cached_q3.safetensors", {"model.layers.0.self_attn.q_norm.weight": {"shape": [128]}})
    checkpoint.clear_safetensors_header_cache()
    orig_open_ctx = checkpoint.open_safetensors_header_with_slices
    orig_os_open = os.open
    orig_json_loads = json.loads
    counts = {"ctx": 0, "os_open": 0, "json_loads": 0}

    def _spy_ctx(path: Any, *args: Any, **kwargs: Any) -> Any:
        if os.fspath(path) == cache_p:
            counts["ctx"] += 1
        return orig_open_ctx(path, *args, **kwargs)

    def _spy_os_open(path: Any, *args: Any, **kwargs: Any) -> int:
        if os.fspath(path) == cache_p:
            counts["os_open"] += 1
        return orig_os_open(path, *args, **kwargs)

    def _spy_json_loads(s: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(s, str) and "q_norm.weight" in s:
            counts["json_loads"] += 1
        return orig_json_loads(s, *args, **kwargs)

    monkeypatch.setattr(checkpoint, "open_safetensors_header_with_slices", _spy_ctx)
    monkeypatch.setattr(os, "open", _spy_os_open)
    monkeypatch.setattr(json, "loads", _spy_json_loads)
    lib_cache = _R4CapsClipLib(sm_arch=89)
    clip.FastClipEncoder.probe(cache_p, lib=lib_cache)
    with clip.FastClipEncoder(cache_p, lib=lib_cache):
        pass
    assert counts == {"ctx": 1, "os_open": 1, "json_loads": 1}

    # Runtime pass-through of default 'int8' (and explicit override) in both H3 pipeline loaders
    captured_attn: list[str] = []

    class _SpyEncoder:
        def __init__(self, _path: Any, **kwargs: Any) -> None:
            captured_attn.append(kwargs["attention_backend"])
            self.info = SimpleNamespace(hidden_size=64, num_layers=2, vocab_size=128, act_dtype_id=2)
            self.device_id = 0
            self.is_closed = False

        def close(self) -> None:
            self.is_closed = True

    class _FakePipe:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

        @classmethod
        def from_pretrained(cls, _model_id: str, **kwargs: Any) -> _FakePipe:
            return cls(**kwargs)

    monkeypatch.setattr(clip, "FastClipEncoder", _SpyEncoder)
    monkeypatch.setattr(minimax_h3, "finalize_pipeline_load", lambda pipe, **_kw: pipe)
    monkeypatch.setattr(minimax_h3_image, "finalize_pipeline_load", lambda pipe, **_kw: pipe)
    monkeypatch.setattr(minimax_h3_image, "attach_pipeline_face_refine", lambda pipe, *_a, **_kw: pipe)
    dummy_xfm = SimpleNamespace(_device_id=0, device=torch.device("cpu"))

    minimax_h3.load_minimax_h3_pipeline(
        "dummy/model",
        transformer=dummy_xfm,
        text_encoder_path=q3_p,
        pipeline_cls=_FakePipe,
        attach_hooks=False,
        scheduler=None,
    )
    minimax_h3.load_minimax_h3_pipeline(
        "dummy/model",
        transformer=dummy_xfm,
        text_encoder_path=q3_p,
        text_encoder_attention_backend="fp16",
        pipeline_cls=_FakePipe,
        attach_hooks=False,
        scheduler=None,
    )
    minimax_h3_image.load_minimax_h3_image_pipeline(
        "dummy/model",
        transformer=dummy_xfm,
        text_encoder_path=q3_p,
        pipeline_cls=_FakePipe,
        attach_hooks=False,
        scheduler=None,
    )
    minimax_h3_image.load_minimax_h3_image_pipeline(
        "dummy/model",
        transformer=dummy_xfm,
        text_encoder_path=q3_p,
        text_encoder_attention_backend="auto",
        pipeline_cls=_FakePipe,
        attach_hooks=False,
        scheduler=None,
    )
    assert captured_attn == ["int8", "fp16", "int8", "auto"]


def test_int8_attn_retry_bounds_cleanup_and_mutations(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Retry error preservation, exhaustion bound, steady state, explicit opt-outs, cleanup, and mutations."""
    import torch

    from quantfunc.models import clip
    from quantfunc.native import capi, errors

    q3_p = _write_st_hdr(tmp_path, "q3_retry.safetensors", {"model.layers.0.self_attn.q_norm.weight": {"shape": [128]}})
    g4_p = _write_st_hdr(
        tmp_path,
        "g4_retry.safetensors",
        {"model.layers.0.post_feedforward_layernorm.weight": {"shape": [256]}},
    )
    q25_p = _write_st_hdr(tmp_path, "q25_retry.safetensors", {"model.layers.0.self_attn.k_proj.bias": {"shape": [512]}})
    ids = torch.tensor([[1, 2, 0, 0]], dtype=torch.int32)
    mask = torch.tensor([[1, 1, 0, 0]], dtype=torch.int32)

    # (a) set_runtime_options failure overwriting qf_last_error preserves original error & does not retry/mutate
    lib_opt_fail = _R4CapsClipLib(sm_arch=86)
    lib_opt_fail.encode_failures = [(capi.QF_ERR_UNSUPPORTED, b"TE_ATTN_D: original encode err")]
    lib_opt_fail.opt_error_rc = capi.QF_ERR_BACKEND
    lib_opt_fail.opt_error_msg = b"OPT_ERR: overwritten last error"
    with clip.FastClipEncoder(q3_p, lib=lib_opt_fail) as enc:
        with pytest.raises(errors.UnsupportedError, match="TE_ATTN_D: original encode err") as exc_info:
            enc.encode(ids, attention_mask=mask)
        assert "OPT_ERR" not in str(exc_info.value)
        assert len(lib_opt_fail.encode_calls) == 1
        assert enc._attn_mode == capi.QF_CLIP_ATTN_INT8

    # (b) _is_unsupported_int8_attn_diag rejects non-QF_ERR_UNSUPPORTED codes even with matching marker text
    for bad_rc in (capi.QF_ERR_BACKEND, capi.QF_ERR_INVALID_ARG, capi.QF_ERR_OOM, capi.QF_OK):
        assert not clip._is_unsupported_int8_attn_diag(bad_rc, "TE_ATTN_D")
        assert not clip._is_unsupported_int8_attn_diag(bad_rc, "TE_ATTN_BIAS")
    assert not clip._is_unsupported_int8_attn_diag(capi.QF_ERR_UNSUPPORTED, "TE_FMT_UNSUP")
    assert clip._is_unsupported_int8_attn_diag(capi.QF_ERR_UNSUPPORTED, "TE_ATTN_D: bad dim")
    assert clip._is_unsupported_int8_attn_diag(capi.QF_ERR_UNSUPPORTED, "TE_ATTN_BIAS: bias")

    lib_bad_rc = _R4CapsClipLib(sm_arch=89)
    lib_bad_rc.create_failures = [(capi.QF_ERR_BACKEND, b"TE_ATTN_BIAS: backend fault", None)]
    with pytest.raises(errors.BackendError, match="TE_ATTN_BIAS: backend fault"):
        clip.FastClipEncoder(q3_p, lib=lib_bad_rc)
    assert [c["attn_mode"] for c in lib_bad_rc.create_cfgs] == [capi.QF_CLIP_ATTN_INT8]

    lib_enc_bad_rc = _R4CapsClipLib(sm_arch=89)
    lib_enc_bad_rc.encode_failures = [(capi.QF_ERR_BACKEND, b"TE_ATTN_D: backend fault")]
    with clip.FastClipEncoder(q3_p, lib=lib_enc_bad_rc) as enc:
        with pytest.raises(errors.BackendError, match="TE_ATTN_D: backend fault"):
            enc.encode(ids, attention_mask=mask)
        assert len(lib_enc_bad_rc.encode_calls) == 1
        assert lib_enc_bad_rc.runtime_updates == []
        assert enc._attn_mode == capi.QF_CLIP_ATTN_INT8

    # (c1) Single-retry exhaustion bound: fails twice -> 2 calls, raises 2nd error, finally still unloads
    lib_twice = _R4CapsClipLib(sm_arch=86)
    lib_twice.encode_failures = [
        (capi.QF_ERR_UNSUPPORTED, b"TE_ATTN_BIAS: first"),
        (capi.QF_ERR_UNSUPPORTED, b"TE_ATTN_D: second"),
    ]
    with clip.FastClipEncoder(q3_p, unload_after_encode=True, lib=lib_twice) as enc:
        with pytest.raises(errors.UnsupportedError, match="TE_ATTN_D: second"):
            enc.encode(ids, attention_mask=mask)
        assert len(lib_twice.encode_calls) == 2
        assert lib_twice.unload_calls == 1
        assert enc._attn_mode == capi.QF_CLIP_ATTN_AUTO

    # (c2) Post-downgrade steady state: 2nd encode() with fresh prompt does NOT retry or re-downgrade
    lib_steady = _R4CapsClipLib(sm_arch=86)
    lib_steady.encode_failures = [(capi.QF_ERR_UNSUPPORTED, b"TE_ATTN_BIAS: first")]
    ids_next = torch.tensor([[3, 4, 0, 0]], dtype=torch.int32)
    with clip.FastClipEncoder(q3_p, lib=lib_steady) as enc:
        enc.encode(ids, attention_mask=mask)
        assert len(lib_steady.encode_calls) == 2
        assert len(lib_steady.runtime_updates) == 1
        lib_steady.encode_failures = [(capi.QF_ERR_UNSUPPORTED, b"TE_ATTN_BIAS: later")]
        with pytest.raises(errors.UnsupportedError, match="TE_ATTN_BIAS: later"):
            enc.encode(ids_next, attention_mask=mask)
        assert len(lib_steady.encode_calls) == 3
        assert len(lib_steady.runtime_updates) == 1

    # (c3) Explicit auto/fp16/int4 NEVER auto-downgrade or retry
    for req_mode, req_id in (
        ("auto", capi.QF_CLIP_ATTN_AUTO),
        ("fp16", capi.QF_CLIP_ATTN_FP16),
        ("int4", capi.QF_CLIP_ATTN_INT4),
    ):
        lib_exp = _R4CapsClipLib(sm_arch=86)
        lib_exp.info_arch = capi.QF_CLIP_ARCH_GEMMA4
        lib_exp.info_head_dim = 256
        clip.FastClipEncoder.probe(g4_p, attention_backend=req_mode, lib=lib_exp)
        assert lib_exp.probe_cfgs[-1]["attn_mode"] == req_id
        with clip.FastClipEncoder(g4_p, attention_backend=req_mode, lib=lib_exp) as enc:
            assert lib_exp.create_cfgs[-1]["attn_mode"] == req_id
            assert lib_exp.runtime_updates == []
            lib_exp.encode_failures = [(capi.QF_ERR_UNSUPPORTED, b"TE_ATTN_BIAS: explicit mode")]
            with pytest.raises(errors.UnsupportedError, match="TE_ATTN_BIAS: explicit mode"):
                enc.encode(ids, attention_mask=mask)
            assert len(lib_exp.encode_calls) == 1
            assert lib_exp.runtime_updates == []

    # (d1) Post-get_info() downgrade for GEMMA3, GEMMA4, UMT5 (QWEN25_VL keeps INT8 across all SMs in v2.2)
    for arch_id, sm_arch, expect_downgrade in (
        (capi.QF_CLIP_ARCH_GEMMA3, 89, True),
        (capi.QF_CLIP_ARCH_GEMMA4, 89, True),
        (capi.QF_CLIP_ARCH_UMT5, 89, True),
        (capi.QF_CLIP_ARCH_QWEN25_VL, 86, False),
        (capi.QF_CLIP_ARCH_QWEN25_VL, 89, False),
    ):
        lib_pi = _R4CapsClipLib(sm_arch=sm_arch)
        lib_pi.info_arch = arch_id
        with clip.FastClipEncoder(q3_p, lib=lib_pi):
            if expect_downgrade:
                assert lib_pi.runtime_updates == [(capi.QF_CLIP_ATTN_AUTO, capi.QF_CLIP_SPARSE_OFF, 0, 0)]
            else:
                assert lib_pi.runtime_updates == []

    # (d2) __init__ cleanup (close()) on Exception and KeyboardInterrupt from set_runtime_options
    for exc_obj in (RuntimeError("opt boom"), KeyboardInterrupt()):
        lib_clean = _R4CapsClipLib(sm_arch=86)
        lib_clean.info_arch = capi.QF_CLIP_ARCH_GEMMA4
        lib_clean.opt_exc = exc_obj
        with pytest.raises(type(exc_obj)):
            clip.FastClipEncoder(q3_p, lib=lib_clean)
        assert lib_clean.destroyed_handles == [0x9001]

    # (d3) __init__ retry resets out_handle so stale non-null handle from failed 1st create is discarded
    lib_stale = _R4CapsClipLib(sm_arch=89)
    lib_stale.create_failures = [(capi.QF_ERR_UNSUPPORTED, b"TE_ATTN_D: retry", 0xDEAD)]
    lib_stale.create_null_on_success = True
    with pytest.raises(errors.InternalEngineError, match="null handle"):
        clip.FastClipEncoder(q3_p, lib=lib_stale)
    assert [c["attn_mode"] for c in lib_stale.create_cfgs] == [capi.QF_CLIP_ATTN_INT8, capi.QF_CLIP_ATTN_AUTO]

    # (f) Mutation-style assertions proving every guard/threshold is load-bearing
    non_gemma_256 = _write_st_hdr(
        tmp_path, "mut_256.safetensors", {"model.layers.0.self_attn.q_norm.weight": {"shape": [256]}}
    )
    assert clip._resolve_effective_clip_attn_backend("int8", weights_path=non_gemma_256, lib=_R4CapsClipLib()) == "auto"
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(clip, "_INT8_ATTN_MAX_HEAD_DIM", 256)
        assert clip._resolve_effective_clip_attn_backend("int8", weights_path=non_gemma_256, lib=_R4CapsClipLib()) == "int8"

    assert clip._resolve_effective_clip_attn_backend("int8", arch="gemma4", lib=_R4CapsClipLib()) == "auto"
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(clip, "_INT8_UNSUPPORTED_ARCH_IDS", frozenset())
        mp.setattr(clip, "_INT8_UNSUPPORTED_ARCH_NAMES", frozenset())
        assert clip._resolve_effective_clip_attn_backend("int8", arch="gemma4", lib=_R4CapsClipLib()) == "int8"

    # Track 3 v2.2: Qwen2.5-VL stays INT8 across SM86/SM89/SM120 unless #95 probe reports default_clip_attn_backend='auto'
    assert clip._resolve_effective_clip_attn_backend("int8", weights_path=q25_p, lib=_R4CapsClipLib(sm_arch=86)) == "int8"
    assert clip._resolve_effective_clip_attn_backend("int8", weights_path=q25_p, lib=_R4CapsClipLib(sm_arch=89)) == "int8"
    assert clip._resolve_effective_clip_attn_backend("int8", weights_path=q25_p, lib=_R4CapsClipLib(sm_arch=120)) == "int8"
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            clip.handle,
            "probe_checkpoint_capabilities",
            lambda _lib, _path, **_kw: {"default_clip_attn_backend": "auto"},
        )
        assert clip._resolve_effective_clip_attn_backend("int8", weights_path=q25_p, lib=_R4CapsClipLib(sm_arch=89)) == "auto"

    lib_mut_retry = _R4CapsClipLib(sm_arch=86)
    lib_mut_retry.encode_failures = [(capi.QF_ERR_UNSUPPORTED, b"TE_ATTN_BIAS: bias")]
    monkeypatch.setattr(clip, "_is_unsupported_int8_attn_diag", lambda _s, _d: False)
    with clip.FastClipEncoder(q3_p, lib=lib_mut_retry) as enc:
        with pytest.raises(errors.UnsupportedError, match="TE_ATTN_BIAS: bias"):
            enc.encode(ids, attention_mask=mask)
        assert len(lib_mut_retry.encode_calls) == 1
        assert lib_mut_retry.runtime_updates == []


