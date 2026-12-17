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
    assert capi.QF_CLIP_ARCH_UNKNOWN == 0 and capi.QF_CLIP_ARCH_UMT5 == 6
    assert capi.QF_CLIP_CFG_FLAG_KNOWN_MASK == 0x1
    assert capi.QF_CLIP_FLAG_KNOWN_MASK == 0x7F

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

    # Default constructor MUST keep sparse_mode=OFF and attn_mode=AUTO (M06 check)
    with load_fast_clip("qwen3.safetensors", lib=lib) as enc:
        assert lib.create_cfgs[-1]["sparse_mode"] == capi.QF_CLIP_SPARSE_OFF
        assert lib.create_cfgs[-1]["attn_mode"] == capi.QF_CLIP_ATTN_AUTO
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

