"""Wave B4 generalization & CR R1 closure tests for quantfunc-python-sdk:
  1. Single-source quantfunc.core.config.{_validate_vram_budget_mb,resolve_vram_budget_mb}
     shared across config, vae, audio_vae, and vsr (incl. mixed invalid args, exact byte
     boundaries, and compiled mutation kill).
  2. Zero-heavy-import BUILTIN_MODEL_CAPABILITIES 1:1 parity against live @register_model
     specs, strict bool enforcement, thread-safe registry stress, full frozenset set algebra
     on _RegistryCapabilitySet, and subprocess cold-CLI zero-torch latency check.
"""

from __future__ import annotations

import inspect
import json
import subprocess
import sys
import textwrap
import threading
from typing import Any

import pytest

from quantfunc import cli
from quantfunc._cli import serve_cmds
from quantfunc.core import config as cfg_mod
from quantfunc.core import registry as reg_mod
from quantfunc.core.config import (
    MAX_VRAM_BUDGET_MB,
    _validate_vram_budget_mb,
    resolve_vram_budget_mb,
    validate_runtime_memory_options,
)
from quantfunc.core.registry import (
    ModelSpec,
    detect_model_arch,
    list_registered_models,
    models_with_capability,
    register_model,
    unregister_model,
)
from quantfunc.models import vae as vae_mod
from quantfunc.models import vsr as vsr_mod
from quantfunc.models._h3_vae import audio_vae as h3_audio_mod


def test_single_source_resolve_vram_budget_mb_boundaries_mixed_invalid_and_mutation() -> None:
    assert vae_mod._resolve_vram_budget_mb is resolve_vram_budget_mb
    assert h3_audio_mod._resolve_vae_vram_budget_mb is resolve_vram_budget_mb

    # Direct MiB pass-through & exact boundaries
    assert resolve_vram_budget_mb(None, 0) == 0
    assert resolve_vram_budget_mb(None, 6144) == 6144
    assert resolve_vram_budget_mb(None, MAX_VRAM_BUDGET_MB) == MAX_VRAM_BUDGET_MB
    assert _validate_vram_budget_mb(0) == 0
    assert _validate_vram_budget_mb(MAX_VRAM_BUDGET_MB) == MAX_VRAM_BUDGET_MB
    assert validate_runtime_memory_options(vram_budget_mb=MAX_VRAM_BUDGET_MB) == (False, "auto", MAX_VRAM_BUDGET_MB)

    # Exact byte boundaries: clamp >= 1 MiB, shift boundary, MAX_VRAM_BUDGET_MB ceiling, and u64 overflow
    mib = 1 << 20
    assert resolve_vram_budget_mb(1, 0) == 1
    assert resolve_vram_budget_mb(mib - 1, 0) == 1
    assert resolve_vram_budget_mb(mib, 0) == 1
    assert resolve_vram_budget_mb(mib + 1, 0) == 1
    assert resolve_vram_budget_mb((2 * mib) - 1, 0) == 1
    assert resolve_vram_budget_mb(2 * mib, 0) == 2
    assert resolve_vram_budget_mb(6144 * mib, 0) == 6144
    assert resolve_vram_budget_mb(((MAX_VRAM_BUDGET_MB + 1) * mib) - 1, 0) == MAX_VRAM_BUDGET_MB
    assert resolve_vram_budget_mb((1 << 64) - 1, 0) == MAX_VRAM_BUDGET_MB
    with pytest.raises(ValueError, match="MAX_VRAM_BUDGET_MB"):
        resolve_vram_budget_mb(1 << 64, 0)

    # Mutual exclusion
    with pytest.raises(ValueError, match="Cannot pass both"):
        resolve_vram_budget_mb(4096 * mib, 1024)

    # Mixed invalid args: invalid vram_budget_mb MUST be rejected even when vram_budget_bytes is valid!
    valid_4g = 4294967296
    for bad_mb in (-1, False, True, 0.0, 1.5, "bad", None, MAX_VRAM_BUDGET_MB + 1):
        with pytest.raises(ValueError):
            resolve_vram_budget_mb(valid_4g, bad_mb)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            resolve_vram_budget_mb(None, bad_mb)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            validate_runtime_memory_options(vram_budget_mb=bad_mb)  # type: ignore[arg-type]

    # Invalid vram_budget_bytes rejected
    for bad_bytes in (True, False, 0, -1, 1.5, "4096", (MAX_VRAM_BUDGET_MB + 1) * mib):
        with pytest.raises(ValueError):
            resolve_vram_budget_mb(bad_bytes, 0)  # type: ignore[arg-type]

    # VSR consumer uses single-source _cfg._validate_vram_budget_mb
    vsr_init_src = inspect.getsource(vsr_mod.QuantFuncVsrTransformerBase.__init__)
    assert "_cfg._validate_vram_budget_mb(vram_budget_mb)" in vsr_init_src

    # Compiled mutation arm: dropping unconditional _validate_vram_budget_mb at top of resolve_vram_budget_mb
    # lets invalid mixed args (4 GiB, -1) / (4 GiB, False) slip through -> test turns RED!
    src = textwrap.dedent(inspect.getsource(resolve_vram_budget_mb))
    mut_src = src.replace("    vram_budget_mb = _validate_vram_budget_mb(vram_budget_mb)\n", "", 1)
    assert mut_src != src
    ns: dict[str, Any] = {}
    exec(mut_src, cfg_mod.__dict__, ns)
    mut_fn = ns["resolve_vram_budget_mb"]
    assert mut_fn(valid_4g, -1) == 4096
    assert mut_fn(valid_4g, False) == 4096


def test_builtin_capability_table_strict_1to1_parity_with_live_registered_models() -> None:
    from quantfunc.models._capabilities import BUILTIN_MODEL_CAPABILITIES
    from quantfunc.models.auto import _ensure_builtin_models_registered

    _ensure_builtin_models_registered()
    live = list_registered_models()
    builtin_keys = set(BUILTIN_MODEL_CAPABILITIES.keys())
    assert builtin_keys == set(live.keys()), (
        f"Drift between BUILTIN_MODEL_CAPABILITIES and live @register_model specs: "
        f"extra_static={builtin_keys - set(live)}, missing_static={set(live) - builtin_keys}"
    )
    for arch, caps in BUILTIN_MODEL_CAPABILITIES.items():
        spec = live[arch]
        for attr in (
            "supports_vae_path",
            "supports_refs_speedup",
            "supports_ref_latents_method",
            "supports_rope_scale",
        ):
            assert getattr(caps, attr) is getattr(spec, attr), (
                f"Capability drift for {arch}.{attr}: static={getattr(caps, attr)} vs live={getattr(spec, attr)}"
            )


def test_serve_cmds_capability_sets_parity_isolation_and_dynamic_unregister() -> None:
    expected_vae_path = frozenset(
        {
            "minimax_h3",
            "minimax_h3_image",
            "moss_image",
            "qwen_image",
            "wan",
            "scail2",
            "flux2",
            "flux3",
            "ideogram46",
            "zimage",
            "fibo2",
            "pssr",
            "openh3_regenerate",
            "seedvr2",
            "relayvsr",
            "flashvsr",
            "kandinsky_imagesr",
            "kandinsky_vsr",
        }
    )
    expected_refs_speedup = frozenset(
        {
            "minimax_h3",
            "minimax_h3_image",
            "moss_image",
            "ltx25",
            "qwenimage21",
            "qwen_image",
            "flux2",
            "flux3",
            "ideogram46",
            "zimage",
            "fibo2",
        }
    )
    expected_ref_latents_method = frozenset({"moss_image", "qwen_image", "flux2", "flux3"})
    expected_rope_scale = frozenset({"moss_image", "wan", "scail2", "flux2", "fibo2"})

    assert serve_cmds._VAE_PATH_SUPPORTED_MODELS == expected_vae_path
    assert serve_cmds._REFS_SPEEDUP_SUPPORTED_MODELS == expected_refs_speedup
    assert serve_cmds._REF_LATENTS_METHOD_MODELS == expected_ref_latents_method
    assert serve_cmds._ROPE_SCALE_MODELS == expected_rope_scale

    # Facade parity via quantfunc.cli
    assert cli._VAE_PATH_SUPPORTED_MODELS == expected_vae_path
    assert cli._REFS_SPEEDUP_SUPPORTED_MODELS == expected_refs_speedup
    assert cli._REF_LATENTS_METHOD_MODELS == expected_ref_latents_method
    assert cli._ROPE_SCALE_MODELS == expected_rope_scale

    # Independently test each of the 4 capability flags in strict isolation (0 cross-contamination)
    class _SynthModel:
        pass

    synth_arch = "_synth_wave_b4_iso"
    cap_to_set = {
        "supports_vae_path": serve_cmds._VAE_PATH_SUPPORTED_MODELS,
        "supports_refs_speedup": serve_cmds._REFS_SPEEDUP_SUPPORTED_MODELS,
        "supports_ref_latents_method": serve_cmds._REF_LATENTS_METHOD_MODELS,
        "supports_rope_scale": serve_cmds._ROPE_SCALE_MODELS,
    }
    try:
        for active_cap, target_set in cap_to_set.items():
            register_model(synth_arch, cls=_SynthModel, engine_arch=synth_arch, **{active_cap: True})
            for check_cap, check_set in cap_to_set.items():
                if check_cap == active_cap:
                    assert synth_arch in check_set
                else:
                    assert synth_arch not in check_set
    finally:
        unregister_model(synth_arch)
    for check_set in cap_to_set.values():
        assert synth_arch not in check_set

    # Unregistering a built-in model removes it from capability sets; re-registering restores it.
    from quantfunc.models.wan import QuantFuncWanTransformer3DModel

    orig_wan_spec = reg_mod.get_model_spec("wan")
    assert "wan" in serve_cmds._ROPE_SCALE_MODELS
    try:
        unregister_model("wan")
        assert "wan" not in serve_cmds._ROPE_SCALE_MODELS
        assert "wan" not in serve_cmds._VAE_PATH_SUPPORTED_MODELS
    finally:
        register_model(
            orig_wan_spec.arch,
            cls=QuantFuncWanTransformer3DModel,
            pipeline_classes=orig_wan_spec.pipeline_classes,
            transformer_classes=orig_wan_spec.transformer_classes,
            file_hints=orig_wan_spec.file_hints,
            default_config_path=orig_wan_spec.default_config_path,
            engine_arch=orig_wan_spec.engine_arch,
            supports_vae_path=orig_wan_spec.supports_vae_path,
            supports_refs_speedup=orig_wan_spec.supports_refs_speedup,
            supports_ref_latents_method=orig_wan_spec.supports_ref_latents_method,
            supports_rope_scale=orig_wan_spec.supports_rope_scale,
        )
    assert "wan" in serve_cmds._ROPE_SCALE_MODELS
    assert "wan" in serve_cmds._VAE_PATH_SUPPORTED_MODELS


def test_registry_capability_set_full_frozenset_algebra_and_hash() -> None:
    s = serve_cmds._ROPE_SCALE_MODELS
    fs = frozenset(s)
    assert s == fs
    # Dynamic view is intentionally unhashable (prevents silent dict/set key loss
    # after register_model/unregister_model); `.copy()` yields a hashable frozenset snapshot.
    with pytest.raises(TypeError):
        hash(s)
    snap = s.copy()
    assert isinstance(snap, frozenset) and hash(snap) == hash(fs)
    assert {snap: "ok"}[fs] == "ok"

    # Forward binary set operators -> frozenset
    assert (s | {"extra"}) == (fs | {"extra"}) and isinstance(s | {"extra"}, frozenset)
    assert (s & {"wan", "other"}) == frozenset({"wan"}) and isinstance(s & {"wan"}, frozenset)
    assert (s - {"wan"}) == (fs - {"wan"}) and isinstance(s - {"wan"}, frozenset)
    assert (s ^ {"wan", "extra"}) == (fs ^ {"wan", "extra"}) and isinstance(s ^ {"wan", "extra"}, frozenset)

    # Reverse binary operators with BOTH set and frozenset
    for lhs in ({"wan", "other"}, frozenset({"wan", "other"})):
        assert (lhs & s) == frozenset({"wan"})
        assert (lhs | s) == (lhs | fs)
        assert (lhs - s) == frozenset({"other"})
        assert (lhs ^ s) == (lhs ^ fs)

    # frozenset methods
    assert s.issubset(fs | {"extra"})
    assert not s.issubset({"wan"})
    assert s.issuperset({"wan", "flux2"})
    assert not s.issuperset({"wan", "missing"})
    assert s.isdisjoint({"krea2"})
    assert not s.isdisjoint({"wan"})
    assert s.union({"extra"}) == (fs | {"extra"})
    assert s.intersection({"wan", "krea2"}) == frozenset({"wan"})
    assert s.difference({"wan"}) == (fs - {"wan"})
    assert s.symmetric_difference({"wan", "extra"}) == (fs ^ {"wan", "extra"})
    cp = s.copy()
    assert isinstance(cp, frozenset) and cp == fs

    # extra sequence normalization (list/tuple -> frozenset)
    custom = serve_cmds._RegistryCapabilitySet("supports_rope_scale", extra=["x", "x", "y"])
    assert isinstance(custom._extra, frozenset)
    assert "x" in custom and "y" in custom

    # Unknown capability attr rejected fail-closed
    with pytest.raises(ValueError, match="Unknown capability attribute"):
        models_with_capability("supports_nonexistent")


def test_register_model_and_modelspec_reject_non_bool_capability_flags() -> None:
    class _Dummy:
        pass

    cap_names = (
        "supports_vae_path",
        "supports_refs_speedup",
        "supports_ref_latents_method",
        "supports_rope_scale",
    )
    for cap in cap_names:
        for bad_val in ("false", "true", 1, 0, None, []):
            with pytest.raises(ValueError, match=f"{cap} must be a bool"):
                register_model("_bad_bool_arch", cls=_Dummy, **{cap: bad_val})  # type: ignore[arg-type]
            with pytest.raises(ValueError, match=f"{cap} must be a bool"):
                ModelSpec(arch="_bad_bool_arch", cls=_Dummy, **{cap: bad_val})  # type: ignore[arg-type]


def test_cold_cli_invalid_vae_path_zero_heavy_imports_and_fast_latency() -> None:
    probe = textwrap.dedent(
        """
        import json, sys, time
        from quantfunc import cli
        t0 = time.perf_counter()
        rc = cli.main([
            "render",
            "--model", "krea2",
            "--model-id", "dummy",
            "--prompt", "hello",
            "--vae-path", "foo.safetensors",
        ])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        heavy = [m for m in ("torch", "diffusers", "transformers") if m in sys.modules]
        print(json.dumps({"rc": rc, "elapsed_ms": elapsed_ms, "heavy": heavy}))
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=True,
    )
    last_line = [ln for ln in proc.stdout.splitlines() if ln.strip()][-1]
    data = json.loads(last_line)
    assert data["rc"] == 1
    assert data["heavy"] == [], f"Cold CLI error path imported heavy modules: {data['heavy']}"
    assert data["elapsed_ms"] < 200.0, f"Cold CLI validation too slow: {data['elapsed_ms']:.2f} ms"


def test_registry_and_capability_sets_multithreaded_stress() -> None:
    class _ThreadModel:
        pass

    errors: list[BaseException] = []
    barrier = threading.Barrier(8)

    def _worker(tid: int) -> None:
        arch = f"_synth_mt_{tid}"
        try:
            barrier.wait()
            for it in range(150):
                register_model(
                    arch,
                    cls=_ThreadModel,
                    transformer_classes=(f"SynthMtClass{tid}",),
                    file_hints=(f"*synth_mt_{tid}*",),
                    engine_arch=arch,
                    supports_vae_path=(it % 2 == 0),
                    supports_rope_scale=(it % 3 == 0),
                )
                _ = arch in serve_cmds._VAE_PATH_SUPPORTED_MODELS
                _ = len(serve_cmds._ROPE_SCALE_MODELS)
                _ = list_registered_models()
                try:
                    detect_model_arch({"_class_name": f"SynthMtClass{tid}"})
                except ValueError:
                    pass
                unregister_model(arch)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)
        finally:
            unregister_model(arch)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == [], f"Registry thread-safety errors: {errors}"
