"""Gate 1: Append-only public API & schema lock against frozen SDK v0.1.11 (commit e5a00e0)."""

from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path
from typing import Any

import pytest

import quantfunc
from quantfunc.core.overrides import RUNTIME_OVERRIDE_HTTP_KEYS
from quantfunc.pipelines import http_server

REPO_ROOT = Path(__file__).resolve().parent.parent
LOCK_FILE = Path(__file__).resolve().parent / "sdk_public_api_lock_v0111.json"
_EXPECTED_LOCK_SHA256 = "74b9c7cd3a0466590423bfc6548bf20b125ebbb4b32ae77c6a2d7e27a87d8099"

# Track 3 v2.2 explicitly certified default-value upgrades from v0.1.11 -> v0.1.12.
# ANY OTHER literal default drift against sdk_public_api_lock_v0111.json MUST fail closed!
_CERTIFIED_DEFAULT_UPGRADES: dict[tuple[str, str], tuple[Any, Any]] = {
    ("FastClipEncoder.__init__", "attention_backend"): ("auto", "int8"),
    ("FastClipEncoder.probe", "attention_backend"): ("auto", "int8"),
    ("load_fast_clip", "attention_backend"): ("auto", "int8"),
    ("load_minimax_h3_pipeline", "scheduler"): ("res_multistep", "lcm"),
}


def _verify_lock_integrity(lock_data: dict[str, Any]) -> None:
    recorded = lock_data.get("sha256")
    if recorded != _EXPECTED_LOCK_SHA256:
        raise AssertionError(
            f"Lock file sha256 mismatch: got {recorded!r}, expected {_EXPECTED_LOCK_SHA256!r}"
        )
    check_copy = dict(lock_data)
    check_copy.pop("sha256", None)
    canonical = json.dumps(check_copy, sort_keys=True, separators=(",", ":")).encode("utf-8")
    actual = hashlib.sha256(canonical).hexdigest()
    if actual != recorded:
        raise AssertionError(f"Lock file content tampered: actual sha256 {actual!r} != recorded {recorded!r}")


def _resolve_live_callable(sym_id: str) -> Any:
    from quantfunc import enhance
    from quantfunc.models import base, clip, ltx25, minimax_h3, minimax_h3_image, minimax_h3_vae, qwenimage21, vae
    from quantfunc.pipelines import (
        fibo2,
        flux2,
        flux3,
        ideogram46,
        krea2,
        ltx25 as p_ltx25,
        minimax_h3 as p_h3,
        minimax_h3_image as p_h3_img,
        moss_image,
        openh3_regenerate,
        pssr,
        qwen_image,
        qwenimage21 as p_q21,
        wan,
        zimage,
    )

    ns: dict[str, Any] = {
        "QuantFuncBaseTransformer": base.QuantFuncBaseTransformer,
        "QuantFuncLTX25Transformer3DModel": ltx25.QuantFuncLTX25Transformer3DModel,
        "QuantFuncQwenImage21Transformer2DModel": qwenimage21.QuantFuncQwenImage21Transformer2DModel,
        "QuantFuncMiniMaxH3Transformer3DModel": minimax_h3.QuantFuncMiniMaxH3Transformer3DModel,
        "QuantFuncMiniMaxH3ImageTransformer2DModel": minimax_h3_image.QuantFuncMiniMaxH3ImageTransformer2DModel,
        "QuantFuncVAE": vae.QuantFuncVAE,
        "load_vae": vae.load_vae,
        "QuantFuncMiniMaxH3VideoVAE": minimax_h3_vae.QuantFuncMiniMaxH3VideoVAE,
        "FastClipEncoder": clip.FastClipEncoder,
        "load_fast_clip": clip.load_fast_clip,
        "load_minimax_h3_pipeline": p_h3.load_minimax_h3_pipeline,
        "load_minimax_h3_image_pipeline": p_h3_img.load_minimax_h3_image_pipeline,
        "load_ltx25_pipeline": p_ltx25.load_ltx25_pipeline,
        "load_qwenimage21_pipeline": p_q21.load_qwenimage21_pipeline,
        "load_qwen_image_pipeline": qwen_image.load_qwen_image_pipeline,
        "load_flux2_pipeline": flux2.load_flux2_pipeline,
        "load_flux3_pipeline": flux3.load_flux3_pipeline,
        "load_moss_image_pipeline": moss_image.load_moss_image_pipeline,
        "load_wan_pipeline": wan.load_wan_pipeline,
        "load_fibo2_pipeline": fibo2.load_fibo2_pipeline,
        "load_ideogram46_pipeline": ideogram46.load_ideogram46_pipeline,
        "load_zimage_pipeline": zimage.load_zimage_pipeline,
        "load_krea2_pipeline": krea2.load_krea2_pipeline,
        "load_pssr_pipeline": pssr.load_pssr_pipeline,
        "load_openh3_regenerate_pipeline": openh3_regenerate.load_openh3_regenerate_pipeline,
        "refine_regions": enhance.refine_regions,
        "detect_face_tracks": enhance.detect_face_tracks,
        "flow_lock_regions": enhance.flow_lock_regions,
        "progressive_handoff_av": enhance.progressive_handoff_av,
        "solve_progressive_sigmas": enhance.solve_progressive_sigmas,
    }
    if "." in sym_id:
        cls_name, meth_name = sym_id.split(".", 1)
        obj = getattr(ns[cls_name], meth_name)
        return inspect.unwrap(obj)
    return inspect.unwrap(ns[sym_id])


def _extract_live_signature(
    fn: Any,
) -> tuple[list[str], set[str], bool, set[str], dict[str, Any]]:
    sig = inspect.signature(fn)
    pos_names: list[str] = []
    all_kw_names: set[str] = set()
    required_names: set[str] = set()
    defaults: dict[str, Any] = {}
    has_var_kw = False
    for p in sig.parameters.values():
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
            pos_names.append(p.name)
            if p.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD:
                all_kw_names.add(p.name)
        elif p.kind == inspect.Parameter.KEYWORD_ONLY:
            all_kw_names.add(p.name)
        elif p.kind == inspect.Parameter.VAR_KEYWORD:
            has_var_kw = True
            continue
        elif p.kind == inspect.Parameter.VAR_POSITIONAL:
            continue
        if p.default is inspect.Parameter.empty:
            required_names.add(p.name)
        else:
            defaults[p.name] = p.default
    return pos_names, all_kw_names, has_var_kw, required_names, defaults


def _assert_callable_append_only(
    sym_id: str,
    baseline: dict[str, Any],
    live_pos: list[str],
    live_kw: set[str],
    live_has_kw: bool,
    live_required: set[str] | None = None,
    live_defaults: dict[str, Any] | None = None,
) -> None:
    base_pos: list[str] = list(baseline["positional"])
    # For bound @classmethod inspected via class, strip leading cls if inspect stripped it
    if base_pos and base_pos[0] == "cls" and (not live_pos or live_pos[0] != "cls"):
        base_pos = base_pos[1:]
    if live_pos[: len(base_pos)] != base_pos:
        raise AssertionError(
            f"{sym_id}: positional parameter prefix broken! "
            f"baseline={base_pos}, live={live_pos}"
        )
    base_kw = set(baseline["kwonly"])
    missing_kw = sorted(base_kw - live_kw)
    if missing_kw:
        raise AssertionError(
            f"{sym_id}: dropped explicit keyword-only parameter(s): {missing_kw} "
            f"(has_var_kw={live_has_kw})"
        )
    base_all = set(base_pos) | base_kw
    if live_required is not None:
        new_required = sorted(live_required - base_all)
        if new_required:
            raise AssertionError(
                f"{sym_id}: breaking newly added required parameter(s) without default: {new_required}"
            )
    if live_defaults is not None:
        for param_name, base_default in sorted(baseline.get("literal_defaults", {}).items()):
            if param_name not in live_defaults:
                raise AssertionError(
                    f"{sym_id}: baseline defaulted parameter {param_name!r} lost its default value!"
                )
            live_default = live_defaults[param_name]
            if live_default != base_default:
                allowed = _CERTIFIED_DEFAULT_UPGRADES.get((sym_id, param_name))
                if allowed != (base_default, live_default):
                    raise AssertionError(
                        f"{sym_id}.{param_name}: uncertified default drift "
                        f"{base_default!r} -> {live_default!r}"
                    )


def test_lock_file_sha256_self_digest_and_tamper_detection() -> None:
    """Lock JSON must match embedded SHA-256 and _EXPECTED_LOCK_SHA256; tampering must fail closed."""
    data = json.loads(LOCK_FILE.read_text(encoding="utf-8"))
    _verify_lock_integrity(data)
    assert data["baseline_git_ref"] == "e5a00e0"
    assert len(data["callables"]) >= 40
    assert len(data["top_level_exports"]) >= 100, (
        f"Lock file must freeze full v0.1.11 _LAZY_EXPORTS surface (>=100), got {len(data['top_level_exports'])}"
    )

    # Mutation control: modifying a field without updating digest MUST fail closed
    tampered = dict(data)
    tampered["baseline_sdk_version"] = "0.0.0"
    with pytest.raises(AssertionError, match="tampered"):
        _verify_lock_integrity(tampered)


def test_top_level_exports_and_all_42_callables_strict_append_only() -> None:
    """Every v0.1.11 top-level export and positional/keyword signature prefix MUST remain intact."""
    data = json.loads(LOCK_FILE.read_text(encoding="utf-8"))
    _verify_lock_integrity(data)
    assert len(data["top_level_exports"]) >= 100

    live_exports = set(quantfunc.__all__)
    missing_exports = sorted(set(data["top_level_exports"]) - live_exports)
    assert missing_exports == [], f"Dropped v0.1.11 top-level exports: {missing_exports}"
    for sym in data["top_level_exports"]:
        assert getattr(quantfunc, sym) is not None

    for sym_id, baseline in sorted(data["callables"].items()):
        live_fn = _resolve_live_callable(sym_id)
        live_pos, live_kw, live_has_kw, live_req, live_defs = _extract_live_signature(live_fn)
        _assert_callable_append_only(
            sym_id,
            baseline,
            live_pos,
            live_kw,
            live_has_kw,
            live_required=live_req,
            live_defaults=live_defs,
        )

    # Critical default invariants from Track 3 v2.2
    from quantfunc.models.clip import FastClipEncoder
    from quantfunc.models.vae import QuantFuncVAE
    from quantfunc.pipelines.minimax_h3 import load_minimax_h3_pipeline

    assert inspect.signature(FastClipEncoder.__init__).parameters["attention_backend"].default == "int8"
    assert inspect.signature(load_minimax_h3_pipeline).parameters["scheduler"].default == "lcm"
    vae_dec_params = list(inspect.signature(QuantFuncVAE.decode).parameters.values())
    assert [p.name for p in vae_dec_params[:3]] == ["self", "z", "timestep"]
    assert vae_dec_params[2].default is None

    # Mutation control 1: reordering a positional parameter MUST trip _assert_callable_append_only
    ltx_base = data["callables"]["QuantFuncLTX25Transformer3DModel.forward"]
    reordered = list(ltx_base["positional"])
    reordered[1], reordered[2] = reordered[2], reordered[1]
    with pytest.raises(AssertionError, match="positional parameter prefix broken"):
        _assert_callable_append_only(
            "QuantFuncLTX25Transformer3DModel.forward",
            ltx_base,
            reordered,
            set(ltx_base["kwonly"]),
            True,
        )

    # Mutation control 2: adding a new required (no-default) parameter MUST fail closed
    with pytest.raises(AssertionError, match="newly added required parameter"):
        _assert_callable_append_only(
            "QuantFuncLTX25Transformer3DModel.forward",
            ltx_base,
            list(ltx_base["positional"]) + ["breaking_required_arg"],
            set(ltx_base["kwonly"]) | {"breaking_required_arg"},
            True,
            live_required={"self", "hidden_states", "breaking_required_arg"},
            live_defaults=dict(ltx_base.get("literal_defaults", {})),
        )

    # Mutation control 3: uncertified literal_defaults drift MUST fail closed
    clip_base = data["callables"]["FastClipEncoder.__init__"]
    drifted_defs = dict(clip_base["literal_defaults"])
    drifted_defs["attention_backend"] = "int8"
    drifted_defs["vram_budget_mb"] = 9999
    with pytest.raises(AssertionError, match="uncertified default drift"):
        _assert_callable_append_only(
            "FastClipEncoder.__init__",
            clip_base,
            list(clip_base["positional"]),
            set(clip_base["kwonly"]),
            bool(clip_base["has_kwarg"]),
            live_required={"self", "weights_path"},
            live_defaults=drifted_defs,
        )


def test_http_override_keys_and_aliases_preserved() -> None:
    """http_server._OVERRIDE_KEYS must equal RUNTIME_OVERRIDE_HTTP_KEYS preserving fbcache/stepcache."""
    assert http_server._OVERRIDE_KEYS == RUNTIME_OVERRIDE_HTTP_KEYS
    assert "fbcache" in http_server._OVERRIDE_KEYS
    assert "stepcache" in http_server._OVERRIDE_KEYS
    assert "step_cache_diff_beta" in http_server._OVERRIDE_KEYS
    assert "refine_steps" in http_server._OVERRIDE_KEYS
    assert "refine_step_anchor" in http_server._OVERRIDE_KEYS
    assert "refine_step_pct" not in http_server._OVERRIDE_KEYS

    req_cls = http_server._get_generate_request_cls()
    if req_cls is not Any:
        req_fields = set(getattr(req_cls, "model_fields", None) or getattr(req_cls, "__fields__", {}))
        assert RUNTIME_OVERRIDE_HTTP_KEYS.issubset(req_fields)
        req_inst = req_cls(step_cache=0.2, step_cache_diff_beta=0.25)
        dump = (
            req_inst.model_dump(exclude_unset=True)
            if hasattr(req_inst, "model_dump")
            else req_inst.dict(exclude_unset=True)
        )
        assert dump == {"step_cache": 0.2, "step_cache_diff_beta": 0.25}

        fastapi = pytest.importorskip("fastapi")
        _ = fastapi
        testclient_mod = pytest.importorskip("fastapi.testclient")
        seen_overrides: list[Any] = []

        class _FakeServer:
            def health(self) -> dict[str, Any]:
                return {"ok": True}

            def status(self) -> dict[str, Any]:
                return {"ready": True}

            async def agenerate(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
                seen_overrides.append(kwargs.get("overrides"))
                return {"ok": True}

        app = http_server.build_app(_FakeServer())  # type: ignore[arg-type]
        client = testclient_mod.TestClient(app)
        resp = client.post(
            "/v1/generate",
            json={"prompt": "test", "step_cache": 0.2, "step_cache_diff_beta": 0.25},
        )
        assert resp.status_code == 200, resp.text
        assert len(seen_overrides) == 1
        assert seen_overrides[0].step_cache == pytest.approx(0.2)
        assert seen_overrides[0].step_cache_diff_beta == pytest.approx(0.25)

        bad_resp = client.post("/v1/generate", json={"prompt": "test", "bogus_extra": 1})
        assert bad_resp.status_code == 422

