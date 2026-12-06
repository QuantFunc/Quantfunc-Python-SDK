"""Online HTTP / FastAPI serving example with per-request parameter switching.

Demonstrates how to keep a single warm pipeline resident in GPU memory via
``ServingPipeline`` and dynamically switch per-request conditioning inputs,
engine runtime dials (``sol``, ``loras`` via logical registry aliases,
``quality_enhance``, ``fbcache``/``block_cache``, ``stepcache``/``step_cache``,
``attention_backend``, ``default_steps``, ``sampler`` switching across
``res_multistep``, ``euler``, and ``lcm``), and single-stage vs two-stage
workflows without reloading base weights.

FastAPI and Uvicorn are strictly optional; when absent, the script falls back
to a pure-stdlib ``ThreadingHTTPServer``.

Pure-CPU self-test (zero model weights, zero GPU, works with or without FastAPI):
    CUDA_VISIBLE_DEVICES="" python3 examples/12_http_fastapi_server.py --self-test
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if (_REPO_ROOT / "quantfunc").is_dir() and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import quantfunc.pipelines.http_server as _http_server  # noqa: E402
from quantfunc import (  # noqa: E402
    FlowMatchResMultistepScheduler,
    LoRAEntry,
    LoRAManager,
    ServingPipeline,
    SolConfig,
    StageSpec,
    __version__,
)
from quantfunc.accelerate.hooks import attach_session_hooks  # noqa: E402
from quantfunc.pipelines.http_server import (  # noqa: E402
    DEFAULT_MAX_HTTP_BODY_BYTES,
    DEFAULT_MAX_MEDIA_BYTES,
    ServingHTTPController,
    build_app,
    build_stdlib_server,
    decode_media_input,
    make_stdlib_handler,
    map_exception_to_http,
)

if TYPE_CHECKING:
    HAS_FASTAPI: bool
    GenerateRequest: Any

__all__ = [
    "DEFAULT_MAX_HTTP_BODY_BYTES",
    "DEFAULT_MAX_MEDIA_BYTES",
    "GenerateRequest",
    "HAS_FASTAPI",
    "ServingHTTPController",
    "build_app",
    "build_stdlib_server",
    "decode_media_input",
    "main",
    "make_stdlib_handler",
    "map_exception_to_http",
    "parse_args",
    "run_self_test",
]


def __getattr__(name: str) -> Any:
    if name in ("HAS_FASTAPI", "GenerateRequest"):
        return getattr(_http_server, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))


# ── Pure-CPU self-test harness (zero weights, zero GPU) ─────────────────────


def _write_dummy_lora_safetensors(path: Path) -> Path:
    raw = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
    header = json.dumps(
        {
            "transformer_blocks.0.attn.to_q.lora_A.weight": {
                "dtype": "F32",
                "shape": [2, 2],
                "data_offsets": [0, len(raw)],
            },
            "transformer_blocks.0.attn.to_q.lora_B.weight": {
                "dtype": "F32",
                "shape": [2, 2],
                "data_offsets": [0, len(raw)],
            },
        },
        separators=(",", ":"),
    ).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(header)))
        fh.write(header)
        fh.write(raw)
    return path


class _SelfTestHandle:
    """Pure-CPU minimal engine handle tracking LoRA binds for ``--self-test``."""

    def __init__(self) -> None:
        self.loras_history: list[list[dict[str, Any]]] = []
        self.applied_lora_sig: str = "[]"
        self.session_open: bool = False
        self.closed: bool = False

    def set_loras(self, prepared: list[dict[str, Any]]) -> None:
        self.loras_history.append([dict(item) for item in prepared])
        self.applied_lora_sig = json.dumps(prepared, sort_keys=True, separators=(",", ":"))

    def end_session_if_open(self) -> tuple[bool, bool]:
        was = self.session_open
        self.session_open = False
        return (was, True)

    def resident_vram_bytes(self) -> int:
        return 0 if self.closed else 4 * (1 << 30)

    def destroy(self) -> None:
        self.closed = True


class _SelfTestTransformer:
    """Pure-CPU transformer backed by the real ``LoRAManager`` for ``--self-test``."""

    _is_quantfunc_transformer = True
    model_arch = "demo"

    def __init__(self, cache_dir: Path) -> None:
        self._handle = _SelfTestHandle()
        self._lora_manager = LoRAManager(
            self._handle,
            cache_dir=cache_dir,
            on_before_rebind=self.end_session_if_open,
        )
        self.quality_enhance: bool = False
        self.block_cache: float = 0.0
        self.step_cache: float = 0.0
        self.sol_config: SolConfig | None = None
        self.attention_backend: str = "auto"
        self._default_steps: int = 8
        self.reset_calls: int = 0
        self.closed: bool = False

    @property
    def active_loras(self) -> list[LoRAEntry]:
        return list(self._lora_manager.active_loras)

    def configure_lora_policy(
        self,
        *,
        lora_registry: Mapping[str, str | os.PathLike[str]] | None = None,
        allowed_lora_roots: Sequence[str | os.PathLike[str]] | None = None,
        strict_registry: bool = False,
    ) -> None:
        self._lora_manager.configure_policy(
            lora_registry=lora_registry,
            allowed_lora_roots=allowed_lora_roots,
            strict_registry=strict_registry,
        )

    def set_loras(
        self,
        loras: Sequence[Any],
        *,
        force: bool = False,
        lora_registry: Mapping[str, str | os.PathLike[str]] | None = None,
        allowed_lora_roots: Sequence[str | os.PathLike[str]] | None = None,
        strict_registry: bool | None = None,
    ) -> None:
        self._lora_manager.set_loras(
            loras,
            force=force,
            lora_registry=lora_registry,
            allowed_lora_roots=allowed_lora_roots,
            strict_registry=strict_registry,
        )

    def unload_loras(self, *, force: bool = False) -> None:
        self._lora_manager.unload_loras(force=force)

    def set_quality_enhance(self, enabled: bool) -> None:
        self.quality_enhance = bool(enabled)

    def set_cache(self, block_cache: float | None = None, step_cache: float | None = None) -> None:
        if block_cache is not None:
            self.block_cache = float(block_cache)
        if step_cache is not None:
            self.step_cache = float(step_cache)

    def set_sol(self, sol_config: SolConfig | None) -> None:
        self.sol_config = sol_config

    def set_attention_backend(self, backend: str) -> None:
        self.attention_backend = str(backend)

    def set_default_steps(self, n: int) -> None:
        self._default_steps = int(n)

    def end_session_if_open(self) -> tuple[bool, bool]:
        return self._handle.end_session_if_open()

    def resident_vram_bytes(self) -> int:
        return self._handle.resident_vram_bytes()

    def reset_request_state(self) -> None:
        self.end_session_if_open()
        self.reset_calls += 1

    def close(self) -> None:
        self.closed = True
        self._handle.destroy()


class _SelfTestPipe:
    """Minimal warm pipeline recording active dials and supporting optional slow delay."""

    def __init__(self, transformer: _SelfTestTransformer) -> None:
        self.transformer = transformer
        self.scheduler = FlowMatchResMultistepScheduler()
        self.scheduler.set_timesteps(2)
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> dict[str, Any]:
        delay = float(kwargs.get("delay_s", 0.0) or 0.0)
        if delay > 0.0:
            time.sleep(delay)
        self.transformer._handle.session_open = True
        rec = {
            "prompt": kwargs.get("prompt"),
            "negative_prompt": kwargs.get("negative_prompt"),
            "width": kwargs.get("width", 512),
            "height": kwargs.get("height", 512),
            "has_image": kwargs.get("image") is not None,
            "has_mask": kwargs.get("mask") is not None,
            "quality_enhance": self.transformer.quality_enhance,
            "block_cache": self.transformer.block_cache,
            "step_cache": self.transformer.step_cache,
            "sol_enabled": bool(self.transformer.sol_config and self.transformer.sol_config.enabled),
            "attention_backend": self.transformer.attention_backend,
            "sampler_mode": getattr(self.scheduler, "sampler_mode", None),
            "active_loras": [(e.path, e.scale) for e in self.transformer.active_loras],
            "lora_bind_count": len(self.transformer._handle.loras_history),
        }
        self.calls.append(rec)
        return rec


def _http_json(
    base_url: str,
    method: str,
    path: str,
    payload: Mapping[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(f"{base_url}{path}", data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return int(err.code), json.loads(err.read().decode("utf-8"))


def run_self_test() -> int:
    """Run a complete pure-CPU positive + negative HTTP self-test (stdlib + optional FastAPI)."""
    with tempfile.TemporaryDirectory(prefix="qf_http_selftest_") as td:
        root = Path(td)
        lora_dir = root / "loras"
        media_dir = root / "media"
        media_dir.mkdir(parents=True, exist_ok=True)
        style_lora = _write_dummy_lora_safetensors(lora_dir / "style.safetensors")
        sample_img = media_dir / "sample.bin"
        sample_img.write_bytes(b"PNGDATA")

        xfm = _SelfTestTransformer(cache_dir=root / "cache")
        pipe = _SelfTestPipe(xfm)
        attach_session_hooks(pipe)

        server = ServingPipeline(
            pipe,
            lora_registry={"style": str(style_lora)},
            allowed_lora_roots=[str(lora_dir)],
            strict_lora_registry=True,
            sticky_loras=True,
            busy_timeout=1.0,
        )

        def _build_two_stage(req_payload: Mapping[str, Any]) -> list[StageSpec]:
            w = int(req_payload.get("width") or 512)
            h = int(req_payload.get("height") or 512)
            return [
                StageSpec(name="draft", width=w, height=h, num_inference_steps=4, output_type="latent"),
                StageSpec(
                    name="refine",
                    width=int(w * 1.5),
                    height=int(h * 1.5),
                    num_inference_steps=4,
                    denoise=0.5,
                    transformer_overrides={"quality_enhance": True},
                    output_type="pil",
                ),
            ]

        httpd = build_stdlib_server(
            server,
            host="127.0.0.1",
            port=0,
            stage_builders={"two_stage": _build_two_stage},
            allowed_media_roots=[str(media_dir)],
            max_media_bytes=4096,
        )
        port = httpd.server_address[1]
        base_url = f"http://127.0.0.1:{port}"
        srv_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        srv_thread.start()

        try:
            # 1. /health and /v1/status
            code, health = _http_json(base_url, "GET", "/health")
            assert code == 200 and health["ready"] is True, f"health failed: {code} {health}"
            assert health["version"] == __version__, f"health version mismatch: {health}"

            code, st = _http_json(base_url, "GET", "/v1/status")
            assert code == 200 and st["ready"] is True, f"status failed: {code} {st}"
            assert st["lora_aliases"] == ["style"]
            assert st["sampler_mode"] == "res_multistep"
            assert str(root) not in json.dumps(st), "status leaked absolute host directory!"

            # 2. Req 1: single-stage + default res_multistep + style:0.8 + fbcache + sol + quality_enhance + int8 + safe media
            code, r1 = _http_json(
                base_url,
                "POST",
                "/v1/generate",
                {
                    "prompt": "alpine sunrise",
                    "negative_prompt": "blurry",
                    "image": {"data_uri": "data:application/octet-stream;base64,UE5H"},
                    "mask": {"path": str(sample_img)},
                    "loras": [{"name": "style", "scale": 0.8}],
                    "fbcache": 0.05,
                    "sol": {"enabled": True, "tau": 1.3},
                    "quality_enhance": True,
                    "attention_backend": "int8",
                },
            )
            assert code == 200, f"Req1 failed: {code} {r1}"
            res1 = r1["result"]
            assert res1["quality_enhance"] is True
            assert abs(res1["block_cache"] - 0.05) < 1e-6
            assert res1["sol_enabled"] is True
            assert res1["attention_backend"] == "int8"
            assert res1["sampler_mode"] == "res_multistep"
            assert res1["has_image"] is True and res1["has_mask"] is True
            assert res1["lora_bind_count"] == 1

            # 3. Req 2: same LoRA (O(1) hit -> 0 extra binds!) + online sampler="euler" + two-stage switching
            code, r2 = _http_json(
                base_url,
                "POST",
                "/v1/generate",
                {
                    "prompt": "ocean sunset",
                    "loras": [{"name": "style", "scale": 0.8}],
                    "sampler": "euler",
                    "mode": "two_stage",
                    "return_all_stages": True,
                },
            )
            assert code == 200, f"Req2 failed: {code} {r2}"
            stages_out = r2["result"]
            assert len(stages_out) == 2
            assert stages_out[0]["output"]["lora_bind_count"] == 1
            assert stages_out[0]["output"]["sampler_mode"] == "euler"
            assert stages_out[1]["output"]["sampler_mode"] == "euler"
            assert stages_out[1]["output"]["quality_enhance"] is True
            assert stages_out[1]["output"]["width"] == 768

            # 3b. Req 2b: online sampler="lcm"
            code, r2_lcm = _http_json(
                base_url,
                "POST",
                "/v1/generate",
                {"prompt": "lcm skyline", "sampler": "lcm"},
            )
            assert code == 200, f"Req2b (lcm) failed: {code} {r2_lcm}"
            assert r2_lcm["result"]["sampler_mode"] == "lcm"

            # 4. Req 3: omit loras & sampler -> resets to [] and restores default res_multistep + single-stage
            code, r3 = _http_json(
                base_url,
                "POST",
                "/v1/generate",
                {"prompt": "minimal desert", "mode": "single"},
            )
            assert code == 200, f"Req3 failed: {code} {r3}"
            assert r3["result"]["active_loras"] == []
            assert r3["result"]["quality_enhance"] is False
            assert r3["result"]["sol_enabled"] is False
            assert r3["result"]["sampler_mode"] == "res_multistep"

            # 5. Negative controls: 403 traversal, 400 unknown key, 400 invalid sampler, 400 alias conflict, 429 busy, 400 SSRF
            code, _ = _http_json(
                base_url,
                "POST",
                "/v1/generate",
                {"prompt": "bad_sampler", "sampler": "invalid_sampler"},
            )
            assert code == 400, f"Expected 400 for invalid sampler, got {code}"
            code, _ = _http_json(
                base_url,
                "POST",
                "/v1/generate",
                {"prompt": "evil", "loras": ["../../etc/passwd"]},
            )
            assert code == 403, f"Expected 403 for traversal LoRA, got {code}"

            code, _ = _http_json(
                base_url,
                "POST",
                "/v1/generate",
                {"prompt": "bad", "overrides": {"unknown_dial": 1}},
            )
            assert code in (400, 422), f"Expected 400/422 for unknown dial, got {code}"

            code, _ = _http_json(
                base_url,
                "POST",
                "/v1/generate",
                {"prompt": "bad", "fbcache": 0.05, "block_cache": 0.1},
            )
            assert code == 400, f"Expected 400 for conflicting alias, got {code}"

            code, _ = _http_json(
                base_url,
                "POST",
                "/v1/generate",
                {"prompt": "ssrf", "image": "http://169.254.169.254/latest"},
            )
            assert code == 400, f"Expected 400 for SSRF URL, got {code}"

            # Concurrent busy control -> 429
            slow_result: list[tuple[int, dict[str, Any]]] = []
            slow_t = threading.Thread(
                target=lambda: slow_result.append(
                    _http_json(
                        base_url,
                        "POST",
                        "/v1/generate",
                        {"prompt": "slow", "extra_kwargs": {"delay_s": 0.35}},
                    )
                )
            )
            slow_t.start()
            time.sleep(0.08)
            busy_code, _ = _http_json(
                base_url,
                "POST",
                "/v1/generate",
                {"prompt": "fast_fail", "busy_timeout": 0.02},
            )
            slow_t.join(timeout=5.0)
            assert busy_code == 429, f"Expected 429 when pipeline is busy, got {busy_code}"
            assert slow_result and slow_result[0][0] == 200

            # Recovery check: service remains healthy after negative requests
            code, r_ok = _http_json(base_url, "POST", "/v1/generate", {"prompt": "after errors"})
            assert code == 200 and r_ok["ok"] is True

            # Optional FastAPI TestClient verification when fastapi + httpx are available
            fastapi_checked = False
            if _http_server.HAS_FASTAPI:
                try:
                    from fastapi.testclient import TestClient

                    app = build_app(
                        server,
                        stage_builders={"two_stage": _build_two_stage},
                        allowed_media_roots=[str(media_dir)],
                        max_media_bytes=4096,
                    )
                    client = TestClient(app)
                    health_resp = client.get("/health")
                    assert health_resp.status_code == 200
                    assert health_resp.json()["version"] == __version__
                    assert client.get("/v1/status").status_code == 200
                    resp = client.post("/v1/generate", json={"prompt": "fastapi check", "sol": None, "sampler": "euler"})
                    assert resp.status_code == 200
                    assert resp.json()["result"]["sampler_mode"] == "euler"
                    resp_lcm = client.post("/v1/generate", json={"prompt": "fastapi lcm", "sampler": "lcm"})
                    assert resp_lcm.status_code == 200
                    assert resp_lcm.json()["result"]["sampler_mode"] == "lcm"
                    resp_default = client.post("/v1/generate", json={"prompt": "fastapi default"})
                    assert resp_default.status_code == 200
                    assert resp_default.json()["result"]["sampler_mode"] == "res_multistep"
                    bad_sampler_resp = client.post("/v1/generate", json={"prompt": "bad", "sampler": "unknown"})
                    assert bad_sampler_resp.status_code in (400, 422)
                    bad_resp = client.post("/v1/generate", json={"prompt": "bad", "unknown_top_key": 1})
                    assert bad_resp.status_code in (400, 422)
                    fastapi_checked = True
                except ImportError:
                    pass

            print(
                f"HTTP SELF-TEST PASS (stdlib=OK, fastapi={fastapi_checked}, "
                f"lora_binds={len(xfm._handle.loras_history)}, total_requests={server.status()['total_requests']})"
            )
            return 0
        finally:
            httpd.shutdown()
            httpd.server_close()
            server.close()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="QuantFunc online HTTP / FastAPI serving example.")
    parser.add_argument("--self-test", action="store_true", help="Run pure-CPU end-to-end self-test and exit.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()

    print(
        "To serve a live model pipeline, construct your loaded pipeline with QuantFunc, "
        "wrap it in ServingPipeline(pipe, lora_registry=..., allowed_lora_roots=...), "
        "and pass it to build_app(server) (FastAPI + uvicorn) or build_stdlib_server(server). "
        "Run with --self-test for an immediate pure-CPU end-to-end demo.",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
