"""Model-agnostic online HTTP / FastAPI serving adapter for ``ServingPipeline``.

Provides the audited 3-route HTTP surface (``GET /health``, ``GET /v1/status``,
``POST /v1/generate``) over both FastAPI/Uvicorn and a pure-stdlib
``ThreadingHTTPServer`` fallback with zero top-level optional-dependency imports.
"""

from __future__ import annotations

import base64
import binascii
import contextlib
import importlib.util
import inspect
import json
import os
import stat
import sys
from collections.abc import Callable, Mapping, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING, Any, Literal

import quantfunc
from quantfunc.core.overrides import RUNTIME_OVERRIDE_HTTP_KEYS, UNSET, RuntimeOverrides
from quantfunc.native.errors import (
    EngineBusyError,
    InvalidArgError,
    OutOfMemoryError,
    UnsupportedError,
)
from quantfunc.pipelines.serving import ServingPipeline
from quantfunc.sampling.runner import MultiStageRunner, StageResult, StageSpec

DEFAULT_MAX_MEDIA_BYTES: int = 16 * 1024 * 1024  # 16 MiB
DEFAULT_MAX_HTTP_BODY_BYTES: int = 32 * 1024 * 1024  # 32 MiB

_OVERRIDE_KEYS: frozenset[str] = RUNTIME_OVERRIDE_HTTP_KEYS

_MEDIA_KEYS: frozenset[str] = frozenset({"image", "video", "audio", "mask"})

_ALLOWED_GENERATE_KEYS: frozenset[str] = (
    frozenset(
        {
            "prompt",
            "negative_prompt",
            "width",
            "height",
            "num_frames",
            "num_inference_steps",
            "guidance_scale",
            "seed",
            "output_type",
            "extra_kwargs",
            "ref_audio",
            "av_conditions",
            "ref_latents",
            "image_slots",
            "overrides",
            "sampler",
            "mode",
            "stages",
            "return_all_stages",
            "busy_timeout",
            "sticky_loras",
        }
    )
    | _MEDIA_KEYS
    | _OVERRIDE_KEYS
)

_ALLOWED_STAGE_KEYS: frozenset[str] = frozenset(
    {
        "name",
        "width",
        "height",
        "num_frames",
        "num_inference_steps",
        "guidance_scale",
        "denoise",
        "sigmas",
        "output_type",
        "transformer_overrides",
        "extra_kwargs",
    }
)

# Reserved control & sandboxed media keys that untrusted HTTP extra_kwargs
# (both top-level and per-stage) must NEVER be allowed to inject or shadow.
_FORBIDDEN_EXTRA_KWARGS: frozenset[str] = (
    frozenset(
        {
            "clear_conditions_on_exit",
            "overrides",
            "sampler",
            "stages",
            "return_all_stages",
            "ref_audio",
            "av_conditions",
            "busy_timeout",
            "sticky_loras",
            "prompt",
            "mask_image",
            "ref_images",
            "control_image",
            "ref_pixels",
            "ref_keep_masks",
            "condition_keep_plan",
        }
    )
    | _MEDIA_KEYS
    | _OVERRIDE_KEYS
)

_BLOCKED_URL_PREFIXES: tuple[str, ...] = (
    "http://",
    "https://",
    "file://",
    "ftp://",
    "ftps://",
    "gopher://",
    "ws://",
    "wss://",
)

_GENERATE_REQUEST_CACHE: tuple[type[Any], type[Any]] | None = None

if TYPE_CHECKING:
    HAS_FASTAPI: bool
    GenerateRequest: Any


def _has_fastapi() -> bool:
    """Dynamically check that both ``fastapi`` and ``pydantic`` are importable."""
    for pkg in ("fastapi", "pydantic"):
        if pkg in sys.modules:
            if sys.modules[pkg] is None:
                return False
            continue
        try:
            if importlib.util.find_spec(pkg) is None:
                return False
        except (ImportError, ValueError):
            return False
    return True


def _get_generate_request_cls() -> Any:
    """Build and cache the Pydantic ``GenerateRequest`` model lazily (or ``typing.Any``)."""
    global _GENERATE_REQUEST_CACHE
    if not _has_fastapi():
        return Any
    try:
        from pydantic import BaseModel
    except ImportError:
        return Any

    if _GENERATE_REQUEST_CACHE is not None and _GENERATE_REQUEST_CACHE[0] is BaseModel:
        return _GENERATE_REQUEST_CACHE[1]

    class GenerateRequest(BaseModel):  # type: ignore[valid-type,misc]
        """Pydantic request schema preserving omitted vs explicit null via ``exclude_unset=True``."""

        prompt: str | None = None
        negative_prompt: str | None = None
        width: int | None = None
        height: int | None = None
        num_frames: int | None = None
        num_inference_steps: int | None = None
        guidance_scale: float | None = None
        seed: int | None = None
        output_type: str | None = None
        extra_kwargs: dict[str, Any] | None = None
        image: Any = None
        video: Any = None
        audio: Any = None
        mask: Any = None
        ref_audio: Any = None
        av_conditions: dict[str, Any] | None = None
        ref_latents: list[Any] | None = None
        image_slots: list[int] | None = None
        overrides: dict[str, Any] | None = None
        quality_enhance: Any = None
        block_cache: Any = None
        fbcache: Any = None
        step_cache: Any = None
        stepcache: Any = None
        step_cache_diff_beta: Any = None
        sol: Any = None
        refs_speedup: Any = None
        condition_select: Any = None
        attention_backend: Any = None
        loras: Any = None
        default_steps: Any = None
        refine_steps: Any = None
        refine_step_anchor: Any = None
        sampler: Literal["res_multistep", "euler", "lcm"] | None = None
        mode: str | None = "single"
        stages: list[dict[str, Any]] | None = None
        return_all_stages: bool = False
        busy_timeout: float | None = None
        sticky_loras: bool | None = None

        if hasattr(BaseModel, "model_dump"):
            model_config = {"extra": "forbid"}
        else:  # pragma: no cover - pydantic v1 fallback

            class Config:
                extra = "forbid"

    if hasattr(GenerateRequest, "model_rebuild"):
        GenerateRequest.model_rebuild(_types_namespace={"Any": Any, "Literal": Literal})
    _GENERATE_REQUEST_CACHE = (BaseModel, GenerateRequest)
    return GenerateRequest


def _validate_extra_kwargs(extra: Any, *, field_name: str) -> dict[str, Any]:
    if not isinstance(extra, Mapping):
        raise ValueError(f"{field_name} must be a JSON object.")
    validated: dict[str, Any] = {}
    for key, value in extra.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"{field_name} keys must be non-empty strings, got {key!r}")
        if key in _FORBIDDEN_EXTRA_KWARGS:
            raise ValueError(
                f"{field_name} cannot contain reserved control/media key {key!r}; "
                "pass it through the top-level validated request field instead."
            )
        validated[key] = value
    return validated


def _decode_base64_bounded(b64_text: str, *, max_bytes: int, field_name: str) -> bytes:
    cleaned = "".join(b64_text.split())
    max_b64_len = ((max_bytes + 2) // 3) * 4 + 4
    if len(cleaned) > max_b64_len:
        raise ValueError(f"{field_name} base64 payload exceeds max_media_bytes ({max_bytes} bytes).")
    try:
        raw = base64.b64decode(cleaned, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"{field_name} contains invalid base64 data.") from exc
    if len(raw) > max_bytes:
        raise ValueError(f"{field_name} decoded payload ({len(raw)} bytes) exceeds max_media_bytes ({max_bytes}).")
    return raw


def _read_sandboxed_media_file(
    raw_path: str,
    *,
    allowed_media_roots: Sequence[str | os.PathLike[str]] | None,
    max_bytes: int,
    field_name: str,
) -> bytes:
    if "\x00" in raw_path or not raw_path.strip():
        raise ValueError(f"{field_name} path must be a non-empty string without NUL bytes.")
    lower = raw_path.strip().lower()
    if any(lower.startswith(prefix) for prefix in _BLOCKED_URL_PREFIXES) or "://" in lower:
        raise ValueError(f"{field_name} remote URL fetching is disabled (SSRF protection).")

    if not allowed_media_roots:
        raise PermissionError(
            f"{field_name} local file access is denied because allowed_media_roots is not configured."
        )

    real_path = os.path.realpath(os.path.expanduser(raw_path))
    contained = False
    for root in allowed_media_roots:
        root_real = os.path.realpath(os.path.expanduser(os.fspath(root)))
        if real_path == root_real:
            continue
        try:
            if os.path.commonpath([root_real, real_path]) == root_real:
                contained = True
                break
        except ValueError:
            continue
    if not contained:
        raise PermissionError(f"{field_name} path is outside allowed_media_roots.")

    try:
        st = os.stat(real_path)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"{field_name} file not found.") from exc
    if not stat.S_ISREG(st.st_mode):
        raise FileNotFoundError(f"{field_name} path is not a regular file.")
    if st.st_size > max_bytes:
        raise ValueError(f"{field_name} file size ({st.st_size} bytes) exceeds max_media_bytes ({max_bytes}).")

    with open(real_path, "rb") as fh:
        data = fh.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError(f"{field_name} file exceeded max_media_bytes ({max_bytes}) during read.")
    return data


def decode_media_input(
    value: Any,
    *,
    field_name: str,
    allowed_media_roots: Sequence[str | os.PathLike[str]] | None = None,
    max_media_bytes: int = DEFAULT_MAX_MEDIA_BYTES,
) -> bytes | None:
    """Decode bounded base64/data-URI or sandboxed local file media with zero URL SSRF."""
    if value is None:
        return None
    if isinstance(value, bytes):
        if len(value) > max_media_bytes:
            raise ValueError(f"{field_name} exceeds max_media_bytes ({max_media_bytes}).")
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise ValueError(f"{field_name} cannot be an empty string.")
        if stripped.lower().startswith("data:"):
            marker = ";base64,"
            idx = stripped.lower().find(marker)
            if idx < 0:
                raise ValueError(f"{field_name} data URI must use ';base64,' encoding.")
            b64_part = stripped[idx + len(marker) :]
            return _decode_base64_bounded(b64_part, max_bytes=max_media_bytes, field_name=field_name)
        return _read_sandboxed_media_file(
            stripped,
            allowed_media_roots=allowed_media_roots,
            max_bytes=max_media_bytes,
            field_name=field_name,
        )
    if isinstance(value, Mapping):
        allowed_keys = {"base64", "data_uri", "path"}
        unknown = sorted(set(value.keys()) - allowed_keys)
        if unknown:
            raise ValueError(f"{field_name} mapping has unknown key(s): {unknown}")
        present = [k for k in ("base64", "data_uri", "path") if k in value and value[k] is not None]
        if len(present) != 1:
            raise ValueError(f"{field_name} mapping must specify exactly one of 'base64', 'data_uri', or 'path'.")
        kind = present[0]
        raw_val = value[kind]
        if not isinstance(raw_val, str):
            raise ValueError(f"{field_name}[{kind!r}] must be a string.")
        if kind == "base64":
            return _decode_base64_bounded(raw_val, max_bytes=max_media_bytes, field_name=field_name)
        if kind == "data_uri":
            return decode_media_input(
                raw_val,
                field_name=field_name,
                allowed_media_roots=allowed_media_roots,
                max_media_bytes=max_media_bytes,
            )
        return _read_sandboxed_media_file(
            raw_val,
            allowed_media_roots=allowed_media_roots,
            max_bytes=max_media_bytes,
            field_name=field_name,
        )
    raise ValueError(f"Unsupported {field_name} input type: {type(value).__name__}")


def _build_stage_specs_from_payload(raw_stages: Any) -> list[StageSpec]:
    if isinstance(raw_stages, str | bytes) or not isinstance(raw_stages, Sequence) or not raw_stages:
        raise ValueError("stages must be a non-empty list of stage specification objects.")
    specs: list[StageSpec] = []
    for idx, item in enumerate(raw_stages):
        if isinstance(item, StageSpec):
            specs.append(item)
            continue
        if not isinstance(item, Mapping):
            raise ValueError(f"stages[{idx}] must be an object, got {type(item).__name__}")
        unknown = sorted(k for k in item.keys() if k not in _ALLOWED_STAGE_KEYS)
        if unknown:
            raise ValueError(f"stages[{idx}] has unknown key(s): {unknown}")
        stage_kw = dict(item)
        if "extra_kwargs" in stage_kw and stage_kw["extra_kwargs"] is not None:
            stage_kw["extra_kwargs"] = _validate_extra_kwargs(
                stage_kw["extra_kwargs"],
                field_name=f"stages[{idx}].extra_kwargs",
            )
        if "transformer_overrides" in stage_kw and stage_kw["transformer_overrides"] is not None:
            stage_kw["transformer_overrides"] = RuntimeOverrides.from_any(stage_kw["transformer_overrides"])
        specs.append(StageSpec(**stage_kw))
    return specs


def _serialize_output(output: Any) -> Any:
    if output is None or isinstance(output, bool | int | float | str):
        return output
    if isinstance(output, bytes):
        return {"bytes_len": len(output)}
    if isinstance(output, StageResult):
        return {
            "name": output.name,
            "stage_index": output.stage_index,
            "output": _serialize_output(output.output),
        }
    if isinstance(output, Mapping):
        return {str(k): _serialize_output(v) for k, v in output.items()}
    if isinstance(output, list | tuple):
        return [_serialize_output(v) for v in output]
    if hasattr(output, "shape") and hasattr(output, "dtype"):
        return {"shape": [int(d) for d in output.shape], "dtype": str(output.dtype)}
    if hasattr(output, "size") and hasattr(output, "mode") and callable(getattr(output, "save", None)):
        return {"image_size": list(output.size), "mode": str(output.mode)}
    if hasattr(output, "__dict__"):
        return {
            str(k): _serialize_output(v)
            for k, v in output.__dict__.items()
            if not str(k).startswith("_")
        }
    return str(output)


def map_exception_to_http(exc: BaseException) -> tuple[int, dict[str, Any], dict[str, str]]:
    """Deterministic SDK exception -> (HTTP status, JSON body, extra headers) mapping."""
    if isinstance(exc, PermissionError):
        return 403, {"error": "forbidden", "detail": str(exc)}, {}
    if isinstance(exc, FileNotFoundError):
        return 404, {"error": "not_found", "detail": str(exc)}, {}
    if isinstance(exc, EngineBusyError):
        return 429, {"error": "engine_busy", "detail": str(exc)}, {"Retry-After": "1"}
    if isinstance(exc, OutOfMemoryError):
        return 503, {"error": "out_of_memory", "detail": str(exc)}, {}
    if isinstance(exc, UnsupportedError):
        return 400, {"error": "unsupported", "detail": str(exc)}, {}
    if isinstance(exc, ValueError | InvalidArgError | TypeError):
        return 400, {"error": "invalid_request", "detail": str(exc)}, {}
    if isinstance(exc, RuntimeError):
        return 503, {"error": "service_unavailable", "detail": str(exc)}, {}
    return 500, {"error": "internal_error", "detail": type(exc).__name__}, {}


class ServingHTTPController:
    """Shared HTTP request dispatcher used by both FastAPI and stdlib HTTP backends."""

    def __init__(
        self,
        server: ServingPipeline,
        *,
        stage_builders: Mapping[str, Callable[[Mapping[str, Any]], MultiStageRunner | Sequence[StageSpec]]] | None = None,
        allowed_media_roots: Sequence[str | os.PathLike[str]] | None = None,
        max_media_bytes: int = DEFAULT_MAX_MEDIA_BYTES,
    ) -> None:
        self.server = server
        self.stage_builders: dict[str, Callable[[Mapping[str, Any]], MultiStageRunner | Sequence[StageSpec]]] = (
            dict(stage_builders) if stage_builders is not None else {}
        )
        self.allowed_media_roots = tuple(allowed_media_roots) if allowed_media_roots is not None else None
        self.max_media_bytes = int(max_media_bytes)

    def close(self) -> None:
        """Idempotently close the backing ``ServingPipeline``."""
        self.server.close()

    def __enter__(self) -> ServingHTTPController:
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()

    def health(self) -> tuple[int, dict[str, Any], dict[str, str]]:
        st = self.server.status()
        code = 200 if st["ready"] else 503
        return (
            code,
            {
                "status": "ok" if st["ready"] else "closed",
                "ready": st["ready"],
                "closed": st["closed"],
                "version": quantfunc.__version__,
            },
            {},
        )

    def status(self) -> tuple[int, dict[str, Any], dict[str, str]]:
        return 200, self.server.status(), {}

    def _prepare_generate_args(self, payload: Mapping[str, Any]) -> tuple[Any, dict[str, Any]]:
        if not isinstance(payload, Mapping):
            raise ValueError("Request body must be a JSON object.")
        unknown = sorted(k for k in payload.keys() if k not in _ALLOWED_GENERATE_KEYS)
        if unknown:
            raise ValueError(f"Unknown request field(s): {unknown}")

        # Merge nested overrides with optional flat override fields (fail-closed on conflict)
        merged_overrides: dict[str, Any] = {}
        if "overrides" in payload and payload["overrides"] is not None:
            raw_ov = payload["overrides"]
            if not isinstance(raw_ov, Mapping):
                raise ValueError("overrides must be a JSON object or null.")
            merged_overrides.update(raw_ov)

        for key in _OVERRIDE_KEYS:
            if key in payload:
                val = payload[key]
                if key in merged_overrides and (
                    isinstance(merged_overrides[key], bool) != isinstance(val, bool)
                    or merged_overrides[key] != val
                ):
                    raise ValueError(f"Conflicting values for {key!r} in top-level request and overrides.")
                merged_overrides[key] = val

        parsed_overrides = RuntimeOverrides.from_dict(merged_overrides) if merged_overrides else RuntimeOverrides()

        # Decode bounded/sandboxed multimodal inputs (zero URL SSRF)
        pipe_kwargs: dict[str, Any] = {}
        if "extra_kwargs" in payload and payload["extra_kwargs"] is not None:
            pipe_kwargs.update(_validate_extra_kwargs(payload["extra_kwargs"], field_name="extra_kwargs"))

        for key in (
            "negative_prompt",
            "width",
            "height",
            "num_frames",
            "num_inference_steps",
            "guidance_scale",
            "seed",
            "output_type",
            "ref_latents",
            "image_slots",
        ):
            if key in payload and payload[key] is not None:
                pipe_kwargs[key] = payload[key]

        for media_key in _MEDIA_KEYS:
            if media_key in payload and payload[media_key] is not None:
                pipe_kwargs[media_key] = decode_media_input(
                    payload[media_key],
                    field_name=media_key,
                    allowed_media_roots=self.allowed_media_roots,
                    max_media_bytes=self.max_media_bytes,
                )

        # Resolve single-stage vs multi-stage mode
        stages_arg: MultiStageRunner | Sequence[StageSpec] | None = None
        mode = payload.get("mode", "single")
        if "stages" in payload and payload["stages"] is not None:
            if mode not in ("single", None):
                raise ValueError("Specify either 'mode' or explicit 'stages', not both.")
            stages_arg = _build_stage_specs_from_payload(payload["stages"])
        elif mode is not None and mode != "single":
            if not isinstance(mode, str) or mode not in self.stage_builders:
                raise ValueError(
                    f"Unsupported mode {mode!r}; expected 'single' or one of {sorted(self.stage_builders.keys())}"
                )
            stages_arg = self.stage_builders[mode](payload)

        prompt_arg = payload["prompt"] if "prompt" in payload else UNSET
        sampler_arg = payload.get("sampler")
        if (
            sampler_arg is not None
            and "sampler" in merged_overrides
            and merged_overrides["sampler"] != sampler_arg
        ):
            raise ValueError(
                "Conflicting values for 'sampler' in top-level request and overrides."
            )
        ref_audio_arg = payload["ref_audio"] if "ref_audio" in payload else UNSET
        av_cond_arg = payload["av_conditions"] if "av_conditions" in payload else UNSET
        busy_timeout_arg = payload["busy_timeout"] if "busy_timeout" in payload else UNSET
        sticky_loras_arg = payload.get("sticky_loras")
        return_all_stages = bool(payload.get("return_all_stages", False))

        # Unpack pipe_kwargs BEFORE explicit control kwargs so reserved ServingPipeline
        # controls (including clear_conditions_on_exit=True) can never be shadowed.
        gen_kwargs: dict[str, Any] = {
            **pipe_kwargs,
            "overrides": parsed_overrides,
            "sampler": sampler_arg,
            "stages": stages_arg,
            "return_all_stages": return_all_stages,
            "ref_audio": ref_audio_arg,
            "av_conditions": av_cond_arg,
            "busy_timeout": busy_timeout_arg,
            "sticky_loras": sticky_loras_arg,
            "clear_conditions_on_exit": True,
        }
        return prompt_arg, gen_kwargs

    def generate(self, payload: Mapping[str, Any]) -> tuple[int, dict[str, Any], dict[str, str]]:
        try:
            prompt_arg, gen_kwargs = self._prepare_generate_args(payload)
            result = self.server.generate(prompt_arg, **gen_kwargs)
            return 200, {"ok": True, "result": _serialize_output(result)}, {}
        except BaseException as exc:
            if isinstance(exc, KeyboardInterrupt | SystemExit):
                raise
            return map_exception_to_http(exc)

    async def agenerate(self, payload: Mapping[str, Any]) -> tuple[int, dict[str, Any], dict[str, str]]:
        try:
            prompt_arg, gen_kwargs = self._prepare_generate_args(payload)
            result = await self.server.agenerate(prompt_arg, **gen_kwargs)
            return 200, {"ok": True, "result": _serialize_output(result)}, {}
        except BaseException as exc:
            if isinstance(exc, KeyboardInterrupt | SystemExit):
                raise
            return map_exception_to_http(exc)


def build_app(
    server: ServingPipeline,
    *,
    stage_builders: Mapping[str, Callable[[Mapping[str, Any]], MultiStageRunner | Sequence[StageSpec]]] | None = None,
    allowed_media_roots: Sequence[str | os.PathLike[str]] | None = None,
    max_media_bytes: int = DEFAULT_MAX_MEDIA_BYTES,
    close_on_shutdown: bool = False,
) -> Any:
    """Build an async FastAPI ASGI app backed by ``ServingPipeline`` (requires optional ``fastapi``)."""
    if not isinstance(close_on_shutdown, bool):
        raise ValueError(f"close_on_shutdown must be a bool, got {close_on_shutdown!r}")
    if not _has_fastapi():
        raise ImportError(
            "FastAPI is not installed. Install optional serving dependencies with "
            "`pip install fastapi uvicorn` or use `build_stdlib_server()`."
        )
    try:
        from fastapi import FastAPI
        from fastapi.responses import JSONResponse
    except ImportError as exc:
        raise ImportError(
            "FastAPI is not installed. Install optional serving dependencies with "
            "`pip install fastapi uvicorn` or use `build_stdlib_server()`."
        ) from exc

    req_model = _get_generate_request_cls()
    if req_model is Any:
        raise ImportError(
            "Pydantic is not installed. Install optional serving dependencies with "
            "`pip install fastapi uvicorn` or use `build_stdlib_server()`."
        )

    controller = ServingHTTPController(
        server,
        stage_builders=stage_builders,
        allowed_media_roots=allowed_media_roots,
        max_media_bytes=max_media_bytes,
    )

    fastapi_kwargs: dict[str, Any] = {
        "title": "QuantFunc Online Serving API",
        "version": quantfunc.__version__,
    }
    use_shutdown_event = False
    if close_on_shutdown:
        try:
            supports_lifespan = "lifespan" in inspect.signature(FastAPI.__init__).parameters
        except (TypeError, ValueError):
            supports_lifespan = False
        if supports_lifespan:
            @contextlib.asynccontextmanager
            async def _lifespan(_app: Any) -> Any:
                try:
                    yield
                finally:
                    controller.close()

            fastapi_kwargs["lifespan"] = _lifespan
        else:
            use_shutdown_event = True

    app = FastAPI(**fastapi_kwargs)
    if use_shutdown_event:
        app.add_event_handler("shutdown", controller.close)

    @app.get("/health")
    async def health_endpoint() -> Any:
        code, body, headers = controller.health()
        return JSONResponse(status_code=code, content=body, headers=headers)

    @app.get("/v1/status")
    async def status_endpoint() -> Any:
        code, body, headers = controller.status()
        return JSONResponse(status_code=code, content=body, headers=headers)

    async def generate_endpoint(req: Any) -> Any:
        # Preserve omitted vs explicit null (e.g. sol: null) via exclude_unset=True.
        if hasattr(req, "model_dump"):
            payload = req.model_dump(exclude_unset=True)
        else:  # pragma: no cover - pydantic v1 fallback
            payload = req.dict(exclude_unset=True)
        code, body, headers = await controller.agenerate(payload)
        return JSONResponse(status_code=code, content=body, headers=headers)

    generate_endpoint.__annotations__ = {"req": req_model, "return": Any}
    app.post("/v1/generate")(generate_endpoint)

    return app


def make_stdlib_handler(
    controller: ServingHTTPController,
    *,
    max_body_bytes: int = DEFAULT_MAX_HTTP_BODY_BYTES,
) -> type[BaseHTTPRequestHandler]:
    """Create a pure-stdlib ``BaseHTTPRequestHandler`` subclass backed by ``controller``."""

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            _ = (format, args)

        def _send_json(self, code: int, body: dict[str, Any], headers: dict[str, str] | None = None) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            if headers:
                for hk, hv in headers.items():
                    self.send_header(hk, hv)
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path == "/health":
                code, body, headers = controller.health()
                self._send_json(code, body, headers)
                return
            if path == "/v1/status":
                code, body, headers = controller.status()
                self._send_json(code, body, headers)
                return
            self._send_json(404, {"error": "not_found", "detail": f"Unknown path: {path}"})

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path != "/v1/generate":
                self._send_json(404, {"error": "not_found", "detail": f"Unknown path: {path}"})
                return
            try:
                content_length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"error": "invalid_request", "detail": "Invalid Content-Length header."})
                return
            if content_length < 0 or content_length > max_body_bytes:
                self._send_json(
                    413,
                    {"error": "payload_too_large", "detail": f"Body exceeds {max_body_bytes} bytes."},
                )
                return
            raw_body = self.rfile.read(content_length) if content_length > 0 else b"{}"
            try:
                parsed = json.loads(raw_body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": "invalid_json", "detail": str(exc)})
                return
            code, body, headers = controller.generate(parsed)
            self._send_json(code, body, headers)

    return _Handler


def build_stdlib_server(
    server: ServingPipeline,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    stage_builders: Mapping[str, Callable[[Mapping[str, Any]], MultiStageRunner | Sequence[StageSpec]]] | None = None,
    allowed_media_roots: Sequence[str | os.PathLike[str]] | None = None,
    max_media_bytes: int = DEFAULT_MAX_MEDIA_BYTES,
    close_on_shutdown: bool = False,
) -> ThreadingHTTPServer:
    """Create a multi-threaded stdlib HTTP server backed by ``ServingPipeline``."""
    if not isinstance(close_on_shutdown, bool):
        raise ValueError(f"close_on_shutdown must be a bool, got {close_on_shutdown!r}")
    controller = ServingHTTPController(
        server,
        stage_builders=stage_builders,
        allowed_media_roots=allowed_media_roots,
        max_media_bytes=max_media_bytes,
    )
    handler_cls = make_stdlib_handler(controller)
    if not close_on_shutdown:
        return ThreadingHTTPServer((host, int(port)), handler_cls)

    class _ClosingThreadingHTTPServer(ThreadingHTTPServer):
        def server_close(self) -> None:
            try:
                super().server_close()
            finally:
                controller.close()

    return _ClosingThreadingHTTPServer((host, int(port)), handler_cls)


__all__ = [
    "DEFAULT_MAX_HTTP_BODY_BYTES",
    "DEFAULT_MAX_MEDIA_BYTES",
    "GenerateRequest",
    "HAS_FASTAPI",
    "ServingHTTPController",
    "build_app",
    "build_stdlib_server",
    "decode_media_input",
    "make_stdlib_handler",
    "map_exception_to_http",
]


def __getattr__(name: str) -> Any:
    if name == "HAS_FASTAPI":
        return _has_fastapi()
    if name == "GenerateRequest":
        return _get_generate_request_cls()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))
