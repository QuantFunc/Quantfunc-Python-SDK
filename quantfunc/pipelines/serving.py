"""Model-agnostic thread-safe serving pipeline wrapper for online per-request switching.

L4a facade composing L3a (``request_scope``, ``attach_session_hooks``) and L3b
(``MultiStageRunner``, ``StageSpec``) with zero model-specific assumptions.
"""

from __future__ import annotations

import asyncio
import os
import threading
from collections.abc import Mapping, Sequence
from typing import Any

from quantfunc.accelerate.hooks import (
    _get_hook_state,
    attach_session_hooks,
    detach_session_hooks,
    discover_transformers,
)
from quantfunc.accelerate.serving import (
    _acquire_lock,
    _merge_refs_speedup_override,
    _merge_sampler_override,
    _resolve_active_scheduler,
    _validate_av_conditions,
    _validate_busy_timeout,
    _validate_refs_speedup,
    _validate_sampler,
    get_pipeline_lock,
    request_scope,
    snapshot_cache,
    snapshot_loras,
)
from quantfunc.core import memory as _memory
from quantfunc.core.lora import LoRAEntry, normalize_lora_entries
from quantfunc.core.overrides import RUNTIME_OVERRIDE_HTTP_KEYS, UNSET, RuntimeOverrides
from quantfunc.enhance import FaceRefineConfig, RegionRefineConfig, RegionTrackBundle
from quantfunc.native.errors import EngineBusyError, UnsupportedError
from quantfunc.sampling.runner import MultiStageRunner, StageSpec


def _validate_lora_registry(
    lora_registry: Mapping[str, str | os.PathLike[str]] | None,
) -> dict[str, str] | None:
    if lora_registry is None:
        return None
    if not isinstance(lora_registry, Mapping):
        raise ValueError(f"lora_registry must be a mapping or None, got {type(lora_registry).__name__}")
    out: dict[str, str] = {}
    for alias, raw_target in lora_registry.items():
        if not isinstance(alias, str) or not alias.strip() or "\x00" in alias:
            raise ValueError(f"lora_registry alias must be a non-empty string without NUL, got {alias!r}")
        if not isinstance(raw_target, str | os.PathLike):
            raise ValueError(
                f"lora_registry[{alias!r}] must be a path string or PathLike, got {type(raw_target).__name__}"
            )
        target = os.fspath(raw_target)
        if not target.strip() or "\x00" in target:
            raise ValueError(f"lora_registry[{alias!r}] target path must be non-empty without NUL")
        out[alias] = target
    return out


def _validate_allowed_lora_roots(
    allowed_lora_roots: Sequence[str | os.PathLike[str]] | None,
) -> tuple[str, ...] | None:
    if allowed_lora_roots is None:
        return None
    if isinstance(allowed_lora_roots, str | bytes) or not isinstance(allowed_lora_roots, Sequence):
        raise ValueError("allowed_lora_roots must be a sequence of directory paths, not a bare string.")
    roots: list[str] = []
    for item in allowed_lora_roots:
        if not isinstance(item, str | os.PathLike):
            raise ValueError(
                f"allowed_lora_roots entries must be path strings or PathLike, got {type(item).__name__}"
            )
        root_str = os.fspath(item)
        if not root_str.strip() or "\x00" in root_str:
            raise ValueError("allowed_lora_roots entries must be non-empty paths without NUL")
        roots.append(root_str)
    return tuple(roots)


def _format_safe_lora_entry(
    entry: Any,
    lora_registry: Mapping[str, str] | None,
    realpath_to_alias: Mapping[str, str],
) -> dict[str, Any]:
    scope = "auto"
    if isinstance(entry, LoRAEntry):
        raw_path, scale, scope = entry.path, float(entry.scale), entry.scope
    elif isinstance(entry, tuple | list) and len(entry) == 2:
        raw_path, scale = str(entry[0]), float(entry[1])
    elif isinstance(entry, tuple | list) and len(entry) == 3:
        raw_path, scale, scope = str(entry[0]), float(entry[1]), str(entry[2])
    elif isinstance(entry, Mapping):
        raw_path = str(entry.get("name") or entry.get("path") or "")
        scale = float(entry.get("scale", 1.0))
        if "scope" in entry:
            scope = str(entry["scope"])
    else:
        raw_path, scale = str(entry), 1.0

    if lora_registry is not None and raw_path in lora_registry:
        safe_name = raw_path
    else:
        resolved = os.path.realpath(os.path.expanduser(raw_path)) if raw_path else ""
        if resolved and resolved in realpath_to_alias:
            safe_name = realpath_to_alias[resolved]
        else:
            safe_name = os.path.basename(raw_path)
    out: dict[str, Any] = {"name": safe_name, "scale": scale}
    if scope != "auto":
        out["scope"] = scope
    return out


class ServingPipeline:
    """Thread-safe, model-agnostic serving wrapper for a single warm diffusion pipeline.

    Supports online per-request switching of prompts, multimodal conditioning,
    runtime acceleration dials (Sol, block/step cache, quality enhance, attention
    backend, LoRA stacks), and single-stage vs multi-stage execution without
    reloading base model weights.

    Deployment model: run one worker process per GPU with a single warm
    ``ServingPipeline`` instance (handling concurrent threads or ``asyncio``
    tasks via the built-in reentrant execution lock). Scale across multiple GPUs
    horizontally with one worker process per ``CUDA_VISIBLE_DEVICES`` device.
    """

    def __init__(
        self,
        pipe: Any,
        *,
        lora_registry: Mapping[str, str | os.PathLike[str]] | None = None,
        allowed_lora_roots: Sequence[str | os.PathLike[str]] | None = None,
        strict_lora_registry: bool | None = None,
        default_loras: Sequence[Any] | None = None,
        sticky_loras: bool = True,
        refs_speedup: bool | None = None,
        busy_timeout: float | None = None,
        attach_hooks: bool = True,
        primary_scheduler: Any | None = None,
        lock: Any | None = None,
    ) -> None:
        transformers = discover_transformers(pipe)
        if not transformers:
            raise ValueError("ServingPipeline requires a pipeline with at least one QuantFunc transformer.")

        self._busy_timeout: float | None = _validate_busy_timeout(busy_timeout)
        if strict_lora_registry is not None and not isinstance(strict_lora_registry, bool):
            raise ValueError(f"strict_lora_registry must be bool or None, got {strict_lora_registry!r}")
        if refs_speedup is not None and not isinstance(refs_speedup, bool):
            raise ValueError(f"refs_speedup must be bool or None, got {refs_speedup!r}")

        self._lora_registry: dict[str, str] | None = _validate_lora_registry(lora_registry)
        self._allowed_lora_roots: tuple[str, ...] | None = _validate_allowed_lora_roots(allowed_lora_roots)

        # Default to strict_lora_registry=True whenever lora_registry is configured
        # without an explicit allowed_lora_roots sandbox (prevents arbitrary host file reads).
        self._explicit_policy_provided: bool = (
            self._lora_registry is not None
            or self._allowed_lora_roots is not None
            or strict_lora_registry is not None
        )
        if strict_lora_registry is None:
            self._strict_lora_registry: bool | None = (
                True
                if (self._lora_registry is not None and self._allowed_lora_roots is None)
                else (False if self._explicit_policy_provided else None)
            )
        else:
            self._strict_lora_registry = bool(strict_lora_registry)

        self._realpath_to_alias: dict[str, str] = {}
        if self._lora_registry is not None:
            for alias, target in self._lora_registry.items():
                self._realpath_to_alias[os.path.realpath(os.path.expanduser(target))] = alias

        self._default_loras: tuple[LoRAEntry, ...] = (
            () if default_loras is None else tuple(normalize_lora_entries(default_loras))
        )

        # Push LoRA security policy down to every transformer so StageSpec overrides
        # inherit the exact same containment and registry rules automatically.
        has_security_policy = (
            self._lora_registry is not None
            or self._allowed_lora_roots is not None
            or self._strict_lora_registry is True
        )
        if self._explicit_policy_provided:
            for transformer in transformers:
                cfg_fn = getattr(transformer, "configure_lora_policy", None)
                if callable(cfg_fn):
                    cfg_fn(
                        lora_registry=self._lora_registry,
                        allowed_lora_roots=self._allowed_lora_roots,
                        strict_registry=bool(self._strict_lora_registry),
                    )
                elif has_security_policy:
                    raise UnsupportedError(
                        f"Transformer {type(transformer).__name__} does not implement configure_lora_policy() "
                        "to enforce ServingPipeline LoRA security policy."
                    )

        if refs_speedup is not None:
            applied_rs: list[tuple[Any, bool]] = []
            try:
                for transformer in transformers:
                    prev_rs = bool(getattr(transformer, "refs_speedup", False))
                    if callable(getattr(transformer, "set_refs_speedup", None)):
                        transformer.set_refs_speedup(refs_speedup)
                    else:
                        transformer.refs_speedup = refs_speedup
                    applied_rs.append((transformer, prev_rs))
            except BaseException:
                for prev_xfm, old_val in reversed(applied_rs):
                    if callable(getattr(prev_xfm, "set_refs_speedup", None)):
                        prev_xfm.set_refs_speedup(old_val)
                    else:
                        prev_xfm.refs_speedup = old_val
                raise

        self._pipe = pipe
        self._lock = lock if lock is not None else get_pipeline_lock(pipe)
        self._sticky_loras: bool = bool(sticky_loras)
        self._closed: bool = False
        self._attached_hooks: bool = False

        if attach_hooks:
            had_hooks = _get_hook_state(pipe) is not None
            if not had_hooks or primary_scheduler is not None:
                attach_session_hooks(pipe, primary_scheduler=primary_scheduler)
                self._attached_hooks = True

        self._stats_lock = threading.Lock()
        self._in_flight: int = 0
        self._total_requests: int = 0
        self._failed_requests: int = 0
        self._cached_vram_bytes: dict[int, int] = {}
        self._refresh_cached_vram_locked()

    @property
    def pipe(self) -> Any:
        return self._pipe

    @property
    def lock(self) -> Any:
        return self._lock

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def default_loras(self) -> tuple[LoRAEntry, ...]:
        return self._default_loras

    @property
    def sticky_loras(self) -> bool:
        return self._sticky_loras

    @property
    def busy_timeout(self) -> float | None:
        return self._busy_timeout

    def _refresh_cached_vram_locked(self) -> None:
        snapshot: dict[int, int] = {}
        for transformer in discover_transformers(self._pipe):
            fn = getattr(transformer, "resident_vram_bytes", None)
            if callable(fn):
                try:
                    snapshot[id(transformer)] = int(fn())
                except Exception:
                    snapshot[id(transformer)] = self._cached_vram_bytes.get(id(transformer), 0)
            else:
                snapshot[id(transformer)] = 0
        with self._stats_lock:
            self._cached_vram_bytes.update(snapshot)

    def generate(
        self,
        prompt: Any = UNSET,
        *,
        overrides: RuntimeOverrides | Mapping[str, Any] | None = None,
        sampler: str | None = None,
        refs_speedup: bool | Any = UNSET,
        stages: MultiStageRunner | Sequence[StageSpec] | None = None,
        return_all_stages: bool = False,
        ref_audio: Any = UNSET,
        av_conditions: Mapping[str, Any] | None | Any = UNSET,
        busy_timeout: float | None | Any = UNSET,
        sticky_loras: bool | None = None,
        clear_conditions_on_exit: bool = True,
        face_refine: FaceRefineConfig | RegionRefineConfig | None = None,
        region_track: RegionTrackBundle | Mapping[str, Any] | None = None,
        ref_images: Any = None,
        **pipe_kwargs: Any,
    ) -> Any:
        """Execute one serialized single-stage or multi-stage request on the warm pipeline."""
        # 1. Fast pure-CPU validation strictly before acquiring execution lock
        if self._closed:
            raise RuntimeError("ServingPipeline is closed")

        active_refine = False
        active_refine_cfg: RegionRefineConfig | None = None
        if face_refine is not None:
            from quantfunc.pipelines._common import validate_face_refine_args  # noqa: PLC0415

            _, active_refine_cfg = validate_face_refine_args(
                face_refine,
                region_track,
                output_type=pipe_kwargs.get("output_type"),
                label="ServingPipeline",
            )
            active_refine = active_refine_cfg is not None

        eff_timeout = (
            self._busy_timeout if busy_timeout is UNSET else _validate_busy_timeout(busy_timeout)
        )
        eff_sticky = self._sticky_loras if sticky_loras is None else bool(sticky_loras)

        runner: MultiStageRunner | None
        if stages is None:
            runner = None
        elif isinstance(stages, MultiStageRunner):
            runner = stages
        elif isinstance(stages, Sequence) and not isinstance(stages, str | bytes):
            runner = MultiStageRunner(stages)
        else:
            raise TypeError(
                f"stages must be a MultiStageRunner, Sequence[StageSpec], or None, got {type(stages).__name__}"
            )

        parsed_overrides = RuntimeOverrides.from_any(overrides)
        eff_sampler = _validate_sampler(sampler)
        parsed_overrides = _merge_sampler_override(parsed_overrides, eff_sampler)
        eff_refs_speedup = _validate_refs_speedup(refs_speedup)
        parsed_overrides = _merge_refs_speedup_override(parsed_overrides, eff_refs_speedup)
        _validate_av_conditions(av_conditions)

        call_kwargs: dict[str, Any] = dict(pipe_kwargs)
        if prompt is not UNSET:
            if "prompt" in call_kwargs:
                raise TypeError("ServingPipeline.generate() got multiple values for argument 'prompt'")
            call_kwargs["prompt"] = prompt

        # 2. Acquire reentrant lock and re-check _closed BEFORE entering request_scope
        if not _acquire_lock(self._lock, eff_timeout):
            raise EngineBusyError(
                f"ServingPipeline is busy; failed to acquire execution lock within busy_timeout={eff_timeout!r}s."
            )
        try:
            if self._closed:
                raise RuntimeError("ServingPipeline is closed")

            with self._stats_lock:
                self._in_flight += 1
                self._total_requests += 1

            try:
                with request_scope(
                    self._pipe,
                    parsed_overrides,
                    lock=self._lock,
                    busy_timeout=eff_timeout,
                    sticky_loras=eff_sticky,
                    default_loras=self._default_loras,
                    lora_registry=self._lora_registry,
                    allowed_lora_roots=self._allowed_lora_roots,
                    strict_lora_registry=self._strict_lora_registry,
                    ref_audio=ref_audio,
                    av_conditions=av_conditions,
                    clear_conditions_on_exit=bool(clear_conditions_on_exit),
                ):
                    active_refine_handled_in_pipe = False
                    if runner is None:
                        pipe_kw = dict(call_kwargs)
                        if ref_images is not None or active_refine:
                            from quantfunc.pipelines._common import _callable_accepts_named_kwarg  # noqa: PLC0415

                            accepts_ref_images = _callable_accepts_named_kwarg(self._pipe, "ref_images")
                            if ref_images is not None and accepts_ref_images:
                                pipe_kw["ref_images"] = ref_images
                            if (
                                active_refine
                                and _callable_accepts_named_kwarg(self._pipe, "face_refine")
                                and (ref_images is None or accepts_ref_images)
                            ):
                                pipe_kw["face_refine"] = face_refine
                                if _callable_accepts_named_kwarg(self._pipe, "region_track"):
                                    pipe_kw["region_track"] = region_track
                                active_refine_handled_in_pipe = True
                        result = self._pipe(**pipe_kw)
                    else:
                        result = runner.run(
                            self._pipe,
                            return_all_stages=bool(return_all_stages),
                            **call_kwargs,
                        )
                    if active_refine and not active_refine_handled_in_pipe:
                        from quantfunc.pipelines._common import (  # noqa: PLC0415
                            _REFINE_CONTEXT_KEYS,
                            apply_optional_face_refine,
                        )

                        refine_ctx_kw = {
                            k: call_kwargs[k] for k in _REFINE_CONTEXT_KEYS if k in call_kwargs and k != "ref_images"
                        }
                        if av_conditions is not UNSET and av_conditions is not None:
                            refine_ctx_kw.setdefault("av_conditions", av_conditions)
                        if active_refine_cfg is not None:
                            if float(active_refine_cfg.cfg) > 1.0:
                                refine_ctx_kw.setdefault("do_cfg", True)
                            if active_refine_cfg.steps <= 0 or active_refine_cfg.denoise <= 0.0:
                                refine_ctx_kw.setdefault("_skip_prompt_encode", True)

                        def _apply_on_out(out_obj: Any) -> Any:
                            apply_fn = getattr(self._pipe, "apply_face_refine", None)
                            if callable(apply_fn):
                                return apply_fn(
                                    out_obj,
                                    face_refine=face_refine,
                                    region_track=region_track,
                                    ref_images=ref_images,
                                    lib=getattr(self._pipe, "_enhance_lib", None),
                                    **refine_ctx_kw,
                                )
                            build_fn = getattr(self._pipe, "_build_refine_backend", None)
                            return apply_optional_face_refine(
                                out_obj,
                                face_refine=face_refine,
                                region_track=region_track,
                                ref_images=ref_images,
                                backend_factory=(lambda: build_fn(**refine_ctx_kw)) if callable(build_fn) else None,
                                lib=getattr(self._pipe, "_enhance_lib", None),
                                label="ServingPipeline",
                            )

                        if return_all_stages and isinstance(result, list) and result and hasattr(result[-1], "output"):
                            result[-1].output = _apply_on_out(result[-1].output)
                        else:
                            result = _apply_on_out(result)
                    self._refresh_cached_vram_locked()
                    return result
            except BaseException:
                with self._stats_lock:
                    self._failed_requests += 1
                raise
            finally:
                with self._stats_lock:
                    self._in_flight = max(0, self._in_flight - 1)
        finally:
            self._lock.release()

    async def agenerate(
        self,
        prompt: Any = UNSET,
        *,
        overrides: RuntimeOverrides | Mapping[str, Any] | None = None,
        sampler: str | None = None,
        refs_speedup: bool | Any = UNSET,
        stages: MultiStageRunner | Sequence[StageSpec] | None = None,
        return_all_stages: bool = False,
        ref_audio: Any = UNSET,
        av_conditions: Mapping[str, Any] | None | Any = UNSET,
        busy_timeout: float | None | Any = UNSET,
        sticky_loras: bool | None = None,
        clear_conditions_on_exit: bool = True,
        face_refine: FaceRefineConfig | RegionRefineConfig | None = None,
        region_track: RegionTrackBundle | Mapping[str, Any] | None = None,
        ref_images: Any = None,
        **pipe_kwargs: Any,
    ) -> Any:
        """Async counterpart to ``generate()``, offloaded to a worker thread."""
        return await asyncio.to_thread(
            self.generate,
            prompt,
            overrides=overrides,
            sampler=sampler,
            refs_speedup=refs_speedup,
            stages=stages,
            return_all_stages=return_all_stages,
            ref_audio=ref_audio,
            av_conditions=av_conditions,
            busy_timeout=busy_timeout,
            sticky_loras=sticky_loras,
            clear_conditions_on_exit=clear_conditions_on_exit,
            face_refine=face_refine,
            region_track=region_track,
            ref_images=ref_images,
            **pipe_kwargs,
        )

    def status(self) -> dict[str, Any]:
        """Return a non-blocking, JSON-safe serving snapshot without leaking host paths."""
        lock_acquired = bool(self._lock.acquire(blocking=False))
        try:
            with self._stats_lock:
                in_flight = self._in_flight
                total_requests = self._total_requests
                failed_requests = self._failed_requests
            closed = self._closed
            busy = (not lock_acquired) or (in_flight > 0)

            if lock_acquired and not closed and in_flight == 0:
                self._refresh_cached_vram_locked()

            with self._stats_lock:
                cached_vram = dict(self._cached_vram_bytes)

            transformer_infos: list[dict[str, Any]] = []
            for transformer in discover_transformers(self._pipe):
                step_c, block_c = snapshot_cache(transformer)
                sol_cfg = getattr(transformer, "sol_config", None)
                if sol_cfg is None:
                    sol_cfg = getattr(transformer, "_sol_config", None)
                raw_loras = snapshot_loras(transformer)
                safe_loras = [
                    _format_safe_lora_entry(entry, self._lora_registry, self._realpath_to_alias)
                    for entry in raw_loras
                ]
                transformer_infos.append(
                    {
                        "type": type(transformer).__name__,
                        "model_arch": str(getattr(transformer, "model_arch", "") or ""),
                        "resident_vram_bytes": 0 if closed else int(cached_vram.get(id(transformer), 0)),
                        "quality_enhance": bool(getattr(transformer, "quality_enhance", False)),
                        "block_cache": float(block_c) if block_c is not None else 0.0,
                        "step_cache": float(step_c) if step_c is not None else 0.0,
                        "attention_backend": str(getattr(transformer, "attention_backend", "auto") or "auto"),
                        "sol_enabled": bool(sol_cfg is not None and getattr(sol_cfg, "enabled", False)),
                        "refs_speedup": bool(getattr(transformer, "refs_speedup", False)),
                        "refine_steps": getattr(transformer, "refine_steps", getattr(transformer, "_refine_steps", None)),
                        "refine_step_anchor": getattr(
                            transformer,
                            "refine_step_anchor",
                            getattr(transformer, "_refine_step_anchor", None),
                        ),
                        "active_loras": safe_loras,
                    }
                )

            sched = _resolve_active_scheduler(self._pipe)
            sampler_mode = getattr(sched, "sampler_mode", None) if sched is not None else None
            if not isinstance(sampler_mode, str):
                sampler_mode = None

            return {
                "ready": bool(not closed),
                "closed": bool(closed),
                "busy": bool(busy),
                "in_flight": int(in_flight),
                "total_requests": int(total_requests),
                "failed_requests": int(failed_requests),
                "sticky_loras": bool(self._sticky_loras),
                "busy_timeout": self._busy_timeout,
                "sampler_mode": sampler_mode,
                "supported_override_keys": sorted(RUNTIME_OVERRIDE_HTTP_KEYS | {"sampler"}),
                "lora_aliases": sorted(self._lora_registry.keys()) if self._lora_registry is not None else [],
                "transformers": transformer_infos,
            }
        finally:
            if lock_acquired:
                self._lock.release()

    def unload_vram(
        self,
        bytes_requested: int | None = None,
        *,
        mode: str = "offload_to_ram",
        device_id: int | None = None,
    ) -> int:
        """Offload or release GPU VRAM for the wrapped pipeline under ``self._lock``."""
        eff_mode = _memory.validate_unload_mode(mode)
        eff_bytes = _memory.validate_unload_bytes(bytes_requested)
        eff_dev = _memory._validate_device_id(device_id)
        with self._lock:
            if self._closed:
                return 0
            has_pending_audio = False
            if eff_mode == "release_all" and eff_dev is None:
                targets = _memory._expand_targets(self._pipe, device_id=None)
                has_pending_audio = any(_memory._is_reference_audio_pending(t) for t in targets)
            should_close = eff_mode == "release_all" and eff_dev is None and not has_pending_audio
            first_error: BaseException | None = None
            freed = 0
            if should_close:
                self._closed = True
                if self._attached_hooks:
                    try:
                        detach_session_hooks(self._pipe)
                    except BaseException as exc:  # noqa: BLE001
                        first_error = exc
                    self._attached_hooks = False
                for transformer in discover_transformers(self._pipe):
                    reset_fn = getattr(transformer, "reset_request_state", None)
                    if callable(reset_fn):
                        try:
                            reset_fn()
                        except BaseException as exc:  # noqa: BLE001
                            if first_error is None:
                                first_error = exc
            try:
                freed = _memory.unload_vram(
                    self._pipe,
                    eff_bytes,
                    mode=eff_mode,
                    device_id=eff_dev,
                )
            except BaseException as exc:  # noqa: BLE001
                if first_error is None:
                    first_error = exc
            finally:
                if should_close:
                    with self._stats_lock:
                        self._cached_vram_bytes.clear()
                else:
                    self._refresh_cached_vram_locked()
            if first_error is not None:
                raise first_error
            return int(freed)

    def close(self) -> None:
        """Wait for in-flight work, detach hooks if attached, reset state, and close owned components."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            first_error: BaseException | None = None
            if self._attached_hooks:
                try:
                    detach_session_hooks(self._pipe)
                except BaseException as exc:
                    if first_error is None:
                        first_error = exc
                self._attached_hooks = False

            for transformer in discover_transformers(self._pipe):
                reset_fn = getattr(transformer, "reset_request_state", None)
                if callable(reset_fn):
                    try:
                        reset_fn()
                    except BaseException as exc:
                        if first_error is None:
                            first_error = exc

            pipe_close = getattr(self._pipe, "close", None)
            if callable(pipe_close):
                try:
                    pipe_close()
                except BaseException as exc:
                    if first_error is None:
                        first_error = exc
            else:
                candidates: list[Any] = list(discover_transformers(self._pipe))
                for attr in _memory._PIPELINE_COMPONENT_ATTRS:
                    candidates.append(getattr(self._pipe, attr, None))
                comps_map = getattr(self._pipe, "components", None)
                if isinstance(comps_map, dict):
                    candidates.extend(comps_map.values())
                seen_ids: set[int] = set()
                for comp in candidates:
                    if comp is None or comp is self._pipe:
                        continue
                    cid = id(comp)
                    if cid in seen_ids:
                        continue
                    seen_ids.add(cid)
                    close_fn = getattr(comp, "close", None)
                    destroy_fn = getattr(comp, "destroy", None)
                    if callable(close_fn):
                        try:
                            close_fn()
                        except BaseException as exc:
                            if first_error is None:
                                first_error = exc
                    elif callable(destroy_fn):
                        try:
                            destroy_fn()
                        except BaseException as exc:
                            if first_error is None:
                                first_error = exc

            with self._stats_lock:
                self._cached_vram_bytes.clear()

            if first_error is not None:
                raise first_error

    def __enter__(self) -> ServingPipeline:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


__all__ = ["ServingPipeline"]
