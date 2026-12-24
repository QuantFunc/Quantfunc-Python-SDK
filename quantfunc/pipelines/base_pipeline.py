"""L4 shared lifecycle base class for standalone QuantFunc inference pipelines."""

from __future__ import annotations

from typing import Any

from quantfunc.core import memory as _memory
from quantfunc.core._pipe_hooks import detach_session_hooks
from quantfunc.native.capi import QF_UINT64_MAX


class BaseQuantFuncPipeline:
    """Common RAII lifecycle, VRAM query/offload, and context-manager protocol for L4 pipelines."""

    transformer: Any = None
    transformer_2: Any = None
    transformer_ref: Any = None
    high_noise_transformer: Any = None
    low_noise_transformer: Any = None
    vae: Any = None
    audio_vae: Any = None
    text_encoder: Any = None
    text_encoder_2: Any = None
    upscaler: Any = None

    def _owned_components(self) -> tuple[Any, ...]:
        comps: list[Any] = []
        seen: set[int] = set()
        for attr in _memory.PUBLIC_PIPELINE_COMPONENT_ATTRS:
            obj = getattr(self, attr, None)
            if obj is not None and id(obj) not in seen:
                seen.add(id(obj))
                comps.append(obj)
        return tuple(comps)

    def resident_vram_bytes(self) -> int:
        """Sum currently resident native VRAM bytes across pipeline components."""
        total = 0
        for comp in self._owned_components():
            fn = getattr(comp, "resident_vram_bytes", None)
            if callable(fn):
                try:
                    total += max(0, int(fn()))
                except Exception:  # noqa: BLE001
                    pass
        return total

    def _unload_vram_inner(
        self,
        *,
        eff_bytes: int,
        eff_mode: str,
        eff_dev: int | None,
    ) -> int:
        comps = self._owned_components()
        has_pending = any(_memory._is_reference_audio_pending(c) for c in comps)
        if eff_mode == "release_all":
            if has_pending:
                eff_mode = "offload_to_ram"
                eff_bytes = QF_UINT64_MAX
            elif eff_dev is None:
                try:
                    detach_session_hooks(self)
                except Exception:  # noqa: BLE001
                    pass
        return _memory._unload_targets_no_finalize(
            comps,
            eff_bytes=eff_bytes,
            eff_mode=eff_mode,
            eff_dev=eff_dev,
        )

    def unload_vram(
        self,
        bytes_requested: int | None = None,
        *,
        mode: str = "offload_to_ram",
        device_id: int | None = None,
    ) -> int:
        """Delegate VRAM offload/release through ``quantfunc.core.memory.unload_vram``."""
        return _memory.unload_vram(
            self,
            bytes_requested,
            mode=mode,
            device_id=device_id,
        )

    def close(self) -> None:
        """Idempotently detach session hooks and close all native components, preserving first error."""
        first_err: BaseException | None = None
        try:
            detach_session_hooks(self)
        except BaseException as exc:  # noqa: BLE001
            first_err = exc
        for comp in self._owned_components():
            fn = getattr(comp, "close", None)
            if callable(fn):
                try:
                    fn()
                except BaseException as exc:  # noqa: BLE001
                    if first_err is None:
                        first_err = exc
        if first_err is not None:
            raise first_err

    def __enter__(self) -> BaseQuantFuncPipeline:
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()


__all__ = ["BaseQuantFuncPipeline"]
