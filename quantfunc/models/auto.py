"""Architecture-detecting factory for registered QuantFunc transformers."""

from __future__ import annotations

import importlib
import os
from typing import Any

from quantfunc.core.checkpoint import sniff_safetensors_header
from quantfunc.core.registry import (
    detect_model_arch,
    get_model_class,
    is_strict_header_arch,
    list_registered_models,
)
from quantfunc.models.base import QuantFuncBaseTransformer

_STRICT_MAX_HEADER_BYTES: int = 128 << 20

_BUILTIN_ARCH_MODULES: dict[str, str] = {
    "fibo2": "quantfunc.models.fibo2",
    "flux2": "quantfunc.models.flux2",
    "flux3": "quantfunc.models.flux3",
    "ideogram46": "quantfunc.models.ideogram46",
    "kandinsky_imagesr": "quantfunc.models.kandinsky_sr",
    "kandinsky_vsr": "quantfunc.models.kandinsky_sr",
    "krea2": "quantfunc.models.krea2",
    "ltx25": "quantfunc.models.ltx25",
    "minimax_h3": "quantfunc.models.minimax_h3",
    "minimax_h3_image": "quantfunc.models.minimax_h3_image",
    "moss_image": "quantfunc.models.moss_image",
    "pssr": "quantfunc.models.pssr",
    "qwen_image": "quantfunc.models.qwen_image",
    "qwenimage21": "quantfunc.models.qwenimage21",
    "scail2": "quantfunc.models.scail2",
    "seedvr2": "quantfunc.models.vsr",
    "relayvsr": "quantfunc.models.vsr",
    "flashvsr": "quantfunc.models.vsr",
    "wan": "quantfunc.models.wan",
    "zimage": "quantfunc.models.zimage",
}


def _ensure_builtin_models_registered(arch: str | None = None) -> None:
    """Ensure the requested built-in adapter (or all when ``arch is None``) is registered."""
    if arch is not None:
        key = arch.strip().lower()
        if key:
            if key in list_registered_models():
                return
            mod_name = _BUILTIN_ARCH_MODULES.get(key)
            if mod_name is not None:
                importlib.import_module(mod_name)
                return
    for mod_name in dict.fromkeys(_BUILTIN_ARCH_MODULES.values()):
        importlib.import_module(mod_name)


def _detect_arch(
    pretrained_model_name_or_path: str | os.PathLike[str],
    cfg: Any,
) -> str:
    if cfg is not None:
        try:
            return detect_model_arch(cfg)
        except ValueError:
            return detect_model_arch(pretrained_model_name_or_path)
    return detect_model_arch(pretrained_model_name_or_path)


class AutoQuantFuncTransformer:
    """Auto-detecting transformer factory backed by ``quantfunc.core.registry``."""

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | os.PathLike[str],
        *,
        arch: str | None = None,
        **kwargs: Any,
    ) -> QuantFuncBaseTransformer:
        """Detect architecture (or honor explicit ``arch``) and instantiate the registered model class."""
        resolved_arch = arch.strip() if isinstance(arch, str) else arch
        if resolved_arch:
            if is_strict_header_arch(resolved_arch):
                raw_p = os.path.expanduser(os.fspath(pretrained_model_name_or_path))
                if os.path.islink(raw_p):
                    raise ValueError(
                        f"Refusing symlink path {raw_p!r} for strict-header architecture {resolved_arch!r}"
                    )
                if raw_p.lower().endswith(".safetensors") and os.path.lexists(raw_p):
                    sniff_safetensors_header(
                        raw_p,
                        follow_symlinks=False,
                        max_header_bytes=_STRICT_MAX_HEADER_BYTES,
                        validate_offsets=True,
                    )
            _ensure_builtin_models_registered(resolved_arch)
        else:
            cfg = kwargs.get("config")
            try:
                resolved_arch = _detect_arch(pretrained_model_name_or_path, cfg)
            except ValueError as exc:
                msg = str(exc).lower()
                if "symlink" in msg or "implausible safetensors header" in msg or "offset" in msg:
                    raise
                _ensure_builtin_models_registered()
                resolved_arch = _detect_arch(pretrained_model_name_or_path, cfg)
            _ensure_builtin_models_registered(resolved_arch)
        model_cls = get_model_class(resolved_arch)
        return model_cls.from_pretrained(pretrained_model_name_or_path, **kwargs)

    @classmethod
    def from_single_file(
        cls,
        pretrained_model_link_or_path: str | os.PathLike[str],
        *,
        arch: str | None = None,
        **kwargs: Any,
    ) -> QuantFuncBaseTransformer:
        """Detect architecture from a single safetensors file and instantiate the registered model."""
        return cls.from_pretrained(pretrained_model_link_or_path, arch=arch, **kwargs)
