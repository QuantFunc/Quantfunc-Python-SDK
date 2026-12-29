"""L2 drop-in QuantFunc transformer & VAE adapters and auto-discovery factory."""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "AutoQuantFuncTransformer": ("quantfunc.models.auto", "AutoQuantFuncTransformer"),
    "ClipInfo": ("quantfunc.models.clip", "ClipInfo"),
    "FastClipEncoder": ("quantfunc.models.clip", "FastClipEncoder"),
    "FastVAECheckpointInfo": ("quantfunc.models.vae", "FastVAECheckpointInfo"),
    "H3VAECheckpointInfo": ("quantfunc.models.minimax_h3_vae", "H3VAECheckpointInfo"),
    "H3VaeSpec": ("quantfunc.models.minimax_h3_vae", "H3VaeSpec"),
    "QuantFuncAudioVAE": ("quantfunc.models.vae", "QuantFuncAudioVAE"),
    "QuantFuncBaseTransformer": ("quantfunc.models.base", "QuantFuncBaseTransformer"),
    "QuantFuncFastVAE": ("quantfunc.models.vae", "QuantFuncFastVAE"),
    "QuantFuncFibo2Transformer": ("quantfunc.models.fibo2", "QuantFuncFibo2Transformer"),
    "QuantFuncFibo2Transformer2DModel": (
        "quantfunc.models.fibo2",
        "QuantFuncFibo2Transformer2DModel",
    ),
    "QuantFuncFlashVSRTransformer": ("quantfunc.models.vsr", "QuantFuncFlashVSRTransformer"),
    "QuantFuncFlux2Transformer2DModel": (
        "quantfunc.models.flux2",
        "QuantFuncFlux2Transformer2DModel",
    ),
    "QuantFuncFlux3Transformer2DModel": (
        "quantfunc.models.flux3",
        "QuantFuncFlux3Transformer2DModel",
    ),
    "QuantFuncIdeogram46Transformer2DModel": (
        "quantfunc.models.ideogram46",
        "QuantFuncIdeogram46Transformer2DModel",
    ),
    "QuantFuncKandinskyImageSRTransformer": (
        "quantfunc.models.kandinsky_sr",
        "QuantFuncKandinskyImageSRTransformer",
    ),
    "QuantFuncKandinskyVideoSRTransformer": (
        "quantfunc.models.kandinsky_sr",
        "QuantFuncKandinskyVideoSRTransformer",
    ),
    "QuantFuncKrea2Transformer2DModel": (
        "quantfunc.models.krea2",
        "QuantFuncKrea2Transformer2DModel",
    ),
    "QuantFuncLTX25Transformer3DModel": (
        "quantfunc.models.ltx25",
        "QuantFuncLTX25Transformer3DModel",
    ),
    "QuantFuncMOSSImageTransformer2DModel": (
        "quantfunc.models.moss_image",
        "QuantFuncMOSSImageTransformer2DModel",
    ),
    "QuantFuncMiniMaxH3ImageTransformer2DModel": (
        "quantfunc.models.minimax_h3_image",
        "QuantFuncMiniMaxH3ImageTransformer2DModel",
    ),
    "QuantFuncMiniMaxH3Transformer3DModel": (
        "quantfunc.models.minimax_h3",
        "QuantFuncMiniMaxH3Transformer3DModel",
    ),
    "QuantFuncMiniMaxH3VideoVAE": (
        "quantfunc.models.minimax_h3_vae",
        "QuantFuncMiniMaxH3VideoVAE",
    ),
    "QuantFuncPSSRTransformer3DModel": (
        "quantfunc.models.pssr",
        "QuantFuncPSSRTransformer3DModel",
    ),
    "QuantFuncQwenImage21Transformer2DModel": (
        "quantfunc.models.qwenimage21",
        "QuantFuncQwenImage21Transformer2DModel",
    ),
    "QuantFuncQwenImageTransformer2DModel": (
        "quantfunc.models.qwen_image",
        "QuantFuncQwenImageTransformer2DModel",
    ),
    "QuantFuncRelayVSRTransformer": ("quantfunc.models.vsr", "QuantFuncRelayVSRTransformer"),
    "QuantFuncScail2Transformer3DModel": (
        "quantfunc.models.scail2",
        "QuantFuncScail2Transformer3DModel",
    ),
    "QuantFuncSeedVR2Transformer": ("quantfunc.models.vsr", "QuantFuncSeedVR2Transformer"),
    "QuantFuncVAE": ("quantfunc.models.vae", "QuantFuncVAE"),
    "QuantFuncVsrTransformerBase": ("quantfunc.models.vsr", "QuantFuncVsrTransformerBase"),
    "QuantFuncWanTransformer3DModel": ("quantfunc.models.wan", "QuantFuncWanTransformer3DModel"),
    "QuantFuncZImageTransformer2DModel": (
        "quantfunc.models.zimage",
        "QuantFuncZImageTransformer2DModel",
    ),
    "Transformer2DModelOutput": ("quantfunc.models.base", "Transformer2DModelOutput"),
    "Wan22DualExpertRouter": ("quantfunc.models.wan", "Wan22DualExpertRouter"),
    "detect_fast_vae_checkpoint": ("quantfunc.models.vae", "detect_fast_vae_checkpoint"),
    "detect_minimax_h3_vae_checkpoint": (
        "quantfunc.models.minimax_h3_vae",
        "detect_minimax_h3_vae_checkpoint",
    ),
    "load_fast_clip": ("quantfunc.models.clip", "load_fast_clip"),
    "load_vae": ("quantfunc.models.vae", "load_vae"),
    "pad_flux2_text_embeddings": ("quantfunc.models.flux2", "pad_flux2_text_embeddings"),
    "restore_frozen_audio": ("quantfunc.models.ltx25", "restore_frozen_audio"),
    "validate_fibo2_checkpoint": ("quantfunc.models.fibo2", "validate_fibo2_checkpoint"),
    "validate_flux2_checkpoint": ("quantfunc.models.flux2", "validate_flux2_checkpoint"),
    "validate_flux3_checkpoint": ("quantfunc.models.flux3", "validate_flux3_checkpoint"),
    "validate_ideogram46_checkpoint": (
        "quantfunc.models.ideogram46",
        "validate_ideogram46_checkpoint",
    ),
    "validate_kandinsky_imagesr_checkpoint": (
        "quantfunc.models.kandinsky_sr",
        "validate_kandinsky_imagesr_checkpoint",
    ),
    "validate_kandinsky_vsr_checkpoint": (
        "quantfunc.models.kandinsky_sr",
        "validate_kandinsky_vsr_checkpoint",
    ),
    "validate_pssr_base_header": ("quantfunc.models.pssr", "validate_pssr_base_header"),
    "validate_pssr_create_config": ("quantfunc.models.pssr", "validate_pssr_create_config"),
    "validate_pssr_draft_header": ("quantfunc.models.pssr", "validate_pssr_draft_header"),
    "validate_pssr_empty_context": ("quantfunc.models.pssr", "validate_pssr_empty_context"),
    "validate_qwen_image_checkpoint": (
        "quantfunc.models.qwen_image",
        "validate_qwen_image_checkpoint",
    ),
    "validate_scail2_checkpoint": ("quantfunc.models.scail2", "validate_scail2_checkpoint"),
    "validate_vsr_create_config": ("quantfunc.models.vsr", "validate_vsr_create_config"),
    "validate_vsr_safetensors_header": ("quantfunc.models.vsr", "validate_vsr_safetensors_header"),
    "validate_vsr_session_options": ("quantfunc.models.vsr", "validate_vsr_session_options"),
    "validate_wan22_checkpoint": ("quantfunc.models.wan", "validate_wan22_checkpoint"),
    "validate_zimage_checkpoint": ("quantfunc.models.zimage", "validate_zimage_checkpoint"),
}

_LAZY_SUBMODULES: frozenset[str] = frozenset(
    {
        "auto",
        "base",
        "clip",
        "fibo2",
        "flux2",
        "flux3",
        "ideogram46",
        "kandinsky_sr",
        "krea2",
        "ltx25",
        "minimax_h3",
        "minimax_h3_image",
        "minimax_h3_vae",
        "moss_image",
        "pssr",
        "qwen_image",
        "qwenimage21",
        "scail2",
        "vae",
        "vsr",
        "wan",
        "zimage",
    }
)

__all__ = list(_LAZY_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is not None:
        mod_name, attr_name = target
        mod = importlib.import_module(mod_name)
        val = getattr(mod, attr_name)
        globals()[name] = val
        return val
    if name in _LAZY_SUBMODULES:
        mod = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__) | set(_LAZY_SUBMODULES))
