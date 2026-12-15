"""L2 drop-in QuantFunc transformer & VAE adapters and auto-discovery factory."""

from __future__ import annotations

from quantfunc.models.auto import AutoQuantFuncTransformer
from quantfunc.models.base import QuantFuncBaseTransformer, Transformer2DModelOutput
from quantfunc.models.clip import ClipInfo, FastClipEncoder, load_fast_clip
from quantfunc.models.fibo2 import (
    QuantFuncFibo2Transformer,
    QuantFuncFibo2Transformer2DModel,
    validate_fibo2_checkpoint,
)
from quantfunc.models.flux2 import (
    QuantFuncFlux2Transformer2DModel,
    pad_flux2_text_embeddings,
    validate_flux2_checkpoint,
)
from quantfunc.models.flux3 import (
    QuantFuncFlux3Transformer2DModel,
    validate_flux3_checkpoint,
)
from quantfunc.models.ideogram46 import (
    QuantFuncIdeogram46Transformer2DModel,
    validate_ideogram46_checkpoint,
)
from quantfunc.models.krea2 import QuantFuncKrea2Transformer2DModel
from quantfunc.models.ltx25 import QuantFuncLTX25Transformer3DModel, restore_frozen_audio
from quantfunc.models.minimax_h3 import QuantFuncMiniMaxH3Transformer3DModel
from quantfunc.models.minimax_h3_image import QuantFuncMiniMaxH3ImageTransformer2DModel
from quantfunc.models.minimax_h3_vae import (
    H3VAECheckpointInfo,
    H3VaeSpec,
    QuantFuncMiniMaxH3VideoVAE,
    detect_minimax_h3_vae_checkpoint,
)
from quantfunc.models.moss_image import QuantFuncMOSSImageTransformer2DModel
from quantfunc.models.pssr import (
    QuantFuncPSSRTransformer3DModel,
    validate_pssr_base_header,
    validate_pssr_create_config,
    validate_pssr_draft_header,
    validate_pssr_empty_context,
)
from quantfunc.models.qwen_image import (
    QuantFuncQwenImageTransformer2DModel,
    validate_qwen_image_checkpoint,
)
from quantfunc.models.qwenimage21 import QuantFuncQwenImage21Transformer2DModel
from quantfunc.models.vae import (
    FastVAECheckpointInfo,
    QuantFuncAudioVAE,
    QuantFuncFastVAE,
    QuantFuncVAE,
    detect_fast_vae_checkpoint,
    load_vae,
)
from quantfunc.models.vsr import (
    QuantFuncFlashVSRTransformer,
    QuantFuncRelayVSRTransformer,
    QuantFuncSeedVR2Transformer,
    QuantFuncVsrTransformerBase,
    validate_vsr_create_config,
    validate_vsr_safetensors_header,
    validate_vsr_session_options,
)
from quantfunc.models.wan import (
    QuantFuncWanTransformer3DModel,
    Wan22DualExpertRouter,
    validate_wan22_checkpoint,
)
from quantfunc.models.zimage import (
    QuantFuncZImageTransformer2DModel,
    validate_zimage_checkpoint,
)

__all__ = [
    "AutoQuantFuncTransformer",
    "ClipInfo",
    "FastClipEncoder",
    "FastVAECheckpointInfo",
    "H3VAECheckpointInfo",
    "H3VaeSpec",
    "QuantFuncAudioVAE",
    "QuantFuncBaseTransformer",
    "QuantFuncFastVAE",
    "QuantFuncFibo2Transformer",
    "QuantFuncFibo2Transformer2DModel",
    "QuantFuncFlashVSRTransformer",
    "QuantFuncFlux2Transformer2DModel",
    "QuantFuncFlux3Transformer2DModel",
    "QuantFuncIdeogram46Transformer2DModel",
    "QuantFuncKrea2Transformer2DModel",
    "QuantFuncLTX25Transformer3DModel",
    "QuantFuncMOSSImageTransformer2DModel",
    "QuantFuncMiniMaxH3ImageTransformer2DModel",
    "QuantFuncMiniMaxH3Transformer3DModel",
    "QuantFuncMiniMaxH3VideoVAE",
    "QuantFuncPSSRTransformer3DModel",
    "QuantFuncQwenImage21Transformer2DModel",
    "QuantFuncQwenImageTransformer2DModel",
    "QuantFuncRelayVSRTransformer",
    "QuantFuncSeedVR2Transformer",
    "QuantFuncVAE",
    "QuantFuncVsrTransformerBase",
    "QuantFuncWanTransformer3DModel",
    "QuantFuncZImageTransformer2DModel",
    "Transformer2DModelOutput",
    "Wan22DualExpertRouter",
    "detect_fast_vae_checkpoint",
    "detect_minimax_h3_vae_checkpoint",
    "load_fast_clip",
    "load_vae",
    "pad_flux2_text_embeddings",
    "restore_frozen_audio",
    "validate_fibo2_checkpoint",
    "validate_flux2_checkpoint",
    "validate_flux3_checkpoint",
    "validate_ideogram46_checkpoint",
    "validate_pssr_base_header",
    "validate_pssr_create_config",
    "validate_pssr_draft_header",
    "validate_pssr_empty_context",
    "validate_qwen_image_checkpoint",
    "validate_vsr_create_config",
    "validate_vsr_safetensors_header",
    "validate_vsr_session_options",
    "validate_wan22_checkpoint",
    "validate_zimage_checkpoint",
]
