"""Pure-Python static capability catalog for built-in ``@register_model`` architectures.

Lives in L2 (``quantfunc.models``) so L1 (``quantfunc.core``) stays 100% model-agnostic while
L4 CLI validation resolves built-in capability sets in <1 ms without importing ``torch``,
``diffusers``, or ``transformers``.

1:1 parity against every live ``@register_model`` spec is enforced by
``tests/test_wave_b4_generalization.py``.
"""

from __future__ import annotations

from types import MappingProxyType

from quantfunc.core.registry import ModelCapabilities, register_builtin_capabilities

BUILTIN_MODEL_CAPABILITIES = MappingProxyType(
    {
        "fibo2": ModelCapabilities(
            supports_vae_path=True,
            supports_refs_speedup=True,
            supports_rope_scale=True,
        ),
        "flashvsr": ModelCapabilities(supports_vae_path=True),
        "flux2": ModelCapabilities(
            supports_vae_path=True,
            supports_refs_speedup=True,
            supports_ref_latents_method=True,
            supports_rope_scale=True,
        ),
        "flux3": ModelCapabilities(
            supports_vae_path=True,
            supports_refs_speedup=True,
            supports_ref_latents_method=True,
        ),
        "ideogram46": ModelCapabilities(
            supports_vae_path=True,
            supports_refs_speedup=True,
        ),
        "kandinsky_imagesr": ModelCapabilities(supports_vae_path=True),
        "kandinsky_vsr": ModelCapabilities(supports_vae_path=True),
        "krea2": ModelCapabilities(),
        "ltx25": ModelCapabilities(supports_refs_speedup=True),
        "minimax_h3": ModelCapabilities(
            supports_vae_path=True,
            supports_refs_speedup=True,
        ),
        "minimax_h3_image": ModelCapabilities(
            supports_vae_path=True,
            supports_refs_speedup=True,
        ),
        "moss_image": ModelCapabilities(
            supports_vae_path=True,
            supports_refs_speedup=True,
            supports_ref_latents_method=True,
            supports_rope_scale=True,
        ),
        "pssr": ModelCapabilities(supports_vae_path=True),
        "qwen_image": ModelCapabilities(
            supports_vae_path=True,
            supports_refs_speedup=True,
            supports_ref_latents_method=True,
        ),
        "qwenimage21": ModelCapabilities(supports_refs_speedup=True),
        "relayvsr": ModelCapabilities(supports_vae_path=True),
        "scail2": ModelCapabilities(
            supports_vae_path=True,
            supports_rope_scale=True,
        ),
        "seedvr2": ModelCapabilities(supports_vae_path=True),
        "wan": ModelCapabilities(
            supports_vae_path=True,
            supports_rope_scale=True,
        ),
        "zimage": ModelCapabilities(
            supports_vae_path=True,
            supports_refs_speedup=True,
        ),
    }
)

register_builtin_capabilities(BUILTIN_MODEL_CAPABILITIES)
