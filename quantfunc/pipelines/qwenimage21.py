"""Qwen-Image-2.1 pipeline loader and pre-norm text-encoder extraction helper."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from quantfunc.core.cond_select import ConditionSelectConfig
from quantfunc.core.config import ParallelConfig
from quantfunc.core.sol import SolConfig
from quantfunc.enhance import SdkRefineBackend
from quantfunc.models.qwenimage21 import QuantFuncQwenImage21Transformer2DModel
from quantfunc.pipelines._common import (
    _callable_accepts_kwarg,
    apply_loader_accel_options,
    apply_loader_cond_select_options,
    apply_loader_refine_options,
    resolve_pipeline_parallel_args,
    attach_diffusers_edit_ref_pixels_wrapper,
    attach_pipeline_face_refine,
    build_loader_xfm_accel_kwargs,
    finalize_pipeline_load,
    import_diffusers_class,
    infer_module_device_dtype,
    load_optional_vae,
    make_2d_serial_refine_backend,
    normalize_anchor_latent_4d,
    resolve_pipeline_execution_device,
    resolve_refine_prompt_context,
    scale_vae_latents,
    unscale_vae_latents,
    validate_loader_accel_options,
    validate_loader_refine_options,
)

_PRE_NORM_PROBE_PATHS: tuple[tuple[str, ...], ...] = (
    ("model", "language_model", "norm"),
    ("language_model", "norm"),
    ("model", "norm"),
)


def _resolve_norm_module(text_encoder: Any) -> Any:
    for path in _PRE_NORM_PROBE_PATHS:
        cur: Any = text_encoder
        found = True
        for attr in path:
            cur = getattr(cur, attr, None)
            if cur is None:
                found = False
                break
        if found and callable(getattr(cur, "register_forward_pre_hook", None)):
            return cur

    probed = ", ".join(".".join(p) for p in _PRE_NORM_PROBE_PATHS)
    raise AttributeError(
        f"Could not locate the final normalization layer on {type(text_encoder).__name__} "
        f"(probed: {probed})."
    )


def encode_qwen3_vl_pre_norm(
    text_encoder: Any,
    *args: Any,
    **kwargs: Any,
) -> torch.Tensor:
    """Run ``text_encoder`` and return the pre-norm hidden states entering its final norm layer.

    Probes ``model.language_model.norm`` -> ``language_model.norm`` -> ``model.norm``
    in order, registers a temporary forward pre-hook, and always removes the hook in
    a ``finally`` block. Fails closed if no final norm module is found or if the
    hook is never triggered.
    """
    norm_module = _resolve_norm_module(text_encoder)
    captured: list[torch.Tensor] = []

    def _capture_pre_norm(_module: Any, inputs: tuple[Any, ...]) -> None:
        if inputs and isinstance(inputs[0], torch.Tensor):
            captured.append(inputs[0])

    handle = norm_module.register_forward_pre_hook(_capture_pre_norm)
    try:
        text_encoder(*args, **kwargs)
    finally:
        handle.remove()

    if not captured:
        raise RuntimeError(
            "Pre-norm forward hook was not triggered during text_encoder forward pass."
        )
    return captured[-1]


def load_qwenimage21_pipeline(
    model_id_or_path: str,
    *,
    transformer_path: str | None = None,
    torch_dtype: torch.dtype | None = None,
    attention_backend: str = "auto",
    offload_mode: str | None = None,
    attach_hooks: bool = True,
    variant: str = "t2i",
    scheduler: str | None = "res_multistep",
    refs_speedup: bool = False,
    condition_select: ConditionSelectConfig | Mapping[str, Any] | None = None,
    refine_steps: int | None = None,
    refine_step_pct: float | None = None,
    refine_step_anchor: str | None = None,
    parallel: ParallelConfig | Mapping[str, Any] | None = None,
    devices: int | Sequence[int] | str | None = None,
    license_path: str | os.PathLike[str] | None = None,
    weight_bit_mode: str = "auto",
    prefix_2x: str | None = None,
    cuda_graph_mode: str | None = None,
    pipeline_cls: Any | None = None,
    gpu_devices: int | Sequence[int] | str | None = None,
    vram_budget_mb: int = 0,
    step_cache_diff_beta: float = 0.0,
    step_cache: float = 0.0,
    block_cache: float = 0.0,
    sol_config: SolConfig | str | None = None,
    quality_enhance: bool = False,
    vae_path: str | os.PathLike[str] | None = None,
    **kwargs: Any,
) -> Any:
    """Load a Qwen-Image-2.1 T2I or Edit pipeline with a QuantFunc transformer."""
    if not isinstance(refs_speedup, bool):
        raise ValueError(f"refs_speedup must be bool, got {refs_speedup!r}")
    validate_loader_accel_options(
        step_cache=step_cache,
        block_cache=block_cache,
        sol_config=sol_config,
        quality_enhance=quality_enhance,
        attention_backend=attention_backend,
        step_cache_diff_beta=step_cache_diff_beta,
        vram_budget_mb=vram_budget_mb,
        extra_kwargs=kwargs,
        loader_name="load_qwenimage21_pipeline()",
    )
    validate_loader_refine_options(
        refine_steps=refine_steps,
        refine_step_pct=refine_step_pct,
        refine_step_anchor=refine_step_anchor,
        extra_kwargs=kwargs,
        loader_name="load_qwenimage21_pipeline()",
    )
    if variant not in ("t2i", "edit"):
        raise ValueError(f"Unsupported Qwen-Image-2.1 variant {variant!r}; expected 't2i' or 'edit'.")
    if kwargs.get("vae") is not None and vae_path is not None:
        raise ValueError("Cannot pass both 'vae' and 'vae_path' to load_qwenimage21_pipeline().")

    if pipeline_cls is not None:
        cls = pipeline_cls
    elif variant == "edit":
        cls = import_diffusers_class(
            "diffusers",
            "QwenImage21EditPipeline",
            fallback_names=("QwenImageEditPipeline",),
            repo_hint="https://github.com/QwenLM/Qwen-Image",
        )
    else:
        cls = import_diffusers_class(
            "diffusers",
            "QwenImage21Pipeline",
            fallback_names=("QwenImagePipeline",),
            repo_hint="https://github.com/QwenLM/Qwen-Image",
        )

    eff_parallel, eff_devices = resolve_pipeline_parallel_args(parallel, devices, gpu_devices)
    transformer = kwargs.pop("transformer", None)
    if transformer is None:
        xfm_accel_kwargs = build_loader_xfm_accel_kwargs(
            vram_budget_mb=vram_budget_mb,
            step_cache_diff_beta=step_cache_diff_beta,
            step_cache=step_cache,
            block_cache=block_cache,
            sol_config=sol_config,
            quality_enhance=quality_enhance,
        )
        transformer = QuantFuncQwenImage21Transformer2DModel.from_pretrained(
            transformer_path or model_id_or_path,
            torch_dtype=torch_dtype,
            attention_backend=attention_backend,
            refs_speedup=refs_speedup,
            condition_select=condition_select,
            refine_steps=refine_steps,
            refine_step_pct=refine_step_pct,
            refine_step_anchor=refine_step_anchor,
            parallel=eff_parallel,
            devices=eff_devices,
            gpu_devices=None,
            license_path=license_path,
            weight_bit_mode=weight_bit_mode,
            prefix_2x=prefix_2x,
            cuda_graph_mode=cuda_graph_mode,
            **xfm_accel_kwargs,
        )
    else:
        apply_loader_accel_options(
            transformer,
            step_cache=step_cache,
            block_cache=block_cache,
            sol_config=sol_config,
            quality_enhance=quality_enhance,
            attention_backend=attention_backend,
            step_cache_diff_beta=step_cache_diff_beta,
            vram_budget_mb=vram_budget_mb,
        )
        apply_loader_cond_select_options(
            transformer,
            refs_speedup=refs_speedup,
            condition_select=condition_select,
        )
        apply_loader_refine_options(
            transformer,
            refine_steps=refine_steps,
            refine_step_pct=refine_step_pct,
            refine_step_anchor=refine_step_anchor,
        )

    pipe_kwargs: dict[str, Any] = dict(kwargs)
    if vae_path is not None:
        pipe_kwargs["vae"] = load_optional_vae(
            vae_path,
            torch_dtype=torch_dtype,
            prefer_flux2=False,
            label="Qwen-Image-2.1 VAE",
            parallel=eff_parallel,
            devices=eff_devices,
            license_path=license_path,
            vram_budget_mb=vram_budget_mb,
        )
    if torch_dtype is not None:
        pipe_kwargs["torch_dtype"] = torch_dtype
    pipe = cls.from_pretrained(model_id_or_path, transformer=transformer, **pipe_kwargs)

    pipe = finalize_pipeline_load(
        pipe,
        attach_hooks=attach_hooks,
        offload=offload_mode,
        scheduler=scheduler,
    )
    pipe = attach_pipeline_face_refine(
        pipe,
        build_qwenimage21_refine_backend,
        is_video=False,
        label="QwenImage21Pipeline",
    )
    if variant == "edit":
        pipe = attach_diffusers_edit_ref_pixels_wrapper(
            pipe,
            label="QwenImage21EditPipeline",
        )
    return pipe


def build_qwenimage21_refine_backend(
    pipe: Any,
    *,
    prompt: Any = None,
    negative_prompt: Any = None,
    prompt_embeds: torch.Tensor | None = None,
    negative_prompt_embeds: torch.Tensor | None = None,
    encoder_attention_mask: torch.Tensor | None = None,
    negative_encoder_attention_mask: torch.Tensor | None = None,
    **extra: Any,
) -> SdkRefineBackend:
    """Build a strict ``B=1`` 2D ``SdkRefineBackend`` for Qwen-Image-2.1 (T2I/Edit)."""
    vae = getattr(pipe, "vae", None)
    xfm = getattr(pipe, "transformer", None)
    if vae is None or xfm is None:
        raise ValueError("Qwen-Image-2.1 refine backend requires pipe.vae and pipe.transformer.")

    resolved_ctx = resolve_refine_prompt_context(
        pipe,
        prompt=prompt,
        negative_prompt=negative_prompt,
        prompt_embeds=prompt_embeds,
        negative_prompt_embeds=negative_prompt_embeds,
        encoder_attention_mask=encoder_attention_mask,
        negative_encoder_attention_mask=negative_encoder_attention_mask,
        prompt_attention_mask=extra.get("prompt_attention_mask"),
        negative_prompt_attention_mask=extra.get("negative_prompt_attention_mask"),
        attention_mask=extra.get("attention_mask"),
        negative_attention_mask=extra.get("negative_attention_mask"),
        do_cfg=bool(extra.get("do_cfg", False)),
        skip_encode=bool(extra.get("_skip_prompt_encode", False)),
    )
    eff_prompt_embeds = resolved_ctx["prompt_embeds"]
    eff_neg_embeds = resolved_ctx["negative_prompt_embeds"]
    eff_pos_mask = resolved_ctx["encoder_attention_mask"]
    eff_neg_mask = resolved_ctx["negative_encoder_attention_mask"]

    dev = resolve_pipeline_execution_device(xfm, prompt_embeds=eff_prompt_embeds)
    act_dtype = xfm.dtype if getattr(xfm, "dtype", None) in (torch.float16, torch.bfloat16, torch.float32) else torch.bfloat16
    pos_ctx = eff_prompt_embeds[:1].to(device=dev, dtype=act_dtype) if torch.is_tensor(eff_prompt_embeds) else None
    neg_ctx = eff_neg_embeds[:1].to(device=dev, dtype=act_dtype) if torch.is_tensor(eff_neg_embeds) else None
    pos_mask = eff_pos_mask[:1].to(device=dev) if torch.is_tensor(eff_pos_mask) else None
    neg_mask = eff_neg_mask[:1].to(device=dev) if torch.is_tensor(eff_neg_mask) else None

    accepts_ref_latents = _callable_accepts_kwarg(xfm, "ref_latents")

    def _encode(frame_01_bchw: torch.Tensor) -> torch.Tensor:
        vae_dev, vae_dtype = infer_module_device_dtype(vae)
        x = frame_01_bchw.float() * 2.0 - 1.0
        if vae_dev is not None:
            x = x.to(device=vae_dev)
        if vae_dtype is not None:
            x = x.to(dtype=vae_dtype)
        with torch.no_grad():
            enc = vae.encode(x)
            if hasattr(enc, "latent_dist"):
                lat = enc.latent_dist.mode() if callable(getattr(enc.latent_dist, "mode", None)) else enc.latent_dist.sample()
            elif hasattr(enc, "latents"):
                lat = enc.latents
            elif isinstance(enc, tuple):
                lat = enc[0]
            else:
                lat = enc
        scaled = scale_vae_latents(vae, lat)
        if scaled.ndim == 5:
            if int(scaled.shape[2]) != 1:
                raise ValueError(
                    "Qwen-Image-2.1 refine backend expects single-frame (T=1) 5D latent from vae.encode(), "
                    f"got shape={tuple(scaled.shape)}."
                )
            scaled = scaled.squeeze(2)
        return scaled.to(device=dev, dtype=act_dtype)

    def _predict(
        x_cur: torch.Tensor,
        _orig: torch.Tensor,
        sigma: float,
        _idx: int,
        _total: int,
        cfg: float,
        *,
        anchor_latent: torch.Tensor | None = None,
    ) -> torch.Tensor:
        t_val = torch.tensor([sigma], device=dev, dtype=torch.float32)

        def _call(ctx: torch.Tensor | None, mask: torch.Tensor | None) -> torch.Tensor:
            kw: dict[str, Any] = {"timestep": t_val, "return_dict": False}
            if ctx is not None:
                kw["encoder_hidden_states"] = ctx
            if mask is not None:
                kw["encoder_attention_mask"] = mask
            if accepts_ref_latents:
                kw["ref_latents"] = normalize_anchor_latent_4d(anchor_latent)
            try:
                out = xfm(x_cur, **kw)
            except TypeError:
                kw.pop("encoder_attention_mask", None)
                try:
                    out = xfm(x_cur, **kw)
                except TypeError:
                    kw.pop("ref_latents", None)
                    out = xfm(x_cur, **kw)
            if hasattr(out, "sample"):
                return out.sample
            return out[0] if isinstance(out, tuple) else out

        if cfg > 1.0 and neg_ctx is not None:
            pos_v = _call(pos_ctx, pos_mask)
            neg_v = _call(neg_ctx, neg_mask)
            return neg_v + cfg * (pos_v - neg_v)
        return _call(pos_ctx, pos_mask)

    def _decode(lat: torch.Tensor) -> torch.Tensor:
        vae_dev, vae_dtype = infer_module_device_dtype(vae)
        z = unscale_vae_latents(vae, lat)
        if vae_dev is not None:
            z = z.to(device=vae_dev)
        if vae_dtype is not None:
            z = z.to(dtype=vae_dtype)
        with torch.no_grad():
            dec = vae.decode(z)
            img = dec.sample if hasattr(dec, "sample") else (dec[0] if isinstance(dec, tuple) else dec)
        if img.ndim in (4, 5) and int(img.shape[1]) > 3:
            img = img[:, :3]
        return (img.float() * 0.5 + 0.5).clamp(0.0, 1.0)

    return make_2d_serial_refine_backend(
        spatial_multiple=16,
        encode_frame=_encode,
        predict_velocity=_predict,
        decode_frame=_decode,
        transformers=(xfm,),
        spatial_compression=16,
    )


_build_refine_backend = build_qwenimage21_refine_backend
