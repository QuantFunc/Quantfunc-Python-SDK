"""Krea-2 pipeline loader and two-stage high-resolution sampling helpers."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from quantfunc.core.config import ParallelConfig
from quantfunc.core.sol import SolConfig
from quantfunc.enhance import (
    FaceRefineConfig,
    RegionRefineConfig,
    RegionTrackBundle,
    SdkRefineBackend,
)
from quantfunc.models.krea2 import QuantFuncKrea2Transformer2DModel
from quantfunc.pipelines._common import (
    align_size,
    apply_loader_accel_options,
    apply_loader_refine_options,
    resolve_pipeline_parallel_args,
    apply_optional_face_refine,
    attach_pipeline_face_refine,
    build_loader_xfm_accel_kwargs,
    finalize_pipeline_load,
    import_diffusers_class,
    infer_module_device_dtype,
    load_optional_vae,
    make_2d_serial_refine_backend,
    resolve_pipeline_execution_device,
    resolve_refine_prompt_context,
    scale_vae_latents,
    unscale_vae_latents,
    validate_face_refine_args,
    validate_loader_accel_options,
    validate_loader_refine_options,
)
from quantfunc.sampling.bundle import LatentBundle
from quantfunc.sampling.renoise import FlowMatchRenoise
from quantfunc.sampling.runner import StageSpec
from quantfunc.sampling.upscalers import InterpolateLatentUpscaler


def _infer_grid_hw(seq_len: int, meta: dict[str, Any]) -> tuple[int, int]:
    grid_h = meta.get("grid_h")
    grid_w = meta.get("grid_w")
    if isinstance(grid_h, int) and isinstance(grid_w, int) and grid_h * grid_w == seq_len:
        return grid_h, grid_w

    prev_h = meta.get("prev_height")
    prev_w = meta.get("prev_width")
    if isinstance(prev_h, int) and isinstance(prev_w, int) and prev_h > 0 and prev_w > 0:
        ratio = prev_h / prev_w
        est_h = max(1, int(round(math.sqrt(seq_len * ratio))))
        for delta in range(seq_len):
            for cand_h in (est_h + delta, est_h - delta):
                if cand_h >= 1 and seq_len % cand_h == 0:
                    cand_w = seq_len // cand_h
                    if abs((cand_h / cand_w) - ratio) <= 1e-3 or delta == 0:
                        return cand_h, cand_w

    side = math.isqrt(seq_len)
    if side * side == seq_len:
        return side, side

    raise ValueError(
        f"Cannot infer 2D latent grid for 3D sequence length {seq_len}; "
        "provide `grid_h`/`grid_w` or `prev_height`/`prev_width` in LatentBundle.meta."
    )


class _Krea2PackedLatentUpscaler:
    """Adapter around ``InterpolateLatentUpscaler`` supporting 3D packed and 4D latents."""

    def __init__(self, inner: InterpolateLatentUpscaler) -> None:
        self._inner = inner

    def __call__(
        self,
        bundle: LatentBundle,
        *,
        target_height: int | None = None,
        target_width: int | None = None,
        **kwargs: Any,
    ) -> LatentBundle:
        tensor = bundle.video_or_image
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"Expected torch.Tensor latent, got {type(tensor).__name__}.")

        if tensor.ndim == 4:
            return self._inner(
                bundle,
                target_height=target_height,
                target_width=target_width,
                **kwargs,
            )

        if tensor.ndim != 3:
            raise ValueError(
                f"Krea-2 latent upscaler expects 3D [B, N, C] or 4D [B, C, H, W], got {tuple(tensor.shape)}."
            )

        bsz, seq_len, channels = tensor.shape
        grid_h, grid_w = _infer_grid_hw(int(seq_len), bundle.meta)
        lat_4d = tensor.reshape(bsz, grid_h, grid_w, channels).permute(0, 3, 1, 2).contiguous()

        up_4d_bundle = self._inner(
            LatentBundle(video_or_image=lat_4d, audio=bundle.audio, meta=dict(bundle.meta)),
            target_height=target_height,
            target_width=target_width,
            **kwargs,
        )
        up_4d = up_4d_bundle.video_or_image
        out_h, out_w = int(up_4d.shape[-2]), int(up_4d.shape[-1])
        up_3d = up_4d.permute(0, 2, 3, 1).reshape(bsz, out_h * out_w, channels).contiguous()

        new_meta = dict(up_4d_bundle.meta)
        new_meta["grid_h"] = out_h
        new_meta["grid_w"] = out_w
        return LatentBundle(video_or_image=up_3d, audio=bundle.audio, meta=new_meta)


def make_krea2_two_stage_stages(
    *,
    width: int = 1024,
    height: int = 1024,
    scale_by: float = 1.5,
    stage1_steps: int = 8,
    stage2_steps: int = 3,
    denoise: float = 0.3,
    stage2_quality_enhance: bool = True,
    guidance_scale: float | None = None,
    output_type: str = "pil",
    mode: str = "nearest-exact",
    canvas_multiple: int = 16,
    face_refine: FaceRefineConfig | RegionRefineConfig | None = None,
    region_track: RegionTrackBundle | Mapping[str, Any] | None = None,
    enhance_lib: Any = None,
) -> list[StageSpec]:
    """Create a 2-stage Krea-2 generation schedule (base -> upscaled refine) with optional face refine."""
    _, active_refine_cfg = validate_face_refine_args(
        face_refine,
        region_track,
        output_type=output_type,
        label="make_krea2_two_stage_stages",
    )
    inner_upscaler = InterpolateLatentUpscaler(
        scale_by=scale_by,
        mode=mode,
        canvas_multiple=canvas_multiple,
    )
    adapter_upscaler = _Krea2PackedLatentUpscaler(inner_upscaler)
    stage2_width = align_size(width * scale_by, canvas_multiple)
    stage2_height = align_size(height * scale_by, canvas_multiple)

    stage1 = StageSpec(
        name="base",
        width=width,
        height=height,
        num_inference_steps=stage1_steps,
        guidance_scale=guidance_scale,
        output_type="latent",
    )
    stage2_adapter = None
    if active_refine_cfg is not None:
        def _stage2_adapter(
            pipe: Any,
            stage: StageSpec,
            bundle: LatentBundle | None,
            call_kwargs: dict[str, Any],
        ) -> Any:
            del stage, bundle
            out = pipe(**call_kwargs)
            return apply_optional_face_refine(
                out,
                face_refine=face_refine,
                region_track=region_track,
                backend_factory=lambda: build_krea2_refine_backend(
                    pipe,
                    prompt=call_kwargs.get("prompt"),
                    prompt_embeds=call_kwargs.get("prompt_embeds"),
                    pooled_prompt_embeds=call_kwargs.get("pooled_prompt_embeds"),
                    _skip_prompt_encode=(
                        active_refine_cfg.steps <= 0 or active_refine_cfg.denoise <= 0.0
                    ),
                ),
                lib=enhance_lib,
                is_video=False,
                label="Krea2TwoStage",
            )

        stage2_adapter = _stage2_adapter

    stage2 = StageSpec(
        name="refine",
        width=stage2_width,
        height=stage2_height,
        num_inference_steps=stage2_steps,
        guidance_scale=guidance_scale,
        denoise=denoise,
        upscaler=adapter_upscaler,
        renoise=FlowMatchRenoise(),
        stage_call_adapter=stage2_adapter,
        transformer_overrides={"quality_enhance": bool(stage2_quality_enhance)},
        output_type=output_type,
    )
    return [stage1, stage2]


def build_krea2_refine_backend(
    pipe: Any,
    *,
    prompt: Any = None,
    prompt_embeds: torch.Tensor | None = None,
    pooled_prompt_embeds: torch.Tensor | None = None,
    **extra: Any,
) -> SdkRefineBackend:
    """Build a strict ``B=1`` 2D ``SdkRefineBackend`` for Krea-2 (supports 4D and 3D packed latents)."""
    vae = getattr(pipe, "vae", None)
    xfm = getattr(pipe, "transformer", None)
    if vae is None or xfm is None:
        raise ValueError("Krea-2 refine backend requires pipe.vae and pipe.transformer.")

    resolved_ctx = resolve_refine_prompt_context(
        pipe,
        prompt=prompt,
        prompt_embeds=prompt_embeds,
        pooled_prompt_embeds=pooled_prompt_embeds,
        skip_encode=bool(extra.get("_skip_prompt_encode", False)),
    )
    eff_prompt_embeds = resolved_ctx["prompt_embeds"]
    eff_pooled_embeds = resolved_ctx["pooled_prompt_embeds"]

    dev = resolve_pipeline_execution_device(xfm, prompt_embeds=eff_prompt_embeds)
    act_dtype = xfm.dtype if getattr(xfm, "dtype", None) in (torch.float16, torch.bfloat16, torch.float32) else torch.bfloat16
    pos_ctx = eff_prompt_embeds[:1].to(device=dev, dtype=act_dtype) if torch.is_tensor(eff_prompt_embeds) else None
    pooled_ctx = eff_pooled_embeds[:1].to(device=dev, dtype=act_dtype) if torch.is_tensor(eff_pooled_embeds) else None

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
                    "Krea-2 refine backend expects single-frame (T=1) 5D latent from vae.encode(), "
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
        _cfg: float,
    ) -> torch.Tensor:
        t_val = torch.tensor([sigma], device=dev, dtype=torch.float32)
        kw: dict[str, Any] = {"timestep": t_val, "return_dict": False}
        if pos_ctx is not None:
            kw["encoder_hidden_states"] = pos_ctx
        if pooled_ctx is not None:
            kw["pooled_projections"] = pooled_ctx
        try:
            out = xfm(x_cur, **kw)
        except TypeError:
            kw.pop("pooled_projections", None)
            out = xfm(x_cur, **kw)
        if hasattr(out, "sample"):
            return out.sample
        return out[0] if isinstance(out, tuple) else out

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
        return (img.float() * 0.5 + 0.5).clamp(0.0, 1.0)

    return make_2d_serial_refine_backend(
        spatial_multiple=16,
        encode_frame=_encode,
        predict_velocity=_predict,
        decode_frame=_decode,
        transformers=(xfm,),
    )


_build_refine_backend = build_krea2_refine_backend


def load_krea2_pipeline(
    model_id_or_path: str,
    *,
    transformer_path: str | None = None,
    torch_dtype: torch.dtype | None = None,
    attention_backend: str = "auto",
    offload_mode: str | None = None,
    attach_hooks: bool = True,
    scheduler: str | None = "res_multistep",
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
    """Load a Krea-2 pipeline with a QuantFunc-accelerated transformer."""
    validate_loader_accel_options(
        step_cache=step_cache,
        block_cache=block_cache,
        sol_config=sol_config,
        quality_enhance=quality_enhance,
        attention_backend=attention_backend,
        step_cache_diff_beta=step_cache_diff_beta,
        vram_budget_mb=vram_budget_mb,
        extra_kwargs=kwargs,
        loader_name="load_krea2_pipeline()",
    )
    validate_loader_refine_options(
        refine_steps=refine_steps,
        refine_step_pct=refine_step_pct,
        refine_step_anchor=refine_step_anchor,
        extra_kwargs=kwargs,
        loader_name="load_krea2_pipeline()",
    )
    if kwargs.get("vae") is not None and vae_path is not None:
        raise ValueError("Cannot pass both 'vae' and 'vae_path' to load_krea2_pipeline().")
    cls = pipeline_cls or import_diffusers_class(
        "diffusers",
        "Krea2Pipeline",
        repo_hint="https://github.com/krea-ai/krea-2",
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
        transformer = QuantFuncKrea2Transformer2DModel.from_pretrained(
            transformer_path or model_id_or_path,
            torch_dtype=torch_dtype,
            attention_backend=attention_backend,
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
            label="Krea-2 VAE",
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
    return attach_pipeline_face_refine(
        pipe,
        build_krea2_refine_backend,
        is_video=False,
        label="Krea2Pipeline",
    )
