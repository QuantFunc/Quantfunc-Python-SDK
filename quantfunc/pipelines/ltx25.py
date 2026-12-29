"""LTX-2.5 AV pipeline loader, neural upscaler, scheduler guard, and two-stage helper."""

from __future__ import annotations

import math
import numbers
import os
import warnings
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Any

import torch

from quantfunc.accelerate.hooks import _get_hook_state, attach_session_hooks
from quantfunc.core.cond_select import ConditionSelectConfig
from quantfunc.core.sol import SolConfig
from quantfunc.enhance import (
    CallbackRefineBackend,
    FaceRefineConfig,
    RegionRefineConfig,
    RegionTrackBundle,
    SdkRefineBackend,
)
from quantfunc.models.ltx25 import QuantFuncLTX25Transformer3DModel
from quantfunc.pipelines._common import (
    _callable_accepts_named_kwarg,
    align_canvas_up,
    align_frame_count,
    apply_loader_accel_options,
    apply_loader_cond_select_options,
    apply_loader_refine_options,
    resolve_pipeline_parallel_args,
    apply_optional_face_refine,
    attach_diffusers_edit_ref_pixels_wrapper,
    attach_pipeline_face_refine,
    build_loader_xfm_accel_kwargs,
    finalize_pipeline_load,
    import_diffusers_class,
    infer_module_device_dtype,
    resolve_pipeline_execution_device,
    resolve_refine_prompt_context,
    run_dense_euler_crop_loop,
    validate_face_refine_args,
    validate_loader_accel_options,
    validate_loader_refine_options,
)
from quantfunc.sampling.bundle import LatentBundle
from quantfunc.sampling.lcm import FlowMatchLCMScheduler
from quantfunc.sampling.policy import is_stochastic_scheduler
from quantfunc.sampling.renoise import FlowMatchRenoise
from quantfunc.sampling.res_multistep import (
    FlowMatchResMultistepScheduler,
    _extract_scheduler_config,
    bypass_explicit_sigma_shift,
)
from quantfunc.sampling.runner import StageSpec

LTX25_STAGE1_DISTILLED_SIGMAS: tuple[float, ...] = (
    1.0,
    0.99375,
    0.9875,
    0.98125,
    0.975,
    0.909375,
    0.725,
    0.421875,
    0.0,
)
LTX25_STAGE2_SIGMAS: tuple[float, ...] = (0.909375, 0.725, 0.421875, 0.0)
_DEFAULT_STAGE2_SIGMAS: tuple[float, ...] = LTX25_STAGE2_SIGMAS


class LTX2NeuralLatentUpscaler:
    """Learned 2x video latent upscaler implementing L3 ``LatentUpscaler``.

    Operates in unnormalized latent space matching ``LTX2Pipeline(output_type="latent")``
    and never double-divides ``vae.latents_std`` before Stage-2 ``prepare_latents``.
    Audio latents in ``LatentBundle.audio`` are preserved unchanged.
    """

    def __init__(
        self,
        upsampler: Any,
        *,
        vae: Any | None = None,
        latents_normalized: bool = False,
        adain_factor: float = 0.0,
        tone_map_compression: float = 0.0,
    ) -> None:
        if upsampler is None:
            raise ValueError("upsampler must not be None.")
        self._upsampler = upsampler
        self._vae = vae if vae is not None else getattr(upsampler, "vae", None)
        self.latents_normalized = bool(latents_normalized)
        self.adain_factor = float(adain_factor)
        self.tone_map_compression = float(tone_map_compression)

    def _denormalize_once(self, latents: torch.Tensor) -> torch.Tensor:
        if self._vae is None:
            raise ValueError(
                "latents_normalized=True requires a VAE with latents_mean and latents_std."
            )
        mean = getattr(self._vae, "latents_mean", None)
        std = getattr(self._vae, "latents_std", None)
        if mean is None or std is None:
            raise ValueError("Provided VAE is missing latents_mean or latents_std.")
        vae_cfg = getattr(self._vae, "config", None)
        scaling_factor = float(getattr(vae_cfg, "scaling_factor", 1.0)) if vae_cfg is not None else 1.0
        mean_t = mean.view(1, -1, 1, 1, 1).to(device=latents.device, dtype=latents.dtype)
        std_t = std.view(1, -1, 1, 1, 1).to(device=latents.device, dtype=latents.dtype)
        return latents * std_t / scaling_factor + mean_t

    def __call__(
        self,
        bundle: LatentBundle,
        *,
        target_height: int | None = None,
        target_width: int | None = None,
        **kwargs: Any,
    ) -> LatentBundle:
        del target_height, target_width, kwargs
        video = bundle.video_or_image
        if not isinstance(video, torch.Tensor) or video.ndim != 5:
            raise ValueError(
                "LTX2NeuralLatentUpscaler requires a 5D video latent [B, C, F, H, W], "
                f"got {type(video).__name__} with shape {getattr(video, 'shape', None)}."
            )

        work = self._denormalize_once(video) if self.latents_normalized else video
        orig_dtype = work.dtype

        neural_module = getattr(self._upsampler, "latent_upsampler", self._upsampler)
        mod_dtype = getattr(neural_module, "dtype", None)
        if isinstance(mod_dtype, torch.dtype) and work.dtype != mod_dtype:
            model_in = work.to(dtype=mod_dtype)
        else:
            model_in = work

        with torch.no_grad():
            upsampled = neural_module(model_in)
            if isinstance(upsampled, tuple):
                upsampled = upsampled[0]
            elif hasattr(upsampled, "sample"):
                upsampled = upsampled.sample
            elif hasattr(upsampled, "frames"):
                upsampled = upsampled.frames

        if self.adain_factor != 0.0:
            upsampled = FlowMatchRenoise.adain_filter(upsampled, work, self.adain_factor)
        if self.tone_map_compression > 0.0:
            upsampled = FlowMatchRenoise.tone_map(upsampled, self.tone_map_compression)

        upsampled = upsampled.to(dtype=orig_dtype)
        new_meta = dict(bundle.meta)
        new_meta["latents_normalized"] = False
        return LatentBundle(video_or_image=upsampled, audio=bundle.audio, meta=new_meta)


def _set_config_value(sched: Any, key: str, value: Any) -> bool:
    cfg = getattr(sched, "config", None)
    if cfg is None:
        return False

    has_key = False
    cur_val: Any = None
    if isinstance(cfg, Mapping):
        if key in cfg:
            has_key = True
            cur_val = cfg[key]
    elif hasattr(cfg, key):
        has_key = True
        cur_val = getattr(cfg, key)

    if not has_key or cur_val == value:
        return False

    if callable(getattr(sched, "register_to_config", None)):
        try:
            sched.register_to_config(**{key: value})
            return True
        except Exception:
            pass

    if isinstance(cfg, dict):
        try:
            cfg[key] = value
            return True
        except TypeError:
            pass

    if isinstance(cfg, Mapping):
        updated = dict(cfg)
        updated[key] = value
        if hasattr(sched, "_internal_dict"):
            try:
                sched._internal_dict = type(cfg)(updated)
                return True
            except Exception:
                try:
                    sched._internal_dict = updated
                    return True
                except Exception:
                    pass
        try:
            object.__setattr__(sched, "config", type(cfg)(updated))
            return True
        except Exception:
            object.__setattr__(sched, "config", updated)
            return True

    setattr(cfg, key, value)
    return True


def _has_direct_attr(obj: Any, name: str) -> bool:
    """Return True if ``name`` is a real instance or class attribute (avoiding ``ConfigMixin.__getattr__``)."""
    inst_dict = getattr(obj, "__dict__", None)
    if isinstance(inst_dict, dict) and name in inst_dict:
        return True
    return any(name in cls.__dict__ for cls in type(obj).__mro__)


def ensure_deterministic_scheduler(pipe_or_scheduler: Any) -> Any:
    """Force a deterministic trajectory for LTX-2.5 AV stability.

    Intercepts stochastic scheduler classes (``LCM``/``DDPM``/``Ancestral``/``SDE``),
    ``sampler_mode == "lcm"``, and ``algorithm_type`` containing ``"sde"`` —
    switching or replacing them with deterministic
    ``FlowMatchResMultistepScheduler(sampler_mode="euler")`` while preserving
    runtime ``shift`` and re-attaching session hooks. Also neutralizes
    ``eta``, ``s_churn``, and ``stochastic_sampling``.

    Emits at most one ``UserWarning`` when any non-deterministic setting is changed.
    """
    is_pipe = hasattr(pipe_or_scheduler, "scheduler")
    sched = getattr(pipe_or_scheduler, "scheduler", pipe_or_scheduler)
    if sched is None:
        return None

    changes: list[str] = []

    cls_name = type(sched).__name__
    sampler_mode = getattr(sched, "sampler_mode", None) if _has_direct_attr(sched, "sampler_mode") else None
    is_stoch, stoch_reason = is_stochastic_scheduler(sched)
    needs_replace = is_stoch and stoch_reason.startswith(
        ("class:", "sampler_mode:", "algorithm_type:", "orig_sampler_name:", "invalid_attr:")
    )

    if needs_replace:
        if isinstance(sched, FlowMatchResMultistepScheduler) and not isinstance(
            sched, FlowMatchLCMScheduler
        ):
            sched.sampler_mode = "euler"
            changes.append(f"sampler_mode:{sampler_mode}->euler")
        else:
            try:
                raw_cfg = _extract_scheduler_config(sched)
            except Exception:  # noqa: BLE001 - hostile scheduler.config fails closed to default euler config
                raw_cfg = {}
            new_sched = FlowMatchResMultistepScheduler.from_config(raw_cfg, sampler_mode="euler")

            orig_shift = getattr(sched, "shift", None) if _has_direct_attr(sched, "shift") else None
            if (
                isinstance(orig_shift, int | float)
                and not isinstance(orig_shift, bool)
                and math.isfinite(float(orig_shift))
                and callable(getattr(new_sched, "set_shift", None))
            ):
                cur_shift = getattr(new_sched, "shift", None)
                if cur_shift is None or float(orig_shift) != float(cur_shift):
                    new_sched.set_shift(float(orig_shift))

            if is_pipe:
                hook_state = _get_hook_state(pipe_or_scheduler)
                was_hooked_primary = hook_state is not None and hook_state.primary_scheduler is sched
                pipe_or_scheduler.scheduler = new_sched
                if was_hooked_primary:
                    attach_session_hooks(pipe_or_scheduler)

            sched = new_sched
            changes.append(f"{cls_name}->FlowMatchResMultistepScheduler(euler)")

    for attr_name in ("eta", "s_churn"):
        changed = False
        cur = getattr(sched, attr_name, None) if _has_direct_attr(sched, attr_name) else None
        if isinstance(cur, int | float) and not isinstance(cur, bool) and float(cur) != 0.0:
            setattr(sched, attr_name, 0.0)
            changed = True
        cfg = getattr(sched, "config", None)
        cfg_val = cfg.get(attr_name) if isinstance(cfg, Mapping) else getattr(cfg, attr_name, None)
        if isinstance(cfg_val, int | float) and not isinstance(cfg_val, bool) and float(cfg_val) != 0.0:
            if _set_config_value(sched, attr_name, 0.0):
                changed = True
        if changed:
            changes.append(f"{attr_name}->0.0")

    stoch_changed = False
    if _has_direct_attr(sched, "stochastic_sampling") and bool(getattr(sched, "stochastic_sampling", False)):
        sched.stochastic_sampling = False
        stoch_changed = True
    cfg = getattr(sched, "config", None)
    cfg_stoch = (
        cfg.get("stochastic_sampling", False)
        if isinstance(cfg, Mapping)
        else getattr(cfg, "stochastic_sampling", False)
    )
    if bool(cfg_stoch):
        if _set_config_value(sched, "stochastic_sampling", False):
            stoch_changed = True
    if stoch_changed:
        changes.append("stochastic_sampling->False")

    if changes:
        warnings.warn(
            "Neutralized stochastic scheduler settings for LTX-2.5 audio-video stability: "
            + ", ".join(changes),
            UserWarning,
            stacklevel=2,
        )
    return sched


def _extract_video_audio(output: Any) -> tuple[Any, Any]:
    if isinstance(output, tuple):
        video = output[0] if len(output) >= 1 else None
        audio = output[1] if len(output) >= 2 else None
        return video, audio
    video = getattr(output, "frames", None)
    if video is None:
        video = getattr(output, "latents", output)
    audio = getattr(output, "audio", None)
    return video, audio


def _decode_ltx25_outputs(
    pipe: Any,
    video_latents: torch.Tensor,
    audio_latents: torch.Tensor | None,
    *,
    output_type: str,
    decode_timestep: float = 0.0,
) -> Any:
    if isinstance(decode_timestep, bool) or not isinstance(decode_timestep, numbers.Real):
        raise ValueError(
            f"decode_timestep must be a real finite non-bool number in [0.0, 1.0], got {decode_timestep!r}"
        )
    try:
        dt_val = float(decode_timestep)
    except OverflowError as exc:
        raise ValueError(
            f"decode_timestep must be a real finite non-bool number in [0.0, 1.0], got {decode_timestep!r}"
        ) from exc
    if not math.isfinite(dt_val) or not (0.0 <= dt_val <= 1.0):
        raise ValueError(f"decode_timestep must be in [0.0, 1.0], got {decode_timestep!r}")

    video_out: Any = video_latents
    vae = getattr(pipe, "vae", None)
    if vae is not None and callable(getattr(vae, "decode", None)):
        vae_dtype = getattr(vae, "dtype", None)
        v_in = video_latents.to(dtype=vae_dtype) if isinstance(vae_dtype, torch.dtype) else video_latents
        vae_cfg = getattr(vae, "config", None)
        if vae_cfg is not None and bool(getattr(vae_cfg, "timestep_conditioning", False)):
            ts = torch.full(
                (v_in.shape[0],),
                dt_val,
                device=v_in.device,
                dtype=v_in.dtype,
            )
            decoded_v = vae.decode(v_in, ts, return_dict=False)
        else:
            decoded_v = vae.decode(v_in, return_dict=False)
        video_out = decoded_v[0] if isinstance(decoded_v, tuple) else getattr(decoded_v, "sample", decoded_v)
        video_processor = getattr(pipe, "video_processor", None)
        if video_processor is not None and callable(getattr(video_processor, "postprocess_video", None)):
            video_out = video_processor.postprocess_video(video_out, output_type=output_type)

    audio_out: Any = audio_latents
    audio_vae = getattr(pipe, "audio_vae", None)
    if audio_latents is not None and audio_vae is not None and callable(getattr(audio_vae, "decode", None)):
        avae_dtype = getattr(audio_vae, "dtype", None)
        a_in = audio_latents.to(dtype=avae_dtype) if isinstance(avae_dtype, torch.dtype) else audio_latents
        decoded_mel = audio_vae.decode(a_in, return_dict=False)
        mel = decoded_mel[0] if isinstance(decoded_mel, tuple) else getattr(decoded_mel, "sample", decoded_mel)
        vocoder = getattr(pipe, "vocoder", None)
        audio_out = vocoder(mel) if callable(vocoder) else mel

    return SimpleNamespace(frames=video_out, audio=audio_out)


def _to_diffusers_active_sigmas(sigmas: Sequence[float]) -> tuple[float, ...]:
    """Convert an endpoint or active sigma sequence into Diffusers' ``N``-length active sigmas.

    Strips a single trailing ``0.0`` endpoint when present and verifies every
    active sigma is finite, strictly positive, and strictly decreasing.
    """
    if sigmas is None or isinstance(sigmas, str | bytes | bytearray):
        raise ValueError("sigmas must be a sequence of real numbers.")
    raw = sigmas.detach().cpu().reshape(-1).tolist() if isinstance(sigmas, torch.Tensor) else list(sigmas)
    if not raw:
        raise ValueError("sigmas must not be empty.")
    vals: list[float] = []
    for idx, item in enumerate(raw):
        if isinstance(item, bool) or not isinstance(item, int | float):
            raise ValueError(f"sigmas[{idx}] must be a real number, got {item!r}.")
        fval = float(item)
        if not math.isfinite(fval) or fval < 0.0:
            raise ValueError(f"sigmas[{idx}] must be finite and >= 0, got {item!r}.")
        vals.append(fval)
    active = vals[:-1] if (len(vals) >= 2 and vals[-1] == 0.0) else vals
    if not active:
        raise ValueError("sigmas must contain at least one positive active sigma.")
    for idx, fval in enumerate(active):
        if fval <= 0.0:
            raise ValueError(
                f"Active sigmas must be strictly positive (got sigmas[{idx}]={fval!r})."
            )
    for idx in range(len(active) - 1):
        if not (active[idx] > active[idx + 1]):
            raise ValueError(
                f"Active sigmas must be strictly decreasing, got sigmas[{idx}]={active[idx]} "
                f"<= sigmas[{idx + 1}]={active[idx + 1]}."
            )
    return tuple(active)


def make_ltx25_two_stage_stages(
    *,
    upscaler: Any,
    width: int = 768,
    height: int = 512,
    num_frames: int = 121,
    stage1_steps: int | None = None,
    stage2_steps: int | None = None,
    stage1_sigmas: Sequence[float] | None = None,
    stage2_sigmas: Sequence[float] = _DEFAULT_STAGE2_SIGMAS,
    distilled: bool = False,
    guidance_scale: float | None = None,
    stage2_guidance_scale: float = 1.0,
    freeze_audio_in_stage2: bool = True,
    audio_freeze_mask: torch.Tensor | None = None,
    stage2_quality_enhance: bool = True,
    decode_timestep: float = 0.0,
    output_type: str = "pil",
    face_refine: FaceRefineConfig | RegionRefineConfig | None = None,
    region_track: RegionTrackBundle | Mapping[str, Any] | None = None,
    ref_images: Any = None,
    enhance_lib: Any = None,
) -> list[StageSpec]:
    """Create a 2-stage LTX-2.5 AV schedule with latent-level frozen audio restore and optional face refine.

    Passes active sigmas (trailing ``0.0`` stripped) and wraps calibrated-sigma
    stages in ``bypass_explicit_sigma_shift(pipe.scheduler)`` to avoid
    divide-by-zero, duplicate ``0.0``, and ``mu``/``shift`` double-shifting on
    ``diffusers``. Stage 2 always runs with ``output_type="latent"``, restores
    frozen Stage-1 audio before decoding, and decodes video and audio cleanly.
    """
    _, active_refine_cfg = validate_face_refine_args(
        face_refine,
        region_track,
        output_type=output_type,
        label="make_ltx25_two_stage_stages",
    )
    for name, val in (("stage1_steps", stage1_steps), ("stage2_steps", stage2_steps)):
        if val is not None and (isinstance(val, bool) or not isinstance(val, int) or val <= 0):
            raise ValueError(f"{name} must be a positive integer or None, got {val!r}.")

    eff_stage1_sigmas: tuple[float, ...] | None
    if stage1_sigmas is not None:
        active_s1 = _to_diffusers_active_sigmas(stage1_sigmas)
        if stage1_steps is None:
            eff_stage1_steps = len(active_s1)
        elif stage1_steps != len(active_s1):
            raise ValueError(
                f"stage1_steps ({stage1_steps}) conflicts with active stage1_sigmas length ({len(active_s1)})."
            )
        else:
            eff_stage1_steps = stage1_steps
        eff_stage1_sigmas = active_s1
    elif distilled:
        if stage1_steps is None or stage1_steps == 8:
            eff_stage1_steps = 8
            eff_stage1_sigmas = _to_diffusers_active_sigmas(LTX25_STAGE1_DISTILLED_SIGMAS)
        else:
            eff_stage1_steps = stage1_steps
            eff_stage1_sigmas = None
    else:
        eff_stage1_steps = 20 if stage1_steps is None else stage1_steps
        eff_stage1_sigmas = None

    eff_guidance_scale = (1.0 if distilled else 3.0) if guidance_scale is None else guidance_scale

    active_s2 = _to_diffusers_active_sigmas(stage2_sigmas)
    if stage2_steps is None:
        eff_stage2_steps = len(active_s2)
    elif stage2_steps != len(active_s2):
        raise ValueError(
            f"stage2_steps ({stage2_steps}) conflicts with active stage2_sigmas length ({len(active_s2)})."
        )
    else:
        eff_stage2_steps = stage2_steps

    requested_output_type = output_type

    stage1_adapter = None
    if eff_stage1_sigmas is not None:
        def _stage1_adapter(
            pipe: Any,
            stage: StageSpec,
            bundle: LatentBundle | None,
            call_kwargs: dict[str, Any],
        ) -> Any:
            del stage, bundle
            with bypass_explicit_sigma_shift(getattr(pipe, "scheduler", None)):
                return pipe(**call_kwargs)

        stage1_adapter = _stage1_adapter

    def _stage2_adapter(
        pipe: Any,
        stage: StageSpec,
        bundle: LatentBundle | None,
        call_kwargs: dict[str, Any],
    ) -> Any:
        del stage
        stage1_audio = bundle.audio if bundle is not None else call_kwargs.get("audio_latents")
        latent_kwargs = dict(call_kwargs)
        latent_kwargs["output_type"] = "latent"
        with bypass_explicit_sigma_shift(getattr(pipe, "scheduler", None)):
            raw_out = pipe(**latent_kwargs)

        stage2_video, stage2_audio = _extract_video_audio(raw_out)

        restored_audio = stage2_audio
        if (
            stage1_audio is not None
            and stage2_audio is not None
            and (freeze_audio_in_stage2 or audio_freeze_mask is not None)
        ):
            if audio_freeze_mask is not None:
                mask = audio_freeze_mask
            else:
                mask = torch.zeros(
                    stage2_audio.shape,
                    device=stage2_audio.device,
                    dtype=stage2_audio.dtype,
                )
            restore_fn = getattr(
                getattr(pipe, "transformer", None),
                "restore_frozen_audio",
                QuantFuncLTX25Transformer3DModel.restore_frozen_audio,
            )
            restored_audio = restore_fn(stage2_audio, stage1_audio, mask)

        if requested_output_type == "latent":
            return SimpleNamespace(frames=stage2_video, audio=restored_audio)

        decoded = _decode_ltx25_outputs(
            pipe,
            stage2_video,
            restored_audio,
            output_type=requested_output_type,
            decode_timestep=decode_timestep,
        )
        if active_refine_cfg is not None:
            decoded = apply_optional_face_refine(
                decoded,
                face_refine=face_refine,
                region_track=region_track,
                ref_images=ref_images if ref_images is not None else call_kwargs.get("ref_images"),
                backend_factory=lambda: build_ltx25_refine_backend(
                    pipe,
                    prompt=call_kwargs.get("prompt"),
                    negative_prompt=call_kwargs.get("negative_prompt"),
                    prompt_embeds=call_kwargs.get("prompt_embeds"),
                    negative_prompt_embeds=call_kwargs.get("negative_prompt_embeds"),
                    prompt_attention_mask=call_kwargs.get("prompt_attention_mask"),
                    negative_prompt_attention_mask=call_kwargs.get("negative_prompt_attention_mask"),
                    frame_rate=call_kwargs.get("frame_rate"),
                    do_cfg=(float(active_refine_cfg.cfg) > 1.0),
                    _skip_prompt_encode=(
                        active_refine_cfg.steps <= 0 or active_refine_cfg.denoise <= 0.0
                    ),
                ),
                lib=enhance_lib,
                is_video=True,
                label="LTX25TwoStage",
            )
        return decoded

    stage1 = StageSpec(
        name="base",
        width=width,
        height=height,
        num_frames=num_frames,
        num_inference_steps=eff_stage1_steps,
        sigmas=eff_stage1_sigmas,
        guidance_scale=eff_guidance_scale,
        stage_call_adapter=stage1_adapter,
        output_type="latent",
    )
    stage2 = StageSpec(
        name="upscale_refine",
        width=width * 2,
        height=height * 2,
        num_frames=num_frames,
        num_inference_steps=eff_stage2_steps,
        sigmas=active_s2,
        guidance_scale=stage2_guidance_scale,
        upscaler=upscaler,
        stage_call_adapter=_stage2_adapter,
        transformer_overrides={"quality_enhance": True} if stage2_quality_enhance else None,
        output_type=requested_output_type,
    )
    return [stage1, stage2]


def load_ltx25_pipeline(
    model_id_or_path: str,
    *,
    transformer_path: str | None = None,
    connectors_path: str | None = None,
    vae_path: str | os.PathLike[str] | None = None,
    audio_vae_path: str | os.PathLike[str] | None = None,
    vae_dtype: torch.dtype | str | None = None,
    torch_dtype: torch.dtype | None = None,
    attention_backend: str = "auto",
    offload_mode: str | None = None,
    attach_hooks: bool = True,
    deterministic_scheduler: bool = True,
    scheduler: str | None = "res_multistep",
    refs_speedup: bool = False,
    condition_select: ConditionSelectConfig | Mapping[str, Any] | None = None,
    parallel: Any = None,
    devices: int | Sequence[int] | str | None = None,
    license_path: str | os.PathLike[str] | None = None,
    refine_steps: int | None = None,
    refine_step_pct: float | None = None,
    refine_step_anchor: str | None = None,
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
    **kwargs: Any,
) -> Any:
    """Load an LTX-2.5 AV pipeline with a QuantFunc-accelerated transformer and optional FastVAE(s)."""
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
        loader_name="load_ltx25_pipeline()",
    )
    validate_loader_refine_options(
        refine_steps=refine_steps,
        refine_step_pct=refine_step_pct,
        refine_step_anchor=refine_step_anchor,
        extra_kwargs=kwargs,
        loader_name="load_ltx25_pipeline()",
    )
    if kwargs.get("vae") is not None and vae_path is not None:
        raise ValueError("Cannot pass both 'vae' and 'vae_path' to load_ltx25_pipeline().")
    if kwargs.get("audio_vae") is not None and audio_vae_path is not None:
        raise ValueError("Cannot pass both 'audio_vae' and 'audio_vae_path' to load_ltx25_pipeline().")
    eff_parallel, eff_devices = resolve_pipeline_parallel_args(parallel, devices, gpu_devices)
    cls = pipeline_cls or import_diffusers_class(
        "diffusers",
        "LTX2Pipeline",
        repo_hint="diffusers>=0.37 or diffusers@main",
    )

    transformer = kwargs.pop("transformer", None)
    if transformer is None:
        xfm_kwargs: dict[str, Any] = {
            "torch_dtype": torch_dtype,
            "attention_backend": attention_backend,
            "refs_speedup": refs_speedup,
            "condition_select": condition_select,
            "parallel": eff_parallel,
            "devices": eff_devices,
            "license_path": license_path,
            "refine_steps": refine_steps,
            "refine_step_pct": refine_step_pct,
            "refine_step_anchor": refine_step_anchor,
            "weight_bit_mode": weight_bit_mode,
            "prefix_2x": prefix_2x,
            "cuda_graph_mode": cuda_graph_mode,
        }
        xfm_kwargs.update(
            build_loader_xfm_accel_kwargs(
                vram_budget_mb=vram_budget_mb,
                step_cache_diff_beta=step_cache_diff_beta,
                step_cache=step_cache,
                block_cache=block_cache,
                sol_config=sol_config,
                quality_enhance=quality_enhance,
            )
        )
        if connectors_path is not None:
            xfm_kwargs["connectors_path"] = connectors_path
        transformer = QuantFuncLTX25Transformer3DModel.from_pretrained(
            transformer_path or model_id_or_path,
            **xfm_kwargs,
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
        from quantfunc.models.vae import load_vae  # noqa: PLC0415

        pipe_kwargs["vae"] = load_vae(
            vae_path,
            torch_dtype=vae_dtype if vae_dtype is not None else torch_dtype,
            parallel=eff_parallel,
            devices=eff_devices,
            license_path=license_path,
            vram_budget_mb=vram_budget_mb,
        )
    if audio_vae_path is not None:
        from quantfunc.models.vae import load_vae  # noqa: PLC0415

        pipe_kwargs["audio_vae"] = load_vae(
            audio_vae_path,
            torch_dtype=vae_dtype if vae_dtype is not None else torch_dtype,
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
    if deterministic_scheduler:
        ensure_deterministic_scheduler(pipe)
    pipe = attach_pipeline_face_refine(
        pipe,
        build_ltx25_refine_backend,
        is_video=True,
        label="LTX25Pipeline",
    )
    return attach_diffusers_edit_ref_pixels_wrapper(
        pipe,
        label="LTX25Pipeline",
        allow_video_5d=True,
    )


def _resolve_ltx25_audio_packed_channels(xfm: Any) -> int:
    """Resolve LTX-2.5 packed audio channel width (last dim of ``[B, La, packed_ch]``)."""
    fn = getattr(xfm, "_audio_packed_channels", None)
    if callable(fn):
        try:
            val = int(fn())
            if val > 0:
                return val
        except Exception:  # noqa: BLE001
            pass
    xfm_cfg = getattr(xfm, "config", None)
    for key in ("audio_in_channels", "audio_out_channels"):
        raw = (
            (xfm_cfg.get(key) if isinstance(xfm_cfg, Mapping) else getattr(xfm_cfg, key, None))
            if xfm_cfg is not None
            else None
        )
        if raw is not None and int(raw) > 0:
            return int(raw)
    raw_attr = getattr(xfm, "audio_in_channels", None)
    if raw_attr is not None and int(raw_attr) > 0:
        return int(raw_attr)
    if isinstance(xfm_cfg, Mapping):
        ch = xfm_cfg.get("audio_latent_channels")
        mel = xfm_cfg.get("audio_mel_bins")
    elif xfm_cfg is not None:
        ch = getattr(xfm_cfg, "audio_latent_channels", None)
        mel = getattr(xfm_cfg, "audio_mel_bins", None)
    else:
        ch = mel = None
    if ch is not None and mel is not None and int(ch) > 0 and int(mel) > 0:
        return int(ch) * int(mel)
    return 0


def build_ltx25_refine_backend(
    pipe: Any,
    *,
    prompt: Any = None,
    negative_prompt: Any = None,
    prompt_embeds: torch.Tensor | None = None,
    negative_prompt_embeds: torch.Tensor | None = None,
    prompt_attention_mask: torch.Tensor | None = None,
    negative_prompt_attention_mask: torch.Tensor | None = None,
    frame_rate: float | None = None,
    **extra: Any,
) -> SdkRefineBackend:
    """Build a model-family ``SdkRefineBackend`` for LTX-2.5 AV pipelines.

    - Aligns crop canvas upward to 32px and frame counts to ``8k + 1``.
    - Forces dense isolation during crop sampling and restores in ``finally``.
    - Synthesizes compliant ``[B, La, packed_ch]`` silent placeholder audio latents and discards them after sampling.
    - Preserves ``frame_rate`` / ``fps`` and strips full-frame guidance conditioning keys.
    """
    vae = getattr(pipe, "vae", None)
    xfm = getattr(pipe, "transformer", None)
    if vae is None or xfm is None:
        raise ValueError("LTX-2.5 refine backend requires pipe.vae and pipe.transformer.")

    resolved_ctx = resolve_refine_prompt_context(
        pipe,
        prompt=prompt,
        negative_prompt=negative_prompt,
        prompt_embeds=prompt_embeds,
        negative_prompt_embeds=negative_prompt_embeds,
        prompt_attention_mask=prompt_attention_mask,
        negative_prompt_attention_mask=negative_prompt_attention_mask,
        do_cfg=bool(extra.get("do_cfg", False)),
        skip_encode=bool(extra.get("_skip_prompt_encode", False)),
    )
    eff_prompt_embeds = resolved_ctx["prompt_embeds"]
    eff_neg_embeds = resolved_ctx["negative_prompt_embeds"]
    eff_pos_mask = resolved_ctx["prompt_attention_mask"]
    eff_neg_mask = resolved_ctx["negative_prompt_attention_mask"]

    def _align_canvas(canvas_size: int, num_frames: int) -> tuple[int, int, int]:
        hw = align_canvas_up(canvas_size, 32)
        return hw, hw, align_frame_count(num_frames, 8)

    def _encode_crops(crops_nhwc_f32: Any) -> torch.Tensor:
        import numpy as np  # noqa: PLC0415

        arr = np.ascontiguousarray(crops_nhwc_f32, dtype=np.float32)
        vid = torch.from_numpy(arr).permute(3, 0, 1, 2).unsqueeze(0) * 2.0 - 1.0
        vae_dev, vae_dtype = infer_module_device_dtype(vae)
        if vae_dev is not None:
            vid = vid.to(device=vae_dev)
        if vae_dtype is not None:
            vid = vid.to(dtype=vae_dtype)
        with torch.no_grad():
            enc = vae.encode(vid)
            if hasattr(enc, "latent_dist"):
                lat = enc.latent_dist.mode() if callable(getattr(enc.latent_dist, "mode", None)) else enc.latent_dist.sample()
            elif hasattr(enc, "latents"):
                lat = enc.latents
            elif isinstance(enc, tuple):
                lat = enc[0]
            else:
                lat = enc
            mean = getattr(vae, "latents_mean", None)
            std = getattr(vae, "latents_std", None)
            if torch.is_tensor(mean) and torch.is_tensor(std) and lat.ndim == 5:
                ch = int(lat.shape[1])
                lat = (lat - mean.view(1, ch, 1, 1, 1).to(device=lat.device, dtype=lat.dtype)) / std.view(
                    1, ch, 1, 1, 1
                ).to(device=lat.device, dtype=lat.dtype)
            return lat

    def _sample_crops(
        latent: torch.Tensor,
        *,
        steps: int,
        denoise: float,
        seed: int,
        cfg: float,
        anchor_crop: Any = None,
        latent_frame_offset: int = 0,
        refine_mode: str = "auto",
        sample_sigmas: Sequence[float] | None = None,
        repaint_mask: Any = None,
    ) -> torch.Tensor:
        _ = anchor_crop
        dev = resolve_pipeline_execution_device(xfm, latents=latent, prompt_embeds=eff_prompt_embeds)
        act_dtype = xfm.dtype if getattr(xfm, "dtype", None) in (torch.float16, torch.bfloat16, torch.float32) else latent.dtype
        lat = latent.to(device=dev, dtype=act_dtype)
        pos_ctx = eff_prompt_embeds.to(device=dev, dtype=act_dtype) if torch.is_tensor(eff_prompt_embeds) else None
        neg_ctx = eff_neg_embeds.to(device=dev, dtype=act_dtype) if torch.is_tensor(eff_neg_embeds) else None
        pos_mask = eff_pos_mask.to(device=dev) if torch.is_tensor(eff_pos_mask) else None
        neg_mask = eff_neg_mask.to(device=dev) if torch.is_tensor(eff_neg_mask) else None
        do_cfg = float(cfg) > 1.0 and neg_ctx is not None

        packed_ch = _resolve_ltx25_audio_packed_channels(xfm)
        placeholder_audio: torch.Tensor | None = None
        if packed_ch > 0:
            lat_t = int(lat.shape[2]) if lat.ndim == 5 else 1
            placeholder_audio = torch.zeros((int(lat.shape[0]), max(1, lat_t), packed_ch), device=dev, dtype=act_dtype)

        accepts_fps = _callable_accepts_named_kwarg(xfm, "fps")

        def _invoke(x_cur: torch.Tensor, sigma: float, ctx: torch.Tensor | None, mask: torch.Tensor | None) -> torch.Tensor:
            kw: dict[str, Any] = {
                "timestep": torch.tensor([sigma], device=dev, dtype=torch.float32),
                "return_dict": True,
            }
            if ctx is not None:
                kw["encoder_hidden_states"] = ctx
            if mask is not None:
                kw["encoder_attention_mask"] = mask
            if frame_rate is not None:
                kw["frame_rate"] = float(frame_rate)
                if accepts_fps:
                    kw["fps"] = float(frame_rate)
            if placeholder_audio is not None:
                kw["audio_hidden_states"] = placeholder_audio
            try:
                out = xfm(x_cur, **kw)
            except TypeError:
                kw.pop("frame_rate", None)
                kw.pop("fps", None)
                try:
                    out = xfm(x_cur, **kw)
                except TypeError:
                    kw.pop("audio_hidden_states", None)
                    kw.pop("encoder_attention_mask", None)
                    out = xfm(x_cur, **kw)
            if hasattr(out, "sample"):
                return out.sample
            if isinstance(out, tuple):
                return out[0]
            return out

        def _predict(x_cur: torch.Tensor, sigma: float, _idx: int, _total: int) -> torch.Tensor:
            if do_cfg:
                pos_v = _invoke(x_cur, sigma, pos_ctx, pos_mask)
                neg_v = _invoke(x_cur, sigma, neg_ctx, neg_mask)
                return neg_v + float(cfg) * (pos_v - neg_v)
            return _invoke(x_cur, sigma, pos_ctx, pos_mask)

        return run_dense_euler_crop_loop(
            lat,
            predict_velocity=_predict,
            steps=steps,
            denoise=denoise,
            seed=seed,
            sigmas=sample_sigmas,
            transformers=(xfm,),
            latent_frame_offset=int(latent_frame_offset),
            refine_mode=refine_mode,
            repaint_mask=repaint_mask,
        )

    def _decode_crops(refined_latent: torch.Tensor, num_frames: int) -> Any:
        import numpy as np  # noqa: PLC0415

        vae_dev, vae_dtype = infer_module_device_dtype(vae)
        z = refined_latent
        if vae_dev is not None:
            z = z.to(device=vae_dev)
        if vae_dtype is not None:
            z = z.to(dtype=vae_dtype)
        with torch.no_grad():
            mean = getattr(vae, "latents_mean", None)
            std = getattr(vae, "latents_std", None)
            if torch.is_tensor(mean) and torch.is_tensor(std) and z.ndim == 5:
                ch = int(z.shape[1])
                z = z * std.view(1, ch, 1, 1, 1).to(device=z.device, dtype=z.dtype) + mean.view(
                    1, ch, 1, 1, 1
                ).to(device=z.device, dtype=z.dtype)
            dec = vae.decode(z)
            vid = dec.sample if hasattr(dec, "sample") else (dec[0] if isinstance(dec, tuple) else dec)
        vid_01 = (vid.detach().float() * 0.5 + 0.5).clamp(0.0, 1.0)
        if vid_01.ndim == 5:
            vid_01 = vid_01[0].permute(1, 2, 3, 0)
        elif vid_01.ndim == 4:
            vid_01 = vid_01.permute(0, 2, 3, 1)
        return np.ascontiguousarray(vid_01.cpu().numpy(), dtype=np.float32)[: int(num_frames)]

    return CallbackRefineBackend(
        align_canvas=_align_canvas,
        encode_crops=_encode_crops,
        sample_crops=_sample_crops,
        decode_crops=_decode_crops,
        temporal_chunk_spec=(8, 1, 1),
        spatial_compression=32,
    )


_build_refine_backend = build_ltx25_refine_backend
