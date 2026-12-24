"""LTX-2.5 audio-video two-stage generation with 2x neural latent upscaling.

Demonstrates ``load_ltx25_pipeline(..., deterministic_scheduler=True)``
(which invokes ``ensure_deterministic_scheduler`` automatically), default
``res_multistep`` alignment, block/step caching, Sol profile configuration
(``--sol-profile``, defaulting to ``fast``), ``LTX2NeuralLatentUpscaler``,
Stage-2 latent-level frozen audio restoration, and native 24 kHz AV MP4 export
via ``export_av_mp4``.
"""

from __future__ import annotations

import argparse
import os
import warnings
from collections.abc import Sequence
from pathlib import Path

import torch

from quantfunc import (
    LTX2NeuralLatentUpscaler,
    MultiStageRunner,
    QuantFuncLTX25Transformer3DModel,
    SolConfig,
    apply_cache_on_pipe,
    apply_sol_on_pipe,
    enable_offload,
    export_av_mp4,
    load_ltx25_pipeline,
    make_ltx25_two_stage_stages,
    resolve_video_resolution,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LTX-2.5 AV two-stage generation example.")
    parser.add_argument("--model-id", default="Lightricks/LTX-2.5")
    parser.add_argument("--transformer", required=True, help="Path to QuantFunc LTX-2.5 .safetensors.")
    parser.add_argument("--upscaler-id", required=True, help="Repo or path for LTX-2 latent upsampler.")
    parser.add_argument("--connectors", default=None, help="Optional connectors .safetensors path.")
    parser.add_argument("--prompt", default="ocean waves crashing against rocky cliffs at dusk")
    parser.add_argument(
        "--resolution",
        choices=("320p", "480p", "720p", "768p", "1080p"),
        default=None,
        help="Optional resolution tier (computes Stage-1 size for 2x upscaling when --width/--height are omitted).",
    )
    parser.add_argument("--aspect-ratio", default="16:9", help="Target aspect ratio when --resolution is given.")
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--num-frames", type=int, default=121)
    parser.add_argument("--stage1-steps", type=int, default=None, help="Stage-1 steps (defaults to 8 with --distilled, else 20).")
    parser.add_argument("--stage2-steps", type=int, default=3)
    parser.add_argument(
        "--distilled",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use distilled 8-step LTX-2.5 Stage-1 sigmas and CFG=1.0 (auto-detected from --transformer filename when omitted).",
    )
    parser.add_argument("--block-cache", type=float, default=0.05)
    parser.add_argument("--step-cache", type=float, default=0.0)
    parser.add_argument(
        "--sol-profile",
        choices=("off", "balanced", "quality", "fast"),
        default="fast",
        help="Sparse attention profile (default: fast).",
    )
    parser.add_argument(
        "--sol-tau",
        type=float,
        default=None,
        help="Deprecated legacy v1 Sol ratio; use --sol-profile instead.",
    )
    parser.add_argument("--attention-backend", default="auto", help="Attention backend (auto, int8, i4xi8, int4, fp16).")
    parser.add_argument("--sampler", choices=("res_multistep", "euler"), default="res_multistep")
    parser.add_argument("--fps", type=float, default=24.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--offload", choices=("none", "model", "low_vram"), default="model")
    parser.add_argument("--output", default="ltx25_two_stage.mp4")

    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.distilled is None:
        args.distilled = "distilled" in os.path.basename(args.transformer).lower()
    else:
        args.distilled = bool(args.distilled)
    if args.sol_tau is not None:
        warnings.warn(
            "--sol-tau is deprecated; use --sol-profile instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        args._sol_tau_warned = True
    return args


def main() -> None:
    from diffusers import LTX2LatentUpsamplePipeline

    args = parse_args()
    api_key = os.environ.get("QUANTFUNC_API_KEY")

    resolution = getattr(args, "resolution", None)
    if resolution is not None:
        vr = resolve_video_resolution(
            resolution,
            getattr(args, "aspect_ratio", "16:9") or "16:9",
            upscale_factor=2.0,
        )
        width, height = vr.stage1_width, vr.stage1_height
    else:
        width, height = int(args.width), int(args.height)

    transformer = QuantFuncLTX25Transformer3DModel.from_pretrained(
        args.transformer,
        connectors_path=args.connectors,
        torch_dtype=torch.bfloat16,
        attention_backend=getattr(args, "attention_backend", "auto"),
        api_key=api_key,
    )
    pipe = load_ltx25_pipeline(
        args.model_id,
        transformer=transformer,
        torch_dtype=torch.bfloat16,
        # deterministic_scheduler=True invokes ensure_deterministic_scheduler(pipe) once automatically.
        deterministic_scheduler=True,
        scheduler=getattr(args, "sampler", "res_multistep"),
        attach_hooks=True,
    )
    apply_cache_on_pipe(pipe, block_cache=args.block_cache, step_cache=args.step_cache)

    legacy_tau = getattr(args, "sol_tau", None)
    if legacy_tau is not None:
        if not getattr(args, "_sol_tau_warned", False):
            warnings.warn(
                "--sol-tau is deprecated; use --sol-profile instead.",
                DeprecationWarning,
                stacklevel=2,
            )
        sol_cfg = SolConfig.from_legacy(legacy_tau)
    else:
        sol_cfg = SolConfig.from_profile(getattr(args, "sol_profile", "fast"))
    apply_sol_on_pipe(pipe, sol_cfg)

    if args.offload != "none":
        enable_offload(pipe, mode=args.offload)

    upsample_pipe = LTX2LatentUpsamplePipeline.from_pretrained(
        args.upscaler_id,
        vae=pipe.vae,
        torch_dtype=torch.bfloat16,
    )
    upscaler = LTX2NeuralLatentUpscaler(upsample_pipe, vae=pipe.vae, latents_normalized=False)

    stages = make_ltx25_two_stage_stages(
        upscaler=upscaler,
        width=width,
        height=height,
        num_frames=args.num_frames,
        stage1_steps=getattr(args, "stage1_steps", None),
        stage2_steps=args.stage2_steps,
        distilled=bool(getattr(args, "distilled", False)),
        freeze_audio_in_stage2=True,
        output_type="pil",
    )
    runner = MultiStageRunner(stages)
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    result = runner.run(pipe, prompt=args.prompt, generator=generator)

    frames = getattr(result, "frames", None)
    if frames is None:
        frames = getattr(result, "videos", getattr(result, "images", result))
    audio = getattr(result, "audio", None)
    vocoder = getattr(pipe, "vocoder", None)
    audio_sr = int(getattr(vocoder, "output_sampling_rate", None) or 24000)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    export_av_mp4(
        frames,
        audio=audio,
        output_path=out_path,
        fps=float(getattr(args, "fps", 24.0)),
        audio_sample_rate=audio_sr,
    )
    print(f"Saved LTX-2.5 video to {out_path} (audio tensor present: {audio is not None})")


if __name__ == "__main__":
    main()
