"""Example CLI for Open-H3-Regenerate (2K / -IC / Native 4K) audio-video refinement."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import torch

from quantfunc import load_minimax_h3_pipeline
from quantfunc.pipelines.openh3_regenerate import load_openh3_regenerate_pipeline


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Open-H3-Regenerate 2K / -IC / Native 4K CLI.")
    parser.add_argument("--transformer", required=True, help="Path to MiniMax-H3 .safetensors.")
    parser.add_argument("--vae", default=None, help="Path to fast_h3_vae_v2_24l.safetensors.")
    parser.add_argument("--variant", choices=("regenerate_2k", "regenerate_2k_ic"), default="regenerate_2k_ic")
    parser.add_argument("--resolution", choices=("1080p", "2k", "4k", "4k_dci"), default="4k")
    parser.add_argument("--refine-steps", type=int, default=3)
    parser.add_argument("--upscale-model", default=None, help="Path to minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors.")
    parser.add_argument("--sharp-model", default=None, help="Optional auxiliary detail branch weights (.safetensors).")
    parser.add_argument("--sharp-curve", default=None, help="Optional sharp/lms_curve.bin.")
    parser.add_argument("--silence-audio", default=None, help="Optional assets/silence_audio_124f.safetensors.")
    parser.add_argument("--sharp-strength", type=float, default=1.0)
    parser.add_argument("--upscale-method", choices=("bilinear", "bicubic", "area", "bislerp"), default="bilinear")
    parser.add_argument("--freeze-clean-audio", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--video-cond-noise-aug", type=float, default=0.999)
    parser.add_argument("--hyperflow-endpoint-mode", choices=("auto", "on", "off"), default="auto")
    parser.add_argument("--devices", default=None, help="Optional comma-separated GPU indices, e.g. '0,1'.")
    parser.add_argument("--strategy", default="auto", choices=("auto", "stage_split", "ulysses_sp", "cfg_parallel"))
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    dev_list = [int(x.strip()) for x in args.devices.split(",") if x.strip()] if args.devices else None
    par_cfg = {"devices": dev_list, "strategy": args.strategy} if dev_list else None
    base_pipe = load_minimax_h3_pipeline(args.transformer, vae_path=args.vae)
    regen = load_openh3_regenerate_pipeline(
        transformer=getattr(base_pipe, "transformer", None),
        vae=getattr(base_pipe, "vae", None),
        variant=args.variant,
        upscale_model_path=args.upscale_model,
        sharp_model_path=args.sharp_model,
        sharp_curve_path=args.sharp_curve,
        silence_audio_path=args.silence_audio,
        parallel=par_cfg,
    )
    draft_latents = torch.zeros((1, 24, 37, 48, 84), dtype=torch.float32)
    out = regen(
        draft_latents,
        target_resolution=args.resolution,
        refine_steps=args.refine_steps,
        upscale_method=args.upscale_method,
        sharp_strength=args.sharp_strength,
        freeze_clean_audio=args.freeze_clean_audio,
        video_cond_noise_aug=args.video_cond_noise_aug,
        hyperflow_endpoint_mode=args.hyperflow_endpoint_mode,
    )
    _ = out.latents.shape


if __name__ == "__main__":
    main()
