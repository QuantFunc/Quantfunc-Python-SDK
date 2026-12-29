"""Example CLI for QuantFunc Kandinsky 6.0 Video SR 2.0 upscaling with optional audio preservation."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import torch

from quantfunc import export_av_mp4, load_kandinsky_vsr_pipeline
from quantfunc.pipelines.kandinsky_sr import compute_effective_output_fps


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="QuantFunc Kandinsky 6.0 Video SR 2.0 CLI.")
    parser.add_argument("--dit-path", required=True, help="Path to Kandinsky 6.0 VSR 2.0 DiT .safetensors.")
    parser.add_argument("--vae-path", required=True, help="Path to KVAE-3D 64ch video VAE .safetensors.")
    parser.add_argument(
        "--latent-upscaler-path",
        default=None,
        help="Optional Kandinsky3D latent upscaler .safetensors (omit for Pixel Route).",
    )
    parser.add_argument("--scale", choices=("2x", "2.25x", "4x"), default="2x")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=2, help="Denoising steps (Distilled locks to 2).")
    parser.add_argument("--fps", type=float, default=24.0)
    parser.add_argument("--target-resolution", choices=("none", "hd", "fullhd", "2k", "4k"), default="none")
    parser.add_argument("--overlap", type=float, default=0.2)
    parser.add_argument("--window-frames", type=int, default=121)
    parser.add_argument("--window-overlap", type=int, default=16)
    parser.add_argument("--stitch-mode", choices=("pixels", "latent"), default="pixels")
    parser.add_argument("--attention-backend", default="auto")
    parser.add_argument("--offload-mode", choices=("auto", "resident", "block_offload"), default="auto")
    parser.add_argument("--vram-budget-mb", type=int, default=0)
    parser.add_argument("--devices", default=None, help="Optional comma-separated GPU indices, e.g. '0,1'.")
    parser.add_argument("--input", default=None, help="Optional input video MP4 path.")
    parser.add_argument("--no-audio", action="store_true", help="Drop audio track when upscaling a video file.")
    parser.add_argument("--frames", type=int, default=9, help="Synthetic demo frame count when no --input is given.")
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--output", default="kandinsky_vsr_upscaled.mp4")
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    dev_list = [int(x.strip()) for x in args.devices.split(",") if x.strip()] if args.devices else None
    pipe = load_kandinsky_vsr_pipeline(
        args.dit_path,
        args.vae_path,
        latent_upscaler_path=args.latent_upscaler_path,
        attention_backend=args.attention_backend,
        offload_mode=args.offload_mode,
        vram_budget_mb=args.vram_budget_mb,
        devices=dev_list,
    )
    try:
        if args.input:
            pipe.upscale_video(
                args.input,
                args.output,
                preserve_audio=not args.no_audio,
                scale=args.scale,
                seed=args.seed,
                num_inference_steps=args.steps,
                target_resolution=args.target_resolution,
                overlap=args.overlap,
                window_frames=args.window_frames,
                window_overlap=args.window_overlap,
                stitch_mode=args.stitch_mode,
            )
        else:
            demo_frames = torch.zeros((args.frames, args.height, args.width, 3), dtype=torch.float32)
            out = pipe(
                demo_frames,
                scale=args.scale,
                seed=args.seed,
                num_inference_steps=args.steps,
                frame_rate=args.fps,
                target_resolution=args.target_resolution,
                overlap=args.overlap,
                window_frames=args.window_frames,
                window_overlap=args.window_overlap,
                stitch_mode=args.stitch_mode,
            )
            out_fps = float(
                compute_effective_output_fps(
                    args.fps,
                    pipe.vsr_config.get("target_fps", 24.0),
                )
            )
            export_av_mp4(
                out[..., :3],
                audio=None,
                output_path=args.output,
                fps=out_fps,
            )
    finally:
        pipe.close()


if __name__ == "__main__":
    main()
