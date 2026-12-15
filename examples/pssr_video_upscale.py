"""Example CLI for QuantFunc PSSR dual-mode (fast / quality) video upscaling."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import torch

from quantfunc import export_av_mp4
from quantfunc.pipelines.pssr import load_pssr_pipeline


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="QuantFunc PSSR video super-resolution CLI.")
    parser.add_argument("--base-model", required=True, help="Path to PSSR Base 30L .safetensors.")
    parser.add_argument("--draft-model", default=None, help="Optional PSSR Draft 10L .safetensors (required for quality mode).")
    parser.add_argument("--vae", default=None, help="Optional Wan 2.1 causal video VAE .safetensors.")
    parser.add_argument("--empty-context", default=None, help="Path to empty_prompt_context.safetensors.")
    parser.add_argument("--mode", choices=("fast", "quality"), default="fast")
    parser.add_argument("--scale", type=float, default=2.0, help="Upscale factor: 1.0, 1.5, or 2.0.")
    parser.add_argument("--detail-restore", type=float, default=0.0, help="Detail restoration weight (quality mode only).")
    parser.add_argument("--color-match", choices=("temporal_affine", "none"), default="temporal_affine")
    parser.add_argument("--static-stabilize", type=float, default=0.3)
    parser.add_argument("--attention-backend", default="auto")
    parser.add_argument("--offload-mode", choices=("auto", "resident", "block_offload"), default="auto")
    parser.add_argument("--vram-budget-mb", type=int, default=0)
    parser.add_argument("--devices", default=None, help="Optional comma-separated GPU indices, e.g. '0,1'.")
    parser.add_argument("--fps", type=float, default=24.0)
    parser.add_argument("--frames", type=int, default=33, help="Synthetic demo frame count when running dry smoke.")
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--output", default="pssr_upscaled.mp4")
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    dev_list = [int(x.strip()) for x in args.devices.split(",") if x.strip()] if args.devices else None
    pipe = load_pssr_pipeline(
        args.base_model,
        draft_model_path=args.draft_model,
        vae_path=args.vae,
        empty_context_path=args.empty_context,
        attention_backend=args.attention_backend,
        offload_mode=args.offload_mode,
        vram_budget_mb=args.vram_budget_mb,
        devices=dev_list,
    )
    try:
        demo_frames = torch.zeros((args.frames, args.height, args.width, 3), dtype=torch.float32)
        result = pipe(
            demo_frames,
            mode=args.mode,
            scale=args.scale,
            detail_restore=args.detail_restore,
            color_match=args.color_match,
            static_stabilize=args.static_stabilize,
        )
        export_av_mp4(result.frames, audio=None, output_path=args.output, fps=args.fps)
    finally:
        pipe.close()


if __name__ == "__main__":
    main()
