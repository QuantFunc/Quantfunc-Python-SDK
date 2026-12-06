"""MiniMax-H3-Image T2I and reference-guided image editing example (zero API key, PDD Euler)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import torch

from quantfunc import load_minimax_h3_image_pipeline


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MiniMax-H3-Image PDD text-to-image / edit example.")
    parser.add_argument("--transformer", required=True, help="Path or repo ID for QuantFunc MiniMax-H3-Image.")
    parser.add_argument("--vae", default=None, help="Optional path to QuantFunc MiniMax-H3 VAE .safetensors.")
    parser.add_argument("--model-id", default=None, help="Optional HuggingFace repo or bundle directory for text encoder.")
    parser.add_argument("--prompt", default="a botanical glasshouse illuminated by warm morning sunlight")
    parser.add_argument("--image", nargs="*", default=None, help="Optional reference image path(s) for editing.")
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=6, help="Denoising steps (default 6 for PDD checkpoints).")
    parser.add_argument("--guidance-scale", type=float, default=1.0)
    parser.add_argument("--attention-backend", default="auto")
    parser.add_argument("--offload", choices=("none", "model", "low_vram"), default="none")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="minimax_h3_image.png")
    return parser.parse_args(list(argv) if argv is not None else None)


def main() -> None:
    args = parse_args()
    pipe = load_minimax_h3_image_pipeline(
        args.model_id or args.transformer,
        transformer_path=args.transformer,
        vae_path=args.vae,
        torch_dtype=torch.bfloat16,
        attention_backend=args.attention_backend,
        offload_mode=None if args.offload == "none" else args.offload,
        attach_hooks=True,
    )

    result = pipe(
        prompt=args.prompt,
        image=args.image if args.image else None,
        width=args.width,
        height=args.height,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance_scale,
        generator=torch.Generator(device="cpu").manual_seed(args.seed),
        output_type="pil",
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.images[0].save(out_path)
    print(f"Saved MiniMax-H3-Image output to {out_path}")


if __name__ == "__main__":
    main()
