"""Ideogram 4.6 dev text-to-image example using the QuantFunc native pipeline."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import torch

from quantfunc.pipelines.ideogram46 import (
    IDEOGRAM46_DEFAULT_ALPHA,
    IDEOGRAM46_DEFAULT_MU,
    IDEOGRAM46_DEFAULT_STD,
    IDEOGRAM46_DEFAULT_STEPS,
    load_ideogram46_pipeline,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ideogram 4.6 dev text-to-image generation example.")
    parser.add_argument("--transformer", required=True, help="Path to Ideogram 4.6 dev .safetensors checkpoint.")
    parser.add_argument(
        "--model-id",
        default=None,
        help="Optional base repo/directory containing tokenizer, text_encoder, and Flux2 VAE.",
    )
    parser.add_argument("--vae", default=None, help="Optional Flux2 128-ch VAE path or directory.")
    parser.add_argument("--prompt", default="A crisp typographic exhibition poster reading 'OPEN STUDIO 2026'")
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=IDEOGRAM46_DEFAULT_STEPS)
    parser.add_argument("--mu", type=float, default=IDEOGRAM46_DEFAULT_MU)
    parser.add_argument("--std", type=float, default=IDEOGRAM46_DEFAULT_STD)
    parser.add_argument("--alpha", type=float, default=IDEOGRAM46_DEFAULT_ALPHA)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="ideogram46_t2i.png")
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    pipe = load_ideogram46_pipeline(
        args.model_id,
        transformer_path=args.transformer,
        vae_path=args.vae,
        torch_dtype=torch.bfloat16,
    )
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    result = pipe(
        prompt=args.prompt,
        width=args.width,
        height=args.height,
        num_inference_steps=args.steps,
        mu=args.mu,
        std=args.std,
        alpha=args.alpha,
        generator=generator,
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.images[0].save(out_path)
    print(f"Saved image to {out_path}")


if __name__ == "__main__":
    main()
