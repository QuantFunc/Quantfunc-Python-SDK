"""Z-Image (Turbo / Base) text-to-image example using the QuantFunc native pipeline."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import torch

from quantfunc.pipelines.zimage import (
    ZIMAGE_DEFAULT_SHIFT,
    ZIMAGE_TURBO_DEFAULT_GUIDANCE_SCALE,
    ZIMAGE_TURBO_DEFAULT_STEPS,
    load_zimage_pipeline,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Z-Image text-to-image generation example.")
    parser.add_argument("--transformer", required=True, help="Path to Z-Image .safetensors checkpoint.")
    parser.add_argument(
        "--model-id",
        default=None,
        help="Optional base repo/directory containing tokenizer, text_encoder, and Flux VAE.",
    )
    parser.add_argument("--vae", default=None, help="Optional Flux 16-ch VAE path or directory.")
    parser.add_argument("--prompt", default="A sunlit ceramic workshop with fine porcelain glaze details")
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=ZIMAGE_TURBO_DEFAULT_STEPS)
    parser.add_argument("--guidance-scale", type=float, default=ZIMAGE_TURBO_DEFAULT_GUIDANCE_SCALE)
    parser.add_argument("--shift", type=float, default=ZIMAGE_DEFAULT_SHIFT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="zimage_t2i.png")
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    pipe = load_zimage_pipeline(
        args.model_id,
        transformer_path=args.transformer,
        vae_path=args.vae,
        torch_dtype=torch.bfloat16,
        shift=args.shift,
    )
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    result = pipe(
        prompt=args.prompt,
        width=args.width,
        height=args.height,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance_scale,
        shift=args.shift,
        generator=generator,
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.images[0].save(out_path)
    print(f"Saved image to {out_path}")


if __name__ == "__main__":
    main()
