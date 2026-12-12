"""FIBO 2.0 Dev text-to-image example using the QuantFunc native pipeline."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import torch

from quantfunc.pipelines.fibo2 import (
    FIBO2_DEFAULT_MU,
    FIBO2_DEV_DEFAULT_GUIDANCE_SCALE,
    FIBO2_DEV_DEFAULT_STEPS,
    load_fibo2_pipeline,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FIBO 2.0 Dev text-to-image generation example.")
    parser.add_argument("--transformer", required=True, help="Path to FIBO 2.0 Dev .safetensors checkpoint.")
    parser.add_argument(
        "--model-id",
        default=None,
        help="Optional base repo/directory containing Qwen3-VL-4B tokenizer, text_encoder, and Flux2 VAE.",
    )
    parser.add_argument("--vae", default=None, help="Optional Flux2 128-ch VAE path or directory.")
    parser.add_argument(
        "--prompt",
        default='{"short_description":"A sunlit botanical bookshop storefront with a clean wooden signboard reading FIBO STUDIO","text_render":[{"text":"FIBO STUDIO"}]}',
    )
    parser.add_argument("--negative-prompt", default="")
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=FIBO2_DEV_DEFAULT_STEPS)
    parser.add_argument("--guidance-scale", type=float, default=FIBO2_DEV_DEFAULT_GUIDANCE_SCALE)
    parser.add_argument("--mu", type=float, default=FIBO2_DEFAULT_MU)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="fibo2_t2i.png")
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    pipe = load_fibo2_pipeline(
        args.model_id,
        transformer_path=args.transformer,
        vae_path=args.vae,
        variant="dev",
        torch_dtype=torch.bfloat16,
        mu=args.mu,
    )
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    result = pipe(
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        width=args.width,
        height=args.height,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance_scale,
        mu=args.mu,
        generator=generator,
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.images[0].save(out_path)
    print(f"Saved image to {out_path}")


if __name__ == "__main__":
    main()
