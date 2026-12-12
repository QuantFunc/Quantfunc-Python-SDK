"""FIBO 2.0 Edit-Turbo 4-step single- and multi-reference image editing example."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import torch

from quantfunc.pipelines.fibo2 import (
    FIBO2_DEFAULT_MU,
    FIBO2_EDIT_TURBO_DEFAULT_GUIDANCE_SCALE,
    FIBO2_EDIT_TURBO_DEFAULT_STEPS,
    load_fibo2_pipeline,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FIBO 2.0 Edit-Turbo 4-step image editing example.")
    parser.add_argument(
        "--transformer",
        required=True,
        help="Path to FIBO 2.0 Edit-Turbo .safetensors checkpoint.",
    )
    parser.add_argument(
        "--ref-image",
        action="append",
        required=True,
        help="Path to a reference image (pass multiple times for multi-reference editing).",
    )
    parser.add_argument(
        "--model-id",
        default=None,
        help="Optional base repo/directory containing Qwen3-VL-4B tokenizer, text_encoder, and Flux2 VAE.",
    )
    parser.add_argument("--vae", default=None, help="Optional Flux2 128-ch VAE path or directory.")
    parser.add_argument(
        "--prompt",
        default="Change the jacket in <image_1> to deep emerald wool while keeping identity and lighting unchanged",
    )
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=FIBO2_EDIT_TURBO_DEFAULT_STEPS)
    parser.add_argument("--guidance-scale", type=float, default=FIBO2_EDIT_TURBO_DEFAULT_GUIDANCE_SCALE)
    parser.add_argument("--mu", type=float, default=FIBO2_DEFAULT_MU)
    parser.add_argument("--refs-speedup", action="store_true", default=True)
    parser.add_argument("--no-refs-speedup", dest="refs_speedup", action="store_false")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="fibo2_edit_turbo.png")
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> None:
    from PIL import Image

    args = parse_args(argv)
    ref_images = []
    for path in args.ref_image:
        with Image.open(path) as img:
            ref_images.append(img.convert("RGB"))

    pipe = load_fibo2_pipeline(
        args.model_id,
        transformer_path=args.transformer,
        vae_path=args.vae,
        variant="edit-turbo",
        torch_dtype=torch.bfloat16,
        mu=args.mu,
        refs_speedup=bool(args.refs_speedup),
    )
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    image_arg = ref_images[0] if len(ref_images) == 1 else ref_images
    result = pipe(
        prompt=args.prompt,
        image=image_arg,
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
    print(f"Saved edited image to {out_path}")


if __name__ == "__main__":
    main()
