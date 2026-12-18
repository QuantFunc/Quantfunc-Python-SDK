"""MOSS-Image text-to-image example using the QuantFunc native pipeline (4-step INT4/NVFP4 or dense)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import torch

from quantfunc import load_moss_image_pipeline


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MOSS-Image text-to-image generation example.")
    parser.add_argument(
        "--transformer",
        required=True,
        help=(
            "Path to MOSS-Image .safetensors checkpoint "
            "(e.g. moss_t2i_4steps_quantfunc_int4.safetensors on SM75/SM86/SM89 "
            "or moss_t2i_4steps_quantfunc_nvfp4.safetensors on SM120)."
        ),
    )
    parser.add_argument(
        "--model-id",
        default=None,
        help="Optional base repo/directory containing tokenizer, text_encoder, and VAE.",
    )
    parser.add_argument("--vae", default=None, help="Optional Flux2 128-ch VAE path or directory.")
    parser.add_argument("--prompt", default="a sunlit botanical conservatory rendered in fine editorial detail")
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--guidance-scale", type=float, default=1.0)
    parser.add_argument(
        "--refine-steps",
        type=int,
        default=None,
        help="Exact number of steps using step-level activation refinement in [0, 64] (default: 1).",
    )
    parser.add_argument(
        "--refine-step-pct",
        type=float,
        default=None,
        help="Legacy percentage-based step refinement in [0, 100] (mutually exclusive with --refine-steps).",
    )
    parser.add_argument("--refine-step-anchor", default="first")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="moss_image_t2i.png")
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    eff_refine_steps = args.refine_steps
    if eff_refine_steps is None and args.refine_step_pct is None:
        eff_refine_steps = 1
    pipe = load_moss_image_pipeline(
        args.model_id,
        transformer_path=args.transformer,
        vae_path=args.vae,
        torch_dtype=torch.bfloat16,
        refine_steps=eff_refine_steps,
        refine_step_pct=args.refine_step_pct,
        refine_step_anchor=args.refine_step_anchor,
    )
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    result = pipe(
        prompt=args.prompt,
        width=args.width,
        height=args.height,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance_scale,
        generator=generator,
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.images[0].save(out_path)
    print(f"Saved image to {out_path}")


if __name__ == "__main__":
    main()
