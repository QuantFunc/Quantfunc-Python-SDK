"""Qwen-Image-2.1 transparent RGBA image generation preserving the alpha channel.

Step semantics (aligned with ComfyUI-QuantFunc transparent-PNG workflow):
- Defaults to ``--steps 4`` and ``--guidance-scale 1.0`` for distilled transparent RGBA generation.
- Keeps ``--quality-enhance`` enabled by default (disable with ``--no-quality-enhance``).
- Fails closed if the decoded image is not ``RGBA``.
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Sequence
from pathlib import Path

import torch

from quantfunc import (
    QuantFuncQwenImage21Transformer2DModel,
    apply_sol_on_pipe,
    enable_offload,
    load_qwenimage21_pipeline,
    load_vae,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Qwen-Image-2.1 transparent RGBA generation example.")
    parser.add_argument("--model-id", default="Qwen/Qwen-Image-2.1")
    parser.add_argument("--transformer", required=True, help="Path to QuantFunc Qwen-Image-2.1 .safetensors.")
    parser.add_argument("--vae", default=None, help="Optional path to QuantFunc 4-channel RGBA FastVAE .safetensors.")
    parser.add_argument(
        "--prompt",
        default="a hand-painted ceramic teacup isolated on a transparent background, clean edges",
    )
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument(
        "--steps",
        type=int,
        default=4,
        help="Denoising steps (default 4 for distilled Qwen-Image-2.1 transparent RGBA generation).",
    )
    parser.add_argument("--guidance-scale", type=float, default=1.0, help="CFG scale (default 1.0).")
    parser.add_argument("--attention-backend", default="auto", help="Attention backend (auto, int8, fp16).")
    parser.add_argument("--quality-enhance", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--sol-profile",
        choices=("off", "balanced", "quality", "fast"),
        default="off",
        help="Sparse attention profile (keep 'off' at 1K; use 'balanced' for 2K/4K).",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--offload", choices=("none", "model", "low_vram"), default="model")
    parser.add_argument("--output", default="qwen_image21_transparent.png")
    return parser.parse_args(list(argv) if argv is not None else None)


def main() -> None:
    args = parse_args()
    api_key = os.environ.get("QUANTFUNC_API_KEY")

    transformer = QuantFuncQwenImage21Transformer2DModel.from_pretrained(
        args.transformer,
        torch_dtype=torch.bfloat16,
        attention_backend=getattr(args, "attention_backend", "auto"),
        api_key=api_key,
    )
    transformer.set_quality_enhance(bool(getattr(args, "quality_enhance", True)))
    pipe_kwargs: dict[str, object] = {
        "transformer": transformer,
        "torch_dtype": torch.bfloat16,
        "attach_hooks": True,
    }
    vae_path = getattr(args, "vae", None)
    if vae_path:
        pipe_kwargs["vae"] = load_vae(vae_path, torch_dtype=torch.bfloat16)
    pipe = load_qwenimage21_pipeline(
        args.model_id,
        **pipe_kwargs,
    )
    sol_profile = getattr(args, "sol_profile", "off")
    if sol_profile and sol_profile != "off":
        apply_sol_on_pipe(pipe, sol_profile)
    if args.offload != "none":
        enable_offload(pipe, mode=args.offload)

    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    result = pipe(
        prompt=args.prompt,
        width=args.width,
        height=args.height,
        num_inference_steps=args.steps,
        guidance_scale=float(getattr(args, "guidance_scale", 1.0)),
        generator=generator,
    )
    image = result.images[0]
    if image.mode != "RGBA":
        raise RuntimeError(
            f"Expected RGBA output from transparent Qwen-Image-2.1 pipeline, got mode={image.mode!r}. "
            "Pass a 4-channel RGBA VAE via --vae."
        )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(out_path, format="PNG")
    print(f"Saved RGBA PNG ({image.mode}, {image.size}) to {out_path}")


if __name__ == "__main__":
    main()
