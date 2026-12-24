"""Qwen-Image-2.1 single- and multi-reference image editing example.

Reference editing automatically engages full quality mode on the transformer
and supports up to 16 reference images with optional ``image_slots`` positions.

Step semantics (aligned with ComfyUI-QuantFunc workflows):
- With 4-step Lightning LoRA (``--lora``): default ``--steps 6`` and CFG ``1.0``.
- Without Lightning LoRA: set ``--steps 20`` to ``25`` (default CFG ``4.0``).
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
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Qwen-Image-2.1 reference image editing example.")
    parser.add_argument("--model-id", default="Qwen/Qwen-Image-2.1")
    parser.add_argument("--transformer", required=True, help="Path to QuantFunc Qwen-Image-2.1 .safetensors.")
    parser.add_argument(
        "--ref-image",
        action="append",
        required=True,
        help="Path to a reference image (pass multiple times for multi-reference editing).",
    )
    parser.add_argument(
        "--lora",
        default=None,
        help="Optional Lightning LoRA .safetensors path (default 6 steps expects Lightning LoRA; use 20-25 steps without LoRA).",
    )
    parser.add_argument("--lora-scale", type=float, default=1.0)
    parser.add_argument("--prompt", default="place the subject in a softly lit modern studio")
    parser.add_argument(
        "--steps",
        type=int,
        default=6,
        help="Denoising steps (default 6 for Lightning LoRA workflows; use 20-25 without LoRA).",
    )
    parser.add_argument(
        "--guidance-scale",
        type=float,
        default=None,
        help="CFG scale (defaults to 1.0 when --lora is provided, else 4.0).",
    )
    parser.add_argument("--attention-backend", default="auto", help="Attention backend (auto, int8, fp16).")
    parser.add_argument("--quality-enhance", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--sol-profile",
        choices=("off", "balanced", "quality", "fast"),
        default="off",
        help="Sparse attention profile (keep 'off' at 1K; use 'balanced' for 2K/4K).",
    )
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--offload", choices=("none", "model", "low_vram"), default="model")
    parser.add_argument("--output", default="qwen_image21_edit.png")
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.guidance_scale is None:
        args.guidance_scale = 1.0 if args.lora else 4.0
    return args


def main() -> None:
    from PIL import Image

    args = parse_args()
    api_key = os.environ.get("QUANTFUNC_API_KEY")

    ref_images = []
    for path in args.ref_image:
        with Image.open(path) as img:
            has_alpha = img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info
            ref_images.append(img.convert("RGBA") if has_alpha else img.convert("RGB"))

    transformer = QuantFuncQwenImage21Transformer2DModel.from_pretrained(
        args.transformer,
        torch_dtype=torch.bfloat16,
        attention_backend=getattr(args, "attention_backend", "auto"),
        api_key=api_key,
    )
    transformer.set_quality_enhance(bool(getattr(args, "quality_enhance", True)))
    if getattr(args, "lora", None):
        transformer.load_lora(args.lora, scale=float(getattr(args, "lora_scale", 1.0)))

    pipe = load_qwenimage21_pipeline(
        args.model_id,
        transformer=transformer,
        torch_dtype=torch.bfloat16,
        variant="edit",
        attach_hooks=True,
    )
    sol_profile = getattr(args, "sol_profile", "off")
    if sol_profile and sol_profile != "off":
        apply_sol_on_pipe(pipe, sol_profile)
    if args.offload != "none":
        enable_offload(pipe, mode=args.offload)

    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    image_arg = ref_images[0] if len(ref_images) == 1 else ref_images
    result = pipe(
        prompt=args.prompt,
        image=image_arg,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance_scale,
        generator=generator,
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.images[0].save(out_path)
    print(f"Saved edited image to {out_path}")


if __name__ == "__main__":
    main()
