"""Example CLI for QuantFunc Kandinsky ImageSR 2.0 (Base 4B / Flash 2B) super-resolution."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import torch

from quantfunc import load_kandinsky_imagesr_pipeline


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="QuantFunc Kandinsky ImageSR 2.0 CLI.")
    parser.add_argument("--dit-path", required=True, help="Path to Kandinsky ImageSR 2.0 DiT .safetensors.")
    parser.add_argument("--vae-path", required=True, help="Path to FLUX.1 16ch AutoencoderKL .safetensors.")
    parser.add_argument("--variant", choices=("auto", "base_4b", "flash_2b"), default="auto")
    parser.add_argument("--scale", type=int, choices=(1, 2, 4), default=4, help="Upscale factor: 1, 2, or 4.")
    parser.add_argument("--creativity", type=int, default=4, help="Calibrated creativity level 0..8.")
    parser.add_argument("--tile-size", type=int, default=1024)
    parser.add_argument("--tile-overlap", type=int, default=256)
    parser.add_argument(
        "--color-correction",
        choices=("auto", "wavelet", "none", "lab", "oklab", "adain"),
        default="auto",
    )
    parser.add_argument("--attention-backend", default="auto")
    parser.add_argument("--offload-mode", choices=("auto", "resident", "block_offload"), default="auto")
    parser.add_argument("--vram-budget-mb", type=int, default=0)
    parser.add_argument("--devices", default=None, help="Optional comma-separated GPU indices, e.g. '0,1'.")
    parser.add_argument("--height", type=int, default=256, help="Synthetic demo height when no --input is given.")
    parser.add_argument("--width", type=int, default=256, help="Synthetic demo width when no --input is given.")
    parser.add_argument("--input", default=None, help="Optional input image path.")
    parser.add_argument("--output", default="kandinsky_imagesr_4k.png")
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    dev_list = [int(x.strip()) for x in args.devices.split(",") if x.strip()] if args.devices else None
    pipe = load_kandinsky_imagesr_pipeline(
        args.dit_path,
        args.vae_path,
        variant=args.variant,
        attention_backend=args.attention_backend,
        offload_mode=args.offload_mode,
        vram_budget_mb=args.vram_budget_mb,
        devices=dev_list,
    )
    try:
        if args.input:
            from PIL import Image  # noqa: PLC0415

            from quantfunc import pil_to_tensor  # noqa: PLC0415

            with Image.open(args.input) as opened:
                img = pil_to_tensor(opened.convert("RGB"), normalize="0_1").permute(0, 2, 3, 1).contiguous()
        else:
            img = torch.zeros((1, args.height, args.width, 3), dtype=torch.float32)

        out = pipe(
            img,
            upscale_factor=args.scale,
            creativity=args.creativity,
            tile_size=args.tile_size,
            tile_overlap=args.tile_overlap,
            color_correction=args.color_correction,
        )
        from PIL import Image  # noqa: PLC0415

        rgb_u8 = (out[0, ..., :3].clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu()
        Image.frombytes("RGB", (int(rgb_u8.shape[1]), int(rgb_u8.shape[0])), bytes(rgb_u8.contiguous().view(-1).tolist())).save(
            args.output
        )
    finally:
        pipe.close()


if __name__ == "__main__":
    main()
