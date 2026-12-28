"""Example CLI for QuantFunc SCAIL-2 (14B video-only) character animation and replacement."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import torch

from quantfunc import (
    export_av_mp4,
    load_scail2_pipeline,
)
from quantfunc.pipelines.scail2 import (
    SCAIL2_DEFAULT_FPS,
    SCAIL2_DEFAULT_GUIDANCE_SCALE,
    SCAIL2_DEFAULT_HEIGHT,
    SCAIL2_DEFAULT_LENGTH,
    SCAIL2_DEFAULT_SHIFT,
    SCAIL2_DEFAULT_STEPS,
    SCAIL2_DEFAULT_WIDTH,
    build_scail2_sigmas,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="QuantFunc SCAIL-2 video animation CLI.")
    parser.add_argument("--dit-path", required=True, help="Path to SCAIL-2 DiT .safetensors or model directory.")
    parser.add_argument("--vae-path", default=None, help="Optional video VAE .safetensors path (required for video export).")
    parser.add_argument("--prompt-embeds", default=None, help="Optional .pt tensor containing prompt_embeds [B, L, D].")
    parser.add_argument(
        "--negative-prompt-embeds",
        default=None,
        help="Optional .pt tensor containing negative_prompt_embeds [B, L, D].",
    )
    parser.add_argument("--width", type=int, default=SCAIL2_DEFAULT_WIDTH)
    parser.add_argument("--height", type=int, default=SCAIL2_DEFAULT_HEIGHT)
    parser.add_argument("--length", type=int, default=SCAIL2_DEFAULT_LENGTH, help="Frame count (4n + 1).")
    parser.add_argument("--steps", type=int, default=SCAIL2_DEFAULT_STEPS)
    parser.add_argument("--guidance-scale", type=float, default=SCAIL2_DEFAULT_GUIDANCE_SCALE)
    parser.add_argument("--shift", type=float, default=SCAIL2_DEFAULT_SHIFT)
    parser.add_argument("--fps", type=float, default=SCAIL2_DEFAULT_FPS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--replacement-mode",
        action="store_true",
        help="Enable replacement mode instead of default animation mode.",
    )
    parser.add_argument("--attention-backend", default="auto")
    parser.add_argument(
        "--offload",
        choices=("none", "low_vram"),
        default=None,
        help="Optional pipeline offload mode (none or low_vram; low_vram unloads the DiT before VAE decode).",
    )
    parser.add_argument("--devices", default=None, help="Optional comma-separated GPU indices, e.g. '0,1'.")
    parser.add_argument("--output-type", choices=("pt", "latent", "np"), default="pt")
    parser.add_argument(
        "--output",
        default=None,
        help="Output path (defaults to scail2_output.pt for latent or scail2_output.mp4 for video).",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    dev_list = [int(x.strip()) for x in args.devices.split(",") if x.strip()] if args.devices else None
    offload_mode = None if args.offload in (None, "none") else args.offload
    eff_output_type = args.output_type
    if eff_output_type != "latent" and not args.vae_path:
        print(
            f"No --vae-path provided; falling back from output_type={eff_output_type!r} to 'latent'.",
            flush=True,
        )
        eff_output_type = "latent"
    output_path = args.output or ("scail2_output.pt" if eff_output_type == "latent" else "scail2_output.mp4")
    sigmas = build_scail2_sigmas(args.steps, shift=args.shift)

    pipe = load_scail2_pipeline(
        args.dit_path,
        vae_path=args.vae_path,
        attention_backend=args.attention_backend,
        offload_mode=offload_mode,
        devices=dev_list,
    )
    try:
        if args.prompt_embeds:
            prompt_embeds = torch.load(args.prompt_embeds, map_location="cpu", weights_only=True)
        else:
            prompt_embeds = torch.zeros((1, 16, 4096), dtype=torch.bfloat16)
        neg_embeds = (
            torch.load(args.negative_prompt_embeds, map_location="cpu", weights_only=True)
            if args.negative_prompt_embeds
            else None
        )
        gen = torch.Generator(device="cpu").manual_seed(args.seed)
        result = pipe(
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=neg_embeds,
            width=args.width,
            height=args.height,
            length=args.length,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance_scale,
            shift=args.shift,
            sigmas=sigmas,
            replacement_mode=args.replacement_mode,
            generator=gen,
            output_type=eff_output_type,
        )
        if eff_output_type == "latent":
            torch.save(result.frames.detach().cpu(), output_path)
        elif eff_output_type == "pt":
            frames_bcthw = result.frames
            frames_thwc = frames_bcthw[0].permute(1, 2, 3, 0).contiguous().cpu()
            export_av_mp4(
                frames_thwc[..., :3],
                audio=None,
                output_path=output_path,
                fps=args.fps,
            )
        elif eff_output_type == "np":
            frames_thwc = (
                torch.as_tensor(result.frames[0], dtype=torch.float32)
                .permute(1, 2, 3, 0)[..., :3]
                .contiguous()
                .clamp(0.0, 1.0)
            )
            export_av_mp4(
                frames_thwc,
                audio=None,
                output_path=output_path,
                fps=args.fps,
            )
    finally:
        close_fn = getattr(pipe, "close", None)
        if callable(close_fn):
            close_fn()


if __name__ == "__main__":
    main()
