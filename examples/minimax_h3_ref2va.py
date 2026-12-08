"""MiniMax-H3 multimodal reference audio-video generation (Ref2VA).

Demonstrates binding image, video, audio, or video-audio reference conditions
together with ``text_token_tags`` so the engine derives ``text_vision_row_ranges``,
with optional Flex 6–10 step schedules, ``lcm`` sampler, post-decode CAS, and
native audio-video MP4 export via ``export_av_mp4`` (32 kHz audio preserved).
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Sequence
from pathlib import Path

import torch

from quantfunc import (
    QuantFuncMiniMaxH3Transformer3DModel,
    apply_image_cas,
    apply_sol_on_pipe,
    build_h3_flex_sigmas,
    enable_offload,
    encode_h3_image_latent,
    export_av_mp4,
    load_minimax_h3_pipeline,
    resolve_cas_strength,
    resolve_video_resolution,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MiniMax-H3 Ref2VA multimodal reference example.")
    parser.add_argument("--model-id", default="MiniMaxAI/MiniMax-H3")
    parser.add_argument("--transformer", required=True, help="Path to QuantFunc MiniMax-H3 .safetensors.")
    parser.add_argument("--vae", default=None, help="Optional path to QuantFunc MiniMax-H3 Video VAE .safetensors.")
    parser.add_argument("--ref-image", action="append", default=[], help="Reference image path(s).")
    parser.add_argument("--ref-audio", default=None, help="Optional reference audio latent .pt path.")
    parser.add_argument("--ref-video", default=None, help="Optional reference video latent .pt path.")
    parser.add_argument("--lora", action="append", default=[], help="Optional LoRA spec (`path` or `path:scale`).")
    parser.add_argument("--prompt", default="the character plays acoustic guitar in a warm wooden studio")
    parser.add_argument(
        "--resolution",
        choices=("320p", "480p", "720p", "768p", "1080p"),
        default="480p",
        help="Target resolution tier (ignored when both --width and --height are passed).",
    )
    parser.add_argument("--aspect-ratio", default="1:1", help="Target aspect ratio (e.g. 1:1, 16:9, 9:16).")
    parser.add_argument("--width", type=int, default=None, help="Explicit width override (pairs with --height).")
    parser.add_argument("--height", type=int, default=None, help="Explicit height override (pairs with --width).")
    parser.add_argument("--num-frames", type=int, default=124)
    parser.add_argument("--steps", type=int, default=None, help="Denoising steps (defaults to 6 with --flex-6step, else 8).")
    parser.add_argument("--flex-6step", action="store_true", help="Use MiniMax-H3 Flex 6-step sigma schedule (defaults --sampler to lcm).")
    parser.add_argument("--two-stage-sharp", action="store_true", help="Use sharper Flex sigma preset (defaults --sampler to lcm).")
    parser.add_argument(
        "--sampler",
        choices=("res_multistep", "euler", "lcm"),
        default=None,
        help="Sampling mode (defaults to 'lcm' with --flex-6step/--two-stage-sharp, else 'res_multistep').",
    )
    parser.add_argument(
        "--upscaler",
        choices=("neural", "interp", "bilinear", "nearest-exact", "bislerp"),
        default=None,
        help="Upscaler option accepted for CLI parity with two-stage H3 workflows.",
    )
    parser.add_argument("--upscaler-path", default=None, help="Optional local LBH 2D v1 upscaler .safetensors path.")
    parser.add_argument("--upscaler-sharpness", type=int, default=3, help="Neural upscaler sharpness tier (1..6).")
    parser.add_argument("--cas-strength", type=float, default=0.12, help="Post-decode CAS sharpening strength in [0, 1].")
    parser.add_argument(
        "--sol-profile",
        choices=("off", "balanced", "quality", "fast"),
        default="off",
        help="Sparse attention profile.",
    )
    parser.add_argument("--attention-backend", default="auto", help="Attention backend (auto, int8, i4xi8, int4, fp16).")
    parser.add_argument("--fps", type=float, default=24.0)
    parser.add_argument("--seed", type=int, default=99)
    parser.add_argument("--offload", choices=("none", "model", "low_vram"), default="model")
    parser.add_argument("--output", default="minimax_h3_ref2va.mp4")

    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.sampler is None:
        args.sampler = "lcm" if (args.flex_6step or args.two_stage_sharp) else "res_multistep"
    if args.steps is None:
        args.steps = 6 if args.flex_6step else 8
    if args.upscaler is None:
        args.upscaler = "neural" if args.upscaler_path else "nearest-exact"
    return args


def _encode_image_latent(pipe: object, path: str, width: int, height: int) -> torch.Tensor:
    return encode_h3_image_latent(pipe, path, width, height)


def _parse_lora_specs(specs: Sequence[str]) -> list[tuple[str, float]]:
    parsed: list[tuple[str, float]] = []
    for raw in specs:
        if ":" in raw:
            head, tail = raw.rsplit(":", 1)
            if head and not (len(head) == 1 and raw[1:3] in (":\\", ":/")):
                try:
                    parsed.append((head, float(tail)))
                    continue
                except ValueError:
                    pass
        parsed.append((raw, 1.0))
    return parsed


def _is_cas_compatible_frames(frames: object) -> bool:
    if torch.is_tensor(frames):
        if frames.ndim == 4:
            return frames.shape[-1] == 3 or frames.shape[1] == 3
        if frames.ndim == 5:
            return frames.shape[-1] == 3 or frames.shape[2] == 3 or frames.shape[1] == 3
        return False
    return True


def main() -> None:
    args = parse_args()
    api_key = os.environ.get("QUANTFUNC_API_KEY")

    req_w = getattr(args, "width", None)
    req_h = getattr(args, "height", None)
    if (req_w is None) != (req_h is None):
        raise ValueError("Pass both --width and --height, or omit both to use --resolution and --aspect-ratio.")
    if req_w is not None and req_h is not None:
        width, height = int(req_w), int(req_h)
    else:
        vr = resolve_video_resolution(
            getattr(args, "resolution", "480p") or "480p",
            getattr(args, "aspect_ratio", "1:1") or "1:1",
            upscale_factor=1.0,
        )
        width, height = vr.output_width, vr.output_height

    flex_6step = bool(getattr(args, "flex_6step", False))
    two_stage_sharp = bool(getattr(args, "two_stage_sharp", False))
    sampler = getattr(args, "sampler", None) or (
        "lcm" if (flex_6step or two_stage_sharp) else "res_multistep"
    )
    steps = int(getattr(args, "steps", None) or (6 if flex_6step else 8))

    transformer = QuantFuncMiniMaxH3Transformer3DModel.from_pretrained(
        args.transformer,
        torch_dtype=torch.bfloat16,
        attention_backend=getattr(args, "attention_backend", "auto"),
        api_key=api_key,
    )
    lora_specs = _parse_lora_specs(getattr(args, "lora", ()) or ())
    if lora_specs:
        transformer.set_loras(lora_specs)

    h3_pipe_kw: dict[str, object] = {
        "transformer": transformer,
        "torch_dtype": torch.bfloat16,
        "scheduler": sampler,
        "attach_hooks": True,
    }
    if getattr(args, "vae", None):
        h3_pipe_kw["vae_path"] = args.vae
    pipe = load_minimax_h3_pipeline(args.model_id, **h3_pipe_kw)
    sol_profile = getattr(args, "sol_profile", "off")
    if sol_profile and sol_profile != "off":
        apply_sol_on_pipe(pipe, sol_profile)
    if args.offload != "none":
        enable_offload(pipe, mode=args.offload)

    refs: list[dict[str, object]] = []
    for img_path in args.ref_image:
        refs.append({"kind": "image", "latent": _encode_image_latent(pipe, img_path, width, height)})
    if args.ref_video:
        refs.append({"kind": "video", "latent": torch.load(args.ref_video, map_location="cpu", weights_only=True)})
    if args.ref_audio:
        refs.append({"kind": "audio", "audio_latent": torch.load(args.ref_audio, map_location="cpu", weights_only=True)})

    # Token tags == 0 mark visual-reference token spans for text_vision_row_ranges
    text_token_tags = [0, 0, 1, 1, 1, 1] if refs else None
    transformer.set_av_conditions(refs=refs, text_token_tags=text_token_tags)

    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    call_kwargs: dict[str, object] = {
        "prompt": args.prompt,
        "width": width,
        "height": height,
        "num_frames": args.num_frames,
        "num_inference_steps": steps,
        "generator": generator,
    }
    if flex_6step or two_stage_sharp:
        sched_name = "two_stage_sharp" if two_stage_sharp else "standard"
        call_kwargs["sigmas"] = build_h3_flex_sigmas(steps, schedule=sched_name, shift=12.0)[:-1]

    result = pipe(**call_kwargs)
    frames = getattr(result, "frames", None)
    if frames is None:
        frames = getattr(result, "videos", getattr(result, "images", result))

    cas_strength = resolve_cas_strength(getattr(args, "cas_strength", None), neural_upscaled=False)
    if _is_cas_compatible_frames(frames):
        frames = apply_image_cas(frames, strength=cas_strength)

    audio = getattr(result, "audio", None)
    audio_vae = getattr(pipe, "audio_vae", None)
    audio_sr = int(
        getattr(audio_vae, "sample_rate", None)
        or getattr(getattr(audio_vae, "config", None), "sampling_rate", None)
        or 32000
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    export_av_mp4(
        frames,
        audio=audio,
        output_path=out_path,
        fps=float(getattr(args, "fps", 24.0)),
        audio_sample_rate=audio_sr,
    )
    print(f"Saved MiniMax-H3 Ref2VA video to {out_path}")


if __name__ == "__main__":
    main()
