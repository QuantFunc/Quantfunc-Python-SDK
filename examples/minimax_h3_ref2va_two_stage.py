"""MiniMax-H3 Ref2VA two-stage high-resolution refinement example.

Splits Flex or linear sigmas via ``make_minimax_h3_two_stage_stages``, upscales
only the visual stream by 1.5x via LBH 2D v1 ``MiniMaxH3NeuralLatentUpscaler``
or interpolation, drops stale Stage-1 spatial references via
``reuse_h3_stage2_conditioning``, rebuilds high-resolution reference conditions
in ``stage2_conditioning_builder``, applies post-decode ``apply_image_cas``, and
exports H.264 + AAC MP4 via ``export_av_mp4`` (32 kHz audio preserved).
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from quantfunc import (
    LatentBundle,
    MultiStageRunner,
    QuantFuncMiniMaxH3Transformer3DModel,
    StageSpec,
    apply_sol_on_pipe,
    enable_offload,
    encode_h3_image_latent,
    export_av_mp4,
    load_minimax_h3_pipeline,
    make_minimax_h3_two_stage_stages,
    resolve_video_resolution,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MiniMax-H3 Ref2VA two-stage example.")
    parser.add_argument("--model-id", default="MiniMaxAI/MiniMax-H3")
    parser.add_argument("--transformer", required=True, help="Path to QuantFunc MiniMax-H3 .safetensors.")
    parser.add_argument("--vae", default=None, help="Optional path to QuantFunc MiniMax-H3 Video VAE .safetensors.")
    parser.add_argument("--ref-image", required=True, help="Reference image path.")
    parser.add_argument("--lora", action="append", default=[], help="Optional LoRA spec (`path` or `path:scale`).")
    parser.add_argument("--prompt", default="the musician performs under warm stage spotlights with live applause")
    parser.add_argument(
        "--resolution",
        choices=("320p", "480p", "720p", "768p", "1080p"),
        default="768p",
        help="Target output resolution tier (ignored when both --width and --height are passed).",
    )
    parser.add_argument("--aspect-ratio", default="16:9", help="Target aspect ratio (e.g. 16:9, 9:16, 1:1).")
    parser.add_argument("--width", type=int, default=None, help="Explicit Stage-1 width override (pairs with --height).")
    parser.add_argument("--height", type=int, default=None, help="Explicit Stage-1 height override (pairs with --width).")
    parser.add_argument("--num-frames", type=int, default=124)
    parser.add_argument("--scale", type=float, default=1.5, help="Stage-1 to Stage-2 spatial upscale factor (default 1.5 for Ref2VA).")
    parser.add_argument("--total-steps", type=int, default=None, help="Total two-stage steps (default 6 with --flex-6step, else 8).")
    parser.add_argument("--split-step", type=int, default=None, help="Stage 1->2 handoff step (default 3 for 6..10-step schedules).")
    parser.add_argument("--flex-6step", action="store_true", help="Use Flex 6-step (3+3) schedule (defaults --sampler to lcm).")
    parser.add_argument("--two-stage-sharp", action="store_true", help="Force Flex two_stage_sharp curve (defaults --sampler to lcm).")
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
        help="Latent upscaler backend ('neural' for LBH 2D v1 or interpolation mode).",
    )
    parser.add_argument("--upscaler-path", default=None, help="Optional local LBH 2D v1 upscaler .safetensors path.")
    parser.add_argument("--upscaler-sharpness", type=int, default=3, help="Neural upscaler sharpness tier (1..6).")
    parser.add_argument(
        "--cas-strength",
        type=float,
        default=None,
        help="Post-decode CAS sharpening strength in [0, 1] (default: 0.12, or 0.0 after neural upscaling).",
    )
    parser.add_argument(
        "--sol-profile",
        choices=("off", "balanced", "quality", "fast"),
        default="off",
        help="Sparse attention profile.",
    )
    parser.add_argument("--attention-backend", default="auto", help="Attention backend (auto, int8, i4xi8, int4, fp16).")
    parser.add_argument("--fps", type=float, default=24.0)
    parser.add_argument("--seed", type=int, default=77)
    parser.add_argument("--offload", choices=("none", "model", "low_vram"), default="model")
    parser.add_argument("--output", default="minimax_h3_ref2va_two_stage.mp4")

    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.sampler is None:
        args.sampler = "lcm" if (args.flex_6step or args.two_stage_sharp) else "res_multistep"
    if args.total_steps is None:
        args.total_steps = 6 if args.flex_6step else 8
    if args.split_step is None:
        args.split_step = 3 if args.total_steps <= 10 else max(1, (args.total_steps * 3) // 5)
    if args.upscaler is None:
        args.upscaler = "neural" if args.upscaler_path else "nearest-exact"
    return args


def _encode_ref_for_size(pipe: object, ref_path: str, width: int, height: int) -> torch.Tensor:
    return encode_h3_image_latent(pipe, ref_path, width, height)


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


def main() -> None:
    args = parse_args()
    api_key = os.environ.get("QUANTFUNC_API_KEY")

    scale = float(getattr(args, "scale", 1.5))
    req_w = getattr(args, "width", None)
    req_h = getattr(args, "height", None)
    if (req_w is None) != (req_h is None):
        raise ValueError("Pass both --width and --height, or omit both to use --resolution and --aspect-ratio.")
    if req_w is not None and req_h is not None:
        stage1_width, stage1_height = int(req_w), int(req_h)
    else:
        vr = resolve_video_resolution(
            getattr(args, "resolution", "768p") or "768p",
            getattr(args, "aspect_ratio", "16:9") or "16:9",
            upscale_factor=scale,
        )
        stage1_width, stage1_height = vr.stage1_width, vr.stage1_height

    flex_6step = bool(getattr(args, "flex_6step", False))
    two_stage_sharp = bool(getattr(args, "two_stage_sharp", False))
    sampler = getattr(args, "sampler", None) or (
        "lcm" if (flex_6step or two_stage_sharp) else "res_multistep"
    )
    total_steps = int(getattr(args, "total_steps", None) or (6 if flex_6step else 8))
    split_step = getattr(args, "split_step", None)
    if split_step is None:
        split_step = 3 if total_steps <= 10 else max(1, (total_steps * 3) // 5)

    raw_upscaler = getattr(args, "upscaler", None)
    upscaler_path = getattr(args, "upscaler_path", None)
    if raw_upscaler == "neural" or (raw_upscaler is None and upscaler_path):
        upscaler_arg = "neural"
        interp_mode = "nearest-exact"
    elif raw_upscaler in (None, "interp"):
        upscaler_arg = "interp"
        interp_mode = "nearest-exact"
    else:
        upscaler_arg = "interp"
        interp_mode = str(raw_upscaler)

    transformer = QuantFuncMiniMaxH3Transformer3DModel.from_pretrained(
        args.transformer,
        torch_dtype=torch.bfloat16,
        attention_backend=getattr(args, "attention_backend", "auto"),
        api_key=api_key,
    )
    lora_specs = _parse_lora_specs(getattr(args, "lora", ()) or ())
    if lora_specs:
        transformer.set_loras(lora_specs)

    h3_pipe_kw: dict[str, Any] = {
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

    # Bind Stage-1 spatial reference condition (clean VAE latent)
    stage1_ref = _encode_ref_for_size(pipe, args.ref_image, stage1_width, stage1_height)
    transformer.set_av_conditions(refs=[{"kind": "image", "latent": stage1_ref}], text_token_tags=[0, 0, 1, 1])

    def _rebuild_stage2_refs(
        active_pipe: Any,
        stage: StageSpec,
        bundle: LatentBundle | None,
        call_kwargs: dict[str, Any],
    ) -> dict[str, Any]:
        del bundle
        w = stage.width or int(round(stage1_width * scale))
        h = stage.height or int(round(stage1_height * scale))
        hi_ref = _encode_ref_for_size(active_pipe, args.ref_image, w, h)
        active_pipe.transformer.set_av_conditions(
            refs=[{"kind": "image", "latent": hi_ref}],
            text_token_tags=[0, 0, 1, 1],
        )
        return call_kwargs

    stages = make_minimax_h3_two_stage_stages(
        variant="ref2va",
        width=stage1_width,
        height=stage1_height,
        num_frames=args.num_frames,
        scale_by=scale,
        total_steps=total_steps,
        split_step=int(split_step),
        schedule="two_stage_sharp" if two_stage_sharp else None,
        mode=interp_mode,
        canvas_multiple=32,
        upscaler=upscaler_arg,
        upscaler_model_path=upscaler_path if upscaler_arg == "neural" else None,
        upscaler_sharpness=int(getattr(args, "upscaler_sharpness", 3)),
        cas_strength=getattr(args, "cas_strength", None),
        stage2_quality_enhance=True,
        stage2_conditioning_builder=_rebuild_stage2_refs,
        output_type="pil",
    )

    runner = MultiStageRunner(stages)
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    result = runner.run(pipe, prompt=args.prompt, generator=generator)

    frames = getattr(result, "frames", None)
    if frames is None:
        frames = getattr(result, "videos", getattr(result, "images", result))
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
    print(f"Saved two-stage MiniMax-H3 Ref2VA video to {out_path}")


if __name__ == "__main__":
    main()
