---
name: quantfunc
description: "Use QuantFunc Python SDK (v0.1.4) for accelerated CUDA inference, two-stage workflows, LoRA hot-swapping, audio-video MP4 export, and HTTP serving across MiniMax-H3, MiniMax-H3-Image, MOSS-Image, LTX-2.5, Krea-2, and Qwen-Image-2.1 on SM75/SM86/SM89/SM120 GPUs."
---

# QuantFunc Python SDK (`v0.1.4`)

Layered (`L0 -> L4`) drop-in acceleration runtime for PyTorch and Diffusers across consumer & prosumer NVIDIA GPUs (**SM75, SM86, SM89, SM120**, 6 GB+ VRAM, Linux & Windows, CUDA 12/13).

---

## 1. Installation & Offline Setup

```bash
pip install "quantfunc[all] @ git+https://github.com/QuantFunc/Quantfunc-Python-SDK.git"
# Optional targeted extras: [diffusers], [transformers], [hf], [modelscope], [video], [serve]
quantfunc install-engine   # SHA-256-verified binary into ~/.cache/quantfunc/engine
quantfunc doctor --json    # inspect SDK version, GPU/engine status, auth, optional deps
```

- **Official Checkpoints (`INT8 ConvRot`, `A8W4 ConvRot`, `SM120 NVFP4`):** Run **100% offline with zero API key**. Auto-detected by `AutoQuantFuncTransformer.from_pretrained(...)` and model loaders.
- **`QuantFunc INT4` Checkpoints:** Cache model metadata once on first load via `https://service.quantfunc.com`, then run **100% offline** with zero heartbeats. Configure via `QUANTFUNC_API_KEY` or `quantfunc auth set-key --stdin`; remove disk keys cleanly with `quantfunc auth clear-key [--keyfile] [--json]` (or `clear_api_key()`).
- **Air-Gapped Machines:** Disable engine update checks with `QF_AUTO_UPDATE=0`, `QF_NATIVE_SO_PATH`, `auto_install=False`, or `.dev_lib_lock`. Full network details: [`docs/NETWORK.md`](../../docs/NETWORK.md).

---

## 2. Architecture & Lazy Imports (`L0 -> L4`)

`import quantfunc` uses PEP 562 lazy loading — zero network I/O and zero eager imports of `diffusers`, `transformers`, `accelerate`, `huggingface_hub`, `modelscope`, `fastapi`, `uvicorn`, `av`, `imageio_ffmpeg`, `PIL`, `numpy`, or `safetensors`.

| Layer | Subpackages | Scope & Key Exports |
|---|---|---|
| **L0** | `quantfunc.native` | Frozen C-API bindings, HTTPS/SHA-256 installer, `QFEngineHandle` |
| **L1** | `quantfunc.core` | Model-agnostic (`torch`-free `sol.py`/`overrides.py`): `SolConfig`, `EngineConfig`, `normalize_attention_backend`, `clear_api_key`, `convert_lora_file` |
| **L2** | `quantfunc.models` | `QuantFuncBaseTransformer`, `AutoQuantFuncTransformer`, model wrappers |
| **L3a** | `quantfunc.accelerate` | `attach_session_hooks`, `pipe_session`, `apply_cache_on_pipe`, `apply_sol_on_pipe`, `enable_offload`, `request_scope` |
| **L3b** | `quantfunc.sampling` | Model-agnostic sampling: `FlowMatchResMultistepScheduler`, `FlowMatchLCMScheduler`, `use_lcm_scheduler`, `InterpolateLatentUpscaler` (incl. `bislerp`), `apply_image_cas`, `interpolate_anchor_sigmas`, `MultiStageRunner`, `StageSpec` |
| **L4a** | `quantfunc.pipelines` | Model loaders & two-stage factories, `MiniMaxH3NeuralLatentUpscaler`, `LTX2NeuralLatentUpscaler`, `resolve_video_resolution`, `pil_to_tensor`, `export_av_mp4`, `ServingPipeline`, `ServingHTTPController`, `build_app`, `build_stdlib_server` |
| **L4b** | `quantfunc.cli` | `quantfunc` CLI entrypoint |

---

## 3. Model Recipes

### MiniMax-H3 (`FL2VA` / `Ref2VA`, 32 kHz AV)
- **Single-stage (`480p 1:1 = 640x640`) or Two-stage (`768p 16:9`):**
  - `FL2VA` two-stage uses `2.0x` (`672x384 -> 1344x768`); `Ref2VA` two-stage uses `1.5x` (`896x512 -> 1344x768`).
  - Use `resolve_video_resolution(resolution, aspect_ratio, upscale_factor)` (`320p`/`480p`/`720p`/`768p`/`1080p` × 9 aspect ratios).
- **Keyframes & Reference Images:** Always encode via `encode_h3_image_latent(pipe, image_or_path, width, height)` (handles 24ch `latents_mean/std` and fails closed if VAE is missing). Never pass raw 3-channel RGB tensors to `set_av_conditions`.
- **Flex Scheduler & LCM Sampler:**
  - `build_h3_flex_sigmas(steps, schedule="standard"|"two_stage_sharp", shift=12.0)` supports `6..10` steps (`6` steps with `--flex-6step`, `8` steps `3+5` with default two-stage).
  - Use `scheduler="lcm"` (`FlowMatchLCMScheduler`) when running Flex 6-step or `two_stage_sharp`.
- **Two-stage Pure-Latent Neural Upscaler & CAS:**
  - `make_minimax_h3_two_stage_stages(variant="fl2va"|"ref2va", upscaler="neural"|"interp", upscaler_model_path=..., upscaler_sharpness=3, cas_strength=None, num_frames=124)` uses the LBH 2D v1 upscaler (`LBH-123-AI/Minimax_h3_latent_Upscaler`, fallback `nearest-exact` / `bislerp`, `canvas_multiple=32`) and runs post-decode `apply_image_cas(strength=0.12)` for non-neural paths (`0.0` after neural upscaling while preserving finiteness checks; overridable via `QUANTFUNC_H3_CAS_STRENGTH`) while preserving `result.audio`.
- **Export:** `export_av_mp4(result.frames, audio=result.audio, output_path="out.mp4", fps=24.0, audio_sample_rate=32000)`.

### MiniMax-H3-Image (`PDD`, T2I & Image Editing)
- **Zero API Key & Pure-Dense Default:** Uses `QuantFuncMiniMaxH3ImageTransformer2DModel` (`arch="minimax_h3_image"`) and `load_minimax_h3_image_pipeline(..., vae_path=..., scheduler="euler")` with `FlowMatchResMultistepScheduler(sampler_mode="euler", shift=1.0)`.
- **PDD Schedule Interpolation:** `build_h3_image_sigmas(steps, pdd_sigmas=transformer.pdd_sigmas)` interpolates the checkpoint's PDD anchor grid (default `6` steps, `CFG=1.0`, `1024x1024`, also supporting `1/4/8/12/20` steps, `2048x2048`, and odd latent sizes such as `1008x1008`).
- **Editing & Still-Frame VAE:** Pass single or multiple reference images (`image=...`) encoded via `encode_h3_image_latent`; decodes `T=1` outputs via `QuantFuncMiniMaxH3VideoVAE` (with automatic native still-frame path or PyTorch fallback).
- **Audio/Mask Fail-Closed:** Strictly image-only — audio inputs, `keyframes`, `denoise_mask`, `control`, and `batch != 1` fail closed with `ValueError`.

### MOSS-Image (T2I & Multi-Format Editing)
- **Zero API Key & Pure-Dense Default:** Uses `QuantFuncMOSSImageTransformer2DModel` (`arch="moss_image"`, dynamic `1x..4x` channel detection) and `load_moss_image_pipeline(..., vae_path=...)` (`20` steps, `CFG=3.0`, `shift=5.0`, `res_multistep` or `euler`).
- **Conditioning Controls:**
  - Supports `ref_latents` + 4-value `ref_latents_method` allowlist (`"index_timestep_zero_isolated"`, `"index_timestep_zero_text_start"`, `"index_timestep_zero"`, `"index"`; `"offset"` is rejected), `rope_options` (`scale_x`, `scale_y`, `shift_t`, `shift_y`, `shift_x`), `context_attention_bias`, and widened-channel `concat_latent_image`.
  - Persistent construction defaults (`set_ref_latents_method(..., persistent=True)`, `set_rope_options(..., persistent=True)`) survive `reset_request_state()` across `ServingPipeline` requests.

### LTX-2.5 (`22B AV`, 24 kHz AV)
- **Deterministic Scheduler Guard:** `load_ltx25_pipeline(..., deterministic_scheduler=True)` invokes `ensure_deterministic_scheduler(pipe)` **after** `finalize_pipeline_load`, replacing stochastic schedulers (`LCM`/`DDPM`/`Ancestral`/`SDE`) while preserving `shift` and session hooks.
- **Two-Stage & Frozen Audio Restoration:**
  - `make_ltx25_two_stage_stages(upscaler=LTX2NeuralLatentUpscaler(...), distilled=True|False, freeze_audio_in_stage2=True)` uses `LTX25_STAGE1_DISTILLED_SIGMAS` (8 steps when `distilled=True`, else 20 steps) and `LTX25_STAGE2_SIGMAS = (0.85, 0.725, 0.4219, 0.0)`, restoring Stage-1 audio before `audio_vae.decode` + `vocoder`.
- **Sparse & Export:** Pair with `apply_sol_on_pipe(pipe, "fast")` (`SolConfig.from_profile("fast")`) and `export_av_mp4(..., audio=result.audio, fps=24.0, audio_sample_rate=24000)`.

### Krea-2 (`Turbo`, T2I)
- Single-stage: `load_krea2_pipeline(..., scheduler="res_multistep")`, 8 steps.
- Two-stage: `make_krea2_two_stage_stages()` defaults to `stage1_steps=8`, `stage2_steps=3`, `denoise=0.3`, `mode="nearest-exact"`, `canvas_multiple=16`, `scale_by=1.5` (`1024x1024 -> 1536x1536` with Stage-2 `quality_enhance=True`).

### Qwen-Image-2.1 (`T2I`, `Edit`, `Transparent RGBA`)
- **Step semantics (critical):**
  - **`t2i` & `edit` with 4-step Lightning LoRA:** **6 steps**, `CFG = 1.0`, `res_multistep`.
  - **`t2i` / `edit` without LoRA:** **20–25 steps** (`CFG = 4.0` for base `edit`).
  - **`transparent` RGBA (`qwen_image21_transparent.py`):** **25 steps intentionally without Lightning LoRA** and `quality_enhance=True` — attaching the distilled LoRA degrades RGBA alpha mattes.
- **Pre-norm Text Encoding:** When using `encode_qwen3_vl_pre_norm(pipe.text_encoder, **tokens)`, pass **both** `prompt_embeds` and `prompt_embeds_mask=tokens["attention_mask"]`.

---

## 4. Sparse Profiles, Attention Backends & LoRAs

- **Sparse Attention (`SolConfig.from_profile`):** `"off"` | `"balanced"` | `"quality"` | `"fast"`.
  - Defaults use `first_steps_dense=1`; `"fast"` sets `last_steps_dense=0`, while `"balanced"`/`"quality"` set `last_steps_dense=1`; short schedules (`<= 6` steps) automatically set `plan_interval=1` unless overridden.
  - `--sol-tau` / `SolConfig.from_legacy` are deprecated.
- **Attention Backends (`normalize_attention_backend`):** `"auto"` (usually `i4xi8`), `"int8"` (compatibility aliases normalized automatically, e.g. `"sage"`), `"i4xi8"` (`"int4_pv8"`), `"int4"`, `"fp16"` (`"native"`, `"flash"`, `"fp16_native"`).
- **LoRA Conversion & Hot-Swap:**
  - CLI: `quantfunc convert-lora --in kohya.safetensors --out canonical.safetensors`
  - Runtime (`1.8 ms`): `transformer.set_loras([("style.safetensors", 0.8)])` / `transformer.unload_loras()`.

---

## 5. CLI Quick Reference

```bash
# Auth & diagnostics
quantfunc doctor [--check-update] [--json]
quantfunc auth set-key --stdin [--keyfile ...]
quantfunc auth status [--json]
quantfunc auth clear-key [--keyfile ...] [--json]

# Engine & LoRA tools
quantfunc install-engine [--device-idx 0] [--force]
quantfunc update-engine [--check] [--force]
quantfunc convert-lora --in in.safetensors --out out.safetensors
quantfunc estimate-vram model.safetensors --arch minimax_h3 --json

# Single-shot rendering (all 6 models, two-stage, neural upscaler, AV MP4, PNG)
quantfunc render --model minimax_h3 --model-id MiniMaxAI/MiniMax-H3 \
  --transformer-path h3.safetensors --prompt "..." --output out.mp4 \
  --resolution 768p --aspect-ratio 16:9 --two-stage \
  --upscaler neural --upscaler-sharpness 3 --two-stage-sharp \
  --sampler lcm --cas-strength 0.12 --sol-profile fast --attention-backend int8

quantfunc render --model minimax_h3_image --model-id MiniMaxAI/MiniMax-H3-Image \
  --transformer-path h3img.safetensors --vae-path h3vae.safetensors \
  --prompt "..." --width 1024 --height 1024 --output h3img.png

quantfunc render --model moss_image --model-id fnlp/MOSS-Image \
  --transformer-path moss.safetensors --vae-path moss_vae.safetensors \
  --prompt "..." --ref-latents-method index_timestep_zero_isolated \
  --rope-scale-x 1.0 --rope-scale-y 1.0 --output moss.png

# HTTP server (FastAPI/Uvicorn with automatic stdlib ThreadingHTTPServer fallback)
# Routes: GET /health, GET /v1/status, POST /v1/generate (supports sampler="lcm")
# Security: omit --lora-dir -> fail-closed LoRA sandbox (HTTP 403 on host paths)
quantfunc serve --model krea2 --model-id krea/krea-2 \
  --transformer-path krea2.safetensors --host 127.0.0.1 --port 8000 \
  [--lora-dir /srv/loras] [--strict-lora-registry] [--stdlib]
```

---

## 6. Guardrails

- Target architectures are **SM75, SM86, SM89, and SM120** (6 GB+ VRAM).
- Always refer to the proprietary 4-bit checkpoint format as **`QuantFunc INT4`** — never use internal implementation names or out-of-scope cloud/SaaS client descriptions.
- Keep `quantfunc.core`, `quantfunc.sampling`, `quantfunc.accelerate`, and `quantfunc.pipelines.http_server` strictly model-agnostic (zero model names even in docstrings or error strings).
