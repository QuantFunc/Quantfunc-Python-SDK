---
name: quantfunc
description: "Use QuantFunc Python SDK (v0.1.8 · Engine 0.0.27) for accelerated CUDA inference, universal QuantFuncVAE / load_vae, one-switch refs_speedup (incl. audio refs) across 10 reference-conditioning models, dual-transformer handoff, manual quantfunc update (zero auto-pull), scoped LoRA hot-swapping, ConvRot INT8 & Conv-VAE checkpoint conversion, audio-video MP4 export, and HTTP serving across all 13 model families on SM75/SM86/SM89/SM120 GPUs."
---

# QuantFunc Python SDK (`v0.1.8` · `Engine 0.0.27`)

Layered (`L0 -> L4`) drop-in acceleration runtime for PyTorch and Diffusers across consumer & prosumer NVIDIA GPUs (**SM75, SM86, SM89, SM120**, 6 GB+ VRAM, Linux & Windows, CUDA 12/13).

---

## 1. Installation & Offline Setup

```bash
pip install "quantfunc[all] @ git+https://github.com/QuantFunc/Quantfunc-Python-SDK.git"
# Optional targeted extras: [diffusers], [transformers], [hf], [modelscope], [video], [serve], [vae-fast]
quantfunc update           # explicitly install/update SHA-256-verified Engine 0.0.27 into ~/.cache/quantfunc/engine (Windows: %LOCALAPPDATA%\quantfunc\engine)
quantfunc doctor --json    # inspect SDK version, GPU/engine status, auth, optional deps
```

- **Explicit Manual Engine Updates (`quantfunc/native/installer.py`):** Runtime `import quantfunc`, `load_lib()`, and `from_pretrained()` default to `auto_install=False` with **zero silent downloads and zero background update threads**. Run `quantfunc update` (or `quantfunc install-engine` / `quantfunc update-engine`; add `--upgrade-pkg` to upgrade the Python package first) to download SHA-256-verified Engine `0.0.27` binaries into `~/.cache/quantfunc/engine/` (Linux) or `%LOCALAPPDATA%\quantfunc\engine\` (Windows; overridable via `QF_ENGINE_DIR`). Supports `--check`, `--dry-run`, `--source auto|github|modelscope`, `--version`, `--cuda`, `--sm`, `--base-url`, and `--allow-private-mirror` (`QF_ALLOW_PRIVATE_MIRROR=1`).
- **Official Checkpoints (`INT8 ConvRot`, `A8W4 ConvRot`, `SM120 NVFP4`):** Run **100% offline with zero API key**. Auto-detected by `AutoQuantFuncTransformer.from_pretrained(...)` and model loaders.
- **`QuantFunc INT4` Checkpoints:** Cache model metadata once on first load via `https://service.quantfunc.com`, then run **100% offline** with zero heartbeats. Configure via `QUANTFUNC_API_KEY` or `quantfunc auth set-key --stdin`; remove disk keys cleanly with `quantfunc auth clear-key [--keyfile] [--json]` (or `clear_api_key()`).
- **Air-Gapped Machines:** Automatic updates are disabled by default; `QF_AUTO_UPDATE=0` is preserved as a deprecated compatibility no-op alongside `QF_NATIVE_SO_PATH` and `QF_ENGINE_DIR`. Full network details: [`docs/NETWORK.md`](../../docs/NETWORK.md).

---

## 2. Architecture & Lazy Imports (`L0 -> L4`)

`import quantfunc` uses PEP 562 lazy loading — zero network I/O and zero eager imports of `diffusers`, `transformers`, `accelerate`, `huggingface_hub`, `modelscope`, `fastapi`, `uvicorn`, `av`, `imageio_ffmpeg`, `PIL`, `numpy`, or `safetensors`.

| Layer | Subpackages | Scope & Key Exports |
|---|---|---|
| **L0** | `quantfunc.native` | Frozen 57-symbol C-API (25 required core + optional `qf_vae_*`, 4-symbol `qf_vae_encode*`, audio VAE, cancel/progress/OOM callbacks, & 4-symbol `qf_enhance_*` on `Engine >= 0.0.27`; `has_native_vae_api`, `has_native_vae_encode_api`, `has_native_enhance_api`, `bind_optional_enhance`), `device_supports_native_bf16`, cooperative cancel (`CancelledError`, `set_cancel_callback`), load progress (`set_load_progress_callback`), manual Anti-SSRF HTTPS/SHA-256 installer, `QFEngineHandle`, `NativeVaeHandle` |
| **L1** | `quantfunc.core` | Model-agnostic (`torch`-free `sol.py`/`overrides.py`/`cond_select.py`, optional-torch `checkpoint_convert.py`): `SolConfig`, `ConditionSelectConfig`, `build_refs_speedup_config`, `resolve_refs_speedup_schedule`, `EngineConfig` (incl. `keep_host_backup`), `normalize_attention_backend`, `clear_api_key`, `convert_lora_file`, `preflight_lora_compatibility`, `build_conversion_plan` (2D ConvRot + 4D/5D Conv-VAE `int8_tensorwise`), `quant_ops.py` |
| **L2** | `quantfunc.models` | `QuantFuncBaseTransformer`, `AutoQuantFuncTransformer`, all **13 model adapters** (MiniMax-H3, MiniMax-H3-Image, MOSS-Image, LTX-2.5, Krea-2, Qwen-Image-2.1, Qwen-Image 60L, Wan 2.2 + `Wan22DualExpertRouter`, FLUX.2, FLUX.3, Ideogram 4.6 dev, Z-Image, FIBO 2.0), universal `QuantFuncVAE` / `QuantFuncFastVAE` / `load_vae(...)`, and `QuantFuncMiniMaxH3VideoVAE` |
| **L3a** | `quantfunc.accelerate` | `attach_session_hooks` (single & dual-transformer per-xfm relative cursor + stage-split/alternating handoff), `detach_session_hooks`, `pipe_session`, `apply_cache_on_pipe`, `apply_sol_on_pipe`, `enable_offload`, `request_scope` |
| **L3b** | `quantfunc.sampling` | Model-agnostic sampling: `FlowMatchResMultistepScheduler`, `FlowMatchLCMScheduler`, `use_lcm_scheduler`, `build_logit_normal_sigmas`, `InterpolateLatentUpscaler`, `apply_image_cas`, `interpolate_anchor_sigmas`, `MultiStageRunner`, `StageSpec` |
| **L3c** | `quantfunc.enhance` | Model-agnostic native region detection/tracking & crop/stitch refinement (`FaceDetectConfig`, `RegionRefineConfig`, `FaceRefineConfig`, `RegionTrackBundle`, `SdkRefineBackend`, `detect_face_tracks`, `refine_regions`) + progressive AV sigma solver & handoff (`solve_progressive_sigmas`, `progressive_handoff_av`) |
| **L4a** | `quantfunc.pipelines` | Model loaders & two-stage factories (with `face_refine` / `apply_face_refine` across all 14 pipelines), FP32 2D/3D `MiniMaxH3NeuralLatentUpscaler` (`SHARPNESS_DEFAULT=1`), H3 4-step zero-restart progressive AV handoff (`build_h3_progressive_sigmas`, `handoff_h3_progressive_av`), `LTX2NeuralLatentUpscaler`, `resolve_video_resolution`, `pil_to_tensor`, `export_av_mp4`, `ServingPipeline`, `ServingHTTPController`, `build_app`, `build_stdlib_server` |
| **L4b** | `quantfunc.cli` | `quantfunc` CLI entrypoint |

---

## 3. Model Recipes

### MiniMax-H3 (`FL2VA` / `Ref2VA`, 32 kHz AV)
- **Single-stage (`480p 1:1 = 640x640`) or Two-stage (`768p 16:9`):**
  - `FL2VA` two-stage uses `2.0x` (`672x384 -> 1344x768`); `Ref2VA` two-stage uses `1.5x` (`896x512 -> 1344x768`).
  - Use `resolve_video_resolution(resolution, aspect_ratio, upscale_factor)` (`320p`/`480p`/`720p`/`768p`/`1080p` × 9 aspect ratios).
- **Native C++ 4-SM H3 Video VAE (`QuantFuncMiniMaxH3VideoVAE`):**
  - Pass `vae_path=...` to `load_minimax_h3_pipeline(...)` or load directly via `QuantFuncMiniMaxH3VideoVAE.from_pretrained(..., backend="auto"|"native"|"python")` (env override: `QF_VAE_BACKEND`).
  - Supports lightweight video VAE (`1.31×–6.24×` speedup, `52.47–54.83 dB` PSNR vs untiled same-architecture Python baseline, `124f 768×768`), standard video VAE (`1.07×–1.33×` speedup, `52.72–55.75 dB` PSNR, `1.95×–2.15×` lower peak VRAM vs untiled same-architecture Python baseline), and FP16/BF16 with automatic PyTorch fallback and exact `unload_vram() -> 0 -> reload` (`max_abs=0.0`).
- **Keyframes, Reference Images & Audio Conditioning:** Always encode images via `encode_h3_image_latent(pipe, image_or_path, width, height)` (handles 24ch `latents_mean/std` and fails closed if VAE is missing). Never pass raw 3-channel RGB tensors to `set_av_conditions`. Supports `audio_ref_step_gating` and `--audio-cond-noise-aug` (`set_audio_cond_noise_aug`, `[0, 1]`).
- **Flex Scheduler & LCM Sampler:**
  - `build_h3_flex_sigmas(steps, schedule="standard"|"two_stage_sharp", shift=12.0)` supports `6..10` steps (`6` steps with `--flex-6step`, `8` steps `3+5` with default two-stage).
  - Use `scheduler="lcm"` (`FlowMatchLCMScheduler`) when running Flex 6-step or `two_stage_sharp`.
- **Two-Stage FP32 2D/3D Neural Upscaler, 4-Step Progressive Handoff & Post-Decode Sharpening:**
  - `make_minimax_h3_two_stage_stages(variant="fl2va"|"ref2va", upscaler="neural"|"interp", upscaler_model_path=..., upscaler_sharpness=1, cas_strength=None, num_frames=124)` auto-detects 2D/3D `MiniMaxH3NeuralLatentUpscaler` checkpoints (`SHARPNESS_DEFAULT=1`, FP32-default compute; fallback `nearest-exact` / `bislerp`, `canvas_multiple=32`), supports optional `face_refine`, and runs built-in post-decode sharpening via `apply_image_cas` for non-neural paths (disabled automatically after neural upscaling; overridable via `QUANTFUNC_H3_CAS_STRENGTH`) while preserving `result.audio`.
  - For 4-step zero-restart AV continuation across resolutions, use `build_h3_progressive_sigmas(...)` and `handoff_h3_progressive_av(...)` (`Engine >= 0.0.27`).
- **Export:** `export_av_mp4(result.frames, audio=result.audio, output_path="out.mp4", fps=24.0, audio_sample_rate=32000)`.

### MiniMax-H3-Image (`PDD`, T2I & Image Editing, requires `Engine >= 0.0.25`)
- **Zero API Key & Pure-Dense Default:** Uses `QuantFuncMiniMaxH3ImageTransformer2DModel` (`arch="minimax_h3_image"`, `min_engine_version="0.0.25"`) and `load_minimax_h3_image_pipeline(..., vae_path=..., scheduler="euler")` with `FlowMatchResMultistepScheduler(sampler_mode="euler", shift=1.0)`.
- **PDD Schedule Interpolation:** `build_h3_image_sigmas(steps, pdd_sigmas=transformer.pdd_sigmas)` interpolates the checkpoint's PDD anchor grid (default `6` steps, `CFG=1.0`, `1024x1024`, also supporting `1/4/8/12/20` steps, `2048x2048`, and odd latent sizes such as `1008x1008`).
- **Editing & Native Still-Frame Image VAE:** Pass single or multiple reference images (`image=...`) encoded via `encode_h3_image_latent`; decodes `T=1` outputs via `QuantFuncMiniMaxH3VideoVAE` supporting MiniMax-H3 image VAEs (`minimax_h3_image_vae_fp16.safetensors`, `1024×1024`, `54.77–71.5 dB` PSNR, `−14.4%` to `−19.0%` peak VRAM vs Python across `SM120 −14.39%`, `SM89 −15.28%`, `SM86 −17.29%`, `SM75 −18.96%`, exact `unload_vram() -> 0 -> reload` `max_abs=0.0`) with native 4-SM C-API decode and automatic PyTorch fallback.
- **Audio/Mask Fail-Closed:** Strictly image-only — audio inputs, `keyframes`, `denoise_mask`, `control`, and `batch != 1` fail closed with `ValueError`.

### MOSS-Image (T2I & Multi-Format Editing, requires `Engine >= 0.0.25`)
- **Zero API Key & Pure-Dense Default:** Uses `QuantFuncMOSSImageTransformer2DModel` (`arch="moss_image"`, `min_engine_version="0.0.25"`, dynamic `1x..4x` channel detection) and `load_moss_image_pipeline(..., vae_path=...)` (`20` steps, `CFG=3.0`, `shift=5.0`, `res_multistep` or `euler`).
- **Conditioning Controls:**
  - Supports `ref_latents` + 4-value `ref_latents_method` allowlist (`"index_timestep_zero_isolated"`, `"index_timestep_zero_text_start"`, `"index_timestep_zero"`, `"index"`; `"offset"` is rejected), `rope_options` (`scale_x`, `scale_y`, `shift_t`, `shift_y`, `shift_x`), `context_attention_bias`, and widened-channel `concat_latent_image`.
  - Persistent construction defaults (`set_ref_latents_method(..., persistent=True)`, `set_rope_options(..., persistent=True)`) survive `reset_request_state()` across `ServingPipeline` requests.

### LTX-2.5 (`22B AV`, 24 kHz AV)
- **Clean Audio under `attention_backend="auto"`:** Engine `0.0.25` includes automatic speech-fidelity protection under default `auto` (`i4xi8`), reducing 97-frame speech distortion by **`65.6%` (SM89)**, **`30.1%` (SM120)**, and **`28.7%` (SM75)** at unchanged step latency across SM75–SM120.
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

### v0.0.27 New Model Families (7 Families) & Universal Fast VAE (`QuantFuncVAE` / `load_vae`)
- **Universal Fast VAE (`load_vae` / `QuantFuncVAE` / `QuantFuncFastVAE`, requires `Engine >= 0.0.27`):** Unified Diffusers-compatible `.decode` / `.encode` / `.decode_tiled` / `.encode_tiled` / `.config` acceleration for 2D AutoencoderKL (`FLUX.2`, `FLUX.1`, `SDXL/SD3`) and 3D Causal Conv-ResNet VAEs (`Wan 2.1/2.2`, `Qwen-Image`, `Qwen-Image-2.1`, `Krea-2`, `MOSS-Image`, `Z-Image`, `Ideogram 4.6`, `FIBO 2.0`), while transparently delegating MiniMax-H3 VAE checkpoints to `QuantFuncMiniMaxH3VideoVAE`.
- **Qwen-Image / Qwen-Image-Edit (60L):** `QuantFuncQwenImageTransformer2DModel` & `load_qwen_image_pipeline(...)` (T2I / 2512 / Edit 2509 & 2511 / Layered RGBA with `additional_t_cond` and `refs_speedup`; strictly isolated from `Qwen-Image-2.1`).
- **Wan 2.2 (A14B T2V/I2V High+Low & TI2V 5B):** `QuantFuncWanTransformer3DModel`, `Wan22DualExpertRouter`, & `load_wan_pipeline(...)` with `rope_options.scale_t` and dual-transformer handoff (`keep_host_backup`, `peer_handoff_context`). Explicitly supports **Wan 2.2 only** (Wan 2.1 checkpoints fail closed).
- **FLUX.2 (Klein 4B/9B & Dev 32B) & FLUX.3 Image (5.6B Base/Distilled):** `QuantFuncFlux2Transformer2DModel` / `load_flux2_pipeline` (`guidance`, `offset`/`uxo` ref placement, `refs_speedup`) and `QuantFuncFlux3Transformer2DModel` / `load_flux3_pipeline` (`sample_sigmas`, `refs_speedup`).
- **Ideogram 4.6 dev, Z-Image (Turbo/Base/Omni) & FIBO 2.0:** `load_ideogram46_pipeline` (`build_logit_normal_sigmas`, **4.6 dev only**, rejects 4.0), `load_zimage_pipeline` (Turbo/Base/Omni + `refs_speedup`), and `load_fibo2_pipeline` (`briaai/Fibo-2.0-dev` & `edit-turbo`, `build_fibo2_sigmas`, `refs_speedup`).

---

## 4. Sparse Profiles, Attention Backends, LoRAs, Low-VRAM & Cancellation

- **Condition Token Selection & One-Switch `refs_speedup` (`Engine >= 0.0.26` / `0.0.27`):**
  - Pass `refs_speedup=True` (or `transformer.set_refs_speedup(True)`, or CLI `--refs-speedup`) across all **10 supported models**: `MiniMax-H3`, `MiniMax-H3-Image`, `Qwen-Image-2.1`, `MOSS-Image`, `Qwen-Image (60L)`, `FLUX.2`, `FLUX.3`, `Ideogram 4.6 dev`, `Z-Image (Omni)`, and `FIBO 2.0` (fail-closed `UnsupportedError` on `Krea-2` / `LTX-2.5` / `Wan 2.2`).
  - Explicit `ConditionSelectConfig` (`condition_select=...`) strictly overrides `refs_speedup` with zero mask merging; `MiniMax-H3` automatically resolves adaptive dense-tail schedules (including two-stage Stage 1 non-terminal `static/0` and Stage 2 terminal `dts=1|2`, with CLI `--split-step` defaulting to `1` for `<= 5` steps and `3` for `6..10` steps).
  - Text-only or disabled runs emit zero selection keys and stay compatible with `Engine 0.0.25`.
- **Sparse Attention (`SolConfig.from_profile`):** `"off"` | `"balanced"` | `"quality"` | `"fast"`.
  - Defaults use `first_steps_dense=1`; `"fast"` sets `last_steps_dense=0`, while `"balanced"`/`"quality"` set `last_steps_dense=1`; short schedules (`<= 6` steps) automatically set `plan_interval=1` unless overridden.
  - `--sol-tau` / `SolConfig.from_legacy` are deprecated.
- **Attention Backends (`normalize_attention_backend`):** `"auto"` (usually `i4xi8`), `"int8"` (compatibility aliases normalized automatically, e.g. `"sage"`), `"i4xi8"` (`"int4_pv8"`), `"int4"`, `"fp16"` (`"native"`, `"flash"`, `"fp16_native"`).
- **LoRA Conversion, Preflight & Hot-Swap:**
  - CLI: `quantfunc convert-lora --in kohya.safetensors --out canonical.safetensors`
  - Preflight & Runtime (`1.8 ms`): `transformer.preflight_lora("style.safetensors")` checks family/trunk compatibility without crashing; `transformer.set_loras([("style.safetensors", 0.8)])` / `transformer.unload_loras()`.
- **Universal 6 GB+ Streaming & LoRA Block-Streaming Offload (`Engine >= 0.0.25`):**
  - `enable_offload(pipe, mode="low_vram")` + synchronous `qf_set_host_oom_reclaim_cb` (`torch.cuda.empty_cache()` outside allocator locks) + automatic block-streaming LoRA offload for attached LoRAs on low-VRAM / constrained-budget GPUs (`max_abs=0.0` vs fused weights), preventing OOM across all 13 model families (`MiniMax-H3 INT8 + LoRA + native video VAE 124f` verified zero-OOM at `5.5 GiB` free VRAM on T4/A10G with `resident_after_unload_bytes=0`, plus `11/11` E2E on physical RTX 5060 Ti 8 GiB).
- **Cooperative Cancellation & Load Progress (`CancelledError` / `set_load_progress_callback`):**
  - Register a callback via `quantfunc.native.set_cancel_callback(lib, fn)` (check availability via `has_cancel_callback_api(lib)`). Returning truthy/non-zero aborts active native C++ execution cleanly (`~0.27 s` abort latency at `768p`) with `quantfunc.CancelledError` (`QF_ERR_CANCELLED`), while remaining 100% backward-compatible on older engines (`returns False`).
  - Register a progress callback via `quantfunc.set_load_progress_callback(lib, fn)` (check via `has_load_progress_callback_api(lib)`) to track native checkpoint loading stages on `Engine >= 0.0.26`.

---

## 5. CLI Quick Reference

```bash
# Auth & diagnostics
quantfunc doctor [--check-update] [--json]
quantfunc auth set-key --stdin [--keyfile ...]
quantfunc auth status [--json]
quantfunc auth clear-key [--keyfile ...] [--json]

# Engine, LoRA & checkpoint conversion tools
quantfunc update [--check] [--dry-run] [--engine-only | --upgrade-pkg] [--version X.Y.Z] [--source auto|github|modelscope] [--cuda 12|13] [--sm 89] [--base-url URL] [--allow-private-mirror] [--force] [--json]
quantfunc install-engine [--device-idx 0] [--force]
quantfunc update-engine [--check] [--force]
quantfunc convert-lora --in in.safetensors --out out.safetensors
quantfunc convert-checkpoint --in in.safetensors --inspect [--json]
quantfunc convert-checkpoint --in in.safetensors --out out.safetensors [--verify]
quantfunc convert-int8 --in in.safetensors --out out.safetensors
quantfunc estimate-vram model.safetensors --arch minimax_h3 --json

# Single-shot rendering (all 13 model families, native FastVAE / H3 VAE, two-stage, neural upscaler, AV MP4, PNG)
quantfunc render --model minimax_h3 --model-id MiniMaxAI/MiniMax-H3 \
  --transformer-path h3.safetensors --vae-path h3vae.safetensors --prompt "..." --output out.mp4 \
  --resolution 768p --aspect-ratio 16:9 --two-stage [--split-step 1] [--refs-speedup] \
  --upscaler neural --upscaler-sharpness 1 --two-stage-sharp \
  --sampler lcm --sol-profile fast --attention-backend int8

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
  [--refs-speedup] [--lora-dir /srv/loras] [--strict-lora-registry] [--stdlib]
```

---

## 6. Guardrails

- Target architectures are **SM75, SM86, SM89, and SM120** (6 GB+ VRAM).
- Always refer to the proprietary 4-bit checkpoint format as **`QuantFunc INT4`** — never use internal implementation names or out-of-scope cloud/SaaS client descriptions.
- Keep `quantfunc.core`, `quantfunc.sampling`, `quantfunc.accelerate`, `quantfunc.enhance`, and `quantfunc.pipelines.http_server` strictly model-agnostic (zero model names even in docstrings or error strings).
