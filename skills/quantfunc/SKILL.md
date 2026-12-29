---
name: quantfunc
description: "Use QuantFunc Python SDK (v0.1.13 · Engine 0.0.31) across 21 model families / 45 models (incl. SCAIL-2, Kandinsky ImageSR 2.0 & Kandinsky 6.0 Video SR 2.0) for accelerated CUDA inference, FastClipEncoder (#86..#94) + clip-convert, multi-GPU ParallelConfig, PSSR & Open-H3-Regenerate 4K, SeedVR2 / RelayVSR / FlashVSR upscalers, LTX-2.5 3-VAE Native FastVAE (14/14), Face Refine v2 + refine_steps / refine_step_pct, flexible offline/online licensing, manual signed-manifest update (--mirror), and HTTP serving on SM75/SM86/SM89/SM120 GPUs."
---

# QuantFunc Python SDK (`v0.1.13` · `Engine 0.0.31`)

Layered (`L0 -> L4`) drop-in acceleration runtime for PyTorch and Diffusers across consumer & prosumer NVIDIA GPUs (**SM75, SM86, SM89, SM120**, 6 GB+ VRAM, single & multi-GPU, Linux & Windows, CUDA 12/13).

---

## 1. Installation & Offline Setup

> **Dedicated Install & Update Skills + Runtime Dependency Guide:**
> - **Fresh Install & Official `cu12`/`cu13` Runtime Setup:** [`skills/quantfunc_install/SKILL.md`](../quantfunc_install/SKILL.md)
> - **Safe SDK & Engine Update / Rollback:** [`skills/quantfunc_update/SKILL.md`](../quantfunc_update/SKILL.md)
> - **Human-Readable Setup & Update Manual:** [`docs/RUNTIME_DEPS_INSTALL.md`](../../docs/RUNTIME_DEPS_INSTALL.md)

```bash
pip install "quantfunc[all] @ git+https://github.com/QuantFunc/Quantfunc-Python-SDK.git"
# Optional targeted extras: [diffusers], [transformers], [hf], [modelscope], [video], [serve], [vae-fast]
quantfunc update [--mirror auto|global|cn]  # explicitly install/update cryptographically verified Engine 0.0.31 from https://releases.quantfunc.com/engine into ~/.cache/quantfunc/engine
quantfunc doctor --print-gpu-id --json       # inspect SDK version, GPU hardware ID, engine status, and deps
```

- **Explicit Manual Engine Updates (`quantfunc/native/installer.py`):** Runtime `import quantfunc`, `load_lib()`, and `from_pretrained()` default to `auto_install=False` with **zero silent downloads and zero background update threads**. Run `quantfunc update` (or `quantfunc install-engine` / `quantfunc update-engine`; add `--upgrade-pkg` to upgrade the Python package first) to install Engine `0.0.31` binaries from Cloudflare R2 (`https://releases.quantfunc.com/engine`, zero GitHub REST API calls, `--mirror auto|global|cn` honoring `QF_ENGINE_MIRROR`) — **live now (`v0.0.28+`)**: signed single-file manifest verified offline against pinned release public keys + dual-floor anti-downgrade + hardened HTTP Range resume (`206 Partial Content`) + whole-file SHA-256; **coming soon (next release)**: hardware-backed **Google Cloud & SSL.com** Windows `MYNDEER LLC` Authenticode + RFC 3161 timestamp, auto-enforced via native Win32 `WinVerifyTrust` (zero external shell subprocesses) once flipped on in the signed release manifest with zero client update required — into `~/.cache/quantfunc/engine/` (Linux) or `%LOCALAPPDATA%\quantfunc\engine\` (Windows; overridable via `QF_ENGINE_DIR`). Supports `--check`, `--dry-run`, `--source auto|r2|cn` (retired `github`/`modelscope` engine sources fail closed; `[modelscope]` extra remains supported for optional model weights), `--mirror auto|global|cn`, `--version` (signed R2 rollback), `--cuda`, `--sm`, `--base-url`, `--allow-private-mirror` (`QF_ALLOW_PRIVATE_MIRROR=1`), and `QF_ENGINE_OFFLINE_MANIFEST=1` (strict zero-egress air-gap mode).
- **Single-GPU Official Formats & Local Inference (`INT8 ConvRot`, `A8W4 ConvRot`, `SM120 NVFP4`, dense `BF16/FP16`, plus local community / non-commercial weights under upstream terms):** **100% offline, 0 network requests, zero hostname collection, zero API key required**. Auto-detected by `AutoQuantFuncTransformer.from_pretrained(...)` and model loaders.
- **Authenticated Workflows & Multi-GPU (`ParallelConfig` / `world_size > 1`):** Manage via `quantfunc license activate` / `refresh` / `status` or `QUANTFUNC_API_KEY` / `quantfunc auth set-key --stdin`, with self-service device management at `https://www.quantfunc.com/account` (see [`THIRD_PARTY_NOTICES.md`](../../THIRD_PARTY_NOTICES.md)). Ephemeral cloud containers (AutoDL / RunPod / Modal) can set `QF_LICENSE_MODE=cloud_lease` + `QUANTFUNC_API_KEY`. OS hostnames are never collected or transmitted; only an anonymous GPU hardware-derived Device ID (inspectable via `quantfunc doctor --print-gpu-id` / `[QuantFunc] Device ID`) is used for Account Portal device identification. Clear local keys cleanly with `quantfunc auth clear-key [--keyfile] [--json]`.
- **Air-Gapped Machines:** Automatic updates are disabled by default; `QF_AUTO_UPDATE=0` is preserved as a deprecated compatibility no-op alongside `QF_NATIVE_SO_PATH` and `QF_ENGINE_DIR`. Full network details: [`docs/NETWORK.md`](../../docs/NETWORK.md).

---

## 2. Architecture & Lazy Imports (`L0 -> L4`)

`import quantfunc` uses PEP 562 lazy loading — zero network I/O and zero eager imports of `diffusers`, `transformers`, `accelerate`, `huggingface_hub`, `modelscope`, `fastapi`, `uvicorn`, `av`, `imageio_ffmpeg`, `PIL`, `numpy`, or `safetensors`.

| Layer | Subpackages | Scope & Key Exports |
|---|---|---|
| **L0** | `quantfunc.native` | Frozen **97-symbol** C-API (**ABI `17`**, `Engine >= 0.0.28`: `25` core + `#26..#57` VAE/callback/enhance + `#58..#97` AudioVAE Ex, Upscaler, VSR, Multi-GPU `fork_rank_view`, `qf_enhance_flow_lock`, hardware/license queries, Fast CLIP `qf_clip_*`, `#95/#96` capability/policy JSON introspection, and optional `#97` `qf_get_vram_telemetry_json`), safe optional degradation on `< 0.0.28`, `CREATE_CONFIG_ALLOWLIST=23`, `SESSION_OPTIONS_ALLOWLIST=50`, `FORBIDDEN_CREATE_KEYS=26` (`ref_mask_flag`, `step_cache_diff_beta` gated on `Engine >= 0.0.31`), static `engine_manifest.json` installer, Windows `WinVerifyTrust`, `QFEngineHandle`, `RankPinnedEngineHandle`, `NativeAudioVaeHandle`, `NativeUpscalerHandle`, `NativeClipHandle` |
| **L1** | `quantfunc.core` | Model-agnostic (`torch`-free `sol.py`/`overrides.py`/`cond_select.py`): `ParallelConfig`, `normalize_parallel_config`, `refine_steps_to_pct`, `validate_refine_options`, `SolConfig`, `ConditionSelectConfig`, `build_refs_speedup_config`, `resolve_refs_speedup_schedule`, `EngineConfig`, `normalize_attention_backend`, `clear_api_key`, `set_plugin_code`, `get_plugin_code`, `convert_lora_file`, `preflight_lora_compatibility`, `build_conversion_plan` |
| **L2** | `quantfunc.models` | `QuantFuncBaseTransformer`, `AutoQuantFuncTransformer`, all **14 generative + 6 native upscaler (20 concrete engine)** architectures (adding `SCAIL-2`, `PSSR`, `SeedVR2`, `RelayVSR`, `FlashVSR`, `Kandinsky ImageSR 2.0`, `Kandinsky 6.0 Video SR 2.0`, `FLUX.2 Klein 9B` hints), universal `FastClipEncoder` / `load_fast_clip` (7 native text-encoder architectures covering `Qwen3-4B/8B`, `Qwen3-VL`, `Qwen2.5-VL`, `Mistral`, `Llama`, `Gemma-3`, `Gemma-4`, `UMT5-XXL`; `Qwen3.5-9B` not yet in Phase 1), universal `QuantFuncVAE` / `QuantFuncAudioVAE` (`ltx25_video_na`, `ltx25_video_conv`, `ltx25_audio`) / `load_vae(...)`, and `QuantFuncMiniMaxH3VideoVAE` (with multi-GPU `parallel_rank_pin`) |
| **L3a** | `quantfunc.accelerate` | `attach_session_hooks` (single & dual-transformer per-xfm relative cursor + stage-split/alternating handoff), `detach_session_hooks`, `pipe_session`, `apply_cache_on_pipe`, `apply_sol_on_pipe`, `enable_offload`, `request_scope` |
| **L3b** | `quantfunc.sampling` | Model-agnostic sampling: `FlowMatchResMultistepScheduler`, `FlowMatchLCMScheduler`, `use_lcm_scheduler`, `build_logit_normal_sigmas`, `InterpolateLatentUpscaler`, `apply_image_cas`, `interpolate_anchor_sigmas`, `MultiStageRunner`, `StageSpec` |
| **L3c** | `quantfunc.enhance` | Model-agnostic native region detection/tracking & Face Refine v2 (`FaceDetectConfig`, `RegionRefineConfig`, `FaceRefineConfig`, `RegionTrackBundle`, `SdkRefineBackend`, `CallbackRefineBackend` with RePaint mask & de-inflated linear `refine` / boosted `redraw` sigmas; user-supplied InsightFace ONNX `2.5g_bnkps.onnx` / `w600k_mbf.onnx` pretrained weights are Non-Commercial Research Only) + progressive AV sigma solver & handoff (`solve_progressive_sigmas`, `progressive_handoff_av`) |
| **L4a** | `quantfunc.pipelines` | All generative pipelines + `QuantFuncPSSRPipeline`, `QuantFuncOpenH3RegeneratePipeline`, `QuantFuncSeedVR2Pipeline`, `QuantFuncRelayVSRPipeline`, `QuantFuncFlashVSRPipeline`, `QuantFuncKandinskyImageSRPipeline`, `QuantFuncKandinskyVideoSRPipeline` (incl. fail-closed `ensure_safetensors_artifact`), multi-GPU `with_rank_pin` pass-through, `MiniMaxH3NeuralLatentUpscaler` (2D/3D + native `#64..#71`), `export_av_mp4`, `ServingPipeline`, `http_server` |
| **L4b** | `quantfunc.cli` | `quantfunc` CLI entrypoint |

---

## 3. Model Recipes

### MiniMax-H3 (`FL2VA` / `Ref2VA`, 32 kHz AV)
- **Single-stage (`480p 1:1 = 640x640`) or Two-stage (`768p 16:9`):**
  - Both `FL2VA` (`672x384 -> 1344x768`) and `Ref2VA` (`672x384 -> 1344x768`) two-stage default to **`2.0x`** (`Engine >= 0.0.28` 3D `MiniMaxH3NeuralLatentUpscaler` / `NativeUpscalerHandle`).
  - Use `resolve_video_resolution(resolution, aspect_ratio, upscale_factor)` (`320p`/`480p`/`720p`/`768p`/`1080p` × 9 aspect ratios).
- **Native C++ 4-SM H3 Video VAE (`QuantFuncMiniMaxH3VideoVAE`):**
  - Pass `vae_path=...` to `load_minimax_h3_pipeline(...)` or load directly via `QuantFuncMiniMaxH3VideoVAE.from_pretrained(..., backend="auto"|"native"|"python")` (env override: `QF_VAE_BACKEND`).
  - Supports lightweight video VAE (`1.31×–6.24×` speedup, `52.47–54.83 dB` PSNR vs untiled same-architecture Python baseline, `124f 768×768`), standard video VAE (`1.07×–1.33×` speedup, `52.72–55.75 dB` PSNR, `1.95×–2.15×` lower peak VRAM vs untiled same-architecture Python baseline), and FP16/BF16 with automatic PyTorch fallback and exact `unload_vram() -> 0 -> reload` (`max_abs=0.0`).
- **Keyframes, Reference Images & Audio Conditioning:** Always encode images via `encode_h3_image_latent(pipe, image_or_path, width, height)` (handles 24ch `latents_mean/std` and fails closed if VAE is missing). Never pass raw 3-channel RGB tensors to `set_av_conditions`. Supports `audio_ref_step_gating` and `--audio-cond-noise-aug` (`set_audio_cond_noise_aug`, `[0, 1]`).
- **Flex Scheduler & LCM Sampler:**
  - `build_h3_flex_sigmas(steps, schedule="standard"|"two_stage_sharp"|"curved_4step"|"simple", shift=12.0)` supports `4` and `6..10` steps (`4`-step single-stage `res_multistep`+`simple`, `4`-step two-stage `standard`, `6`-step `lcm`, `8`-step `3+5` default two-stage with `standard` schedule).
  - `load_minimax_h3_pipeline(...)`, `quantfunc render --model minimax_h3`, and `quantfunc serve --model minimax_h3` default to `scheduler="lcm"` (`FlowMatchLCMScheduler`); pass `scheduler="res_multistep"` to override explicitly.
- **Two-Stage 2D/3D Neural Upscaler, 4-Step Progressive Handoff & Post-Decode Sharpening:**
  - `make_minimax_h3_two_stage_stages(variant="fl2va"|"ref2va", upscaler="neural"|"interp", upscaler_model_path=..., upscaler_sharpness=1, cas_strength=None, num_frames=124)` auto-detects 3D/2D `MiniMaxH3NeuralLatentUpscaler` checkpoints (defaulting to 3D `minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors`, `SHARPNESS_DEFAULT=1`, `bfloat16`-default compute on SM >= 8.0 CUDA GPUs with Engine `>= 0.0.31` and `float32` on Engine `< 0.0.31`, SM < 8.0, and CPU; fallback `nearest-exact` / `bislerp`, `canvas_multiple=32`), supports optional `face_refine`, and runs built-in post-decode sharpening via `apply_image_cas` for non-neural paths (disabled automatically after neural upscaling; overridable via `QUANTFUNC_H3_CAS_STRENGTH`) while preserving `result.audio`.
  - For 4-step zero-restart AV continuation across resolutions, use `build_h3_progressive_sigmas(...)` and `handoff_h3_progressive_av(...)` (`Engine >= 0.0.27`).
- **Export:** `export_av_mp4(result.frames, audio=result.audio, output_path="out.mp4", fps=24.0, audio_sample_rate=32000)`.

### MiniMax-H3-Image (`PDD`, T2I & Image Editing, requires `Engine >= 0.0.25`)
- **Zero API Key & Pure-Dense Default:** Uses `QuantFuncMiniMaxH3ImageTransformer2DModel` (`arch="minimax_h3_image"`, `min_engine_version="0.0.25"`) and `load_minimax_h3_image_pipeline(..., vae_path=..., scheduler="euler")` with `FlowMatchResMultistepScheduler(sampler_mode="euler", shift=1.0)`.
- **PDD Schedule Interpolation:** `build_h3_image_sigmas(steps, pdd_sigmas=transformer.pdd_sigmas)` interpolates the checkpoint's PDD anchor grid (default `6` steps, `CFG=1.0`, `1024x1024`, also supporting `1/4/8/12/20` steps, `2048x2048`, and odd latent sizes such as `1008x1008`).
- **Editing & Native Still-Frame Image VAE:** Pass single or multiple reference images (`image=...`) encoded via `encode_h3_image_latent`; decodes `T=1` outputs via `QuantFuncMiniMaxH3VideoVAE` supporting MiniMax-H3 image VAEs (`minimax_h3_image_vae_fp16.safetensors`, `1024×1024`, `54.77–71.5 dB` PSNR, `−14.4%` to `−19.0%` peak VRAM vs Python across `SM120 −14.39%`, `SM89 −15.28%`, `SM86 −17.29%`, `SM75 −18.96%`, exact `unload_vram() -> 0 -> reload` `max_abs=0.0`) with native 4-SM C-API decode and automatic PyTorch fallback.
- **Audio/Mask Fail-Closed:** Strictly image-only — audio inputs, `keyframes`, `denoise_mask`, `control`, single-GPU `batch != 1`, and any `batch > 2` fail closed with `ValueError` (2-GPU CFG parallel supports `batch == 2` on `Engine >= 0.0.30`).

### MOSS-Image (T2I & Multi-Format Editing, requires `Engine >= 0.0.25`; 4-step `QuantFunc INT4` / `NVFP4` & step-level refinement require `Engine >= 0.0.28`)
- **4-Step Distilled Default & Step-Level Refinement:** Uses `QuantFuncMOSSImageTransformer2DModel` (`arch="moss_image"`, dynamic `1x..4x` channel detection) and `load_moss_image_pipeline(..., vae_path=...)` — recommended **`4` steps, `CFG=1.0`** with `moss_{t2i,edit}_4steps_quantfunc_{int4,nvfp4}.safetensors` (defaults to step-0 refinement on `Engine >= 0.0.28`; tune with intuitive `refine_steps=1` [`0..64`], pass `refine_steps=0` or legacy `refine_step_pct=0.0` to disable; dense non-distilled checkpoints also supported).
- **Conditioning Controls:**
  - Supports `ref_latents` + 4-value `ref_latents_method` allowlist (`"index_timestep_zero_isolated"`, `"index_timestep_zero_text_start"`, `"index_timestep_zero"`, `"index"`; `"offset"` is rejected), `rope_options` (`scale_x`, `scale_y`, `shift_t`, `shift_y`, `shift_x`), `context_attention_bias`, and widened-channel `concat_latent_image`.
  - Persistent construction defaults (`set_ref_latents_method(..., persistent=True)`, `set_rope_options(..., persistent=True)`) survive `reset_request_state()` across `ServingPipeline` requests.

### LTX-2.5 (`22B AV`, 24 kHz AV)
- **Clean Audio & 3-VAE Native FastVAE (`Engine >= 0.0.28`):** Engine `0.0.28` adds LTX-2.5 native video (`ltx25_video_na`, `ltx25_video_conv`) and audio (`ltx25_audio`, `QuantFuncAudioVAE`) FastVAE support alongside automatic speech-fidelity protection under `attention_backend="auto"`, cutting 97-frame speech distortion by **`65.6%` (SM89)**, **`30.1%` (SM120)**, and **`28.7%` (SM75)**.
- **Deterministic Scheduler Guard:** `load_ltx25_pipeline(..., deterministic_scheduler=True)` invokes `ensure_deterministic_scheduler(pipe)` **after** `finalize_pipeline_load`, replacing stochastic schedulers (`LCM`/`DDPM`/`Ancestral`/`SDE`) while preserving `shift` and session hooks.
- **Two-Stage & Frozen Audio Restoration:**
  - `make_ltx25_two_stage_stages(upscaler=LTX2NeuralLatentUpscaler(...), distilled=True|False, freeze_audio_in_stage2=True)` uses `LTX25_STAGE1_DISTILLED_SIGMAS` (8 steps when `distilled=True`, else 20 steps) and `LTX25_STAGE2_SIGMAS = (0.909375, 0.725, 0.421875, 0.0)`, restoring Stage-1 audio before `audio_vae.decode` + `vocoder`.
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
  - `enable_offload(pipe, mode="low_vram")` + synchronous `qf_set_host_oom_reclaim_cb` (`torch.cuda.empty_cache()` outside allocator locks) + automatic block-streaming LoRA offload for attached LoRAs on low-VRAM / constrained-budget GPUs (`max_abs=0.0` vs fused weights), preventing OOM across all 14 generative families (21 total families / 45 models; `MiniMax-H3 INT8 + LoRA + native video VAE 124f` verified zero-OOM at `5.5 GiB` free VRAM on T4/A10G with `resident_after_unload_bytes=0`, plus `11/11` E2E on physical RTX 5060 Ti 8 GiB).
- **Cooperative Cancellation & Load Progress (`CancelledError` / `set_load_progress_callback`):**
  - Register a callback via `quantfunc.native.set_cancel_callback(lib, fn)` (check availability via `has_cancel_callback_api(lib)`). Returning truthy/non-zero aborts active native C++ execution cleanly (`~0.27 s` abort latency at `768p`) with `quantfunc.CancelledError` (`QF_ERR_CANCELLED`), while remaining 100% backward-compatible on older engines (`returns False`).
  - Register a progress callback via `quantfunc.set_load_progress_callback(lib, fn)` (check via `has_load_progress_callback_api(lib)`) to track native checkpoint loading stages on `Engine >= 0.0.26`.

---

## 5. CLI Quick Reference

- **Super-Resolution & Regeneration (`PSSR`, `Open-H3-Regenerate`, `SeedVR2`, `RelayVSR`, `FlashVSR`, `Kandinsky ImageSR 2.0`, `Kandinsky 6.0 Video SR 2.0`):**
  - `load_pssr_pipeline(...)` / `QuantFuncPSSRPipeline`: dual-mode `"fast"` (30L single-step) and `"quality"` (Base 30L + Draft 10L refinement + detail fusion), preserving RGBA alpha and lossless audio via `export_av_mp4`.
  - `load_openh3_regenerate_pipeline(...)` / `QuantFuncOpenH3RegeneratePipeline`: 1080p / 2K / Native 4K latent regeneration with optional Sharp postprocessing.
  - `QuantFuncSeedVR2Pipeline` (default `960` tile size with raised-cosine feathering), `QuantFuncRelayVSRPipeline`, `QuantFuncFlashVSRPipeline`, `QuantFuncKandinskyImageSRPipeline`, `QuantFuncKandinskyVideoSRPipeline` (+ fail-closed `ensure_safetensors_artifact` for legacy `.ckpt`/`.pth` checkpoints).
- **Multi-GPU & Step-Level Refine (`Engine >= 0.0.28`):**
  - Configure multi-GPU via `ParallelConfig(devices=[0, 1], strategy="auto"|"ulysses_sp"|"stage_split"|"cfg_parallel"|"hybrid_cfg_sp")` or CLI `--devices 0,1 --parallel-strategy ...`.
  - Tune step-level activation precision via intuitive `refine_steps` (`0..64`, recommended, CLI `--refine-steps`, also supported in `RuntimeOverrides`; legacy `refine_step_pct` in `[0, 100]` retained for backward compatibility, mutually exclusive with `refine_steps`) and `refine_step_anchor` (`"auto"` / `"first"` / `"last"`).

```bash
# Auth, licensing & diagnostics
quantfunc doctor [--print-gpu-id] [--check-update] [--json]
quantfunc auth set-key --stdin [--keyfile ...]
quantfunc auth status [--json]
quantfunc auth clear-key [--keyfile ...] [--json]
quantfunc license status [--license-path ...] [--json]
quantfunc license activate [--trial] [--license-path ...] [--json]
quantfunc license refresh [--license-path ...] [--json]

# Engine, LoRA & checkpoint conversion tools
quantfunc update [--mirror auto|global|cn] [--check] [--dry-run] [--engine-only | --upgrade-pkg] [--version X.Y.Z] [--source auto|r2|cn] [--cuda 12|13] [--sm 89] [--base-url URL] [--allow-private-mirror] [--force] [--json]
quantfunc install-engine [--device-idx 0] [--force]
quantfunc update-engine [--check] [--force]
quantfunc convert-lora --in in.safetensors --out out.safetensors
quantfunc convert-checkpoint --in in.safetensors --inspect [--json]
quantfunc convert-checkpoint --in in.safetensors --out out.safetensors [--verify]
quantfunc convert-int8 --in in.safetensors --out out.safetensors
quantfunc clip-convert -i text_encoder.safetensors -o text_encoder_int8.safetensors -f int8_convrot [--verify]
quantfunc estimate-vram model.safetensors --arch minimax_h3 --json

# Single-shot rendering (18 CLI render models: 13 generative + 5 upscaler; SDK supports 21 families / 45 models total incl. SCAIL-2, Kandinsky ImageSR 2.0 & Kandinsky 6.0 Video SR 2.0 via Python API / examples)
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
# Usage: intended for self-hosted and internal deployments in accordance with upstream model licenses
# and QuantFunc Terms (https://www.quantfunc.com/terms).
quantfunc serve --model krea2 --model-id krea/krea-2 \
  --transformer-path krea2.safetensors --host 127.0.0.1 --port 8000 \
  [--refs-speedup] [--lora-dir /srv/loras] [--strict-lora-registry] [--stdlib]
```

---

## 6. Guardrails

- Target consumer & workstation architectures in `v0.0.31` are **SM75, SM86, SM89, and SM120** (6 GB+ VRAM).
- Always refer to QuantFunc's 4-bit checkpoints as **`QuantFunc INT4`** / **`QuantFunc INT4 v3`** (select `*_quantfunc_int4.safetensors` on **RTX 20 / 30 / 40 (`SM75` / `SM86` / `SM89`)** and `*_quantfunc_nvfp4.safetensors` on **RTX 50 / Blackwell (`SM120`)**) — never use internal implementation names or out-of-scope cloud/SaaS client descriptions.
- Keep `quantfunc.core`, `quantfunc.sampling`, `quantfunc.accelerate`, `quantfunc.enhance`, and `quantfunc.pipelines.http_server` strictly model-agnostic (zero model names even in docstrings or error strings).
