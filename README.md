<div align="center" style="margin-top: 32px;">
  <img src="https://raw.githubusercontent.com/QuantFunc/ComfyUI-QuantFunc/main/assets/logo.webp" width="300" alt="QuantFunc Logo">
</div>

<p align="center">
  <strong>The Fastest 1–3 Line Drop-In CUDA Acceleration SDK for PyTorch &amp; Diffusers — Up to 2.86× Faster, 4.5× Less VRAM &amp; Runs on 6 GB+ GPUs</strong>
</p>

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="README_zh.md">简体中文</a>
</p>

<p align="center">
  🌐 <a href="https://www.quantfunc.com/">Website</a> &nbsp;|&nbsp;
  📖 <a href="https://www.quantfunc.com/docs/python-sdk">Docs</a> &nbsp;|&nbsp;
  🔬 <a href="https://www.quantfunc.com/methodology">Methodology</a> &nbsp;|&nbsp;
  🧩 <a href="https://www.quantfunc.com/docs/comfyui">ComfyUI Plugin</a> &nbsp;|&nbsp;
  🤗 <a href="https://huggingface.co/QuantFunc">Hugging Face</a> &nbsp;|&nbsp;
  🤖 <a href="https://www.modelscope.cn/profile/QuantFunc">ModelScope</a> &nbsp;|&nbsp;
  💬 <a href="#wechat">WeChat (微信)</a> &nbsp;|&nbsp;
  🎮 <a href="https://discord.gg/jCp9TpFWcn">Discord</a>
</p>

<p align="center">
  <a href="#highlights">Highlights</a> &nbsp;·&nbsp;
  <a href="#install--update">Install &amp; Update</a> &nbsp;·&nbsp;
  <a href="#supported-model-families">Models (45 · 21 Families)</a> &nbsp;·&nbsp;
  <a href="#benchmarks-vs-diffusers--comfyui">Benchmarks</a> &nbsp;·&nbsp;
  <a href="#visual-quality">Visual Quality</a> &nbsp;·&nbsp;
  <a href="#quickstart">Quickstart</a> &nbsp;·&nbsp;
  <a href="#recipes--serving">Recipes</a> &nbsp;·&nbsp;
  <a href="#network-offline-policy--terms">Offline &amp; Terms</a> &nbsp;·&nbsp;
  <a href="CHANGELOG.md">Changelog</a>
</p>

---

# QuantFunc Python SDK

## Highlights

Drop-in `L0 -> L4` native C++/CUDA runtime for `torch` & `diffusers` (`py3-none-any`), aligned with **Engine `0.0.31`** *(bundled `engine_manifest.json` pinned to released `0.0.31`)* across **SM75 / SM86 / SM89 / SM120** (Linux & Windows, CUDA 12/13) — **1–3 lines of code** for **45 models across 21 families (14 diffusion families · 28 models + 7 native SR/VSR/4K architectures · 17 models), plus 14/14 native FastVAE and 12 FastCLIP text encoders (7 native architectures)**.

| Capability | Headline Verified Numbers (4-SM Real Silicon) | Key Takeaway |
|---|---|---|
| **`QuantFunc INT4 v3`** *(New Algorithm & Kernels)* | **`1.41×–2.12×`** DiT blocks vs `INT8` · **`1,007.5 TFLOPS`** GEMM (`17/17`) · **`1,065 TFLOPS`** Attention (`48/48`) | Unified 4-SM checkpoint; matches/beats SM120 `NVFP4`; **legacy `INT4 v2` deprecated (not supported going forward)** |
| **End-to-End vs Diffusers & ComfyUI** | **`1.50×–2.86×`** vs Diffusers · **`1.09×–23.46×`** vs ComfyUI · **`4.5×`** less VRAM | 33B MiniMax-H3 in **`13.8–14.6 GiB`**; **`6 GB+`** GPU zero-OOM (`11/11` verified) |
| **FastCLIP & FastVAE (`0.0.28+`)** | **`1.87×–29.41×`** `FastClipEncoder` (`7` archs, 4-SM) · **`14/14`** FastVAE (`LTX-2.5` 3-VAE `1.26×–1.43×` SM86) | `Gemma3-12B` **`881 ms`** zero-OOM on T4; `6 GB` streaming (`1.11–1.39 GiB`) |
| **7 SR / VSR / 4K & Multi-GPU** | **`1.32×–7.98×`** VSR/4K (`Open-H3 4K` / `PS-SR` / `SeedVR2` / `RelayVSR` / `FlashVSR`) + `Kandinsky ImageSR 2.0` & `Kandinsky 6.0 VSR 2.0` (`0.0.31`) · **`1.85×`** (`2× L40S`) | `6 GB+` streaming zero-OOM + Face Refine v2 + 4-SM `LatentResizer3D` |
| **Serving, Offline-First & Signed R2** | **`0`** startup calls · **`100%`** offline single-GPU official formats · **`1.8 ms`** LoRA hot-swap | Signed `releases.quantfunc.com` manifest + SHA-256 (*Google Cloud & SSL.com Windows Authenticode: Coming soon*) |

### `QuantFunc INT4 v3`

- **New Algorithm & Fused 4-SM Native Kernels:** Unified cross-architecture checkpoint across SM75 / SM86 / SM89 / SM120 eliminating legacy auxiliary-branch overhead — verified **`1.41×–2.12×`** DiT blocks vs `INT8 ConvRot`, **`1,007.5 TFLOPS`** GEMM (`17/17`), and **`1,065 TFLOPS`** Attention (`48/48`, `5.33×` vs SDPA).
- **Legacy `QuantFunc INT4 v2` Deprecation:** The legacy **`QuantFunc INT4 v2`** series is **deprecated and will no longer be supported in upcoming releases** — all new and future 4-bit releases ship exclusively in **`QuantFunc INT4 v3`**.

---

<a id="installation"></a>

## Install & Update

> **Zero background auto-pull:** `import quantfunc`, `load_lib()`, and `from_pretrained()` never download binaries in the background (`auto_install=False` by default). Explicitly install or update verified Engine binaries (`0.0.31` bundled manifest) from **Cloudflare R2 (`https://releases.quantfunc.com/engine`)**.

### First-Time Install

```bash
pip install "quantfunc[all] @ git+https://github.com/QuantFunc/Quantfunc-Python-SDK.git"
# Targeted optional extras: [diffusers], [transformers], [hf], [modelscope], [video], [serve], [vae-fast]

# Explicitly install the latest cryptographically verified Engine release (0.0.31; add --mirror cn for CN mirror)
quantfunc update

# Inspect environment, engine status & anonymous Device ID (matches https://www.quantfunc.com/account)
quantfunc doctor
```

### One-Command Update & Rollback

```bash
# Upgrade BOTH the SDK package and native engine
quantfunc update --upgrade-pkg

# Update native engine only / check / dry-run / CN mirror / signed version rollback
quantfunc update --engine-only
quantfunc update --check
quantfunc update --dry-run
quantfunc update --engine-only --mirror cn
quantfunc update --engine-only --version 0.0.31
```

**Signed R2 Manifests, Cache Paths & Offline Deployment:** **Live now (`v0.0.31`):** signed single-file manifest verified offline against pinned release public keys, dual-floor anti-downgrade, strong-`ETag` HTTP Range resume (`206 Partial Content`), and whole-file SHA-256 verification before installing exclusively into a user-writable cache (never `site-packages`). **Coming soon (next release):** hardware-backed Windows Authenticode code signing co-verified by **Google Cloud & SSL.com** (`MYNDEER LLC` + RFC 3161 timestamp), automatically enforced via native Win32 `WinVerifyTrust` (zero external shell subprocesses) once flipped on in the signed release manifest — zero client update required:
- **Linux:** `~/.cache/quantfunc/engine/` (or `$XDG_CACHE_HOME/quantfunc/engine/`) · **Windows:** `%LOCALAPPDATA%\quantfunc\engine\`
- **Mirrors, Rollback & Air-Gapped:** Use `--source auto|r2|cn` (retired `github`/`modelscope` engine sources fail closed; `[modelscope]` extra remains available for optional model weights), `--version X.Y.Z` (signed R2 rollback), `--base-url <https://...>` (add `--allow-private-mirror` / `QF_ALLOW_PRIVATE_MIRROR=1` for intranet HTTPS mirrors), `QF_ENGINE_OFFLINE_MANIFEST=1` (strict zero-egress offline mode), `QF_ENGINE_DIR=<dir>`, or `QF_NATIVE_SO_PATH=<path>`. (`QF_AUTO_UPDATE=0` is kept as a deprecated compatibility no-op.)
- **Install / Runtime Deps / Update Guides & AI Agent Skills:** Full human guide [`docs/RUNTIME_DEPS_INSTALL.md`](docs/RUNTIME_DEPS_INSTALL.md) · Install Skill [`skills/quantfunc_install/SKILL.md`](skills/quantfunc_install/SKILL.md) · Update Skill [`skills/quantfunc_update/SKILL.md`](skills/quantfunc_update/SKILL.md)
- **Requirements:** CUDA 12/13, `torch>=2.4`, NVIDIA SM75 / SM86 / SM89 / SM120 with **6 GB+ VRAM** (Linux or Windows).

---

## Supported Model Families

### 1. All 14 Native Diffusion Generation Families

| # | Model Family | Key Variants & Tasks | `QuantFunc INT4` | Fast VAE & Fast CLIP (`0.0.28`) |
|---|---|---|:---:|---|
| 1 | **FLUX.2** | **`Klein 4B`** / **`Klein 9B`** *(4-SM verified up to **`23.46×`**)* / **`Dev` (32B)** — T2I + Multi-Ref Edit + `refs_speedup` | *Official `INT8` / `BF16` (`INT4 v3` planned)* | `QuantFuncVAE` (`flux2-vae`) · `FastClipEncoder` (`Qwen3-4B/8B`, `Mistral-Small-3.1-24B`) |
| 2 | **FLUX.3 Image** | **`5.6B Base`** / **`Distilled`** — T2I + Multi-Ref Edit + `refs_speedup` | *Official `INT8` / `BF16` (`INT4 v3` planned)* | `QuantFuncVAE` (`flux2-vae`) · `FastClipEncoder` (`Qwen3-VL-4B`) |
| 3 | **MiniMax-H3** *(33B AV)* | **`Ref2VA`** (4-step & 6-step) / **`FL2VA`** (4-step & 6-step Flex, progressive AV, Multi-GPU) | **✅ Published (`v3` `INT4` / `NVFP4`)** | `QuantFuncMiniMaxH3VideoVAE` (Standard & Fast 4-bit) · `FastClipEncoder` (`Qwen3-VL-32B`) |
| 4 | **MiniMax-H3-Image** | T2I / Multi-Ref Image Edit (`refs_speedup`) | *Official `INT8` / `BF16` (`INT4 v3` planned)* | `QuantFuncMiniMaxH3VideoVAE` · `FastClipEncoder` (`Qwen3-VL-4B`) |
| 5 | **MOSS-Image** | **`T2I`** / **`Edit`** (4-step distilled + step-0 refinement, `refs_speedup`) | **✅ Published (`v3` `INT4` / `NVFP4`)** | `QuantFuncVAE` (`flux2-vae`) · `FastClipEncoder` (`Qwen3.5-9B`, not yet in Phase 1 native Fast CLIP) |
| 6 | **LTX-2.5** *(22B AV)* | 22B AV DiT + 96-layer Connectors, Multi-GPU | *Legacy `v2` (deprecated) / Official `INT8`* | `QuantFuncVAE` + `QuantFuncAudioVAE` (**Full 3-VAE**: Video NA/Conv + 48 kHz Audio & HiFi-GAN BWE) · `FastClipEncoder` (`Gemma-3-12B`) |
| 7 | **Qwen-Image / Qwen-Image-Edit 2511 (60L)** | `2512` T2I / `Edit 2509` & **`2511`** / Layered (`refs_speedup`) | *Official `INT8` / `BF16` (`INT4 v3` planned)* | `QuantFuncVAE` (`load_vae`) · `FastClipEncoder` (`Qwen2.5-VL-7B`) |
| 8 | **Qwen-Image-2.1** | T2I / Edit / Transparent RGBA (`refs_speedup`) | *Legacy `v2` (deprecated) / Official `INT8`* | `QuantFuncVAE` (`load_vae` · RGBA) · `FastClipEncoder` (`Qwen3-VL-8B`) |
| 9 | **Krea-2** | **`Turbo`** / **`Base`** (Single-stage & 8+3 Two-Stage) | *Legacy `v2` (deprecated) / Official `INT8`* | `QuantFuncVAE` (`load_vae`) · `FastClipEncoder` (`Qwen3-VL-4B`) |
| 10 | **Wan 2.2** *(14B Dual-Expert)* | **`A14B` Dual High+Low Experts** (T2V/I2V, Multi-GPU) & **`TI2V-5B`** *(Wan 2.2 only)* | *Official `INT8` / `BF16` (`INT4 v3` planned)* | `QuantFuncVAE` (Wan 2.1 & 2.2) · `FastClipEncoder` (`UMT5-XXL`) |
| 11 | **Z-Image** | **`Turbo`** / **`Base`** / **`Omni`** Multi-Ref Edit (`refs_speedup`) | *Official `INT8` / `BF16` (`INT4 v3` planned)* | `QuantFuncVAE` (`load_vae`) · `FastClipEncoder` (`Qwen3-4B`) |
| 12 | **Ideogram 4.6 dev** | 12-step CFG-free T2I + Multi-Ref Edit *(4.6 dev only, `refs_speedup`)* | *Official BYO (Non-Commercial)* | `QuantFuncVAE` (`load_vae`) · `FastClipEncoder` (`Qwen3-VL-8B`) |
| 13 | **FIBO 2.0** | **`dev`** & **`edit-turbo`** (4-step, `refs_speedup`) | *Official `INT8` / `BF16` (Non-Commercial)* | `QuantFuncVAE` (`load_vae`) · `FastClipEncoder` (`Qwen3-VL-4B`) |
| 14 | **SCAIL-2** *(14B Video)* | Animation & Replacement (multi-ref, pose/mask/CLIP conditioning, 81f/5f extension, 2-GPU CFG-parallel) | *Official `INT8` / `BF16` / `FP8`* | `QuantFuncVAE` (Wan 2.1) · `FastClipEncoder` (`UMT5-XXL`) |

#### Published `QuantFunc INT4 v3` Checkpoints & GPU Format Selection

> **Choose the right format for your GPU:**
> - **RTX 20 / 30 / 40 (`SM75` / `SM86` / `SM89`)** → download **`*_quantfunc_int4.safetensors`**
> - **RTX 50 / Blackwell (`SM120`)** → download **`*_quantfunc_nvfp4.safetensors`**

| Hugging Face Repo | Role | Public Checkpoint Filenames |
|---|---|---|
| [`QuantFunc/Minimax-H3-Quantfunc-4bit`](https://huggingface.co/QuantFunc/Minimax-H3-Quantfunc-4bit) | **MiniMax-H3 DiT** | `minimax_h3_fl2va_4step_quantfunc_int4.safetensors` · `minimax_h3_fl2va_4step_quantfunc_nvfp4.safetensors`<br>`minimax_h3_fl2va_6step_quantfunc_int4.safetensors` · `minimax_h3_fl2va_6step_quantfunc_nvfp4.safetensors` · `minimax_h3_fl2va_6step_quantfunc_int8convRot.safetensors`<br>`minimax_h3_ref2va_6step_quantfunc_int4.safetensors` · `minimax_h3_ref2va_6step_quantfunc_nvfp4.safetensors` · `minimax_h3_ref2va_6step_quantfunc_int8convRot.safetensors`<br>`minimax_h3_ref2va_4step_quantfunc_int4.safetensors` · `minimax_h3_ref2va_4step_quantfunc_nvfp4.safetensors` · `minimax_h3_ref2va_4step_quantfunc_int8convRot.safetensors` |
| [`QuantFunc/Minimax-H3-Quantfunc-4bit`](https://huggingface.co/QuantFunc/Minimax-H3-Quantfunc-4bit) | **MiniMax-H3 Video VAE** | `minimax_h3_video_vae_36L_quantfunc_int4.safetensors` · `minimax_h3_video_vae_36L_quantfunc_nvfp4.safetensors`<br>`minimax_h3_fast_vae_24L_quantfunc_int4.safetensors` · `minimax_h3_fast_vae_24L_quantfunc_nvfp4.safetensors` |
| [`QuantFunc/Moss-Quantfunc-4bit`](https://huggingface.co/QuantFunc/Moss-Quantfunc-4bit) | **MOSS-Image 4-Step DiT** | `moss_t2i_4steps_quantfunc_int4.safetensors` · `moss_t2i_4steps_quantfunc_nvfp4.safetensors`<br>`moss_edit_4steps_quantfunc_int4.safetensors` · `moss_edit_4steps_quantfunc_nvfp4.safetensors` |

### 2. All 7 Native Super-Resolution & 4K Upscaling Pipelines

All 7 architectures support **SM75 / SM86 / SM89 / SM120**, modular Multi-GPU (`ParallelConfig`), `6 GB+` low-VRAM streaming, RGBA alpha preservation, and audio preservation on video pipelines (with frame-rate-matched audio trimming on `Kandinsky 6.0 Video SR 2.0`; `Open-H3-Regenerate`, `PS-SR`, `SeedVR2`, `RelayVSR`, and `FlashVSR` added in SDK `0.1.9` / Engine `0.0.28`; `Kandinsky ImageSR 2.0` and `Kandinsky 6.0 Video SR 2.0` added in SDK `0.1.13` / Engine `0.0.31`) — full per-SM speedup, quality, and VRAM tables in [Section 5](#5-engine-0028-verified-benchmarks-fastclip-4-sm-4-bit-dit-blocks-vsr--4k-ltx-25-3-vae--multi-gpu):

| Super-Resolution / 4K Model | Variants & Modes | SDK Pipeline & Model Classes |
|---|---|---|
| **NVIDIA `Open-H3-Regenerate`** | **`2K`** / **`2K-IC`** / **Native `4K`** + 4-SM **`LatentResizer3D`** (`minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors`, `2.0×` default across Python SDK & ComfyUI) | `QuantFuncOpenH3RegeneratePipeline` · `MiniMaxH3NeuralLatentUpscaler` |
| **`PS-SR`** | **`fast`** (1-step) / **`quality`** (4-step Base+Draft) | `QuantFuncPSSRPipeline` · `QuantFuncPSSRTransformer3DModel` |
| **`SeedVR2`** | **`3B`** / **`7B`** / **`7B-sharp`** | `QuantFuncSeedVR2Pipeline` · `QuantFuncSeedVR2Transformer` *(default `960` tile size with raised-cosine feathering)* |
| **`RelayVSR`** | **`x2`** / **`x4`** sparse-keyframe VSR | `QuantFuncRelayVSRPipeline` · `QuantFuncRelayVSRTransformer` |
| **`FlashVSR` / `FlashVSR+`** | **`tiny_long`** / **`full`** + native **`TCDecoder`** | `QuantFuncFlashVSRPipeline` · `QuantFuncFlashVSRTransformer` |
| **`Kandinsky ImageSR 2.0`** *(SDK `0.1.13` / Engine `0.0.31`)* | **`Base 4B`** / **`Flash 2B`** (`x1` / `x2` / `x4`, FLUX.1 16ch VAE) | `QuantFuncKandinskyImageSRPipeline` · `QuantFuncKandinskyImageSRTransformer` |
| **`Kandinsky 6.0 Video SR 2.0`** *(SDK `0.1.13` / Engine `0.0.31`)* | **`2x`** / **`2.25x`** / **`4x`** (Distilled 2-step / Teacher, KVAE-3D + optional Latent Upscaler) | `QuantFuncKandinskyVideoSRPipeline` · `QuantFuncKandinskyVideoSRTransformer` |

> **Universal Core Modules (`Engine 0.0.31` / `SDK 0.1.13`):** **`FastClipEncoder`** (`7` native text-encoder architectures, `1.87×–29.41×` across 4 SMs; `Qwen3.5-9B` not yet in Phase 1), **14/14 `QuantFuncFastVAE`** (`QuantFuncVAE` / `QuantFuncMiniMaxH3VideoVAE` / `QuantFuncAudioVAE`, incl. LTX-2.5 3-VAE & `SCAIL-2`), **Face Refine v2** (`FaceRefineConfig`), **`ParallelConfig`** multi-GPU, 4-SM **`LatentResizer3D`** (`minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors`, `2.0×` default across Python SDK & ComfyUI), and one-switch **`refs_speedup`** across all 10 reference families.

---

## Benchmarks vs Diffusers & ComfyUI

### 1. All 13 Model Families × 4-SM End-to-End (DiT + Fast VAE) vs Stock ComfyUI

> **Takeaway — Up to `23.46×` Faster End-to-End Across All 4 GPU Generations (SM75 / SM86 / SM89 / SM120):**
> Paired with **`QuantFuncFastVAE`**, `QuantFunc INT4` checkpoints deliver **`1.26×–5.20×`** faster end-to-end latency than Stock ComfyUI `INT8` across all 4 GPUs while cutting peak VRAM by up to **`13.5 GiB`**. On official checkpoints across the remaining supported models (strictly subject to upstream model licenses; Official BYO for Ideogram 4.6 dev), QuantFunc delivers **`1.10×–23.46×`** on SM120/SM89/SM86 (`FLUX.2 Klein 9B` **`23.46×`** on SM120, **`3.32×`** on SM89) and up to **`11.30×`** (`FIBO 2.0`) / **`7.94×`** (`Qwen-Image / Qwen-Image-Edit 2511 (60L)`) / **`2.58×`** (`FLUX.2 Klein 4B`) / **`2.04×`** (`FLUX.2 Klein 9B`) on SM75 Tesla T4.

> **Version Note:** The first 4 rows below retain historical **QuantFunc INT4 v2** end-to-end baselines; **MiniMax-H3** and **MOSS-Image** now ship in **`QuantFunc INT4 v3`** (`INT4` for SM75/SM86/SM89, `NVFP4` for SM120) — see the **QuantFunc INT4 v3 vs v2 / INT8 Comparison** table below.

Warm end-to-end latency (**DiT + VAE decode/encode**, Engine `0.0.28` + `QuantFuncFastVAE` vs Stock ComfyUI) & peak VRAM across **SM120 (RTX PRO 6000 96 GB)**, **SM89 (L40S 48 GB)**, **SM86 (A10G 24 GB)**, and **SM75 (Tesla T4 16 GB)**:

<table width="100%">
  <thead>
    <tr>
      <th align="left" width="175">Model Family</th>
      <th align="center" width="125"><code>QuantFunc INT4</code></th>
      <th align="right" width="175">SM120 · RTX PRO 6000</th>
      <th align="right" width="175">SM89 · L40S</th>
      <th align="right" width="175">SM86 · A10G</th>
      <th align="right" width="175">SM75 · Tesla T4</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td colspan="6" align="left"><strong>Historical <code>QuantFunc INT4 v2</code> End-to-End Baselines (4 Families + Fast VAE vs Stock ComfyUI <code>INT8</code>)</strong></td>
    </tr>
    <tr>
      <td align="left"><b>MiniMax-H3 FL2VA</b><br><i>(640²×73f · FastVAE · legacy v2 baseline)</i></td>
      <td align="center"><b>✅ <code>v3</code> Published</b></td>
      <td align="right">$\color{#D92D20}{\mathbf{3.32\textsf{ s} \cdot 1.48\times}}$<br><i>(vs 4.92 s · 21.8 vs 25.2 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{5.75\textsf{ s} \cdot 1.56\times}}$<br><i>(vs 8.97 s · 21.1 vs 24.9 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{16.52\textsf{ s} \cdot 1.81\times}}$<br><i>(vs 29.91 s · 14.8 vs 21.6 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{55.09\textsf{ s} \cdot 5.20\times}}$<br><i>(vs 286.30 s · 14.1 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>LTX-2.5 (22B AV)</b>*<br><i>(768×512×49f · 4-step · Stock VAE)</i></td>
      <td align="center"><i>Legacy <code>v2</code> (deprecated)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.83\textsf{ s} \cdot 1.43\times}}$<br><i>(16.6 vs 30.1 G · <b>−13.5 G</b>)</i></td>
      <td align="right"><b>1.44 s · 1.78×</b>*<br><i>(vs 2.56 s · INT8)</i></td>
      <td align="right"><b>4.71 s</b>*<br><i>(3.49–3.61 G low-VRAM)</i></td>
      <td align="right"><b>13.30 s</b>*<br><i>(3.49–3.61 G low-VRAM)</i></td>
    </tr>
    <tr>
      <td align="left"><b>Qwen-Image-2.1</b><br><i>(1024² · 6-step · FastVAE)</i></td>
      <td align="center"><i>Legacy <code>v2</code> (deprecated)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.69\textsf{ s} \cdot 1.26\times}}$<br><i>(vs 0.88 s · 10.0 vs 10.7 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.10\textsf{ s} \cdot 1.29\times}}$<br><i>(vs 1.42 s · 9.6 vs 10.8 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{3.37\textsf{ s} \cdot 1.32\times}}$<br><i>(vs 4.44 s · 9.2 vs 10.0 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{13.11\textsf{ s} \cdot 2.50\times}}$<br><i>(vs 32.74 s · 10.1 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>Krea-2 Turbo</b><br><i>(1024² · 8-step · FastVAE)</i></td>
      <td align="center"><i>Legacy <code>v2</code> (deprecated)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.19\textsf{ s} \cdot 1.75\times}}$<br><i>(vs 2.07 s · 12.5 vs 16.3 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.97\textsf{ s} \cdot 1.80\times}}$<br><i>(vs 3.54 s · 11.8 vs 16.1 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{6.22\textsf{ s} \cdot 1.62\times}}$<br><i>(vs 10.10 s · 11.4 vs 15.7 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{20.68\textsf{ s} \cdot 1.79\times}}$<br><i>(vs 36.95 s · 11.4 vs 14.2 G)</i></td>
    </tr>
    <tr>
      <td colspan="6" align="left"><strong>Newly Supported Models (9 Families / 10 Models · Official <code>INT8</code> / <code>A8W4</code> + <code>QuantFuncFastVAE</code> vs Stock ComfyUI)</strong></td>
    </tr>
    <tr>
      <td align="left"><b>MiniMax-H3-Image</b><br><i>(1024² · 6-step · FastVAE)</i></td>
      <td align="center"><i>Official <code>INT8</code> / <code>BF16</code></i></td>
      <td align="right"><b>0.48 s · 1.49×</b><br><i>(vs 0.71 s · 22.6 G)</i></td>
      <td align="right"><b>0.72 s · 1.36×</b><br><i>(vs 0.98 s · 22.4 G)</i></td>
      <td align="right">4.89 s · 0.80×<br><i>(vs 3.93 s · 20.7 vs 21.7 G)</i></td>
      <td align="right">19.47 s · 0.99×<br><i>(vs 19.33 s · 14.5 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>MOSS-Image</b><br><i>(1024² · 20-step dense baseline · FastVAE)</i></td>
      <td align="center"><b>✅ <code>v3</code> Published (4-step)</b></td>
      <td align="right"><b>3.40 s · 1.10×</b><br><i>(vs 3.75 s · 8.5 G)</i></td>
      <td align="right"><b>4.97 s · 1.18×</b><br><i>(vs 5.86 s · 8.3 G)</i></td>
      <td align="right"><b>16.94 s · 1.19×</b><br><i>(vs 20.11 s · 7.9 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{48.89\textsf{ s} \cdot 1.76\times}}$<br><i>(vs 86.17 s · 8.8 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>FLUX.2 (Klein 4B)</b><br><i>(4-step · refs_on · FastVAE)</i></td>
      <td align="center"><i>Official <code>INT8</code> / <code>BF16</code></i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.49\textsf{ s} \cdot 1.96\times}}$<br><i>(vs 0.96 s · 9.8 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.76\textsf{ s} \cdot 1.94\times}}$<br><i>(vs 1.47 s · 9.6 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{2.43\textsf{ s} \cdot 1.88\times}}$<br><i>(vs 4.56 s · 9.3 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{6.58\textsf{ s} \cdot 2.58\times}}$<br><i>(vs 16.97 s · 9.5 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>FLUX.2 (Klein 9B)</b><br><i>(4-step · refs_on · FastVAE)</i></td>
      <td align="center"><i>Official <code>INT8</code> (Non-Commercial)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.50\textsf{ s} \cdot 23.46\times}}$<br><i>(vs 11.71 s Stock fallback path · 16.51 GiB peak / 10.04 GiB delta vs 10.83 GiB peak)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.77\textsf{ s} \cdot 3.32\times}}$<br><i>(vs 2.56 s · 16.24 GiB peak / 10.02 GiB delta vs 10.57 GiB peak)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{2.59\textsf{ s} \cdot 1.99\times}}$<br><i>(vs 5.16 s · 15.92 GiB peak / 10.04 GiB delta vs 10.20 GiB peak)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{7.00\textsf{ s} \cdot 2.04\times}}$<br><i>(vs 14.28 s · 14.55 GiB peak / 8.79 GiB delta vs 10.59 GiB peak)</i></td>
    </tr>
    <tr>
      <td align="left"><b>FLUX.3 (Image 5.6B)</b><br><i>(4-step · refs_on · FastVAE)</i></td>
      <td align="center"><i>Official <code>INT8</code> / <code>BF16</code></i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.56\textsf{ s} \cdot 1.51\times}}$<br><i>(vs 0.85 s · 10.4 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.86\textsf{ s} \cdot 1.54\times}}$<br><i>(vs 1.32 s · 10.1 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{2.80\textsf{ s} \cdot 1.55\times}}$<br><i>(vs 4.33 s · 9.9 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{7.88\textsf{ s} \cdot 2.27\times}}$<br><i>(vs 17.86 s · 10.6 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>Qwen-Image / Qwen-Image-Edit 2511 (60L)</b>‡<br><i>(20-step · refs_on · FastVAE)</i></td>
      <td align="center"><i>Official <code>INT8</code> / <code>BF16</code></i></td>
      <td align="right">$\color{#D92D20}{\mathbf{6.78\textsf{ s} \cdot 2.33\times}}$<br><i>(vs 15.76 s · 22.5 vs 23.4 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{11.37\textsf{ s} \cdot 2.34\times}}$<br><i>(vs 26.64 s · 22.3 vs 23.2 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{34.65\textsf{ s} \cdot 2.27\times}}$<br><i>(vs 78.67 s · 21.3 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{96.78\textsf{ s} \cdot 7.94\times}}$<br><i>(vs 768.59 s · 15.0 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>Wan 2.2 (A14B Dual)</b><br><i>(20-step · dual-xfm · FastVAE)</i></td>
      <td align="center"><i>Official <code>INT8</code> / <code>BF16</code></i></td>
      <td align="right">$\color{#D92D20}{\mathbf{15.24\textsf{ s} \cdot 1.58\times}}$<br><i>(vs 24.03 s · 23.0 vs 26.3 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{27.22\textsf{ s} \cdot 1.58\times}}$<br><i>(vs 43.06 s · 22.8 vs 26.4 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{84.28\textsf{ s} \cdot 1.41\times}}$<br><i>(vs 118.91 s · 21.2 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{230.42\textsf{ s} \cdot 1.77\times}}$<br><i>(vs 407.30 s · 14.5 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>Z-Image (Turbo/Omni)</b><br><i>(8-step · refs_on · FastVAE)</i></td>
      <td align="center"><i>Official <code>INT8</code> / <code>BF16</code></i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.98\textsf{ s} \cdot 1.85\times}}$<br><i>(vs 1.81 s · 10.1 vs 10.7 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.54\textsf{ s} \cdot 1.83\times}}$<br><i>(vs 2.83 s · 9.9 vs 10.4 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{5.10\textsf{ s} \cdot 1.74\times}}$<br><i>(vs 8.85 s · 9.7 vs 10.2 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{15.63\textsf{ s} \cdot 2.24\times}}$<br><i>(vs 34.95 s · 10.3 vs 10.7 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>FIBO 2.0 (edit-turbo)</b><br><i>(4-step · refs_on · FastVAE)</i></td>
      <td align="center"><i>Official <code>INT8</code> (Non-Commercial)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.99\textsf{ s} \cdot 1.83\times}}$<br><i>(vs 1.81 s · 10.5 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.66\textsf{ s} \cdot 1.88\times}}$<br><i>(vs 3.12 s · 10.3 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{5.23\textsf{ s} \cdot 1.80\times}}$<br><i>(vs 9.44 s · 10.1 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{14.68\textsf{ s} \cdot 11.30\times}}$<br><i>(vs 165.86 s · 10.1 vs 10.9 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>Ideogram 4.6 dev</b>†<br><i>(12-step · FastVAE)</i></td>
      <td align="center"><i>Official BYO (Non-Commercial)</i></td>
      <td align="right"><i>Coming Soon</i></td>
      <td align="right"><i>Coming Soon</i></td>
      <td align="right"><i>Coming Soon</i></td>
      <td align="right"><i>Coming Soon</i></td>
    </tr>
  </tbody>
</table>

*\*Historical `v0.0.26`/`v0.0.27` benchmark cells above retain warm DiT baselines measured with Stock VAE at that time (SM120 `QF INT4` `0.83 s` / `1.43×` & `NVFP4` `0.57 s` / `4.26×`, SM89 Official `INT8` `1.44 s` vs `2.56 s` / `1.78×`, SM86 A10G & SM75 T4 low-VRAM `pinned_memory` `INT8` in `3.49–3.61 GiB`). `Engine 0.0.28` / `SDK 0.1.9` now ships native LTX-2.5 3-VAE FastVAE (`ltx25_video_na`, `ltx25_video_conv`, `ltx25_audio` + HiFi-GAN BWE); updated 4-SM E2E measurements: Pending final benchmark.*  
*†Ideogram 4.6 dev is governed by the Ideogram 4.6 Non-Commercial License (Official BYO weights only); users bring their own official weights under upstream terms, and full 4-SM measurements will be added in a follow-up update.*  
*‡Benchmark measured on official `Qwen-Image-Edit 2511` (`qwen_image_edit_2511_int8_convrot.safetensors`) with `refs_speedup` enabled; natively compatible with both Qwen-Image (60L) and Qwen-Image-Edit architectures.*  
*On SM75 (T4 16 GB), Stock ComfyUI falls back to heavy CPU offload / FP32 on large models (`MiniMax-H3` `286.30 s`, `Qwen-Image / Qwen-Image-Edit 2511 (60L)` `768.59 s`, `FIBO 2.0` `165.86 s`), whereas QuantFunc executes native SM75 FP16 + INT4/INT8 Tensor Cores directly (`5.20×` / `7.94×` / `11.30×`).*

#### QuantFunc INT4 v3 vs v2 / INT8 ConvRot Comparison (4-SM Real Silicon)

| GPU Platform | `QuantFunc INT4 v2` *(Legacy · MiniMax-H3 DiT vs QF `INT8` / Stock `INT8`)* | **`QuantFunc INT4 v3`** *(New · Full DiT Block vs `INT8 ConvRot` — Engine `0.0.28` Verified)* | `v3` Breakthrough & Notes |
|---|---|---|---|
| **SM75 · Tesla T4** | `44.0 s` (`1.52×` vs QF `INT8` / `14.5×` vs Stock FP32) | **`1.53×–2.12×`** | Eliminates legacy auxiliary-branch overhead; unified 4-SM checkpoint |
| **SM86 · NVIDIA A10 / A10G** | `15.47 s` (`1.48×` vs QF `INT8` / `1.56×` vs Stock `INT8`) | **`1.41×–1.93×`** | Unified 4-SM checkpoint; zero-OOM `6 GB+` streaming |
| **SM89 · NVIDIA L40S** | `5.38 s` (`1.44×` vs `INT8`) | **`1.47×–1.80×`** | `v2` deprecated & unsupported in upcoming releases |
| **SM120 · RTX PRO 6000** | `3.13 s` (`1.44×` vs Stock `INT8` / faster than Stock `NVFP4` `4.06 s`) | **`1.49×–1.84×`** *(`4-bit / NVFP4` path)* | Full per-model E2E `v3` rows updating as `v3` checkpoints ship |

### 2. MiniMax-H3 FL2VA 4-Platform End-to-End Latency & Peak VRAM (vs Diffusers)

> **Takeaway — Up to `2.86×` Faster & `4.5×` Lower VRAM Than HuggingFace Diffusers:**
> **QuantFunc INT4** fits 33B MiniMax-H3 resident in **`13.8–14.6 GiB`** on every GPU (`2.10×–2.86×` vs Diffusers); official `INT8`, `A8W4`, and `NVFP4` checkpoints also beat both Diffusers (`1.50×–1.91×`) and Stock ComfyUI across all 4 GPUs.

<p align="center">
  <img src="assets/fig_4sm_h3_sdk_vs_diffusers.png" width="100%" alt="QuantFunc Python SDK vs HuggingFace Diffusers and Stock ComfyUI across 4 GPU Platforms">
</p>

Same `640×640`, 73-frame, 4-step DiT benchmark (`diffusers 0.44.0.dev0` 33.12B BF16/FP16: `group_offload` on 16–48 GB GPUs, 65.2 GiB resident on SM120; `cudaMemGetInfo` peak VRAM):

<table width="100%">
  <thead>
    <tr>
      <th align="left" width="180">Platform</th>
      <th align="right" width="145">Diffusers (33.12B)</th>
      <th align="right" width="175"><b>QF SDK <code>INT4</code></b></th>
      <th align="right" width="130">ComfyUI <code>INT8</code></th>
      <th align="right" width="225">QF <code>INT8</code> / <code>A8W4</code></th>
      <th align="right" width="145">QF <code>NVFP4</code></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left"><b>SM75 · Tesla T4</b> (16 GB)</td>
      <td align="right">125.8 s<br><i>(6.9 G offload)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{44.0\textsf{ s} \cdot 2.86\times}}$<br><i>(13.9 G resident)</i></td>
      <td align="right">637.6 s<br><i>(14.4 G)</i></td>
      <td align="right"><b>67.0 s · 1.88×</b> / <b>67.0 s · 1.88×</b><br><i>(14.6 G)</i></td>
      <td align="right">—</td>
    </tr>
    <tr>
      <td align="left"><b>SM86 · NVIDIA A10</b> (24 GB)</td>
      <td align="right">35.01 s<br><i>(7.0 G offload)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{15.47\textsf{ s} \cdot 2.26\times}}$<br><i>(13.8 G resident)</i></td>
      <td align="right">24.13 s<br><i>(21.5 G)</i></td>
      <td align="right"><b>22.90 s · 1.53×</b> / <b>22.83 s · 1.53×</b><br><i>(22.1 / 21.9 G)</i></td>
      <td align="right">—</td>
    </tr>
    <tr>
      <td align="left"><b>SM89 · NVIDIA L40S</b> (48 GB)</td>
      <td align="right">14.63 s<br><i>(7.2 G offload)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{5.38\textsf{ s} \cdot 2.72\times}}$<br><i>(14.1 G resident)</i></td>
      <td align="right">7.74 s<br><i>(21.7 G)</i></td>
      <td align="right"><b>7.76 s · 1.89×</b> / <b>7.80 s · 1.88×</b><br><i>(26.3 / 21.7 G)</i></td>
      <td align="right">—</td>
    </tr>
    <tr>
      <td align="left"><b>SM120 · RTX PRO 6000</b> (96 GB)</td>
      <td align="right">6.58 s<br><i>(65.2 G resident)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{3.13\textsf{ s} \cdot 2.10\times}}$<br><i>(14.6 G · <b>4.5×</b> less)</i></td>
      <td align="right">4.50 s<br><i>(21.9 G)</i></td>
      <td align="right"><b>4.33 s · 1.52×</b> / <b>4.39 s · 1.50×</b><br><i>(25.2 / 20.8 G)</i></td>
      <td align="right"><b>3.45 s · 1.91×</b><br><i>(17.1 G · <b>3.8×</b> less)</i></td>
    </tr>
  </tbody>
</table>

*Speedups relative to Diffusers. On SM75 (T4), Stock ComfyUI falls back to FP32 + 128 CPU-offloaded layers (`637.6 s`); QuantFunc executes native SM75 FP16 + INT4/INT8 Tensor Cores directly.*

### 3. 4 Published Models · Multi-Format (`QuantFunc INT4` / `INT8` / `A8W4` / `NVFP4`) on SM120 vs Stock ComfyUI

> **Takeaway — Faster End-to-End & Massive VRAM Savings Across Every Model & Format:**
> **QuantFunc INT4** beats Stock ComfyUI `INT8 ConvRot` **`1.09×–1.74×`** while cutting up to **`13.5 GiB` VRAM** (`LTX-2.5` `16.6` vs `30.1 GiB`, `Krea-2` `10.4` vs `19.4 GiB`, `MiniMax-H3` `15.8` vs `23.0 GiB`). Official `INT8 ConvRot`, `A8W4`, and `NVFP4` checkpoints also beat Stock ComfyUI 4/4 (**`1.09×–1.66×`** on `INT8`/`A8W4`, **`1.32×–4.26×`** on `NVFP4`, up to **`−11.0 GiB`** VRAM) — 100% offline with zero API key.

4-step warm DiT steady-state latency & peak VRAM on **RTX PRO 6000 Blackwell (SM120)** (same seed, prompt, latents, and LoRA):

<table width="100%">
  <thead>
    <tr>
      <th align="left" width="180">Model <i>(Workload)</i></th>
      <th align="right" width="185"><b>QF <code>INT4</code></b><br><i>(vs ComfyUI <code>INT8</code>)</i></th>
      <th align="right" width="210">Official <code>INT8</code><br><i>(QF vs ComfyUI)</i></th>
      <th align="right" width="210">Official <code>A8W4</code><br><i>(QF vs ComfyUI)</i></th>
      <th align="right" width="215">Official <code>NVFP4</code> · SM120<br><i>(QF vs ComfyUI)</i></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left"><b>LTX-2.5 22B AV</b><br><i>(768×512, 49f)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.83\textsf{ s} \cdot 1.43\times}}$<br><i>(16.6 G · <b>−13.5 G</b>)</i></td>
      <td align="right"><b>0.75 s</b> vs 1.18 s (<b>1.59×</b>)<br><i>(22.2 vs 30.1 G · <b>−7.9 G</b>)</i></td>
      <td align="right"><b>0.79 s</b> vs 1.30 s (<b>1.66×</b>)<br><i>(22.2 vs 33.1 G · 30.8 dB)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.57\textsf{ s} \cdot 4.26\times}}$ <i>(vs 2.44 s)</i><br><i>(13.4 vs 24.4 G · <b>−11.0 G</b>)</i></td>
    </tr>
    <tr>
      <td align="left"><b>Krea-2 Turbo</b><br><i>(1024×1024)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.64\textsf{ s} \cdot 1.58\times}}$<br><i>(10.4 G · <b>−9.0 G</b>)</i></td>
      <td align="right"><b>0.72 s</b> vs 1.01 s (<b>1.40×</b>)<br><i>(14.9 vs 19.4 G · <b>−4.5 G</b>)</i></td>
      <td align="right"><b>0.77 s</b> vs 1.06 s (<b>1.38×</b>)<br><i>(14.9 vs 22.7 G · <b>−7.8 G</b>)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.52\textsf{ s} \cdot 1.63\times}}$ <i>(vs 0.84 s)</i><br><i>(9.7 vs 17.7 G · <b>+1.8 dB</b>)</i></td>
    </tr>
    <tr>
      <td align="left"><b>Qwen-Image-2.1</b><br><i>(1024² + LoRA)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.49\textsf{ s} \cdot 1.09\times}}$<br><i>(6.4 G · <b>−1.7 G</b>)</i></td>
      <td align="right"><b>0.49 s</b> vs 0.53 s (<b>1.09×</b>)<br><i>(8.9 vs 8.1 G)</i></td>
      <td align="right"><b>0.52 s</b> vs 0.59 s (<b>1.12×</b>)<br><i>(8.8 vs 13.3 G · <b>−4.5 G</b>)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.35\textsf{ s} \cdot 1.39\times}}$ <i>(vs 0.48 s)</i><br><i>(6.1 vs 10.4 G · <b>+1.3 dB</b>)</i></td>
    </tr>
    <tr>
      <td align="left"><b>MiniMax-H3 FL2VA</b><br><i>(640², 124f)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{5.21\textsf{ s} \cdot 1.74\times}}$<br><i>(15.8 G · <b>−7.2 G</b>)</i></td>
      <td align="right"><b>7.75 s</b> vs 9.06 s (<b>1.17×</b>)<br><i>(27.8 dB / 0.839 SSIM)</i></td>
      <td align="right"><b>7.78 s</b> vs 9.40 s (<b>1.21×</b>)<br><i>(21.8 vs 21.9 dB)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{6.34\textsf{ s} \cdot 1.32\times}}$ <i>(vs 8.36 s)</i><br><i>(<b>+1.64 dB</b> · clean audio)</i></td>
    </tr>
  </tbody>
</table>

- **Cross-generation official-format wins (SM89 · L40S, 4/4):** **LTX-2.5 22B AV** `INT8` **1.44 s vs 2.56 s (`1.78×`)** · **Qwen-Image-2.1** `INT8` **0.80 s vs 1.13 s (`1.42×`)**, `A8W4` **0.85 s vs 0.88 s (`1.03×`)** · **Krea-2 Turbo** `INT8` **1.31 s vs 1.75 s (`1.33×`)**.
- **Fast MiniMax-H3 Video & Image VAE (`QuantFuncMiniMaxH3VideoVAE`):** Drop-in offline loader verified across all 4 consumer GPU generations: lightweight video VAE **`1.31×–6.24×`** faster decode (**`52.47–54.83 dB`** PSNR, `124f 768×768`), standard video VAE **`1.07×–1.33×`** faster (**`52.72–55.75 dB`** PSNR, **`1.95×–2.15×` lower peak VRAM**), and image VAEs **`54.77–71.5 dB`** PSNR with **`14.4%–19.0%` lower peak VRAM** (`1024×1024`), with full VRAM release on unload; wire directly via `vae_path=...`.
- **6 GB+ low-VRAM streaming (`enable_offload(mode="low_vram")`, SM75 T4 & SM86 A10):** **Qwen-Image-2.1 `A8W4`** in **`2.19–2.29 GiB`** · **Krea-2 `INT8`** in **`2.97–3.03 GiB`** · **LTX-2.5 22B AV (+ 96 Connectors) `INT8`** in **`3.49–3.61 GiB`**; `AutoQuantFuncTransformer.from_pretrained()` auto-detects and runs all 12/12 official checkpoints offline with zero API key.

### 4. 4-Platform Quantized GEMM (`17 / 17` Wins) & Attention (`48 / 48` Wins)

> **Takeaway — Native Kernel Dominance Across Every Precision & Architecture:**
> **17/17 GEMM wins** (`QuantFunc INT4` **`1.30×–1.43×` / `1,008 TFLOPS`**, native SM120 `NVFP4` **`1.36×` / `1,421 TFLOPS`**) and **48/48 attention wins** (`i4` **`1,065 TFLOPS`**, `i4xi8` **`1.35×–1.55×` at `<= 0.98%` Rel-L2**, `i8` **`1.05×–1.24×` at `0.25%–0.71%` Rel-L2**).

<p align="center">
  <img src="assets/fig_4sm_gemm_vs_comfyui.png" width="100%" alt="4-Platform Quantized GEMM Benchmark vs Stock ComfyUI">
</p>

<table width="100%">
  <thead>
    <tr>
      <th align="left" width="185">GPU Platform</th>
      <th align="right" width="185">ComfyUI <code>INT8</code></th>
      <th align="right" width="170"><b>QF <code>INT4</code></b></th>
      <th align="right" width="145">QF <code>INT8</code></th>
      <th align="right" width="170">QF <code>A8W4</code> <i>(Mix / Asym)</i></th>
      <th align="right" width="145">QF <code>NVFP4</code></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left"><b>SM75 · Tesla T4</b></td>
      <td align="right">50.3 T</td>
      <td align="right">$\color{#D92D20}{\mathbf{1.36\times \cdot 58.5\textsf{ T}}}$</td>
      <td align="right"><b>1.20×</b> (48.8 T)</td>
      <td align="right"><b>1.13×</b> / <b>7.28×</b></td>
      <td align="right">—</td>
    </tr>
    <tr>
      <td align="left"><b>SM86 · NVIDIA A10</b></td>
      <td align="right">174.3 T</td>
      <td align="right">$\color{#D92D20}{\mathbf{1.30\times \cdot 195.9\textsf{ T}}}$</td>
      <td align="right"><b>1.15×</b> (175.3 T)</td>
      <td align="right"><b>1.17×</b> / <b>1.15×</b></td>
      <td align="right">—</td>
    </tr>
    <tr>
      <td align="left"><b>SM89 · NVIDIA L40S</b></td>
      <td align="right">423.9 T</td>
      <td align="right">$\color{#D92D20}{\mathbf{1.43\times \cdot 586.7\textsf{ T}}}$</td>
      <td align="right"><b>1.31×</b> (493.0 T)</td>
      <td align="right"><b>1.19×</b> / <b>1.27×</b></td>
      <td align="right">—</td>
    </tr>
    <tr>
      <td align="left"><b>SM120 · RTX PRO 6000</b></td>
      <td align="right">656.3 T <i>(NVFP4 1,003 T)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.37\times \cdot 1,007.5\textsf{ T}}}$</td>
      <td align="right"><b>1.16×</b> (766.9 T)</td>
      <td align="right"><b>1.19×</b> / <b>1.21×</b></td>
      <td align="right"><b>1.36×</b> (1,421 T)</td>
    </tr>
  </tbody>
</table>

<p align="center">
  <img src="assets/fig_4sm_attn_vs_comfyui.png" width="100%" alt="4-Platform QuantFunc Attention i8, i4xi8, i4 vs ComfyUI INT8 Attention and PyTorch SDPA">
</p>

<table width="100%">
  <thead>
    <tr>
      <th align="left" width="180">Platform</th>
      <th align="right" width="210">ComfyUI <code>INT8</code> <i>(SDPA)</i></th>
      <th align="right" width="205"><b>QF <code>i4</code></b> <i>(4-bit)</i></th>
      <th align="right" width="205"><b>QF <code>i4xi8</code></b> <i>(4b×8b)</i></th>
      <th align="right" width="200"><b>QF <code>i8</code></b> <i>(8-bit)</i></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left"><b>SM75 · T4</b></td>
      <td align="right">44.4 T <i>(13.2 T)</i><br><i>(cos 1.0000 · L2 0.07%)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.75\times \cdot 81.7\textsf{ T}}}$<br><i>(cos 0.99946 · L2 3.29%)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.55\times \cdot 68.4\textsf{ T}}}$<br><i>(cos 0.99995 · L2 0.98%)</i></td>
      <td align="right"><b>1.24× · 52.8 T</b><br><i>(cos 0.99998 · L2 0.71%)</i></td>
    </tr>
    <tr>
      <td align="left"><b>SM86 · A10G</b></td>
      <td align="right">115.4 T <i>(64.2 T)</i><br><i>(cos 1.0000 · L2 0.18%)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.34\times \cdot 159.9\textsf{ T}}}$<br><i>(cos 0.99989 · L2 1.46%)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.35\times \cdot 159.7\textsf{ T}}}$<br><i>(cos 0.99996 · L2 0.95%)</i></td>
      <td align="right"><b>1.05× · 121.1 T</b><br><i>(cos 0.99999 · L2 0.45%)</i></td>
    </tr>
    <tr>
      <td align="left"><b>SM89 · L40S</b></td>
      <td align="right">407.5 T <i>(218.8 T)</i><br><i>(cos 1.0000 · L2 0.18%)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.22\times \cdot 495.1\textsf{ T}}}$<br><i>(cos 0.99993 · L2 1.16%)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.45\times \cdot 584.6\textsf{ T}}}$<br><i>(cos 0.99996 · L2 0.90%)</i></td>
      <td align="right"><b>1.11× · 430.5 T</b><br><i>(cos 0.999997 · L2 0.25%)</i></td>
    </tr>
    <tr>
      <td align="left"><b>SM120 · RTX PRO 6000</b></td>
      <td align="right">621.8 T <i>(346.6 T)</i><br><i>(cos 1.0000 · L2 0.18%)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.65\times \cdot 1,065\textsf{ T}}}$<br><i>(cos 0.99994 · L2 1.10%)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.38\times \cdot 888.5\textsf{ T}}}$<br><i>(cos 0.99995 · L2 0.98%)</i></td>
      <td align="right"><b>1.18× · 717.2 T</b><br><i>(cos 0.999997 · L2 0.25%)</i></td>
    </tr>
  </tbody>
</table>

### 5. Engine 0.0.28 Verified Benchmarks (FastCLIP 4-SM, 4-bit DiT Blocks, VSR / 4K, LTX-2.5 3-VAE & Multi-GPU)

Same-weight and matched-schedule measurements across **SM120 (RTX PRO 6000)**, **SM89 (L40S)**, **SM86 (A10G / A10)**, and **SM75 (Tesla T4 16 GB)** *(unmeasured cells remain explicitly pending — never extrapolated)*:

#### Universal `FastClipEncoder` (4-SM Verified · `1.87×–29.41×` vs Stock ComfyUI, Same-Weight SHA-256)

| Text Encoder *(Format · Families)* | SM120 · RTX PRO 6000 | SM89 · L40S | SM86 · A10G | SM75 · Tesla T4 | 6 GB Delta Peak |
|---|---:|---:|---:|---:|---:|
| **`Qwen3-8B` (`INT8`)** *(FLUX.2 Klein / Qwen-Image-2.1 / Z-Image)* | **`7.09×`** (`24.5` vs `173.8 ms`) | **`8.91×`** (`37.4` vs `333.5 ms`) | **`10.58×`** (`76.1` vs `804.9 ms`) | **`9.11×`** (`207.5` vs `1889.9 ms`) | `1.23–1.33 GiB` (`0-OOM`) |
| **`Qwen3-8B` (`A8W4`)** *(4-SM)* | **`8.88×`** | **`10.46×`** | **`10.13×`** | **`8.70×`** | `1.23–1.33 GiB` (`0-OOM`) |
| **`Qwen3-VL-32B` (`INT8` / `NVFP4`)** *(MiniMax-H3 / Image)* | **`9.75×`** (`26.9` vs `262.2 ms`) · `NVFP4` **`14.57×`** (`18.2` vs `265.6 ms`) | **`13.02×`** (`46.6` vs `606.6 ms`) | **`5.82×`** (`200.9` vs `1169.0 ms`) | **`1.87×`** (`1958.8` vs `3657.3 ms`) | `1.21–1.23 GiB` (`0-OOM`) |
| **`Gemma3-12B` (`INT8`)** *(LTX-2.5)* | **`3.76×`** (`150.9` vs `567.2 ms`) | **`3.72×`** (`268.7` vs `1000.3 ms`) | **`5.09×`** (`468.1` vs `2383.6 ms`) | **`881.2 ms` `0-OOM`** *(Stock OOM)* | `1.11 GiB` (`0-OOM`) |
| **`Mistral3-24B` (`INT8`)** *(FLUX.2 Dev)* | **`9.93×`** (`19.9` vs `198.0 ms`) | **`11.22×`** (`33.4` vs `374.4 ms`) | **`15.92×`** (`48.7` vs `775.5 ms`) | **`2.80×`** (`812.0` vs `2269.6 ms`) | `1.39 GiB` (`0-OOM`) |
| **`UMT5-XXL` (`INT8`)** *(Wan 2.2)* | **`13.07×`** (`8.8` vs `114.7 ms`) | **`16.78×`** (`12.8` vs `214.6 ms`) | **`29.41×`** (`18.0` vs `528.8 ms`) | **`29.26×`** (`41.9` vs `1226.3 ms`) | `1.15–1.16 GiB` (`0-OOM`) |

#### 5 Native VSR / 4K Pipelines (Same-Weight 4-SM Real Silicon)

| VSR / 4K Pipeline *(Workload)* | SM120 · RTX PRO 6000 | SM89 · L40S | SM86 · A10G | SM75 · Tesla T4 | 6 GB Stress & Quality |
|---|---:|---:|---:|---:|---|
| **`PS-SR`** *(21f × 1440²)* | **`1.90×`** (`6.85` vs `13.01 s`, `40.70 dB` / `0.9840`) | **`2.02×`** (`11.73` vs `23.67 s`, `39.78 dB`) | **`30.36 s` `0-OOM`** *(Stock OOM)* | **`73.79 s` `0-OOM`** *(Stock OOM)* | `3.24–3.95 GiB` PASS 4/4 SM · `2× L40S` **`1.27×`** (`47.00 dB`) |
| **`RelayVSR x4`** *(21f × 2048²)* | **`1.57×`** warm / **`2.67×`** cold (`0.58` vs `0.91 s`) | **`1.36×`** warm / **`8.12×`** cold (`0.90` vs `1.22 s`) | **`1.32×`** warm / **`2.33×`** cold (`2.74` vs `3.61 s`) | **`1.57×`** warm / **`1.75×`** cold (`7.68` vs `12.04 s`) | `5.35–5.55 GiB` PASS 4/4 SM · **`45.18–47.03 dB`** (`0.9911–0.9928` SSIM) |
| **`SeedVR2 3B`** *(17f × 1088²)* | **`2.63×`** (`4.58` vs `12.06 s`, `32.13 dB`) | **`2.72×`** (`7.09` vs `19.29 s`, `32.07 dB`) | **`1.09×`** warm / **`1.38×`** cold (`29.93` vs `32.71 s`) | **`96.74 s` `0-OOM`** *(Stock OOM)* | **`4.83–5.55 GiB`** PASS 4/4 SM (`T4 4.83` / `A10G 4.92` / `L40S 5.33` / `SM120 5.55`) |
| **`FlashVSR`** *(21f × 2048²)* | **`7.98×`** (`10.03` vs `80.06 s`) | **`4.66×`** (`13.73` vs `63.96 s`) | **`31.60 s` `0-OOM`** *(Stock OOM)* | **`55.17 s` `0-OOM`** *(Stock OOM)* | `4.47–5.08 GiB` PASS (SM86 / SM89 / SM120) |
| **`Open-H3-Regenerate 4K`** *(56f × 1440×2560)* | **`1.74×`** (`36.81` vs `63.99 s`, `27.97 dB` / `0.9402`, 6 GB `5.43 GiB`) | **`1.57×`** warm / **`1.44×`** cold (`73.93` vs `115.97 s`, `25.78 dB` / `0.8962` / `LPIPS 0.054` 2-tile) | **`226.39 s` `0-OOM`** *(6 GB `5.32 GiB`, Stock OOM)* | `Pending` *(Stock OOM; exceeds 40m benchmark cap)* | SM89 6 GB `4.78 GiB` delta / `5.75 GiB` total `0-OOM` |

- **`QuantFunc INT4 v3` DiT Block Speedup vs `INT8 ConvRot` (4-SM Verified):** SM75 **`1.53×–2.12×`**, SM86 **`1.41×–1.93×`**, SM89 **`1.47×–1.80×`**, SM120 `NVFP4` **`1.49×–1.84×`** *(full end-to-end 4-bit updates for `MOSS-Image` & `MiniMax-H3`: Pending final benchmark)*.
- **LTX-2.5 Full 3-VAE FastVAE:** **`1.26×–1.43×`** verified on **SM86 (A10 24 GB)** within `<= 5,632 MiB` peak VRAM *(SM75 / SM89 / SM120 combined 3-VAE timings: Pending final benchmark)*.
- **Multi-GPU Parallel Inference (`2× L40S`, no NVLink):** Consumer GPUs achieve up to **`1.6–1.8×`** speedup; verified on `2× L40S` for **`MiniMax-H3 FL2VA`** **`1.85×`** (`4.87 s` vs `9.01 s`), **`PS-SR`** **`1.27×`** (`4.42 s` vs `5.62 s`), and **`Face Refine v2`** **`1.15×`** (`763.4 ms` vs `877.8 ms`, `99.0 dB` PSNR) *(`Open-H3 4K` 2-GPU scaling: Pending final benchmark)*.

---

## Visual Quality

> **Takeaway — Real 124-Frame 360° Dynamic Audio-Video Fidelity:**
> **QuantFunc INT4** runs **`1.74×` faster (`5.21 s`)** in **`15.8 GiB`** with fluid 360° orbit motion & clean 105 BPM music (`20.9 dB`; Dense `21.8 dB`). Official checkpoints hit **`27.8 dB`** (`INT8`), match `A8W4`, and beat Stock ComfyUI `NVFP4` by **`+1.64 dB`** with clean audio.

<p align="center">
  <img src="assets/fig_h3_visual_comparison.png" width="100%" alt="MiniMax-H3 FL2VA Real 360-Degree Orbit Visual Fidelity Comparison across Quantization Formats">
</p>

Real 360°-orbit MiniMax-H3 FL2VA (`640×640`, 124 frames / 5.2 s, 4 steps on RTX PRO 6000; top = Frame #62 180° back, bottom = Frame #93 270° turn).

---

## Quickstart

```python
import torch
from diffusers import Krea2Pipeline
from quantfunc import AutoQuantFuncTransformer, attach_session_hooks, enable_offload

# Auto-detects all 14 model families (MiniMax-H3 / MiniMax-H3-Image / MOSS-Image / LTX-2.5 / Krea-2 /
# Qwen-Image-2.1 / Qwen-Image 60L / Wan 2.2 / FLUX.2 / FLUX.3 / Ideogram 4.6 dev / Z-Image / FIBO 2.0 / SCAIL-2)
# and format (QuantFunc INT4, official INT8 ConvRot, A8W4, or SM120 NVFP4)
transformer = AutoQuantFuncTransformer.from_pretrained(
    "/path/to/krea2_turbo_int8_convrot.safetensors",  # 100% offline, no API key
    torch_dtype=torch.bfloat16,
)
pipe = Krea2Pipeline.from_pretrained("krea/krea-2", transformer=transformer, torch_dtype=torch.bfloat16)
attach_session_hooks(pipe)
enable_offload(pipe, mode="low_vram")  # runs smoothly on 6 GB+ GPUs

pipe("a cinematic mountain sunrise", num_inference_steps=8).images[0].save("krea2.png")
```

<details>
<summary><strong>LTX-2.5 AV &amp; Online Serving (`ServingPipeline`) Examples</strong></summary>

```python
from diffusers import LTX2Pipeline
from quantfunc import (
    QuantFuncLTX25Transformer3DModel, ServingPipeline,
    apply_cache_on_pipe, apply_sol_on_pipe, ensure_deterministic_scheduler,
)

transformer = QuantFuncLTX25Transformer3DModel.from_pretrained(
    "/path/to/ltx-2.5-22b-distilled-quantfunc-int4.safetensors",
    torch_dtype=torch.bfloat16,
)
pipe = LTX2Pipeline.from_pretrained("Lightricks/LTX-2.5", transformer=transformer, torch_dtype=torch.bfloat16)
ensure_deterministic_scheduler(pipe)
apply_cache_on_pipe(pipe, block_cache=0.05, step_cache=0.12)
apply_sol_on_pipe(pipe, "balanced")  # "off" | "quality" | "balanced" | "fast"

# Thread-safe serving with 1.8 ms hot-swappable LoRAs
server = ServingPipeline(pipe, lora_registry={"style": "/srv/loras/style.safetensors"}, allowed_lora_roots=["/srv/loras"], sticky_loras=True)
out = server.generate("ocean waves at sunset", overrides={"loras": [{"name": "style", "scale": 0.8}], "sol": "balanced"}, num_frames=121, num_inference_steps=20)
```

</details>

---

## Recipes & Serving

- **One-Switch Reference Speedup (`refs_speedup`, `Engine >= 0.0.26` / `0.0.27`):** Pass `refs_speedup=True` (or CLI `--refs-speedup`, or advanced `ConditionSelectConfig`) across all **10** reference-conditioning models (**MiniMax-H3** with automatic adaptive single-stage and two-stage `--split-step` scheduling, **MiniMax-H3-Image**, **Qwen-Image-2.1**, **MOSS-Image**, **Qwen-Image 60L**, **FLUX.2**, **FLUX.3**, **Ideogram 4.6 dev**, **Z-Image Omni**, and **FIBO 2.0**), plus per-request `ServingPipeline` / `POST /v1/generate` overrides.
- **Hot-swap LoRAs (`1.8 ms`) & Preflight:** `transformer.preflight_lora("style.safetensors")` validates family and `ref2v_` trunk compatibility before running; `transformer.set_loras([("style.safetensors", 0.7)])` · `transformer.unload_loras()` (auto-converts Kohya / PEFT / BFL, supports scoped LoRAs and `rank > 512`) work smoothly on 6 GB+ GPUs with zero quality loss (verified zero-OOM at `5.5 GiB` free VRAM & `11/11` workflows on RTX 5060 Ti 8 GB).
- **MOSS-Image & MiniMax-H3-Image (`Engine >= 0.0.25`):** Use `load_moss_image_pipeline(..., vae_path=...)` and `load_minimax_h3_image_pipeline(..., vae_path=...)` for text-to-image and multi-reference image editing with accelerated VAE decoding.
- **MiniMax-H3 HD Two-Stage AV & Fast VAE (`QuantFuncMiniMaxH3VideoVAE` + `export_av_mp4`):** Pass `vae_path="/path/to/minimax_h3_video_vae_36L_quantfunc_int4.safetensors"` (or `minimax_h3_fast_vae_24L_quantfunc_int4.safetensors`; use `*_nvfp4.safetensors` on SM120) to `load_minimax_h3_pipeline(...)` (or load via `load_vae(...)` / `QuantFuncMiniMaxH3VideoVAE.from_pretrained(...)`) for native accelerated MiniMax-H3 video (**`1.31×–6.24×`** faster lightweight / **`1.07×–1.33×`** faster & **`1.95×–2.15×`** less VRAM standard) and image (**`14.4%–19.0%`** less VRAM) decoding with full VRAM release on unload; pairs cleanly with `MiniMaxH3NeuralLatentUpscaler`, 4/6–10 step schedules (`build_h3_flex_sigmas`, incl. `simple` and `standard`), `resolve_video_resolution`, and native `H.264 + AAC` MP4 export via `export_av_mp4`.
- **Fast Cancellation (`CancelledError`) & Load Progress (`set_load_progress_callback`):** Register a stop predicate via `quantfunc.native.set_cancel_callback(lib, fn)` to abort active generation cleanly (**`~0.27 s`** at `768p`), raising `quantfunc.CancelledError`, or monitor model loading via `quantfunc.set_load_progress_callback(lib, fn)`, both staying backward compatible with older engines.
- **Face Refine v2 & InsightFace Weights Notice (`quantfunc.enhance`):** Use `FaceDetectConfig` / `RegionRefineConfig` / `FaceRefineConfig` (`detect_face_tracks` / `refine_regions`) with user-supplied local `.onnx` files (`2.5g_bnkps.onnx` SCRFD-2.5G detector & `w600k_mbf.onnx` ArcFace identity encoder, zero automatic downloads). Note: while InsightFace source code is MIT-licensed, InsightFace's pretrained ONNX weights are **Non-Commercial Research Only** (see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)).
- **LTX-2.5, Krea-2 & Qwen-Image-2.1 Tips:** Improved LTX-2.5 audio fidelity under default `auto` mode (`−65.6%` SM89 / `−30.1%` SM120 / `−28.7%` SM75 speech error), deterministic scheduler support, `off`/`balanced`/`quality`/`fast` speed-quality presets, Krea-2 8+3 two-stage (`denoise=0.3`), and Qwen-Image-2.1 step guidance (**6 steps** with 4-step Lightning LoRA for `t2i`/`edit`; **25 steps without LoRA** for clean `transparent` RGBA alpha).
- **HTTP Serving & Agent Skill:** `quantfunc serve` / `quantfunc render` / `quantfunc auth clear-key`, shared `quantfunc.pipelines.http_server` (`GET /health`, `GET /v1/status`, `POST /v1/generate`, automatic stdlib fallback; [`examples/12_http_fastapi_server.py`](examples/12_http_fastapi_server.py)), and Agent developer guide at [`skills/quantfunc/SKILL.md`](skills/quantfunc/SKILL.md). `quantfunc serve` is intended for self-hosted and internal deployments in accordance with upstream model licenses and [QuantFunc Terms](https://www.quantfunc.com/terms).
- <details><summary><strong>Architecture (`L0 -> L4`), CLI Commands &amp; Runnable Examples</strong></summary>

  <table width="100%">
    <thead>
      <tr>
        <th align="left" width="100">Layer</th>
        <th align="left" width="260">Package</th>
        <th align="left" width="640">Responsibility</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td align="left"><b>L0</b></td>
        <td align="left"><code>quantfunc.native</code></td>
        <td align="left">Frozen <strong>97-symbol</strong> C-API (<strong>ABI 17</strong>, <code>Engine &gt;= 0.0.31</code>: 25 core + <code>qf_vae_*</code>/<code>qf_enhance_*</code> + AudioVAE / Upscaler / VSR / Multi-GPU / Fast CLIP <code>qf_clip_*</code> / checkpoint capability introspection / optional <code>#97</code> VRAM telemetry bindings), static manifest installer, Windows <code>WinVerifyTrust</code>, RAII handles</td>
      </tr>
      <tr>
        <td align="left"><b>L1</b></td>
        <td align="left"><code>quantfunc.core</code></td>
        <td align="left"><code>ParallelConfig</code>, <code>validate_refine_options</code>, <code>SolConfig</code>, <code>EngineConfig</code>, <code>RuntimeOverrides</code>, <code>clear_api_key</code>, LoRA &amp; checkpoint converters, <code>@register_model</code></td>
      </tr>
      <tr>
        <td align="left"><b>L2</b></td>
        <td align="left"><code>quantfunc.models</code></td>
        <td align="left"><code>QuantFuncBaseTransformer</code> + all 14 generative families (incl. <code>SCAIL-2</code> 14B video) &amp; 7 SR/VSR/4K upscalers (<code>Open-H3-Regenerate</code>, <code>PSSR</code>, <code>SeedVR2</code>, <code>RelayVSR</code>, <code>FlashVSR</code>, <code>Kandinsky ImageSR 2.0</code>, <code>Kandinsky 6.0 Video SR 2.0</code>) + universal <code>FastClipEncoder</code> / <code>load_fast_clip</code> (7 native text-encoder architectures: Qwen3 / Qwen3-VL, Qwen2.5-VL, Mistral, Llama, Gemma-3, Gemma-4, UMT5; <code>MOSS-Image</code> <code>Qwen3.5-9B</code> not yet in Phase 1 native Fast CLIP) + universal <code>QuantFuncVAE</code> / <code>QuantFuncAudioVAE</code> (incl. LTX-2.5 3-VAE) &amp; <code>QuantFuncMiniMaxH3VideoVAE</code></td>
      </tr>
      <tr>
        <td align="left"><b>L3</b></td>
        <td align="left"><code>quantfunc.accelerate</code>, <code>quantfunc.sampling</code>, <code>quantfunc.enhance</code>, <code>quantfunc.tools</code></td>
        <td align="left">Instance hooks, <code>request_scope</code>, <code>FlowMatchResMultistepScheduler</code>, <code>FlowMatchLCMScheduler</code>, <code>apply_image_cas</code>, <code>MultiStageRunner</code>, native Face Refine v2 (<code>FaceRefineConfig</code>, <code>CallbackRefineBackend</code> with RePaint mask) &amp; progressive AV handoff</td>
      </tr>
      <tr>
        <td align="left"><b>L4</b></td>
        <td align="left"><code>quantfunc.pipelines</code>, <code>quantfunc.cli</code></td>
        <td align="left">All generative loaders + all 7 SR/VSR pipelines (<code>QuantFuncPSSRPipeline</code> / <code>QuantFuncOpenH3RegeneratePipeline</code> / <code>QuantFuncSeedVR2Pipeline</code> / <code>QuantFuncRelayVSRPipeline</code> / <code>QuantFuncFlashVSRPipeline</code> / <code>QuantFuncKandinskyImageSRPipeline</code> / <code>QuantFuncKandinskyVideoSRPipeline</code>), unified 3D <code>MiniMaxH3NeuralLatentUpscaler</code> (<code>minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors</code>, <code>2.0×</code> default across Python SDK &amp; ComfyUI), multi-GPU pass-through, <code>export_av_mp4</code>, <code>ServingPipeline</code>, <code>quantfunc</code> CLI</td>
      </tr>
    </tbody>
  </table>

  **CLI:** `quantfunc doctor [--print-gpu-id]` · `update [--mirror auto|global|cn]` · `install-engine` · `update-engine` · `clip-convert` · `license status|activate|refresh` · `convert-lora` · `convert-checkpoint` · `estimate-vram` · `render` · `serve` · `auth set-key / status / clear-key`

  **Examples ([`examples/`](examples/)):** [`pssr_video_upscale.py`](examples/pssr_video_upscale.py) · [`scail2_animate.py`](examples/scail2_animate.py) · [`kandinsky_imagesr_4k.py`](examples/kandinsky_imagesr_4k.py) · [`kandinsky_vsr_video_upscale.py`](examples/kandinsky_vsr_video_upscale.py) · [`openh3_regenerate_4k.py`](examples/openh3_regenerate_4k.py) · [`krea2_t2i.py`](examples/krea2_t2i.py) · [`krea2_t2i_two_stage.py`](examples/krea2_t2i_two_stage.py) · [`qwen_image21_t2i.py`](examples/qwen_image21_t2i.py) · [`qwen_image21_transparent.py`](examples/qwen_image21_transparent.py) · [`qwen_image21_edit.py`](examples/qwen_image21_edit.py) · [`ltx25_t2v_two_stage.py`](examples/ltx25_t2v_two_stage.py) · [`minimax_h3_fl2va.py`](examples/minimax_h3_fl2va.py) · [`minimax_h3_fl2va_two_stage.py`](examples/minimax_h3_fl2va_two_stage.py) · [`minimax_h3_ref2va.py`](examples/minimax_h3_ref2va.py) · [`minimax_h3_ref2va_two_stage.py`](examples/minimax_h3_ref2va_two_stage.py) · [`minimax_h3_image_t2i.py`](examples/minimax_h3_image_t2i.py) · [`moss_image_t2i.py`](examples/moss_image_t2i.py) · [`ideogram46_t2i.py`](examples/ideogram46_t2i.py) · [`zimage_t2i.py`](examples/zimage_t2i.py) · [`fibo2_t2i.py`](examples/fibo2_t2i.py) · [`fibo2_edit_turbo.py`](examples/fibo2_edit_turbo.py) · [`custom_multi_stage.py`](examples/custom_multi_stage.py) · [`12_http_fastapi_server.py`](examples/12_http_fastapi_server.py)

</details>

---

## Network, Offline Policy & Terms

> **Takeaway — Zero Telemetry, Zero Startup Network Calls, Zero Prompt/Media Uploads:**
> Single-GPU official model formats (`INT8 ConvRot`, `A8W4`, `NVFP4`, dense `BF16`/`FP16`) run 100% offline with zero network requests and zero API key required.

<table width="100%">
  <thead>
    <tr>
      <th align="left" width="270">Scenario</th>
      <th align="left" width="200">Network Access</th>
      <th align="left" width="530">Details</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left"><b>Single-GPU Official Formats &amp; Local Inference</b></td>
      <td align="left"><b>100% Offline (0 checks)</b></td>
      <td align="left"><b>Zero network requests, zero hostname collection, no API key required</b> — covers single-GPU official weights (<code>INT8 ConvRot</code> / <code>A8W4</code> / <code>NVFP4</code> / dense <code>BF16</code>/<code>FP16</code>) as well as local community / non-commercial weights (subject to each upstream model's license).</td>
    </tr>
    <tr>
      <td align="left"><b>Optional Authenticated Workflows &amp; Privacy</b></td>
      <td align="left"><b>Authenticated flows only</b></td>
      <td align="left"><b>Ephemeral containers (<code>QF_LICENSE_MODE=cloud_lease</code>):</b> Supported alongside <code>QUANTFUNC_API_KEY</code> on stateless containers (AutoDL / RunPod / Modal).<br><b>Zero OS Hostname Collection:</b> OS hostnames are <b>never</b> collected or transmitted on any path (offline or authenticated). Only an anonymous GPU hardware-derived Device ID (inspectable via <code>quantfunc doctor --print-gpu-id</code> / <code>[QuantFunc] Device ID</code>) is used for seat binding and self-service unbinding in <a href="https://www.quantfunc.com/account">Account Portal</a>. Zero background inference heartbeats.</td>
    </tr>
    <tr>
      <td align="left"><b>Manual engine install / update</b></td>
      <td align="left">Explicit CLI only (HTTPS + SHA-256)</td>
      <td align="left">Zero silent downloads on <code>import quantfunc</code>, <code>load_lib()</code>, or <code>from_pretrained()</code>; run <code>quantfunc update</code> explicitly to fetch binaries from Cloudflare R2 (<code>https://releases.quantfunc.com/engine</code>) — <b>live now (<code>v0.0.31</code>)</b>: signed single-file manifest verified offline against pinned release public keys + dual-floor anti-downgrade + strong-<code>ETag</code> HTTP Range resume (<code>206 Partial Content</code>) + whole-file SHA-256; <b>coming soon (next release)</b>: hardware-backed <b>Google Cloud &amp; SSL.com</b> Windows <code>MYNDEER LLC</code> Authenticode + RFC 3161 timestamp, automatically enforced via native Win32 <code>WinVerifyTrust</code> once flipped on in the signed release manifest (zero client update required); <code>QF_ENGINE_OFFLINE_MANIFEST=1</code> for strict air-gap; <code>QF_AUTO_UPDATE=0</code> retained as deprecated no-op; override with <code>QF_NATIVE_SO_PATH</code>.</td>
    </tr>
  </tbody>
</table>

Full network policy: [`docs/NETWORK.md`](docs/NETWORK.md) · Install & runtime deps: [`docs/RUNTIME_DEPS_INSTALL.md`](docs/RUNTIME_DEPS_INSTALL.md) · Third-party notices: [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) · SDK source: **Apache-2.0** ([`LICENSE`](LICENSE)) · Native engine: [QuantFunc Terms](https://www.quantfunc.com/terms) · [Privacy](https://www.quantfunc.com/privacy) · [Account Portal](https://www.quantfunc.com/account) · Security: [`SECURITY.md`](SECURITY.md) · Agent skills: [`quantfunc`](skills/quantfunc/SKILL.md) · [`quantfunc_install`](skills/quantfunc_install/SKILL.md) · [`quantfunc_update`](skills/quantfunc_update/SKILL.md)

### Network Endpoints & Regional Fallback

Default endpoints are transparently declared in the plaintext JSON file [`quantfunc/config.default.json`](quantfunc/config.default.json) (`server_url` and `fallback_endpoints`) — never hidden in Python code:

- **Primary endpoint (`server_url`):** `https://service.quantfunc.com` (Cloudflare global edge).
- **Optional regional fallback (`fallback_endpoints`):** `["https://service.quantfunc.cn"]`, pointing to the exact same **AWS US server** with identical TLS certificate pinning and cryptographic signature verification. It is queried **only** when Cloudflare is unreachable (e.g., Mainland China or restricted networks), and **only** during explicit authenticated flows.
- **How to disable or override** (strict precedence: explicit argument > env var > user `config.json` > `quantfunc/config.default.json` > `()`):
  - Set `"fallback_endpoints": []` in `~/.config/quantfunc/config.json` (or remove the entry in `quantfunc/config.default.json`). Once present in your `config.json`, even `[]` immediately takes effect and never falls back to the bundled default; `quantfunc auth set-key` / `clear-key` preserve your setting and comments.
  - Or set the environment variable `QF_FALLBACK_ENDPOINTS=""` (also accepts `"[]"`, `"none"`, a JSON array, or comma-separated `https://` URLs).

**说明（中文）：** 默认网络端点明文声明于 [`quantfunc/config.default.json`](quantfunc/config.default.json)：主节点 `server_url` 走 Cloudflare 全球边缘；`fallback_endpoints`（`https://service.quantfunc.cn`）仅为 Cloudflare 不可达地区（如中国大陆）准备的区域中继，回源至同一 **AWS 美国服务器** 并执行同等 TLS 证书钉扎与加密签名校验。如不需要，请在 `~/.config/quantfunc/config.json` 中设置 `"fallback_endpoints": []`（或移除默认文件条目），或设置环境变量 `QF_FALLBACK_ENDPOINTS=""`（支持 `"[]"` / `"none"` / JSON 数组 / 逗号分隔 `https://` URL）即可彻底关闭。

### Third-Party Model Licenses & Non-Affiliation Notice

- **Inference Code Only — No Restricted Weights Distributed:** This SDK provides local inference and CUDA acceleration interface code only; it does **not** include, host, or distribute restricted third-party model weights or face-analysis `.onnx` weights.
- **Upstream Model Licenses:** Users must obtain and comply with each upstream model's official license:
  - **Non-Commercial Upstream Licenses:** **Ideogram 4.6 dev** (`Ideogram 4.6 Non-Commercial License`), **Bria FIBO 2.0 / 1.5** (`FIBO 2.0` `dev`/`edit-turbo`, non-commercial / CC BY-NC 4.0 unless authorized by Bria AI), **Qwen-Image-2.1** (`Qwen Research License`), and **FLUX.2 `[dev]`** / **FLUX.2 `[klein] 9B`** (plus legacy **FLUX.1 `[dev]`** / **Kontext-dev**, FLUX Non-Commercial License).
  - **Community Licenses with Upstream Thresholds:** **FLUX.3 Image** (`FLUX Kommunity License`), **Krea-2**, **LTX-2.5**, and **MiniMax-H3** / **MiniMax-H3-Image** (`MiniMax-H3 Community License`).
  - **Permissive Apache-2.0 / MIT Models:** **MOSS-Image**, **FLUX.2 `[klein] 4B`**, **Qwen-Image** / **Qwen-Image-2512** / **Qwen-Image-Edit-2511**, **Wan 2.2**, **SCAIL-2** (Apache-2.0 / MIT), **Z-Image**, **PS-SR**, **SeedVR2**, **RelayVSR**, **FlashVSR** (`TCDecoder` under MIT), **Kandinsky ImageSR 2.0** (MIT; FLUX.1-schnell VAE under Apache-2.0), and **Kandinsky 6.0 Video SR 2.0** (MIT / Apache-2.0; KVAE-3D under Apache-2.0).
- **InsightFace Non-Commercial Pretrained Weights Notice (`quantfunc.enhance` / Face Refine v2):** InsightFace upstream source code is **MIT**, whereas default pretrained ONNX weights (`2.5g_bnkps.onnx` SCRFD-2.5G & `w600k_mbf.onnx` ArcFace / `buffalo_m.zip`) are strictly **Non-Commercial Research Only** under InsightFace terms and are never bundled or auto-downloaded by this SDK.
- **Non-Affiliation:** This SDK and QuantFunc are independent projects and are **not** affiliated with, endorsed by, or sponsored by any of the above third-party model providers (including **NVIDIA**, **Ideogram AI, Inc.**, and **InsightFace / DeepInsight**). All third-party product names, model names, and trademarks belong to their respective owners.

---

## Recent Updates

Full bilingual release history: [`CHANGELOG.md`](CHANGELOG.md).

### SDK 0.1.13 · Engine 0.0.31

- **Cold-Start, Native Multimodal `FastClipEncoder`, Hardware Video Muxing & Multi-Tier Low-VRAM Stability (`0.1.13`):** Added native CUDA multimodal vision encoding & asynchronous preloading/warmup (`FastClipEncoder`), cutting MiniMax-H3 `1344×768` 362-frame audio-video cold start by **`14.0 s`** (`66.9 s → 52.9 s`) with **`38.9 s`** warm end-to-end generation on RTX PRO 6000; accelerated `export_av_mp4` with hardware `h264_nvenc` auto-probing (falling back seamlessly to `libx264` / PyAV while preserving original mono/stereo audio); and aligned adaptive `6 GB – 96 GB` Linux & Windows WDDM VRAM/Host-RAM residency (`96.5%–97.8%` active WDDM utilization, `0` OOM, `0.0 MiB` leak drift).
- **`Kandinsky ImageSR 2.0` & `Kandinsky 6.0 Video SR 2.0` Super-Resolution Pipelines (`0.1.13`):** Added `QuantFuncKandinskyImageSRTransformer`, `QuantFuncKandinskyImageSRPipeline`, `load_kandinsky_imagesr_pipeline`, `validate_kandinsky_imagesr_checkpoint` (4B & Flash 2B, calibrated 27-entry creativity / 26-step schedule, 5-level binomial wavelet color correction) and `QuantFuncKandinskyVideoSRTransformer`, `QuantFuncKandinskyVideoSRPipeline`, `load_kandinsky_vsr_pipeline`, `validate_kandinsky_vsr_checkpoint` (2-step distilled & multi-step teacher, `2x`/`2.25x`/`4x`, KVAE-3D + optional single-handle `Kandinsky3D` latent upscaler, exact rational FPS resampling & audio preservation, per-instance `request_scope` VRAM cleanup).
- **`SCAIL-2` Support, `Engine 0.0.31` Session Options, Live Auth Refresh & Signed Manifest Enforcement (`0.1.13`):** Added `QuantFuncScail2Transformer3DModel`, `QuantFuncScail2Pipeline`, `load_scail2_pipeline`, `build_scail2_sigmas`, and `extract_scail2_mask_to_28ch` (`SCAIL-2` 14B video-only model family); expanded `SESSION_OPTIONS_ALLOWLIST` (`48 -> 50`) with Engine `>= 0.0.31`-gated `ref_mask_flag` and `step_cache_diff_beta` (`CacheConfig.step_cache_diff_beta`, `FORBIDDEN_CREATE_KEYS=26`); added live native-library auth cache refresh after `save_api_key` / `clear_api_key` and updated trial/license diagnostic metadata; retired legacy unauthenticated manifest fallback endpoints in favor of signed manifest envelopes; and bumped `QF_SDK_EXPECTED_ENGINE_VERSION` to `"0.0.31"` (bundled `engine_manifest.json` pinned to released Engine `0.0.31`).

### SDK 0.1.12 · Engine 0.0.30

- **Multi-GPU Variable-Length CFG Parallelism, Multi-GPU VAE Tiling & Pipeline Defaults (`0.1.12`):** Unlocked `B=2` `cfg_context_pairs` (`SESSION_OPTIONS_ALLOWLIST=44`) and dual-branch context identity tracking across all 13 DiT families (all 3 video families and all 10 image models, with automatic fallback for older engines); forwarded `parallel`, `devices`, and `license_path` cleanly across all 10 image loaders and video VAE paths (`LTX-2.5` / `Wan 2.2` / `VSR` / `PS-SR` / `OpenH3-Regenerate`) while disallowing unsupported `ulysses_sp`/`stage_split` on `VSR` and `PS-SR`; updated `MiniMax-H3` defaults (`schedule="standard"` and `scheduler="lcm"` for `load_minimax_h3_pipeline`, `quantfunc serve`, and `quantfunc render`) alongside Engine `0.0.30` multi-GPU transformer and low-VRAM VAE improvements (`QF_SDK_EXPECTED_ENGINE_VERSION = "0.0.30"`).

### SDK 0.1.11 · Engine 0.0.29

- **Intuitive Step-Count Refinement (`refine_steps`), Plugin Code Propagation, Pro-Card Seat Protection & Engine `0.0.29` Stability (`0.1.11`):** Added intuitive integer `refine_steps` (`0..64`, CLI `--refine-steps`, `refine_steps_to_pct`, plus `RuntimeOverrides` / `apply_runtime_overrides` support with lossless rollback) across all 13 DiT loaders and transformers with lossless per-session conversion and full backward compatibility for `refine_step_pct` (fail-closed `ValueError` when both are specified simultaneously); added `quantfunc.set_plugin_code()` / `quantfunc.get_plugin_code()`, `AuthConfig.plugin_promo_code`, `QUANTFUNC_PLUGIN_CODE` / `QF_PLUGIN_CODE` propagation across native `QFAuthConfig` and CLI `quantfunc license activate/refresh` (`X-QF-Plugin-Code`), `PRO_CARD_NOT_ALLOWED` guidance metadata, strict 8-character sanitization, silent invalid-input fallback, and automatic 40B/48B backward compatibility across Engine `0.0.28` and `0.0.29` (ABI `17`, `94` symbols). Paired with Engine `0.0.29` pro-card seat preflight checks, cross-SM inference stability, and spatial consistency updates.

### SDK 0.1.10 · Engine 0.0.28

- **MiniMax-H3 `simple` Schedule Preset & Local Cache Refresh (`0.1.10`):** Added the `"simple"` preset (`(1.0, 0.0)`) to `H3_FLEX_SCHEDULES` (`build_h3_flex_sigmas` / `make_minimax_h3_two_stage_stages`) for single-stage 4-step `res_multistep` sampling, plus a silent one-time refresh for stale local cache entries (respecting offline mode); reuses Engine `0.0.28`.

### SDK 0.1.9 · Engine 0.0.28

- **Fast CLIP (4-SM Verified `1.87×–29.41×`), Multi-GPU (`1.85×` on `2× L40S`), LTX-2.5 3-VAE (`1.26×–1.43×` SM86), 5 Native VSR / 4K Upscalers, `LatentResizer3D`, Face Refine v2, Step-Level Refinement, Sealed/4-bit H3 Video VAE & Signed R2 Updates (`0.1.9`):** Upgraded to the **94-symbol C-API (ABI `17`)** (`#1..#94`, safe `UnsupportedError` on legacy `< 0.0.28` engines); added **`FastClipEncoder` / `load_fast_clip`** (7 native text-encoder architectures covering `Qwen3-4B/8B`, `Qwen3-VL-4B/8B/32B`, `Qwen2.5-VL-7B`, `Mistral-Small-3.1-24B`, `Llama-3-8B`, `Gemma-3-12B`, `Gemma-4-12B/31B`, `UMT5-XXL`; `Qwen3.5-9B` not yet in Phase 1; verified **`1.87×–29.41×`** across SM75 / SM86 / SM89 / SM120 with `881.2 ms` `0-OOM` Gemma3-12B on T4 vs Stock OOM + `quantfunc clip-convert`), `ParallelConfig` multi-GPU execution (up to **`1.6–1.8×`** on consumer GPUs without NVLink; verified **`1.85×`** MiniMax-H3 FL2VA, **`1.27×`** PS-SR `47.00 dB`, and **`1.15×`** Face Refine v2 `99.0 dB` on `2× L40S`), **LTX-2.5 full 3-VAE Native FastVAE** (**`1.26×–1.43×`** on SM86 A10 `<= 5,632 MiB`; SM75/SM89/SM120 3-VAE pending), 4-SM native **`LatentResizer3D`** (`minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors`, `2.0×` default across Python SDK & ComfyUI), **NVIDIA `QuantFuncOpenH3RegeneratePipeline`** (verified SM120/SM89/SM86: **`1.74×`** Native 4K on SM120 / **`1.57×` warm [`1.44×` cold]** on SM89 [`115.97 s → 73.93 s`, `PSNR 25.78 dB`, `SSIM 0.8962`, `LPIPS 0.054` on 48 GB 2-tile VAE decode; 6 GB stress `4.78 GiB` delta / `5.75 GiB` total `0-OOM`] / `226.39 s` `0-OOM` on SM86; SM75 pending [Stock OOM; exceeds 40m benchmark cap]), **`QuantFuncPSSRPipeline`** (**`1.90×`** SM120 `40.70 dB` / **`2.02×`** SM89 / `0-OOM` SM86 & SM75; **`1.27×`** `47.00 dB` on `2× L40S`), **`QuantFuncSeedVR2Pipeline`** (**`2.63×`** SM120 / **`2.72×`** SM89 / **`1.09×` warm** SM86 / `96.74 s` `0-OOM` SM75; 6 GB stress **`4.83–5.55 GiB` PASS 4/4 SM** [`T4 4.83` / `A10G 4.92` / `L40S 5.33` / `RTX PRO 6000 5.55`]) / **`QuantFuncRelayVSRPipeline`** (4/4 SM verified on `x4`: **`1.32×–1.57×` warm / `1.75×–8.12×` cold**, `45.18–47.03 dB`) / **`QuantFuncFlashVSRPipeline`** (**`7.98×`** SM120 / **`4.66×`** SM89 / `0-OOM` SM86 & SM75), **`FLUX.2 Klein 9B`** (4-SM verified **`2.04×`** T4 / **`1.99×`** A10G / **`3.32×`** L40S / **`23.46×`** SM120) plus 4-bit DiT block speedups (**`1.41×–2.12×`** vs `INT8 ConvRot`), **Face Refine v2** + explicit `refine_step_pct` / `refine_step_anchor` across all 13 DiT loaders (with MOSS-Image default step-0 refinement), native **Sealed & 4-bit MiniMax-H3 Video VAE** encode/decode support via `load_vae()` & `QuantFuncMiniMaxH3VideoVAE`, static `engine_manifest.json` (`--mirror auto|global|cn`, pinned-key signed R2 manifest + dual-floor anti-downgrade + SHA-256 live now; hardware-backed Google Cloud & SSL.com Windows `MYNDEER LLC` Authenticode + RFC 3161 timestamp coming soon in the next release and auto-enforced via native Win32 `WinVerifyTrust` once enabled in the signed manifest), `--print-gpu-id`, and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

### SDK 0.1.8 · Engine 0.0.27

- **13 Model Families (4-SM Verified), Standalone FaceRefine V4, Universal `QuantFuncVAE`, Audio `refs_speedup`, Dual-Transformer Handoff & Manual `quantfunc update` (`0.1.8`):** Added 7 new model families (**Qwen-Image 60L**, **Wan 2.2** [A14B & TI2V 5B], **FLUX.2** [Klein 4B/9B & Dev 32B], **FLUX.3 Image**, **Ideogram 4.6 dev**, **Z-Image** [Turbo/Base/Omni], and **FIBO 2.0**) with full **SM75/SM86/SM89/SM120** verified E2E benchmarks vs Stock ComfyUI (up to **`11.30×`**), universal **`QuantFuncVAE` / `load_vae(...)`** for 2D/3D Conv-ResNet VAEs (incl. H3-aligned spatial/temporal sparsity and 4D/5D `int8_tensorwise` conversion & `--verify`), model-agnostic native **`quantfunc.enhance`** standalone Face/Region Refinement (`detect_face_tracks` / `refine_regions` with shot-cut isolation, adaptive denoise, identity anchoring, dense `int8` attention isolation, and 4-tier VRAM temporal chunking across all 14 pipelines), expanded `refs_speedup` to all **10** reference-conditioning models plus dedicated audio reference selection (`AudioSelectConfig`, `NativeAudioCodecProvider`), added dual-transformer peer handoff (`keep_host_backup`, `peer_handoff_context`, per-transformer cursor indexing), and replaced background auto-updates with explicit `quantfunc update` (Anti-SSRF + `--allow-private-mirror` + `--upgrade-pkg`).

### SDK 0.1.7 · Engine 0.0.26

- **One-Switch `refs_speedup` & Condition Selection (`0.1.7`):** Added `refs_speedup=True`, `ConditionSelectConfig`, `build_refs_speedup_config`, `resolve_refs_speedup_schedule`, and CLI `--refs-speedup` / `--split-step` (defaulting `<= 5`-step MiniMax-H3 two-stage to `split_step=1`) across MiniMax-H3, MiniMax-H3-Image, Qwen-Image-2.1, MOSS-Image, and `ServingPipeline` / HTTP serving; exported `set_load_progress_callback` / `has_load_progress_callback_api`; added scoped LoRAs, `rank > 512` support, and `ref2v_` filename-precedence LoRA trunk preflight aligned with `Engine 0.0.26` native 4-bit and quantized runtime enhancements.

### SDK 0.1.6 · Engine 0.0.25

- **ConvRot INT8 Checkpoint Converter (`0.1.6`):** Added `quantfunc convert-checkpoint` (alias `convert-int8` and standalone `python3 -m quantfunc.core.checkpoint_convert`) for inspecting (`--inspect`, zero `torch` import) and converting BF16/FP16/FP32 floating-point, FP8, and community/bare INT8 safetensors weights across all 8 QuantFunc-supported architectures with atomic writes, header self-checks, and optional `--verify`; see [`docs/checkpoint-convert.md`](docs/checkpoint-convert.md). Reuses Engine `0.0.25`.

### SDK 0.1.5 · Engine 0.0.25

- **Instant On-Demand VAE Loading (`0.1.5`):** `QuantFuncMiniMaxH3VideoVAE` and MiniMax-H3 pipelines now load on demand (**`9.75–163.66 ms`** cold return on 1.85–4.85 GiB checkpoints, **`0 B`** VRAM until first `decode()`), read only needed weights for reference-image encoding, release VRAM cleanly to `0 B` with exact reload fidelity, handle concurrent GPU switching cleanly, and default `pinned_memory` to `False` — reusing Engine `0.0.25`.

### SDK 0.1.4 · Engine 0.0.25

- **New Models (`100% offline, no API key`):** Added **MOSS-Image** (`load_moss_image_pipeline`, `1.20×`/`1.29×` vs Stock ComfyUI on SM89) and **MiniMax-H3-Image** (`load_minimax_h3_image_pipeline`, `1.11×`/`1.24×` vs Stock ComfyUI on SM89), with CLI `render`/`serve` parity and examples ([`moss_image_t2i.py`](examples/moss_image_t2i.py), [`minimax_h3_image_t2i.py`](examples/minimax_h3_image_t2i.py)).
- **Fast MiniMax-H3 Video & Image VAE (`QuantFuncMiniMaxH3VideoVAE`):** One-line `vae_path=...` acceleration across all 4 consumer GPU generations: **`1.31×–6.24×`** faster decode on lightweight video VAE (`52.47–54.83 dB` PSNR), **`1.07×–1.33×`** faster & **`1.95×–2.15×` lower peak VRAM** on standard video VAE (`52.72–55.75 dB` PSNR), and **`14.4%–19.0%` lower peak VRAM** (`54.77–71.5 dB` PSNR) on image VAEs, with full VRAM release on unload.
- **6 GB+ Low-VRAM & Fast Cancellation:** Verified zero-OOM at **`5.5 GiB`** free VRAM (MiniMax-H3 `INT8` + LoRA + native video VAE) and **`11/11`** workflows on RTX 5060 Ti 8 GB; added `preflight_lora` checks and **`~0.27 s`** mid-run cancellation (`CancelledError`).
- **Cleaner Audio & Improved Installer:** Reduced LTX-2.5 speech error under default `auto` mode by **`65.6%`** (SM89), **`30.1%`** (SM120), and **`28.7%`** (SM75) with unchanged step speed; hardened CUDA environment auto-detection across Linux & Windows.
- **ComfyUI Parity & Serving:** Added two-stage HD upscaling (`MiniMaxH3NeuralLatentUpscaler`), flexible 6–10 step schedules, native `H.264 + AAC` MP4 export (`export_av_mp4`), `quantfunc serve`/`render`/`auth clear-key`, [`docs/NETWORK.md`](docs/NETWORK.md), and [`skills/quantfunc/SKILL.md`](skills/quantfunc/SKILL.md).

### SDK 0.1.3 · Engine 0.0.24

- Auto-detection & native 4-SM support for official ComfyUI `INT8 ConvRot`, `A8W4` (Mixed & Asymmetric), and SM120 `NVFP4` across 4 model families (**`1.09×–4.26×`** vs Stock ComfyUI, **`1.50×–2.86×`** vs Diffusers, up to **`−11.0 GiB`** VRAM), **100% offline with zero API key**; verified **6 GB+ low-VRAM streaming** (`2.19–3.61 GiB`), bilingual [`README_zh.md`](README_zh.md), and [`SECURITY.md`](SECURITY.md).

---

## Community

[Website](https://www.quantfunc.com/) · [Docs](https://www.quantfunc.com/docs/python-sdk) · [Methodology](https://www.quantfunc.com/methodology) · [ComfyUI Docs](https://www.quantfunc.com/docs/comfyui) · [Terms](https://www.quantfunc.com/terms) · [Privacy](https://www.quantfunc.com/privacy) · [Hugging Face](https://huggingface.co/QuantFunc) · [ModelScope](https://www.modelscope.cn/profile/QuantFunc) · [Discord](https://discord.gg/jCp9TpFWcn) · [ComfyUI Plugin](https://github.com/QuantFunc/ComfyUI-QuantFunc)

<div align="center" id="wechat">
  <img src="https://raw.githubusercontent.com/QuantFunc/ComfyUI-QuantFunc/main/assets/WeChat.jpg" width="220" alt="WeChat Group">
</div>
