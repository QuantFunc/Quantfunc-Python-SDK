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
  <a href="#supported-model-families">Models (13 + 5 VSR)</a> &nbsp;·&nbsp;
  <a href="#benchmarks-vs-diffusers--comfyui">Benchmarks</a> &nbsp;·&nbsp;
  <a href="#visual-quality">Visual Quality</a> &nbsp;·&nbsp;
  <a href="#quickstart">Quickstart</a> &nbsp;·&nbsp;
  <a href="#installation">Installation</a> &nbsp;·&nbsp;
  <a href="#recipes--serving">Recipes</a> &nbsp;·&nbsp;
  <a href="#network-offline-policy--terms">Offline &amp; Terms</a> &nbsp;·&nbsp;
  <a href="CHANGELOG.md">Changelog</a>
</p>

---

# QuantFunc Python SDK

## Highlights

Drop-in, layered (`L0 -> L4`) native C++/CUDA runtime for `torch` & `diffusers` (pure-Python wheel `py3-none-any`), powered by **QuantFunc PC Engine `0.0.28`** across **SM75 / SM86 / SM89 / SM120** (single & multi-GPU, Linux & Windows, CUDA 12/13) — **1–3 lines of code for 13 native diffusion families, 5 video super-resolution & 4K upscaling architectures, 13/13 Fast VAE, and Fast CLIP (`FastClipEncoder`)**.

- **Flagship Speed Across Every Format:** Swap in `AutoQuantFuncTransformer` in 1–3 lines with zero conversion for `QuantFunc INT4` and official `INT8 ConvRot` / `A8W4` / `NVFP4` checkpoints — **`1.50×–2.86×`** faster than Diffusers and **`1.09×–4.26×`** faster than Stock ComfyUI (up to **`11.30×`** on SM75 T4); `QuantFunc INT4` matches or beats native `NVFP4` on RTX 50-series / Blackwell (`1,008` vs `1,003 TFLOPS`, MiniMax-H3 `3.13 s` vs `4.06 s`), sweeping **17/17 GEMM** & **48/48 attention** wins (up to **`1.75×`** vs ComfyUI `INT8` / **`5.33×`** vs SDPA, **`1,065 TFLOPS`**).
- **6 GB+ Low-VRAM Zero-OOM:** Cuts VRAM **`4.5×`** (33B resident in **`14.6 GiB`**), verified zero-OOM at **`5.5 GiB`** free VRAM (`enable_offload(pipe, mode="low_vram")`) with **`11/11`** end-to-end passes on RTX 5060 Ti 8 GB.
- **13/13 `QuantFuncFastVAE` + Universal Fast CLIP (`FastClipEncoder` / `load_fast_clip`, 4-SM Verified `1.87×–29.41×`, New in Engine 0.0.28):** One-line acceleration for all 13/13 2D/3D/Audio VAEs (now including **LTX-2.5 full 3-VAE native acceleration**: **`1.26×–1.43×`** verified on SM86 A10 within `<= 5,632 MiB` VRAM, SM75/SM89/SM120 combined 3-VAE pending final benchmark; lightweight H3 video decode **`1.31×–6.24×`** faster at `52.47–54.83 dB` PSNR, standard video VRAM **`1.95×–2.15×`** lower). **`FastClipEncoder`** (`load_fast_clip`) accelerates **7 native text-encoder architectures** across mainstream model families (`Qwen3-4B/8B`, `Qwen3-VL-4B/8B/32B`, `Qwen2.5-VL-7B`, `Mistral-Small-3.1-24B`, `Llama-3-8B`, `Gemma-3-12B`, `Gemma-4-12B/31B`, `UMT5-XXL`; `Qwen3.5-9B` for MOSS-Image not yet in Phase 1 native Fast CLIP) across all 4 SM generations (**`1.87×–29.41×`** speedup vs Stock ComfyUI; `Gemma3-12B` `881.2 ms` `0-OOM` on T4 where Stock OOMs) with INT8 attention, `NVFP4` / `INT8 ConvRot` / `A8W4`, optional sparse attention (`off` / `balanced` / `fast`), 6 GB+ streaming, and `quantfunc clip-convert`.
- **5 Native Video Super-Resolution & 4K Upscalers, 4-SM `LatentResizer3D`, Modular Multi-GPU & Face Refine v2:** Ships **NVIDIA `Open-H3-Regenerate`** (`2K` / `2K-IC` / **Native 4K**, verified SM120/SM89/SM86: **`1.74×`** on SM120, **`1.57×` warm / `1.44×` cold** on SM89 [`115.97 s → 73.93 s`, `PSNR 25.78 dB`, `SSIM 0.8962`, `LPIPS 0.054` on 48 GB 2-tile VAE decode; 6 GB stress `4.78 GiB` delta / `5.75 GiB` total `0-OOM`], and `226.39 s` `0-OOM` on SM86 where Stock OOMs; SM75 `UNVERIFIED:` [Stock OOM; exceeds 40m test cap]), **`PS-SR`** (`fast` / `quality`, **`1.90×`** SM120 [`40.70 dB` PSNR] / **`2.02×`** SM89 / `0-OOM` on SM86 & SM75, plus **`1.27×`** at **`47.00 dB`** PSNR on `2× L40S`), **`SeedVR2`** (`3B` / `7B` / `7B-sharp`, verified **`2.63×`** SM120 / **`2.72×`** SM89 / **`1.09×` warm [`1.38×` cold]** SM86 / `96.74 s` `0-OOM` on SM75; 6 GB stress **`4.83–5.55 GiB` PASS 4/4 SM** [`T4 4.83` / `A10G 4.92` / `L40S 5.33` / `RTX PRO 6000 5.55`]), **`RelayVSR`** (`x2` / `x4`, 4/4 SM verified on `x4`: **`1.32×–1.57×` warm / `1.75×–8.12×` cold**, **`45.18–47.03 dB`** PSNR), **`FlashVSR` / `FlashVSR+`** (`tiny_long` / `full` + native `TCDecoder`, verified **`7.98×`** SM120 / **`4.66×`** SM89 / `0-OOM` on SM86 & SM75 where Stock OOMs), 4-SM native **`LatentResizer3D`** (Ref2VA two-stage default `2.0×`; Python SDK default; ComfyUI saved example workflows retain `1.5×` for backward compatibility), modular Multi-GPU (`ParallelConfig` / `world_size > 1`, up to **`1.6–1.8×`** on consumer GPUs without NVLink; verified **`1.85×`** MiniMax-H3 FL2VA, **`1.27×`** PS-SR, and **`1.15×`** Face Refine v2 on `2× L40S`), and **Face Refine v2** (multi-person 1:1 reference lock, far-field small-face refinement, multi-GPU, zero single-GPU regression).
- **Production Serving, Static Updates & Plan A Offline-First Licensing:** Zero-boilerplate `attach_session_hooks` (dual-transformer handoff), `1.8 ms` LoRA hot-swap, `0.27 s` mid-run cancel (`768p`), `MultiStageRunner` + `export_av_mp4`, and thread-safe `ServingPipeline` / `quantfunc serve` (`~0.19 s` cold init, `0.54–1.49 s` NVMe load; supports self-hosted & internal/authorized commercial serving under Studio/Team/Enterprise). Zero silent background downloads and zero telemetry — update explicitly via `quantfunc update` (static manifest SHA-256 + AWS code signing / Windows `MYNDEER LLC` Authenticode). Single-GPU official weights, legacy free 4-bit (`LTX-2.5`, `Krea-2`), and 4 strictly non-commercial families (`Ideogram 4.6 dev`, `Bria FIBO 2.0`, `Qwen-Image-2.1`, `FLUX.2 [dev]` & `[klein] 9B`) run **permanently free (`$0`), 100% offline, with zero hostname collection and zero API key**. **`QuantFunc Pro 4-bit`** and **Multi-GPU parallel inference** include an automatic **7-day keyless GPU trial** and **Plan A weighted GPU seats** (`1 seat = up to 2 GPUs`: **Personal `$12/mo` (`$120/yr`) 1 seat `<= 2` consumer GPUs incl. T4**, **Studio `$69/mo` (`$690/yr`) 6 seats `<= 4` GPUs + 4-SM pro cards + 30-day offline slot lock**, **Team `$219/mo` (`$2,190/yr`) 20 seats `<= 8` GPUs**, **Enterprise Custom**), supporting `QF_LICENSE_MODE=cloud_lease` and portal self-unbinding.

---

## Supported Model Families

### 1. All 13 Native Diffusion Generation Families

| # | Model Family | Key Variants & Tasks | `QuantFunc INT4` | Fast VAE & Fast CLIP (`0.0.28`) |
|---|---|---|:---:|---|
| 1 | **FLUX.2** | **`Klein 4B`** / **`Klein 9B`** *(4-SM verified up to **`23.46×`**)* / **`Dev` (32B)** — T2I + Multi-Ref Edit + `refs_speedup` | *Klein 9B & Dev: Free (`$0` Non-Commercial)* | `QuantFuncVAE` (`flux2-vae`) · `FastClipEncoder` (`Qwen3-4B/8B`, `Mistral-Small-3.1-24B`) |
| 2 | **FLUX.3 Image** | **`5.6B Base`** / **`Distilled`** — T2I + Multi-Ref Edit + `refs_speedup` | *Coming Soon* | `QuantFuncVAE` (`flux2-vae`) · `FastClipEncoder` (`Qwen3-VL-4B`) |
| 3 | **MiniMax-H3** *(33B AV)* | **`Ref2VA`** / **`FL2VA`** (4-step & 6-step Flex, progressive AV, Multi-GPU) | **✅ Published** | `QuantFuncMiniMaxH3VideoVAE` · `FastClipEncoder` (`Qwen3-VL-32B`) |
| 4 | **MiniMax-H3-Image** | T2I / Multi-Ref Image Edit (`refs_speedup`) | *Coming Soon* | `QuantFuncMiniMaxH3VideoVAE` · `FastClipEncoder` (`Qwen3-VL-4B`) |
| 5 | **MOSS-Image** | **`T2I`** / **`Edit`** (4-step & 20-step, `refs_speedup`) | *Coming Soon* | `QuantFuncVAE` (`flux2-vae`) · `FastClipEncoder` (`Qwen3.5-9B`, not yet in Phase 1 native Fast CLIP) |
| 6 | **LTX-2.5** *(22B AV)* | 22B AV DiT + 96-layer Connectors, Multi-GPU | **✅ Published (`$0` Legacy Free)** | `QuantFuncVAE` + `QuantFuncAudioVAE` (**Full 3-VAE**: Video NA/Conv + 48 kHz Audio & HiFi-GAN BWE) · `FastClipEncoder` (`Gemma-3-12B`) |
| 7 | **Qwen-Image / Qwen-Image-Edit 2511 (60L)** | `2512` T2I / `Edit 2509` & **`2511`** / Layered (`refs_speedup`) | *Coming Soon* | `QuantFuncVAE` (`load_vae`) · `FastClipEncoder` (`Qwen2.5-VL-7B`) |
| 8 | **Qwen-Image-2.1** | T2I / Edit / Transparent RGBA (`refs_speedup`) | **✅ Published (`$0` Non-Commercial)** | `QuantFuncVAE` (`load_vae` · RGBA) · `FastClipEncoder` (`Qwen3-VL-8B`) |
| 9 | **Krea-2** | **`Turbo`** / **`Base`** (Single-stage & 8+3 Two-Stage) | **✅ Published (`$0` Legacy Free)** | `QuantFuncVAE` (`load_vae`) · `FastClipEncoder` (`Qwen3-VL-4B`) |
| 10 | **Wan 2.2** *(14B Dual-Expert)* | **`A14B` Dual High+Low Experts** (T2V/I2V, Multi-GPU) & **`TI2V-5B`** *(Wan 2.2 only)* | *Coming Soon* | `QuantFuncVAE` (Wan 2.1 & 2.2) · `FastClipEncoder` (`UMT5-XXL`) |
| 11 | **Z-Image** | **`Turbo`** / **`Base`** / **`Omni`** Multi-Ref Edit (`refs_speedup`) | *Coming Soon* | `QuantFuncVAE` (`load_vae`) · `FastClipEncoder` (`Qwen3-4B`) |
| 12 | **Ideogram 4.6 dev** | 12-step CFG-free T2I + Multi-Ref Edit *(4.6 dev only, `refs_speedup`)* | *Free (`$0` Non-Commercial)* | `QuantFuncVAE` (`load_vae`) · `FastClipEncoder` (`Qwen3-VL-8B`) |
| 13 | **FIBO 2.0** | **`dev`** & **`edit-turbo`** (4-step, `refs_speedup`) | *Free (`$0` Non-Commercial)* | `QuantFuncVAE` (`load_vae`) · `FastClipEncoder` (`Qwen3-VL-4B`) |

### 2. All 5 Native Video Super-Resolution & 4K Upscaling Pipelines (New in SDK 0.1.9 / Engine 0.0.28)

All 5 architectures support SM75 / SM86 / SM89 / SM120, modular Multi-GPU (`ParallelConfig`), and lossless RGBA / audio pass-through *(4-SM real-silicon verified: **`1.90×`** SM120 / **`2.02×`** SM89 / `0-OOM` SM86 & SM75 for `PS-SR` [`40.70 dB` SM120; **`1.27×`** at `47.00 dB` on `2× L40S`], **`1.32×–1.57×` warm / `1.75×–8.12×` cold** 4/4 SM for `RelayVSR x4` [`45.18–47.03 dB`], **`2.63×`** SM120 / **`2.72×`** SM89 / **`1.09×` warm** SM86 / `96.74 s` `0-OOM` SM75 for `SeedVR2 3B` [6 GB stress **`4.83–5.55 GiB` PASS 4/4 SM**: `T4 4.83` / `A10G 4.92` / `L40S 5.33` / `RTX PRO 6000 5.55`], **`7.98×`** SM120 / **`4.66×`** SM89 / `0-OOM` SM86 & SM75 for `FlashVSR`, and SM120/SM89/SM86 verified for `Open-H3 4K` [**`1.74×`** SM120 / **`1.57×` warm (`1.44×` cold)** SM89 (`115.97 s → 73.93 s`, `PSNR 25.78 dB`, `SSIM 0.8962`, `LPIPS 0.054` on 48 GB 2-tile VAE decode; 6 GB stress `4.78 GiB` delta / `5.75 GiB` total `0-OOM`) / `226.39 s` `0-OOM` SM86; SM75 `UNVERIFIED:` (Stock OOM; exceeds 40m test cap)])*:

| Super-Resolution / 4K Model | Variants & Modes | SDK Pipeline & Model Classes |
|---|---|---|
| **NVIDIA `Open-H3-Regenerate`** | **`2K`** / **`2K-IC`** / **Native `4K`** + 4-SM **`LatentResizer3D`** (`Ref2VA 2.0×`; Python SDK default; ComfyUI saved example workflows retain `1.5×` for backward compatibility) | `QuantFuncOpenH3RegeneratePipeline` · `MiniMaxH3NeuralLatentUpscaler` |
| **`PS-SR`** | **`fast`** (1-step) / **`quality`** (4-step Base+Draft) | `QuantFuncPSSRPipeline` · `QuantFuncPSSRTransformer3DModel` |
| **`SeedVR2`** | **`3B`** / **`7B`** / **`7B-sharp`** | `QuantFuncSeedVR2Pipeline` · `QuantFuncSeedVR2Transformer` |
| **`RelayVSR`** | **`x2`** / **`x4`** sparse-keyframe VSR | `QuantFuncRelayVSRPipeline` · `QuantFuncRelayVSRTransformer` |
| **`FlashVSR` / `FlashVSR+`** | **`tiny_long`** / **`full`** + native **`TCDecoder`** | `QuantFuncFlashVSRPipeline` · `QuantFuncFlashVSRTransformer` |

> **Universal Core Modules (`Engine 0.0.28` / `SDK 0.1.9`):** **`FastClipEncoder` / `load_fast_clip`** (corresponding to ComfyUI's `QuantFuncFastCLIP`: **7 native text-encoder architectures** across `Qwen3-4B/8B`, `Qwen3-VL-4B/8B/32B`, `Qwen2.5-VL-7B`, `Mistral-Small-3.1-24B`, `Llama-3-8B`, `Gemma-3-12B`, `Gemma-4-12B/31B`, `UMT5-XXL`; `Qwen3.5-9B` not yet in Phase 1 native Fast CLIP — verified **`1.87×–29.41×`** faster across SM75 / SM86 / SM89 / SM120, plus `881.2 ms` `0-OOM` Gemma3-12B on T4 vs Stock OOM), **13/13 `QuantFuncFastVAE`** (LTX-2.5 full 3-VAE **`1.26×–1.43×`** verified on SM86 A10 `<= 5,632 MiB`; SM75/SM89/SM120 3-VAE pending final benchmark), **Face Refine v2** (`FaceRefineConfig` — multi-person 1:1 reference-image lock, far-field small-face refinement, `1.15×` / `99.0 dB` on `2× L40S`, zero single-GPU regression), **`ParallelConfig`** multi-GPU execution (up to **`1.6–1.8×`** on consumer GPUs; **`1.85×`** MiniMax-H3 FL2VA & **`1.27×`** PS-SR on `2× L40S`), and 4-SM native **`LatentResizer3D`** (`Ref2VA 2.0×`; Python SDK default; ComfyUI saved example workflows retain `1.5×` for backward compatibility). All **10** reference-conditioning families support one-switch `refs_speedup`. Full **13-family × 4-SM** measured end-to-end baselines follow below.

---

## Benchmarks vs Diffusers & ComfyUI

### 1. All 13 Model Families × 4-SM End-to-End (DiT + Fast VAE) vs Stock ComfyUI

> **Takeaway — Up to `23.46×` Faster End-to-End Across All 4 GPU Generations (SM75 / SM86 / SM89 / SM120):**
> Paired with **`QuantFuncFastVAE`**, the **4 published `QuantFunc INT4` models** (`MiniMax-H3`, plus forever-free legacy `LTX-2.5` / `Krea-2` / `Qwen-Image-2.1`) deliver **`1.26×–5.20×`** faster end-to-end latency than Stock ComfyUI `INT8` across all 4 GPUs while cutting peak VRAM by up to **`13.5 GiB`**. On official checkpoints across the **newly supported models** (where strict non-commercial upstream models remain `$0` forever free for single-GPU 4-bit; Official BYO for Ideogram 4.6 dev), QuantFunc delivers **`1.10×–23.46×`** on SM120/SM89/SM86 (`FLUX.2 Klein 9B` **`23.46×`** on SM120, **`3.32×`** on SM89) and up to **`11.30×`** (`FIBO 2.0`) / **`7.94×`** (`Qwen-Image / Qwen-Image-Edit 2511 (60L)`) / **`2.58×`** (`FLUX.2 Klein 4B`) / **`2.04×`** (`FLUX.2 Klein 9B`) on SM75 Tesla T4.

Warm end-to-end latency (**DiT + VAE decode/encode**, Engine `0.0.28` + `QuantFuncFastVAE` vs Stock ComfyUI) & peak VRAM across **SM120 (RTX PRO 6000 96 GB)**, **SM89 (L40S 48 GB)**, **SM86 (A10G 24 GB)**, and **SM75 (Tesla T4 16 GB)**:

<table width="100%">
  <thead>
    <tr>
      <th align="left" width="175">Model Family</th>
      <th align="center" width="110"><code>QuantFunc INT4</code></th>
      <th align="right" width="180">SM120 · RTX PRO 6000</th>
      <th align="right" width="180">SM89 · L40S</th>
      <th align="right" width="180">SM86 · A10G</th>
      <th align="right" width="175">SM75 · Tesla T4</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td colspan="6" align="left"><strong>Published <code>QuantFunc INT4</code> Models (4 Families · <code>QuantFunc INT4</code> + Fast VAE vs Stock ComfyUI <code>INT8</code>)</strong></td>
    </tr>
    <tr>
      <td align="left"><b>MiniMax-H3 FL2VA</b><br><i>(640²×73f · 4-step · FastVAE)</i></td>
      <td align="center"><b>✅ Published</b></td>
      <td align="right">$\color{#D92D20}{\mathbf{3.32\textsf{ s} \cdot 1.48\times}}$<br><i>(vs 4.92 s · 21.8 vs 25.2 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{5.75\textsf{ s} \cdot 1.56\times}}$<br><i>(vs 8.97 s · 21.1 vs 24.9 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{16.52\textsf{ s} \cdot 1.81\times}}$<br><i>(vs 29.91 s · 14.8 vs 21.6 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{55.09\textsf{ s} \cdot 5.20\times}}$<br><i>(vs 286.30 s · 14.1 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>LTX-2.5 (22B AV)</b>*<br><i>(768×512×49f · 4-step · Stock VAE)</i></td>
      <td align="center"><b>✅ Published</b></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.83\textsf{ s} \cdot 1.43\times}}$<br><i>(16.6 vs 30.1 G · <b>−13.5 G</b>)</i></td>
      <td align="right"><b>1.44 s · 1.78×</b>*<br><i>(vs 2.56 s · INT8)</i></td>
      <td align="right"><b>4.71 s</b>*<br><i>(3.49–3.61 G low-VRAM)</i></td>
      <td align="right"><b>13.30 s</b>*<br><i>(3.49–3.61 G low-VRAM)</i></td>
    </tr>
    <tr>
      <td align="left"><b>Qwen-Image-2.1</b><br><i>(1024² · 6-step · FastVAE)</i></td>
      <td align="center"><b>✅ Published</b></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.69\textsf{ s} \cdot 1.26\times}}$<br><i>(vs 0.88 s · 10.0 vs 10.7 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.10\textsf{ s} \cdot 1.29\times}}$<br><i>(vs 1.42 s · 9.6 vs 10.8 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{3.37\textsf{ s} \cdot 1.32\times}}$<br><i>(vs 4.44 s · 9.2 vs 10.0 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{13.11\textsf{ s} \cdot 2.50\times}}$<br><i>(vs 32.74 s · 10.1 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>Krea-2 Turbo</b><br><i>(1024² · 8-step · FastVAE)</i></td>
      <td align="center"><b>✅ Published</b></td>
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
      <td align="center"><i>Coming Soon</i></td>
      <td align="right"><b>0.48 s · 1.49×</b><br><i>(vs 0.71 s · 22.6 G)</i></td>
      <td align="right"><b>0.72 s · 1.36×</b><br><i>(vs 0.98 s · 22.4 G)</i></td>
      <td align="right">4.89 s · 0.80×<br><i>(vs 3.93 s · 20.7 vs 21.7 G)</i></td>
      <td align="right">19.47 s · 0.99×<br><i>(vs 19.33 s · 14.5 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>MOSS-Image</b><br><i>(1024² · 20-step · FastVAE)</i></td>
      <td align="center"><i>Coming Soon</i></td>
      <td align="right"><b>3.40 s · 1.10×</b><br><i>(vs 3.75 s · 8.5 G)</i></td>
      <td align="right"><b>4.97 s · 1.18×</b><br><i>(vs 5.86 s · 8.3 G)</i></td>
      <td align="right"><b>16.94 s · 1.19×</b><br><i>(vs 20.11 s · 7.9 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{48.89\textsf{ s} \cdot 1.76\times}}$<br><i>(vs 86.17 s · 8.8 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>FLUX.2 (Klein 4B)</b><br><i>(4-step · refs_on · FastVAE)</i></td>
      <td align="center"><i>Coming Soon</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.49\textsf{ s} \cdot 1.96\times}}$<br><i>(vs 0.96 s · 9.8 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.76\textsf{ s} \cdot 1.94\times}}$<br><i>(vs 1.47 s · 9.6 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{2.43\textsf{ s} \cdot 1.88\times}}$<br><i>(vs 4.56 s · 9.3 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{6.58\textsf{ s} \cdot 2.58\times}}$<br><i>(vs 16.97 s · 9.5 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>FLUX.2 (Klein 9B)</b><br><i>(4-step · refs_on · FastVAE)</i></td>
      <td align="center"><i>Free (<code>$0</code>)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.50\textsf{ s} \cdot 23.46\times}}$<br><i>(vs 11.71 s Stock fallback path · 16.51 GiB peak / 10.04 GiB delta vs 10.83 GiB peak)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.77\textsf{ s} \cdot 3.32\times}}$<br><i>(vs 2.56 s · 16.24 GiB peak / 10.02 GiB delta vs 10.57 GiB peak)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{2.59\textsf{ s} \cdot 1.99\times}}$<br><i>(vs 5.16 s · 15.92 GiB peak / 10.04 GiB delta vs 10.20 GiB peak)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{7.00\textsf{ s} \cdot 2.04\times}}$<br><i>(vs 14.28 s · 14.55 GiB peak / 8.79 GiB delta vs 10.59 GiB peak)</i></td>
    </tr>
    <tr>
      <td align="left"><b>FLUX.3 (Image 5.6B)</b><br><i>(4-step · refs_on · FastVAE)</i></td>
      <td align="center"><i>Coming Soon</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.56\textsf{ s} \cdot 1.51\times}}$<br><i>(vs 0.85 s · 10.4 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.86\textsf{ s} \cdot 1.54\times}}$<br><i>(vs 1.32 s · 10.1 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{2.80\textsf{ s} \cdot 1.55\times}}$<br><i>(vs 4.33 s · 9.9 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{7.88\textsf{ s} \cdot 2.27\times}}$<br><i>(vs 17.86 s · 10.6 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>Qwen-Image / Qwen-Image-Edit 2511 (60L)</b>‡<br><i>(20-step · refs_on · FastVAE)</i></td>
      <td align="center"><i>Coming Soon</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{6.78\textsf{ s} \cdot 2.33\times}}$<br><i>(vs 15.76 s · 22.5 vs 23.4 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{11.37\textsf{ s} \cdot 2.34\times}}$<br><i>(vs 26.64 s · 22.3 vs 23.2 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{34.65\textsf{ s} \cdot 2.27\times}}$<br><i>(vs 78.67 s · 21.3 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{96.78\textsf{ s} \cdot 7.94\times}}$<br><i>(vs 768.59 s · 15.0 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>Wan 2.2 (A14B Dual)</b><br><i>(20-step · dual-xfm · FastVAE)</i></td>
      <td align="center"><i>Coming Soon</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{15.24\textsf{ s} \cdot 1.58\times}}$<br><i>(vs 24.03 s · 23.0 vs 26.3 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{27.22\textsf{ s} \cdot 1.58\times}}$<br><i>(vs 43.06 s · 22.8 vs 26.4 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{84.28\textsf{ s} \cdot 1.41\times}}$<br><i>(vs 118.91 s · 21.2 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{230.42\textsf{ s} \cdot 1.77\times}}$<br><i>(vs 407.30 s · 14.5 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>Z-Image (Turbo/Omni)</b><br><i>(8-step · refs_on · FastVAE)</i></td>
      <td align="center"><i>Coming Soon</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.98\textsf{ s} \cdot 1.85\times}}$<br><i>(vs 1.81 s · 10.1 vs 10.7 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.54\textsf{ s} \cdot 1.83\times}}$<br><i>(vs 2.83 s · 9.9 vs 10.4 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{5.10\textsf{ s} \cdot 1.74\times}}$<br><i>(vs 8.85 s · 9.7 vs 10.2 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{15.63\textsf{ s} \cdot 2.24\times}}$<br><i>(vs 34.95 s · 10.3 vs 10.7 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>FIBO 2.0 (edit-turbo)</b><br><i>(4-step · refs_on · FastVAE)</i></td>
      <td align="center"><i>Free (<code>$0</code> Non-Commercial)</i></td>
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
*†Ideogram 4.6 dev is governed by the Ideogram 4.6 Non-Commercial License (`$0` non-commercial / Official BYO only, excluded from paid commercial `INT4` tiers); users bring their own official weights under upstream terms, and full 4-SM measurements will be added in a follow-up update.*  
*‡Benchmark measured on official `Qwen-Image-Edit 2511` (`qwen_image_edit_2511_int8_convrot.safetensors`) with `refs_speedup` enabled; natively compatible with both Qwen-Image (60L) and Qwen-Image-Edit architectures.*  
*On SM75 (T4 16 GB), Stock ComfyUI falls back to heavy CPU offload / FP32 on large models (`MiniMax-H3` `286.30 s`, `Qwen-Image / Qwen-Image-Edit 2511 (60L)` `768.59 s`, `FIBO 2.0` `165.86 s`), whereas QuantFunc executes native SM75 FP16 + INT4/INT8 Tensor Cores directly (`5.20×` / `7.94×` / `11.30×`).*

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

- **Universal `FastClipEncoder` (4-SM All Verified · `1.87×–29.41×` vs Stock ComfyUI, Same-Weight SHA-256):**
  - **`Qwen3-8B (INT8)`** *(FLUX.2 Klein / Qwen-Image-2.1 / Z-Image)*: SM75 **`9.11×`** (`207.5 ms` vs `1889.9 ms`), SM86 **`10.58×`** (`76.1 ms` vs `804.9 ms`), SM89 **`8.91×`** (`37.4 ms` vs `333.5 ms`), SM120 **`7.09×`** (`24.5 ms` vs `173.8 ms`); **`A8W4`** 4-SM **`8.70×–10.46×`** (`8.70×` SM75 / `10.13×` SM86 / `10.46×` SM89 / `8.88×` SM120; 6 GB delta peak `1.23–1.33 GiB`, `0-OOM`).
  - **`Qwen3-VL-32B (INT8)`** *(MiniMax-H3 / Image)*: SM75 **`1.87×`** (`1958.8 ms` vs `3657.3 ms`), SM86 **`5.82×`** (`200.9 ms` vs `1169.0 ms`), SM89 **`13.02×`** (`46.6 ms` vs `606.6 ms`), SM120 **`9.75×`** (`26.9 ms` vs `262.2 ms`); Blackwell SM120 **`NVFP4`** **`14.57×`** (`18.2 ms` vs `265.6 ms`, 6 GB delta peak `1.21–1.23 GiB`, `0-OOM`).
  - **`Gemma3-12B (INT8)`** *(LTX-2.5)*: SM120 **`3.76×`** (`150.9 ms` vs `567.2 ms`), SM89 **`3.72×`** (`268.7 ms` vs `1000.3 ms`), SM86 **`5.09×`** (`468.1 ms` vs `2383.6 ms`), **SM75 T4 runs in `881.2 ms` (`0-OOM`; 6 GB delta peak `1.11 GiB`) while Stock ComfyUI OOMs**.
  - **`Mistral3-24B (INT8)`** *(FLUX.2 Dev)*: SM75 **`2.80×`** (`812.0 ms` vs `2269.6 ms`), SM86 **`15.92×`** (`48.7 ms` vs `775.5 ms`), SM89 **`11.22×`** (`33.4 ms` vs `374.4 ms`), SM120 **`9.93×`** (`19.9 ms` vs `198.0 ms`; 6 GB delta peak `1.39 GiB`, `0-OOM`).
  - **`UMT5-XXL (INT8)`** *(Wan 2.2)*: SM75 **`29.26×`** (`41.9 ms` vs `1226.3 ms`), SM86 **`29.41×`** (`18.0 ms` vs `528.8 ms`), SM89 **`16.78×`** (`12.8 ms` vs `214.6 ms`), SM120 **`13.07×`** (`8.8 ms` vs `114.7 ms`; 6 GB delta peak `1.15–1.16 GiB`, `0-OOM`).
- **`QuantFunc Pro 4-bit` DiT Block Speedup vs `INT8 ConvRot` (4-SM Verified):** SM75 **`1.53×–2.12×`**, SM86 **`1.41×–1.93×`**, SM89 **`1.47×–1.80×`**, SM120 `NVFP4` **`1.49×–1.84×`** *(full end-to-end 4-bit updates for `MOSS-Image` & `MiniMax-H3`: Pending final benchmark)*.
- **VSR / 4K, LTX-2.5 3-VAE & Multi-GPU (`ParallelConfig`):**
  - **5 VSR / 4K Pipelines (Same-Weight 4-SM Real Silicon):** **`PS-SR`** (`21f × 1440×1440`): SM120 **`1.90×`** (`6.85 s` vs `13.01 s`, **`40.70 dB` PSNR / `0.9840` SSIM**), SM89 **`2.02×`** (`11.73 s` vs `23.67 s`, `39.78 dB`), SM86 (`30.36 s`) & SM75 (`73.79 s`) `0-OOM` (Stock OOM), 4/4 SM 6 GB stress `3.24–3.95 GiB` PASS, `2× L40S` multi-GPU **`1.27×`** (`47.00 dB` PSNR); **`RelayVSR x4`** (`21f × 2048×2048`, 4/4 SM verified): SM120 **`1.57×` warm / `2.67×` cold** (`0.58 s` vs `0.91 s`, **`45.18 dB` PSNR / `0.9911` SSIM**), SM89 **`1.36×` warm / `8.12×` cold** (`0.90 s` vs `1.22 s`), SM86 **`1.32×` warm / `2.33×` cold** (`2.74 s` vs `3.61 s`), SM75 **`1.57×` warm / `1.75×` cold** (`7.68 s` vs `12.04 s`, **`47.03 dB` PSNR / `0.9928` SSIM**), 4/4 SM 6 GB stress `5.35–5.55 GiB` PASS; **`SeedVR2 3B`** (`17f × 1088×1088`): SM120 **`2.63×`** (`4.58 s` vs `12.06 s`, `32.13 dB` PSNR), SM89 **`2.72×`** (`7.09 s` vs `19.29 s`, `32.07 dB` PSNR), SM86 **`1.09×` warm / `1.38×` cold** (`29.93 s` vs `32.71 s`), SM75 `96.74 s` `0-OOM` (Stock OOM), 6 GB stress **`4.83–5.55 GiB` PASS 4/4 SM** (`T4 4.83` / `A10G 4.92` / `L40S 5.33` / `RTX PRO 6000 5.55`); **`FlashVSR`** (`21f × 2048×2048`): SM120 **`7.98×`** (`10.03 s` vs `80.06 s`), SM89 **`4.66×`** (`13.73 s` vs `63.96 s`), SM86 (`31.60 s`) & SM75 (`55.17 s`) `0-OOM` (Stock OOM), SM86/SM89/SM120 6 GB stress `4.47–5.08 GiB` PASS; **`Open-H3-Regenerate Native 4K`** (`56f × 1440×2560`, verified SM120/SM89/SM86): SM120 **`1.74×`** (`36.81 s` vs `63.99 s`, `27.97 dB` PSNR / `0.9402` SSIM, 6 GB stress `5.43 GiB` PASS), SM89 **`1.57×` warm / `1.44×` cold** (`115.97 s → 73.93 s`, `PSNR 25.78 dB` / `SSIM 0.8962` / `LPIPS 0.054` on 48 GB 2-tile VAE decode, 6 GB stress `4.78 GiB` delta / `5.75 GiB` total `0-OOM`), SM86 `226.39 s` `0-OOM` (6 GB `5.32 GiB`, Stock OOM), SM75 `UNVERIFIED:` (Stock OOM; exceeds 40m test cap).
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

# Auto-detects all 13 model families (MiniMax-H3 / MiniMax-H3-Image / MOSS-Image / LTX-2.5 / Krea-2 /
# Qwen-Image-2.1 / Qwen-Image 60L / Wan 2.2 / FLUX.2 / FLUX.3 / Ideogram 4.6 dev / Z-Image / FIBO 2.0)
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
    "/path/to/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors",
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

## Installation

```bash
pip install "quantfunc[all] @ git+https://github.com/QuantFunc/Quantfunc-Python-SDK.git"
# Targeted optional extras: [diffusers], [transformers], [hf], [modelscope], [video], [serve], [vae-fast]
quantfunc update [--mirror auto|global|cn]  # explicitly install cryptographically verified Engine 0.0.28 from https://releases.quantfunc.com/engine
quantfunc doctor --print-gpu-id           # inspect environment & machine hardware identifier
quantfunc license activate [--trial]      # activate 7-day trial or bind subscription (QuantFunc Pro 4-bit & Multi-GPU)
# Stateless/ephemeral containers (AutoDL / RunPod / Modal):
# QF_LICENSE_MODE=cloud_lease QUANTFUNC_API_KEY=... quantfunc render ...
```

**Manual Engine Installer, R2 Signed Manifests & Cache Path (Zero Auto-Pull):** `import quantfunc`, `load_lib()`, and `from_pretrained()` never download binaries in the background (`auto_install=False` by default). Explicitly run `quantfunc update` (or `quantfunc install-engine` / `quantfunc update-engine`; add `--upgrade-pkg` to upgrade the SDK first, or `--check` / `--dry-run`) to fetch cryptographically signed manifest envelopes and Engine `0.0.28` binaries from Cloudflare R2 (`https://releases.quantfunc.com/engine`, zero GitHub REST API calls, hardened HTTP Range resume (206 Partial Content), `--mirror auto|global|cn` honoring `QF_ENGINE_MIRROR`), verified by signature, dual-floor anti-downgrade, SHA-256, and native Windows `WinVerifyTrust` (checking publisher `MYNDEER LLC` with zero external shell subprocesses) before installing exclusively into a user-writable cache (never `site-packages`):
- **Linux:** `~/.cache/quantfunc/engine/` (or `$XDG_CACHE_HOME/quantfunc/engine/`)
- **Windows:** `%LOCALAPPDATA%\quantfunc\engine\`
- **Mirrors, Rollback & Air-Gapped:** Use `--source auto|r2|cn` (retired `github`/`modelscope` engine sources fail closed; `[modelscope]` extra remains available for optional model weights), `--version X.Y.Z` (signed R2 rollback), `--base-url <https://...>` (add `--allow-private-mirror` / `QF_ALLOW_PRIVATE_MIRROR=1` for intranet HTTPS mirrors), `QF_ENGINE_OFFLINE_MANIFEST=1` (strict zero-egress offline mode), `QF_ENGINE_DIR=<dir>`, or `QF_NATIVE_SO_PATH=<path>`. (`QF_AUTO_UPDATE=0` is kept as a deprecated compatibility no-op.)
- **Install / Runtime Deps / Update Guides & AI Agent Skills:** Full human guide [`docs/RUNTIME_DEPS_INSTALL.md`](docs/RUNTIME_DEPS_INSTALL.md) · Install Skill [`skills/quantfunc_install/SKILL.md`](skills/quantfunc_install/SKILL.md) · Update Skill [`skills/quantfunc_update/SKILL.md`](skills/quantfunc_update/SKILL.md)

**Requirements:** CUDA 12/13, `torch>=2.4`, NVIDIA SM75 / SM86 / SM89 / SM120 with **6 GB+ VRAM** (Linux or Windows).

---

## Recipes & Serving

- **One-Switch Reference Speedup (`refs_speedup`, `Engine >= 0.0.26` / `0.0.27`):** Pass `refs_speedup=True` (or CLI `--refs-speedup`, or advanced `ConditionSelectConfig`) across all **10** reference-conditioning models (**MiniMax-H3** with automatic adaptive single-stage and two-stage `--split-step` scheduling, **MiniMax-H3-Image**, **Qwen-Image-2.1**, **MOSS-Image**, **Qwen-Image 60L**, **FLUX.2**, **FLUX.3**, **Ideogram 4.6 dev**, **Z-Image Omni**, and **FIBO 2.0**), plus per-request `ServingPipeline` / `POST /v1/generate` overrides.
- **Hot-swap LoRAs (`1.8 ms`) & Preflight:** `transformer.preflight_lora("style.safetensors")` validates family and `ref2v_` trunk compatibility before running; `transformer.set_loras([("style.safetensors", 0.7)])` · `transformer.unload_loras()` (auto-converts Kohya / PEFT / BFL, supports scoped LoRAs and `rank > 512`) work smoothly on 6 GB+ GPUs with zero quality loss (verified zero-OOM at `5.5 GiB` free VRAM & `11/11` workflows on RTX 5060 Ti 8 GB).
- **MOSS-Image & MiniMax-H3-Image (`Engine >= 0.0.25`):** Use `load_moss_image_pipeline(..., vae_path=...)` and `load_minimax_h3_image_pipeline(..., vae_path=...)` for text-to-image and multi-reference image editing with accelerated VAE decoding.
- **MiniMax-H3 HD Two-Stage AV & Fast VAE (`QuantFuncMiniMaxH3VideoVAE` + `export_av_mp4`):** Pass `vae_path="/path/to/minimax_h3_video_vae_int8_convrot.safetensors"` to `load_minimax_h3_pipeline(...)` (or load via `QuantFuncMiniMaxH3VideoVAE.from_pretrained(...)`) for 100% offline accelerated MiniMax-H3 video (**`1.31×–6.24×`** faster lightweight / **`1.07×–1.33×`** faster & **`1.95×–2.15×`** less VRAM standard) and image (**`14.4%–19.0%`** less VRAM) decoding with full VRAM release on unload; pairs cleanly with `MiniMaxH3NeuralLatentUpscaler`, 6–10 step schedules (`build_h3_flex_sigmas`), `resolve_video_resolution`, and native `H.264 + AAC` MP4 export via `export_av_mp4`.
- **Fast Cancellation (`CancelledError`) & Load Progress (`set_load_progress_callback`):** Register a stop predicate via `quantfunc.native.set_cancel_callback(lib, fn)` to abort active generation cleanly (**`~0.27 s`** at `768p`), raising `quantfunc.CancelledError`, or monitor model loading via `quantfunc.set_load_progress_callback(lib, fn)`, both staying backward compatible with older engines.
- **Face Refine v2 & InsightFace Weights Notice (`quantfunc.enhance`):** Use `FaceDetectConfig` / `RegionRefineConfig` / `FaceRefineConfig` (`detect_face_tracks` / `refine_regions`) with user-supplied local `.onnx` files (`2.5g_bnkps.onnx` SCRFD-2.5G detector & `w600k_mbf.onnx` ArcFace identity encoder, zero automatic downloads). Note: while InsightFace source code is MIT-licensed, InsightFace's pretrained ONNX weights are **Non-Commercial Research Only** (see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)).
- **LTX-2.5, Krea-2 & Qwen-Image-2.1 Tips:** Improved LTX-2.5 audio fidelity under default `auto` mode (`−65.6%` SM89 / `−30.1%` SM120 / `−28.7%` SM75 speech error), deterministic scheduler support, `off`/`balanced`/`quality`/`fast` speed-quality presets, Krea-2 8+3 two-stage (`denoise=0.3`), and Qwen-Image-2.1 step guidance (**6 steps** with 4-step Lightning LoRA for `t2i`/`edit`; **25 steps without LoRA** for clean `transparent` RGBA alpha).
- **HTTP Serving, Commercial Terms & Agent Skill:** `quantfunc serve` / `quantfunc render` / `quantfunc auth clear-key`, shared `quantfunc.pipelines.http_server` (`GET /health`, `GET /v1/status`, `POST /v1/generate`, automatic stdlib fallback; [`examples/12_http_fastapi_server.py`](examples/12_http_fastapi_server.py)), and Agent developer guide at [`skills/quantfunc/SKILL.md`](skills/quantfunc/SKILL.md). `quantfunc serve` is intended for self-hosted and internal or authorized commercial deployments (Studio / Team / Enterprise, subject to upstream model licenses); sharing a single account key to resell access to third parties or circumvent weighted GPU seat limits is strictly prohibited.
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
        <td align="left">Frozen <strong>94-symbol</strong> C-API (<strong>ABI 17</strong>, <code>Engine &gt;= 0.0.28</code>: 25 core + <code>qf_vae_*</code>/<code>qf_enhance_*</code> + AudioVAE / Upscaler / VSR / Multi-GPU / Fast CLIP <code>qf_clip_*</code> bindings), static manifest installer, Windows <code>WinVerifyTrust</code>, RAII handles</td>
      </tr>
      <tr>
        <td align="left"><b>L1</b></td>
        <td align="left"><code>quantfunc.core</code></td>
        <td align="left"><code>ParallelConfig</code>, <code>validate_refine_options</code>, <code>SolConfig</code>, <code>EngineConfig</code>, <code>RuntimeOverrides</code>, <code>clear_api_key</code>, LoRA &amp; checkpoint converters, <code>@register_model</code></td>
      </tr>
      <tr>
        <td align="left"><b>L2</b></td>
        <td align="left"><code>quantfunc.models</code></td>
        <td align="left"><code>QuantFuncBaseTransformer</code> + all 13 generative families &amp; VSR/PSSR upscalers (<code>PSSR</code>, <code>SeedVR2</code>, <code>RelayVSR</code>, <code>FlashVSR</code>, <code>FLUX.2 Klein 9B</code> preset sync) + universal <code>FastClipEncoder</code> / <code>load_fast_clip</code> (7 native text-encoder architectures: Qwen3 / Qwen3-VL, Qwen2.5-VL, Mistral, Llama, Gemma-3, Gemma-4, UMT5; <code>MOSS-Image</code> <code>Qwen3.5-9B</code> not yet in Phase 1 native Fast CLIP) + universal <code>QuantFuncVAE</code> / <code>QuantFuncAudioVAE</code> (incl. LTX-2.5 3-VAE) &amp; <code>QuantFuncMiniMaxH3VideoVAE</code></td>
      </tr>
      <tr>
        <td align="left"><b>L3</b></td>
        <td align="left"><code>quantfunc.accelerate</code>, <code>quantfunc.sampling</code>, <code>quantfunc.enhance</code>, <code>quantfunc.tools</code></td>
        <td align="left">Instance hooks, <code>request_scope</code>, <code>FlowMatchResMultistepScheduler</code>, <code>FlowMatchLCMScheduler</code>, <code>apply_image_cas</code>, <code>MultiStageRunner</code>, native Face Refine v2 (<code>FaceRefineConfig</code>, <code>CallbackRefineBackend</code> with RePaint mask) &amp; progressive AV handoff</td>
      </tr>
      <tr>
        <td align="left"><b>L4</b></td>
        <td align="left"><code>quantfunc.pipelines</code>, <code>quantfunc.cli</code></td>
        <td align="left">All generative loaders + <code>QuantFuncPSSRPipeline</code> / <code>QuantFuncOpenH3RegeneratePipeline</code> / <code>QuantFuncSeedVR2Pipeline</code> / <code>QuantFuncRelayVSRPipeline</code> / <code>QuantFuncFlashVSRPipeline</code>, unified 3D <code>MiniMaxH3NeuralLatentUpscaler</code> (<code>Ref2VA 2.0x</code>; Python SDK default; ComfyUI saved example workflows retain <code>1.5×</code> for backward compatibility), multi-GPU pass-through, <code>export_av_mp4</code>, <code>ServingPipeline</code>, <code>quantfunc</code> CLI</td>
      </tr>
    </tbody>
  </table>

  **CLI:** `quantfunc doctor [--print-gpu-id]` · `update [--mirror auto|global|cn]` · `install-engine` · `update-engine` · `clip-convert` · `license status|activate|refresh` · `convert-lora` · `convert-checkpoint` · `estimate-vram` · `render` · `serve` · `auth set-key / status / clear-key`

  **Examples ([`examples/`](examples/)):** [`pssr_video_upscale.py`](examples/pssr_video_upscale.py) · [`openh3_regenerate_4k.py`](examples/openh3_regenerate_4k.py) · [`krea2_t2i.py`](examples/krea2_t2i.py) · [`krea2_t2i_two_stage.py`](examples/krea2_t2i_two_stage.py) · [`qwen_image21_t2i.py`](examples/qwen_image21_t2i.py) · [`qwen_image21_transparent.py`](examples/qwen_image21_transparent.py) · [`qwen_image21_edit.py`](examples/qwen_image21_edit.py) · [`ltx25_t2v_two_stage.py`](examples/ltx25_t2v_two_stage.py) · [`minimax_h3_fl2va.py`](examples/minimax_h3_fl2va.py) · [`minimax_h3_fl2va_two_stage.py`](examples/minimax_h3_fl2va_two_stage.py) · [`minimax_h3_ref2va.py`](examples/minimax_h3_ref2va.py) · [`minimax_h3_ref2va_two_stage.py`](examples/minimax_h3_ref2va_two_stage.py) · [`minimax_h3_image_t2i.py`](examples/minimax_h3_image_t2i.py) · [`moss_image_t2i.py`](examples/moss_image_t2i.py) · [`ideogram46_t2i.py`](examples/ideogram46_t2i.py) · [`zimage_t2i.py`](examples/zimage_t2i.py) · [`fibo2_t2i.py`](examples/fibo2_t2i.py) · [`fibo2_edit_turbo.py`](examples/fibo2_edit_turbo.py) · [`custom_multi_stage.py`](examples/custom_multi_stage.py) · [`12_http_fastapi_server.py`](examples/12_http_fastapi_server.py)

</details>

---

## Network, Offline Policy & Terms

> **Takeaway — Single-GPU Official Formats & Community / Non-Commercial 4-bit Are Permanently Free & 100% Offline (Zero Checks, No Hostname Collection, No API Key); `QuantFunc Pro 4-bit` & Multi-GPU Include a 7-Day Keyless GPU Trial + Plan A Weighted Seats:**
> Zero telemetry, zero startup network calls, zero prompt/media uploads.

<table width="100%">
  <thead>
    <tr>
      <th align="left" width="270">Scenario / Tier</th>
      <th align="left" width="200">Network Access</th>
      <th align="left" width="530">Details</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left"><b>Free / Community (<code>$0</code> · Single-GPU Official &amp; Community / Non-Commercial 4-bit)</b></td>
      <td align="left"><b>100% Offline (0 checks)</b></td>
      <td align="left"><b>Permanently free ($0), zero network requests, zero hostname collection, zero subscription, no API key required</b> — covers single-GPU official weights (<code>INT8 ConvRot</code> / <code>A8W4</code> / <code>NVFP4</code> / dense <code>BF16</code>/<code>FP16</code>), legacy free 4-bit releases (<code>LTX-2.5</code>, <code>Krea-2</code>), and 4-bit builds of the 4 strictly non-commercial upstream families (<code>Ideogram 4.6 dev</code>, <code>Bria FIBO 2.0</code>, <code>Qwen-Image-2.1</code>, <code>FLUX.2 [dev]</code> &amp; <code>[klein] 9B</code>; subject to upstream terms). New CUDA machines also include an automatic <b>7-day API-key-free GPU-bound trial</b> for <code>QuantFunc Pro 4-bit</code> and Multi-GPU inference.</td>
    </tr>
    <tr>
      <td align="left"><b><code>QuantFunc Pro 4-bit</code> &amp; Multi-GPU (<code>ParallelConfig</code> / <code>world_size &gt; 1</code>) · Plan A Weighted GPU Seats</b></td>
      <td align="left"><b>7-day keyless trial + periodic online renewal (offline-capable)</b></td>
      <td align="left">Weighted seats (<code>1 seat = up to 2 GPUs</code>, <code>max(1, ceil(gpu_count / 2))</code>):<br>• <b>Personal:</b> <b>$12/mo</b> ($120/yr) · <b>1 seat</b> · <code>&lt;= 2</code> consumer GPUs (GeForce RTX 20/30/40/50 incl. 4090D/5090D + entry Tesla T4; pro cards excluded).<br>• <b>Studio:</b> <b>$69/mo</b> ($690/yr) · <b>6 seats</b> · <code>&lt;= 4</code> GPUs · supports 4-SM workstation/pro cards (RTX PRO 6000–2000, L40S/L40/L20/L4/L2, RTX Ada, A40/A10/A10G/A16/A2, RTX A / Quadro RTX) + 30-day offline slot lock.<br>• <b>Team:</b> <b>$219/mo</b> ($2,190/yr) · <b>20 seats</b> · <code>&lt;= 8</code> GPUs (8-GPU node = 4 seats) + all Studio pro capabilities.<br>• <b>Enterprise (Custom):</b> Custom datacenter GPU &amp; large-cluster licensing (<code>quantfunc@myndeer.net</code>).<br>Self-service unbinding via <a href="https://www.quantfunc.com/account">Account Portal</a>; zero background inference heartbeats.</td>
    </tr>
    <tr>
      <td align="left"><b>Cloud Lease, <code>machine_name</code> Privacy &amp; <code>quantfunc serve</code> Terms</b></td>
      <td align="left"><b>Authenticated flows only</b></td>
      <td align="left"><b>Cloud Lease (<code>QF_LICENSE_MODE=cloud_lease</code>):</b> Set alongside <code>QUANTFUNC_API_KEY</code> on stateless containers (AutoDL / RunPod / Modal) so temporary seats auto-release on expiry without consuming permanent unbind quota.<br><b>Hostname (<code>machine_name</code>):</b> Only during network-authenticated activation/trial/binding/renewal, an optional sanitized OS hostname (<code>&lt;= 128</code> UTF-8 bytes) may be sent strictly for Account Portal identification and self-service unbinding (never sent on single-GPU free models).<br><b>HTTP Serving (<code>quantfunc serve</code>):</b> Supports self-hosted and internal/authorized commercial serving (Studio / Team / Enterprise); single-key third-party reselling and seat bypass are prohibited.</td>
    </tr>
    <tr>
      <td align="left"><b>Manual engine install / update</b></td>
      <td align="left">Explicit CLI only (HTTPS + SHA-256)</td>
      <td align="left">Zero silent downloads on <code>import quantfunc</code>, <code>load_lib()</code>, or <code>from_pretrained()</code>; run <code>quantfunc update</code> explicitly to fetch signed manifest envelopes and binaries from Cloudflare R2 (<code>https://releases.quantfunc.com/engine</code>; cryptographic manifest verification + SHA-256 + AWS code signing / Windows <code>MYNDEER LLC</code> publisher verification; <code>QF_ENGINE_OFFLINE_MANIFEST=1</code> for strict air-gap; <code>QF_AUTO_UPDATE=0</code> retained as deprecated no-op; override with <code>QF_NATIVE_SO_PATH</code>).</td>
    </tr>
  </tbody>
</table>

Full network policy: [`docs/NETWORK.md`](docs/NETWORK.md) · Install & runtime deps: [`docs/RUNTIME_DEPS_INSTALL.md`](docs/RUNTIME_DEPS_INSTALL.md) · Third-party notices: [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) · SDK source: **Apache-2.0** ([`LICENSE`](LICENSE)) · Native engine: [QuantFunc Terms](https://www.quantfunc.com/terms) · [Privacy](https://www.quantfunc.com/privacy) · [Account Portal](https://www.quantfunc.com/account) · Security: [`SECURITY.md`](SECURITY.md) · Agent skills: [`quantfunc`](skills/quantfunc/SKILL.md) · [`quantfunc_install`](skills/quantfunc_install/SKILL.md) · [`quantfunc_update`](skills/quantfunc_update/SKILL.md)

### Third-Party Model Licenses, Free Non-Commercial Scope & Non-Affiliation Notice

- **Inference Code Only — No Restricted Weights Distributed:** This SDK provides local inference and CUDA acceleration interface code only; it does **not** include, host, or distribute restricted third-party model weights or face-analysis `.onnx` weights.
- **Full Transparent Upstream Model License & Free Non-Commercial 4-bit Disclosure:** Users must obtain and comply with each upstream model's official license:
  - **Strict Non-Commercial Upstream Models (Both Official & `QuantFunc INT4` FREE `$0`, 0 subscription, 100% offline, never paid; commercial use must comply with upstream licenses):** **Ideogram 4.6 dev** (`Ideogram 4.6 Non-Commercial License`; commercial use requires authorization from Ideogram AI, Inc.), **Bria FIBO 2.0 / 1.5** (`FIBO 2.0` `dev`/`edit-turbo`, non-commercial / CC BY-NC 4.0 unless commercially licensed from Bria AI), **Qwen-Image-2.1** (`Qwen Research License`), and **FLUX.2 `[dev]`** / **FLUX.2 `[klein] 9B`** (plus legacy **FLUX.1 `[dev]`** / **Kontext-dev**, FLUX Non-Commercial License).
  - **Revenue-Threshold Community-Licensed Models (commercial-eligible under upstream threshold terms):** **FLUX.3 Image** (`FLUX Kommunity License`, `<$5M` annual revenue threshold), **Krea-2** (`<$1M`/yr revenue, `<50` seats — legacy `QuantFunc INT4` free `$0`), **LTX-2.5** (`<$10M`/yr revenue — legacy `QuantFunc INT4` free `$0`), and **MiniMax-H3** / **MiniMax-H3-Image** (`MiniMax-H3 Community License` `<$20M` + applicable geo/compliance terms).
  - **Permissive Apache-2.0 Models:** **MOSS-Image**, **FLUX.2 `[klein] 4B`**, **Qwen-Image** / **Qwen-Image-2512** / **Qwen-Image-Edit-2511**, **Wan 2.2**, **Z-Image**, **PS-SR**, **SeedVR2**, **RelayVSR**, and **FlashVSR** (`TCDecoder` under MIT).
- **InsightFace Non-Commercial Pretrained Weights Notice (`quantfunc.enhance` / Face Refine v2):** InsightFace upstream source code is **MIT**, whereas default pretrained ONNX weights (`2.5g_bnkps.onnx` SCRFD-2.5G & `w600k_mbf.onnx` ArcFace / `buffalo_m.zip`) are strictly **Non-Commercial Research Only** under InsightFace terms and are never bundled or auto-downloaded by this SDK; commercial usage requires separate upstream authorization or commercial weights.
- **Non-Affiliation:** This SDK and QuantFunc are independent projects and are **not** affiliated with, endorsed by, or sponsored by any of the above third-party model providers (including **NVIDIA**, **Ideogram AI, Inc.**, and **InsightFace / DeepInsight**). All third-party product names, model names, and trademarks belong to their respective owners.

---

## Recent Updates

Full bilingual release history: [`CHANGELOG.md`](CHANGELOG.md).

### SDK 0.1.9 · Engine 0.0.28

- **Fast CLIP (4-SM Verified `1.87×–29.41×`), Multi-GPU (`1.85×` on `2× L40S`), LTX-2.5 3-VAE (`1.26×–1.43×` SM86), 5 Native VSR / 4K Upscalers, `LatentResizer3D`, Face Refine v2, Static Updater & Plan A Licensing (`0.1.9`):** Upgraded to the **94-symbol C-API (ABI `17`)** (`#1..#94`, safe `UnsupportedError` on legacy `< 0.0.28` engines); added **`FastClipEncoder` / `load_fast_clip`** (7 native text-encoder architectures covering `Qwen3-4B/8B`, `Qwen3-VL-4B/8B/32B`, `Qwen2.5-VL-7B`, `Mistral-Small-3.1-24B`, `Llama-3-8B`, `Gemma-3-12B`, `Gemma-4-12B/31B`, `UMT5-XXL`; `Qwen3.5-9B` not yet in Phase 1; verified **`1.87×–29.41×`** across SM75 / SM86 / SM89 / SM120 with `881.2 ms` `0-OOM` Gemma3-12B on T4 vs Stock OOM + `quantfunc clip-convert`), `ParallelConfig` multi-GPU execution (up to **`1.6–1.8×`** on consumer GPUs without NVLink; verified **`1.85×`** MiniMax-H3 FL2VA, **`1.27×`** PS-SR `47.00 dB`, and **`1.15×`** Face Refine v2 `99.0 dB` on `2× L40S`), **LTX-2.5 full 3-VAE Native FastVAE** (**`1.26×–1.43×`** on SM86 A10 `<= 5,632 MiB`; SM75/SM89/SM120 3-VAE pending), 4-SM native **`LatentResizer3D`** (`Ref2VA 2.0×`; Python SDK default; ComfyUI saved example workflows retain `1.5×` for backward compatibility), **NVIDIA `QuantFuncOpenH3RegeneratePipeline`** (verified SM120/SM89/SM86: **`1.74×`** Native 4K on SM120 / **`1.57×` warm [`1.44×` cold]** on SM89 [`115.97 s → 73.93 s`, `PSNR 25.78 dB`, `SSIM 0.8962`, `LPIPS 0.054` on 48 GB 2-tile VAE decode; 6 GB stress `4.78 GiB` delta / `5.75 GiB` total `0-OOM`] / `226.39 s` `0-OOM` on SM86; SM75 `UNVERIFIED:` [Stock OOM; exceeds 40m test cap]), **`QuantFuncPSSRPipeline`** (**`1.90×`** SM120 `40.70 dB` / **`2.02×`** SM89 / `0-OOM` SM86 & SM75; **`1.27×`** `47.00 dB` on `2× L40S`), **`QuantFuncSeedVR2Pipeline`** (**`2.63×`** SM120 / **`2.72×`** SM89 / **`1.09×` warm** SM86 / `96.74 s` `0-OOM` SM75; 6 GB stress **`4.83–5.55 GiB` PASS 4/4 SM** [`T4 4.83` / `A10G 4.92` / `L40S 5.33` / `RTX PRO 6000 5.55`]) / **`QuantFuncRelayVSRPipeline`** (4/4 SM verified on `x4`: **`1.32×–1.57×` warm / `1.75×–8.12×` cold**, `45.18–47.03 dB`) / **`QuantFuncFlashVSRPipeline`** (**`7.98×`** SM120 / **`4.66×`** SM89 / `0-OOM` SM86 & SM75), **`FLUX.2 Klein 9B`** (4-SM verified **`2.04×`** T4 / **`1.99×`** A10G / **`3.32×`** L40S / **`23.46×`** SM120) plus 4-bit DiT block speedups (**`1.41×–2.12×`** vs `INT8 ConvRot`), **Face Refine v2** + `refine_step_pct`, static `engine_manifest.json` (`--mirror auto|global|cn`, SHA-256 + AWS code signing / Windows `WinVerifyTrust` `MYNDEER LLC`), `--print-gpu-id`, [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md), and `quantfunc license status|activate|refresh` under **Plan A weighted GPU seats** for **`QuantFunc Pro 4-bit`** and **Multi-GPU** (`1 seat = up to 2 GPUs`; automatic **7-day keyless GPU trial**; **Free `$0`** / **Personal `$12/mo` (`$120/yr`) 1 seat `<= 2` consumer GPUs incl. T4** / **Studio `$69/mo` (`$690/yr`) 6 seats `<= 4` GPUs + 4-SM pro cards + 30-day offline slot lock** / **Team `$219/mo` (`$2,190/yr`) 20 seats `<= 8` GPUs** / **Enterprise Custom**; `QF_LICENSE_MODE=cloud_lease`; transparent `machine_name` disclosure; `quantfunc serve` commercial terms — while single-GPU official formats, legacy free 4-bit, and `$0` non-commercial 4-bit stay permanently free & 100% offline with zero API key).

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
