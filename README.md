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
  🤗 <a href="https://huggingface.co/QuantFunc">Hugging Face</a> &nbsp;|&nbsp;
  🤖 <a href="https://www.modelscope.cn/profile/QuantFunc">ModelScope</a> &nbsp;|&nbsp;
  💬 <a href="#wechat">WeChat (微信)</a> &nbsp;|&nbsp;
  🎮 <a href="https://discord.gg/jCp9TpFWcn">Discord</a>
</p>

<p align="center">
  <a href="#highlights">Highlights</a> &nbsp;·&nbsp;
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

Drop-in, layered (`L0 -> L4`) Python acceleration runtime for `torch` & `diffusers` covering **6 model families** (**MiniMax-H3**, **LTX-2.5**, **Krea-2**, **Qwen-Image-2.1**, **MOSS-Image**, **MiniMax-H3-Image**) powered by **QuantFunc PC Engine `0.0.25`** across **SM75, SM86, SM89, and SM120** (Linux & Windows, CUDA 12/13).

- **Flagship `QuantFunc INT4` + Universal `>=6 GB` Zero-OOM & LoRA Block-Streaming Offload:** Pure-Python wheel (`py3-none-any`), 1–3 line swap via `AutoQuantFuncTransformer` (`enable_offload(pipe, mode="low_vram")` + synchronous host OOM reclaim + `UserLoRABank` block-streaming offload with `max_abs=0.0`; verified zero-OOM at **`5.5 GiB` free VRAM** across `MiniMax-H3 INT8 + LoRA + 24L Sol Native VAE` and **`11/11`** workflows on RTX 5060 Ti 8 GiB). Cuts MiniMax-H3 DiT latency **`2.10×–2.86×`** vs Diffusers and VRAM **`4.5×`** to `14.6 GiB`, **matches native `NVFP4` performance on RTX 50-series / Blackwell** (`1,008` vs `1,003 TFLOPS` Stock `NVFP4` GEMM; faster E2E on MiniMax-H3 `3.13 s` vs `4.06 s`), and sweeps **17/17 GEMM** & **48/48 attention** wins (up to **`1.75×`** vs ComfyUI `INT8` / **`5.33×`** vs SDPA, **`1,065 TFLOPS`**).
- **6 Model Families + Lossless `Engine 0.0.25` & R7 LTX-2.5 Audio Protection:** Drop in official ComfyUI `INT8 ConvRot` / `A8W4` / `NVFP4` weights directly — beats Diffusers by **`1.50×–1.91×`** and Stock ComfyUI (**`1.09×–1.78×`** on `INT8`/`A8W4`, **`1.32×–4.26×`** on SM120 `NVFP4`, up to **`−11.0 GiB`** VRAM), adds **`MOSS-Image`** (`load_moss_image_pipeline`, `1x–4x` channel detection, `1.20×`/`1.29×` vs Stock ComfyUI on SM89) & **`MiniMax-H3-Image`** (`load_minimax_h3_image_pipeline`, PDD anchor curves, `1.11×`/`1.24×` vs Stock ComfyUI on SM89), and protects LTX-2.5 `INT8` audio cross-attention under default `attention_backend="auto"` (`97f` speech `xa rel_l2` vs FP16 ref **`−65.6%`** SM89, **`−30.1%`** SM120, **`−28.7%`** SM75 vs pre-R7 `auto`, **`−1.13%..+0.47%`** 121f latency parity).
- **Native C++ 4-SM H3 Video & Image VAE (`QuantFuncMiniMaxH3VideoVAE`):** Optional 11-symbol native C-API routing (`QF_VAE_BACKEND=auto|native|python` + automatic PyTorch fallback) delivering **`1.31×–6.24×`** faster decode on 24L Sol (`52.47–54.83 dB` PSNR vs untiled same-arch Python, `124f 768×768`), **`1.07×–1.33×`** faster decode on Native 36L (`52.72–55.75 dB` PSNR & **`1.95×–2.15×` less VRAM** via default `16×16` tiling vs untiled same-arch Python), **`54.77–71.5 dB`** & **`−14.4%` to `−19.0%` VRAM** on MiniMax-H3-Image 24L `ViT2D` (`minimax_h3_image_vae_fp16.safetensors`, `SM120 −14.39%`..`SM75 −18.96%` vs Python), plus separate **`PH3-Image` (`36L PH3-ViT`)** support and exact **`unload -> 0 -> reload`** (`max_abs=0.0`).
- **Production-Ready Serving, Cooperative Cancellation & Offline First:** Zero-boilerplate `attach_session_hooks`, ComfyUI-aligned `FlowMatchResMultistepScheduler` & `FlowMatchLCMScheduler`, `1.8 ms` LoRA hot-swap with `preflight_lora`, `CancelledError` / `qf_set_cancel_cb` cooperative cancellation (**`0.271 s`** in Plan B A10G `768p` smoke; `0.269 s` earlier RC), `MultiStageRunner` (`MiniMaxH3NeuralLatentUpscaler` + Luma-Coring `apply_image_cas` + `export_av_mp4`), and thread-safe `ServingPipeline` / `quantfunc serve` (`~0.19 s` cold init, `0.54–1.49 s` NVMe load). Official checkpoints run **100% offline with zero API key**.

---

## Benchmarks vs Diffusers & ComfyUI

### 1. MiniMax-H3 FL2VA 4-Platform End-to-End Latency & Peak VRAM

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

### 2. All 4 Models · `QuantFunc INT4` & Official Checkpoints (`INT8` / `A8W4` / `NVFP4`) vs Stock ComfyUI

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
- **MiniMax-H3 Native C++ 4-SM Video & Image VAE (`QuantFuncMiniMaxH3VideoVAE`):** Drop-in offline loader + native C-API routing (`QF_VAE_BACKEND=auto|native|python` + PyTorch fallback) verified across all 4 consumer SMs (`acceptance_merged_4sm`): **24L Sol `INT8 ConvRot`** (**`1.31×–6.24×`** faster decode, **`52.47–54.83 dB`** PSNR vs untiled same-arch Python, `124f 768×768`), **Native 36L `ViT3D` `INT8 ConvRot`** (**`1.07×–1.33×`** faster, **`52.72–55.75 dB`** PSNR, **`1.95×–2.15×` less VRAM** via default `16×16` tiling vs untiled same-arch Python), **MiniMax-H3-Image 24L `ViT2D`** (`minimax_h3_image_vae_fp16.safetensors`, `1024×1024`: **`54.77–71.5 dB`** PSNR, **`−14.4%` to `−19.0%` peak VRAM** vs Python across `SM120 −14.39%`..`SM75 −18.96%`), separate **`PH3-Image` (`36L PH3-ViT`)** support, and exact `unload -> 0 -> reload` (`max_abs=0.0`); wire directly via `load_minimax_h3_pipeline(..., vae_path=...)` or `load_minimax_h3_image_pipeline(..., vae_path=...)`.
- **6 GB+ low-VRAM streaming (`enable_offload(mode="low_vram")`, SM75 T4 & SM86 A10):** **Qwen-Image-2.1 `A8W4`** in **`2.19–2.29 GiB`** · **Krea-2 `INT8`** in **`2.97–3.03 GiB`** · **LTX-2.5 22B AV (+ 96 Connectors) `INT8`** in **`3.49–3.61 GiB`**; `AutoQuantFuncTransformer.from_pretrained()` auto-detects and runs all 12/12 official checkpoints offline with zero API key.

### 3. 4-Platform Quantized GEMM (`17 / 17` Wins) & Attention (`48 / 48` Wins)

> **Takeaway — Native Kernel Dominance Across Every Precision & Architecture:**
> **17/17 GEMM wins** (`QuantFunc INT4 r128` **`1.30×–1.43×` / `1,008 TFLOPS`**, native SM120 `NVFP4` **`1.36×` / `1,421 TFLOPS`**) and **48/48 attention wins** (`i4` **`1,065 TFLOPS`**, `i4xi8` **`1.35×–1.55×` at `<= 0.98%` Rel-L2**, `i8` **`1.05×–1.24×` at `0.25%–0.71%` Rel-L2**).

<p align="center">
  <img src="assets/fig_4sm_gemm_vs_comfyui.png" width="100%" alt="4-Platform Quantized GEMM Benchmark vs Stock ComfyUI">
</p>

<table width="100%">
  <thead>
    <tr>
      <th align="left" width="185">GPU Platform</th>
      <th align="right" width="185">ComfyUI <code>INT8</code></th>
      <th align="right" width="170"><b>QF <code>INT4 (r128)</code></b></th>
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

# Auto-detects model arch (MiniMax-H3 / MiniMax-H3-Image / MOSS-Image / LTX-2.5 / Krea-2 / Qwen-Image-2.1)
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
quantfunc install-engine   # pre-download SHA-256-verified Engine 0.0.25 into ~/.cache/quantfunc/engine/
quantfunc doctor           # optional: `quantfunc auth set-key` (only for first-load QuantFunc INT4 metadata)
```

**Engine Auto-Installer & Cache Path:** `load_lib()` / `quantfunc install-engine` / `quantfunc update-engine` automatically download and SHA-256-verify the matching CUDA 12/13 engine release (`0.0.25` via `version.json` `sdk`/`sdk-12` keys) exclusively into a user-writable cache (never `site-packages`):
- **Linux:** `~/.cache/quantfunc/engine/` (or `$XDG_CACHE_HOME/quantfunc/engine/`)
- **Windows:** `%LOCALAPPDATA%\quantfunc\engine\`
- **Overrides & Air-Gapped:** Set `QF_ENGINE_DIR=<dir>`, `QF_NATIVE_SO_PATH=<path>`, `auto_install=False`, `QF_AUTO_UPDATE=0`, or place `.dev_lib_lock`.

**Requirements:** CUDA 12/13, `torch>=2.4`, NVIDIA SM75 / SM86 / SM89 / SM120 with **6 GB+ VRAM** (Linux or Windows).

---

## Recipes & Serving

- **Hot-swap LoRAs (`1.8 ms`), Preflight & Block-Streaming Offload:** `transformer.preflight_lora("style.safetensors")` validates family/trunk compatibility without crashing; `transformer.set_loras([("style.safetensors", 0.7)])` · `transformer.unload_loras()` (auto-converts Kohya / PEFT / BFL) pair with automatic `UserLoRABank` block-streaming LoRA offload on low-VRAM GPUs (`max_abs=0.0` vs fused weights; `MiniMax-H3 INT8 + LoRA + 24L Sol Native VAE` zero-OOM at `5.5 GiB` free VRAM on T4/A10G & `11/11` E2E on RTX 5060 Ti 8 GiB) and synchronous host OOM reclaim (`qf_set_host_oom_reclaim_cb`).
- **MOSS-Image & MiniMax-H3-Image (`Engine >= 0.0.25`):** Use `load_moss_image_pipeline(..., vae_path=...)` (`QuantFuncMOSSImageTransformer2DModel`, `1x–4x` channel detection, `ref_latents_method` allowlist, `rope_options`, `context_attention_bias`) and `load_minimax_h3_image_pipeline(..., vae_path=...)` (`QuantFuncMiniMaxH3ImageTransformer2DModel`, PDD `build_h3_image_sigmas`, odd-size latent handling, multi-reference editing, Native/Fallback 24L `ViT2D` / separate `36L PH3-ViT` VAE).
- **MiniMax-H3 HD Two-Stage AV & Native C++ 4-SM VAE (`QuantFuncMiniMaxH3VideoVAE` + `LBH 2D v1` + Flex + Luma-Coring CAS + `export_av_mp4`):** Pass `vae_path="/path/to/minimax_h3_sol_vae_int8_convrot.safetensors"` to `load_minimax_h3_pipeline(...)` (or load standalone via `QuantFuncMiniMaxH3VideoVAE.from_pretrained(..., backend="auto"|"native"|"python")` + `detect_minimax_h3_vae_checkpoint(...)`) for 100% offline 24L Sol `INT8 ConvRot` (**`1.31×–6.24×`**, **`52.47–54.83 dB`** vs untiled same-arch Python) / Native 36L `ViT3D` (**`1.07×–1.33×`**, **`52.72–55.75 dB`**, **`1.95×–2.15×` less VRAM** vs untiled same-arch Python) / MiniMax-H3-Image 24L `ViT2D` (**`54.77–71.5 dB`**, **`−14.4%` to `−19.0%` VRAM** vs Python) / separate `36L PH3-ViT` / FP16/BF16 VAE decoding with exact `unload -> 0 -> reload` (`max_abs=0.0`); combines seamlessly with `MiniMaxH3NeuralLatentUpscaler` (`LBH-123-AI/Minimax_h3_latent_Upscaler` Apache-2.0 weights, `sharpness=1..6`, fallback `nearest-exact` / `bislerp`), 6–10 step Flex curves (`build_h3_flex_sigmas`, `two_stage_sharp` with `FlowMatchLCMScheduler` / `sampler="lcm"`), `resolve_video_resolution`, `encode_h3_image_latent`, `audio_ref_step_gating` / `--audio-cond-noise-aug`, post-decode Luma-Coring `apply_image_cas`, and native `H.264 + AAC` MP4 export via `export_av_mp4` (32 kHz H3 / 24 kHz LTX-2.5 audio preserved).
- **Cooperative Cancellation (`CancelledError` / `qf_set_cancel_cb`):** Register a stop predicate via `quantfunc.native.set_cancel_callback(lib, fn)` (`has_cancel_callback_api(lib)`) to abort active native C++ execution cleanly (**`0.271 s`** in Plan B A10G `768p` mid-step cancel smoke; `0.269 s` in earlier RC smoke) with `quantfunc.CancelledError` (`QF_ERR_CANCELLED`), while remaining 100% compatible with legacy 25/37-symbol engines.
- **LTX-2.5, Krea-2 & Qwen-Image-2.1 Recipes:** LTX-2.5 R7 `INT8` audio cross-attention protection under `auto` (`−65.6%` SM89 / `−30.1%` SM120 / `−28.7%` SM75 `97f` `xa rel_l2`), deterministic scheduler guard (`LTX25_STAGE1_DISTILLED_SIGMAS` / `LTX25_STAGE2_SIGMAS` `(0.85, 0.725, 0.4219, 0.0)`), `SolConfig.from_profile` (`off`/`balanced`/`quality`/`fast`, short-step `plan_interval=1`), attention backend compatibility aliases normalized to `int8`, Krea-2 8+3 two-stage (`denoise=0.3`, `nearest-exact`), and Qwen-Image-2.1 step guidance (**6 steps** with 4-step Lightning LoRA for `t2i`/`edit`; **25 steps without LoRA** for clean `transparent` RGBA alpha).
- **HTTP Serving & Agent Skill:** `quantfunc serve` / `quantfunc render` / `quantfunc auth clear-key`, shared `quantfunc.pipelines.http_server` (`GET /health`, `GET /v1/status`, `POST /v1/generate`, automatic stdlib fallback; [`examples/12_http_fastapi_server.py`](examples/12_http_fastapi_server.py)), and Agent developer guide at [`skills/quantfunc/SKILL.md`](skills/quantfunc/SKILL.md).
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
        <td align="left">Frozen 25-sym C-API + optional <code>qf_vae_*</code> &amp; <code>qf_set_cancel_cb</code> (<code>CancelledError</code>), HTTPS/SHA-256 installer, RAII handle</td>
      </tr>
      <tr>
        <td align="left"><b>L1</b></td>
        <td align="left"><code>quantfunc.core</code></td>
        <td align="left"><code>SolConfig</code>, <code>EngineConfig</code>, <code>RuntimeOverrides</code>, <code>clear_api_key</code>, LoRA converter, <code>@register_model</code></td>
      </tr>
      <tr>
        <td align="left"><b>L2</b></td>
        <td align="left"><code>quantfunc.models</code></td>
        <td align="left"><code>QuantFuncBaseTransformer</code> + MiniMax-H3 (DiT &amp; <code>QuantFuncMiniMaxH3VideoVAE</code>), MiniMax-H3-Image, MOSS-Image, LTX-2.5, Krea-2, Qwen-Image-2.1</td>
      </tr>
      <tr>
        <td align="left"><b>L3</b></td>
        <td align="left"><code>quantfunc.accelerate</code>, <code>quantfunc.sampling</code></td>
        <td align="left">Instance hooks, <code>request_scope</code>, <code>FlowMatchResMultistepScheduler</code>, <code>FlowMatchLCMScheduler</code>, <code>apply_image_cas</code>, <code>MultiStageRunner</code></td>
      </tr>
      <tr>
        <td align="left"><b>L4</b></td>
        <td align="left"><code>quantfunc.pipelines</code>, <code>quantfunc.cli</code></td>
        <td align="left">Pipeline loaders, <code>MiniMaxH3NeuralLatentUpscaler</code>, <code>export_av_mp4</code>, <code>ServingPipeline</code>, <code>http_server</code>, <code>quantfunc</code> CLI</td>
      </tr>
    </tbody>
  </table>

  **CLI:** `quantfunc doctor` · `install-engine` · `update-engine` · `convert-lora` · `estimate-vram` · `render` · `serve` · `auth set-key / status / clear-key`

  **Examples ([`examples/`](examples/)):** [`krea2_t2i.py`](examples/krea2_t2i.py) · [`krea2_t2i_two_stage.py`](examples/krea2_t2i_two_stage.py) · [`qwen_image21_t2i.py`](examples/qwen_image21_t2i.py) · [`qwen_image21_transparent.py`](examples/qwen_image21_transparent.py) · [`qwen_image21_edit.py`](examples/qwen_image21_edit.py) · [`ltx25_t2v_two_stage.py`](examples/ltx25_t2v_two_stage.py) · [`minimax_h3_fl2va.py`](examples/minimax_h3_fl2va.py) · [`minimax_h3_fl2va_two_stage.py`](examples/minimax_h3_fl2va_two_stage.py) · [`minimax_h3_ref2va.py`](examples/minimax_h3_ref2va.py) · [`minimax_h3_ref2va_two_stage.py`](examples/minimax_h3_ref2va_two_stage.py) · [`minimax_h3_image_t2i.py`](examples/minimax_h3_image_t2i.py) · [`moss_image_t2i.py`](examples/moss_image_t2i.py) · [`custom_multi_stage.py`](examples/custom_multi_stage.py) · [`12_http_fastapi_server.py`](examples/12_http_fastapi_server.py)

</details>

---

## Network, Offline Policy & Terms

> **Takeaway — 100% Offline for Official Formats, One-Time Metadata Cache for QuantFunc INT4:**
> Zero telemetry, zero heartbeats, zero prompt/media uploads.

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
      <td align="left"><b>Official <code>INT8 ConvRot</code> / <code>A8W4</code> / <code>NVFP4</code> models</b></td>
      <td align="left"><b>100% Offline</b></td>
      <td align="left">Zero runtime requests, no API key, no metadata download.</td>
    </tr>
    <tr>
      <td align="left"><b>QuantFunc <code>INT4</code> models</b></td>
      <td align="left"><b>First load only</b></td>
      <td align="left">One-time HTTPS metadata cache on first load; 100% offline thereafter, zero heartbeats.</td>
    </tr>
    <tr>
      <td align="left"><b>Engine auto-install / update</b></td>
      <td align="left">Optional (HTTPS + SHA-256)</td>
      <td align="left">Zero I/O on <code>import quantfunc</code>; disable via <code>auto_install=False</code>, <code>QF_AUTO_UPDATE=0</code>, or <code>.dev_lib_lock</code>.</td>
    </tr>
  </tbody>
</table>

Full network policy: [`docs/NETWORK.md`](docs/NETWORK.md) · SDK source: **Apache-2.0** ([`LICENSE`](LICENSE)) · Native engine: QuantFunc engine terms · Security: [`SECURITY.md`](SECURITY.md) · Agent skill: [`skills/quantfunc/SKILL.md`](skills/quantfunc/SKILL.md)

---

## Recent Updates

Full bilingual release history: [`CHANGELOG.md`](CHANGELOG.md).

### SDK 0.1.4 · Engine 0.0.25

- **New Models — `MOSS-Image` & `MiniMax-H3-Image` (`min_engine_version: "0.0.25"`):** Added `QuantFuncMOSSImageTransformer2DModel` / `load_moss_image_pipeline` (`1x–4x` channel detection, `ref_latents_method`, `rope_options`, `context_attention_bias`; `1.20×`/`1.29×` vs Stock ComfyUI on SM89) and `QuantFuncMiniMaxH3ImageTransformer2DModel` / `load_minimax_h3_image_pipeline` (PDD anchor sigmas, odd latent sizes, ref editing; `1.11×`/`1.24×` vs Stock ComfyUI on SM89), presets, CLI `render`/`serve` parity, and examples ([`moss_image_t2i.py`](examples/moss_image_t2i.py), [`minimax_h3_image_t2i.py`](examples/minimax_h3_image_t2i.py)).
- **Native C++ 4-SM H3 Video & Image VAE (`QuantFuncMiniMaxH3VideoVAE`):** Added optional 11-symbol native C-API routing (`QF_VAE_BACKEND=auto|native|python` + PyTorch fallback) with `acceptance_merged_4sm` 4-SM parity: **`1.31×–6.24×`** on 24L Sol INT8 (`52.47–54.83 dB` PSNR vs untiled same-arch Python, `124f 768×768`), **`1.07×–1.33×`** on Native 36L (`52.72–55.75 dB` PSNR, **`1.95×–2.15×` less VRAM** via default `16×16` tiling vs untiled same-arch Python), **`54.77–71.5 dB`** & **`−14.4%` to `−19.0%` VRAM** (`SM120 −14.39%`, `SM89 −15.28%`, `SM86 −17.29%`, `SM75 −18.96%` vs Python) on MiniMax-H3-Image 24L `ViT2D` (`minimax_h3_image_vae_fp16.safetensors`), plus separate **`PH3-Image` (`36L PH3-ViT`)** support and exact `unload -> 0 -> reload` (`max_abs=0.0`).
- **Universal `>=6 GB` Zero-OOM, LoRA Block-Streaming & Cooperative Cancellation:** Added synchronous host OOM reclaim (`qf_set_host_oom_reclaim_cb`), `UserLoRABank` block-streaming LoRA offload (`max_abs=0.0`; zero-OOM at `5.5 GiB` free VRAM on T4/A10G & `11/11` E2E on RTX 5060 Ti 8 GiB), `preflight_lora` checks, H3 `audio_ref_step_gating` / `audio_cond_noise_aug`, short-step Sol `plan_interval=1`, Luma-Coring CAS, and `CancelledError` / `qf_set_cancel_cb` (**`0.271 s`** Plan B A10G `768p` abort; `0.269 s` earlier RC).
- **Lossless `Engine 0.0.25` & R7 LTX-2.5 Audio Protection:** Protected LTX-2.5 `INT8` audio cross-attention under `attention_backend="auto"` (`97f` speech `xa rel_l2` **`−65.6%`** SM89, **`−30.1%`** SM120, **`−28.7%`** SM75, **`−1.13%..+0.47%`** 121f latency parity); verified `sdk`/`sdk-12` `0.0.25` manifest & `libcublasLt` sidecar family resolution.
- **ComfyUI Parity (`0.1.4` Baseline):** Added `MiniMaxH3NeuralLatentUpscaler` (LBH 2D v1), `build_h3_flex_sigmas` (6–10 steps), `FlowMatchLCMScheduler` (`sampler="lcm"`), `bislerp` interpolation, `apply_image_cas`, `resolve_video_resolution`, `encode_h3_image_latent`, native `H.264 + AAC` `export_av_mp4`, hardened `ensure_deterministic_scheduler`, Krea-2 8+3 (`denoise=0.3`), `SolConfig.from_profile` (`first_steps_dense=1`), expanded attention backend aliases, `quantfunc serve`/`render`/`auth clear-key`, [`docs/NETWORK.md`](docs/NETWORK.md), and [`skills/quantfunc/SKILL.md`](skills/quantfunc/SKILL.md).

### SDK 0.1.3 · Engine 0.0.24

- Auto-detection & native 4-SM support for official ComfyUI `INT8 ConvRot`, `A8W4` (Mixed & Asymmetric), and SM120 `NVFP4` across 4 model families (**`1.09×–4.26×`** vs Stock ComfyUI, **`1.50×–2.86×`** vs Diffusers, up to **`−11.0 GiB`** VRAM), **100% offline with zero API key**; verified **6 GB+ low-VRAM streaming** (`2.19–3.61 GiB`), bilingual [`README_zh.md`](README_zh.md), and [`SECURITY.md`](SECURITY.md).

---

## Community

[Website](https://www.quantfunc.com/) · [Hugging Face](https://huggingface.co/QuantFunc) · [ModelScope](https://www.modelscope.cn/profile/QuantFunc) · [Discord](https://discord.gg/jCp9TpFWcn) · [ComfyUI Plugin](https://github.com/QuantFunc/ComfyUI-QuantFunc)

<div align="center" id="wechat">
  <img src="https://raw.githubusercontent.com/QuantFunc/ComfyUI-QuantFunc/main/assets/WeChat.jpg" width="220" alt="WeChat Group">
</div>
