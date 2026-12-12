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

Drop-in, layered (`L0 -> L4`) native C++/CUDA runtime for `torch` & `diffusers` (pure-Python wheel `py3-none-any`), powered by **QuantFunc PC Engine `0.0.27`** across **SM75 / SM86 / SM89 / SM120** (Linux & Windows, CUDA 12/13) — **1–3 lines of code for 13 model families + universal Fast VAE**.

- **Flagship Speed Across Every Format:** Swap in `AutoQuantFuncTransformer` in 1–3 lines with zero conversion for `QuantFunc INT4` and official `INT8 ConvRot` / `A8W4` / `NVFP4` checkpoints — **`1.50×–2.86×`** faster than Diffusers and **`1.09×–4.26×`** faster than Stock ComfyUI (up to **`11.30×`** on SM75 T4); `QuantFunc INT4` matches or beats native `NVFP4` on RTX 50-series / Blackwell (`1,008` vs `1,003 TFLOPS`, MiniMax-H3 `3.13 s` vs `4.06 s`), sweeping **17/17 GEMM** & **48/48 attention** wins (up to **`1.75×`** vs ComfyUI `INT8` / **`5.33×`** vs SDPA, **`1,065 TFLOPS`**).
- **6 GB+ Low-VRAM Zero-OOM:** Cuts VRAM **`4.5×`** (33B resident in **`14.6 GiB`**), verified zero-OOM at **`5.5 GiB`** free VRAM (`enable_offload(pipe, mode="low_vram")`) with **`11/11`** end-to-end passes on RTX 5060 Ti 8 GB.
- **Universal Fast VAE (`QuantFuncVAE` / `load_vae`):** One-line acceleration for 2D/3D Conv-ResNet and MiniMax-H3 video/image VAEs with full Diffusers `.decode`/`.encode`/tiled parity — **`1.31×–6.24×`** faster lightweight video decode (`52.47–54.83 dB` PSNR), **`1.95×–2.15×`** lower standard video peak VRAM (`52.72–55.75 dB`), **`14.4%–19.0%`** lower image VAE VRAM, and full release on unload.
- **Cleaner Audio & Region Refinement:** Cuts default `auto`-mode LTX-2.5 speech error by **`65.6%`** (SM89), **`30.1%`** (SM120), and **`28.7%`** (SM75) at unchanged step speed; ships one-switch `refs_speedup` across 10 reference-conditioning families plus model-agnostic `FaceRefineConfig` region refinement.
- **Production Serving & Explicit Updates:** Zero-boilerplate `attach_session_hooks` (dual-transformer handoff), `1.8 ms` LoRA hot-swap, `0.27 s` mid-run cancel (`768p`), `MultiStageRunner` + `export_av_mp4`, and thread-safe `ServingPipeline` / `quantfunc serve` (`~0.19 s` cold init, `0.54–1.49 s` NVMe load); zero silent background downloads — update explicitly via `quantfunc update`, with official weights **100% offline and zero API key**.

---

## Supported Model Families (13 Families)

| # | Model Family | `QuantFunc INT4` | Scope & Notes | Tasks | Fast VAE |
|---|---|:---:|---|---|---|
| 1 | **MiniMax-H3** | **✅ Published** | Video+Audio DiT (`QuantFuncMiniMaxH3Transformer3DModel`) | FL2VA / Ref2VA AV | `QuantFuncMiniMaxH3VideoVAE` |
| 2 | **LTX-2.5** | **✅ Published** | 22B AV DiT + 96-layer Connectors (`QuantFuncLTX25Transformer3DModel`) | T2VA / I2VA AV | Stock Diffusers VAE |
| 3 | **Qwen-Image-2.1** | **✅ Published** | T2I / Edit / Transparent RGBA (`QuantFuncQwenImage21Transformer2DModel`) | T2I / Edit / RGBA | `QuantFuncVAE` (`load_vae`) |
| 4 | **Krea-2 Turbo** | **✅ Published** | Single-stage & 8+3 Two-Stage (`QuantFuncKrea2Transformer2DModel`) | T2I | `QuantFuncVAE` (`load_vae`) |
| 5 | **MiniMax-H3-Image** | *Coming Soon* | PDD Image DiT (`QuantFuncMiniMaxH3ImageTransformer2DModel`) | T2I / Image Edit | `QuantFuncMiniMaxH3VideoVAE` |
| 6 | **MOSS-Image** | *Coming Soon* | Dynamic 1×–4× channel DiT (`QuantFuncMOSSImageTransformer2DModel`) | T2I / Multi-Edit | `QuantFuncVAE` (`load_vae`) |
| 7 | **Qwen-Image / Qwen-Image-Edit 2511 (60L)** | *Coming Soon* | **New in `0.0.27`** — T2I / 2512 / Layered RGBA / Edit 2509 & 2511 | T2I / Edit / Layered | `QuantFuncVAE` (`load_vae`) |
| 8 | **Wan 2.2** | *Coming Soon* | **New in `0.0.27`** — A14B T2V/I2V (High+Low) & TI2V 5B (**Wan 2.2 only; Wan 2.1 unsupported**) | T2V / I2V / TI2V | `QuantFuncVAE` (Wan 2.1 & 2.2) |
| 9 | **FLUX.2** | *Coming Soon* | **New in `0.0.27`** — Klein 4B / 9B & Dev 32B (`QuantFuncFlux2Transformer2DModel`) | T2I / Multi-Ref Edit | `QuantFuncVAE` (`load_vae`) |
| 10 | **FLUX.3 Image** | *Coming Soon* | **New in `0.0.27`** — 5.6B Base / Distilled (`QuantFuncFlux3Transformer2DModel`) | T2I / Ref Edit | `QuantFuncVAE` (`load_vae`) |
| 11 | **Ideogram 4.6 dev** | *Official BYO (Non-Commercial)* | **New in `0.0.27`** — **4.6 dev only (Ideogram 4.0 rejected fail-closed)** | T2I / Multi-Ref Edit | `QuantFuncVAE` (`load_vae`) |
| 12 | **Z-Image** | *Coming Soon* | **New in `0.0.27`** — Turbo / Base / Omni (`QuantFuncZImageTransformer2DModel`) | T2I / Omni Ref Edit | `QuantFuncVAE` (`load_vae`) |
| 13 | **FIBO 2.0** | *Coming Soon* | **New in `0.0.27`** — `briaai/Fibo-2.0-dev` & `edit-turbo` (`QuantFuncFibo2Transformer`) | Structured T2I / Edit | `QuantFuncVAE` (`load_vae`) |

> **Fast VAE & `refs_speedup`:** **`QuantFuncVAE` / `load_vae`** accelerates 2D/3D Conv-ResNet VAEs and delegates MiniMax-H3 VAEs to `QuantFuncMiniMaxH3VideoVAE`; all **10** reference-conditioning families (`MiniMax-H3`, `MiniMax-H3-Image`, `Qwen-Image-2.1`, `MOSS-Image`, `Qwen-Image`, `FLUX.2`, `FLUX.3`, `Ideogram 4.6 dev`, `Z-Image Omni`, `FIBO 2.0`) support one-switch `refs_speedup`. Full **13-family × 4-SM** measured end-to-end benchmarks follow below.

---

## Benchmarks vs Diffusers & ComfyUI

### 1. All 13 Model Families × 4-SM End-to-End (DiT + Fast VAE) vs Stock ComfyUI

> **Takeaway — Up to `11.30×` Faster End-to-End Across All 4 GPU Generations (SM75 / SM86 / SM89 / SM120):**
> Paired with **`QuantFuncFastVAE`**, the **4 published `QuantFunc INT4` models** deliver **`1.26×–5.20×`** faster end-to-end latency than Stock ComfyUI `INT8` across all 4 GPUs while cutting peak VRAM by up to **`13.5 GiB`**. On official checkpoints across the **9 newly supported models** (`QuantFunc INT4`: *Coming Soon* where eligible; Official BYO for Ideogram 4.6 dev), QuantFunc delivers **`1.10×–2.34×`** on SM120/SM89/SM86 and up to **`11.30×`** (`FIBO 2.0`) / **`7.94×`** (`Qwen-Image / Qwen-Image-Edit 2511 (60L)`) / **`2.58×`** (`FLUX.2`) on SM75 Tesla T4.

Warm end-to-end latency (**DiT + VAE decode/encode**, Engine `0.0.27` + `QuantFuncFastVAE` vs Stock ComfyUI) & peak VRAM across **SM120 (RTX PRO 6000 96 GB)**, **SM89 (L40S 48 GB)**, **SM86 (A10G 24 GB)**, and **SM75 (Tesla T4 16 GB)**:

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
      <td colspan="6" align="left"><strong>Newly Supported Models (9 Families · Official <code>INT8</code> / <code>A8W4</code> + <code>QuantFuncFastVAE</code> vs Stock ComfyUI)</strong></td>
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
      <td align="center"><i>Coming Soon</i></td>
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

*\*LTX-2.5 currently uses Stock VAE (native LTX-2.5 FastVAE support is planned for the next release); cells retain verified `v0.0.26` warm DiT baselines (SM120 `QF INT4` `0.83 s` / `1.43×` & `NVFP4` `0.57 s` / `4.26×`, SM89 Official `INT8` `1.44 s` vs `2.56 s` / `1.78×`, SM86 A10G & SM75 T4 low-VRAM `pinned_memory` `INT8` in `3.49–3.61 GiB`) and will be refreshed in a follow-up update.*  
*†Ideogram 4.6 dev is governed by the Ideogram 4.6 Non-Commercial License; users bring their own official weights under upstream terms, and full 4-SM measurements will be added in a follow-up update.*  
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
quantfunc update           # explicitly download & SHA-256-verify Engine 0.0.27 into ~/.cache/quantfunc/engine/
quantfunc doctor           # optional: `quantfunc auth set-key` (only for first-load QuantFunc INT4 metadata)
```

**Manual Engine Installer & Cache Path (Zero Auto-Pull):** `import quantfunc`, `load_lib()`, and `from_pretrained()` never download binaries in the background (`auto_install=False` by default). Explicitly run `quantfunc update` (or `quantfunc install-engine` / `quantfunc update-engine`; add `--upgrade-pkg` to upgrade the SDK first, or `--check` / `--dry-run`) to install the matching CUDA 12/13 engine release (`0.0.27`) exclusively into a user-writable cache (never `site-packages`):
- **Linux:** `~/.cache/quantfunc/engine/` (or `$XDG_CACHE_HOME/quantfunc/engine/`)
- **Windows:** `%LOCALAPPDATA%\quantfunc\engine\`
- **Mirrors & Air-Gapped:** Use `--source github|modelscope`, `--base-url <https://...>` (add `--allow-private-mirror` / `QF_ALLOW_PRIVATE_MIRROR=1` for intranet HTTPS mirrors), `QF_ENGINE_DIR=<dir>`, or `QF_NATIVE_SO_PATH=<path>`. (`QF_AUTO_UPDATE=0` is kept as a deprecated compatibility no-op.)

**Requirements:** CUDA 12/13, `torch>=2.4`, NVIDIA SM75 / SM86 / SM89 / SM120 with **6 GB+ VRAM** (Linux or Windows).

---

## Recipes & Serving

- **One-Switch Reference Speedup (`refs_speedup`, `Engine >= 0.0.26` / `0.0.27`):** Pass `refs_speedup=True` (or CLI `--refs-speedup`, or advanced `ConditionSelectConfig`) across all **10** reference-conditioning models (**MiniMax-H3** with automatic adaptive single-stage and two-stage `--split-step` scheduling, **MiniMax-H3-Image**, **Qwen-Image-2.1**, **MOSS-Image**, **Qwen-Image 60L**, **FLUX.2**, **FLUX.3**, **Ideogram 4.6 dev**, **Z-Image Omni**, and **FIBO 2.0**), plus per-request `ServingPipeline` / `POST /v1/generate` overrides.
- **Hot-swap LoRAs (`1.8 ms`) & Preflight:** `transformer.preflight_lora("style.safetensors")` validates family and `ref2v_` trunk compatibility before running; `transformer.set_loras([("style.safetensors", 0.7)])` · `transformer.unload_loras()` (auto-converts Kohya / PEFT / BFL, supports scoped LoRAs and `rank > 512`) work smoothly on 6 GB+ GPUs with zero quality loss (verified zero-OOM at `5.5 GiB` free VRAM & `11/11` workflows on RTX 5060 Ti 8 GB).
- **MOSS-Image & MiniMax-H3-Image (`Engine >= 0.0.25`):** Use `load_moss_image_pipeline(..., vae_path=...)` and `load_minimax_h3_image_pipeline(..., vae_path=...)` for text-to-image and multi-reference image editing with accelerated VAE decoding.
- **MiniMax-H3 HD Two-Stage AV & Fast VAE (`QuantFuncMiniMaxH3VideoVAE` + `export_av_mp4`):** Pass `vae_path="/path/to/minimax_h3_video_vae_int8_convrot.safetensors"` to `load_minimax_h3_pipeline(...)` (or load via `QuantFuncMiniMaxH3VideoVAE.from_pretrained(...)`) for 100% offline accelerated MiniMax-H3 video (**`1.31×–6.24×`** faster lightweight / **`1.07×–1.33×`** faster & **`1.95×–2.15×`** less VRAM standard) and image (**`14.4%–19.0%`** less VRAM) decoding with full VRAM release on unload; pairs cleanly with `MiniMaxH3NeuralLatentUpscaler`, 6–10 step schedules (`build_h3_flex_sigmas`), `resolve_video_resolution`, and native `H.264 + AAC` MP4 export via `export_av_mp4`.
- **Fast Cancellation (`CancelledError`) & Load Progress (`set_load_progress_callback`):** Register a stop predicate via `quantfunc.native.set_cancel_callback(lib, fn)` to abort active generation cleanly (**`~0.27 s`** at `768p`), raising `quantfunc.CancelledError`, or monitor model loading via `quantfunc.set_load_progress_callback(lib, fn)`, both staying backward compatible with older engines.
- **LTX-2.5, Krea-2 & Qwen-Image-2.1 Tips:** Improved LTX-2.5 audio fidelity under default `auto` mode (`−65.6%` SM89 / `−30.1%` SM120 / `−28.7%` SM75 speech error), deterministic scheduler support, `off`/`balanced`/`quality`/`fast` speed-quality presets, Krea-2 8+3 two-stage (`denoise=0.3`), and Qwen-Image-2.1 step guidance (**6 steps** with 4-step Lightning LoRA for `t2i`/`edit`; **25 steps without LoRA** for clean `transparent` RGBA alpha).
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
        <td align="left">Frozen 57-symbol C-API (25 core + <code>qf_vae_*</code> decode/encode + audio VAE + cancel/progress/OOM callbacks + 4 optional <code>qf_enhance_*</code> symbols, <code>Engine &gt;= 0.0.27</code>), HTTPS/SHA-256 manual installer, RAII handles</td>
      </tr>
      <tr>
        <td align="left"><b>L1</b></td>
        <td align="left"><code>quantfunc.core</code></td>
        <td align="left"><code>SolConfig</code>, <code>EngineConfig</code>, <code>RuntimeOverrides</code>, <code>clear_api_key</code>, LoRA &amp; checkpoint converters, <code>@register_model</code></td>
      </tr>
      <tr>
        <td align="left"><b>L2</b></td>
        <td align="left"><code>quantfunc.models</code></td>
        <td align="left"><code>QuantFuncBaseTransformer</code> + all 13 model families (MiniMax-H3, MiniMax-H3-Image, MOSS-Image, LTX-2.5, Krea-2, Qwen-Image-2.1, Qwen-Image 60L, Wan 2.2, FLUX.2, FLUX.3, Ideogram 4.6 dev, Z-Image, FIBO 2.0) + universal <code>QuantFuncVAE</code> (<code>load_vae</code>) &amp; <code>QuantFuncMiniMaxH3VideoVAE</code></td>
      </tr>
      <tr>
        <td align="left"><b>L3</b></td>
        <td align="left"><code>quantfunc.accelerate</code>, <code>quantfunc.sampling</code>, <code>quantfunc.enhance</code></td>
        <td align="left">Instance hooks, <code>request_scope</code>, <code>FlowMatchResMultistepScheduler</code>, <code>FlowMatchLCMScheduler</code>, <code>apply_image_cas</code>, <code>MultiStageRunner</code>, model-agnostic native region detection/refinement (<code>FaceRefineConfig</code>, <code>detect_face_tracks</code>, <code>refine_regions</code>) &amp; progressive AV handoff (<code>solve_progressive_sigmas</code>, <code>progressive_handoff_av</code>)</td>
      </tr>
      <tr>
        <td align="left"><b>L4</b></td>
        <td align="left"><code>quantfunc.pipelines</code>, <code>quantfunc.cli</code></td>
        <td align="left">Pipeline loaders (<code>face_refine</code> across all 14 pipelines), FP32 2D/3D <code>MiniMaxH3NeuralLatentUpscaler</code> (<code>SHARPNESS_DEFAULT=1</code>), H3 4-step zero-restart progressive handoff, <code>export_av_mp4</code>, <code>ServingPipeline</code>, <code>http_server</code>, <code>quantfunc</code> CLI</td>
      </tr>
    </tbody>
  </table>

  **CLI:** `quantfunc doctor` · `update` · `install-engine` · `update-engine` · `convert-lora` · `convert-checkpoint` · `estimate-vram` · `render` · `serve` · `auth set-key / status / clear-key`

  **Examples ([`examples/`](examples/)):** [`krea2_t2i.py`](examples/krea2_t2i.py) · [`krea2_t2i_two_stage.py`](examples/krea2_t2i_two_stage.py) · [`qwen_image21_t2i.py`](examples/qwen_image21_t2i.py) · [`qwen_image21_transparent.py`](examples/qwen_image21_transparent.py) · [`qwen_image21_edit.py`](examples/qwen_image21_edit.py) · [`ltx25_t2v_two_stage.py`](examples/ltx25_t2v_two_stage.py) · [`minimax_h3_fl2va.py`](examples/minimax_h3_fl2va.py) · [`minimax_h3_fl2va_two_stage.py`](examples/minimax_h3_fl2va_two_stage.py) · [`minimax_h3_ref2va.py`](examples/minimax_h3_ref2va.py) · [`minimax_h3_ref2va_two_stage.py`](examples/minimax_h3_ref2va_two_stage.py) · [`minimax_h3_image_t2i.py`](examples/minimax_h3_image_t2i.py) · [`moss_image_t2i.py`](examples/moss_image_t2i.py) · [`ideogram46_t2i.py`](examples/ideogram46_t2i.py) · [`zimage_t2i.py`](examples/zimage_t2i.py) · [`fibo2_t2i.py`](examples/fibo2_t2i.py) · [`fibo2_edit_turbo.py`](examples/fibo2_edit_turbo.py) · [`custom_multi_stage.py`](examples/custom_multi_stage.py) · [`12_http_fastapi_server.py`](examples/12_http_fastapi_server.py)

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
      <td align="left"><b>Manual engine install / update</b></td>
      <td align="left">Explicit CLI only (HTTPS + SHA-256)</td>
      <td align="left">Zero silent downloads on <code>import quantfunc</code>, <code>load_lib()</code>, or <code>from_pretrained()</code>; run <code>quantfunc update</code> explicitly (<code>QF_AUTO_UPDATE=0</code> retained as deprecated no-op; override with <code>QF_NATIVE_SO_PATH</code>).</td>
    </tr>
  </tbody>
</table>

Full network policy: [`docs/NETWORK.md`](docs/NETWORK.md) · SDK source: **Apache-2.0** ([`LICENSE`](LICENSE)) · Native engine: [QuantFunc Terms](https://www.quantfunc.com/terms) · [Privacy](https://www.quantfunc.com/privacy) · Security: [`SECURITY.md`](SECURITY.md) · Agent skill: [`skills/quantfunc/SKILL.md`](skills/quantfunc/SKILL.md)

### Third-Party Model Licenses & Non-Affiliation Notice

- **Inference Code Only — No Restricted Weights Distributed:** This SDK provides local inference and CUDA acceleration interface code only; it does **not** include, host, or distribute restricted third-party model weights.
- **Upstream Model Licenses (Including Ideogram 4.6 dev):** Third-party model weights — including but not limited to **Ideogram 4.6 dev**, **FLUX.2**, **FLUX.3**, **Qwen-Image / Qwen-Image-Edit**, **Wan 2.2**, **MiniMax-H3**, **FIBO 2.0**, **Z-Image**, and **LTX-2.5** — must be obtained independently by users in accordance with each upstream provider's official license terms. In particular, **Ideogram 4.6 dev** weights are governed by the **`Ideogram 4.6 Non-Commercial License`**; commercial use requires separate authorization from **Ideogram AI, Inc.**
- **Non-Affiliation:** This SDK and QuantFunc are independent projects and are **not** affiliated with, endorsed by, or sponsored by any of the above third-party model providers (including **Ideogram AI, Inc.**). All third-party product names, model names, and trademarks belong to their respective owners.

---

## Recent Updates

Full bilingual release history: [`CHANGELOG.md`](CHANGELOG.md).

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
