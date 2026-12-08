<div align="center" style="margin-top: 32px;">
  <img src="https://raw.githubusercontent.com/QuantFunc/ComfyUI-QuantFunc/main/assets/logo.webp" width="300" alt="QuantFunc Logo">
</div>

<p align="center">
  <strong>最快 1–3 行无缝接入的 PyTorch &amp; Diffusers CUDA 加速 SDK —— 最高 2.86× 加速、4.5× 显存压缩，6 GB 以上显存即可运行</strong>
</p>

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <strong>简体中文</strong>
</p>

<p align="center">
  🌐 <a href="https://www.quantfunc.com/">官网</a> &nbsp;|&nbsp;
  🤗 <a href="https://huggingface.co/QuantFunc">Hugging Face</a> &nbsp;|&nbsp;
  🤖 <a href="https://www.modelscope.cn/profile/QuantFunc">ModelScope</a> &nbsp;|&nbsp;
  💬 <a href="#wechat">微信群</a> &nbsp;|&nbsp;
  🎮 <a href="https://discord.gg/jCp9TpFWcn">Discord</a>
</p>

<p align="center">
  <a href="#核心亮点">核心亮点</a> &nbsp;·&nbsp;
  <a href="#性能基准对比-diffusers--comfyui">性能基准</a> &nbsp;·&nbsp;
  <a href="#画质与音视频实测">画质实测</a> &nbsp;·&nbsp;
  <a href="#快速上手">快速上手</a> &nbsp;·&nbsp;
  <a href="#安装指南">安装指南</a> &nbsp;·&nbsp;
  <a href="#进阶用法与线上服务">进阶用法</a> &nbsp;·&nbsp;
  <a href="#网络离线策略与用户条款">离线与条款</a> &nbsp;·&nbsp;
  <a href="CHANGELOG.md">更新日志</a>
</p>

---

# QuantFunc Python SDK

## 核心亮点

面向 `torch` 与 `diffusers`（覆盖 **6 大模型家族**：**MiniMax-H3**、**LTX-2.5**、**Krea-2**、**Qwen-Image-2.1**、**MOSS-Image**、**MiniMax-H3-Image**）的分层式（`L0 -> L4`）无缝 Python 加速运行时，由 **QuantFunc PC Engine `0.0.25`** 原生驱动，覆盖 **SM75 / SM86 / SM89 / SM120**（Linux & Windows，CUDA 12/13）。

- **旗舰 `QuantFunc INT4` + 全系 `>=6 GB` 零 OOM 与 LoRA 分块流式卸载：** 纯 Python Wheel（`py3-none-any`），1–3 行代码接入 `AutoQuantFuncTransformer`（`enable_offload(pipe, mode="low_vram")` + 同步宿主 OOM 回收 + `UserLoRABank` 分块流式卸载且 **`max_abs=0.0`**；实测 `5.5 GiB` 可用显存下 `MiniMax-H3 INT8 + LoRA + 24L Sol 原生 VAE` 零 OOM，RTX 5060 Ti 8 GiB **`11/11`** 端到端通过）。MiniMax-H3 较 Diffusers 快 **`2.10×–2.86×`**、显存压降 **`4.5×`** 至 `14.6 GiB`，**在 RTX 50 系（Blackwell / SM120）显卡上 `INT4` 性能与原生 `NVFP4` 持平甚至更快**（GEMM `1,008` vs ComfyUI `NVFP4` `1,003 TFLOPS`，MiniMax-H3 端到端 `3.13 s` vs `4.06 s`），横扫 **17/17 GEMM** 与 **48/48 注意力**（较 ComfyUI `INT8` 快至 **`1.75×`**、较 SDPA **`5.33×`**，Blackwell 达 **`1,065 TFLOPS`**）。
- **6 大模型家族 + `Engine 0.0.25` 无损加速与 R7 LTX-2.5 音频 `INT8` 保护：** 零转换直接加载官方 `INT8 ConvRot` / `A8W4` / `NVFP4` 权重，较 Diffusers 提速 **`1.50×–1.91×`** 且全面快于 Stock ComfyUI（`INT8`/`A8W4` **`1.09×–1.78×`**，SM120 `NVFP4` **`1.32×–4.26×`**，最高省 **`11.0 GiB`** 显存）；新增 **`MOSS-Image`**（`load_moss_image_pipeline`，`1x–4x` 动态通道识别，SM89 对比 Stock ComfyUI `1.20×`/`1.29×`）与 **`MiniMax-H3-Image`**（`load_minimax_h3_image_pipeline`，PDD 锚点曲线，SM89 对比 Stock ComfyUI `1.11×`/`1.24×`），并在默认 `attention_backend="auto"` 下保护 LTX-2.5 音频交叉注意力（`97f` 人声 `xa rel_l2` 误差 vs FP16 参考较 R7 前 `auto` 在 SM89/SM120/SM75 分别下降 **`−65.6%`**、**`−30.1%`**、**`−28.7%`**，121 帧延迟维持 **`−1.13%..+0.47%`** 对等）。
- **原生 C++ 四平台 H3 视频与图像 VAE（`QuantFuncMiniMaxH3VideoVAE`）：** 支持可选 11 符号原生 C-API 路由（`QF_VAE_BACKEND=auto|native|python` + 自动回退 PyTorch），`acceptance_merged_4sm` 四平台实测：对比同架构未分块 Python 基线（124 帧 `768×768`），**24L Sol INT8** 提速 **`1.31×–6.24×`**（**`52.47–54.83 dB`** PSNR）、**原生 36L `ViT3D`** 提速 **`1.07×–1.33×`**（**`52.72–55.75 dB`** PSNR、默认 `16×16` 分块**峰值显存降低 `1.95×–2.15×`**）；**MiniMax-H3-Image 24L `ViT2D`**（`minimax_h3_image_vae_fp16.safetensors`，`1024×1024`）达 **`54.77–71.5 dB`** PSNR 且峰值显存较 Python 降低 **`14.4%–19.0%`**（SM120 `−14.39%`..SM75 `−18.96%`），另有独立的 **`PH3-Image`（`36L PH3-ViT`）** 架构支持，并实现精确 **`unload -> 0 -> reload`**（**`max_abs=0.0`**）。
- **生产级在线服务、协作式取消与离线优先：** 无侵入 `attach_session_hooks`、对齐 ComfyUI 的 `FlowMatchResMultistepScheduler` 与 `FlowMatchLCMScheduler`、`1.8 ms` LoRA 热切换与 `preflight_lora`、协作式取消（`CancelledError` / `qf_set_cancel_cb`，Plan B A10G `768p` **`0.271 s`**；早先 RC **`0.269 s`**）、`MultiStageRunner`（`MiniMaxH3NeuralLatentUpscaler` + Luma-Coring `apply_image_cas` + `export_av_mp4`）与线程安全 `ServingPipeline` / `quantfunc serve`（`~0.19 s` 冷启动、`0.54–1.49 s` NVMe 加载）。官方格式权重**全程 100% 离线、无需 API Key**。

---

## 性能基准（对比 Diffusers & ComfyUI）

### 1. MiniMax-H3 FL2VA 四平台端到端延迟与峰值显存

> **核心结论 —— 较 HuggingFace Diffusers 快至 `2.86×`、显存直降 `4.5×`：**
> **QuantFunc INT4** 在每代显卡均以 **`13.8–14.6 GiB`** 全量驻留运行（较 Diffusers 快 `2.10×–2.86×`）；官方 `INT8`、`A8W4` 与 `NVFP4` 同样全平台领先 Diffusers（`1.50×–1.91×`）与 Stock ComfyUI。

<p align="center">
  <img src="assets/fig_4sm_h3_sdk_vs_diffusers.png" width="100%" alt="QuantFunc Python SDK vs HuggingFace Diffusers and Stock ComfyUI across 4 GPU Platforms">
</p>

4 代 GPU 同口径 `640×640`、73 帧、4 步 DiT 实测（`diffusers 0.44.0.dev0` 33.12B BF16/FP16：16–48 GB 启用 `group_offload`，96 GB SM120 为 65.2 GiB 全驻留；`cudaMemGetInfo` 峰值显存）：

<table width="100%">
  <thead>
    <tr>
      <th align="left" width="180">平台</th>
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
      <td align="right">125.8 s<br><i>(6.9 G 卸载)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{44.0\textsf{ s} \cdot 2.86\times}}$<br><i>(13.9 G 全驻留)</i></td>
      <td align="right">637.6 s<br><i>(14.4 G)</i></td>
      <td align="right"><b>67.0 s · 1.88×</b> / <b>67.0 s · 1.88×</b><br><i>(14.6 G)</i></td>
      <td align="right">—</td>
    </tr>
    <tr>
      <td align="left"><b>SM86 · NVIDIA A10</b> (24 GB)</td>
      <td align="right">35.01 s<br><i>(7.0 G 卸载)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{15.47\textsf{ s} \cdot 2.26\times}}$<br><i>(13.8 G 全驻留)</i></td>
      <td align="right">24.13 s<br><i>(21.5 G)</i></td>
      <td align="right"><b>22.90 s · 1.53×</b> / <b>22.83 s · 1.53×</b><br><i>(22.1 / 21.9 G)</i></td>
      <td align="right">—</td>
    </tr>
    <tr>
      <td align="left"><b>SM89 · NVIDIA L40S</b> (48 GB)</td>
      <td align="right">14.63 s<br><i>(7.2 G 卸载)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{5.38\textsf{ s} \cdot 2.72\times}}$<br><i>(14.1 G 全驻留)</i></td>
      <td align="right">7.74 s<br><i>(21.7 G)</i></td>
      <td align="right"><b>7.76 s · 1.89×</b> / <b>7.80 s · 1.88×</b><br><i>(26.3 / 21.7 G)</i></td>
      <td align="right">—</td>
    </tr>
    <tr>
      <td align="left"><b>SM120 · RTX PRO 6000</b> (96 GB)</td>
      <td align="right">6.58 s<br><i>(65.2 G 全驻留)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{3.13\textsf{ s} \cdot 2.10\times}}$<br><i>(14.6 G · <b>省 4.5×</b>)</i></td>
      <td align="right">4.50 s<br><i>(21.9 G)</i></td>
      <td align="right"><b>4.33 s · 1.52×</b> / <b>4.39 s · 1.50×</b><br><i>(25.2 / 20.8 G)</i></td>
      <td align="right"><b>3.45 s · 1.91×</b><br><i>(17.1 G · <b>省 3.8×</b>)</i></td>
    </tr>
  </tbody>
</table>

*加速比相对 Diffusers。SM75（T4）上 Stock ComfyUI 回退 FP32 + 128 层 CPU 卸载（`637.6 s`），而 QuantFunc 原生运行 SM75 FP16 + INT4/INT8 Tensor Core。*

### 2. 四大模型全格式端到端对比 Stock ComfyUI（`QuantFunc INT4` & 官方 `INT8` / `A8W4` / `NVFP4`）

> **核心结论 —— 全模型全格式端到端更快、显存直降最高 `13.5 GiB`：**
> **QuantFunc INT4** 对比 Stock ComfyUI `INT8 ConvRot` 全线快 **`1.09×–1.74×`** 且显存直降最高 **`13.5 GiB`**（LTX-2.5 `16.6` vs `30.1 GiB`、Krea-2 `10.4` vs `19.4 GiB`、MiniMax-H3 `15.8` vs `23.0 GiB`）。直接跑官方 `INT8 ConvRot`、`A8W4` 与 `NVFP4` 权重亦 4/4 胜出（`INT8`/`A8W4` **`1.09×–1.66×`**，`NVFP4` **`1.32×–4.26×`**，最高省 **`11.0 GiB`**），且 100% 全离线、无需 API Key。

**RTX PRO 6000 Blackwell (SM120)** 同种子、同提示词、同潜空间与同 LoRA 4 步 DiT 稳态实测：

<table width="100%">
  <thead>
    <tr>
      <th align="left" width="180">模型 <i>(测试规格)</i></th>
      <th align="right" width="185"><b>QF <code>INT4</code></b><br><i>(对比 ComfyUI <code>INT8</code>)</i></th>
      <th align="right" width="210">官方 <code>INT8</code><br><i>(QF vs ComfyUI)</i></th>
      <th align="right" width="210">官方 <code>A8W4</code><br><i>(QF vs ComfyUI)</i></th>
      <th align="right" width="215">官方 <code>NVFP4</code> · SM120<br><i>(QF vs ComfyUI)</i></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left"><b>LTX-2.5 22B AV</b><br><i>(768×512, 49 帧)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.83\textsf{ s} \cdot 1.43\times}}$<br><i>(16.6 G · <b>省 13.5 G</b>)</i></td>
      <td align="right"><b>0.75 s</b> vs 1.18 s (<b>1.59×</b>)<br><i>(22.2 vs 30.1 G · <b>省 7.9 G</b>)</i></td>
      <td align="right"><b>0.79 s</b> vs 1.30 s (<b>1.66×</b>)<br><i>(22.2 vs 33.1 G · 30.8 dB)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.57\textsf{ s} \cdot 4.26\times}}$ <i>(vs 2.44 s)</i><br><i>(13.4 vs 24.4 G · <b>省 11.0 G</b>)</i></td>
    </tr>
    <tr>
      <td align="left"><b>Krea-2 Turbo</b><br><i>(1024×1024)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.64\textsf{ s} \cdot 1.58\times}}$<br><i>(10.4 G · <b>省 9.0 G</b>)</i></td>
      <td align="right"><b>0.72 s</b> vs 1.01 s (<b>1.40×</b>)<br><i>(14.9 vs 19.4 G · <b>省 4.5 G</b>)</i></td>
      <td align="right"><b>0.77 s</b> vs 1.06 s (<b>1.38×</b>)<br><i>(14.9 vs 22.7 G · <b>省 7.8 G</b>)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.52\textsf{ s} \cdot 1.63\times}}$ <i>(vs 0.84 s)</i><br><i>(9.7 vs 17.7 G · <b>+1.8 dB</b>)</i></td>
    </tr>
    <tr>
      <td align="left"><b>Qwen-Image-2.1</b><br><i>(1024² + LoRA)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.49\textsf{ s} \cdot 1.09\times}}$<br><i>(6.4 G · <b>省 1.7 G</b>)</i></td>
      <td align="right"><b>0.49 s</b> vs 0.53 s (<b>1.09×</b>)<br><i>(8.9 vs 8.1 G)</i></td>
      <td align="right"><b>0.52 s</b> vs 0.59 s (<b>1.12×</b>)<br><i>(8.8 vs 13.3 G · <b>省 4.5 G</b>)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.35\textsf{ s} \cdot 1.39\times}}$ <i>(vs 0.48 s)</i><br><i>(6.1 vs 10.4 G · <b>+1.3 dB</b>)</i></td>
    </tr>
    <tr>
      <td align="left"><b>MiniMax-H3 FL2VA</b><br><i>(640², 124 帧)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{5.21\textsf{ s} \cdot 1.74\times}}$<br><i>(15.8 G · <b>省 7.2 G</b>)</i></td>
      <td align="right"><b>7.75 s</b> vs 9.06 s (<b>1.17×</b>)<br><i>(27.8 dB / 0.839 SSIM)</i></td>
      <td align="right"><b>7.78 s</b> vs 9.40 s (<b>1.21×</b>)<br><i>(21.8 vs 21.9 dB)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{6.34\textsf{ s} \cdot 1.32\times}}$ <i>(vs 8.36 s)</i><br><i>(<b>+1.64 dB</b> · 清晰配乐)</i></td>
    </tr>
  </tbody>
</table>

- **跨代官方权重全胜（SM89 · L40S，4/4 模型）：** **LTX-2.5 22B AV** `INT8` **1.44 s vs 2.56 s（`1.78×`）** · **Qwen-Image-2.1** `INT8` **0.80 s vs 1.13 s（`1.42×`）**、`A8W4` **0.85 s vs 0.88 s（`1.03×`）** · **Krea-2 Turbo** `INT8` **1.31 s vs 1.75 s（`1.33×`）**。
- **MiniMax-H3 原生 C++ 四平台视频与图像 VAE（`QuantFuncMiniMaxH3VideoVAE`）：** 零 API Key 全离线加载并支持原生 C-API 路由（`QF_VAE_BACKEND=auto|native|python` + 自动回退 PyTorch），`acceptance_merged_4sm` 四平台实测：对比同架构未分块 Python 基线（124 帧 `768×768`），**24L Sol `INT8 ConvRot`** 提速 **`1.31×–6.24×`**（**`52.47–54.83 dB`** PSNR）、**原生 36L `ViT3D`** 提速 **`1.07×–1.33×`**（**`52.72–55.75 dB`** PSNR、默认 `16×16` 分块**峰值显存少 `1.95×–2.15×`**）；**MiniMax-H3-Image 24L `ViT2D`**（`minimax_h3_image_vae_fp16.safetensors`，`1024×1024`）达 **`54.77–71.5 dB`** PSNR 且峰值显存较 Python 降低 **`14.4%–19.0%`**（SM120 `−14.39%`..SM75 `−18.96%`），另有独立的 **`PH3-Image`（`36L PH3-ViT`）** 架构支持，并实现精确 **`unload -> 0 -> reload`**（**`max_abs=0.0`**）；可通过 `load_minimax_h3_pipeline(..., vae_path=...)` 或 `load_minimax_h3_image_pipeline(..., vae_path=...)` 一行接入。
- **6 GB 以上低显存流式实测（`enable_offload(mode="low_vram")`，SM75 T4 / SM86 A10）：** **Qwen-Image-2.1 `A8W4`** 仅 **`2.19–2.29 GiB`** · **Krea-2 `INT8`** 仅 **`2.97–3.03 GiB`** · **LTX-2.5 22B AV（含 96 层 Connectors）`INT8`** 仅 **`3.49–3.61 GiB`**；`AutoQuantFuncTransformer.from_pretrained()` 已实测 12/12 全自动识别并零 API Key 全离线前向通过。

### 3. 四平台量化 GEMM（`17 / 17` 全胜）与量化注意力（`48 / 48` 全胜）

> **核心结论 —— 全平台跨格式核函数压制：**
> **17/17 GEMM 全胜**（`QuantFunc INT4 r128` **`1.30×–1.43×` / `1,008 TFLOPS`**，原生 SM120 `NVFP4` **`1.36×` / `1,421 TFLOPS`**）与 **48/48 注意力全胜**（`i4` **`1,065 TFLOPS`**，`i4xi8` **`1.35×–1.55×` 且 L2 `<= 0.98%`**，`i8` **`1.05×–1.24×` 且 L2 `0.25%–0.71%`**）。

<p align="center">
  <img src="assets/fig_4sm_gemm_vs_comfyui.png" width="100%" alt="4-Platform Quantized GEMM Benchmark vs Stock ComfyUI">
</p>

<table width="100%">
  <thead>
    <tr>
      <th align="left" width="185">GPU 平台</th>
      <th align="right" width="185">ComfyUI <code>INT8</code></th>
      <th align="right" width="170"><b>QF <code>INT4 (r128)</code></b></th>
      <th align="right" width="145">QF <code>INT8</code></th>
      <th align="right" width="170">QF <code>A8W4</code> <i>(混合 / 非对称)</i></th>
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
      <th align="left" width="180">平台</th>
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

## 画质与音视频实测

> **核心结论 —— 完整 124 帧 360° 动态音视频，速度与保真兼得：**
> **QuantFunc INT4** 以 **`5.21 s`（快 `1.74×`）**与 **`15.8 GiB`** 输出流畅运镜与清晰配乐（`20.9 dB`；稠密 `21.8 dB`）。官方权重上 `INT8` 达 **`27.8 dB`**、`A8W4` 持平、SM120 `NVFP4` 高 **`+1.64 dB`** 且音频清晰。

<p align="center">
  <img src="assets/fig_h3_visual_comparison.png" width="100%" alt="MiniMax-H3 FL2VA Real 360-Degree Orbit Visual Fidelity Comparison across Quantization Formats">
</p>

RTX PRO 6000 实测完整 360° 环绕 MiniMax-H3 FL2VA（`640×640`、124 帧 / 5.2 s、4 步；上行 = 第 62 帧 180° 背面，下行 = 第 93 帧 270° 转身）。

---

## 快速上手

```python
import torch
from diffusers import Krea2Pipeline
from quantfunc import AutoQuantFuncTransformer, attach_session_hooks, enable_offload

# 自动识别架构（MiniMax-H3 / MiniMax-H3-Image / MOSS-Image / LTX-2.5 / Krea-2 / Qwen-Image-2.1）
# 与格式（QuantFunc INT4、官方 INT8 ConvRot、A8W4 或 SM120 NVFP4）
transformer = AutoQuantFuncTransformer.from_pretrained(
    "/path/to/krea2_turbo_int8_convrot.safetensors",  # 100% 全离线，无需 API Key
    torch_dtype=torch.bfloat16,
)
pipe = Krea2Pipeline.from_pretrained("krea/krea-2", transformer=transformer, torch_dtype=torch.bfloat16)
attach_session_hooks(pipe)
enable_offload(pipe, mode="low_vram")  # 6 GB 以上显存显卡即可流畅运行

pipe("a cinematic mountain sunrise", num_inference_steps=8).images[0].save("krea2.png")
```

<details>
<summary><strong>LTX-2.5 AV 与线上服务（`ServingPipeline`）示例</strong></summary>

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

# 线程安全在线服务 + 1.8 ms LoRA 热切换
server = ServingPipeline(pipe, lora_registry={"style": "/srv/loras/style.safetensors"}, allowed_lora_roots=["/srv/loras"], sticky_loras=True)
out = server.generate("ocean waves at sunset", overrides={"loras": [{"name": "style", "scale": 0.8}], "sol": "balanced"}, num_frames=121, num_inference_steps=20)
```

</details>

---

## 安装指南

```bash
pip install "quantfunc[all] @ git+https://github.com/QuantFunc/Quantfunc-Python-SDK.git"
# 按需安装可选分组：[diffusers]、[transformers]、[hf]、[modelscope]、[video]、[serve]、[vae-fast]
quantfunc install-engine   # 预下载经 SHA-256 校验的 Engine 0.0.25 至 ~/.cache/quantfunc/engine/
quantfunc doctor           # 可选：`quantfunc auth set-key`（仅首次加载 QuantFunc INT4 拉取 metadata 需要）
```

**引擎自动安装器与缓存路径：** `load_lib()` / `quantfunc install-engine` / `quantfunc update-engine` 按 `version.json` 的 `sdk`/`sdk-12` 键自动拉取 CUDA 12/13 原生引擎（`0.0.25`）并校验 SHA-256，仅写入用户可写缓存目录（绝不写入 `site-packages`）：
- **Linux：** `~/.cache/quantfunc/engine/`（若设置 `XDG_CACHE_HOME` 则为 `$XDG_CACHE_HOME/quantfunc/engine/`）
- **Windows：** `%LOCALAPPDATA%\quantfunc\engine\`
- **路径覆写与离线隔离：** 可通过 `QF_ENGINE_DIR`、`QF_NATIVE_SO_PATH`、`auto_install=False`、`QF_AUTO_UPDATE=0` 或 `.dev_lib_lock` 覆写路径或彻底关闭自动更新。

**环境要求：** CUDA 12/13、`torch>=2.4`、**6 GB 以上显存** NVIDIA SM75 / SM86 / SM89 / SM120（Linux 或 Windows）。

---

## 进阶用法与线上服务

- **毫秒级 LoRA 热切换（`1.8 ms`）、预检与分块流式卸载：** `transformer.preflight_lora("style.safetensors")` 可无崩溃预检家族/主干兼容性；`transformer.set_loras([("style.safetensors", 0.7)])` · `transformer.unload_loras()`（自动转换 Kohya / PEFT / BFL）配合低显存场景下的 `UserLoRABank` 分块流式卸载（对比融合权重 **`max_abs=0.0`**；`5.5 GiB` 可用显存零 OOM 及 RTX 5060 Ti 8 GiB `11/11` 通过）与同步宿主 OOM 回收（`qf_set_host_oom_reclaim_cb`）。
- **MOSS-Image 与 MiniMax-H3-Image（要求 `Engine >= 0.0.25`）：** 使用 `load_moss_image_pipeline(..., vae_path=...)`（`QuantFuncMOSSImageTransformer2DModel`，支持 `1x–4x` 动态通道识别、`ref_latents_method` 白名单、`rope_options` 与 `context_attention_bias`）与 `load_minimax_h3_image_pipeline(..., vae_path=...)`（`QuantFuncMiniMaxH3ImageTransformer2DModel`，支持 PDD `build_h3_image_sigmas`、奇数尺寸潜空间对齐、多图编辑及原生/回退 24L `ViT2D` 与独立 `36L PH3-ViT` VAE）。
- **MiniMax-H3 两阶段高清音视频与原生 C++ 四平台 VAE（`QuantFuncMiniMaxH3VideoVAE` + `LBH 2D v1` + Flex + Luma-Coring CAS + `export_av_mp4`）：** 在 `load_minimax_h3_pipeline(..., vae_path="/path/to/minimax_h3_sol_vae_int8_convrot.safetensors")` 一行接入（或独立调用 `QuantFuncMiniMaxH3VideoVAE.from_pretrained(..., backend="auto"|"native"|"python")` / `detect_minimax_h3_vae_checkpoint(...)`），全离线支持 24L Sol `INT8 ConvRot`（对比同架构 Python **`1.31×–6.24×`**、**`52.47–54.83 dB`**）/ 原生 36L `ViT3D`（对比同架构未分块 Python **`1.07×–1.33×`**、**`52.72–55.75 dB`**、**峰值显存少 `1.95×–2.15×`**）/ MiniMax-H3-Image 24L `ViT2D`（**`54.77–71.5 dB`**、**峰值显存降 `14.4%–19.0%`**）/ 独立 `36L PH3-ViT` 及 FP16/BF16 解码并支持 `unload -> 0 -> reload`（`max_abs=0.0`）；无缝配合纯潜空间 2D 神经超分 `MiniMaxH3NeuralLatentUpscaler`（`LBH-123-AI/Minimax_h3_latent_Upscaler` Apache-2.0 权重，`sharpness=1..6`，回退 `nearest-exact` / `bislerp`）、6–10 步 Flex 调度（`build_h3_flex_sigmas`、`two_stage_sharp` 搭配 `FlowMatchLCMScheduler` / `sampler="lcm"`）、`resolve_video_resolution`、`encode_h3_image_latent`、`audio_ref_step_gating` / `--audio-cond-noise-aug`、解码后 Luma-Coring `apply_image_cas`，并通过 `export_av_mp4` 原生封装保留 32 kHz / 24 kHz 原生音频的 `H.264 + AAC` MP4。
- **协作式推理取消（`CancelledError` / `qf_set_cancel_cb`）：** 通过 `quantfunc.native.set_cancel_callback(lib, fn)` 注册取消回调（`has_cancel_callback_api(lib)`），可在原生 C++ 推理步间毫秒级中断（Plan B A10G `768p` 步中取消冒烟 **`0.271 s`**；早先 RC **`0.269 s`**）并抛出 `quantfunc.CancelledError`（`QF_ERR_CANCELLED`），同时 100% 兼容旧版 25/37 符号引擎。
- **LTX-2.5、Krea-2 与 Qwen-Image-2.1 配方：** LTX-2.5 在 `attention_backend="auto"` 下启用 R7 音频 `INT8` 保护（`97f` 人声 `xa rel_l2` 误差在 SM89/SM120/SM75 降 **`−65.6%`** / **`−30.1%`** / **`−28.7%`**），配合确定性调度器守卫（`LTX25_STAGE1_DISTILLED_SIGMAS` / `LTX25_STAGE2_SIGMAS` `(0.85, 0.725, 0.4219, 0.0)`）、`SolConfig.from_profile`（`off`/`balanced`/`quality`/`fast`、短步数 `plan_interval=1`）、扩展 `int8` 注意力后端兼容别名归一化、Krea-2 8+3 两阶段（`denoise=0.3`、`nearest-exact`），以及 Qwen-Image-2.1 步数说明（`t2i`/`edit` 配 4 步 Lightning LoRA 默认 **6 步**；`transparent` 透明图 **25 步且不挂接 Lightning LoRA** 以保证 Alpha 边缘纯净）。
- **HTTP 服务与 Agent Skill：** `quantfunc serve` / `quantfunc render` / `quantfunc auth clear-key`、共享 `quantfunc.pipelines.http_server`（`GET /health`、`GET /v1/status`、`POST /v1/generate`，缺失 FastAPI/Uvicorn 时自动回退 stdlib 服务；[`examples/12_http_fastapi_server.py`](examples/12_http_fastapi_server.py)）以及开发者/Agent 指南 [`skills/quantfunc/SKILL.md`](skills/quantfunc/SKILL.md)。
- <details><summary><strong>分层架构（`L0 -> L4`）、CLI 命令与全部可运行示例</strong></summary>

  <table width="100%">
    <thead>
      <tr>
        <th align="left" width="100">层级</th>
        <th align="left" width="260">模块包</th>
        <th align="left" width="640">职责</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td align="left"><b>L0</b></td>
        <td align="left"><code>quantfunc.native</code></td>
        <td align="left">冻结 25 符号 C-API + 可选 <code>qf_vae_*</code> 与 <code>qf_set_cancel_cb</code>（<code>CancelledError</code>）、HTTPS/SHA-256 安装器、RAII 句柄</td>
      </tr>
      <tr>
        <td align="left"><b>L1</b></td>
        <td align="left"><code>quantfunc.core</code></td>
        <td align="left"><code>SolConfig</code>、<code>EngineConfig</code>、<code>RuntimeOverrides</code>、<code>clear_api_key</code>、LoRA 转换器、<code>@register_model</code></td>
      </tr>
      <tr>
        <td align="left"><b>L2</b></td>
        <td align="left"><code>quantfunc.models</code></td>
        <td align="left"><code>QuantFuncBaseTransformer</code> 及 MiniMax-H3（DiT 与 <code>QuantFuncMiniMaxH3VideoVAE</code>）、MiniMax-H3-Image、MOSS-Image、LTX-2.5、Krea-2、Qwen-Image-2.1</td>
      </tr>
      <tr>
        <td align="left"><b>L3</b></td>
        <td align="left"><code>quantfunc.accelerate</code>, <code>quantfunc.sampling</code></td>
        <td align="left">实例级钩子、<code>request_scope</code>、<code>FlowMatchResMultistepScheduler</code>、<code>FlowMatchLCMScheduler</code>、<code>apply_image_cas</code>、<code>MultiStageRunner</code></td>
      </tr>
      <tr>
        <td align="left"><b>L4</b></td>
        <td align="left"><code>quantfunc.pipelines</code>, <code>quantfunc.cli</code></td>
        <td align="left">管线加载器、<code>MiniMaxH3NeuralLatentUpscaler</code>、<code>export_av_mp4</code>、<code>ServingPipeline</code>、<code>http_server</code>、<code>quantfunc</code> 命令行</td>
      </tr>
    </tbody>
  </table>

  **CLI：** `quantfunc doctor` · `install-engine` · `update-engine` · `convert-lora` · `estimate-vram` · `render` · `serve` · `auth set-key / status / clear-key`

  **示例（[`examples/`](examples/)）：** [`krea2_t2i.py`](examples/krea2_t2i.py) · [`krea2_t2i_two_stage.py`](examples/krea2_t2i_two_stage.py) · [`qwen_image21_t2i.py`](examples/qwen_image21_t2i.py) · [`qwen_image21_transparent.py`](examples/qwen_image21_transparent.py) · [`qwen_image21_edit.py`](examples/qwen_image21_edit.py) · [`ltx25_t2v_two_stage.py`](examples/ltx25_t2v_two_stage.py) · [`minimax_h3_fl2va.py`](examples/minimax_h3_fl2va.py) · [`minimax_h3_fl2va_two_stage.py`](examples/minimax_h3_fl2va_two_stage.py) · [`minimax_h3_ref2va.py`](examples/minimax_h3_ref2va.py) · [`minimax_h3_ref2va_two_stage.py`](examples/minimax_h3_ref2va_two_stage.py) · [`minimax_h3_image_t2i.py`](examples/minimax_h3_image_t2i.py) · [`moss_image_t2i.py`](examples/moss_image_t2i.py) · [`custom_multi_stage.py`](examples/custom_multi_stage.py) · [`12_http_fastapi_server.py`](examples/12_http_fastapi_server.py)

</details>

---

## 网络、离线策略与用户条款

> **核心结论 —— 官方格式 100% 全离线，QuantFunc INT4 仅首次加载缓存一次 metadata：**
> 零遥测、零后台心跳、绝不上传提示词或生成媒体。

<table width="100%">
  <thead>
    <tr>
      <th align="left" width="270">使用场景</th>
      <th align="left" width="200">网络行为</th>
      <th align="left" width="530">详细说明</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left"><b>官方 <code>INT8 ConvRot</code> / <code>A8W4</code> / <code>NVFP4</code> 模型</b></td>
      <td align="left"><b>100% 全离线</b></td>
      <td align="left">运行期零网络请求、无需 API Key、无需下载 metadata。</td>
    </tr>
    <tr>
      <td align="left"><b>QuantFunc <code>INT4</code> 系列模型</b></td>
      <td align="left"><b>仅首次加载联网一次</b></td>
      <td align="left">首次加载一次性 HTTPS 缓存 metadata；后续全程 100% 离线、零心跳。</td>
    </tr>
    <tr>
      <td align="left"><b>引擎自动安装 / 更新</b></td>
      <td align="left">可选（HTTPS + SHA-256）</td>
      <td align="left"><code>import quantfunc</code> 零网络 I/O；传 <code>auto_install=False</code>、设 <code>QF_AUTO_UPDATE=0</code> 或放 <code>.dev_lib_lock</code> 可彻底关闭。</td>
    </tr>
  </tbody>
</table>

完整网络与离线策略：[`docs/NETWORK.md`](docs/NETWORK.md) · SDK 源码：**Apache-2.0**（[`LICENSE`](LICENSE)） · 原生引擎：QuantFunc 引擎使用条款 · 安全说明：[`SECURITY.md`](SECURITY.md) · Agent 技能文档：[`skills/quantfunc/SKILL.md`](skills/quantfunc/SKILL.md)

---

## 最近更新

完整双语更新历史见 [`CHANGELOG.md`](CHANGELOG.md)。

### SDK 0.1.4 · Engine 0.0.25

- **新增模型 —— `MOSS-Image` 与 `MiniMax-H3-Image`（要求 `Engine >= 0.0.25`）：** 新增 `QuantFuncMOSSImageTransformer2DModel` / `load_moss_image_pipeline`（`1x–4x` 动态通道识别、`ref_latents_method`、`rope_options`、`context_attention_bias`，SM89 对比 Stock ComfyUI `1.20×`/`1.29×`）与 `QuantFuncMiniMaxH3ImageTransformer2DModel` / `load_minimax_h3_image_pipeline`（PDD 锚点插值、奇数潜空间尺寸、多参考图编辑，SM89 对比 Stock ComfyUI `1.11×`/`1.24×`），同步补齐预设、CLI `render`/`serve` 支持及示例（[`moss_image_t2i.py`](examples/moss_image_t2i.py)、[`minimax_h3_image_t2i.py`](examples/minimax_h3_image_t2i.py)）。
- **原生 C++ 四平台 H3 视频与图像 VAE（`QuantFuncMiniMaxH3VideoVAE`）：** 新增可选 11 符号原生 C-API 路由（`QF_VAE_BACKEND=auto|native|python` + PyTorch 回退），`acceptance_merged_4sm` 四平台实测：对比同架构未分块 Python 基线（124 帧 `768×768`），**24L Sol INT8** 提速 **`1.31×–6.24×`**（`52.47–54.83 dB` PSNR）、**原生 36L `ViT3D`** 提速 **`1.07×–1.33×`**（`52.72–55.75 dB` PSNR、默认 `16×16` 分块**峰值显存降低 `1.95×–2.15×`**）；**MiniMax-H3-Image 24L `ViT2D`**（`minimax_h3_image_vae_fp16.safetensors`，`1024×1024`）达 **`54.77–71.5 dB`** PSNR 且峰值显存较 Python 降低 **`14.4%–19.0%`**（SM120 `−14.39%`、SM89 `−15.28%`、SM86 `−17.29%`、SM75 `−18.96%`）；另独立支持 **`PH3-Image`（`36L PH3-ViT`）**，并实现精确 `unload -> 0 -> reload`（`max_abs=0.0`）。
- **全系 `>=6 GB` 零 OOM、LoRA 分块流式卸载与协作式取消：** 新增同步宿主 OOM 回收（`qf_set_host_oom_reclaim_cb`）、`UserLoRABank` LoRA 分块流式卸载（`max_abs=0.0`；`5.5 GiB` 可用显存零 OOM 及 RTX 5060 Ti 8 GiB `11/11` 通过）、`preflight_lora` 预检、H3 `audio_ref_step_gating` / `audio_cond_noise_aug`、短步数 Sol `plan_interval=1`、Luma-Coring CAS 及 `CancelledError` / `qf_set_cancel_cb`（Plan B A10G `768p` **`0.271 s`**；早先 RC **`0.269 s`**）。
- **Engine `0.0.25` 无损加速与 R7 LTX-2.5 音频保护：** 默认 `attention_backend="auto"` 下保护 LTX-2.5 `INT8` 音频交叉注意力（`97f` 人声 `xa rel_l2` 分别下降 **`−65.6%`** SM89、**`−30.1%`** SM120、**`−28.7%`** SM75，121 帧延迟维持 **`−1.13%..+0.47%`** 对等）；完成 `sdk`/`sdk-12` `0.0.25` 清单与 `libcublasLt` sidecar 全链路校验。
- **ComfyUI 工作流对齐（`0.1.4` 基础）：** 新增 `MiniMaxH3NeuralLatentUpscaler`（LBH 2D v1）、6–10 步 Flex 调度、`FlowMatchLCMScheduler`（`sampler="lcm"`）、`bislerp` 插值、`apply_image_cas`、`resolve_video_resolution`、`encode_h3_image_latent`、`export_av_mp4`（H.264 + AAC）、`ensure_deterministic_scheduler` 加固、Krea-2 8+3（`denoise=0.3`）、`SolConfig.from_profile`（`first_steps_dense=1`）、扩展注意力别名归一化、`quantfunc serve`/`render`/`auth clear-key`、[`docs/NETWORK.md`](docs/NETWORK.md) 与 [`skills/quantfunc/SKILL.md`](skills/quantfunc/SKILL.md)。

### SDK 0.1.3 · Engine 0.0.24

- 全自动识别并原生四代 GPU 支持 ComfyUI 官方 `INT8 ConvRot`、`A8W4`（混合与非对称）与 SM120 `NVFP4`，覆盖 4 大模型系列（对比 Stock ComfyUI **`1.09×–4.26×`**、对比 Diffusers **`1.50×–2.86×`**、最高省 **`11.0 GiB`** 显存），**全程 100% 离线、无需 API Key**；通过 **6 GB+ 低显存流式实测**（`2.19–3.61 GiB`），新增中文文档 [`README_zh.md`](README_zh.md) 与 [`SECURITY.md`](SECURITY.md)。

---

## 社区与交流

[官网](https://www.quantfunc.com/) · [Hugging Face](https://huggingface.co/QuantFunc) · [ModelScope](https://www.modelscope.cn/profile/QuantFunc) · [Discord](https://discord.gg/jCp9TpFWcn) · [ComfyUI 插件](https://github.com/QuantFunc/ComfyUI-QuantFunc)

<div align="center" id="wechat">
  <img src="https://raw.githubusercontent.com/QuantFunc/ComfyUI-QuantFunc/main/assets/WeChat.jpg" width="220" alt="微信群">
</div>
