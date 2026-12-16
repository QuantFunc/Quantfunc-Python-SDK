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
  📖 <a href="https://www.quantfunc.com/docs/python-sdk">文档</a> &nbsp;|&nbsp;
  🔬 <a href="https://www.quantfunc.com/methodology">评测方法</a> &nbsp;|&nbsp;
  🧩 <a href="https://www.quantfunc.com/docs/comfyui">ComfyUI 插件</a> &nbsp;|&nbsp;
  🤗 <a href="https://huggingface.co/QuantFunc">Hugging Face</a> &nbsp;|&nbsp;
  🤖 <a href="https://www.modelscope.cn/profile/QuantFunc">ModelScope</a> &nbsp;|&nbsp;
  💬 <a href="#wechat">微信群</a> &nbsp;|&nbsp;
  🎮 <a href="https://discord.gg/jCp9TpFWcn">Discord</a>
</p>

<p align="center">
  <a href="#核心亮点">核心亮点</a> &nbsp;·&nbsp;
  <a href="#支持的模型与核心能力">支持模型 (13 + 5 超分)</a> &nbsp;·&nbsp;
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

面向 `torch` 与 `diffusers` 的原生 C++/CUDA 加速运行时（`L0 -> L4` 分层架构，纯 Python Wheel `py3-none-any`），由 **QuantFunc PC Engine `0.0.28`** 驱动，覆盖 **SM75 / SM86 / SM89 / SM120**（支持单卡与多卡并行，Linux & Windows，CUDA 12/13），**1–3 行代码接入 13 大原生扩散生成系列、5 大视频超分与 4K 放大模型、全 13/13 高速 VAE 与通用高速文本编码器（`FastClipEncoder`）**。

- **全格式极速推理：** `AutoQuantFuncTransformer` 1–3 行零转换加载 `QuantFunc INT4` 与官方 `INT8 ConvRot` / `A8W4` / `NVFP4` 权重 —— 较 Diffusers 快 **`1.50×–2.86×`**、较 Stock ComfyUI 快 **`1.09×–4.26×`**（SM75 T4 最高达 **`11.30×`**）；RTX 50 系（SM120）上 `QuantFunc INT4` 持平甚至反超原生 `NVFP4`（`1,008` vs `1,003 TFLOPS`，MiniMax-H3 `3.13 s` vs `4.06 s`），横扫 **17/17 GEMM** 与 **48/48 注意力**（较 ComfyUI `INT8` 快至 **`1.75×`**、较 SDPA **`5.33×`**，Blackwell 达 **`1,065 TFLOPS`**）。
- **低显存稳跑零 OOM：** 显存压降 **`4.5×`**（33B 驻留 **`14.6 GiB`**），`enable_offload(pipe, mode="low_vram")` 在 **`5.5 GiB`** 可用显存下零 OOM，RTX 5060 Ti 8 GB **`11/11`** 端到端通过。
- **全 13/13 `QuantFuncFastVAE` + 通用高速文本编码器（`FastClipEncoder` / `load_fast_clip`，全 4 代卡实测 `1.87×–29.41×`，Engine 0.0.28 新增）：** 一行接入全部 13/13 2D/3D/音频 VAE（**新增 LTX-2.5 完整 3-VAE 原生加速**：SM86 A10 实测 **`1.26×–1.43×`** 且峰值显存 `<= 5,632 MiB`，SM75/SM89/SM120 合并实测待最终实测补齐；轻量 H3 视频 VAE 解码提速 **`1.31×–6.24×`** [`52.47–54.83 dB`]，标准视频 VAE 峰值显存降 **`1.95×–2.15×`**）。**`FastClipEncoder`**（`load_fast_clip`）以 **7 套原生文本编码器架构**加速主流模型系列对应编码器（`Qwen3-4B/8B`、`Qwen3-VL-4B/8B/32B`、`Qwen2.5-VL-7B`、`Mistral-Small-3.1-24B`、`Llama-3-8B`、`Gemma-3-12B`、`Gemma-4-12B/31B`、`UMT5-XXL`；`Qwen3.5-9B` 暂未纳入 Phase 1 原生 Fast CLIP），覆盖全部 4 代 GPU 实测提速 **`1.87×–29.41×`**（`Gemma3-12B` 在 T4 仅 `881.2 ms` [`0-OOM`] 跑通而原生 OOM），支持 INT8 注意力、`NVFP4` / `INT8 ConvRot` / `A8W4`、可选稀疏注意力（`off` / `balanced` / `fast`）、6 GB+ 流式运行与离线转换 `quantfunc clip-convert`。
- **全 5 大视频超分与 4K 放大、4-SM 原生 `LatentResizer3D`、模块化多卡与 Face Refine v2：** 内置 **NVIDIA `Open-H3-Regenerate`**（`2K` / `2K-IC` / **原生 4K**，已通过 SM120/SM89/SM86 实测：SM120 **`1.74×`**、SM89 **`1.57×` 稳态 / `1.44×` 冷启**〔`115.97 s → 73.93 s`，`PSNR 25.78 dB`、`SSIM 0.8962`、`LPIPS 0.054`（48 GB 2-tile VAE 解码），6 GB 压测 `4.78 GiB` 增量 / `5.75 GiB` 总峰值 `0-OOM`〕、SM86 `226.39 s` `0-OOM`；SM75 `UNVERIFIED:`〔原生 OOM；超过 40 分钟测试上限〕）、**`PS-SR`**（`fast` / `quality`，SM120 **`1.90×`** [`40.70 dB` PSNR] / SM89 **`2.02×`** / SM86 & SM75 `0-OOM`，另 `2× L40S` **`1.27×`** [`47.00 dB` PSNR]）、**`SeedVR2`**（`3B` / `7B` / `7B-sharp`，SM120 **`2.63×`** / SM89 **`2.72×`** / SM86 **`1.09×` 稳态 [`1.38×` 冷启]** / SM75 `96.74 s` `0-OOM`，6 GB 压测 **`4.83–5.55 GiB` PASS 4/4 SM**〔`T4 4.83` / `A10G 4.92` / `L40S 5.33` / `RTX PRO 6000 5.55`〕）、**`RelayVSR`**（`x2` / `x4`，`x4` 全 4 代卡实测稳态 **`1.32×–1.57×`** / 冷启 **`1.75×–8.12×`**，**`45.18–47.03 dB`** PSNR）、**`FlashVSR` / `FlashVSR+`**（`tiny_long` / `full` + 原生 `TCDecoder`，SM120 **`7.98×`** / SM89 **`4.66×`** / SM86 & SM75 `0-OOM`）、4-SM 原生 **`LatentResizer3D`**（Ref2VA 两阶段默认 `2.0×`；Python SDK 默认值；ComfyUI 已保存示例工作流为保持向后兼容仍保留 `1.5×`）、模块化多卡并行（`ParallelConfig` / `world_size > 1`，消费级无 NVLink 多卡最高提速 **`1.6–1.8×`**；`2× L40S` 实测 MiniMax-H3 FL2VA **`1.85×`**、PS-SR **`1.27×`**、Face Refine v2 **`1.15×`**）以及 **Face Refine v2**（多人物 1:1 参考图锁脸、远景小脸自适应修复、多卡并行且单卡零退化）。
- **线上服务、静态可信更新与 Plan A 离线优先授权：** 无侵入 `attach_session_hooks`、`1.8 ms` LoRA 热切换、`0.27 s` 中途取消（`768p`）、`MultiStageRunner` + `export_av_mp4` 及线程安全 `ServingPipeline` / `quantfunc serve`（`~0.19 s` 冷启动、`0.54–1.49 s` NVMe 加载，支持自托管及 Studio/Team/Enterprise 经授权商业部署）。彻底移除后台静默拉取且零遥测，通过 `quantfunc update` 显式升级（静态清单 SHA-256 与 AWS 代码签名 / Windows `MYNDEER LLC` 发布者签名校验）；单卡官方格式、既有免费 4-bit（`LTX-2.5`、`Krea-2`）与 4 大严格非商用模型（`Ideogram 4.6 dev`、`Bria FIBO 2.0`、`Qwen-Image-2.1`、`FLUX.2 [dev]` & `[klein] 9B`）**全程永久免费（`$0`）、纯离线零校验、零主机名采集、无需 API Key**；**`QuantFunc Pro 4-bit`** 与 **多卡并行推理** 自带 **7 天免 API Key GPU 试用**，正式订阅采用 **Plan A 加权 GPU 席位制**（`1 席 = 最多 2 张 GPU`：**Personal `$12/月` (`$120/年`) 1 席 `<= 2` 张消费卡含 T4** / **Studio `$69/月` (`$690/年`) 6 席 `<= 4` 卡含 4-SM 专业卡与 30 天锁槽离线运行** / **Team `$219/月` (`$2,190/年`) 20 席 `<= 8` 卡** / **Enterprise 企业定制**），支持 `QF_LICENSE_MODE=cloud_lease` 与门户自助解绑设备。

---

## 支持的模型与核心能力

### 1. 全 13 大原生扩散生成系列

| # | 模型系列 | 关键变体与任务 | `QuantFunc INT4` | 高速 VAE 与高速文本编码器（`0.0.28`） |
|---|---|---|:---:|---|
| 1 | **FLUX.2** | **`Klein 4B`** / **`Klein 9B`** *（全 4 代卡实测最高 **`23.46×`**）* / **`Dev` (32B)** — 文生图 + 多图编辑 + `refs_speedup` | *Klein 9B & Dev：免费 (`$0` 非商)* | `QuantFuncVAE`（`flux2-vae`）· `FastClipEncoder`（`Qwen3-4B/8B`、`Mistral-Small-3.1-24B`） |
| 2 | **FLUX.3 Image** | **`5.6B Base`** / **`Distilled`** — 文生图 + 多图参考编辑 + `refs_speedup` | *敬请期待* | `QuantFuncVAE`（`flux2-vae`）· `FastClipEncoder`（`Qwen3-VL-4B`） |
| 3 | **MiniMax-H3** *(33B AV)* | **`Ref2VA`** / **`FL2VA`**（4 步 / 6 步 Flex、渐进音视频、多卡并行） | **✅ 已发布** | `QuantFuncMiniMaxH3VideoVAE` · `FastClipEncoder`（`Qwen3-VL-32B`） |
| 4 | **MiniMax-H3-Image** | 文生图 / 多参考图编辑（`refs_speedup`） | *敬请期待* | `QuantFuncMiniMaxH3VideoVAE` · `FastClipEncoder`（`Qwen3-VL-4B`） |
| 5 | **MOSS-Image** | **`T2I`** / **`Edit`**（4 步 / 20 步，`refs_speedup`） | *敬请期待* | `QuantFuncVAE`（`flux2-vae`）· `FastClipEncoder`（`Qwen3.5-9B`，Phase 1 暂未纳入原生 Fast CLIP） |
| 6 | **LTX-2.5** *(22B AV)* | 22B 音视频 DiT + 96 层 Connectors、多卡并行 | **✅ 已发布（`$0` 既有免费）** | `QuantFuncVAE` + `QuantFuncAudioVAE`（**完整 3-VAE**：Video NA/Conv + 48 kHz Audio & HiFi-GAN BWE）· `FastClipEncoder`（`Gemma-3-12B`） |
| 7 | **Qwen-Image / Qwen-Image-Edit 2511 (60L)** | `2512` 文生图 / `Edit 2509` & **`2511`** / Layered（`refs_speedup`） | *敬请期待* | `QuantFuncVAE`（`load_vae`）· `FastClipEncoder`（`Qwen2.5-VL-7B`） |
| 8 | **Qwen-Image-2.1** | 文生图 / 编辑 / 透明通道 RGBA（`refs_speedup`） | **✅ 已发布（`$0` 非商免费）** | `QuantFuncVAE`（`load_vae` · RGBA）· `FastClipEncoder`（`Qwen3-VL-8B`） |
| 9 | **Krea-2** | **`Turbo`** / **`Base`**（单阶段与 8+3 两阶段） | **✅ 已发布（`$0` 既有免费）** | `QuantFuncVAE`（`load_vae`）· `FastClipEncoder`（`Qwen3-VL-4B`） |
| 10 | **Wan 2.2** *(14B 双专家)* | **`A14B` 高/低噪双专家**（T2V/I2V、多卡并行）与 **`TI2V-5B`** *（仅支持 Wan 2.2）* | *敬请期待* | `QuantFuncVAE`（Wan 2.1 & 2.2）· `FastClipEncoder`（`UMT5-XXL`） |
| 11 | **Z-Image** | **`Turbo`** / **`Base`** / **`Omni`** 多图编辑（`refs_speedup`） | *敬请期待* | `QuantFuncVAE`（`load_vae`）· `FastClipEncoder`（`Qwen3-4B`） |
| 12 | **Ideogram 4.6 dev** | 12 步免 CFG 文生图 + 多图编辑 *（仅支持 4.6 dev，`refs_speedup`）* | *免费 (`$0` 非商)* | `QuantFuncVAE`（`load_vae`）· `FastClipEncoder`（`Qwen3-VL-8B`） |
| 13 | **FIBO 2.0** | **`dev`** 与 **`edit-turbo`**（4 步，`refs_speedup`） | *免费 (`$0` 非商)* | `QuantFuncVAE`（`load_vae`）· `FastClipEncoder`（`Qwen3-VL-4B`） |

### 2. 全 5 大视频超分与 4K 放大管线（SDK 0.1.9 / Engine 0.0.28 新增）

全系支持 SM75 / SM86 / SM89 / SM120、模块化多卡并行（`ParallelConfig`）与无损 RGBA / 音轨透传*（全 4 代卡同权重实测：`PS-SR` SM120 **`1.90×`** / SM89 **`2.02×`** / SM86 & SM75 `0-OOM`，`40.70 dB` PSNR 且 `2× L40S` **`1.27×`** [`47.00 dB`]；`RelayVSR x4` 全 4 代卡稳态 **`1.32×–1.57×`** / 冷启 **`1.75×–8.12×`**，**`45.18–47.03 dB`**；`SeedVR2 3B` SM120 **`2.63×`** / SM89 **`2.72×`** / SM86 **`1.09×`** 稳态 / SM75 `96.74 s` `0-OOM`〔6 GB 压测 **`4.83–5.55 GiB` PASS 4/4 SM**：`T4 4.83` / `A10G 4.92` / `L40S 5.33` / `RTX PRO 6000 5.55`〕；`FlashVSR` SM120 **`7.98×`** / SM89 **`4.66×`** / SM86 & SM75 `0-OOM`；`Open-H3 4K` 已通过 SM120/SM89/SM86 实测：SM120 **`1.74×`** / SM89 **`1.57×` 稳态〔`1.44×` 冷启〕**〔`115.97 s → 73.93 s`，`PSNR 25.78 dB`、`SSIM 0.8962`、`LPIPS 0.054`（48 GB 2-tile VAE 解码），6 GB 压测 `4.78 GiB` 增量 / `5.75 GiB` 总峰值 `0-OOM`〕/ SM86 `226.39 s` `0-OOM`；SM75 `UNVERIFIED:`〔原生 OOM；超过 40 分钟测试上限〕）*：

| 视频超分 / 4K 放大模型 | 变体与模式 | SDK 管线与模型类 |
|---|---|---|
| **NVIDIA `Open-H3-Regenerate`** | **`2K`** / **`2K-IC`** / **原生 `4K`** + 4-SM **`LatentResizer3D`**（`Ref2VA 2.0×`；Python SDK 默认值；ComfyUI 已保存示例工作流为保持向后兼容仍保留 `1.5×`） | `QuantFuncOpenH3RegeneratePipeline` · `MiniMaxH3NeuralLatentUpscaler` |
| **`PS-SR`** | **`fast`**（1 步极速）/ **`quality`**（4 步 Base+Draft 精修） | `QuantFuncPSSRPipeline` · `QuantFuncPSSRTransformer3DModel` |
| **`SeedVR2`** | **`3B`** / **`7B`** / **`7B-sharp`** | `QuantFuncSeedVR2Pipeline` · `QuantFuncSeedVR2Transformer` |
| **`RelayVSR`** | **`x2`** / **`x4`** 稀疏关键帧高清超分 | `QuantFuncRelayVSRPipeline` · `QuantFuncRelayVSRTransformer` |
| **`FlashVSR` / `FlashVSR+`** | **`tiny_long`** / **`full`** + 原生 **`TCDecoder`** | `QuantFuncFlashVSRPipeline` · `QuantFuncFlashVSRTransformer` |

> **通用核心加速模块（Engine `0.0.28` / SDK `0.1.9`）：** **`FastClipEncoder` / `load_fast_clip`**（对应 ComfyUI `QuantFuncFastCLIP`：**7 套原生文本编码器架构**覆盖 `Qwen3-4B/8B`、`Qwen3-VL-4B/8B/32B`、`Qwen2.5-VL-7B`、`Mistral-Small-3.1-24B`、`Llama-3-8B`、`Gemma-3-12B`、`Gemma-4-12B/31B`、`UMT5-XXL`，`Qwen3.5-9B` 暂未纳入 Phase 1 —— 全四代 GPU 实测提速 **`1.87×–29.41×`** 且 T4 上 `Gemma3-12B` 仅 `881.2 ms` [`0-OOM`] 跑通而原生 OOM），**全 13/13 `QuantFuncFastVAE`**（LTX-2.5 完整 3-VAE SM86 A10 实测 **`1.26×–1.43×`** 且 `<= 5,632 MiB`，SM75/SM89/SM120 待最终实测补齐），**Face Refine v2**（多人物 1:1 参考图锁脸、`2× L40S` **`1.15×`** / `99.0 dB`、单卡零退化），**`ParallelConfig`** 多卡并行（消费级无 NVLink 最高提速 **`1.6–1.8×`**；`2× L40S` MiniMax-H3 FL2VA **`1.85×`**、PS-SR **`1.27×`**）以及 4-SM 原生 **`LatentResizer3D`**（`Ref2VA 2.0×`；Python SDK 默认值；ComfyUI 已保存示例工作流为保持向后兼容仍保留 `1.5×`）。全部 **10 款**参考条件模型继续支持 `refs_speedup` 一键提速。下方为全 **13 大模型家族 × 4 代 SM** 端到端实测基准。

---

## 性能基准（对比 Diffusers & ComfyUI）

### 1. 全 13 大模型家族 × 四代 SM 端到端对比 Stock ComfyUI（DiT + Fast VAE）

> **核心结论 —— 覆盖 SM75 / SM86 / SM89 / SM120 全四代显卡，端到端最高快至 `23.46×`：**
> 结合 **`QuantFuncFastVAE`** 等核心优化，**4 款已发布 `QuantFunc INT4` 模型**（`MiniMax-H3`，及永久免费旧版 `LTX-2.5` / `Krea-2` / `Qwen-Image-2.1`）在四代显卡上较 Stock ComfyUI `INT8` 实现 **`1.26×–5.20×`** 端到端提速，并最高节省 **`13.5 GiB`** 峰值显存；**新支持模型**（其中严格非商业上游模型保持 **`$0` 单卡永久免费**，Ideogram 4.6 dev 仅支持自备官方权重）在官方权重上亦于 SM120/SM89/SM86 实现 **`1.10×–23.46×`** 加速（`FLUX.2 Klein 9B` SM120 达 **`23.46×`**、SM89 **`3.32×`**），在 SM75 Tesla T4 上更达 **`11.30×`**（`FIBO 2.0`）、**`7.94×`**（`Qwen-Image / Qwen-Image-Edit 2511 (60L)`）、**`2.58×`**（`FLUX.2 Klein 4B`）与 **`2.04×`**（`FLUX.2 Klein 9B`）。

Engine `0.0.28` + `QuantFuncFastVAE` 对比 Stock ComfyUI 稳态端到端总耗时（**DiT + VAE 编解码**）与峰值显存，覆盖 **SM120（RTX PRO 6000 96 GB）**、**SM89（L40S 48 GB）**、**SM86（A10G 24 GB）** 与 **SM75（Tesla T4 16 GB）**：

<table width="100%">
  <thead>
    <tr>
      <th align="left" width="175">模型系列</th>
      <th align="center" width="110"><code>QuantFunc INT4</code></th>
      <th align="right" width="180">SM120 · RTX PRO 6000</th>
      <th align="right" width="180">SM89 · L40S</th>
      <th align="right" width="180">SM86 · A10G</th>
      <th align="right" width="175">SM75 · Tesla T4</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td colspan="6" align="left"><strong>已发布 <code>QuantFunc INT4</code> 模型（4 大系列 · <code>QuantFunc INT4</code> + Fast VAE 对比 Stock ComfyUI <code>INT8</code>）</strong></td>
    </tr>
    <tr>
      <td align="left"><b>MiniMax-H3 FL2VA</b><br><i>(640²×73 帧 · 4 步 · FastVAE)</i></td>
      <td align="center"><b>✅ 已发布</b></td>
      <td align="right">$\color{#D92D20}{\mathbf{3.32\textsf{ s} \cdot 1.48\times}}$<br><i>(vs 4.92 s · 21.8 vs 25.2 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{5.75\textsf{ s} \cdot 1.56\times}}$<br><i>(vs 8.97 s · 21.1 vs 24.9 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{16.52\textsf{ s} \cdot 1.81\times}}$<br><i>(vs 29.91 s · 14.8 vs 21.6 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{55.09\textsf{ s} \cdot 5.20\times}}$<br><i>(vs 286.30 s · 14.1 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>LTX-2.5 (22B AV)</b>*<br><i>(768×512×49 帧 · 4 步 · 原生 VAE)</i></td>
      <td align="center"><b>✅ 已发布</b></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.83\textsf{ s} \cdot 1.43\times}}$<br><i>(16.6 vs 30.1 G · <b>省 13.5 G</b>)</i></td>
      <td align="right"><b>1.44 s · 1.78×</b>*<br><i>(vs 2.56 s · INT8)</i></td>
      <td align="right"><b>4.71 s</b>*<br><i>(3.49–3.61 G 低显存流式)</i></td>
      <td align="right"><b>13.30 s</b>*<br><i>(3.49–3.61 G 低显存流式)</i></td>
    </tr>
    <tr>
      <td align="left"><b>Qwen-Image-2.1</b><br><i>(1024² · 6 步 · FastVAE)</i></td>
      <td align="center"><b>✅ 已发布</b></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.69\textsf{ s} \cdot 1.26\times}}$<br><i>(vs 0.88 s · 10.0 vs 10.7 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.10\textsf{ s} \cdot 1.29\times}}$<br><i>(vs 1.42 s · 9.6 vs 10.8 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{3.37\textsf{ s} \cdot 1.32\times}}$<br><i>(vs 4.44 s · 9.2 vs 10.0 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{13.11\textsf{ s} \cdot 2.50\times}}$<br><i>(vs 32.74 s · 10.1 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>Krea-2 Turbo</b><br><i>(1024² · 8 步 · FastVAE)</i></td>
      <td align="center"><b>✅ 已发布</b></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.19\textsf{ s} \cdot 1.75\times}}$<br><i>(vs 2.07 s · 12.5 vs 16.3 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.97\textsf{ s} \cdot 1.80\times}}$<br><i>(vs 3.54 s · 11.8 vs 16.1 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{6.22\textsf{ s} \cdot 1.62\times}}$<br><i>(vs 10.10 s · 11.4 vs 15.7 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{20.68\textsf{ s} \cdot 1.79\times}}$<br><i>(vs 36.95 s · 11.4 vs 14.2 G)</i></td>
    </tr>
    <tr>
      <td colspan="6" align="left"><strong>新支持模型（9 大系列 / 10 款模型 · 官方 <code>INT8</code> / <code>A8W4</code> + <code>QuantFuncFastVAE</code> 对比 Stock ComfyUI）</strong></td>
    </tr>
    <tr>
      <td align="left"><b>MiniMax-H3-Image</b><br><i>(1024² · 6 步 · FastVAE)</i></td>
      <td align="center"><i>敬请期待</i></td>
      <td align="right"><b>0.48 s · 1.49×</b><br><i>(vs 0.71 s · 22.6 G)</i></td>
      <td align="right"><b>0.72 s · 1.36×</b><br><i>(vs 0.98 s · 22.4 G)</i></td>
      <td align="right">4.89 s · 0.80×<br><i>(vs 3.93 s · 20.7 vs 21.7 G)</i></td>
      <td align="right">19.47 s · 0.99×<br><i>(vs 19.33 s · 14.5 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>MOSS-Image</b><br><i>(1024² · 20 步 · FastVAE)</i></td>
      <td align="center"><i>敬请期待</i></td>
      <td align="right"><b>3.40 s · 1.10×</b><br><i>(vs 3.75 s · 8.5 G)</i></td>
      <td align="right"><b>4.97 s · 1.18×</b><br><i>(vs 5.86 s · 8.3 G)</i></td>
      <td align="right"><b>16.94 s · 1.19×</b><br><i>(vs 20.11 s · 7.9 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{48.89\textsf{ s} \cdot 1.76\times}}$<br><i>(vs 86.17 s · 8.8 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>FLUX.2 (Klein 4B)</b><br><i>(4 步 · refs_on · FastVAE)</i></td>
      <td align="center"><i>敬请期待</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.49\textsf{ s} \cdot 1.96\times}}$<br><i>(vs 0.96 s · 9.8 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.76\textsf{ s} \cdot 1.94\times}}$<br><i>(vs 1.47 s · 9.6 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{2.43\textsf{ s} \cdot 1.88\times}}$<br><i>(vs 4.56 s · 9.3 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{6.58\textsf{ s} \cdot 2.58\times}}$<br><i>(vs 16.97 s · 9.5 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>FLUX.2 (Klein 9B)</b><br><i>(4 步 · refs_on · FastVAE)</i></td>
      <td align="center"><i>免费 (<code>$0</code>)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.50\textsf{ s} \cdot 23.46\times}}$<br><i>(vs 11.71 s 原生回退路径 · 16.51 GiB 峰值 / 10.04 GiB 增量 vs 原生峰值 10.83 GiB)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.77\textsf{ s} \cdot 3.32\times}}$<br><i>(vs 2.56 s · 16.24 GiB 峰值 / 10.02 GiB 增量 vs 原生峰值 10.57 GiB)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{2.59\textsf{ s} \cdot 1.99\times}}$<br><i>(vs 5.16 s · 15.92 GiB 峰值 / 10.04 GiB 增量 vs 原生峰值 10.20 GiB)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{7.00\textsf{ s} \cdot 2.04\times}}$<br><i>(vs 14.28 s · 14.55 GiB 峰值 / 8.79 GiB 增量 vs 原生峰值 10.59 GiB)</i></td>
    </tr>
    <tr>
      <td align="left"><b>FLUX.3 (Image 5.6B)</b><br><i>(4 步 · refs_on · FastVAE)</i></td>
      <td align="center"><i>敬请期待</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.56\textsf{ s} \cdot 1.51\times}}$<br><i>(vs 0.85 s · 10.4 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.86\textsf{ s} \cdot 1.54\times}}$<br><i>(vs 1.32 s · 10.1 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{2.80\textsf{ s} \cdot 1.55\times}}$<br><i>(vs 4.33 s · 9.9 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{7.88\textsf{ s} \cdot 2.27\times}}$<br><i>(vs 17.86 s · 10.6 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>Qwen-Image / Qwen-Image-Edit 2511 (60L)</b>‡<br><i>(20 步 · refs_on · FastVAE)</i></td>
      <td align="center"><i>敬请期待</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{6.78\textsf{ s} \cdot 2.33\times}}$<br><i>(vs 15.76 s · 22.5 vs 23.4 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{11.37\textsf{ s} \cdot 2.34\times}}$<br><i>(vs 26.64 s · 22.3 vs 23.2 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{34.65\textsf{ s} \cdot 2.27\times}}$<br><i>(vs 78.67 s · 21.3 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{96.78\textsf{ s} \cdot 7.94\times}}$<br><i>(vs 768.59 s · 15.0 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>Wan 2.2 (A14B 双专家)</b><br><i>(20 步 · 双 Xfm · FastVAE)</i></td>
      <td align="center"><i>敬请期待</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{15.24\textsf{ s} \cdot 1.58\times}}$<br><i>(vs 24.03 s · 23.0 vs 26.3 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{27.22\textsf{ s} \cdot 1.58\times}}$<br><i>(vs 43.06 s · 22.8 vs 26.4 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{84.28\textsf{ s} \cdot 1.41\times}}$<br><i>(vs 118.91 s · 21.2 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{230.42\textsf{ s} \cdot 1.77\times}}$<br><i>(vs 407.30 s · 14.5 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>Z-Image (Turbo/Omni)</b><br><i>(8 步 · refs_on · FastVAE)</i></td>
      <td align="center"><i>敬请期待</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.98\textsf{ s} \cdot 1.85\times}}$<br><i>(vs 1.81 s · 10.1 vs 10.7 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.54\textsf{ s} \cdot 1.83\times}}$<br><i>(vs 2.83 s · 9.9 vs 10.4 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{5.10\textsf{ s} \cdot 1.74\times}}$<br><i>(vs 8.85 s · 9.7 vs 10.2 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{15.63\textsf{ s} \cdot 2.24\times}}$<br><i>(vs 34.95 s · 10.3 vs 10.7 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>FIBO 2.0 (edit-turbo)</b><br><i>(4 步 · refs_on · FastVAE)</i></td>
      <td align="center"><i>免费 (<code>$0</code> 非商)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.99\textsf{ s} \cdot 1.83\times}}$<br><i>(vs 1.81 s · 10.5 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.66\textsf{ s} \cdot 1.88\times}}$<br><i>(vs 3.12 s · 10.3 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{5.23\textsf{ s} \cdot 1.80\times}}$<br><i>(vs 9.44 s · 10.1 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{14.68\textsf{ s} \cdot 11.30\times}}$<br><i>(vs 165.86 s · 10.1 vs 10.9 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>Ideogram 4.6 dev</b>†<br><i>(12 步 · FastVAE)</i></td>
      <td align="center"><i>仅支持自备官方权重（非商协议）</i></td>
      <td align="right"><i>后续补充</i></td>
      <td align="right"><i>后续补充</i></td>
      <td align="right"><i>后续补充</i></td>
      <td align="right"><i>后续补充</i></td>
    </tr>
  </tbody>
</table>

*\*上表 LTX-2.5 历史 `v0.0.26`/`v0.0.27` 基准单元格保留当时搭配 Stock VAE 的稳态 DiT 实测基线（SM120 `QF INT4` `0.83 s` / `1.43×` 及 `NVFP4` `0.57 s` / `4.26×`、SM89 官方 `INT8` `1.44 s` vs `2.56 s` / `1.78×`、SM86 A10G 与 SM75 T4 `pinned_memory` 低显存流式 `INT8` 仅占 `3.49–3.61 GiB`）。`Engine 0.0.28` / `SDK 0.1.9` 现已正式内置原生 LTX-2.5 3-VAE FastVAE（`ltx25_video_na`、`ltx25_video_conv`、`ltx25_audio` + HiFi-GAN BWE）；对应四代 SM 端到端基准：待最终实测补齐。*  
*†Ideogram 4.6 dev 受 Ideogram 4.6 非商业许可协议约束（仅支持`$0`非商业/自备官方权重，永久排除出商业付费 `INT4` 档位）；用户需按上游许可自行准备官方权重，四代 SM 端到端实测数据将在后续补充。*  
*‡基准测试采用官方 `Qwen-Image-Edit 2511` 权重（`qwen_image_edit_2511_int8_convrot.safetensors`）并开启 `refs_speedup` 实测，原生兼容 Qwen-Image (60L) 与 Qwen-Image-Edit 架构。*  
*SM75（T4 16 GB）上 Stock ComfyUI 在大模型场景会回退重度 CPU 卸载 / FP32 计算（`MiniMax-H3` `286.30 s`、`Qwen-Image / Qwen-Image-Edit 2511 (60L)` `768.59 s`、`FIBO 2.0` `165.86 s`），而 QuantFunc 直接运行原生 SM75 FP16 + INT4/INT8 Tensor Core（端到端提速 **`5.20×`** / **`7.94×`** / **`11.30×`**）。*

### 2. MiniMax-H3 FL2VA 四平台端到端延迟与峰值显存（对比 Diffusers）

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

### 3. 四款已发布模型 · 多格式端到端对比 Stock ComfyUI（SM120 · `QuantFunc INT4` / `INT8` / `A8W4` / `NVFP4`）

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
- **高速 MiniMax-H3 视频与图像 VAE（`QuantFuncMiniMaxH3VideoVAE`）：** 全离线一行接入，覆盖全部 4 代消费级 GPU：轻量视频 VAE 解码提速 **`1.31×–6.24×`**（**`52.47–54.83 dB`** PSNR，`124` 帧 `768×768`），标准视频 VAE 提速 **`1.07×–1.33×`**（**`52.72–55.75 dB`** PSNR、**峰值显存少 `1.95×–2.15×`**），图像 VAE 达 **`54.77–71.5 dB`** PSNR 且**峰值显存降低 `14.4%–19.0%`**（`1024×1024`），卸载后显存彻底释放；通过 `vae_path=...` 直接启用。
- **6 GB 以上低显存流式实测（`enable_offload(mode="low_vram")`，SM75 T4 / SM86 A10）：** **Qwen-Image-2.1 `A8W4`** 仅 **`2.19–2.29 GiB`** · **Krea-2 `INT8`** 仅 **`2.97–3.03 GiB`** · **LTX-2.5 22B AV（含 96 层 Connectors）`INT8`** 仅 **`3.49–3.61 GiB`**；`AutoQuantFuncTransformer.from_pretrained()` 已实测 12/12 全自动识别并零 API Key 全离线前向通过。

### 4. 四平台量化 GEMM（`17 / 17` 全胜）与量化注意力（`48 / 48` 全胜）

> **核心结论 —— 全平台跨格式核函数压制：**
> **17/17 GEMM 全胜**（`QuantFunc INT4` **`1.30×–1.43×` / `1,008 TFLOPS`**，原生 SM120 `NVFP4` **`1.36×` / `1,421 TFLOPS`**）与 **48/48 注意力全胜**（`i4` **`1,065 TFLOPS`**，`i4xi8` **`1.35×–1.55×` 且 L2 `<= 0.98%`**，`i8` **`1.05×–1.24×` 且 L2 `0.25%–0.71%`**）。

<p align="center">
  <img src="assets/fig_4sm_gemm_vs_comfyui.png" width="100%" alt="4-Platform Quantized GEMM Benchmark vs Stock ComfyUI">
</p>

<table width="100%">
  <thead>
    <tr>
      <th align="left" width="185">GPU 平台</th>
      <th align="right" width="185">ComfyUI <code>INT8</code></th>
      <th align="right" width="170"><b>QF <code>INT4</code></b></th>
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

### 5. Engine 0.0.28 已验证基准测试（FastCLIP 全 4 代卡、4-bit DiT 分块、视频超分 / 4K、LTX-2.5 3-VAE 与多卡并行）

以下均为 **SM120（RTX PRO 6000）**、**SM89（L40S）**、**SM86（A10G / A10）** 与 **SM75（Tesla T4 16 GB）** 上同权重同调度真机实测数据*（未实测单元格均明确标为待补齐，绝不外推）*：

- **通用高速文本编码器 `FastClipEncoder`（全 4 代卡实测提速 `1.87×–29.41×` 对比 Stock ComfyUI，同权重 SHA-256）：**
  - **`Qwen3-8B (INT8)`** *（FLUX.2 Klein / Qwen-Image-2.1 / Z-Image）*：SM75 **`9.11×`**（`207.5 ms` vs `1889.9 ms`）、SM86 **`10.58×`**（`76.1 ms` vs `804.9 ms`）、SM89 **`8.91×`**（`37.4 ms` vs `333.5 ms`）、SM120 **`7.09×`**（`24.5 ms` vs `173.8 ms`）；**`A8W4`** 4-SM **`8.70×–10.46×`**（SM75 `8.70×` / SM86 `10.13×` / SM89 `10.46×` / SM120 `8.88×`；6 GB 压测 delta peak `1.23–1.33 GiB`，`0-OOM`）。
  - **`Qwen3-VL-32B (INT8)`** *（MiniMax-H3 / Image）*：SM75 **`1.87×`**（`1958.8 ms` vs `3657.3 ms`）、SM86 **`5.82×`**（`200.9 ms` vs `1169.0 ms`）、SM89 **`13.02×`**（`46.6 ms` vs `606.6 ms`）、SM120 **`9.75×`**（`26.9 ms` vs `262.2 ms`）；Blackwell SM120 **`NVFP4`** **`14.57×`**（`18.2 ms` vs `265.6 ms`，6 GB 压测 delta peak `1.21–1.23 GiB`，`0-OOM`）。
  - **`Gemma3-12B (INT8)`** *（LTX-2.5）*：SM120 **`3.76×`**（`150.9 ms` vs `567.2 ms`）、SM89 **`3.72×`**（`268.7 ms` vs `1000.3 ms`）、SM86 **`5.09×`**（`468.1 ms` vs `2383.6 ms`），**SM75 T4 仅 `881.2 ms`（`0-OOM`；6 GB 压测 delta peak `1.11 GiB`）成功跑通，而原生 ComfyUI OOM**。
  - **`Mistral3-24B (INT8)`** *（FLUX.2 Dev）*：SM75 **`2.80×`**（`812.0 ms` vs `2269.6 ms`）、SM86 **`15.92×`**（`48.7 ms` vs `775.5 ms`）、SM89 **`11.22×`**（`33.4 ms` vs `374.4 ms`）、SM120 **`9.93×`**（`19.9 ms` vs `198.0 ms`；6 GB 压测 delta peak `1.39 GiB`，`0-OOM`）。
  - **`UMT5-XXL (INT8)`** *（Wan 2.2）*：SM75 **`29.26×`**（`41.9 ms` vs `1226.3 ms`）、SM86 **`29.41×`**（`18.0 ms` vs `528.8 ms`）、SM89 **`16.78×`**（`12.8 ms` vs `214.6 ms`）、SM120 **`13.07×`**（`8.8 ms` vs `114.7 ms`；6 GB 压测 delta peak `1.15–1.16 GiB`，`0-OOM`）。
- **`QuantFunc Pro 4-bit` DiT 分块实测提速（对比 `INT8 ConvRot`，全 4 代卡实测）：** SM75 **`1.53×–2.12×`**、SM86 **`1.41×–1.93×`**、SM89 **`1.47×–1.80×`**、SM120 `NVFP4` **`1.49×–1.84×`** *（`MOSS-Image` 与 `MiniMax-H3` 新版 4-bit 全流程端到端实测待最终补齐）*。
- **视频超分 / 4K、LTX-2.5 3-VAE 与多卡并行（`ParallelConfig`）：**
  - **5 大超分 / 4K 管线（全 4 代卡同权重实测）：** **`PS-SR`**（`21f × 1440×1440`）：SM120 **`1.90×`**（`6.85 s` vs `13.01 s`，**`40.70 dB` PSNR / `0.9840` SSIM**）、SM89 **`2.02×`**（`11.73 s` vs `23.67 s`，`39.78 dB`），SM86（`30.36 s`）/ SM75（`73.79 s`）`0-OOM` 跑通（原生 OOM），4/4 SM 6 GB 压测 `3.24–3.95 GiB` 通过，`2× L40S` 多卡 **`1.27×`**（`47.00 dB` PSNR）；**`RelayVSR x4`**（`21f × 2048×2048`，全 4 代卡实测）：SM120 **`1.57×` 稳态 / `2.67×` 冷启**（`0.58 s` vs `0.91 s`，**`45.18 dB` PSNR / `0.9911` SSIM**）、SM89 **`1.36×` 稳态 / `8.12×` 冷启**（`0.90 s` vs `1.22 s`）、SM86 **`1.32×` 稳态 / `2.33×` 冷启**（`2.74 s` vs `3.61 s`）、SM75 **`1.57×` 稳态 / `1.75×` 冷启**（`7.68 s` vs `12.04 s`，**`47.03 dB` PSNR / `0.9928` SSIM**），4/4 SM 6 GB 压测 `5.35–5.55 GiB` 通过；**`SeedVR2 3B`**（`17f × 1088×1088`）：SM120 **`2.63×`**（`4.58 s` vs `12.06 s`，`32.13 dB` PSNR）、SM89 **`2.72×`**（`7.09 s` vs `19.29 s`，`32.07 dB` PSNR）、SM86 **`1.09×` 稳态 / `1.38×` 冷启**（`29.93 s` vs `32.71 s`）、SM75 `96.74 s` `0-OOM` 跑通（原生 OOM），6 GB 压测 **`4.83–5.55 GiB` PASS 4/4 SM**（`T4 4.83` / `A10G 4.92` / `L40S 5.33` / `RTX PRO 6000 5.55`）；**`FlashVSR`**（`21f × 2048×2048`）：SM120 **`7.98×`**（`10.03 s` vs `80.06 s`）、SM89 **`4.66×`**（`13.73 s` vs `63.96 s`），SM86（`31.60 s`）/ SM75（`55.17 s`）`0-OOM` 跑通（原生 OOM），SM86/SM89/SM120 6 GB 压测 `4.47–5.08 GiB` 通过；**`Open-H3-Regenerate 原生 4K`**（`56f × 1440×2560`，已通过 SM120/SM89/SM86 实测）：SM120 **`1.74×`**（`36.81 s` vs `63.99 s`，`27.97 dB` PSNR / `0.9402` SSIM，6 GB 压测 `5.43 GiB` 通过）、SM89 **`1.57×` 稳态 / `1.44×` 冷启**（`115.97 s → 73.93 s`，`PSNR 25.78 dB` / `SSIM 0.8962` / `LPIPS 0.054`（48 GB 2-tile VAE 解码），6 GB 压测 `4.78 GiB` 增量 / `5.75 GiB` 总峰值 `0-OOM`）、SM86 `226.39 s` `0-OOM`（6 GB `5.32 GiB`，原生 OOM），SM75 `UNVERIFIED:`（原生 OOM；超过 40 分钟测试上限）。
  - **LTX-2.5 全 3-VAE FastVAE：** **SM86 (A10 24 GB)** 实测 **`1.26×–1.43×`** 提速且峰值显存 **`<= 5,632 MiB`** *（SM75 / SM89 / SM120 合并实测待最终补齐）*。
  - **多卡并行推理（`2× L40S`，无需 NVLink）：** 消费级多卡最高加速比 **`1.6–1.8×`**；`2× L40S` 实测 **`MiniMax-H3 FL2VA`** **`1.85×`**（`4.87 s` vs `9.01 s`）、**`PS-SR`** **`1.27×`**（`4.42 s` vs `5.62 s`）与 **`Face Refine v2`** **`1.15×`**（`763.4 ms` vs `877.8 ms`，`99.0 dB` PSNR）*（`Open-H3 4K` 双卡扩展实测：待最终实测补齐）*。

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

# 自动识别全部 13 大模型家族（MiniMax-H3 / MiniMax-H3-Image / MOSS-Image / LTX-2.5 / Krea-2 /
# Qwen-Image-2.1 / Qwen-Image 60L / Wan 2.2 / FLUX.2 / FLUX.3 / Ideogram 4.6 dev / Z-Image / FIBO 2.0）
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
quantfunc update [--mirror auto|global|cn]  # 从 https://releases.quantfunc.com/engine 显式拉取并验签 Engine 0.0.28
quantfunc doctor --print-gpu-id           # 检查环境并输出设备硬件标识
quantfunc license activate [--trial]      # 激活 QuantFunc Pro 4-bit 与多卡并行 7 天试用或绑机订阅
# 无状态云容器（AutoDL / RunPod / Modal）临时云租卡模式：
# QF_LICENSE_MODE=cloud_lease QUANTFUNC_API_KEY=... quantfunc render ...
```

**手动引擎更新、R2 签名清单与缓存路径（零后台自动拉取）：** `import quantfunc`、`load_lib()` 与 `from_pretrained()` 默认 100% 离线、绝不静默下载或启动后台线程（`auto_install=False`）。按需执行 `quantfunc update`（或 `quantfunc install-engine` / `quantfunc update-engine`；支持 `--upgrade-pkg` 先升级 SDK、`--check`、`--dry-run`），从 Cloudflare R2 专属域名（`https://releases.quantfunc.com/engine`，零 GitHub REST API 调用、支持强 `ETag` 断点续传与 `--mirror auto|global|cn` / `QF_ENGINE_MIRROR`）拉取自包含签名清单信封并自动匹配 CUDA 12/13 的 Engine `0.0.28`，执行密码学验签、双下限防降级、SHA-256 与 Windows 原生 `WinVerifyTrust`（校验发布主体 `MYNDEER LLC`，零外部 Shell 子进程）校验后仅写入用户可写缓存目录（绝不写入 `site-packages`）：
- **Linux：** `~/.cache/quantfunc/engine/`（若设置 `XDG_CACHE_HOME` 则为 `$XDG_CACHE_HOME/quantfunc/engine/`）
- **Windows：** `%LOCALAPPDATA%\quantfunc\engine\`
- **镜像源、回退与离线隔离：** 支持 `--source auto|r2|cn`（旧 `github`/`modelscope` 引擎源已退役并显式报错；可选 `[modelscope]` 分组仍保留用于按需下载模型权重）、`--version X.Y.Z`（R2 签名回退）、`--base-url <https://...>`（企业内网 HTTPS 镜像加 `--allow-private-mirror` / `QF_ALLOW_PRIVATE_MIRROR=1`）、`QF_ENGINE_OFFLINE_MANIFEST=1`（严格零外网离线模式）、`QF_ENGINE_DIR` 或 `QF_NATIVE_SO_PATH`。（`QF_AUTO_UPDATE=0` 保留为已废弃的兼容 no-op。）
- **完整安装 / 运行依赖 / 更新指南与 AI Agent Skills：** 人工手册 [`docs/RUNTIME_DEPS_INSTALL.md`](docs/RUNTIME_DEPS_INSTALL.md) · 安装 Skill [`skills/quantfunc_install/SKILL.md`](skills/quantfunc_install/SKILL.md) · 更新 Skill [`skills/quantfunc_update/SKILL.md`](skills/quantfunc_update/SKILL.md)

**环境要求：** CUDA 12/13、`torch>=2.4`、**6 GB 以上显存** NVIDIA SM75 / SM86 / SM89 / SM120（Linux 或 Windows）。

---

## 进阶用法与线上服务

- **一键参考图加速（`refs_speedup`，要求 `Engine >= 0.0.26` / `0.0.27`）：** 覆盖全部 **10 款**参考条件模型（**MiniMax-H3** 自动适配单阶段与两阶段 `--split-step` 密集尾部调度、**MiniMax-H3-Image**、**Qwen-Image-2.1**、**MOSS-Image**、**Qwen-Image 60L**、**FLUX.2**、**FLUX.3**、**Ideogram 4.6 dev**、**Z-Image Omni** 与 **FIBO 2.0**），传入 `refs_speedup=True`（或 CLI `--refs-speedup` / 高级 `ConditionSelectConfig`），并支持 `ServingPipeline` / `POST /v1/generate` 单请求动态切换。
- **毫秒级 LoRA 热切换（`1.8 ms`）与预检：** `transformer.preflight_lora("style.safetensors")` 可在运行前无崩溃校验架构族与 `ref2v_` 主干兼容性；`transformer.set_loras([("style.safetensors", 0.7)])` · `transformer.unload_loras()`（自动转换 Kohya / PEFT / BFL，支持分域 LoRA 与 `rank > 512`）在 6 GB+ 低显存显卡上零画质损失稳跑（实测 `5.5 GiB` 可用显存零 OOM、RTX 5060 Ti 8 GB `11/11` 通过）。
- **MOSS-Image 与 MiniMax-H3-Image（要求 `Engine >= 0.0.25`）：** 使用 `load_moss_image_pipeline(..., vae_path=...)` 与 `load_minimax_h3_image_pipeline(..., vae_path=...)` 支持文生图与多参考图编辑，并原生加速 VAE 解码。
- **MiniMax-H3 两阶段高清音视频与高速 VAE（`QuantFuncMiniMaxH3VideoVAE` + `export_av_mp4`）：** 在 `load_minimax_h3_pipeline(..., vae_path="/path/to/minimax_h3_video_vae_int8_convrot.safetensors")` 一行接入（或调用 `QuantFuncMiniMaxH3VideoVAE.from_pretrained(...)`），全离线加速 MiniMax-H3 视频（轻量 **`1.31×–6.24×`** / 标准 **`1.07×–1.33×`** 且峰值显存少 **`1.95×–2.15×`**）与图像（峰值显存降 **`14.4%–19.0%`**）解码并支持卸载后完整释放显存；无缝搭配 `MiniMaxH3NeuralLatentUpscaler`、6–10 步调度（`build_h3_flex_sigmas`）、`resolve_video_resolution` 与原生 `H.264 + AAC` MP4 导出（`export_av_mp4`）。
- **快速中途取消（`CancelledError`）与加载进度回调（`set_load_progress_callback`）：** 通过 `quantfunc.native.set_cancel_callback(lib, fn)` 注册取消回调，可在推理步间快速中断（`768p` 约 **`0.27 s`**）并抛出 `quantfunc.CancelledError`，或通过 `quantfunc.set_load_progress_callback(lib, fn)` 监听权重加载进度，均向后兼容旧版引擎。
- **Face Refine v2 与 InsightFace 预训练权重合规提示（`quantfunc.enhance`）：** 通过 `FaceDetectConfig` / `RegionRefineConfig` / `FaceRefineConfig`（`detect_face_tracks` / `refine_regions`）接入用户本地自备的 `.onnx` 权重（默认 `2.5g_bnkps.onnx` SCRFD-2.5G 检测与 `w600k_mbf.onnx` ArcFace 身份编码，零自动下载）。提示：InsightFace 上游源码采用 MIT 协议，但其发布的**预训练 ONNX 权重仅供非商业研究使用（Non-Commercial Research Only）**，详见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。
- **LTX-2.5、Krea-2 与 Qwen-Image-2.1 提示：** 默认 `auto` 模式下显著提升 LTX-2.5 音频保真度（人声误差 SM89 `−65.6%` / SM120 `−30.1%` / SM75 `−28.7%`），提供 `off`/`balanced`/`quality`/`fast` 速度与画质预设、Krea-2 8+3 两阶段（`denoise=0.3`），以及 Qwen-Image-2.1 步数建议（`t2i`/`edit` 配 4 步 Lightning LoRA 默认 **6 步**；`transparent` 透明图 **25 步且不挂接 Lightning LoRA** 以保证 Alpha 边缘纯净）。
- **HTTP 服务、商用部署条款与 Agent Skill：** `quantfunc serve` / `quantfunc render` / `quantfunc auth clear-key`、共享 `quantfunc.pipelines.http_server`（`GET /health`、`GET /v1/status`、`POST /v1/generate`，缺失 FastAPI/Uvicorn 时自动回退 stdlib 服务；[`examples/12_http_fastapi_server.py`](examples/12_http_fastapi_server.py)）以及开发者/Agent 指南 [`skills/quantfunc/SKILL.md`](skills/quantfunc/SKILL.md)。`quantfunc serve` 面向自托管与内部或经授权的商业部署（Studio / Team / Enterprise，并须遵守上游模型协议）；严禁共享单账号密钥向第三方转售服务或规避加权席位计量。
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
        <td align="left">冻结 <strong>94 符号</strong> C-API（<strong>ABI 17</strong>，<code>Engine &gt;= 0.0.28</code>：25 核心 + <code>qf_vae_*</code>/<code>qf_enhance_*</code> + AudioVAE / Upscaler / VSR / 多卡并行 / Fast CLIP <code>qf_clip_*</code> 绑定）、静态清单安装器、Windows 原生 <code>WinVerifyTrust</code>、RAII 句柄</td>
      </tr>
      <tr>
        <td align="left"><b>L1</b></td>
        <td align="left"><code>quantfunc.core</code></td>
        <td align="left"><code>ParallelConfig</code>、<code>validate_refine_options</code>、<code>SolConfig</code>、<code>EngineConfig</code>、<code>RuntimeOverrides</code>、<code>clear_api_key</code>、LoRA 与权重转换器、<code>@register_model</code></td>
      </tr>
      <tr>
        <td align="left"><b>L2</b></td>
        <td align="left"><code>quantfunc.models</code></td>
        <td align="left"><code>QuantFuncBaseTransformer</code>、13 大生成模型家族与超分架构（<code>PSSR</code>、<code>SeedVR2</code>、<code>RelayVSR</code>、<code>FlashVSR</code>、<code>FLUX.2 Klein 9B</code> 预设同步）+ 通用 <code>FastClipEncoder</code> / <code>load_fast_clip</code>（7 套原生文本编码器架构：Qwen3 / Qwen3-VL、Qwen2.5-VL、Mistral、Llama、Gemma-3、Gemma-4、UMT5；<code>MOSS-Image</code> 的 <code>Qwen3.5-9B</code> 暂未纳入 Phase 1 原生 Fast CLIP）+ 通用 <code>QuantFuncVAE</code> / <code>QuantFuncAudioVAE</code>（含 LTX-2.5 3-VAE）与 <code>QuantFuncMiniMaxH3VideoVAE</code></td>
      </tr>
      <tr>
        <td align="left"><b>L3</b></td>
        <td align="left"><code>quantfunc.accelerate</code>, <code>quantfunc.sampling</code>, <code>quantfunc.enhance</code>, <code>quantfunc.tools</code></td>
        <td align="left">实例级钩子、<code>request_scope</code>、<code>FlowMatchResMultistepScheduler</code>、<code>FlowMatchLCMScheduler</code>、<code>apply_image_cas</code>、<code>MultiStageRunner</code>、原生 Face Refine v2（<code>FaceRefineConfig</code>、<code>CallbackRefineBackend</code> 含 RePaint 遮罩）与渐进式音视频衔接</td>
      </tr>
      <tr>
        <td align="left"><b>L4</b></td>
        <td align="left"><code>quantfunc.pipelines</code>, <code>quantfunc.cli</code></td>
        <td align="left">全部生成管线 + <code>QuantFuncPSSRPipeline</code> / <code>QuantFuncOpenH3RegeneratePipeline</code> / <code>QuantFuncSeedVR2Pipeline</code> / <code>QuantFuncRelayVSRPipeline</code> / <code>QuantFuncFlashVSRPipeline</code>、统一 3D <code>MiniMaxH3NeuralLatentUpscaler</code>（<code>Ref2VA 2.0×</code>；Python SDK 默认值；ComfyUI 已保存示例工作流为保持向后兼容仍保留 <code>1.5×</code>）、多卡透传、<code>export_av_mp4</code>、<code>ServingPipeline</code>、<code>quantfunc</code> 命令行</td>
      </tr>
    </tbody>
  </table>

  **CLI：** `quantfunc doctor [--print-gpu-id]` · `update [--mirror auto|global|cn]` · `install-engine` · `update-engine` · `clip-convert` · `license status|activate|refresh` · `convert-lora` · `convert-checkpoint` · `estimate-vram` · `render` · `serve` · `auth set-key / status / clear-key`

  **示例（[`examples/`](examples/)）：** [`pssr_video_upscale.py`](examples/pssr_video_upscale.py) · [`openh3_regenerate_4k.py`](examples/openh3_regenerate_4k.py) · [`krea2_t2i.py`](examples/krea2_t2i.py) · [`krea2_t2i_two_stage.py`](examples/krea2_t2i_two_stage.py) · [`qwen_image21_t2i.py`](examples/qwen_image21_t2i.py) · [`qwen_image21_transparent.py`](examples/qwen_image21_transparent.py) · [`qwen_image21_edit.py`](examples/qwen_image21_edit.py) · [`ltx25_t2v_two_stage.py`](examples/ltx25_t2v_two_stage.py) · [`minimax_h3_fl2va.py`](examples/minimax_h3_fl2va.py) · [`minimax_h3_fl2va_two_stage.py`](examples/minimax_h3_fl2va_two_stage.py) · [`minimax_h3_ref2va.py`](examples/minimax_h3_ref2va.py) · [`minimax_h3_ref2va_two_stage.py`](examples/minimax_h3_ref2va_two_stage.py) · [`minimax_h3_image_t2i.py`](examples/minimax_h3_image_t2i.py) · [`moss_image_t2i.py`](examples/moss_image_t2i.py) · [`ideogram46_t2i.py`](examples/ideogram46_t2i.py) · [`zimage_t2i.py`](examples/zimage_t2i.py) · [`fibo2_t2i.py`](examples/fibo2_t2i.py) · [`fibo2_edit_turbo.py`](examples/fibo2_edit_turbo.py) · [`custom_multi_stage.py`](examples/custom_multi_stage.py) · [`12_http_fastapi_server.py`](examples/12_http_fastapi_server.py)

</details>

---

## 网络、离线策略与用户条款

> **核心结论 —— 单卡官方权重与社区/非商用 4-bit 永久免费、纯离线零校验、零主机名采集、无需 API Key；`QuantFunc Pro 4-bit` 与多卡并行自带 7 天免 Key 试用并采用 Plan A 加权席位制：**
> 零遥测、启动零联网、绝不上传提示词或生成媒体。

<table width="100%">
  <thead>
    <tr>
      <th align="left" width="270">使用场景 / 订阅档位</th>
      <th align="left" width="200">网络行为</th>
      <th align="left" width="530">详细说明</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left"><b>免费 / 社区版（<code>$0</code> · 单卡官方权重与社区/非商 4-bit）</b></td>
      <td align="left"><b>100% 纯离线（零校验）</b></td>
      <td align="left"><b>全程永久免费（$0）、零联网请求、零主机名采集、零订阅、无需 API Key</b> —— 覆盖单卡官方格式（<code>INT8 ConvRot</code> / <code>A8W4</code> / <code>NVFP4</code> / 稠密 <code>BF16</code>/<code>FP16</code>）、既有免费 4-bit（<code>LTX-2.5</code>、<code>Krea-2</code>）以及 4 大严格非商用上游协议模型（<code>Ideogram 4.6 dev</code>、<code>Bria FIBO 2.0</code>、<code>Qwen-Image-2.1</code>、<code>FLUX.2 [dev]</code> &amp; <code>[klein] 9B</code>；须遵守各自上游许可）。新机器默认自带 <b>7 天免 API Key GPU 硬件绑定免费试用</b>，可完整体验 <code>QuantFunc Pro 4-bit</code> 与多卡并行推理。</td>
    </tr>
    <tr>
      <td align="left"><b><code>QuantFunc Pro 4-bit</code> 与多卡并行（<code>ParallelConfig</code> / <code>world_size &gt; 1</code>）· Plan A 加权席位制</b></td>
      <td align="left"><b>7 天免 Key 试用 + 定期在线续签（支持离线）</b></td>
      <td align="left">加权 GPU 席位（<code>1 席 = 最多 2 张 GPU</code>，消耗 <code>max(1, ceil(gpu_count / 2))</code> 席）：<br>• <b>Personal 个人版：</b><b>$12/月</b>（$120/年）· <b>1 席</b> · 单机 <code>&lt;= 2</code> 张消费级 GPU（GeForce RTX 20/30/40/50 含 4090D/5090D + 入门 Tesla T4；不含专业卡）。<br>• <b>Studio 工作室版：</b><b>$69/月</b>（$690/年）· <b>6 席</b> · 单机 <code>&lt;= 4</code> 卡 · 支持全部 4-SM 专业工作站卡（RTX PRO 6000–2000、L40S/L40/L20/L4/L2、RTX Ada、A40/A10/A10G/A16/A2、RTX A / Quadro RTX）与 30 天锁槽离线运行。<br>• <b>Team 团队版：</b><b>$219/月</b>（$2,190/年）· <b>20 席</b> · 单机 <code>&lt;= 8</code> 卡（8 卡机占 4 席），含 Studio 全部专业卡与离线能力。<br>• <b>Enterprise 企业定制：</b>数据中心 GPU 架构与大规模集群定制授权（<code>quantfunc@myndeer.net</code>）。<br>支持 <a href="https://www.quantfunc.com/account">官网账户门户</a> 自助解绑设备，推理期零遥测、零后台心跳。</td>
    </tr>
    <tr>
      <td align="left"><b>云租卡、<code>machine_name</code> 隐私与 <code>quantfunc serve</code> 条款</b></td>
      <td align="left"><b>仅限联网鉴权路径</b></td>
      <td align="left"><b>云租卡模式（<code>QF_LICENSE_MODE=cloud_lease</code>）：</b>在 AutoDL / RunPod / Modal 等无状态容器设置该变量及 <code>QUANTFUNC_API_KEY</code>，可获到期自动释放席位、不耗永久解绑配额的临时云租约。<br><b>主机名隐私（<code>machine_name</code>）：</b>仅在联网鉴权/试用/绑机/续签请求中，随请求可选上报经清洗并截断至 <code>&lt;= 128</code> 字节的本机 OS 主机名，<b>仅用于在账户门户与超限提示中帮助您识别并自助解绑机器</b>（单卡免费/社区模型绝不联网亦绝不采集）。<br><b>HTTP 服务（<code>quantfunc serve</code>）：</b>面向自托管与内部或经授权商业部署（Studio / Team / Enterprise）；严禁共享单账号密钥向第三方转售服务或规避席位计量。</td>
    </tr>
    <tr>
      <td align="left"><b>引擎手动安装 / 更新</b></td>
      <td align="left">仅显式 CLI 执行（HTTPS + SHA-256）</td>
      <td align="left"><code>import quantfunc</code>、<code>load_lib()</code> 与 <code>from_pretrained()</code> 零自动拉取；手动运行 <code>quantfunc update</code> 从 Cloudflare R2（<code>https://releases.quantfunc.com/engine</code>）拉取并验签更新（自包含签名清单 + SHA-256 + AWS 代码签名与 Windows <code>MYNDEER LLC</code> 发布者签名校验；<code>QF_ENGINE_OFFLINE_MANIFEST=1</code> 严格零外网离线；<code>QF_AUTO_UPDATE=0</code> 保留为废弃兼容 no-op，可用 <code>QF_NATIVE_SO_PATH</code> 覆写）。</td>
    </tr>
  </tbody>
</table>

完整网络与离线策略：[`docs/NETWORK.md`](docs/NETWORK.md) · 安装与运行依赖：[`docs/RUNTIME_DEPS_INSTALL.md`](docs/RUNTIME_DEPS_INSTALL.md) · 第三方许可声明：[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) · SDK 源码：**Apache-2.0**（[`LICENSE`](LICENSE)） · 原生引擎：[使用条款](https://www.quantfunc.com/terms) · [隐私政策](https://www.quantfunc.com/privacy) · [账户门户](https://www.quantfunc.com/account) · 安全说明：[`SECURITY.md`](SECURITY.md) · Agent 技能文档：[`quantfunc`](skills/quantfunc/SKILL.md) · [`quantfunc_install`](skills/quantfunc_install/SKILL.md) · [`quantfunc_update`](skills/quantfunc_update/SKILL.md)

### 第三方模型许可、免费非商 4-bit 范围与非关联声明

- **仅提供本地推理与加速代码，不分发受限权重：** 本 SDK 仅提供本地推理与 CUDA 加速接口代码，**不包含、不托管亦不分发**任何受限第三方模型权重或人脸检测/识别 `.onnx` 权重。
- **完整上游模型许可与免费非商 4-bit 透明披露：** 用户须自行按各自上游官方许可获取并合规使用第三方模型权重：
  - **严格非商用上游许可模型（官方权重与对应 `QuantFunc INT4` 权重均 100% 免费 `$0` 使用、零订阅门槛、纯离线零校验；商用用户须遵守各上游模型原许可协议）：** **Ideogram 4.6 dev**（`Ideogram 4.6 Non-Commercial License`，商用须另获 Ideogram AI, Inc. 授权）、**Bria FIBO 2.0 / 1.5**（非商业 / CC BY-NC 4.0 条款，商用须获 Bria AI 授权）、**Qwen-Image-2.1**（`Qwen Research License` 研究许可）以及 **FLUX.2 `[dev]`** / **FLUX.2 `[klein] 9B`**（含历史 **FLUX.1 `[dev]`** / **Kontext-dev**，FLUX 非商业许可）。
  - **年收入阈值社区协议模型（按各自上游阈值条款保持可商用授权资格）：** **FLUX.3 Image**（`FLUX Kommunity License` `<$5M` 年营收阈值）、**Krea-2**（年营收 `<$1M` 且 `<50` 席位，既有 `QuantFunc INT4` 免费 `$0`）、**LTX-2.5**（年营收 `<$10M`，既有 `QuantFunc INT4` 免费 `$0`）、**MiniMax-H3** 与 **MiniMax-H3-Image**（`MiniMax-H3 Community License` `<$20M` 及对应地域与上游条款）。
  - **宽松开源 Apache-2.0 模型：** **MOSS-Image**、**FLUX.2 `[klein] 4B`**、**Qwen-Image** / **Qwen-Image-2512** / **Qwen-Image-Edit-2511**、**Wan 2.2**、**Z-Image**、**PS-SR**、**SeedVR2**、**RelayVSR** 与 **FlashVSR**（其中 `TCDecoder` 为 MIT）。
- **InsightFace 预训练权重非商声明（`quantfunc.enhance` / Face Refine v2）：** InsightFace 上游代码采用 **MIT 协议**，但对应预训练 ONNX 权重（`2.5g_bnkps.onnx` SCRFD-2.5G 检测与 `w600k_mbf.onnx` ArcFace 身份编码 / `buffalo_m.zip`）受上游 **Non-Commercial Research Only（仅限非商业研究）** 约束；本 SDK 不打包亦不自动下载任何 `.onnx` 权重，商业部署须另行取得上游授权或使用具备商业许可的替代权重。
- **非关联声明（Non-Affiliation）：** 本 SDK 及 QuantFunc 与上述任何第三方模型提供方（包括 **NVIDIA**、**Ideogram AI, Inc.** 与 **InsightFace / DeepInsight**）均无隶属、背书或赞助关系。所有第三方产品名、模型名与商标均归各自权利人所有。

---

## 最近更新

完整双语更新历史见 [`CHANGELOG.md`](CHANGELOG.md)。

### SDK 0.1.9 · Engine 0.0.28

- **Fast CLIP（全 4 代卡实测 `1.87×–29.41×`）、多卡并行（`2× L40S` `1.85×`）、LTX-2.5 三路高速 VAE（SM86 `1.26×–1.43×`）、全 5 大超分/4K 放大、`LatentResizer3D`、Face Refine v2、静态更新与 Plan A 授权（`0.1.9`）：** 升级至 **94 符号 C-API（ABI `17`）**（`#1..#94`，缺失 `#86..#94` 的旧版 `< 0.0.28` 引擎安全抛 `UnsupportedError`）；新增 **`FastClipEncoder` / `load_fast_clip`**（7 套原生文本编码器架构覆盖 `Qwen3-4B/8B`、`Qwen3-VL-4B/8B/32B`、`Qwen2.5-VL-7B`、`Mistral-Small-3.1-24B`、`Llama-3-8B`、`Gemma-3-12B`、`Gemma-4-12B/31B`、`UMT5-XXL`，`Qwen3.5-9B` 暂未纳入 Phase 1；全四代卡实测 **`1.87×–29.41×`**，T4 上 `Gemma3-12B` `881.2 ms` [`0-OOM`] 跑通而原生 OOM + `quantfunc clip-convert`）、`ParallelConfig` 多卡并行（消费卡无 NVLink 最高提速 **`1.6–1.8×`**；`2× L40S` 实测 MiniMax-H3 FL2VA **`1.85×`**、PS-SR **`1.27×`** `47.00 dB`、Face Refine v2 **`1.15×`** `99.0 dB`）、**LTX-2.5 完整 3-VAE 原生高速 VAE**（SM86 A10 实测 **`1.26×–1.43×`** 且 `<= 5,632 MiB`，SM75/SM89/SM120 合并待测）、4-SM 原生 **`LatentResizer3D`**（`Ref2VA 2.0×`；Python SDK 默认值；ComfyUI 已保存示例工作流为保持向后兼容仍保留 `1.5×`）、**NVIDIA `QuantFuncOpenH3RegeneratePipeline`**（已通过 SM120/SM89/SM86 实测：SM120 原生 4K **`1.74×`**、SM89 **`1.57×` 稳态〔`1.44×` 冷启〕**〔`115.97 s → 73.93 s`，`PSNR 25.78 dB`、`SSIM 0.8962`、`LPIPS 0.054`（48 GB 2-tile VAE 解码），6 GB 压测 `4.78 GiB` 增量 / `5.75 GiB` 总峰值 `0-OOM`〕、SM86 `226.39 s` `0-OOM`；SM75 `UNVERIFIED:`〔原生 OOM；超过 40 分钟测试上限〕）、**`QuantFuncPSSRPipeline`**（SM120 **`1.90×`** `40.70 dB` / SM89 **`2.02×`** / SM86 & SM75 `0-OOM`；`2× L40S` **`1.27×`** `47.00 dB`）、**`QuantFuncSeedVR2Pipeline`**（SM120 **`2.63×`** / SM89 **`2.72×`** / SM86 **`1.09×`** 稳态 / SM75 `96.74 s` `0-OOM`，6 GB 压测 **`4.83–5.55 GiB` PASS 4/4 SM**〔`T4 4.83` / `A10G 4.92` / `L40S 5.33` / `RTX PRO 6000 5.55`〕） / **`QuantFuncRelayVSRPipeline`**（`x4` 全 4 代卡实测稳态 **`1.32×–1.57×`** / 冷启 **`1.75×–8.12×`**，`45.18–47.03 dB`） / **`QuantFuncFlashVSRPipeline`**（SM120 **`7.98×`** / SM89 **`4.66×`** / SM86 & SM75 `0-OOM`）、**`FLUX.2 Klein 9B`**（全 4 代卡实测 **`2.04×`** T4 / **`1.99×`** A10G / **`3.32×`** L40S / **`23.46×`** SM120）与 4-bit DiT 分块实测提速（**`1.41×–2.12×`** 对比 `INT8 ConvRot`）、**Face Refine v2** + `refine_step_pct`、静态 `engine_manifest.json`（`--mirror auto|global|cn`、SHA-256 与 AWS 代码签名 / Windows `WinVerifyTrust` `MYNDEER LLC`）、`--print-gpu-id`、[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) 以及 **Plan A 加权席位授权**（`quantfunc license status|activate|refresh` 面向 **`QuantFunc Pro 4-bit`** 与 **多卡并行**：`1 席 = 最多 2 张 GPU`，自动 **7 天免 Key GPU 试用**，**免费 `$0`** / **Personal `$12/月` (`$120/年`) 1 席 `<= 2` 张消费卡含 T4** / **Studio `$69/月` (`$690/年`) 6 席 `<= 4` 卡含 4-SM 专业卡与 30 天锁槽离线** / **Team `$219/月` (`$2,190/年`) 20 席 `<= 8` 卡** / **Enterprise 企业定制**，支持 `QF_LICENSE_MODE=cloud_lease`、联网鉴权路径 `machine_name` 透明披露与 `quantfunc serve` 商用服务条款；单卡官方权重、既有免费 4-bit 与 `$0` 非商 4-bit 全程永久免费、纯离线零校验、无需 API Key）。

### SDK 0.1.8 · Engine 0.0.27

- **13 大模型家族（全四代 SM 实测）、独立 FaceRefine V4、通用 `QuantFuncVAE`、音频 `refs_speedup`、双 Transformer 协作让权与 `quantfunc update` 手动更新（`0.1.8`）：** 新增 7 大模型系列（**Qwen-Image 60L**、**Wan 2.2** [A14B 与 TI2V 5B]、**FLUX.2** [Klein 4B/9B 与 Dev 32B]、**FLUX.3 Image**、**Ideogram 4.6 dev**、**Z-Image** [Turbo/Base/Omni] 与 **FIBO 2.0**）并补齐全 **SM75/SM86/SM89/SM120** 对比 Stock ComfyUI 端到端真机实测（最高 **`11.30×`**）、通用 2D/3D Conv-ResNet VAE **`QuantFuncVAE` / `load_vae(...)`**（内置对齐 H3 的空间/时间稀疏与 4D/5D `int8_tensorwise` 转换及 `--verify`）、模型无关原生 **`quantfunc.enhance`** 独立人脸/区域精修（`detect_face_tracks` / `refine_regions`，含硬切分镜隔离、自适应降噪、身份自锚定、精修期稠密 `int8` 注意力隔离与 4 档显存自适应时域分块，覆盖全 14 条管线）、将一键 `refs_speedup` 扩至全量 **10** 款参考模型并新增音频参考选择（`AudioSelectConfig`、`NativeAudioCodecProvider`）、新增双 Transformer 切换让权（`keep_host_backup`、`peer_handoff_context`、分模型相对游标），并彻底移除后台自动更新，改为 `quantfunc update` 显式手动更新（内置 Anti-SSRF、`--allow-private-mirror` 与 `--upgrade-pkg`）。

### SDK 0.1.7 · Engine 0.0.26

- **一键参考图加速 `refs_speedup` 与条件 Token 选择（`0.1.7`）：** 在 MiniMax-H3、MiniMax-H3-Image、Qwen-Image-2.1、MOSS-Image 及 `ServingPipeline` / HTTP 服务全面支持 `refs_speedup=True`、`ConditionSelectConfig`、`build_refs_speedup_config`、`resolve_refs_speedup_schedule` 与 CLI `--refs-speedup` / `--split-step`（`<= 5` 步 MiniMax-H3 两阶段默认 `split_step=1`）；导出 `set_load_progress_callback` / `has_load_progress_callback_api`；新增分域 LoRA、`rank > 512` 支持与文件名优先的 `ref2v_` 主干预检，全面对齐 `Engine 0.0.26` 原生 4-bit 与量化运行时增强。

### SDK 0.1.6 · Engine 0.0.25

- **ConvRot INT8 权重检查与转换（`0.1.6`）：** 新增 `quantfunc convert-checkpoint`（别名 `convert-int8` 及 `python3 -m quantfunc.core.checkpoint_convert`），支持零 `torch` 依赖的 `--inspect` 快速体检，并将 BF16/FP16/FP32 浮点、FP8（5 种 scale 布局）与社区/裸 INT8 safetensors 权重安全转换为 QuantFunc Canonical ConvRot-256 INT8 格式（覆盖 8 大模型家族，含原子写入、头自检与可选 `--verify` 数值验算），详见 [`docs/checkpoint-convert.md`](docs/checkpoint-convert.md)；直接复用 Engine `0.0.25`。

### SDK 0.1.5 · Engine 0.0.25

- **VAE 极速按需加载（`0.1.5`）：** `QuantFuncMiniMaxH3VideoVAE` 与 MiniMax-H3 管线默认按需加载（`1.85–4.85 GiB` 真实权重冷加载 **`9.75–163.66 ms`**，解码前 **`0 B`** 显存），参考图编码按需读权重更省 CPU 内存，卸载后显存彻底归零且重载完全一致，并加固多卡并发切换与默认关闭 `pinned_memory`（`False`）；直接复用 Engine `0.0.25`。

### SDK 0.1.4 · Engine 0.0.25

- **新增两大图像模型（`100% 离线、无需 API Key`）：** 新增 **MOSS-Image**（`load_moss_image_pipeline`，SM89 对比 Stock ComfyUI `1.20×`/`1.29×`）与 **MiniMax-H3-Image**（`load_minimax_h3_image_pipeline`，SM89 `1.11×`/`1.24×`），同步提供 CLI `render`/`serve` 支持与示例（[`moss_image_t2i.py`](examples/moss_image_t2i.py)、[`minimax_h3_image_t2i.py`](examples/minimax_h3_image_t2i.py)）。
- **高速 MiniMax-H3 视频与图像 VAE（`QuantFuncMiniMaxH3VideoVAE`）：** 一行 `vae_path=...` 接入全四代消费级 GPU：轻量视频 VAE 提速 **`1.31×–6.24×`**（`52.47–54.83 dB` PSNR），标准视频 VAE 提速 **`1.07×–1.33×`** 且峰值显存降低 **`1.95×–2.15×`**（`52.72–55.75 dB` PSNR），图像 VAE 峰值显存降低 **`14.4%–19.0%`**（`54.77–71.5 dB` PSNR），卸载后显存彻底释放。
- **6 GB+ 低显存与快速取消：** MiniMax-H3 `INT8` + LoRA + 原生视频 VAE 在 **`5.5 GiB`** 可用显存下零 OOM，RTX 5060 Ti 8 GB **`11/11`** 工作流通过；新增 `preflight_lora` 兼容性预检与约 **`0.27 s`** 中途取消（`CancelledError`）。
- **音频质量提升与安装加固：** 默认 `auto` 模式下 LTX-2.5 人声误差降低 **`65.6%`**（SM89）、**`30.1%`**（SM120）、**`28.7%`**（SM75），生成速度持平；改进 Linux & Windows CUDA 环境自动识别。
- **ComfyUI 特性对齐与在线服务：** 新增两阶段高清放大（`MiniMaxH3NeuralLatentUpscaler`）、6–10 步灵活调度、原生 `H.264 + AAC` MP4 导出（`export_av_mp4`）、`quantfunc serve`/`render`/`auth clear-key`、[`docs/NETWORK.md`](docs/NETWORK.md) 与 [`skills/quantfunc/SKILL.md`](skills/quantfunc/SKILL.md)。

### SDK 0.1.3 · Engine 0.0.24

- 全自动识别并原生四代 GPU 支持 ComfyUI 官方 `INT8 ConvRot`、`A8W4`（混合与非对称）与 SM120 `NVFP4`，覆盖 4 大模型系列（对比 Stock ComfyUI **`1.09×–4.26×`**、对比 Diffusers **`1.50×–2.86×`**、最高省 **`11.0 GiB`** 显存），**全程 100% 离线、无需 API Key**；通过 **6 GB+ 低显存流式实测**（`2.19–3.61 GiB`），新增中文文档 [`README_zh.md`](README_zh.md) 与 [`SECURITY.md`](SECURITY.md)。

---

## 社区与交流

[官网](https://www.quantfunc.com/) · [SDK 文档](https://www.quantfunc.com/docs/python-sdk) · [评测方法](https://www.quantfunc.com/methodology) · [ComfyUI 文档](https://www.quantfunc.com/docs/comfyui) · [使用条款](https://www.quantfunc.com/terms) · [隐私政策](https://www.quantfunc.com/privacy) · [Hugging Face](https://huggingface.co/QuantFunc) · [ModelScope](https://www.modelscope.cn/profile/QuantFunc) · [Discord](https://discord.gg/jCp9TpFWcn) · [ComfyUI 插件](https://github.com/QuantFunc/ComfyUI-QuantFunc)

<div align="center" id="wechat">
  <img src="https://raw.githubusercontent.com/QuantFunc/ComfyUI-QuantFunc/main/assets/WeChat.jpg" width="220" alt="微信群">
</div>
