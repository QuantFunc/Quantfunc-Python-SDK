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
  <a href="#安装与更新">安装与更新</a> &nbsp;·&nbsp;
  <a href="#支持的模型与核心能力">支持模型 (21 系列 / 45 款)</a> &nbsp;·&nbsp;
  <a href="#性能基准对比-diffusers--comfyui">性能基准</a> &nbsp;·&nbsp;
  <a href="#画质与音视频实测">画质实测</a> &nbsp;·&nbsp;
  <a href="#快速上手">快速上手</a> &nbsp;·&nbsp;
  <a href="#进阶用法与线上服务">进阶用法</a> &nbsp;·&nbsp;
  <a href="#网络离线策略与用户条款">离线与条款</a> &nbsp;·&nbsp;
  <a href="CHANGELOG.md">更新日志</a>
</p>

---

# QuantFunc Python SDK

## 核心亮点

面向 `torch` 与 `diffusers` 的 `L0 -> L4` 原生 C++/CUDA 加速运行时（`py3-none-any`），适配 **Engine `0.0.31`** *（随包 `engine_manifest.json` 已锚定正式发布的 `0.0.31`）*，覆盖 **SM75 / SM86 / SM89 / SM120**（Linux & Windows，CUDA 12/13）—— **1–3 行代码**原生支持 **21 大系列 / 架构、共 45 款细分模型（14 大扩散生成系列 · 28 款模型 + 7 大超分/4K 架构 · 17 款模型），配套全 14/14 原生 FastVAE 与 12 款具名 FastCLIP 文本编码器（7 大原生架构）**。

| 核心能力 | 四代显卡真机实测亮点 | 关键结论 |
|---|---|---|
| **`QuantFunc INT4 v3`** *（新算法与融合内核）* | **`1.41×–2.12×`** DiT 分块提速（对比 `INT8`）· **`1,007.5 TFLOPS`** GEMM（`17/17`）· **`1,065 TFLOPS`** 注意力（`48/48`） | 跨 4 代 SM 统一权重；持平/反超 SM120 `NVFP4`；**旧版 `INT4 v2` 已淘汰（后续不再支持）** |
| **端到端对比 Diffusers & ComfyUI** | **`1.50×–2.86×`** 对比 Diffusers · **`1.09×–23.46×`** 对比 ComfyUI · **`4.5×`** 显存压降 | 33B MiniMax-H3 仅 **`13.8–14.6 GiB`**；**`6 GB+`** 显卡零 OOM（实测 `11/11`） |
| **FastCLIP 与 FastVAE（`0.0.28+`）** | **`1.87×–29.41×`** `FastClipEncoder`（`7` 套架构，全 4 代卡）· **`14/14`** FastVAE（`LTX-2.5` 3-VAE `1.26×–1.43×` SM86） | `Gemma3-12B` 在 T4 仅 **`881 ms`** 零 OOM；`6 GB` 流式仅 **`1.11–1.39 GiB`** |
| **7 大超分 / 4K 与多卡并行** | **`1.32×–7.98×`** 超分/4K（`Open-H3 4K` / `PS-SR` / `SeedVR2` / `RelayVSR` / `FlashVSR`）+ `Kandinsky ImageSR 2.0` 与 `Kandinsky 6.0 VSR 2.0`（`0.0.31`）· **`1.85×`**（`2× L40S`） | `6 GB+` 流式零 OOM + Face Refine v2 + 4-SM `LatentResizer3D` |
| **线上服务、纯离线与 R2 签名更新** | **`0`** 启动联网 · **`100%`** 单卡官方格式纯离线 · **`1.8 ms`** LoRA 热切换 | `releases.quantfunc.com` 签名清单 + SHA-256*（Google Cloud & SSL.com Windows Authenticode 即将上线）* |

### `QuantFunc INT4 v3`

- **新一代算法与 4-SM 融合原生内核：** 覆盖 SM75 / SM86 / SM89 / SM120 的跨架构统一 4-bit 权重，消除旧版辅助分支开销 —— 实测 **`1.41×–2.12×`** DiT 分块提速（对比 `INT8 ConvRot`）、**`1,007.5 TFLOPS`** GEMM（`17/17`）与 **`1,065 TFLOPS`** 注意力（`48/48`，较 SDPA `5.33×`）。
- **旧版 `QuantFunc INT4 v2` 淘汰说明：** 早期第一代 **`QuantFunc INT4 v2`** 系列权重已进入淘汰阶段，**后续版本将不再提供支持** —— 所有新发布及后续 4-bit 权重均统一采用 **`QuantFunc INT4 v3`**。

---

<a id="安装指南"></a>

## 安装与更新

> **零后台自动拉取：** `import quantfunc`、`load_lib()` 与 `from_pretrained()` 默认 100% 离线、绝不静默下载或启动后台线程（`auto_install=False`）。仅在你显式运行更新命令时从 **Cloudflare R2（`https://releases.quantfunc.com/engine`）** 拉取并验签原生引擎（随包 `engine_manifest.json` 已锚定 `0.0.31`）。

### 首次安装

```bash
pip install "quantfunc[all] @ git+https://github.com/QuantFunc/Quantfunc-Python-SDK.git"
# 按需安装可选分组：[diffusers]、[transformers]、[hf]、[modelscope]、[video]、[serve]、[vae-fast]

# 显式安装最新经签名与 SHA-256 校验的原生引擎（0.0.31，国内可加 --mirror cn）
quantfunc update

# 检查环境、引擎状态与匿名 Device ID（与 https://www.quantfunc.com/account 逐字符对应）
quantfunc doctor
```

### 一键更新与版本回退

```bash
# 同时升级 SDK 包与原生引擎
quantfunc update --upgrade-pkg

# 仅更新原生引擎 / 只读检查 / 预演 / 国内镜像 / 签名版本回退
quantfunc update --engine-only
quantfunc update --check
quantfunc update --dry-run
quantfunc update --engine-only --mirror cn
quantfunc update --engine-only --version 0.0.31
```

**R2 签名清单、缓存路径与离线部署：** **现已上线（`v0.0.31`）：** 自包含签名清单离线公钥验签 + 双下限防降级 + HTTP 字节区间断点续传（支持强 `ETag` 与 `206 Partial Content`）+ 全文件 SHA-256 校验，仅写入用户可写缓存目录（绝不写入 `site-packages`）。**即将上线（下个版本）：** 由 **Google Cloud 与 SSL.com** 硬件托管联合认证的 Windows Authenticode 代码签名（`MYNDEER LLC` + RFC 3161 时间戳），待签名清单开启后通过原生 Win32 `WinVerifyTrust`（零外部 Shell 子进程）自动强制校验，无需更新客户端：
- **Linux：** `~/.cache/quantfunc/engine/`（或 `$XDG_CACHE_HOME/quantfunc/engine/`）· **Windows：** `%LOCALAPPDATA%\quantfunc\engine\`
- **镜像源、回退与离线隔离：** 支持 `--source auto|r2|cn`（旧 `github`/`modelscope` 引擎源已退役并显式报错；可选 `[modelscope]` 分组仍保留用于按需下载模型权重）、`--version X.Y.Z`（R2 签名回退）、`--base-url <https://...>`（企业内网 HTTPS 镜像加 `--allow-private-mirror` / `QF_ALLOW_PRIVATE_MIRROR=1`）、`QF_ENGINE_OFFLINE_MANIFEST=1`（严格零外网离线模式）、`QF_ENGINE_DIR` 或 `QF_NATIVE_SO_PATH`。（`QF_AUTO_UPDATE=0` 保留为已废弃的兼容 no-op。）
- **完整安装 / 运行依赖 / 更新指南与 AI Agent Skills：** 人工手册 [`docs/RUNTIME_DEPS_INSTALL.md`](docs/RUNTIME_DEPS_INSTALL.md) · 安装 Skill [`skills/quantfunc_install/SKILL.md`](skills/quantfunc_install/SKILL.md) · 更新 Skill [`skills/quantfunc_update/SKILL.md`](skills/quantfunc_update/SKILL.md)
- **环境要求：** CUDA 12/13、`torch>=2.4`、**6 GB 以上显存** NVIDIA SM75 / SM86 / SM89 / SM120（Linux 或 Windows）。

---

## 支持的模型与核心能力

### 1. 全 14 大原生扩散生成系列

| # | 模型系列 | 关键变体与任务 | `QuantFunc INT4` | 高速 VAE 与高速文本编码器（`0.0.28`） |
|---|---|---|:---:|---|
| 1 | **FLUX.2** | **`Klein 4B`** / **`Klein 9B`** *（全 4 代卡实测最高 **`23.46×`**）* / **`Dev` (32B)** — 文生图 + 多图编辑 + `refs_speedup` | *官方 `INT8` / `BF16`（后续规划 `INT4 v3`）* | `QuantFuncVAE`（`flux2-vae`）· `FastClipEncoder`（`Qwen3-4B/8B`、`Mistral-Small-3.1-24B`） |
| 2 | **FLUX.3 Image** | **`5.6B Base`** / **`Distilled`** — 文生图 + 多图参考编辑 + `refs_speedup` | *官方 `INT8` / `BF16`（后续规划 `INT4 v3`）* | `QuantFuncVAE`（`flux2-vae`）· `FastClipEncoder`（`Qwen3-VL-4B`） |
| 3 | **MiniMax-H3** *(33B AV)* | **`Ref2VA`**（4 步 / 6 步） / **`FL2VA`**（4 步 / 6 步 Flex、渐进音视频、多卡并行） | **✅ 已发布（`v3` `INT4` / `NVFP4`）** | `QuantFuncMiniMaxH3VideoVAE`（标准版与极速版 4-bit）· `FastClipEncoder`（`Qwen3-VL-32B`） |
| 4 | **MiniMax-H3-Image** | 文生图 / 多参考图编辑（`refs_speedup`） | *官方 `INT8` / `BF16`（后续规划 `INT4 v3`）* | `QuantFuncMiniMaxH3VideoVAE` · `FastClipEncoder`（`Qwen3-VL-4B`） |
| 5 | **MOSS-Image** | **`T2I`** / **`Edit`**（4 步蒸馏 + 首步精修，`refs_speedup`） | **✅ 已发布（`v3` `INT4` / `NVFP4`）** | `QuantFuncVAE`（`flux2-vae`）· `FastClipEncoder`（`Qwen3.5-9B`，Phase 1 暂未纳入原生 Fast CLIP） |
| 6 | **LTX-2.5** *(22B AV)* | 22B 音视频 DiT + 96 层 Connectors、多卡并行 | *早期 `v2`（已淘汰）/ 官方 `INT8`* | `QuantFuncVAE` + `QuantFuncAudioVAE`（**完整 3-VAE**：Video NA/Conv + 48 kHz Audio & HiFi-GAN BWE）· `FastClipEncoder`（`Gemma-3-12B`） |
| 7 | **Qwen-Image / Qwen-Image-Edit 2511 (60L)** | `2512` 文生图 / `Edit 2509` & **`2511`** / Layered（`refs_speedup`） | *官方 `INT8` / `BF16`（后续规划 `INT4 v3`）* | `QuantFuncVAE`（`load_vae`）· `FastClipEncoder`（`Qwen2.5-VL-7B`） |
| 8 | **Qwen-Image-2.1** | 文生图 / 编辑 / 透明通道 RGBA（`refs_speedup`） | *早期 `v2`（已淘汰）/ 官方 `INT8`* | `QuantFuncVAE`（`load_vae` · RGBA）· `FastClipEncoder`（`Qwen3-VL-8B`） |
| 9 | **Krea-2** | **`Turbo`** / **`Base`**（单阶段与 8+3 两阶段） | *早期 `v2`（已淘汰）/ 官方 `INT8`* | `QuantFuncVAE`（`load_vae`）· `FastClipEncoder`（`Qwen3-VL-4B`） |
| 10 | **Wan 2.2** *(14B 双专家)* | **`A14B` 高/低噪双专家**（T2V/I2V、多卡并行）与 **`TI2V-5B`** *（仅支持 Wan 2.2）* | *官方 `INT8` / `BF16`（后续规划 `INT4 v3`）* | `QuantFuncVAE`（Wan 2.1 & 2.2）· `FastClipEncoder`（`UMT5-XXL`） |
| 11 | **Z-Image** | **`Turbo`** / **`Base`** / **`Omni`** 多图编辑（`refs_speedup`） | *官方 `INT8` / `BF16`（后续规划 `INT4 v3`）* | `QuantFuncVAE`（`load_vae`）· `FastClipEncoder`（`Qwen3-4B`） |
| 12 | **Ideogram 4.6 dev** | 12 步免 CFG 文生图 + 多图编辑 *（仅支持 4.6 dev，`refs_speedup`）* | *仅支持自备官方权重（非商协议）* | `QuantFuncVAE`（`load_vae`）· `FastClipEncoder`（`Qwen3-VL-8B`） |
| 13 | **FIBO 2.0** | **`dev`** 与 **`edit-turbo`**（4 步，`refs_speedup`） | *官方 `INT8` / `BF16`（非商协议）* | `QuantFuncVAE`（`load_vae`）· `FastClipEncoder`（`Qwen3-VL-4B`） |
| 14 | **SCAIL-2** *(14B 视频)* | 动画驱动与人物替换（多参考图、姿态/遮罩/CLIP 条件、81 帧/5 帧延续、2 卡 CFG 并行） | *官方 `INT8` / `BF16` / `FP8`* | `QuantFuncVAE`（Wan 2.1）· `FastClipEncoder`（`UMT5-XXL`） |

#### 已发布 `QuantFunc INT4 v3` 公开权重清单与显卡选型指南

> **按显卡架构选择对应 4-bit 权重文件：**
> - **RTX 20 / 30 / 40 系列（`SM75` / `SM86` / `SM89`）** → 请选用 **`*_quantfunc_int4.safetensors`**
> - **RTX 50 / Blackwell 系列（`SM120`）** → 请选用 **`*_quantfunc_nvfp4.safetensors`**

| Hugging Face 仓库 | 组件角色 | 公开权重文件名 |
|---|---|---|
| [`QuantFunc/Minimax-H3-Quantfunc-4bit`](https://huggingface.co/QuantFunc/Minimax-H3-Quantfunc-4bit) | **MiniMax-H3 DiT** | `minimax_h3_fl2va_4step_quantfunc_int4.safetensors` · `minimax_h3_fl2va_4step_quantfunc_nvfp4.safetensors`<br>`minimax_h3_fl2va_6step_quantfunc_int4.safetensors` · `minimax_h3_fl2va_6step_quantfunc_nvfp4.safetensors` · `minimax_h3_fl2va_6step_quantfunc_int8convRot.safetensors`<br>`minimax_h3_ref2va_6step_quantfunc_int4.safetensors` · `minimax_h3_ref2va_6step_quantfunc_nvfp4.safetensors` · `minimax_h3_ref2va_6step_quantfunc_int8convRot.safetensors`<br>`minimax_h3_ref2va_4step_quantfunc_int4.safetensors` · `minimax_h3_ref2va_4step_quantfunc_nvfp4.safetensors` · `minimax_h3_ref2va_4step_quantfunc_int8convRot.safetensors` |
| [`QuantFunc/Minimax-H3-Quantfunc-4bit`](https://huggingface.co/QuantFunc/Minimax-H3-Quantfunc-4bit) | **MiniMax-H3 Video VAE** | `minimax_h3_video_vae_36L_quantfunc_int4.safetensors` · `minimax_h3_video_vae_36L_quantfunc_nvfp4.safetensors`<br>`minimax_h3_fast_vae_24L_quantfunc_int4.safetensors` · `minimax_h3_fast_vae_24L_quantfunc_nvfp4.safetensors` |
| [`QuantFunc/Moss-Quantfunc-4bit`](https://huggingface.co/QuantFunc/Moss-Quantfunc-4bit) | **MOSS-Image 4 步 DiT** | `moss_t2i_4steps_quantfunc_int4.safetensors` · `moss_t2i_4steps_quantfunc_nvfp4.safetensors`<br>`moss_edit_4steps_quantfunc_int4.safetensors` · `moss_edit_4steps_quantfunc_nvfp4.safetensors` |

### 2. 全 7 大超分与 4K 放大管线

全系 7 套架构均支持 **SM75 / SM86 / SM89 / SM120**、模块化多卡并行（`ParallelConfig`）、`6 GB+` 低显存流式运行、RGBA 透明通道保留，以及视频管线音轨保留（其中 `Kandinsky 6.0 Video SR 2.0` 支持按输出帧率精确裁剪音轨；`Open-H3-Regenerate`、`PS-SR`、`SeedVR2`、`RelayVSR`、`FlashVSR` 于 SDK `0.1.9` / Engine `0.0.28` 引入，`Kandinsky ImageSR 2.0` 与 `Kandinsky 6.0 Video SR 2.0` 于 SDK `0.1.13` / Engine `0.0.31` 新增）—— 完整分卡耗时、画质与显存实测见下方[第 5 节](#5-engine-0028-已验证基准测试fastclip-全-4-代卡4-bit-dit-分块视频超分--4kltx-25-3-vae-与多卡并行)：

| 视频超分 / 4K 放大模型 | 变体与模式 | SDK 管线与模型类 |
|---|---|---|
| **NVIDIA `Open-H3-Regenerate`** | **`2K`** / **`2K-IC`** / **原生 `4K`** + 4-SM **`LatentResizer3D`**（`minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors`，Python SDK 与 ComfyUI 统一默认 `2.0×`） | `QuantFuncOpenH3RegeneratePipeline` · `MiniMaxH3NeuralLatentUpscaler` |
| **`PS-SR`** | **`fast`**（1 步极速）/ **`quality`**（4 步 Base+Draft 精修） | `QuantFuncPSSRPipeline` · `QuantFuncPSSRTransformer3DModel` |
| **`SeedVR2`** | **`3B`** / **`7B`** / **`7B-sharp`** | `QuantFuncSeedVR2Pipeline` · `QuantFuncSeedVR2Transformer` *（默认 `960` 瓦片与升余弦 raised-cosine 羽化）* |
| **`RelayVSR`** | **`x2`** / **`x4`** 稀疏关键帧高清超分 | `QuantFuncRelayVSRPipeline` · `QuantFuncRelayVSRTransformer` |
| **`FlashVSR` / `FlashVSR+`** | **`tiny_long`** / **`full`** + 原生 **`TCDecoder`** | `QuantFuncFlashVSRPipeline` · `QuantFuncFlashVSRTransformer` |
| **`Kandinsky ImageSR 2.0`** *(SDK `0.1.13` / Engine `0.0.31`)* | **`Base 4B`** / **`Flash 2B`**（`x1` / `x2` / `x4`，FLUX.1 16 通道 VAE） | `QuantFuncKandinskyImageSRPipeline` · `QuantFuncKandinskyImageSRTransformer` |
| **`Kandinsky 6.0 Video SR 2.0`** *(SDK `0.1.13` / Engine `0.0.31`)* | **`2x`** / **`2.25x`** / **`4x`**（2 步蒸馏 / Teacher，KVAE-3D + 可选 Latent Upscaler） | `QuantFuncKandinskyVideoSRPipeline` · `QuantFuncKandinskyVideoSRTransformer` |

> **通用核心加速模块（`Engine 0.0.31` / `SDK 0.1.13`）：** **`FastClipEncoder`**（`7` 套原生文本编码器架构，全 4 代卡 `1.87×–29.41×`；`Qwen3.5-9B` 暂未纳入 Phase 1）、**14/14 `QuantFuncFastVAE`**（`QuantFuncVAE` / `QuantFuncMiniMaxH3VideoVAE` / `QuantFuncAudioVAE`，含 LTX-2.5 3-VAE 与 `SCAIL-2`）、**Face Refine v2**（`FaceRefineConfig`）、**`ParallelConfig`** 多卡并行、4-SM **`LatentResizer3D`**（`minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors`，Python SDK 与 ComfyUI 统一默认 `2.0×`）与全部 10 款参考模型一键 **`refs_speedup`**。

---

## 性能基准（对比 Diffusers & ComfyUI）

### 1. 全 13 大模型家族 × 四代 SM 端到端对比 Stock ComfyUI（DiT + Fast VAE）

> **核心结论 —— 覆盖 SM75 / SM86 / SM89 / SM120 全四代显卡，端到端最高快至 `23.46×`：**
> 结合 **`QuantFuncFastVAE`** 等核心优化，`QuantFunc INT4` 权重在四代显卡上较 Stock ComfyUI `INT8` 实现 **`1.26×–5.20×`** 端到端提速，并最高节省 **`13.5 GiB`** 峰值显存；其余支持模型（须遵守各自上游模型许可，Ideogram 4.6 dev 仅支持自备官方权重）在官方权重上亦于 SM120/SM89/SM86 实现 **`1.10×–23.46×`** 加速（`FLUX.2 Klein 9B` SM120 达 **`23.46×`**、SM89 **`3.32×`**），在 SM75 Tesla T4 上更达 **`11.30×`**（`FIBO 2.0`）、**`7.94×`**（`Qwen-Image / Qwen-Image-Edit 2511 (60L)`）、**`2.58×`**（`FLUX.2 Klein 4B`）与 **`2.04×`**（`FLUX.2 Klein 9B`）。

> **版本说明：** 下表前 4 行保留早期 **QuantFunc INT4 v2** 端到端历史基线；**MiniMax-H3** 与 **MOSS-Image** 现已正式发布 **`QuantFunc INT4 v3`**（SM75/SM86/SM89 选 `INT4`，SM120 选 `NVFP4`）—— 请同步查看下方 **QuantFunc INT4 v3 对比实测表**。

Engine `0.0.28` + `QuantFuncFastVAE` 对比 Stock ComfyUI 稳态端到端总耗时（**DiT + VAE 编解码**）与峰值显存，覆盖 **SM120（RTX PRO 6000 96 GB）**、**SM89（L40S 48 GB）**、**SM86（A10G 24 GB）** 与 **SM75（Tesla T4 16 GB）**：

<table width="100%">
  <thead>
    <tr>
      <th align="left" width="175">模型系列</th>
      <th align="center" width="125"><code>QuantFunc INT4</code></th>
      <th align="right" width="175">SM120 · RTX PRO 6000</th>
      <th align="right" width="175">SM89 · L40S</th>
      <th align="right" width="175">SM86 · A10G</th>
      <th align="right" width="175">SM75 · Tesla T4</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td colspan="6" align="left"><strong>早期 <code>QuantFunc INT4 v2</code> 历史端到端基线（4 大系列 + Fast VAE 对比 Stock ComfyUI <code>INT8</code>）</strong></td>
    </tr>
    <tr>
      <td align="left"><b>MiniMax-H3 FL2VA</b><br><i>(640²×73 帧 · FastVAE · 早期 v2 基线)</i></td>
      <td align="center"><b>✅ <code>v3</code> 已发布</b></td>
      <td align="right">$\color{#D92D20}{\mathbf{3.32\textsf{ s} \cdot 1.48\times}}$<br><i>(vs 4.92 s · 21.8 vs 25.2 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{5.75\textsf{ s} \cdot 1.56\times}}$<br><i>(vs 8.97 s · 21.1 vs 24.9 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{16.52\textsf{ s} \cdot 1.81\times}}$<br><i>(vs 29.91 s · 14.8 vs 21.6 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{55.09\textsf{ s} \cdot 5.20\times}}$<br><i>(vs 286.30 s · 14.1 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>LTX-2.5 (22B AV)</b>*<br><i>(768×512×49 帧 · 4 步 · 原生 VAE)</i></td>
      <td align="center"><i>早期 <code>v2</code>（已淘汰）</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.83\textsf{ s} \cdot 1.43\times}}$<br><i>(16.6 vs 30.1 G · <b>省 13.5 G</b>)</i></td>
      <td align="right"><b>1.44 s · 1.78×</b>*<br><i>(vs 2.56 s · INT8)</i></td>
      <td align="right"><b>4.71 s</b>*<br><i>(3.49–3.61 G 低显存流式)</i></td>
      <td align="right"><b>13.30 s</b>*<br><i>(3.49–3.61 G 低显存流式)</i></td>
    </tr>
    <tr>
      <td align="left"><b>Qwen-Image-2.1</b><br><i>(1024² · 6 步 · FastVAE)</i></td>
      <td align="center"><i>早期 <code>v2</code>（已淘汰）</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.69\textsf{ s} \cdot 1.26\times}}$<br><i>(vs 0.88 s · 10.0 vs 10.7 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.10\textsf{ s} \cdot 1.29\times}}$<br><i>(vs 1.42 s · 9.6 vs 10.8 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{3.37\textsf{ s} \cdot 1.32\times}}$<br><i>(vs 4.44 s · 9.2 vs 10.0 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{13.11\textsf{ s} \cdot 2.50\times}}$<br><i>(vs 32.74 s · 10.1 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>Krea-2 Turbo</b><br><i>(1024² · 8 步 · FastVAE)</i></td>
      <td align="center"><i>早期 <code>v2</code>（已淘汰）</i></td>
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
      <td align="center"><i>官方 <code>INT8</code> / <code>BF16</code></i></td>
      <td align="right"><b>0.48 s · 1.49×</b><br><i>(vs 0.71 s · 22.6 G)</i></td>
      <td align="right"><b>0.72 s · 1.36×</b><br><i>(vs 0.98 s · 22.4 G)</i></td>
      <td align="right">4.89 s · 0.80×<br><i>(vs 3.93 s · 20.7 vs 21.7 G)</i></td>
      <td align="right">19.47 s · 0.99×<br><i>(vs 19.33 s · 14.5 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>MOSS-Image</b><br><i>(1024² · 20 步稠密基线 · FastVAE)</i></td>
      <td align="center"><b>✅ <code>v3</code> 已发布（4 步）</b></td>
      <td align="right"><b>3.40 s · 1.10×</b><br><i>(vs 3.75 s · 8.5 G)</i></td>
      <td align="right"><b>4.97 s · 1.18×</b><br><i>(vs 5.86 s · 8.3 G)</i></td>
      <td align="right"><b>16.94 s · 1.19×</b><br><i>(vs 20.11 s · 7.9 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{48.89\textsf{ s} \cdot 1.76\times}}$<br><i>(vs 86.17 s · 8.8 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>FLUX.2 (Klein 4B)</b><br><i>(4 步 · refs_on · FastVAE)</i></td>
      <td align="center"><i>官方 <code>INT8</code> / <code>BF16</code></i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.49\textsf{ s} \cdot 1.96\times}}$<br><i>(vs 0.96 s · 9.8 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.76\textsf{ s} \cdot 1.94\times}}$<br><i>(vs 1.47 s · 9.6 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{2.43\textsf{ s} \cdot 1.88\times}}$<br><i>(vs 4.56 s · 9.3 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{6.58\textsf{ s} \cdot 2.58\times}}$<br><i>(vs 16.97 s · 9.5 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>FLUX.2 (Klein 9B)</b><br><i>(4 步 · refs_on · FastVAE)</i></td>
      <td align="center"><i>官方 <code>INT8</code>（非商协议）</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.50\textsf{ s} \cdot 23.46\times}}$<br><i>(vs 11.71 s 原生回退路径 · 16.51 GiB 峰值 / 10.04 GiB 增量 vs 原生峰值 10.83 GiB)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.77\textsf{ s} \cdot 3.32\times}}$<br><i>(vs 2.56 s · 16.24 GiB 峰值 / 10.02 GiB 增量 vs 原生峰值 10.57 GiB)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{2.59\textsf{ s} \cdot 1.99\times}}$<br><i>(vs 5.16 s · 15.92 GiB 峰值 / 10.04 GiB 增量 vs 原生峰值 10.20 GiB)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{7.00\textsf{ s} \cdot 2.04\times}}$<br><i>(vs 14.28 s · 14.55 GiB 峰值 / 8.79 GiB 增量 vs 原生峰值 10.59 GiB)</i></td>
    </tr>
    <tr>
      <td align="left"><b>FLUX.3 (Image 5.6B)</b><br><i>(4 步 · refs_on · FastVAE)</i></td>
      <td align="center"><i>官方 <code>INT8</code> / <code>BF16</code></i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.56\textsf{ s} \cdot 1.51\times}}$<br><i>(vs 0.85 s · 10.4 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.86\textsf{ s} \cdot 1.54\times}}$<br><i>(vs 1.32 s · 10.1 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{2.80\textsf{ s} \cdot 1.55\times}}$<br><i>(vs 4.33 s · 9.9 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{7.88\textsf{ s} \cdot 2.27\times}}$<br><i>(vs 17.86 s · 10.6 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>Qwen-Image / Qwen-Image-Edit 2511 (60L)</b>‡<br><i>(20 步 · refs_on · FastVAE)</i></td>
      <td align="center"><i>官方 <code>INT8</code> / <code>BF16</code></i></td>
      <td align="right">$\color{#D92D20}{\mathbf{6.78\textsf{ s} \cdot 2.33\times}}$<br><i>(vs 15.76 s · 22.5 vs 23.4 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{11.37\textsf{ s} \cdot 2.34\times}}$<br><i>(vs 26.64 s · 22.3 vs 23.2 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{34.65\textsf{ s} \cdot 2.27\times}}$<br><i>(vs 78.67 s · 21.3 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{96.78\textsf{ s} \cdot 7.94\times}}$<br><i>(vs 768.59 s · 15.0 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>Wan 2.2 (A14B 双专家)</b><br><i>(20 步 · 双 Xfm · FastVAE)</i></td>
      <td align="center"><i>官方 <code>INT8</code> / <code>BF16</code></i></td>
      <td align="right">$\color{#D92D20}{\mathbf{15.24\textsf{ s} \cdot 1.58\times}}$<br><i>(vs 24.03 s · 23.0 vs 26.3 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{27.22\textsf{ s} \cdot 1.58\times}}$<br><i>(vs 43.06 s · 22.8 vs 26.4 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{84.28\textsf{ s} \cdot 1.41\times}}$<br><i>(vs 118.91 s · 21.2 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{230.42\textsf{ s} \cdot 1.77\times}}$<br><i>(vs 407.30 s · 14.5 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>Z-Image (Turbo/Omni)</b><br><i>(8 步 · refs_on · FastVAE)</i></td>
      <td align="center"><i>官方 <code>INT8</code> / <code>BF16</code></i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.98\textsf{ s} \cdot 1.85\times}}$<br><i>(vs 1.81 s · 10.1 vs 10.7 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.54\textsf{ s} \cdot 1.83\times}}$<br><i>(vs 2.83 s · 9.9 vs 10.4 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{5.10\textsf{ s} \cdot 1.74\times}}$<br><i>(vs 8.85 s · 9.7 vs 10.2 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{15.63\textsf{ s} \cdot 2.24\times}}$<br><i>(vs 34.95 s · 10.3 vs 10.7 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>FIBO 2.0 (edit-turbo)</b><br><i>(4 步 · refs_on · FastVAE)</i></td>
      <td align="center"><i>官方 <code>INT8</code>（非商协议）</i></td>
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
*†Ideogram 4.6 dev 受 Ideogram 4.6 非商业许可协议约束（仅支持用户按上游协议自备官方权重）；四代 SM 端到端实测数据将在后续补充。*  
*‡基准测试采用官方 `Qwen-Image-Edit 2511` 权重（`qwen_image_edit_2511_int8_convrot.safetensors`）并开启 `refs_speedup` 实测，原生兼容 Qwen-Image (60L) 与 Qwen-Image-Edit 架构。*  
*SM75（T4 16 GB）上 Stock ComfyUI 在大模型场景会回退重度 CPU 卸载 / FP32 计算（`MiniMax-H3` `286.30 s`、`Qwen-Image / Qwen-Image-Edit 2511 (60L)` `768.59 s`、`FIBO 2.0` `165.86 s`），而 QuantFunc 直接运行原生 SM75 FP16 + INT4/INT8 Tensor Core（端到端提速 **`5.20×`** / **`7.94×`** / **`11.30×`**）。*

#### QuantFunc INT4 v3 对比 v2 / INT8 ConvRot 实测表（四代显卡真机实测）

| GPU 平台 | `QuantFunc INT4 v2` *（早期 · MiniMax-H3 DiT 对比 QF `INT8` / Stock `INT8`）* | **`QuantFunc INT4 v3`** *（新一代 · 整块 DiT 对比 `INT8 ConvRot` — Engine `0.0.28` 实测）* | `v3` 核心突破与说明 |
|---|---|---|---|
| **SM75 · Tesla T4** | `44.0 s`（较 QF `INT8` `1.52×` / 较 Stock FP32 `14.5×`） | **`1.53×–2.12×`** | 彻底消除旧版辅助分支开销；跨 4 代 SM 统一权重 |
| **SM86 · NVIDIA A10 / A10G** | `15.47 s`（较 QF `INT8` `1.48×` / 较 Stock `INT8` `1.56×`） | **`1.41×–1.93×`** | 跨 4 代 SM 统一权重；`6 GB+` 显存零 OOM 流式稳跑 |
| **SM89 · NVIDIA L40S** | `5.38 s`（较 `INT8` `1.44×`） | **`1.47×–1.80×`** | 旧版 `v2` 已淘汰，后续版本不再提供支持 |
| **SM120 · RTX PRO 6000** | `3.13 s`（较 Stock `INT8` `1.44×` / 快于原生 `NVFP4` `4.06 s`） | **`1.49×–1.84×`** *（`4-bit / NVFP4` 路径）* | 各模型端到端 `v3` 数据将随 `v3` 权重发布陆续更新 |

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

#### 通用高速文本编码器 `FastClipEncoder`（全 4 代卡实测 `1.87×–29.41×` 对比 Stock ComfyUI，同权重 SHA-256）

| 文本编码器 *（精度 · 适用家族）* | SM120 · RTX PRO 6000 | SM89 · L40S | SM86 · A10G | SM75 · Tesla T4 | 6 GB 增量峰值 |
|---|---:|---:|---:|---:|---:|
| **`Qwen3-8B`（`INT8`）** *（FLUX.2 Klein / Qwen-Image-2.1 / Z-Image）* | **`7.09×`**（`24.5` vs `173.8 ms`） | **`8.91×`**（`37.4` vs `333.5 ms`） | **`10.58×`**（`76.1` vs `804.9 ms`） | **`9.11×`**（`207.5` vs `1889.9 ms`） | `1.23–1.33 GiB`（`0-OOM`） |
| **`Qwen3-8B`（`A8W4`）** *（全 4 代卡）* | **`8.88×`** | **`10.46×`** | **`10.13×`** | **`8.70×`** | `1.23–1.33 GiB`（`0-OOM`） |
| **`Qwen3-VL-32B`（`INT8` / `NVFP4`）** *（MiniMax-H3 / Image）* | **`9.75×`**（`26.9` vs `262.2 ms`）· `NVFP4` **`14.57×`**（`18.2` vs `265.6 ms`） | **`13.02×`**（`46.6` vs `606.6 ms`） | **`5.82×`**（`200.9` vs `1169.0 ms`） | **`1.87×`**（`1958.8` vs `3657.3 ms`） | `1.21–1.23 GiB`（`0-OOM`） |
| **`Gemma3-12B`（`INT8`）** *（LTX-2.5）* | **`3.76×`**（`150.9` vs `567.2 ms`） | **`3.72×`**（`268.7` vs `1000.3 ms`） | **`5.09×`**（`468.1` vs `2383.6 ms`） | **`881.2 ms` `0-OOM`** *（原生 OOM）* | `1.11 GiB`（`0-OOM`） |
| **`Mistral3-24B`（`INT8`）** *（FLUX.2 Dev）* | **`9.93×`**（`19.9` vs `198.0 ms`） | **`11.22×`**（`33.4` vs `374.4 ms`） | **`15.92×`**（`48.7` vs `775.5 ms`） | **`2.80×`**（`812.0` vs `2269.6 ms`） | `1.39 GiB`（`0-OOM`） |
| **`UMT5-XXL`（`INT8`）** *（Wan 2.2）* | **`13.07×`**（`8.8` vs `114.7 ms`） | **`16.78×`**（`12.8` vs `214.6 ms`） | **`29.41×`**（`18.0` vs `528.8 ms`） | **`29.26×`**（`41.9` vs `1226.3 ms`） | `1.15–1.16 GiB`（`0-OOM`） |

#### 全 5 大原生视频超分 / 4K 管线（全 4 代卡同权重实测）

| 超分 / 4K 管线 *（测试规格）* | SM120 · RTX PRO 6000 | SM89 · L40S | SM86 · A10G | SM75 · Tesla T4 | 6 GB 压测与画质 |
|---|---:|---:|---:|---:|---|
| **`PS-SR`** *（21f × 1440²）* | **`1.90×`**（`6.85` vs `13.01 s`，`40.70 dB` / `0.9840`） | **`2.02×`**（`11.73` vs `23.67 s`，`39.78 dB`） | **`30.36 s` `0-OOM`** *（原生 OOM）* | **`73.79 s` `0-OOM`** *（原生 OOM）* | `3.24–3.95 GiB` 通过 4/4 SM · `2× L40S` **`1.27×`**（`47.00 dB`） |
| **`RelayVSR x4`** *（21f × 2048²）* | **`1.57×`** 稳态 / **`2.67×`** 冷启（`0.58` vs `0.91 s`） | **`1.36×`** 稳态 / **`8.12×`** 冷启（`0.90` vs `1.22 s`） | **`1.32×`** 稳态 / **`2.33×`** 冷启（`2.74` vs `3.61 s`） | **`1.57×`** 稳态 / **`1.75×`** 冷启（`7.68` vs `12.04 s`） | `5.35–5.55 GiB` 通过 4/4 SM · **`45.18–47.03 dB`**（`0.9911–0.9928` SSIM） |
| **`SeedVR2 3B`** *（17f × 1088²）* | **`2.63×`**（`4.58` vs `12.06 s`，`32.13 dB`） | **`2.72×`**（`7.09` vs `19.29 s`，`32.07 dB`） | **`1.09×`** 稳态 / **`1.38×`** 冷启（`29.93` vs `32.71 s`） | **`96.74 s` `0-OOM`** *（原生 OOM）* | **`4.83–5.55 GiB`** 通过 4/4 SM（`T4 4.83` / `A10G 4.92` / `L40S 5.33` / `SM120 5.55`） |
| **`FlashVSR`** *（21f × 2048²）* | **`7.98×`**（`10.03` vs `80.06 s`） | **`4.66×`**（`13.73` vs `63.96 s`） | **`31.60 s` `0-OOM`** *（原生 OOM）* | **`55.17 s` `0-OOM`** *（原生 OOM）* | `4.47–5.08 GiB` 通过（SM86 / SM89 / SM120） |
| **`Open-H3-Regenerate 4K`** *（56f × 1440×2560）* | **`1.74×`**（`36.81` vs `63.99 s`，`27.97 dB` / `0.9402`，6 GB `5.43 GiB`） | **`1.57×`** 稳态 / **`1.44×`** 冷启（`73.93` vs `115.97 s`，`25.78 dB` / `0.8962` / `LPIPS 0.054` 2-tile） | **`226.39 s` `0-OOM`** *（6 GB `5.32 GiB`，原生 OOM）* | `待实测` *（原生 OOM；超过 40 分钟评测上限）* | SM89 6 GB `4.78 GiB` 增量 / `5.75 GiB` 总峰值 `0-OOM` |

- **`QuantFunc INT4 v3` DiT 分块实测提速（对比 `INT8 ConvRot`，全 4 代卡实测）：** SM75 **`1.53×–2.12×`**、SM86 **`1.41×–1.93×`**、SM89 **`1.47×–1.80×`**、SM120 `NVFP4` **`1.49×–1.84×`** *（`MOSS-Image` 与 `MiniMax-H3` 新版 4-bit 全流程端到端实测待最终补齐）*。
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

# 自动识别全部 14 大模型家族（MiniMax-H3 / MiniMax-H3-Image / MOSS-Image / LTX-2.5 / Krea-2 /
# Qwen-Image-2.1 / Qwen-Image 60L / Wan 2.2 / FLUX.2 / FLUX.3 / Ideogram 4.6 dev / Z-Image / FIBO 2.0 / SCAIL-2）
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
    "/path/to/ltx-2.5-22b-distilled-quantfunc-int4.safetensors",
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

## 进阶用法与线上服务

- **一键参考图加速（`refs_speedup`，要求 `Engine >= 0.0.26` / `0.0.27`）：** 覆盖全部 **10 款**参考条件模型（**MiniMax-H3** 自动适配单阶段与两阶段 `--split-step` 密集尾部调度、**MiniMax-H3-Image**、**Qwen-Image-2.1**、**MOSS-Image**、**Qwen-Image 60L**、**FLUX.2**、**FLUX.3**、**Ideogram 4.6 dev**、**Z-Image Omni** 与 **FIBO 2.0**），传入 `refs_speedup=True`（或 CLI `--refs-speedup` / 高级 `ConditionSelectConfig`），并支持 `ServingPipeline` / `POST /v1/generate` 单请求动态切换。
- **毫秒级 LoRA 热切换（`1.8 ms`）与预检：** `transformer.preflight_lora("style.safetensors")` 可在运行前无崩溃校验架构族与 `ref2v_` 主干兼容性；`transformer.set_loras([("style.safetensors", 0.7)])` · `transformer.unload_loras()`（自动转换 Kohya / PEFT / BFL，支持分域 LoRA 与 `rank > 512`）在 6 GB+ 低显存显卡上零画质损失稳跑（实测 `5.5 GiB` 可用显存零 OOM、RTX 5060 Ti 8 GB `11/11` 通过）。
- **MOSS-Image 与 MiniMax-H3-Image（要求 `Engine >= 0.0.25`）：** 使用 `load_moss_image_pipeline(..., vae_path=...)` 与 `load_minimax_h3_image_pipeline(..., vae_path=...)` 支持文生图与多参考图编辑，并原生加速 VAE 解码。
- **MiniMax-H3 两阶段高清音视频与高速 VAE（`QuantFuncMiniMaxH3VideoVAE` + `export_av_mp4`）：** 在 `load_minimax_h3_pipeline(..., vae_path="/path/to/minimax_h3_video_vae_36L_quantfunc_int4.safetensors")` 一行接入（轻量版 `minimax_h3_fast_vae_24L_quantfunc_int4.safetensors`，SM120 选用 `*_nvfp4.safetensors`；或直接调用 `load_vae(...)` / `QuantFuncMiniMaxH3VideoVAE.from_pretrained(...)`），原生加速 MiniMax-H3 视频（轻量 **`1.31×–6.24×`** / 标准 **`1.07×–1.33×`** 且峰值显存少 **`1.95×–2.15×`**）与图像（峰值显存降 **`14.4%–19.0%`**）解码并支持卸载后完整释放显存；无缝搭配 `MiniMaxH3NeuralLatentUpscaler`、4/6–10 步调度（`build_h3_flex_sigmas`，含 `simple` 与 `standard`）、`resolve_video_resolution` 与原生 `H.264 + AAC` MP4 导出（`export_av_mp4`）。
- **快速中途取消（`CancelledError`）与加载进度回调（`set_load_progress_callback`）：** 通过 `quantfunc.native.set_cancel_callback(lib, fn)` 注册取消回调，可在推理步间快速中断（`768p` 约 **`0.27 s`**）并抛出 `quantfunc.CancelledError`，或通过 `quantfunc.set_load_progress_callback(lib, fn)` 监听权重加载进度，均向后兼容旧版引擎。
- **Face Refine v2 与 InsightFace 预训练权重合规提示（`quantfunc.enhance`）：** 通过 `FaceDetectConfig` / `RegionRefineConfig` / `FaceRefineConfig`（`detect_face_tracks` / `refine_regions`）接入用户本地自备的 `.onnx` 权重（默认 `2.5g_bnkps.onnx` SCRFD-2.5G 检测与 `w600k_mbf.onnx` ArcFace 身份编码，零自动下载）。提示：InsightFace 上游源码采用 MIT 协议，但其发布的**预训练 ONNX 权重仅供非商业研究使用（Non-Commercial Research Only）**，详见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。
- **LTX-2.5、Krea-2 与 Qwen-Image-2.1 提示：** 默认 `auto` 模式下显著提升 LTX-2.5 音频保真度（人声误差 SM89 `−65.6%` / SM120 `−30.1%` / SM75 `−28.7%`），提供 `off`/`balanced`/`quality`/`fast` 速度与画质预设、Krea-2 8+3 两阶段（`denoise=0.3`），以及 Qwen-Image-2.1 步数建议（`t2i`/`edit` 配 4 步 Lightning LoRA 默认 **6 步**；`transparent` 透明图 **25 步且不挂接 Lightning LoRA** 以保证 Alpha 边缘纯净）。
- **HTTP 服务与 Agent Skill：** `quantfunc serve` / `quantfunc render` / `quantfunc auth clear-key`、共享 `quantfunc.pipelines.http_server`（`GET /health`、`GET /v1/status`、`POST /v1/generate`，缺失 FastAPI/Uvicorn 时自动回退 stdlib 服务；[`examples/12_http_fastapi_server.py`](examples/12_http_fastapi_server.py)）以及开发者/Agent 指南 [`skills/quantfunc/SKILL.md`](skills/quantfunc/SKILL.md)。`quantfunc serve` 面向自托管与内部部署，使用须遵守上游模型协议与 [QuantFunc 服务条款](https://www.quantfunc.com/terms)。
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
        <td align="left">冻结 <strong>97 符号</strong> C-API（<strong>ABI 17</strong>，<code>Engine &gt;= 0.0.31</code>：25 核心 + <code>qf_vae_*</code>/<code>qf_enhance_*</code> + AudioVAE / Upscaler / VSR / 多卡并行 / Fast CLIP <code>qf_clip_*</code> / 权重能力自省 / 可选 <code>#97</code> 显存遥测绑定）、静态清单安装器、Windows 原生 <code>WinVerifyTrust</code>、RAII 句柄</td>
      </tr>
      <tr>
        <td align="left"><b>L1</b></td>
        <td align="left"><code>quantfunc.core</code></td>
        <td align="left"><code>ParallelConfig</code>、<code>validate_refine_options</code>、<code>SolConfig</code>、<code>EngineConfig</code>、<code>RuntimeOverrides</code>、<code>clear_api_key</code>、LoRA 与权重转换器、<code>@register_model</code></td>
      </tr>
      <tr>
        <td align="left"><b>L2</b></td>
        <td align="left"><code>quantfunc.models</code></td>
        <td align="left"><code>QuantFuncBaseTransformer</code>、14 大生成模型家族（含 <code>SCAIL-2</code> 14B 视频）与 7 大超分/4K 架构（<code>Open-H3-Regenerate</code>、<code>PSSR</code>、<code>SeedVR2</code>、<code>RelayVSR</code>、<code>FlashVSR</code>、<code>Kandinsky ImageSR 2.0</code>、<code>Kandinsky 6.0 Video SR 2.0</code>）+ 通用 <code>FastClipEncoder</code> / <code>load_fast_clip</code>（7 套原生文本编码器架构：Qwen3 / Qwen3-VL、Qwen2.5-VL、Mistral、Llama、Gemma-3、Gemma-4、UMT5；<code>MOSS-Image</code> 的 <code>Qwen3.5-9B</code> 暂未纳入 Phase 1 原生 Fast CLIP）+ 通用 <code>QuantFuncVAE</code> / <code>QuantFuncAudioVAE</code>（含 LTX-2.5 3-VAE）与 <code>QuantFuncMiniMaxH3VideoVAE</code></td>
      </tr>
      <tr>
        <td align="left"><b>L3</b></td>
        <td align="left"><code>quantfunc.accelerate</code>, <code>quantfunc.sampling</code>, <code>quantfunc.enhance</code>, <code>quantfunc.tools</code></td>
        <td align="left">实例级钩子、<code>request_scope</code>、<code>FlowMatchResMultistepScheduler</code>、<code>FlowMatchLCMScheduler</code>、<code>apply_image_cas</code>、<code>MultiStageRunner</code>、原生 Face Refine v2（<code>FaceRefineConfig</code>、<code>CallbackRefineBackend</code> 含 RePaint 遮罩）与渐进式音视频衔接</td>
      </tr>
      <tr>
        <td align="left"><b>L4</b></td>
        <td align="left"><code>quantfunc.pipelines</code>, <code>quantfunc.cli</code></td>
        <td align="left">全部生成管线 + 全 7 套超分/4K 管线（<code>QuantFuncPSSRPipeline</code> / <code>QuantFuncOpenH3RegeneratePipeline</code> / <code>QuantFuncSeedVR2Pipeline</code> / <code>QuantFuncRelayVSRPipeline</code> / <code>QuantFuncFlashVSRPipeline</code> / <code>QuantFuncKandinskyImageSRPipeline</code> / <code>QuantFuncKandinskyVideoSRPipeline</code>）、统一 3D <code>MiniMaxH3NeuralLatentUpscaler</code>（<code>minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors</code>，Python SDK 与 ComfyUI 统一默认 <code>2.0×</code>）、多卡透传、<code>export_av_mp4</code>、<code>ServingPipeline</code>、<code>quantfunc</code> 命令行</td>
      </tr>
    </tbody>
  </table>

  **CLI：** `quantfunc doctor [--print-gpu-id]` · `update [--mirror auto|global|cn]` · `install-engine` · `update-engine` · `clip-convert` · `license status|activate|refresh` · `convert-lora` · `convert-checkpoint` · `estimate-vram` · `render` · `serve` · `auth set-key / status / clear-key`

  **示例（[`examples/`](examples/)）：** [`pssr_video_upscale.py`](examples/pssr_video_upscale.py) · [`openh3_regenerate_4k.py`](examples/openh3_regenerate_4k.py) · [`krea2_t2i.py`](examples/krea2_t2i.py) · [`krea2_t2i_two_stage.py`](examples/krea2_t2i_two_stage.py) · [`qwen_image21_t2i.py`](examples/qwen_image21_t2i.py) · [`qwen_image21_transparent.py`](examples/qwen_image21_transparent.py) · [`qwen_image21_edit.py`](examples/qwen_image21_edit.py) · [`ltx25_t2v_two_stage.py`](examples/ltx25_t2v_two_stage.py) · [`minimax_h3_fl2va.py`](examples/minimax_h3_fl2va.py) · [`minimax_h3_fl2va_two_stage.py`](examples/minimax_h3_fl2va_two_stage.py) · [`minimax_h3_ref2va.py`](examples/minimax_h3_ref2va.py) · [`minimax_h3_ref2va_two_stage.py`](examples/minimax_h3_ref2va_two_stage.py) · [`minimax_h3_image_t2i.py`](examples/minimax_h3_image_t2i.py) · [`moss_image_t2i.py`](examples/moss_image_t2i.py) · [`ideogram46_t2i.py`](examples/ideogram46_t2i.py) · [`zimage_t2i.py`](examples/zimage_t2i.py) · [`fibo2_t2i.py`](examples/fibo2_t2i.py) · [`fibo2_edit_turbo.py`](examples/fibo2_edit_turbo.py) · [`custom_multi_stage.py`](examples/custom_multi_stage.py) · [`12_http_fastapi_server.py`](examples/12_http_fastapi_server.py)

</details>

---

## 网络、离线策略与用户条款

> **核心结论 —— 零遥测、启动零联网、绝不上传提示词或生成媒体：**
> 单卡官方格式权重（`INT8 ConvRot`、`A8W4`、`NVFP4`、稠密 `BF16`/`FP16`）全程 100% 纯离线运行，零联网请求、无需 API Key。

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
      <td align="left"><b>单卡官方权重与本地推理</b></td>
      <td align="left"><b>100% 纯离线（零校验）</b></td>
      <td align="left"><b>零联网请求、零主机名采集、无需 API Key</b> —— 覆盖单卡官方格式（<code>INT8 ConvRot</code> / <code>A8W4</code> / <code>NVFP4</code> / 稠密 <code>BF16</code>/<code>FP16</code>）及本地社区/非商权重（须遵守各自上游模型许可）。</td>
    </tr>
    <tr>
      <td align="left"><b>可选联网鉴权路径与隐私说明</b></td>
      <td align="left"><b>仅限显式联网鉴权路径</b></td>
      <td align="left"><b>无状态容器模式（<code>QF_LICENSE_MODE=cloud_lease</code>）：</b>支持在 AutoDL / RunPod / Modal 等无状态容器配合 <code>QUANTFUNC_API_KEY</code> 使用。<br><b>零 OS 主机名采集：</b>无论离线还是联网鉴权路径，均<b>绝不</b>采集或上报任何 OS 主机名；仅使用匿名 GPU 硬件派生 Device ID（可通过 <code>quantfunc doctor --print-gpu-id</code> / <code>[QuantFunc] Device ID</code> 查看）在 <a href="https://www.quantfunc.com/account">官网账户门户</a> 绑定与自助解绑设备；推理期零遥测、零后台心跳。</td>
    </tr>
    <tr>
      <td align="left"><b>引擎手动安装 / 更新</b></td>
      <td align="left">仅显式 CLI 执行（HTTPS + SHA-256）</td>
      <td align="left"><code>import quantfunc</code>、<code>load_lib()</code> 与 <code>from_pretrained()</code> 零自动拉取；手动运行 <code>quantfunc update</code> 从 Cloudflare R2（<code>https://releases.quantfunc.com/engine</code>）拉取并验签更新 —— <b>现已上线（<code>v0.0.31</code>）</b>：自包含签名清单离线公钥验签 + 双下限防降级 + HTTP 字节区间断点续传（支持强 <code>ETag</code> 与 <code>206 Partial Content</code>）+ 全文件 SHA-256；<b>即将上线（下个版本）</b>：<b>Google Cloud 与 SSL.com</b> 硬件托管联合认证的 Windows <code>MYNDEER LLC</code> Authenticode + RFC 3161 时间戳，待签名清单开启后通过原生 Win32 <code>WinVerifyTrust</code> 自动强制校验（无需更新客户端）；<code>QF_ENGINE_OFFLINE_MANIFEST=1</code> 严格零外网离线；<code>QF_AUTO_UPDATE=0</code> 保留为废弃兼容 no-op，可用 <code>QF_NATIVE_SO_PATH</code> 覆写。</td>
    </tr>
  </tbody>
</table>

完整网络与离线策略：[`docs/NETWORK.md`](docs/NETWORK.md) · 安装与运行依赖：[`docs/RUNTIME_DEPS_INSTALL.md`](docs/RUNTIME_DEPS_INSTALL.md) · 第三方许可声明：[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) · SDK 源码：**Apache-2.0**（[`LICENSE`](LICENSE)） · 原生引擎：[使用条款](https://www.quantfunc.com/terms) · [隐私政策](https://www.quantfunc.com/privacy) · [账户门户](https://www.quantfunc.com/account) · 安全说明：[`SECURITY.md`](SECURITY.md) · Agent 技能文档：[`quantfunc`](skills/quantfunc/SKILL.md) · [`quantfunc_install`](skills/quantfunc_install/SKILL.md) · [`quantfunc_update`](skills/quantfunc_update/SKILL.md)

### 网络端点与区域中继（Network Endpoints & Regional Fallback）

默认网络端点明文声明于 [`quantfunc/config.default.json`](quantfunc/config.default.json)（`server_url` 与 `fallback_endpoints`），绝不隐藏在 Python 代码中：

- **主节点（`server_url`）：** `https://service.quantfunc.com`（Cloudflare 全球边缘）。
- **可选区域中继（`fallback_endpoints`）：** `["https://service.quantfunc.cn"]`，回源至同一 **AWS 美国服务器** 并执行同等 TLS 证书钉扎与加密签名校验；仅在 Cloudflare 不可达地区（如中国大陆）且仅在显式联网鉴权路径中使用。
- **关闭或覆盖方式**（严格优先级：显式参数 > 环境变量 > 用户 `config.json` > `quantfunc/config.default.json` > `()`）：
  - 在 `~/.config/quantfunc/config.json` 中设置 `"fallback_endpoints": []`（或移除 `quantfunc/config.default.json` 中的条目）。只要用户 `config.json` 中存在该键，哪怕值为 `[]` 也会立即生效且绝不回退默认文件；`quantfunc auth set-key` / `clear-key` 会完整保留该字段与注释。
  - 或设置环境变量 `QF_FALLBACK_ENDPOINTS=""`（亦支持 `"[]"`、`"none"`、JSON 数组或逗号分隔 `https://` 源站 URL）。

### 第三方模型许可与非关联声明

- **仅提供本地推理与加速代码，不分发受限权重：** 本 SDK 仅提供本地推理与 CUDA 加速接口代码，**不包含、不托管亦不分发**任何受限第三方模型权重或人脸检测/识别 `.onnx` 权重。
- **上游模型许可说明：** 用户须自行按各自上游官方许可获取并合规使用第三方模型权重：
  - **非商用上游许可模型：** **Ideogram 4.6 dev**（`Ideogram 4.6 Non-Commercial License`）、**Bria FIBO 2.0 / 1.5**（非商业 / CC BY-NC 4.0 条款）、**Qwen-Image-2.1**（`Qwen Research License`）以及 **FLUX.2 `[dev]`** / **FLUX.2 `[klein] 9B`**（含历史 **FLUX.1 `[dev]`** / **Kontext-dev**，FLUX 非商业许可）。
  - **含上游条款的社区协议模型：** **FLUX.3 Image**（`FLUX Kommunity License`）、**Krea-2**、**LTX-2.5** 以及 **MiniMax-H3** / **MiniMax-H3-Image**（`MiniMax-H3 Community License`）。
  - **宽松开源 Apache-2.0 / MIT 模型：** **MOSS-Image**、**FLUX.2 `[klein] 4B`**、**Qwen-Image** / **Qwen-Image-2512** / **Qwen-Image-Edit-2511**、**Wan 2.2**、**SCAIL-2**（Apache-2.0 / MIT）、**Z-Image**、**PS-SR**、**SeedVR2**、**RelayVSR**、**FlashVSR**（其中 `TCDecoder` 为 MIT）、**Kandinsky ImageSR 2.0**（MIT，配套 FLUX.1-schnell VAE 为 Apache-2.0）与 **Kandinsky 6.0 Video SR 2.0**（MIT / Apache-2.0，配套 KVAE-3D 为 Apache-2.0）。
- **InsightFace 预训练权重非商声明（`quantfunc.enhance` / Face Refine v2）：** InsightFace 上游代码采用 **MIT 协议**，但对应预训练 ONNX 权重（`2.5g_bnkps.onnx` SCRFD-2.5G 检测与 `w600k_mbf.onnx` ArcFace 身份编码 / `buffalo_m.zip`）受上游 **Non-Commercial Research Only（仅限非商业研究）** 约束；本 SDK 不打包亦不自动下载任何 `.onnx` 权重。
- **非关联声明（Non-Affiliation）：** 本 SDK 及 QuantFunc 与上述任何第三方模型提供方（包括 **NVIDIA**、**Ideogram AI, Inc.** 与 **InsightFace / DeepInsight**）均无隶属、背书或赞助关系。所有第三方产品名、模型名与商标均归各自权利人所有。

---

## 最近更新

完整双语更新历史见 [`CHANGELOG.md`](CHANGELOG.md)。

### SDK 0.1.13 · Engine 0.0.31

- **冷启动、原生多模态 `FastClipEncoder`、硬件视频混流与全档低显存稳定性（`0.1.13`）：** 在 `FastClipEncoder` 中新增原生 CUDA 多模态视觉编码与异步预加载/预热机制，RTX PRO 6000 上 MiniMax-H3 `1344×768` 362 帧音视频冷启动直降 **`14.0 秒`**（`66.9 s → 52.9 s`）、稳态端到端达 **`38.9 秒`**；`export_av_mp4` 新增硬件 `h264_nvenc` 自动探测与 `libx264` / PyAV 无缝回退（保留原始单/双声道音轨）；全面对齐 `6 GB – 96 GB` Linux 与 Windows WDDM 自适应显存/内存驻留（Windows WDDM 活跃显存利用率 `96.5%–97.8%`、`0` OOM、`0.0 MiB` 释放漂移）。
- **`Kandinsky ImageSR 2.0` 与 `Kandinsky 6.0 Video SR 2.0` 超分管线（`0.1.13`）：** 新增 `QuantFuncKandinskyImageSRTransformer`、`QuantFuncKandinskyImageSRPipeline`、`load_kandinsky_imagesr_pipeline`、`validate_kandinsky_imagesr_checkpoint`（支持 Base 4B 与 Flash 2B、27 组默认 / 26 档时间步、5 级二项式 Wavelet 色彩校正）及 `QuantFuncKandinskyVideoSRTransformer`、`QuantFuncKandinskyVideoSRPipeline`、`load_kandinsky_vsr_pipeline`、`validate_kandinsky_vsr_checkpoint`（支持 2 步蒸馏与 Teacher 多步、`2x`/`2.25x`/`4x`、KVAE-3D + 可选单句柄 `Kandinsky3D` 潜空间放大器、有理数精确帧率重采样与音轨裁剪保留及按实例 `request_scope` 显存清理）。
- **`SCAIL-2` 支持、`Engine 0.0.31` 会话选项、实时鉴权刷新与签名清单强制校验（`0.1.13`）：** 新增 `QuantFuncScail2Transformer3DModel`、`QuantFuncScail2Pipeline`、`load_scail2_pipeline`、`build_scail2_sigmas` 与 `extract_scail2_mask_to_28ch`（`SCAIL-2` 14B 纯视频架构）；将 `SESSION_OPTIONS_ALLOWLIST` 扩展至 `50`（新增 `Engine >= 0.0.31` 门控的 `ref_mask_flag` 与 `step_cache_diff_beta`、`CacheConfig.step_cache_diff_beta` 与 `FORBIDDEN_CREATE_KEYS=26`）；支持 `save_api_key` / `clear_api_key` 后即时刷新已加载原生库的鉴权缓存并补齐试用/授权错误引导元数据；退役旧版无签名清单回退端点，统一要求签名清单信封；升级 `QF_SDK_EXPECTED_ENGINE_VERSION` 至 `"0.0.31"`（内置 `engine_manifest.json` 已锚定正式发布的 Engine `0.0.31`）。

### SDK 0.1.12 · Engine 0.0.30

- **多卡真不等长 `CFG Parallel`、多卡 VAE 与管线默认收敛（`0.1.12`）：** 新增 44 键会话白名单 `cfg_context_pairs` 与双分支上下文标识追踪，全面打通全部 13 个 DiT 家族（3 大视频家族 + 全 10 个图像模型）多卡不等长 `B=2` 并行推理（对旧版引擎自动降级）；完善全 10 个图像管线加载器与视频/超分管线（`LTX-2.5`、`Wan 2.2`、`VSR`、`PS-SR`、`OpenH3-Regenerate`）向原生 DiT 与 VAE 的 `parallel` / `devices` / `license_path` 精确分流透传，并在 `VSR` 与 `PS-SR` 严格禁配不支持的 `ulysses_sp`/`stage_split`；统一 `MiniMax-H3` 默认调度与采样器（`schedule="standard"`，`load_minimax_h3_pipeline` / `quantfunc serve` / `quantfunc render` 默认 `"lcm"`），并升级预期原生引擎版本至 `0.0.30`（`QF_SDK_EXPECTED_ENGINE_VERSION = "0.0.30"`）。

### SDK 0.1.11 · Engine 0.0.29

- **整数步数精修（`refine_steps`）、插件推广码透传、专业卡席位保护与 Engine `0.0.29` 稳定性更新（`0.1.11`）：** 在全 13 个 DiT 加载器、模型封装、`RuntimeOverrides` 与 CLI 新增直观整数步数参数 `refine_steps`（`0..64`、`--refine-steps`、`refine_steps_to_pct`），按会话总步数自动无损换算并完整向后兼容 `refine_step_pct`（同时传入二者将安全报错）；新增 `quantfunc.set_plugin_code()` / `quantfunc.get_plugin_code()`、`AuthConfig.plugin_promo_code` 及 `QUANTFUNC_PLUGIN_CODE` / `QF_PLUGIN_CODE` 环境变量透传至原生 `QFAuthConfig` 与 CLI `quantfunc license activate/refresh`（`X-QF-Plugin-Code`），补齐 `PRO_CARD_NOT_ALLOWED` 授权引导元数据，内置严格 8 位字母表清洗、非法输入静默忽略以及面向 Engine `0.0.28` / `0.0.29` 的 40B/48B 自动双向兼容（ABI `17`、`94` 符号）；配合 Engine `0.0.29` 专业卡席位预检、多代 GPU 推理稳定性及画面空间一致性改进。

### SDK 0.1.10 · Engine 0.0.28

- **MiniMax-H3 `simple` 调度预设与本地缓存刷新（`0.1.10`）：** 在 `H3_FLEX_SCHEDULES`（`build_h3_flex_sigmas` / `make_minimax_h3_two_stage_stages`）补齐 `"simple"`（`(1.0, 0.0)`）预设以适配单阶段 4 步 `res_multistep` 采样，并新增一次性静默刷新陈旧本地缓存条目（遵循离线模式保护）；直接复用 Engine `0.0.28`。

### SDK 0.1.9 · Engine 0.0.28

- **Fast CLIP（全 4 代卡实测 `1.87×–29.41×`）、多卡并行（`2× L40S` `1.85×`）、LTX-2.5 三路高速 VAE（SM86 `1.26×–1.43×`）、全 5 大超分/4K 放大、`LatentResizer3D`、Face Refine v2、步级精修参数化、Sealed/4-bit H3 Video VAE 与 R2 签名更新（`0.1.9`）：** 升级至 **94 符号 C-API（ABI `17`）**（`#1..#94`，缺失 `#86..#94` 的旧版 `< 0.0.28` 引擎安全抛 `UnsupportedError`）；新增 **`FastClipEncoder` / `load_fast_clip`**（7 套原生文本编码器架构覆盖 `Qwen3-4B/8B`、`Qwen3-VL-4B/8B/32B`、`Qwen2.5-VL-7B`、`Mistral-Small-3.1-24B`、`Llama-3-8B`、`Gemma-3-12B`、`Gemma-4-12B/31B`、`UMT5-XXL`，`Qwen3.5-9B` 暂未纳入 Phase 1；全四代卡实测 **`1.87×–29.41×`**，T4 上 `Gemma3-12B` `881.2 ms` [`0-OOM`] 跑通而原生 OOM + `quantfunc clip-convert`）、`ParallelConfig` 多卡并行（消费卡无 NVLink 最高提速 **`1.6–1.8×`**；`2× L40S` 实测 MiniMax-H3 FL2VA **`1.85×`**、PS-SR **`1.27×`** `47.00 dB`、Face Refine v2 **`1.15×`** `99.0 dB`）、**LTX-2.5 完整 3-VAE 原生高速 VAE**（SM86 A10 实测 **`1.26×–1.43×`** 且 `<= 5,632 MiB`，SM75/SM89/SM120 合并待测）、4-SM 原生 **`LatentResizer3D`**（`minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors`，Python SDK 与 ComfyUI 统一默认 `2.0×`）、**NVIDIA `QuantFuncOpenH3RegeneratePipeline`**（已通过 SM120/SM89/SM86 实测：SM120 原生 4K **`1.74×`**、SM89 **`1.57×` 稳态〔`1.44×` 冷启〕**〔`115.97 s → 73.93 s`，`PSNR 25.78 dB`、`SSIM 0.8962`、`LPIPS 0.054`（48 GB 2-tile VAE 解码），6 GB 压测 `4.78 GiB` 增量 / `5.75 GiB` 总峰值 `0-OOM`〕、SM86 `226.39 s` `0-OOM`；SM75 待实测〔原生 OOM；超过 40 分钟评测上限〕）、**`QuantFuncPSSRPipeline`**（SM120 **`1.90×`** `40.70 dB` / SM89 **`2.02×`** / SM86 & SM75 `0-OOM`；`2× L40S` **`1.27×`** `47.00 dB`）、**`QuantFuncSeedVR2Pipeline`**（SM120 **`2.63×`** / SM89 **`2.72×`** / SM86 **`1.09×`** 稳态 / SM75 `96.74 s` `0-OOM`，6 GB 压测 **`4.83–5.55 GiB` PASS 4/4 SM**〔`T4 4.83` / `A10G 4.92` / `L40S 5.33` / `RTX PRO 6000 5.55`〕） / **`QuantFuncRelayVSRPipeline`**（`x4` 全 4 代卡实测稳态 **`1.32×–1.57×`** / 冷启 **`1.75×–8.12×`**，`45.18–47.03 dB`） / **`QuantFuncFlashVSRPipeline`**（SM120 **`7.98×`** / SM89 **`4.66×`** / SM86 & SM75 `0-OOM`）、**`FLUX.2 Klein 9B`**（全 4 代卡实测 **`2.04×`** T4 / **`1.99×`** A10G / **`3.32×`** L40S / **`23.46×`** SM120）与 4-bit DiT 分块实测提速（**`1.41×–2.12×`** 对比 `INT8 ConvRot`）、**Face Refine v2** + 全 13 个 DiT Loader 显式 `refine_step_pct` / `refine_step_anchor`（MOSS-Image 默认步 0 精修）、**Sealed 与 4-bit MiniMax-H3 Video VAE** 原生编解码支持（`load_vae()` 与 `QuantFuncMiniMaxH3VideoVAE`）、静态 `engine_manifest.json`（`--mirror auto|global|cn`，现已上线固定公钥签名 R2 清单 + 双下限防降级 + 全文件 SHA-256；下个版本即将上线 Google Cloud 与 SSL.com 硬件托管联合认证的 Windows `MYNDEER LLC` Authenticode + RFC 3161 时间戳，待清单开启后经原生 Win32 `WinVerifyTrust` 自动强制校验）、`--print-gpu-id` 与 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。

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
