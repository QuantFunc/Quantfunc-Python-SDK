# Changelog · 更新日志

All notable changes to **QuantFunc Python SDK** are documented in this file.  
本文件记录 **QuantFunc Python SDK** 的全部重要版本变更（中英双语）。

---

## [0.1.4] - 2026-12-08 (Engine 0.0.25)

> Release tag: `v0.1.04-engine-0.0.25` · Package version: `0.1.4` · Target Engine ABI: `0.0.25` (12u)

### English

- **New Model Families — `MOSS-Image` & `MiniMax-H3-Image` (`min_engine_version: "0.0.25"`):**
  - Added `QuantFuncMOSSImageTransformer2DModel`, `QuantFuncMOSSImagePipeline`, and `load_moss_image_pipeline` with dynamic `1x–4x` channel detection, 4-value `ref_latents_method` allowlist, `rope_options`, `context_attention_bias`, persistent request defaults, CLI parity (`quantfunc render/serve --model moss_image`), and [`examples/moss_image_t2i.py`](examples/moss_image_t2i.py).
  - Added `QuantFuncMiniMaxH3ImageTransformer2DModel`, `QuantFuncMiniMaxH3ImagePipeline`, and `load_minimax_h3_image_pipeline` with PDD anchor sigma interpolation (`build_h3_image_sigmas`), odd-size spatial padding/cropping, multi-reference image editing, fail-closed image-only checks, CLI parity (`--model minimax_h3_image`), and [`examples/minimax_h3_image_t2i.py`](examples/minimax_h3_image_t2i.py).
  - Added shared `resolve_pipeline_execution_device` and `infer_module_device_dtype` helpers to prevent unintended CPU fallback during pipeline loading.
- **Native C++ 4-SM H3 Video & Image VAE (`QuantFuncMiniMaxH3VideoVAE`):**
  - Added unified `QuantFuncMiniMaxH3VideoVAE` supporting optional 11-symbol `qf_vae_*` native C-API routing (`QF_VAE_BACKEND=auto|native|python`) with automatic PyTorch fallback and exact **`unload -> 0 -> reload`** VRAM lifecycle (`max_abs=0.0`, `acceptance_merged_4sm`).
  - **24L Sol `INT8 ConvRot` Video VAE:** **`1.31×–6.24×`** faster decode (`SM75 1.45×`, `SM86 1.31×`, `SM89 1.53×`, `SM120 6.24×`) at **`52.47–54.83 dB`** PSNR vs untiled same-architecture Python baseline (`124f 768×768`).
  - **Native 36L `ViT3D` `INT8 ConvRot` Video VAE:** **`1.07×–1.33×`** faster decode, **`52.72–55.75 dB`** PSNR, and **`1.95×–2.15×` lower peak VRAM** via default `16×16` tiling (`6.84–7.39 GiB` native vs `13.33–15.37 GiB` untiled same-architecture Python baseline, `124f 768×768`).
  - **MiniMax-H3-Image 24L `ViT2D` (`image_2d`, `1024×1024`):** **`54.77–71.5 dB`** PSNR and **`−14.4%` to `−19.0%` peak VRAM** vs Python (`SM120 −14.39%`, `SM89 −15.28%`, `SM86 −17.29%`, `SM75 −18.96%`), wired cleanly via `vae_path=...` in `load_minimax_h3_pipeline`, `load_minimax_h3_image_pipeline`, and MiniMax-H3 examples.
  - **`PH3-Image` (`36L PH3-ViT` / `ph3_image`):** Supported separately as an image VAE architecture alongside `24L ViT2D`.
- **Universal `>=6 GB` Zero-OOM, LoRA Block-Streaming Offload & Preflight:**
  - Added synchronous host OOM reclaim (`qf_set_host_oom_reclaim_cb`) and automatic `UserLoRABank` block-streaming LoRA offload (`max_abs=0.0` vs fused weights); verified zero-OOM across `MiniMax-H3 INT8 + LoRA + 24L Sol Native VAE 124f` at **`5.5 GiB` free VRAM** (`T4 SM75` & `A10G SM86`, `resident_after_unload_bytes=0`, physical retained `<= 62.0 MiB`) and **`11/11`** offline/`INT4` workflows on physical Windows 10 RTX 5060 Ti 8 GiB (`6,499–7,749 MiB` peak VRAM).
  - Added non-crashing `transformer.preflight_lora(...)` family/trunk mismatch checks, MiniMax-H3 `audio_ref_step_gating` & `audio_cond_noise_aug`, short-step Sol `plan_interval=1`, and Luma-Coring CAS (`apply_image_cas`).
- **Cooperative Cancellation (`CancelledError` / `qf_set_cancel_cb`):**
  - Added `QF_ERR_CANCELLED` (`9`), `quantfunc.CancelledError`, and optional `set_cancel_callback` / `has_cancel_callback_api` (**`0.271 s`** abort latency in Plan B Modal A10G SM86 `768p` mid-step cancel smoke; `0.269 s` in earlier RC smoke), fully backward-compatible with 25/37-symbol engines.
- **Lossless `Engine 0.0.25` Speedups & R7 LTX-2.5 Audio `INT8` Protection:**
  - Preserved clean LTX-2.5 audio under `attention_backend="auto"` (`i4xi8`), cutting `97f` speech cross-attention `xa rel_l2` vs FP16 reference by **`−65.6%` (SM89)**, **`−30.1%` (SM120)**, and **`−28.7%` (SM75)** compared to pre-R7 `auto` with **`−1.13%..+0.47%`** 121f latency parity across SM75–SM120.
  - Verified same-container SM89 L40S speedups vs Stock ComfyUI on **MOSS-Image** (`1.20×` `INT8 ConvRot`, `1.29×` `A8W4`) and **MiniMax-H3-Image** (`1.11×` `INT8 ConvRot`, `1.24×` `A8W4`).
- **ComfyUI Workflow Parity (`0.1.4` baseline), CLI & HTTP Serving:**
  - Added `MiniMaxH3NeuralLatentUpscaler` (LBH 2D v1), `build_h3_flex_sigmas` (6–10 steps), `FlowMatchLCMScheduler` (`sampler="lcm"`), `bislerp` interpolation, `resolve_video_resolution`, `encode_h3_image_latent`, native `H.264 + AAC` `export_av_mp4`, hardened `ensure_deterministic_scheduler`, Krea-2 8+3 (`denoise=0.3`), `SolConfig.from_profile` (`first_steps_dense=1`), expanded `normalize_attention_backend` aliases, `quantfunc render` / `serve` / `auth clear-key`, `[serve]`/`[video]`/`[vae-fast]` extras, [`docs/NETWORK.md`](docs/NETWORK.md), and [`skills/quantfunc/SKILL.md`](skills/quantfunc/SKILL.md).
- **Installer & `cublasLt` Sidecar Hardening:**
  - Hardened `_torch_cuda_plan` canonical path anchoring (including `libcublasLt.so.12`/`.13`) and unified `_so_cuda_major` ELF/PE mixed-CUDA detection across `cudart` / `cublas` / `cublasLt` (`libcublasLt.so.{12,13}` & `cublasLt64_{12,13}.dll`), installing into `~/.cache/quantfunc/engine/` (Linux) and `%LOCALAPPDATA%\quantfunc\engine\` (Windows) via `version.json` `sdk`/`sdk-12` (`0.0.08`).

### 简体中文

- **新增两大模型家族 —— `MOSS-Image` 与 `MiniMax-H3-Image`（要求 `Engine >= 0.0.25`）：**
  - 新增 `QuantFuncMOSSImageTransformer2DModel`、`QuantFuncMOSSImagePipeline` 与 `load_moss_image_pipeline`，支持 `1x–4x` 动态通道识别、4 项 `ref_latents_method` 白名单、`rope_options`、`context_attention_bias`、持久化请求默认值、CLI 全量支持及 [`examples/moss_image_t2i.py`](examples/moss_image_t2i.py)。
  - 新增 `QuantFuncMiniMaxH3ImageTransformer2DModel`、`QuantFuncMiniMaxH3ImagePipeline` 与 `load_minimax_h3_image_pipeline`，支持 PDD 锚点插值调度（`build_h3_image_sigmas`）、奇数潜空间尺寸补齐与裁剪、多参考图编辑、纯图模式失败关闭校验、CLI 支持及 [`examples/minimax_h3_image_t2i.py`](examples/minimax_h3_image_t2i.py)。
  - 新增共享设备解析辅助 `resolve_pipeline_execution_device` 与 `infer_module_device_dtype`，杜绝管线加载阶段意外回退 CPU。
- **原生 C++ 四平台 H3 视频与图像 VAE（`QuantFuncMiniMaxH3VideoVAE`）：**
  - 统一 `QuantFuncMiniMaxH3VideoVAE` 支持可选 11 符号 `qf_vae_*` 原生 C-API 路由（`QF_VAE_BACKEND=auto|native|python`），并在缺失原生符号或不支持场景下自动回退 PyTorch；实测 **`unload -> 0 -> reload`** 精确复现（**`max_abs=0.0`**，`acceptance_merged_4sm`）。
  - **24L Sol `INT8 ConvRot` 视频 VAE：** 对比同架构未分块 Python 基线（124 帧 `768×768`），四平台解码提速 **`1.31×–6.24×`**（SM75 `1.45×`、SM86 `1.31×`、SM89 `1.53×`、SM120 `6.24×`）、PSNR **`52.47–54.83 dB`**。
  - **原生 36L `ViT3D` `INT8 ConvRot` 视频 VAE：** 对比同架构未分块 Python 基线（124 帧 `768×768`），解码提速 **`1.07×–1.33×`**、PSNR **`52.72–55.75 dB`**，并通过默认 `16×16` 分块将峰值显存降低 **`1.95×–2.15×`**（`6.84–7.39 GiB` vs `13.33–15.37 GiB`）。
  - **MiniMax-H3-Image 24L `ViT2D`（`image_2d`，`1024×1024`）：** 对比 Python 参考实现达成 **`54.77–71.5 dB`** PSNR 且峰值显存降低 **`−14.4%` 至 `−19.0%`**（SM120 `−14.39%`、SM89 `−15.28%`、SM86 `−17.29%`、SM75 `−18.96%`），支持通过 `vae_path=...` 一行接入。
  - **`PH3-Image`（`36L PH3-ViT` / `ph3_image`）：** 与 `24L ViT2D` 分别独立支持并调度。
- **全系 `>=6 GB` 零 OOM、LoRA 分块流式卸载与加载前预检：**
  - 新增同步宿主 OOM 显存回收（`qf_set_host_oom_reclaim_cb`）及 `UserLoRABank` 自动分块流式卸载（对比融合权重 **`max_abs=0.0`**）；实测 `MiniMax-H3 INT8 + LoRA + 24L Sol 原生 VAE 124 帧` 在 **`5.5 GiB` 可用显存**（T4 SM75 / A10G SM86，卸载后常驻 `0` 字节、物理显存残留 `<= 62.0 MiB`）与物理机 Windows 10 RTX 5060 Ti 8 GiB（**`11/11`** 离线/`INT4` 端到端通过，峰值 `6,499–7,749 MiB`）均零 OOM。
  - 新增非崩溃式 `transformer.preflight_lora(...)` 家族/主干兼容性检查、MiniMax-H3 `audio_ref_step_gating` 与 `audio_cond_noise_aug`、短步数 Sol `plan_interval=1` 及亮度核心化（Luma-Coring）CAS。
- **协作式推理取消（`CancelledError` / `qf_set_cancel_cb`）：**
  - 新增 `QF_ERR_CANCELLED`（`9`）、`quantfunc.CancelledError` 与可选 `set_cancel_callback` / `has_cancel_callback_api`（Plan B Modal A10G SM86 `768p` 步中取消冒烟延迟 **`0.271 s`**；早先 RC 冒烟 **`0.269 s`**），完全兼容旧版 25/37 符号引擎。
- **Engine `0.0.25` 无损加速与 R7 LTX-2.5 音频 `INT8` 保护：**
  - 在默认 `attention_backend="auto"`（`i4xi8`）下保护 LTX-2.5 音频交叉注意力，对比 R7 前 `auto` 基线，`97f` 人声交叉注意力 `xa rel_l2`（vs FP16 参考）在 SM89/SM120/SM75 分别下降 **`−65.6%`**、**`−30.1%`**、**`−28.7%`**，同时 121 帧延迟在四平台保持 **`−1.13%..+0.47%`** 对等。
  - SM89 L40S 同容器对比 Stock ComfyUI 实测 **MOSS-Image**（`INT8 ConvRot` `1.20×` / `A8W4` `1.29×`）与 **MiniMax-H3-Image**（`INT8 ConvRot` `1.11×` / `A8W4` `1.24×`）全面领先。
- **ComfyUI 工作流对齐（`0.1.4` 基础）、CLI 与 HTTP 服务：**
  - 新增 `MiniMaxH3NeuralLatentUpscaler`（LBH 2D v1）、6–10 步 Flex 调度、`FlowMatchLCMScheduler`、`bislerp` 插值、`resolve_video_resolution`、`encode_h3_image_latent`、`export_av_mp4`（H.264 + AAC）、`ensure_deterministic_scheduler` 加固、Krea-2 8+3、扩展注意力别名归一化、`quantfunc render/serve/auth clear-key`、[`docs/NETWORK.md`](docs/NETWORK.md) 与 [`skills/quantfunc/SKILL.md`](skills/quantfunc/SKILL.md)。
- **安装器与 `cublasLt` Sidecar 加固：**
  - 修复 `_torch_cuda_plan` 锚点目录规范化（补充 `libcublasLt.so.12`/`.13` 锚定）并统一 ELF/PE `_so_cuda_major` 的 `cudart` / `cublas` / `cublasLt` 主版本一致性校验；按 `version.json` `sdk`/`sdk-12`（`0.0.08`）自动安装至 `~/.cache/quantfunc/engine/`（Linux）与 `%LOCALAPPDATA%\quantfunc\engine\`（Windows）。

---

## [0.1.3] - 2026-12-06 (`v0.1.03-engine-0.0.24`)

- **English:** Added automatic checkpoint format detection and native 4-SM support (SM75/SM86/SM89/SM120) for official ComfyUI `INT8 ConvRot`, `A8W4` (Mixed & Asymmetric), and SM120 `NVFP4` across MiniMax-H3, LTX-2.5, Krea-2, and Qwen-Image-2.1 (**100% offline with zero API key**, **`1.09×–4.26×`** vs Stock ComfyUI, **`1.50×–2.86×`** vs Diffusers, up to **`−11.0 GiB`** VRAM, verified `2.19–3.61 GiB` low-VRAM streaming). Added bilingual [`README_zh.md`](README_zh.md) and [`SECURITY.md`](SECURITY.md) offline guarantees.
- **简体中文：** 新增四大模型系列的官方 ComfyUI `INT8 ConvRot`、`A8W4`（混合与非对称）及 SM120 `NVFP4` 权重自动识别与四代 GPU 原生加速（**全程 100% 离线、无需 API Key**，较 Stock ComfyUI 快 **`1.09×–4.26×`**、较 Diffusers 快 **`1.50×–2.86×`**、最高省 **`11.0 GiB`** 显存，通过 `2.19–3.61 GiB` 低显存流式实测）；新增中文说明 [`README_zh.md`](README_zh.md) 与 [`SECURITY.md`](SECURITY.md)。

---

## [0.1.2] - 2026-12-03 (`v0.1.02-engine-0.0.22`)

- **English:** Synced all 36 Engine `0.0.22` `SPARSE_SUBKEY_ALLOWLIST` parameters, added `SPARSE_PROFILES` (`"off" | "balanced" | "quality" | "fast"`) and `SolConfig.from_profile(...)`, switched default `attention_backend="auto"` to `i4xi8` across all 4 consumer GPUs (`1.01×–1.18×` E2E speedup over `0.0.21`), fixed SM75 MiniMax-H3 BF16 audio quality with `[0, Pg)` INT8 prefix protection, and unified `QuantFunc INT4` outlier guards.
- **简体中文：** 同步 Engine `0.0.22` 全量 36 项稀疏参数并新增统一 `SPARSE_PROFILES`（`off`/`balanced`/`quality`/`fast`）与 `SolConfig.from_profile(...)`；默认 `attention_backend="auto"` 全面切换为 `i4xi8`（较 `0.0.21` 端到端提速 `1.01×–1.18×`）；修复 SM75 MiniMax-H3 BF16 音频路径与 `[0, Pg)` INT8 前缀保护，并统一 `QuantFunc INT4` 离群值门限。

---

## [0.1.1] - 2026-11-28 (`v0.1.1` · Engine `0.0.19`)

- **English:** Added `WeakSet` live-handle tracking with `atexit` shutdown draining and zero-lock-nesting `RLock` cyclic-GC hardening in `quantfunc.native.handle`, plus Engine `0.0.19` chunked (`<= 512 MiB`) Linux pinned-host allocation support.
- **简体中文：** 在 `quantfunc.native.handle` 中新增 `WeakSet` 句柄追踪与 `atexit` 自动清理及无锁嵌套 `RLock` 循环 GC 防死锁保护，并适配 Engine `0.0.19` Linux 分块（`<= 512 MiB`）锁页内存管理。

---

## [0.1.0] - 2026-11-27 (`v0.1.0` · Engine `0.0.18`)

- **English:** Initial layered (`L0 -> L4`) pure-Python SDK (`py3-none-any`) with drop-in `diffusers` adapters for MiniMax-H3 AV, LTX-2.5 AV, Krea-2, and Qwen-Image-2.1, ComfyUI-aligned `FlowMatchResMultistepScheduler` default (with `min_step_ratio=0.35` stiff-schedule guard), `MultiStageRunner`, `ServingPipeline` + FastAPI/stdlib HTTP serving (`examples/12_http_fastapi_server.py`), 0-sync context fingerprinting, and HTTPS + SHA-256 auto-installer with Windows locked-DLL rename-aside.
- **简体中文：** 首个 `L0 -> L4` 分层式纯 Python SDK（`py3-none-any`）发布，支持 MiniMax-H3 AV、LTX-2.5 AV、Krea-2 与 Qwen-Image-2.1 即插即用加速，默认对齐 ComfyUI `FlowMatchResMultistepScheduler`（含 `min_step_ratio=0.35` 刚性步长保护）、`MultiStageRunner` 多阶段调度、线程安全 `ServingPipeline` 与 FastAPI/stdlib HTTP 服务（`examples/12_http_fastapi_server.py`）、零同步上下文指纹及支持 Windows 锁定 DLL 改名替换的 HTTPS + SHA-256 自动安装器。
