# Changelog · 更新日志

All notable changes to **QuantFunc Python SDK** are documented in this file.  
本文件记录 **QuantFunc Python SDK** 的主要版本更新内容（中英双语）。

---

## [0.1.8] - 2026-12-12 (Engine 0.0.27)

> Release tag: `v0.1.08-engine-0.0.27` · Package version: `0.1.8` · Engine: `0.0.27`

### English

- **7 New Model Families (13 Built-In Architectures Total):**
  - Added full L1/L2/L4 model wrappers, pipelines, presets, checkpoint converters, and CLI support for `FLUX.2`, `FLUX.3`, `Qwen-Image` / `Qwen-Image-Edit`, `Wan 2.2` (A14B T2V/I2V dual-expert & TI2V-5B), `Ideogram 4.6`, `Z-Image` / `Z-Image-Turbo` / `Z-Image-Omni`, and `FIBO 2.0` (`Engine >= 0.0.27`).
  - Enabled one-switch `refs_speedup=True` across all 10 supported model families (`MiniMax-H3`, `MiniMax-H3-Image`, `Qwen-Image-2.1`, `MOSS-Image`, `FLUX.2`, `FLUX.3`, `Qwen-Image`, `Ideogram 4.6`, `Z-Image`, `FIBO 2.0`) with patch-size-aware grid alignment.
- **Audio Reference `refs_speedup` & Bidirectional Audio/Video Isolation:**
  - Added dedicated audio condition selection (`AudioSelectConfig`, `AudioCondKeepEntry`, `NativeAudioCodecProvider`, `CustomAudioMaskProvider`, `compute_audio_condition_masks_parallel`) with GPU/CPU bit-aligned `float64` FFT spectral-flux + energy scoring and independent audio/video selection budgets so audio reference compression never perturbs video reference tokens (and vice versa).
- **Universal Native Fast VAE (`QuantFuncVAE` / `QuantFuncFastVAE` / `load_vae`) & H3-Aligned Sparsity:**
  - Added universal 2D/3D native VAE decode and optional `qf_vae_encode*` native encode C-API bindings (`NativeVaeHandle`, `LazyNativeVaeHandle`, `has_native_vae_encode_api`, `device_supports_native_bf16`) with H3-aligned spatial/temporal sparsity (`Engine >= 0.0.27`, ABI `16u`) alongside Conv-ResNet 4D/5D `int8_tensorwise` checkpoint conversion and `--verify`.
- **Zero Automatic Network Pulls & Explicit Manual `quantfunc update`:**
  - Disabled automatic engine downloads and background update checks across all loaders and CLI entrypoints (`auto_install=False` default; `QF_AUTO_UPDATE` retained only as a deprecated no-op).
  - Added explicit `quantfunc update` CLI (`--check`, `--dry-run`, `--engine-only`, `--upgrade-pkg`, `--pkg-spec`, `--allow-private-mirror`, `--json`) with dual-stack IP+DNS anti-SSRF validation and `HTTPS_PROXY` tunnel verification.
- **Dual-Transformer Weight Transfer & Peer Handoff Scheduling:**
  - Added `EngineConfig.keep_host_backup`, session `release_on_last_step` / `peer_policy`, automatic multi-transformer per-transformer `StagedSchedule(use_cursor_indexing=True)` in `attach_session_hooks`, and cross-transformer stage handoff in `MultiStageRunner`.
- **Native Region Detection/Refinement (`quantfunc.enhance`), Universal `face_refine` & 57-Symbol C-API (`Engine >= 0.0.27`):**
  - Extended the optional C-API with 4 `qf_enhance_*` symbols (`25` required core + optional VAE/callback/`4` enhance = `57`-symbol ABI; `has_native_enhance_api`, `bind_optional_enhance`) and added model-agnostic Layer-3 `quantfunc.enhance` (`FaceDetectConfig`, `RegionRefineConfig`, `FaceRefineConfig`, `RegionTrackBundle`, `SdkRefineBackend`, `detect_face_tracks`, `refine_regions`, `solve_progressive_sigmas`, `progressive_handoff_av`).
  - Wired optional `face_refine` / `region_track` and `apply_face_refine` across all 14 pipelines (all 13 model families + two-stage / `ServingPipeline`), preserving RGBA alpha channels and sibling audio outputs.
- **FP32 2D/3D `MiniMaxH3NeuralLatentUpscaler` (`SHARPNESS_DEFAULT=1`) & H3 4-Step Zero-Restart Progressive Handoff:**
  - Upgraded `MiniMaxH3NeuralLatentUpscaler` to FP32-default compute with automatic 2D/3D checkpoint detection and `SHARPNESS_DEFAULT = 1` (aligned with `quantfunc render --upscaler-sharpness`), and added 4-step zero-restart MiniMax-H3 progressive AV continuation (`build_h3_progressive_sigmas`, `handoff_h3_progressive_av`).

### 简体中文

- **新增 7 大模型家族（内置架构增至 13 款）：**
  - 完整支持 `FLUX.2`、`FLUX.3`、`Qwen-Image` / `Qwen-Image-Edit`、`Wan 2.2`（A14B 双专家 T2V/I2V 与 TI2V-5B）、`Ideogram 4.6`、`Z-Image` / `Z-Image-Turbo` / `Z-Image-Omni` 与 `FIBO 2.0`（要求 `Engine >= 0.0.27`）。
  - 一键参考图加速 `refs_speedup=True` 扩展至全部 10 款支持架构并支持参考图 patch 对齐。
- **音频参考 `refs_speedup` 与双向音视频严格隔离：**
  - 新增音频条件选择配置与原生音频打分器（`AudioSelectConfig`、`AudioCondKeepEntry`、`NativeAudioCodecProvider`、`CustomAudioMaskProvider`、`compute_audio_condition_masks_parallel`），采用 GPU/CPU 高精度对齐的 `float64` FFT 频谱变化 + 能量评分，并与视觉参考选择掩码完全隔离，确保音频参考加速零污染视频支路。
- **通用原生加速 VAE（`QuantFuncVAE` / `QuantFuncFastVAE` / `load_vae`）与 H3 对齐稀疏策略：**
  - 新增通用 2D/3D 原生 VAE 解码与可选 `qf_vae_encode*` 编码绑定（`NativeVaeHandle`、`LazyNativeVaeHandle`、`has_native_vae_encode_api`、`device_supports_native_bf16`），支持与 MiniMax-H3 对齐的空间/时间稀疏解码策略（`Engine >= 0.0.27`、ABI `16u`），并支持 Conv-ResNet 4D/5D `int8_tensorwise` 权重转换与 `--verify`。
- **零自动拉取与显式手动 `quantfunc update`：**
  - 全链路默认关闭自动下载引擎与后台更新探测（`auto_install=False`；`QF_AUTO_UPDATE` 仅保留弃用空操作兼容）。
  - 新增显式手动 `quantfunc update` 命令（支持 `--check`、`--dry-run`、`--engine-only`、`--upgrade-pkg`、`--pkg-spec`、`--allow-private-mirror`、`--json`），内置双栈 IP+DNS 反 SSRF 校验与 `HTTPS_PROXY` 隧道安全检查。
- **双 Transformer 权重协同与接力调度：**
  - 新增 `EngineConfig.keep_host_backup`、会话级 `release_on_last_step` / `peer_policy`、`attach_session_hooks` 多 Transformer 独立游标分阶段调度，以及 `MultiStageRunner` 跨 Transformer 阶段交接。
- **原生人脸/区域检测精修（`quantfunc.enhance`）、全 14 管线 `face_refine` 与 57 符号 C-API（`Engine >= 0.0.27`）：**
  - 新增 4 个可选 `qf_enhance_*` C-API 符号（`25` 核心 + 可选 VAE/回调/`4` 增强 = `57` 符号 ABI；`has_native_enhance_api`、`bind_optional_enhance`），并新增模型无关 Layer-3 `quantfunc.enhance` 模块（`FaceDetectConfig`、`RegionRefineConfig`、`FaceRefineConfig`、`RegionTrackBundle`、`SdkRefineBackend`、`detect_face_tracks`、`refine_regions`、`solve_progressive_sigmas`、`progressive_handoff_av`）。
  - 在全部 14 条管线（13 款模型家族 + 两阶段与 `ServingPipeline`）接入可选 `face_refine` / `region_track` 与 `apply_face_refine`，无损保留 RGBA Alpha 通道与同级音频输出。
- **FP32 2D/3D `MiniMaxH3NeuralLatentUpscaler`（`SHARPNESS_DEFAULT=1`）与 H3 4 步零重启渐进衔接：**
  - `MiniMaxH3NeuralLatentUpscaler` 升级为默认 FP32 计算并自动识别 2D/3D 权重，统一默认锐度 `SHARPNESS_DEFAULT = 1`（同步 `quantfunc render --upscaler-sharpness`）；新增 MiniMax-H3 4 步零重启音视频渐进衔接接口（`build_h3_progressive_sigmas`、`handoff_h3_progressive_av`）。

---

## [0.1.7] - 2026-12-11 (Engine 0.0.26)

> Release tag: `v0.1.07-engine-0.0.26` · Package version: `0.1.7` · Engine: `0.0.26`

### English

- **One-Switch Reference Token Speedup (`refs_speedup`) & Condition Selection (`ConditionSelectConfig`):**
  - Added one-switch `refs_speedup=True` across `from_pretrained`, `set_refs_speedup()`, all 4 supported pipeline loaders (`MiniMax-H3`, `MiniMax-H3-Image`, `Qwen-Image-2.1`, `MOSS-Image`), `RuntimeOverrides` / `request_scope` / `ServingPipeline` / `POST /v1/generate`, and CLI (`quantfunc render --refs-speedup` & `quantfunc serve --refs-speedup`), with strict fail-closed validation on unsupported architectures (`Krea-2`, `LTX-2.5`).
  - Added pure-stdlib L1 helpers `build_refs_speedup_config(...)` and `resolve_refs_speedup_schedule(...)` with automatic adaptive dense-tail scheduling for MiniMax-H3 (including two-stage `make_minimax_h3_two_stage_stages` Stage 1 non-terminal and Stage 2 terminal schedules) and strict zero-merge precedence whenever an explicit `condition_select` is configured.
  - Added GPU-accelerated `native_mb` condition mask scoring (`NativeMacroblockProvider`, `CustomMaskProvider`, `compute_condition_masks_parallel`) with bounded LRU caching, parallel VAE-encode overlap, and `set_ref_pixels(...)` / MOSS-Image reference pixel normalization; text-only and disabled runs emit zero selection keys for full `Engine 0.0.25` backward compatibility while active selection enforces `Engine >= 0.0.26` fail-closed.
  - Updated MiniMax-H3 two-stage CLI split defaults (`--steps <= 5` defaults to `split_step = 1` for 4-step `1+3` workflows; `6..10` keeps `3`) and added `--split-step INT` override.
- **Load Progress Callback (`set_load_progress_callback`):**
  - Exported `set_load_progress_callback` and `has_load_progress_callback_api` from `quantfunc` and `quantfunc.native` for real-time checkpoint load progress reporting (backward compatible with older engines).
- **Scoped LoRAs, High-Rank Support & `ref2v_` Preflight Alignment:**
  - Added dual-bucket LoRA scope support (`LoRAEntry.scope`, `Engine >= 0.0.26` fail-closed when non-`auto`), strict `lora_alpha` metadata parsing, high-rank LoRA support (`rank > 512`), and filename-precedence `ref2v_` trunk mismatch detection in `preflight_lora`.
- **Native 4-Bit & Multi-Platform Compatibility:**
  - Aligned with `Engine 0.0.26` native 4-bit and quantized runtime enhancements across `SM75` / `SM86` / `SM89` / `SM120` (Linux & Windows, CUDA 12/13).

### 简体中文

- **一键参考图加速（`refs_speedup`）与条件 Token 选择（`ConditionSelectConfig`）：**
  - 在 `from_pretrained`、`set_refs_speedup()`、4 个支持模型管线加载器（`MiniMax-H3`、`MiniMax-H3-Image`、`Qwen-Image-2.1`、`MOSS-Image`）、`RuntimeOverrides` / `request_scope` / `ServingPipeline` / `POST /v1/generate` 以及 CLI（`quantfunc render --refs-speedup` 与 `quantfunc serve --refs-speedup`）全面新增一键 `refs_speedup=True` 开关，并在不支持的架构（`Krea-2`、`LTX-2.5`）上严格 fail-closed 拒收。
  - 新增纯标准库 L1 工具 `build_refs_speedup_config(...)` 与 `resolve_refs_speedup_schedule(...)`，为 MiniMax-H3 自动适配单阶段与两阶段（`make_minimax_h3_two_stage_stages` Stage 1 非终态 / Stage 2 终态）密集尾部调度；当用户显式传入 `condition_select` 时严格按显式配置优先且零合并隔离。
  - 支持 GPU 加速的 `native_mb` 参考条件打分（`NativeMacroblockProvider`、`CustomMaskProvider`、`compute_condition_masks_parallel`）、有界 LRU 缓存、与 VAE 编码并行重叠，以及 `set_ref_pixels(...)` / MOSS-Image 参考像素自动归一化；纯文本或关闭态零额外协议字段，保持兼容 `Engine 0.0.25`，启用时严格校验 `Engine >= 0.0.26`。
  - 调整 MiniMax-H3 两阶段 CLI 默认切分点（`--steps <= 5` 默认 `split_step = 1`，适配 4 步 `1+3`；`6..10` 保持 `3`）并新增 `--split-step INT` 参数。
- **权重加载进度回调（`set_load_progress_callback`）：**
  - 在 `quantfunc` 与 `quantfunc.native` 导出 `set_load_progress_callback` 与 `has_load_progress_callback_api`，支持实时上报模型加载进度并向后兼容旧版引擎。
- **分域 LoRA、高秩支持与 `ref2v_` 预检对齐：**
  - 新增分域 LoRA 作用域支持（`LoRAEntry.scope`，显式作用域要求 `Engine >= 0.0.26`）、严格 `lora_alpha` 元数据解析、高秩 LoRA 支持（`rank > 512`），以及 `preflight_lora` 文件名优先的 `ref2v_` 主干冲突识别。
- **原生 4-bit 与全平台引擎对齐：**
  - 完整对齐 `Engine 0.0.26` 在 `SM75` / `SM86` / `SM89` / `SM120`（Linux & Windows，CUDA 12/13）上的原生 4-bit 与量化加速能力。

---

## [0.1.6] - 2026-12-09 (Engine 0.0.25)

### Added · 新增
- **ConvRot INT8 Checkpoint Inspector & Converter (`quantfunc.core.checkpoint_convert` / `quantfunc convert-checkpoint` / `convert-int8`):**
  - Added model-agnostic ConvRot-256 symmetric per-row INT8 checkpoint inspection and conversion across 8 QuantFunc-supported architectures (`krea2`, `ltx2`, `ltx2-connectors`, `minimax-h3`, `minimax-h3-image`, `qwenimage21`, `moss-image`, `h3-video-vae`) — zero third-party deps for `--inspect`, PyTorch-only for conversion and `--verify`, and exact `0/2/3/4/5/130` exit codes (`python3 -m quantfunc.core.checkpoint_convert` or `quantfunc convert-checkpoint` / `quantfunc convert-int8`).
  - Automatically handles BF16/FP16/FP32 floating-point inputs, scaled/unscaled FP8 (`E4M3` / `E5M2` across all 5 scale layouts, while dequantizing must-stay-dense/1D layers back to `--dense-dtype`), community INT8 lossless repack / ConvRot re-quantization, and bare INT8 explicit flags (`--assume-unrotated`, `--assume-rotated-gs256`) with atomic write, header self-check, and optional mathematical `--verify`.
  - Added bilingual guide [`docs/checkpoint-convert.md`](docs/checkpoint-convert.md); reuses native `Engine 0.0.25` without requiring engine upgrades (`tag: v0.1.06-engine-0.0.25`).
  - 新增通用 ConvRot-256 对称按行 INT8 权重检查与转换工具（`quantfunc convert-checkpoint`、别名 `quantfunc convert-int8` 以及独立入口 `python3 -m quantfunc.core.checkpoint_convert`）：`--inspect` 零第三方依赖瞬时检测，转换与 `--verify` 仅依赖 `torch`，支持 8 大架构家族、BF16/FP16/FP32 浮点与 5 种布局 FP8 权重、社区非标 INT8 自动规范化/重旋转，以及裸 INT8 显式保护（`--assume-unrotated` / `--assume-rotated-gs256`）；附双语指南 [`docs/checkpoint-convert.md`](docs/checkpoint-convert.md)，直接复用 Engine `0.0.25`。

## [0.1.5] - 2026-12-08 (Engine 0.0.25)

> Release tag: `v0.1.05-engine-0.0.25` · Package version: `0.1.5` · Engine: `0.0.25`

### English

- **Instant On-Demand VAE Loading (`QuantFuncMiniMaxH3VideoVAE`):** `from_pretrained(...)` and MiniMax-H3 pipelines now return in milliseconds without reserving GPU memory up front (`0 B` VRAM until first `decode()`; measured **`9.75 ms`** on 1.85 GiB, **`63.21 ms`** on 2.95 GiB, and **`163.66 ms`** on 4.85 GiB real checkpoints on RTX 4090, vs full-file startup waits).
- **Lower CPU Memory & Cleaner Lifecycle:** Reference-image encoding reads only the required encoder weights instead of loading the entire checkpoint into CPU RAM; unloading releases VRAM cleanly to `0 B` with exact bit-identical reload output; exiting a process or switching GPUs cleans up resources safely and reliably.
- **Safer Default (`pinned_memory` Off):** `pinned_memory` defaults to `False` across VAE and pipeline loaders (avoiding unnecessary host-memory pinning), alongside clean `vae_lazy` / `vae_pinned_memory` / `vae_offload_mode` options and strict input validation before loading weights.
- **Compatibility:** Reuses Engine `0.0.25` (no re-download needed if already installed); backward compatible with `0.0.24` engines for existing models.

### 简体中文

- **VAE 极速按需加载（`QuantFuncMiniMaxH3VideoVAE`）：** `from_pretrained(...)` 与 MiniMax-H3 管线加载改为毫秒级返回、解码前 **`0 B`** 显存占用（RTX 4090 实测真实权重冷加载：`1.85 GiB` 仅 **`9.75 ms`**、`2.95 GiB` 仅 **`63.21 ms`**、`4.85 GiB` 仅 **`163.66 ms`**）。
- **更省内存与更稳健的资源回收：** 参考图编码按需读取所需权重，不再整包读入 CPU 内存；卸载后显存彻底归零、重载结果完全一致；多卡切换与进程退出时的资源回收更安全可靠。
- **更稳妥的默认设置：** VAE 与管线加载默认关闭 `pinned_memory`（`False`），避免不必要的锁页内存占用；提供统一的 `vae_lazy` / `vae_pinned_memory` / `vae_offload_mode` 参数与前置参数校验。
- **兼容性：** 直接复用 Engine `0.0.25`（已安装无需重复下载）；既有模型持续兼容 `0.0.24` 引擎。

---

## [0.1.4] - 2026-12-08 (Engine 0.0.25)

> Release tag: `v0.1.04-engine-0.0.25` · Package version: `0.1.4` · Engine: `0.0.25`

### English

- **New Models (`100% Offline, No API Key`):**
  - Added full Python pipeline, preset, and CLI support (`quantfunc render` / `serve`) for **MOSS-Image** (`load_moss_image_pipeline`, [`examples/moss_image_t2i.py`](examples/moss_image_t2i.py)) and **MiniMax-H3-Image** (`load_minimax_h3_image_pipeline`, [`examples/minimax_h3_image_t2i.py`](examples/minimax_h3_image_t2i.py)), including text-to-image and multi-reference editing.
  - Measured speedups vs Stock ComfyUI (RTX 40-class / SM89): **MOSS-Image `1.20×` (`INT8 ConvRot`) / `1.29×` (`A8W4`)**, **MiniMax-H3-Image `1.11×` (`INT8 ConvRot`) / `1.24×` (`A8W4`)**.
- **Faster MiniMax-H3 Video & Image VAE (`QuantFuncMiniMaxH3VideoVAE`):**
  - One-line drop-in via `vae_path=...` across MiniMax-H3 video and image pipelines, with automatic fallback and full VRAM release on unload:
  - Lightweight video VAE: **`1.31×–6.24×`** faster decode (`52.47–54.83 dB` PSNR vs Python baseline, `124f 768×768`).
  - Standard video VAE: **`1.07×–1.33×`** faster decode (`52.72–55.75 dB` PSNR) and **`1.95×–2.15×` lower peak VRAM** (`6.84–7.39 GiB` vs `13.33–15.37 GiB`).
  - Image VAEs: **`54.77–71.5 dB`** PSNR with **`14.4%–19.0%` lower peak VRAM** (`1024×1024`), and exact reload consistency.
- **6 GB+ Low-VRAM & Zero-OOM Stability:**
  - Verified zero-OOM with MiniMax-H3 `INT8` + LoRA + native video VAE (`124f`) at **`5.5 GiB`** free VRAM (`0 B` resident after unload) and **`11/11`** end-to-end workflows on Windows RTX 5060 Ti 8 GB (`6,499–7,749 MiB` peak VRAM).
  - Added `transformer.preflight_lora(...)` compatibility checks before execution so mismatched LoRAs fail cleanly without crashing.
- **Fast Mid-Run Cancellation:**
  - Added `quantfunc.CancelledError` and cancellation callback support (**`~0.27 s`** abort latency at `768p`), backward compatible with older engines.
- **Cleaner Audio Quality:**
  - Significantly improved LTX-2.5 audio fidelity under default `auto` mode — reducing speech error by **`65.6%`** (SM89), **`30.1%`** (SM120), and **`28.7%`** (SM75) with unchanged step speed.
- **ComfyUI Feature Parity, CLI & HTTP Serving:**
  - Added two-stage HD upscaling (`MiniMaxH3NeuralLatentUpscaler`), flexible 6–10 step schedules, video resolution helpers, native `H.264 + AAC` MP4 export (`export_av_mp4`), `quantfunc render` / `serve` / `auth clear-key`, optional extras (`[serve]` / `[video]` / `[vae-fast]`), [`docs/NETWORK.md`](docs/NETWORK.md), and [`skills/quantfunc/SKILL.md`](skills/quantfunc/SKILL.md).
- **Installer & Compatibility Hardening:**
  - Improved CUDA library discovery on newer PyTorch releases (Linux & Windows, CUDA 12 & 13) with clean auto-install and backward compatibility.

### 简体中文

- **新增两大图像模型（100% 离线、无需 API Key）：**
  - 新增 **MOSS-Image**（`load_moss_image_pipeline`，[`examples/moss_image_t2i.py`](examples/moss_image_t2i.py)）与 **MiniMax-H3-Image**（`load_minimax_h3_image_pipeline`，[`examples/minimax_h3_image_t2i.py`](examples/minimax_h3_image_t2i.py)）完整管线、预设与 CLI 支持（`quantfunc render` / `serve`），覆盖文生图与多参考图编辑。
  - 对比 Stock ComfyUI 实测提速（SM89）：**MOSS-Image `1.20×`（`INT8 ConvRot`）/ `1.29×`（`A8W4`）**、**MiniMax-H3-Image `1.11×`（`INT8 ConvRot`）/ `1.24×`（`A8W4`）**。
- **MiniMax-H3 视频与图像 VAE 全面提速降显存（`QuantFuncMiniMaxH3VideoVAE`）：**
  - 通过 `vae_path=...` 一行接入，支持自动回退与卸载后完整释放显存：
  - 轻量视频 VAE：解码提速 **`1.31×–6.24×`**（`52.47–54.83 dB` PSNR，`124` 帧 `768×768`）。
  - 标准视频 VAE：解码提速 **`1.07×–1.33×`**（`52.72–55.75 dB` PSNR），峰值显存降低 **`1.95×–2.15×`**（`6.84–7.39 GiB` vs `13.33–15.37 GiB`）。
  - 图像 VAE：**`54.77–71.5 dB`** 高保真画质，峰值显存降低 **`14.4%–19.0%`**（`1024×1024`），重载结果完全一致。
- **6 GB+ 低显存稳跑与稳定性提升：**
  - MiniMax-H3 `INT8` + LoRA + 原生视频 VAE（124 帧）在 **`5.5 GiB`** 可用显存下实测零 OOM（卸载后常驻 `0` 字节）；Windows RTX 5060 Ti 8 GB 上 **`11/11`** 端到端工作流全部通过（峰值 `6,499–7,749 MiB`）。
  - 新增 `transformer.preflight_lora(...)`，LoRA 不匹配时提前清晰提示而不崩溃。
- **快速中途取消：**
  - 新增 `quantfunc.CancelledError` 与取消回调接口（`768p` 实测取消响应约 **`0.27 s`**），向后兼容旧版引擎。
- **音频质量显著提升：**
  - 默认 `auto` 模式下大幅提升 LTX-2.5 音频保真度，人声误差分别降低 **`65.6%`**（SM89）、**`30.1%`**（SM120）、**`28.7%`**（SM75），生成速度基本持平。
- **ComfyUI 特性对齐、CLI 与 HTTP 服务：**
  - 新增两阶段高清放大（`MiniMaxH3NeuralLatentUpscaler`）、6–10 步灵活调度、分辨率辅助、原生 `H.264 + AAC` MP4 导出（`export_av_mp4`）、`quantfunc render` / `serve` / `auth clear-key`、可选依赖组（`[serve]` / `[video]` / `[vae-fast]`）、[`docs/NETWORK.md`](docs/NETWORK.md) 与 [`skills/quantfunc/SKILL.md`](skills/quantfunc/SKILL.md)。
- **安装器与环境兼容性加固：**
  - 改进新版 PyTorch 环境下的 CUDA 依赖自动发现与校验（Linux & Windows，CUDA 12 / 13），安装更稳健。

---

## [0.1.3] - 2026-12-06 (`v0.1.03-engine-0.0.24`)

- **English:** Added automatic checkpoint detection and native 4-generation GPU support (`SM75` / `SM86` / `SM89` / `SM120`) for official ComfyUI `INT8 ConvRot`, `A8W4`, and `NVFP4` weights across MiniMax-H3, LTX-2.5, Krea-2, and Qwen-Image-2.1 (**100% offline, no API key**, **`1.09×–4.26×`** vs Stock ComfyUI, **`1.50×–2.86×`** vs Diffusers, up to **`−11.0 GiB`** VRAM, verified `2.19–3.61 GiB` low-VRAM runs). Added bilingual [`README_zh.md`](README_zh.md) and [`SECURITY.md`](SECURITY.md).
- **简体中文：** 新增四大模型系列官方 ComfyUI `INT8 ConvRot`、`A8W4` 与 `NVFP4` 权重自动识别与四代 GPU 原生加速（**全程 100% 离线、无需 API Key**，较 Stock ComfyUI 快 **`1.09×–4.26×`**、较 Diffusers 快 **`1.50×–2.86×`**、最高省 **`11.0 GiB`** 显存，低显存实测 `2.19–3.61 GiB`）；新增中文文档 [`README_zh.md`](README_zh.md) 与 [`SECURITY.md`](SECURITY.md)。

---

## [0.1.2] - 2026-12-03 (`v0.1.02-engine-0.0.22`)

- **English:** Unified speed/quality presets (`"off" | "balanced" | "quality" | "fast"`), updated default `attention_backend="auto"` (**`1.01×–1.18×`** faster end-to-end vs `0.0.21`), and improved MiniMax-H3 audio fidelity on RTX 20-series GPUs.
- **简体中文：** 统一速度/画质预设档位（`off` / `balanced` / `quality` / `fast`），升级默认 `attention_backend="auto"`（较 `0.0.21` 端到端提速 **`1.01×–1.18×`**），并改善 RTX 20 系显卡的 MiniMax-H3 音频质量。

---

## [0.1.1] - 2026-11-28 (`v0.1.1` · Engine `0.0.19`)

- **English:** Hardened process-exit resource cleanup and improved Linux host memory reliability on large models.
- **简体中文：** 加固进程退出时的显存/资源自动释放，提升 Linux 大模型内存分配稳定性。

---

## [0.1.0] - 2026-11-27 (`v0.1.0` · Engine `0.0.18`)

- **English:** Initial pure-Python SDK release with drop-in `diffusers` adapters for MiniMax-H3 AV, LTX-2.5 AV, Krea-2, and Qwen-Image-2.1, multi-stage runner, thread-safe HTTP serving (`examples/12_http_fastapi_server.py`), and automatic SHA-256 verified engine installer for Linux & Windows.
- **简体中文：** 首个纯 Python SDK 发布，支持 MiniMax-H3 AV、LTX-2.5 AV、Krea-2 与 Qwen-Image-2.1 即插即用加速，内置多阶段调度、线程安全 HTTP 服务（`examples/12_http_fastapi_server.py`）及支持 Linux / Windows 的自动引擎安装与 SHA-256 校验。
