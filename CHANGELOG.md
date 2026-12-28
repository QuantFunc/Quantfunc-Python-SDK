# Changelog · 更新日志

All notable changes to **QuantFunc Python SDK** are documented in this file.  
本文件记录 **QuantFunc Python SDK** 的主要版本更新内容（中英双语）。

---

## [0.1.13] - 2026-12-28 (Engine 0.0.31)

> Release tag: `v0.1.13-engine-0.0.31` · Package version: `0.1.13` · Engine: `0.0.31` · C-API ABI: `17` (`97` symbols, incl. optional `#97 qf_get_vram_telemetry_json`)

### English

- **Cold-Start, Native Multimodal `FastClipEncoder`, Hardware Video Muxing & Low-VRAM Stability:**
  - Added native CUDA multimodal vision encoding and asynchronous preloading/warmup in `FastClipEncoder` (cutting MiniMax-H3 `1344×768` 362-frame audio-video cold start by `14.0 s` to `52.9 s`, with `38.9 s` warm end-to-end on RTX PRO 6000); accelerated `export_av_mp4` with hardware `h264_nvenc` auto-probing (`libx264`/PyAV fallback, preserving mono/stereo audio); and aligned adaptive `6 GB – 96 GB` Linux & Windows WDDM VRAM/Host-RAM residency (`96.5%–97.8%` active WDDM utilization, `0` OOM, `0.0 MiB` leak drift).
- **`Kandinsky ImageSR 2.0` & `Kandinsky 6.0 Video SR 2.0` Super-Resolution Pipelines:**
  - Added `QuantFuncKandinskyImageSRTransformer`, `QuantFuncKandinskyImageSRPipeline`, `load_kandinsky_imagesr_pipeline`, `validate_kandinsky_imagesr_checkpoint` (Base 4B & Flash 2B, 27 creativity presets / 26 calibrated timesteps, 5-level binomial wavelet color correction) and `QuantFuncKandinskyVideoSRTransformer`, `QuantFuncKandinskyVideoSRPipeline`, `load_kandinsky_vsr_pipeline`, `validate_kandinsky_vsr_checkpoint` (Distilled 2-step & Teacher multi-step, `2x`/`2.25x`/`4x`, KVAE-3D + optional single-handle `Kandinsky3D` latent upscaler, exact rational FPS resampling & audio preservation, and per-instance `request_scope` VRAM cleanup).
- **`SCAIL-2` Video Family & Pipeline Support:**
  - Added `QuantFuncScail2Transformer3DModel`, `QuantFuncScail2Pipeline`, `load_scail2_pipeline`, `build_scail2_sigmas`, and `extract_scail2_mask_to_28ch` for the `SCAIL-2` 14B video-only architecture, expanding the SDK lazy export surface.
- **`Engine 0.0.31` Session Options & Version Pin:**
  - Expanded `SESSION_OPTIONS_ALLOWLIST` (`48 -> 50`) and `FORBIDDEN_CREATE_KEYS` (`26`) with Engine `>= 0.0.31`-gated `ref_mask_flag` and `step_cache_diff_beta` (`CacheConfig.step_cache_diff_beta`); bumped `QF_SDK_EXPECTED_ENGINE_VERSION` to `"0.0.31"` (bundled `engine_manifest.json` updated to released Engine `0.0.31`).
- **Live Auth Refresh, License Diagnostics & Signed Manifest Enforcement:**
  - Refreshed active native-library auth caches after `save_api_key` / `clear_api_key`, added trial/account diagnostic error metadata, and retired legacy unauthenticated manifest endpoint fallbacks in favor of signed manifest envelopes.
- **MiniMax-H3 Neural Latent Upscaler Default `bfloat16` Precision:**
  - `QuantFuncH3LatentUpscalerModel` now defaults to `bfloat16` compute precision on BF16-capable CUDA GPUs (compute capability `>= 8.0`, e.g., RTX 30/40/50 series) with Engine `>= 0.0.31`, while retaining `float32` on Engine `< 0.0.31`, older CUDA GPUs, and CPU.

### 简体中文

- **冷启动、原生多模态 `FastClipEncoder`、硬件视频混流与全档低显存稳定性：**
  - 在 `FastClipEncoder` 中新增原生 CUDA 多模态视觉编码与异步预加载/预热（RTX PRO 6000 上 MiniMax-H3 `1344×768` 362 帧音视频冷启动直降 `14.0 秒` 至 `52.9 秒`，稳态端到端 `38.9 秒`）；`export_av_mp4` 支持硬件 `h264_nvenc` 自动探测与 `libx264`/PyAV 回退（保留原始单/双声道音轨）；全面对齐 `6 GB – 96 GB` Linux 与 Windows WDDM 自适应显存/内存驻留（Windows WDDM 活跃显存利用率 `96.5%–97.8%`、`0` OOM、`0.0 MiB` 释放漂移）。
- **`Kandinsky ImageSR 2.0` 与 `Kandinsky 6.0 Video SR 2.0` 超分管线：**
  - 新增 `QuantFuncKandinskyImageSRTransformer`、`QuantFuncKandinskyImageSRPipeline`、`load_kandinsky_imagesr_pipeline`、`validate_kandinsky_imagesr_checkpoint`（支持 Base 4B 与 Flash 2B、27 组默认 / 26 档时间步与 5 级二项式 Wavelet 色彩校正）以及 `QuantFuncKandinskyVideoSRTransformer`、`QuantFuncKandinskyVideoSRPipeline`、`load_kandinsky_vsr_pipeline`、`validate_kandinsky_vsr_checkpoint`（支持 2 步蒸馏与 Teacher 多步、`2x`/`2.25x`/`4x`、KVAE-3D + 可选单句柄 `Kandinsky3D` 潜空间放大器、精确有理数帧率重采样与音轨保留及按实例 `request_scope` 显存清理）。
- **`SCAIL-2` 视频架构与管线支持：**
  - 新增 `QuantFuncScail2Transformer3DModel`、`QuantFuncScail2Pipeline`、`load_scail2_pipeline`、`build_scail2_sigmas` 与 `extract_scail2_mask_to_28ch`，支持 `SCAIL-2` 14B 纯视频架构并扩展顶层延迟导出。
- **`Engine 0.0.31` 会话选项与版本锚点：**
  - 将 `SESSION_OPTIONS_ALLOWLIST` 扩展至 `50`（`FORBIDDEN_CREATE_KEYS=26`），新增 `Engine >= 0.0.31` 门控的 `ref_mask_flag` 与 `step_cache_diff_beta`（`CacheConfig.step_cache_diff_beta`），并将 `QF_SDK_EXPECTED_ENGINE_VERSION` 升级至 `"0.0.31"`（内置 `engine_manifest.json` 已更新为正式发布的 Engine `0.0.31`）。
- **实时鉴权刷新、授权诊断与签名清单强制校验：**
  - 支持 `save_api_key` / `clear_api_key` 后即时刷新已加载原生库的鉴权缓存，补齐试用/账户相关错误引导元数据，并退役旧版无签名清单回退端点以统一要求签名清单信封。
- **MiniMax-H3 神经潜空间放大器默认 `bfloat16` 精度：**
  - `QuantFuncH3LatentUpscalerModel` 在 Engine `>= 0.0.31` 且支持 BF16 的 CUDA GPU（计算能力 `>= 8.0`，如 RTX 30/40/50 系列）上默认启用 `bfloat16` 计算精度（Engine `< 0.0.31`、旧卡与 CPU 保持 `float32`）。

---

## [0.1.12] - 2026-12-24 (Engine 0.0.30)

> Release tag: `v0.1.12-engine-0.0.30` · Package version: `0.1.12` · Engine: `0.0.30` · C-API ABI: `17` (`96` symbols)

### English

- **Variable-Length Multi-GPU CFG Parallelism (`cfg_context_pairs`):**
  - Added `"cfg_context_pairs"` (`SESSION_OPTIONS_ALLOWLIST` `43 -> 44`) and per-branch context identity / bias packaging across `QuantFuncBaseTransformer` (`_pack_cfg_parallel_b2`) with Engine `>= 0.0.30` version gating and safe serial fallback on `0.0.29`, enabling single-step `B=2` execution across all 3 video families (`Wan 2.2`, `MiniMax-H3`, `LTX-2.5`) and all 10 image transformer models (`FIBO 2.0`, `MOSS-Image`, `FLUX.2`, `FLUX.3`, `Ideogram 4.6`, `Z-Image`, `Qwen-Image`, `Qwen-Image-2.1`, `Krea-2`, `MiniMax-H3-Image`).
- **Top-Level VRAM Management API (`quantfunc.unload_vram` & `VALID_UNLOAD_MODES`):**
  - Added top-level `quantfunc.unload_vram` and `VALID_UNLOAD_MODES` (`"offload_to_ram"`, `"release_all"`) for unified per-target or global GPU memory offload and release across transformers, native VAEs, text encoders, and pipelines with transparent next-call recovery.
- **MiniMax-H3-Image Native FastVAE Encode/Decode & Auto-Detection:**
  - Enabled native FastVAE `encode()` / `decode()` and fused `encode_pixels_to_normalized_latents()` for `MiniMax-H3-Image`, `device=None` auto-CUDA placement with lazy Python fallback lifecycle, and automatic sealed Image VAE checkpoint detection.
- **Automatic `refs_speedup` / `condition_select` Across Edit & Video Pipelines:**
  - Extended automatic `refs_speedup` and `condition_select` support across all edit-capable pipelines: `Qwen-Image-2.1` Edit, `Qwen-Image` Edit and Layered, `LTX-2.5` Reference Audio and frozen-prefix video (including CLI `--refs-speedup` for `ltx25`), and `MiniMax-H3-Image` per-call `condition_select` overrides.
- **Pipeline Parallel / License Forwarding & Fail-Closed Strategy Guards:**
  - Updated all 10 image pipeline loaders and video/VSR loaders (`LTX-2.5`, `Wan 2.2`, `VSR`, `PS-SR`, `OpenH3-Regenerate`) to forward `parallel`, `devices`, and `license_path` cleanly to native DiT and native VAE components without leaking extra arguments into Diffusers VAEs or audio VAEs; normalized `VSR` and `PS-SR` parallel payloads via canonical `ParallelConfig` while rejecting unsupported `ulysses_sp` and `stage_split` strategies and preserving non-zero single-GPU `_primary_device` during lazy loading.
- **MiniMax-H3 Defaults & Version Pin:**
  - Converged `make_minimax_h3_two_stage_stages` default `schedule` to `"standard"` and `load_minimax_h3_pipeline` / `quantfunc serve` / `quantfunc render` default MiniMax-H3 `scheduler` to `"lcm"` (preserving explicit CLI/API overrides); updated `QF_SDK_EXPECTED_ENGINE_VERSION` to `"0.0.30"`.
- **FastCLIP Default INT8 Attention (`attention_backend="int8"`):**
  - Switched default `attention_backend` in `FastClipEncoder` / `load_fast_clip` and `text_encoder_attention_backend` in `load_minimax_h3_pipeline` / `load_minimax_h3_image_pipeline` to `"int8"`, with automatic safe fallback to `"auto"` for unsupported architectures, head dimensions (`> 128`), or non-SM89 bias paths while preserving explicit backend overrides.

### 简体中文

- **全家族多卡不等长 `CFG Parallel`（`cfg_context_pairs`）：**
  - 在 `SESSION_OPTIONS_ALLOWLIST`（`43 -> 44`）新增 `"cfg_context_pairs"`，并在 `QuantFuncBaseTransformer` 实现 `_pack_cfg_parallel_b2` 与 `>= 0.0.30` 版本门控，为全部 3 大视频架构与全部 10 个图像模型解锁单步 `B=2` 推理及独立分支 `attention_mask` bias / 上下文键（旧引擎自动安全回落）。
- **顶层显存管理接口（`quantfunc.unload_vram` 与 `VALID_UNLOAD_MODES`）：**
  - 新增顶层 `quantfunc.unload_vram` 与 `VALID_UNLOAD_MODES`（`"offload_to_ram"`、`"release_all"`），支持按目标或全局统一卸载与释放 DiT、原生 VAE、文本编码器及整条管线的显存，并在下次推理调用时透明恢复。
- **`MiniMax-H3-Image` 原生 FastVAE 编解码与自动检测：**
  - 为 `MiniMax-H3-Image` 启用原生 FastVAE `encode()` / `decode()` 与融合 `encode_pixels_to_normalized_latents()`，支持 `device=None` 自动 CUDA 放置与延迟回退生命周期，以及密封图像 VAE 检查点的自动识别。
- **全编辑与视频管线自动 `refs_speedup` / `condition_select`：**
  - 全面补齐编辑与参考管线的 `refs_speedup` / `condition_select` 自动加速支持：涵盖 `Qwen-Image-2.1` Edit、`Qwen-Image` Edit/Layered、`LTX-2.5` 参考音频与首帧冻结视频（含 `ltx25` CLI `--refs-speedup`），以及 `MiniMax-H3-Image` 单次调用 `condition_select` 覆盖。
- **管线并行与许可透传及多卡策略守卫：**
  - 为全部 10 个图像管线加载器与视频/超分管线（`LTX-2.5`、`Wan 2.2`、`VSR`、`PS-SR`、`OpenH3-Regenerate`）精确补齐 `parallel`、`devices`、`license_path` 对原生 DiT 与原生 VAE 的透传（避免误传 Diffusers VAE 或音频 VAE）；通过规范 `ParallelConfig` 统一 `VSR` 与 `PS-SR` 并行配置并拒绝不支持的 `ulysses_sp`/`stage_split` 策略（`OpenH3-Regenerate` 完整支持多卡策略），同时修复 `VSR` 单卡非零 GPU 延迟加载时的主卡保留。
- **MiniMax-H3 默认参数收敛与版本升级：**
  - 统一 `make_minimax_h3_two_stage_stages` 默认 `schedule="standard"` 及 `load_minimax_h3_pipeline` / `quantfunc serve` / `quantfunc render` 默认 `"lcm"`（保留显式覆盖），并将 `QF_SDK_EXPECTED_ENGINE_VERSION` 升级至 `"0.0.30"`。
- **FastCLIP 默认启用 INT8 注意力（`attention_backend="int8"`）：**
  - 将 `FastClipEncoder` / `load_fast_clip` 的默认 `attention_backend` 及 `load_minimax_h3_pipeline` / `load_minimax_h3_image_pipeline` 的默认 `text_encoder_attention_backend` 切换为 `"int8"`；对暂不支持的架构、头维度（`> 128`）或非 SM89 偏置路径自动安全回退至 `"auto"`，并保留显式参数覆盖。

---

## [0.1.11] - 2026-12-18 (Engine 0.0.29)

> Release tag: `v0.1.11-engine-0.0.29` · Package version: `0.1.11` · Engine: `0.0.29` · C-API ABI: `17` (`94` symbols)

### English

- **Intuitive Step-Count Refinement (`refine_steps`):**
  - Added integer `refine_steps: int | None = None` (`0..64`, CLI `--refine-steps`, plus `refine_steps_to_pct`) across `QuantFuncBaseTransformer`, `Wan22DualExpertRouter`, `RuntimeOverrides` / `apply_runtime_overrides` (with lossless rollback), all 13 DiT pipeline loaders, and `QuantFuncMOSSImagePipeline.__call__`, automatically converting exact step counts for each session's total step budget while retaining full backward compatibility with `refine_step_pct` (passing both simultaneously fails closed with `ValueError`) and requiring zero native engine changes.
- **Plugin Code API & Environment Propagation:**
  - Added `quantfunc.set_plugin_code(code)` and `quantfunc.get_plugin_code()`, optional `AuthConfig.plugin_promo_code`, and `resolve_auth(..., plugin_promo_code=...)` with deterministic precedence (`AuthConfig` > `set_plugin_code()` > `QUANTFUNC_PLUGIN_CODE` > `QF_PLUGIN_CODE`), strict 8-character sanitization, redacted `AuthConfig.__repr__`, and silent invalid-input fallback so malformed codes never block authentication or inference.
- **Bidirectional `QFAuthConfig` ABI Compatibility (`0.0.28` <-> `0.0.29`):**
  - Appended `plugin_promo_code` to `QFAuthConfig` with automatic 40B/48B fail-safe sizing in `configure_native_auth` and safe `ctypes._CFuncPtr` lazy binding for unbound native libraries, maintaining 100% compatibility with Engine `0.0.28` and ABI `17` (`94` symbols); also forwards sanitized `X-QF-Plugin-Code` on `quantfunc license activate/refresh` and registers `PRO_CARD_NOT_ALLOWED` guidance metadata.
  - Updated expected engine version pin (`QF_SDK_EXPECTED_ENGINE_VERSION = "0.0.29"`) and HTTP user-agent (`QuantFunc-SDK/0.0.29`) alongside Engine `0.0.29` pro-card seat preflight checks, cross-SM inference stability, and spatial consistency updates.

### 简体中文

- **更直观的整数步数精修参数（`refine_steps`）：**
  - 在 `QuantFuncBaseTransformer`、`Wan22DualExpertRouter`、`RuntimeOverrides` / `apply_runtime_overrides`（支持异常安全无损回滚）、全 13 个 DiT 管线加载器、CLI（`--refine-steps`）与 `QuantFuncMOSSImagePipeline.__call__` 新增整数步数参数 `refine_steps: int | None = None`（`0..64`，配套 `refine_steps_to_pct`），在每次会话按精确总步数自动无损换算下发，同时完整向后兼容已有 `refine_step_pct`（同次调用同时传入二者将安全抛 `ValueError`），且无需重新编译原生引擎。
- **插件推广码接口与环境变量透传：**
  - 新增 `quantfunc.set_plugin_code(code)` / `quantfunc.get_plugin_code()`、可选字段 `AuthConfig.plugin_promo_code` 与 `resolve_auth(..., plugin_promo_code=...)`，按确定优先级（`AuthConfig` > `set_plugin_code()` > `QUANTFUNC_PLUGIN_CODE` > `QF_PLUGIN_CODE`）透传，内置严格 8 位安全清洗、`AuthConfig.__repr__` 脱敏及非法值静默降级，确保绝不阻断鉴权或推理。
- **`QFAuthConfig` 双向 ABI 兼容（`0.0.28` <-> `0.0.29`）：**
  - 在 `QFAuthConfig` 尾部扩展 `plugin_promo_code`，并在 `configure_native_auth` 中内置 40B/48B 自动降级与 `ctypes._CFuncPtr` 安全懒绑定，完整兼容旧版 Engine `0.0.28` 与 ABI `17`（`94` 符号）；同步在 `quantfunc license activate/refresh` 透传清洗后的 `X-QF-Plugin-Code` 并补齐 `PRO_CARD_NOT_ALLOWED` 授权引导元数据。
  - 同步更新引擎版本锚点（`QF_SDK_EXPECTED_ENGINE_VERSION = "0.0.29"`）与 HTTP User-Agent（`QuantFunc-SDK/0.0.29`），配合 Engine `0.0.29` 专业卡席位预检、多代 GPU 推理稳定性及画面空间一致性改进。

---

## [0.1.10] - 2026-12-17 (Engine 0.0.28)

> Release tag: `v0.1.10-engine-0.0.28` · Package version: `0.1.10` · Engine: `0.0.28` · C-API ABI: `17` (`94` symbols)

### English

- **MiniMax-H3 `simple` Flex Schedule Preset:**
  - Added the `"simple": (1.0, 0.0)` preset to `H3_FLEX_SCHEDULES` so `build_h3_flex_sigmas(4, schedule="simple")` and `make_minimax_h3_two_stage_stages(..., schedule="simple")` match single-stage 4-step `res_multistep` sampling seamlessly.
- **One-Time Local Cache Refresh:**
  - Added a silent, symlink-safe one-time refresh of stale local cached model bundle entries before native auth initialization, guarded by offline mode (`QF_ENGINE_OFFLINE_MANIFEST` / `QF_OFFLINE_MANIFEST`) and atomic completion markers so normal and air-gapped workflows are never interrupted. Reuses Engine `0.0.28`.

### 简体中文

- **MiniMax-H3 `simple` 调度预设：**
  - 在 `H3_FLEX_SCHEDULES` 中补齐 `"simple": (1.0, 0.0)` 预设，使 `build_h3_flex_sigmas(4, schedule="simple")` 与 `make_minimax_h3_two_stage_stages(..., schedule="simple")` 无缝适配单阶段 4 步 `res_multistep` 采样。
- **一次性静默本地缓存刷新：**
  - 在原生配置初始化前新增一次性、防符号链接的陈旧本地缓存条目刷新逻辑，并支持离线模式（`QF_ENGINE_OFFLINE_MANIFEST` / `QF_OFFLINE_MANIFEST`）与原子完成标记，不阻断在线与离线使用流程；直接复用 Engine `0.0.28`。

---

## [0.1.9] - 2026-12-14 (Engine 0.0.28)

> Release tag: `v0.1.9-engine-0.0.28` · Package version: `0.1.9` · Engine: `0.0.28` · C-API ABI: `17` (`94` symbols)

### English

- **Universal High-Speed Text Encoder (`FastClipEncoder` / `load_fast_clip` — 7 Native Text-Encoder Architectures) & Offline Converter (`quantfunc clip-convert`):**
  - Added single-engine native acceleration across 7 native text-encoder architectures (`Qwen3-4B/8B`, `Qwen3-VL-4B/8B/32B`, `Qwen2.5-VL-7B`, `Mistral-Small-3.1-24B`, `Llama-3-8B`, `Gemma-3-12B`, `Gemma-4-12B/31B`, `UMT5-XXL`; `Qwen3.5-9B` for MOSS-Image is not yet included in Phase 1 native Fast CLIP; corresponding to ComfyUI's `QuantFuncFastCLIP`, failing closed with `UnsupportedError` on legacy `< 0.0.28` engines lacking `#86..#94`), supporting INT8 attention, selectable precision weights (`NVFP4` / `INT8 ConvRot` / `A8W4`), optional sparse attention (`off` / `balanced` / `fast`), 6 GB+ low-VRAM streaming, and one-command offline weight conversion (`quantfunc clip-convert`). Verified across all 4 SM generations (`1.87×–29.41×` speedup vs Stock ComfyUI: `Qwen3-8B` `7.09×–10.58×` [`A8W4` `8.70×–10.46×`], `Qwen3-VL-32B` `1.87×–14.57×`, `Gemma3-12B` `3.72×–5.09×` with T4 `881.2 ms` `0-OOM` vs Stock OOM, `Mistral3-24B` `2.80×–15.92×`, `UMT5-XXL` `13.07×–29.41×`).
- **Multi-GPU Runtime (`ParallelConfig` & `RankPinnedEngineHandle`):**
  - Added `ParallelConfig`, `normalize_parallel_config`, `--devices` / `--parallel-strategy`, `RankPinnedEngineHandle` (`fork_rank_view`), symmetric `B=2` `CfgParallel` with automatic asymmetric `B=1` fallback across MiniMax-H3, LTX-2.5, Wan 2.2, all 5 video super-resolution / 4K upscalers, and Face Refine v2, delivering up to `1.6–1.8×` consumer multi-GPU speedup (`1.85×` MiniMax-H3 FL2VA, `1.27×` PS-SR `47.00 dB`, and `1.15×` Face Refine v2 `99.0 dB` verified on `2× L40S`) with explicit `(0, 0, 28)` fail-closed multi-GPU gate.
- **LTX-2.5 3-VAE Native FastVAE & 4-SM Native `LatentResizer3D` (`Ref2VA 2.0x`):**
  - Enabled LTX-2.5 native video & audio VAEs (`ltx25_video_na`, `ltx25_video_conv`, `ltx25_audio` + HiFi-GAN BWE, `QuantFuncAudioVAE`, `NativeAudioVaeHandle`) with single-sided latent normalization/denormalization guards (`1.26×–1.43×` verified on SM86 A10 within `<= 5,632 MiB` VRAM; SM75/SM89/SM120 combined 3-VAE timings pending final benchmark; keeping `CogVideoX` and other non-LTX audio VAEs fail-closed rejected).
  - Wired native 4-SM 3D latent upscaling (`LatentResizer3D` / `NativeUpscalerHandle`, default weight `minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors`) into `MiniMaxH3NeuralLatentUpscaler` and standardized the `MiniMax-H3 Ref2VA` two-stage spatial default to `2.0x` across both Python SDK and ComfyUI.
- **Dual-Mode PSSR & NVIDIA Open-H3-Regenerate (1080p / 2K / Native 4K):**
  - Added `QuantFuncPSSRTransformer3DModel`, `QuantFuncPSSRPipeline` (`fast` single-step & `quality` Base+Draft, verified `1.90×` SM120 [`40.70 dB` PSNR] / `2.02×` SM89 / `0-OOM` on SM86 & SM75, plus `1.27×` at `47.00 dB` PSNR on `2× L40S`, with RGBA alpha & lossless audio passthrough), `QuantFuncOpenH3RegeneratePipeline` (verified SM120/SM89/SM86: `1.74×` Native 4K on SM120, `1.57×` warm / `1.44×` cold on SM89 [`115.97 s → 73.93 s`, `PSNR 25.78 dB`, `SSIM 0.8962`, `LPIPS 0.054` on 48 GB 2-tile VAE decode; 6 GB stress `4.78 GiB` delta / `5.75 GiB` total `0-OOM`], & `226.39 s` `0-OOM` on SM86; SM75 pending [Stock OOM; exceeds 40m benchmark cap]), CLI subcommands, and runnable examples (`pssr_video_upscale.py`, `openh3_regenerate_4k.py`).
- **Top-3 VSR Super-Resolution Pipelines (`SeedVR2`, `RelayVSR`, `FlashVSR / FlashVSR+`):**
  - Added `QuantFuncSeedVR2Transformer` (`3B`/`7B`/`7B-sharp` — verified `2.63×` SM120 / `2.72×` SM89 / `1.09×` warm SM86 / `96.74 s` `0-OOM` SM75; 6 GB stress `4.83–5.55 GiB` PASS 4/4 SM [`T4 4.83` / `A10G 4.92` / `L40S 5.33` / `RTX PRO 6000 5.55`]), `QuantFuncRelayVSRTransformer` (`x2`/`x4` — `x4` 4/4 SM verified `1.32×–1.57×` warm & `1.75×–8.12×` cold, `45.18–47.03 dB` PSNR), `QuantFuncFlashVSRTransformer` (`tiny_long`/`full` + native `TCDecoder` — verified `7.98×` SM120 / `4.66×` SM89 / `0-OOM` on SM86 & SM75), their L4 pipelines (`QuantFuncSeedVR2Pipeline`, `QuantFuncRelayVSRPipeline`, `QuantFuncFlashVSRPipeline`), bundled presets, and fail-closed legacy `.ckpt`/`.pth` conversion (`ensure_safetensors_artifact`).
- **Step-Level Activation Refine & Face Refine v2:**
  - Added `refine_step_pct` (`[0, 100]`), `refine_step_anchor` (`auto` / `first` / `last`), multi-person 1:1 reference-image identity lock, far-field small-face adaptive refinement, RePaint mask crop blending, FL2VA `<Picture 1>` conditioning guard, and multi-GPU `with_rank_pin` pass-through (`1.15×` on `2× L40S`) with zero single-GPU performance regression.
- **Static Supply-Chain Updater, Plan A Licensing, Cloud Lease, Zero Hostname Collection, `quantfunc serve` Terms, FLUX.2 Klein 9B (4-SM Verified) & Third-Party Compliance:**
  - Extended C-API to ABI `17` (`94` symbols including `#86..#94` Fast CLIP `qf_clip_*`, with optional bindings preserving compatibility with `< 0.0.28` engines) and shipped Cloudflare R2 (`https://releases.quantfunc.com/engine`, zero GitHub REST API calls, `--mirror auto|global|cn`) signed single-file release manifests verified offline against pinned release public keys + dual-floor anti-downgrade + strong-`ETag` HTTP Range resume (`206 Partial Content`) + whole-file SHA-256 (**live now**), plus signed-manifest-driven native Win32 `WinVerifyTrust` enforcement (zero external shell subprocesses) ready for hardware-backed **Google Cloud & SSL.com** Windows `MYNDEER LLC` Authenticode + RFC 3161 timestamping (**coming soon in the next release**, auto-enforced with zero client update required).
  - Added `quantfunc doctor --print-gpu-id` and `quantfunc license status|activate|refresh` for **`QuantFunc Pro 4-bit`** and **Multi-GPU (`ParallelConfig`)** subscriptions under **Plan A weighted GPU seats** (`1 seat = up to 2 GPUs`; automatic **7-day keyless GPU trial**; **Free `$0`** / **Personal `$12/mo` (`$120/yr`) 1 seat `<= 2` consumer GPUs incl. T4** / **Studio `$69/mo` (`$690/yr`) 6 seats `<= 4` GPUs + 4-SM pro cards + 30-day offline slot lock** / **Team `$219/mo` (`$2,190/yr`) 20 seats `<= 8` GPUs** / **Enterprise Custom**), self-service device unbinding via [`https://www.quantfunc.com/account`](https://www.quantfunc.com/account), ephemeral cloud leases (`QF_LICENSE_MODE=cloud_lease`), zero OS hostname collection/transmission (anonymous GPU hardware-derived Device ID only via `quantfunc doctor --print-gpu-id` / `[QuantFunc] Device ID`), and `quantfunc serve` commercial deployment clarification (self-hosted and internal/authorized commercial serving under Studio/Team/Enterprise; no single-key third-party reselling or seat bypass) — while single-GPU official formats, legacy free 4-bit (`LTX-2.5`, `Krea-2`), and `$0` non-commercial 4-bit across `Ideogram 4.6 dev`, `Bria FIBO 2.0 / 1.5`, `Qwen-Image-2.1`, `FLUX.2 [dev]`, and `FLUX.2 [klein] 9B` stay permanently free & 100% offline with zero API key.
  - Added [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) with full upstream non-commercial/community/Apache-2.0 model license matrix, VSR/upscaler attributions, and InsightFace (`2.5g_bnkps.onnx` SCRFD-2.5G / `w600k_mbf.onnx` ArcFace) Non-Commercial Research Only pretrained weights disclosure.
  - Verified **`FLUX.2 Klein 9B`** across all 4 SM generations (`2.04×` T4 / `1.99×` A10G / `3.32×` L40S / `23.46×` SM120) and 4-bit DiT block speedups (`1.41×–2.12×` vs `INT8 ConvRot`).

### 简体中文

- **通用高速文本编码器（`FastClipEncoder` / `load_fast_clip` —— 7 套原生文本编码器架构）与离线转换工具（`quantfunc clip-convert`）：**
  - 单引擎原生加速 7 套原生文本编码器架构（`Qwen3-4B/8B`、`Qwen3-VL-4B/8B/32B`、`Qwen2.5-VL-7B`、`Mistral-Small-3.1-24B`、`Llama-3-8B`、`Gemma-3-12B`、`Gemma-4-12B/31B`、`UMT5-XXL`，MOSS-Image 对应 `Qwen3.5-9B` 暂未纳入 Phase 1 原生 Fast CLIP，对应 ComfyUI `QuantFuncFastCLIP`，在缺失 `#86..#94` 的旧版 `< 0.0.28` 引擎上安全抛出 `UnsupportedError`），支持 INT8 注意力、可选精度的 `NVFP4` / `INT8 ConvRot` / `A8W4` 权重、可选稀疏注意力（`off` / `balanced` / `fast`）、6 GB 以上零 OOM 流式卸载以及非 NVFP4 权重离线一键转换 `quantfunc clip-convert`；全四代消费/工作站 GPU 实测提速 **`1.87×–29.41×`**（`Qwen3-8B` `7.09×–10.58×` [`A8W4` `8.70×–10.46×`]、`Qwen3-VL-32B` `1.87×–14.57×`、`Gemma3-12B` `3.72×–5.09×` 且 T4 仅 `881.2 ms` [`0-OOM`] 跑通而原生 OOM、`Mistral3-24B` `2.80×–15.92×`、`UMT5-XXL` `13.07×–29.41×`）。
- **多卡并行运行时（`ParallelConfig` 与 `RankPinnedEngineHandle`）：**
  - 新增 `ParallelConfig`、`normalize_parallel_config`、CLI `--devices` / `--parallel-strategy`、`RankPinnedEngineHandle`（`fork_rank_view`），覆盖 MiniMax-H3、LTX-2.5、Wan 2.2、全 5 大视频超分与 4K 放大模型及 Face Refine v2，消费级无 NVLink 多卡最高提速 **`1.6–1.8×`**（`2× L40S` 实测 MiniMax-H3 FL2VA **`1.85×`**、PS-SR **`1.27×`** `47.00 dB`、Face Refine v2 **`1.15×`** `99.0 dB`），在 MiniMax-H3 与 LTX-2.5 接入对称 `B=2` `CfgParallel`（非对称自动回退 `B=1`）并强制 `(0, 0, 28)` 多卡版本门控。
- **LTX-2.5 三路原生高速 VAE 与 4-SM 原生 `LatentResizer3D`（`Ref2VA 2.0x`）：**
  - 放行 LTX-2.5 原生视频与音频 VAE（`ltx25_video_na`、`ltx25_video_conv`、`ltx25_audio` + HiFi-GAN BWE、`QuantFuncAudioVAE`、`NativeAudioVaeHandle`），SM86 (A10) 实测 **`1.26×–1.43×`** 且峰值显存 `<= 5,632 MiB`（SM75/SM89/SM120 合并耗时待最终实测补齐），配单侧反归一化/归一化标志隔离（保留 `CogVideoX` 等真负例拒载）。
  - 为 `MiniMaxH3NeuralLatentUpscaler` 接入 4-SM 原生 3D 潜空间放大（`LatentResizer3D` / `NativeUpscalerHandle`，默认权重 `minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors`），并将 `MiniMax-H3 Ref2VA` 两阶段默认缩放比在 Python SDK 与 ComfyUI 中统一为 `2.0x`。
- **双模式 PSSR 与 NVIDIA Open-H3-Regenerate（1080p / 2K / 原生 4K）：**
  - 新增 `QuantFuncPSSRTransformer3DModel`、`QuantFuncPSSRPipeline`（`fast` 单步与 `quality` Base+Draft 双阶段，SM120 **`1.90×`** [`40.70 dB` PSNR] / SM89 **`2.02×`** / SM86 & SM75 `0-OOM`，`2× L40S` **`1.27×`** [`47.00 dB` PSNR]，无损保留 RGBA 与音频）、`QuantFuncOpenH3RegeneratePipeline`（已通过 SM120/SM89/SM86 实测：SM120 原生 4K **`1.74×`**、SM89 **`1.57×` 稳态 / `1.44×` 冷启**〔`115.97 s → 73.93 s`，`PSNR 25.78 dB`、`SSIM 0.8962`、`LPIPS 0.054`（48 GB 2-tile VAE 解码），6 GB 压测 `4.78 GiB` 增量 / `5.75 GiB` 总峰值 `0-OOM`〕、SM86 `226.39 s` `0-OOM`；SM75 待实测〔原生 OOM；超过 40 分钟评测上限〕）、CLI 支持与示例脚本（`pssr_video_upscale.py`、`openh3_regenerate_4k.py`）。
- **三大视频超分管线（`SeedVR2`、`RelayVSR`、`FlashVSR / FlashVSR+`）：**
  - 新增 `SeedVR2`（`3B`/`7B`/`7B-sharp` — SM120 **`2.63×`** / SM89 **`2.72×`** / SM86 **`1.09×` 稳态** / SM75 `96.74 s` `0-OOM`，6 GB 压测 **`4.83–5.55 GiB` PASS 4/4 SM**〔`T4 4.83` / `A10G 4.92` / `L40S 5.33` / `RTX PRO 6000 5.55`〕）、`RelayVSR`（`x2`/`x4` — `x4` 全 4 代卡实测稳态 **`1.32×–1.57×`**、冷启 **`1.75×–8.12×`**，`45.18–47.03 dB` PSNR）、`FlashVSR / FlashVSR+`（`tiny_long`/`full` + 原生 `TCDecoder` — SM120 **`7.98×`** / SM89 **`4.66×`** / SM86 & SM75 `0-OOM`）对应模型封装、L4 管线、预设配置及防越权 `.ckpt`/`.pth` 安全转换桥（`ensure_safetensors_artifact`）。
- **步级精修拨盘与 Face Refine v2：**
  - 新增 `refine_step_pct`、`refine_step_anchor`（`auto`/`first`/`last`）、多人物 1:1 参考图锁脸、远景小脸自适应精细修复、RePaint 遮罩融合、FL2VA `<Picture 1>` 保护与多卡 `with_rank_pin` 透传（`2× L40S` **`1.15×`**），且单卡性能零退化。
- **静态供应链更新、Plan A 授权、云租卡、零主机名采集、`quantfunc serve` 商用条款、FLUX.2 Klein 9B（全 4 代卡实测）与合规披露：**
  - 扩展 C-API 至 ABI `17`（`94` 符号，含 `#86..#94` Fast CLIP `qf_clip_*`，可选绑定兼容旧版 `< 0.0.28` 引擎），切换至 Cloudflare R2（`https://releases.quantfunc.com/engine`，零 GitHub REST API、支持 `--mirror auto|global|cn`）自包含签名清单离线公钥验签 + 双下限防降级 + HTTP 字节区间断点续传（支持强 `ETag` 与 `206 Partial Content`）+ 全文件 SHA-256（**现已上线**），并内置由签名清单驱动的原生 Win32 `WinVerifyTrust` 校验（零外部 Shell 子进程），就绪迎接由 **Google Cloud 与 SSL.com** 硬件托管联合认证的 Windows `MYNDEER LLC` Authenticode + RFC 3161 时间戳（**下个版本即将上线**，待清单开启后自动强制生效，无需更新客户端）。
  - 新增 `quantfunc doctor --print-gpu-id` 与 `quantfunc license status|activate|refresh`，面向 **`QuantFunc Pro 4-bit`** 与 **多卡并行（`ParallelConfig`）** 采用 **Plan A 加权 GPU 席位制**（`1 席 = 最多 2 张 GPU`；新机器自带 **7 天免 API Key GPU 硬件绑定试用**；**免费 `$0`** / **Personal `$12/月` (`$120/年`) 1 席 `<= 2` 张消费卡含 T4** / **Studio `$69/月` (`$690/年`) 6 席 `<= 4` 卡含 4-SM 专业卡与 30 天锁槽离线运行** / **Team `$219/月` (`$2,190/年`) 20 席 `<= 8` 卡** / **Enterprise 企业定制**），支持门户自助解绑、无状态云租卡（`QF_LICENSE_MODE=cloud_lease`）、零 OS 主机名采集与上报（仅使用匿名 GPU 硬件派生 Device ID，可通过 `quantfunc doctor --print-gpu-id` / `[QuantFunc] Device ID` 查看）及 `quantfunc serve` 商用服务条款澄清；单卡官方权重、既有免费 4-bit（`LTX-2.5`、`Krea-2`）及 4 大严格非商用协议模型 [`Ideogram 4.6 dev`、`Bria FIBO 2.0 / 1.5`、`Qwen-Image-2.1`、`FLUX.2 [dev]`、`FLUX.2 [klein] 9B`] 全程永久免费、纯离线零校验、无需 API Key。
  - 新增 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)，完整披露非商业/社区阈值/Apache-2.0 上游模型许可矩阵、超分与放大器署名及 InsightFace（`2.5g_bnkps.onnx` SCRFD-2.5G / `w600k_mbf.onnx` ArcFace）预训练权重仅供非商业研究使用声明。
  - 补齐 **`FLUX.2 Klein 9B`** 全四代 GPU 实测（SM75 **`2.04×`** / SM86 **`1.99×`** / SM89 **`3.32×`** / SM120 **`23.46×`**）与 4-bit DiT 分块实测提速（`1.41×–2.12×` 对比 `INT8 ConvRot`）。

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
