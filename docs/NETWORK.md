# Network, Offline Policy & Privacy (`QuantFunc Python SDK`)

QuantFunc Python SDK is designed to run **offline-first with zero telemetry**. This document specifies every condition under which the Python SDK or native engine accesses the network.

---

## Summary Matrix

| Model / Operation | Network Required? | API Key Required? | Endpoint & Behavior |
|---|---:|---:|---|
| **`import quantfunc`** | **Never** | **No** | Pure PEP 562 lazy imports — zero network I/O and zero optional-dependency imports on package import. |
| **Official / Standard Models** (`INT8 ConvRot`, `A8W4 ConvRot`, `SM120 NVFP4`, dense `BF16/FP16`) | **Never (100% Offline)** | **No** | Runs completely offline from first load through inference — zero network requests, zero metadata downloads, and zero API keys required. |
| **QuantFunc `INT4` Models** *(First Load Only)* | **One-time on first load** | Optional / Configured | Communicates strictly with `https://service.quantfunc.com` (`quantfunc/core/config.py`, overridable via `QF_SERVER_URL`) over HTTPS to fetch and locally cache the model's required metadata once on first load. |
| **QuantFunc `INT4` Models** *(Subsequent Loads & Inference)* | **Never (100% Offline)** | **No** | Loads directly from the local metadata cache (`~/.cache/quantfunc` / `QF_CACHE_DIR`) and runs 100% offline — zero background heartbeats or periodic re-checks. |
| **Native Engine Install / Auto-Update** *(Auditable Python)* | On explicit install or when `auto_install=True` | **No** | Downloads SHA-256-verified engine releases from `https://www.modelscope.cn/models/QuantFunc/Plugin/resolve/master` (`quantfunc/native/installer.py`, overridable via `QF_ENGINE_BASE_URL`) into `~/.cache/quantfunc/engine` (`QF_ENGINE_DIR`). Sends no API key or user data. Falls back silently to locally installed binaries when offline; disabled completely via `auto_install=False`, `QF_AUTO_UPDATE=0`, `QF_NATIVE_SO_PATH`, or `.dev_lib_lock`. |
| **Optional Pipeline / LoRA / Latent Upscaler Downloads** | Only when given a Hub repo ID without local files | HF Token *(only for gated HF repos)* | Base pipelines, LoRAs, and the LBH 2D v1 MiniMax-H3 latent upscaler (`LBH-123-AI/Minimax_h3_latent_Upscaler`) only contact `huggingface.co` (`HF_ENDPOINT`, respects `HF_HUB_OFFLINE=1` / `local_files_only=True`) or `modelscope.cn` when not passed as local `.safetensors` directories/files. |

---

## Outbound Endpoints in Auditable Source

Every outbound URL in the SDK is inspectable in open-source Python code:

1. **Native Engine Releases (`quantfunc/native/installer.py`):**
   - Default base URL: `https://www.modelscope.cn/models/QuantFunc/Plugin/resolve/master` (env override: `QF_ENGINE_BASE_URL`).
   - Enforces HTTPS (`https://`, no embedded credentials/query/fragment/plaintext redirects) and verifies SHA-256 checksums before atomic install into `~/.cache/quantfunc/engine` (never into `site-packages`).
2. **`QuantFunc INT4` Metadata & Auth (`quantfunc/core/config.py`):**
   - Default server URL: `https://service.quantfunc.com` (env override: `QF_SERVER_URL`).
   - Strictly for `QuantFunc INT4` first-load metadata and credential validation; official `INT8 ConvRot`, `A8W4 ConvRot`, and `SM120 NVFP4` checkpoints never contact this endpoint and require no API key.
   - Credentials are stored with `0o600` POSIX permissions at `~/.config/quantfunc/config.json` (or `QF_CONFIG_PATH`) via `quantfunc auth set-key --stdin` and removed cleanly via `quantfunc auth clear-key` / `clear_api_key()`.
3. **Optional Model & Upscaler Checkpoints (`diffusers` / `huggingface_hub` / `modelscope`):**
   - Downloading base weights or the LBH 2D v1 upscaler (`minimax_h3_latent_upscaler_2d_conv_v1/minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors`, cached under `<default_cache_dir()>/upscalers/`) occurs only when a remote repo ID is passed and no local `.safetensors` path is provided.

---

## Chinese Summary / 网络与离线说明（中文）

- **`import quantfunc` 零网络 I/O**：顶层采用 PEP 562 延迟加载，导入包本身不会发起任何联网检查或下载。
- **官方及通用格式模型（`INT8 ConvRot`、`A8W4 ConvRot`、`SM120 NVFP4`、稠密 `BF16/FP16`）**：**模型加载与推理全程 100% 离线运行**，无需联网、无需 API Key、无任何运行期网络请求。
- **QuantFunc 自研 `INT4` 系列模型**：**仅在首次加载时**通过 HTTPS 向 `https://service.quantfunc.com`（`quantfunc/core/config.py`，可用 `QF_SERVER_URL` 覆写）一次性下载并本地缓存模型所需的 `metadata`；缓存完成后，后续加载与推理均**全程离线运行**，无后台心跳、无周期性联网校验。
- **原生引擎下载与更新检查（开源可审计 Python）**：仅从 `https://www.modelscope.cn/models/QuantFunc/Plugin/resolve/master`（`quantfunc/native/installer.py`，可用 `QF_ENGINE_BASE_URL` 覆写）下载经 SHA-256 校验的引擎文件至 `~/.cache/quantfunc/engine`（不发送 API Key 或用户数据）。断网且本地已有引擎时自动回退离线模式；传入 `auto_install=False`、设置 `QF_AUTO_UPDATE=0`、`QF_NATIVE_SO_PATH` 或放置 `.dev_lib_lock` 即可**100% 关闭**。
- **可选模型 / LoRA / 超分权重下载**：仅在未提供本地路径时通过 `huggingface_hub`（支持 `HF_ENDPOINT` 与 `HF_HUB_OFFLINE=1`）或 `modelscope` 下载；传入本地目录或 `.safetensors` 文件即全程离线运行。

---

## What Is Never Sent

QuantFunc **never** transmits, logs remotely, or collects:
- Your prompts, negative prompts, seeds, or pipeline parameters
- Input or generated images, videos, audio, or LoRA weights
- Local file paths, inference timings, or usage telemetry

The HTTP serving layer (`quantfunc serve` / `quantfunc.pipelines.http_server`) also blocks remote media URL fetching (`http://`, `https://`, `file://`, etc.) for SSRF protection, enforces `allowed_media_roots` confinement, and keeps LoRA loading fail-closed (`strict_lora_registry=True, lora_registry={}`) unless `--lora-dir` is explicitly configured.

---

## Full Air-Gapped / Offline Deployment

1. Pre-populate `~/.cache/quantfunc/engine` on a connected staging machine via `quantfunc install-engine`, or place your verified binaries in `~/.cache/quantfunc/engine/<os>/` (or point `QF_NATIVE_SO_PATH` to `libquantfunc.so` / `quantfunc.dll`).
2. To disable all engine update checks completely, do any of:
   - Set `QF_AUTO_UPDATE=0` in the environment, **or**
   - Create an empty `.dev_lib_lock` file inside `~/.cache/quantfunc/engine/<os>/` (or pass `auto_install=False` / set `QF_NATIVE_SO_PATH`).
3. Pass local directories / `.safetensors` paths for `--model-id`, `--transformer`, `--upscaler-path`, and `--lora`, and set `HF_HUB_OFFLINE=1`.
4. Official `INT8 ConvRot`, `A8W4 ConvRot`, and `SM120 NVFP4` checkpoints run immediately with zero network access and **no API key**; `QuantFunc INT4` checkpoints run 100% offline once their first-load metadata cache (`~/.cache/quantfunc` / `QF_CACHE_DIR`) is populated.
