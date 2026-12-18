# Network, Offline Policy & Privacy (`QuantFunc Python SDK`)

QuantFunc Python SDK is designed to run **offline-first with zero telemetry**. This document specifies every condition under which the Python SDK or native engine accesses the network.

---

## Summary Matrix

| Model / Operation | Network Required? | API Key Required? | Endpoint & Behavior |
|---|---:|---:|---|
| **`import quantfunc`** | **Never** | **No** | Pure PEP 562 lazy imports — zero network I/O and zero optional-dependency imports on package import. |
| **Single-GPU Official & Community-Standard / Non-Commercial 4-bit Models** (`INT8 ConvRot`, `A8W4 ConvRot`, `SM120 NVFP4`, dense `BF16/FP16`, legacy free 4-bit for `LTX-2.5` / `Krea-2`, and 4-bit weights for strictly non-commercial models: `Ideogram 4.6 dev`, `Bria FIBO 2.0`, `Qwen-Image-2.1`, `FLUX.2 [dev]` & `[klein] 9B`) | **Never (100% Offline)** | **No** | Permanently free (`$0`) — runs 100% offline with zero network requests, zero checks, zero hostname collection, zero subscription, and no API key required (subject to upstream model licenses in [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md)). |
| **`QuantFunc Pro 4-bit` & Multi-GPU Parallel Inference** (`ParallelConfig` / `world_size > 1`; SM75 / SM86 / SM89 / SM120) | **7-day keyless trial + periodic online renewal** | Trial / Subscription | New CUDA machines receive an automatic **7-day API-key-free GPU-bound trial** (up to `1.6–1.8×` consumer multi-GPU speedup). After trial, weighted GPU seats (`1 seat = up to 2 GPUs`, `slots_consumed = max(1, ceil(gpu_count / 2))`) apply across **Personal** (`$12/mo` · `$120/yr`, 1 seat, `<= 2` consumer GPUs incl. RTX 20/30/40/50 & Tesla T4), **Studio** (`$69/mo` · `$690/yr`, 6 seats, `<= 4` GPUs incl. 4-SM workstation/pro cards & 30-day offline slot lock), **Team** (`$219/mo` · `$2,190/yr`, 20 seats, `<= 8` GPUs), and **Enterprise** (custom datacenter & cluster licensing). Self-service unbinding at [`https://www.quantfunc.com/account`](https://www.quantfunc.com/account); ephemeral containers support `QF_LICENSE_MODE=cloud_lease`; zero OS hostname collection or transmission (only an anonymous GPU hardware-derived Device ID inspectable via `quantfunc doctor --print-gpu-id` / `[QuantFunc] Device ID` is used). Reaches `https://service.quantfunc.com` (`QF_SERVER_URL`) only when activating, binding, or renewing. |
| **Native Engine Install / Manual Update** *(Auditable Python)* | **Manual only** (`quantfunc update` / `install-engine`) | **No** | Zero silent downloads or background update threads on `import quantfunc`, `load_lib()`, or `from_pretrained()`. Explicitly run `quantfunc update` (or `quantfunc install-engine`) to fetch binaries from Cloudflare R2 (`https://releases.quantfunc.com/engine`, zero GitHub REST API calls, `--source auto|r2|cn`, `--mirror auto|global|cn` honoring `QF_ENGINE_MIRROR`, overridable via `--base-url` / `QF_ENGINE_BASE_URL` with IP+DNS Anti-SSRF and `--allow-private-mirror`, or strictly air-gapped with `QF_ENGINE_OFFLINE_MANIFEST=1`), verified in `quantfunc/native/installer.py` — **live now (`v0.0.29`)**: signed single-file manifest verified offline against pinned release public keys + dual-floor anti-downgrade + whole-file SHA-256; **coming soon (next release)**: hardware-backed **Google Cloud & SSL.com** Windows `MYNDEER LLC` Authenticode + RFC 3161 timestamp, automatically enforced via native Win32 `WinVerifyTrust` (zero external shell subprocesses) once flipped on in the signed release manifest with zero client update required — before installing into `~/.cache/quantfunc/engine` (`QF_ENGINE_DIR`). `QF_AUTO_UPDATE=0` is retained as a deprecated no-op. See [`RUNTIME_DEPS_INSTALL.md`](RUNTIME_DEPS_INSTALL.md). |
| **Optional Pipeline / LoRA / Latent Upscaler Downloads** | Only when given a Hub repo ID without local files | HF Token *(only for gated HF repos)* | Base pipelines, LoRAs, and the MiniMax-H3 latent upscaler (`LBH-123-AI/Minimax_h3_latent_Upscaler`) only contact `huggingface.co` (`HF_ENDPOINT`, respects `HF_HUB_OFFLINE=1` / `local_files_only=True`) or `modelscope.cn` when not passed as local `.safetensors` directories/files. |

---

## Outbound Endpoints in Auditable Source

Every outbound URL in the SDK is inspectable in open-source Python code:

1. **Native Engine Releases (`quantfunc/native/installer.py` & `quantfunc/native/engine_manifest.json`):**
   - Default source: Dedicated Cloudflare R2 custom domain `https://releases.quantfunc.com/engine` (zero GitHub REST API calls, zero `*.r2.dev` URLs), publishing immutable versioned binaries, plain `engine_manifest.json`, and self-contained cryptographically signed manifest envelopes (`engine/latest_manifest.json` and `engine/<version>/signed_manifest.json`). Controlled by `--source auto|r2|cn` (retired `github` / `modelscope` engine sources fail closed), `--mirror auto|global|cn` (honoring `QF_ENGINE_MIRROR`), custom HTTPS mirror via `--base-url` / `QF_ENGINE_BASE_URL`, or strict air-gap `QF_ENGINE_OFFLINE_MANIFEST=1`.
   - Strictly manual on demand (`quantfunc update`, `quantfunc install-engine`, `quantfunc update-engine`); `load_lib()` and `from_pretrained()` default to `auto_install=False` with zero background threads.
   - Enforces HTTPS (`https://`, no embedded credentials/query/fragment/plaintext redirects), IP+DNS Anti-SSRF validation (private/intranet HTTPS mirrors require explicit `--allow-private-mirror` or `QF_ALLOW_PRIVATE_MIRROR=1`), **live now (`v0.0.29`)**: signed single-file manifest verified offline against pinned release public keys with dual-floor anti-downgrade (`--force` never waives downgrade protection) and `--version` anti-substitution, hardened HTTP Range resume (`206 Partial Content`, strong `ETag` + `expected_size` cap), and whole-file SHA-256 verification (never falling back on checksum mismatch); **coming soon (next release)**: hardware-backed **Google Cloud & SSL.com** Windows Authenticode (`MYNDEER LLC` + RFC 3161 timestamp), automatically enforced via native Win32 `WinVerifyTrust` (zero external shell subprocesses) once enabled in the signed release manifest (zero client update required), before atomic install into `~/.cache/quantfunc/engine` (never into `site-packages`). Full runtime dependency setup and update instructions: [`RUNTIME_DEPS_INSTALL.md`](RUNTIME_DEPS_INSTALL.md).
2. **`QuantFunc Pro 4-bit` & Multi-GPU Subscription Service (`quantfunc/core/config.py`):**
   - Default server URL: `https://service.quantfunc.com` (env override: `QF_SERVER_URL`).
   - Used exclusively for `QuantFunc Pro 4-bit` and Multi-GPU (`ParallelConfig` / `world_size > 1`) trial activation, binding, cloud leases, and periodic online subscription renewal across **Plan A weighted GPU seats** (`1 seat = up to 2 GPUs`: **Personal** `$12/mo` 1 seat `<= 2` consumer GPUs incl. T4, **Studio** `$69/mo` 6 seats `<= 4` GPUs + 4-SM workstation/pro cards + 30-day offline slot lock, **Team** `$219/mo` 20 seats `<= 8` GPUs, **Enterprise** custom datacenter & large-cluster licensing), with self-service device unbinding at [`https://www.quantfunc.com/account`](https://www.quantfunc.com/account). Single-GPU official formats (`INT8 ConvRot`, `A8W4 ConvRot`, `SM120 NVFP4`, dense `BF16/FP16`), community-standard / legacy free 4-bit (`LTX-2.5`, `Krea-2`), and `$0` strictly non-commercial 4-bit weights (`Ideogram 4.6 dev`, `Bria FIBO 2.0 / 1.5`, `Qwen-Image-2.1`, `FLUX.2 [dev]`, `FLUX.2 [klein] 9B` under upstream terms) never contact this endpoint and require no subscription or API key. See [`../THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md).
   - **Zero OS Hostname Collection & Anonymous Device ID Privacy Disclosure:** QuantFunc **never** collects or transmits OS hostnames on any path (offline or authenticated). During network-authenticated trial, bind, lease, or renewal calls (`QuantFunc Pro 4-bit` or Multi-GPU), only an anonymous GPU hardware-derived Device ID (inspectable via `quantfunc doctor --print-gpu-id` or the `[QuantFunc] Device ID` log line) is used for seat binding and self-service unbinding in the Account Portal. Single-GPU free inference never accesses the network.
   - **Ephemeral Cloud Containers (`QF_LICENSE_MODE=cloud_lease`):** On stateless cloud GPU containers (AutoDL, RunPod, Modal), set `QF_LICENSE_MODE=cloud_lease` with `QUANTFUNC_API_KEY` to issue temporary cloud leases that auto-release seats on expiry without consuming permanent unbind quota.
   - **`quantfunc serve` Commercial Deployment Terms:** HTTP serving (`quantfunc serve` / `ServingPipeline`) supports self-hosted and internal or authorized commercial deployments (Studio / Team / Enterprise, subject to upstream model licenses). Sharing a single account key to resell access to third parties or circumvent weighted seat metering is strictly prohibited.
   - Saved credentials are stored with `0o600` POSIX permissions at `~/.config/quantfunc/config.json` (or `QF_CONFIG_PATH`) via `quantfunc auth set-key --stdin` and removed cleanly via `quantfunc auth clear-key` / `clear_api_key()`.
3. **Optional Model & Upscaler Checkpoints (`diffusers` / `huggingface_hub` / `modelscope`):**
   - Downloading base weights or the latent upscaler occurs only when a remote repo ID is passed and no local `.safetensors` path is provided.

---

## Chinese Summary / 网络与离线说明（中文）

- **`import quantfunc` 零网络 I/O**：顶层采用 PEP 562 延迟加载，导入包本身不会发起任何联网检查或下载。
- **单卡官方权重与社区标准 / 非商用 4-bit 模型**：涵盖单卡官方格式（`INT8 ConvRot`、`A8W4 ConvRot`、`SM120 NVFP4`、稠密 `BF16/FP16`）、既有免费 4-bit（`LTX-2.5`、`Krea-2`）以及 4 大严格非商用协议模型（`Ideogram 4.6 dev`、`Bria FIBO 2.0`、`Qwen-Image-2.1`、`FLUX.2 [dev]` & `[klein] 9B`），**全程永久免费（`$0`）、纯离线零校验、无需 API Key、零主机名采集**（须遵守 [`../THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md) 所列各自上游许可，含 Face Refine v2 所用 InsightFace 预训练权重非商业研究声明）。
- **`QuantFunc Pro 4-bit` 与多卡并行（`ParallelConfig` / `world_size > 1`）订阅与席位制**：新机器自带 **7 天免 API Key GPU 硬件绑定免费试用**；正式订阅采用 **Plan A 加权 GPU 席位制**（`1 席 = 最多 2 张 GPU`，消耗 `max(1, ceil(gpu_count / 2))` 席）：**Personal** `$12/月`（`$120/年`，1 席，`<= 2` 张消费卡含 T4）、**Studio** `$69/月`（`$690/年`，6 席，`<= 4` 卡含全部 4-SM 专业工作站卡与 30 天锁槽离线运行）、**Team** `$219/月`（`$2,190/年`，20 席，`<= 8` 卡）与 **Enterprise** 企业定制，支持 [`https://www.quantfunc.com/account`](https://www.quantfunc.com/account) 自助解绑设备；推理期零遥测、零后台心跳。
- **零 OS 主机名采集、`cloud_lease` 云租卡模式与 `quantfunc serve` 商用合规**：无论离线还是联网鉴权路径，QuantFunc 均**绝不**采集或上报 OS 主机名；仅在联网鉴权/试用/绑机/续签请求中使用匿名 GPU 硬件派生 Device ID（可通过 `quantfunc doctor --print-gpu-id` 或 `[QuantFunc] Device ID` 日志查看）进行账户门户席位绑定与自助解绑，单卡免费模型全程零联网。在 AutoDL / RunPod / Modal 等无状态云容器下，设置 `QF_LICENSE_MODE=cloud_lease` + `QUANTFUNC_API_KEY` 可使用到期自动释放席位、不耗永久解绑配额的临时云租约。`quantfunc serve` / `ServingPipeline` 面向自托管与内部或经授权的商业服务（Studio / Team / Enterprise，并须遵循上游模型协议），严禁共享单账号密钥向第三方转售接口或规避加权席位计量。
- **原生引擎手动安装与 R2 签名清单校验（零后台拉取、零 GitHub REST API）**：`import quantfunc`、`load_lib()` 与 `from_pretrained()` 默认 100% 离线、零自动下载。显式运行 `quantfunc update [--mirror auto|global|cn] [--source auto|r2|cn]` 时，从 Cloudflare R2 专属发布域名（`https://releases.quantfunc.com/engine`）拉取自包含签名清单信封（或设置 `QF_ENGINE_OFFLINE_MANIFEST=1` 进入严格零外网离线模式）—— **现已上线（`v0.0.29`）**：固定公钥离线验签 + 双下限防降级 + HTTP 字节区间断点续传（支持强 `ETag` 与 `206 Partial Content`）+ 全文件 SHA-256（校验失败拒绝回退）；**即将上线（下个版本）**：由 **Google Cloud 与 SSL.com** 硬件托管联合认证的 Windows Authenticode（`MYNDEER LLC` + RFC 3161 时间戳），待签名清单开启后通过原生 Win32 `WinVerifyTrust`（零外部 Shell 子进程）自动强制校验（无需更新客户端）后安装至 `~/.cache/quantfunc/engine`。既有 `QF_AUTO_UPDATE=0` 保留为已废弃的兼容 no-op。安装与运行依赖详见 [`RUNTIME_DEPS_INSTALL.md`](RUNTIME_DEPS_INSTALL.md)。
- **可选模型 / LoRA / 超分权重下载**：仅在未提供本地路径时通过 `huggingface_hub`（支持 `HF_ENDPOINT` 与 `HF_HUB_OFFLINE=1`）或 `modelscope` 下载；传入本地目录或 `.safetensors` 文件即全程离线运行。

---

## What Is Never Sent

QuantFunc **never** transmits, logs remotely, or collects:
- Your prompts, negative prompts, seeds, or pipeline parameters
- Input or generated images, videos, audio, or LoRA weights
- Local file paths, OS hostnames, inference timings, or usage telemetry

The HTTP serving layer (`quantfunc serve` / `quantfunc.pipelines.http_server`) also blocks remote media URL fetching (`http://`, `https://`, `file://`, etc.) for SSRF protection, enforces `allowed_media_roots` confinement, and keeps LoRA loading fail-closed (`strict_lora_registry=True, lora_registry={}`) unless `--lora-dir` is explicitly configured.

---

## Full Air-Gapped / Offline Deployment

1. Deploy verified native engine binaries using any of three offline methods:
   - Run `quantfunc update --engine-only` (or `quantfunc install-engine`) on a connected staging host and copy the full `~/.cache/quantfunc/engine/<os>/<version>-<set>-cu<major>/` directory together with its `.engine-*.json` marker to the air-gapped host; **or**
   - Set `QF_NATIVE_SO_PATH` to point directly to your verified `libquantfunc.so` / `quantfunc.dll`; **or**
   - Point `QF_ENGINE_DIR` at a read-only shared directory provisioned by your image or operations team.
2. Runtime loading never performs background update checks (`load_lib()` and `from_pretrained()` default to `auto_install=False`; `QF_AUTO_UPDATE=0` is accepted as a deprecated compatibility no-op).
3. Pass local directories / `.safetensors` paths for `--model-id`, `--transformer`, `--upscaler-path`, and `--lora`, and set `HF_HUB_OFFLINE=1`.
4. Single-GPU official non-INT4 formats (`INT8 ConvRot`, `A8W4 ConvRot`, `SM120 NVFP4`), legacy free 4-bit (`LTX-2.5`, `Krea-2`), and `$0` free non-commercial 4-bit checkpoints run **100% offline with zero checks, zero hostname collection, and zero API key**; `QuantFunc Pro 4-bit` and Multi-GPU workloads support offline operation between periodic online renewals (including 30-day offline slot locks on Studio/Team).
