# QuantFunc Python SDK — Installation, Runtime Dependencies & Update Guide (`v0.1.12` · `Engine 0.0.30`)

This guide covers installing and updating the **QuantFunc Python SDK** (`v0.1.12`) and **Engine `0.0.30`** from **Cloudflare R2 (`https://releases.quantfunc.com/engine`)**, configuring official NVIDIA `cu12`/`cu13` runtime dependencies cleanly without dual-cuBLAS conflicts, and verifying native loading end to end.

> **AI Agent One-Step Skills:**
> - **Install Skill:** [`skills/quantfunc_install/SKILL.md`](../skills/quantfunc_install/SKILL.md)
> - **Update Skill:** [`skills/quantfunc_update/SKILL.md`](../skills/quantfunc_update/SKILL.md)
> - **SDK Usage Skill:** [`skills/quantfunc/SKILL.md`](../skills/quantfunc/SKILL.md)

---

## 1. Quick Start (Standard PyTorch CUDA Environment)

```bash
# 1. Install the Python SDK (pip or uv)
pip install "quantfunc[all] @ git+https://github.com/QuantFunc/Quantfunc-Python-SDK.git"
# Targeted extras: [diffusers], [transformers], [hf], [modelscope], [video], [serve], [vae-fast]

# 2. Explicitly install cryptographically verified Engine 0.0.30 from Cloudflare R2
quantfunc update --engine-only

# 3. Verify environment and native engine health
quantfunc doctor --json
```

### Default Engine Cache Paths (Never Inside `site-packages`)

| Platform | Default Cache Path | Override Env Variable |
|---|---|---|
| **Linux** | `~/.cache/quantfunc/engine/` (or `$XDG_CACHE_HOME/quantfunc/engine/`) | `QF_ENGINE_DIR` |
| **Windows** | `%LOCALAPPDATA%\quantfunc\engine\` | `QF_ENGINE_DIR` |

- **Zero Auto-Pull:** `import quantfunc`, `load_lib()`, and `from_pretrained()` perform zero network calls and spawn zero background download threads.
- **Mirror & Source Controls:**
  - `--source auto|r2|cn` (default: `auto`; legacy `--source github` and `--source modelscope` were retired in Engine `0.0.28` and fail closed with migration guidance)
  - `--mirror auto|global|cn` (when omitted or `auto`, respects `QF_ENGINE_MIRROR`, then falls back to `global`)
  - `--base-url https://... [--allow-private-mirror]` (enterprise intranet R2 mirror)
  - `QF_ENGINE_OFFLINE_MANIFEST=1` (strict air-gapped offline mode — zero outbound HTTP)

---

## 2. Runtime Dependencies & Anti-Duplicate cuBLAS Guide

Engine `>= 0.0.28` no longer depends on legacy monolithic CUDA math/vision runtime archives.

### Branch A — Standard Environment With Matching PyTorch CUDA (`12.x` or `13.x`)

- **Do NOT place duplicate CUDA `.so` / `.dll` files into `<ENGINE_DIR>`.** PyTorch already ships the matching CUDA runtime and cuBLAS libraries; duplicating them beside the engine causes dual-cuBLAS library conflicts.
- If old manually-copied auxiliary CUDA runtime files exist inside `<ENGINE_DIR>/<os>/<version>-<set>-cu<major>/`, remove **only** regular non-symlink files matching `libcudart.so.*`, `libcublas.so.*`, `libcublasLt.so.*`, `cudart64_*.dll`, `cublas64_*.dll`, `cublasLt64_*.dll` (never touch `torch/lib` or system directories).
- **OS Dependencies:**
  - **Linux:** System `libcurl` + OpenSSL 3 (`Ubuntu 24.04`: `sudo apt-get install -y libcurl4t64 libssl3t64`; `Ubuntu 22.04/Debian`: `sudo apt-get install -y libcurl4 libssl3`; `RHEL/Fedora`: `sudo dnf install -y libcurl openssl-libs`; driver `>= 580` for `cu13`, `>= 575` for `cu12`). In containers without `sudo`, add the package install line to your Dockerfile as `root`.
  - **Windows:** [Microsoft Visual C++ 2015–2022 Redistributable (`x64`)](https://aka.ms/vs/17/release/vc_redist.x64.exe) — verify its Authenticode signature is valid and issued to **`Microsoft Corporation`** before running (requires UAC administrator elevation).

### Branch B — Standalone C-API / No PyTorch CUDA Environment

1. Download the engine with explicit `--cuda` and `--sm` flags:
   ```bash
   quantfunc update --engine-only --cuda 13 --sm 89
   # Supported: --cuda 12|13, --sm 75|86|89|120
   ```
2. Download and SHA-256-verify the exact official NVIDIA PyPI wheel(s) for your OS and CUDA major, then extract **only** the listed 2–3 libraries flat by `basename` into `<ENGINE_DIR>/<os>/<version>-<set>-cu<major>/`:

> **Important Packaging Notes:**
> - **CUDA 13 uses un-suffixed package names** (`nvidia-cuda-runtime==13.0.96`, `nvidia-cublas==13.1.0.3`); never append a `-cu13` suffix (those PyPI entries are `0.0.1` empty placeholders).
> - **CUDA 12 must pin `nvidia-cublas-cu12==12.8.4.1`** because newer `12.9.x` releases omit `win_amd64` wheels.
> - **Windows CUDA 13 wheels nest DLLs under `nvidia/cu13/bin/x86_64/`** — flatten by `basename` and reject symlinks or `..` entries during extraction.

| OS × CUDA | Official NVIDIA PyPI Package & Verified Wheel SHA-256 | Wheel Member Paths to Extract Flat |
|---|---|---|
| **Linux `cu13`** | • `nvidia-cuda-runtime==13.0.96` (`manylinux2014_x86_64`)<br>`7f82250d7782aa23b6cfe765ecc7db554bd3c2870c43f3d1821f1d18aebf0548`<br>• `nvidia-cublas==13.1.0.3` (`manylinux_2_27_x86_64`)<br>`ee8722c1f0145ab246bccb9e452153b5e0515fd094c3678df50b2a0888b8b171` | • `nvidia/cu13/lib/libcudart.so.13`<br>• `nvidia/cu13/lib/libcublas.so.13`<br>• `nvidia/cu13/lib/libcublasLt.so.13` |
| **Linux `cu12`** | • `nvidia-cuda-runtime-cu12==12.8.90` (`manylinux2014_x86_64`)<br>`adade8dcbd0edf427b7204d480d6066d33902cab2a4707dcfc48a2d0fd44ab90`<br>• `nvidia-cublas-cu12==12.8.4.1` (`manylinux_2_27_x86_64`)<br>`8ac4e771d5a348c551b2a426eda6193c19aa630236b418086020df5ba9667142` | • `nvidia/cuda_runtime/lib/libcudart.so.12`<br>• `nvidia/cublas/lib/libcublas.so.12`<br>• `nvidia/cublas/lib/libcublasLt.so.12` |
| **Windows `cu13`** | • `nvidia-cublas==13.1.0.3` (`win_amd64`, single package)<br>`2a3b94a37def342471c59fad7856caee4926809a72dd5270155d6a31b5b277be` | • `nvidia/cu13/bin/x86_64/cublas64_13.dll`<br>• `nvidia/cu13/bin/x86_64/cublasLt64_13.dll` |
| **Windows `cu12`** | • `nvidia-cuda-runtime-cu12==12.8.90` (`win_amd64`)<br>`c0c6027f01505bfed6c3b21ec546f69c687689aad5f1a377554bc6ca4aa993a8`<br>• `nvidia-cublas-cu12==12.8.4.1` (`win_amd64`)<br>`47e9b82132fa8d2b4944e708049229601448aaad7e6f296f630f2d1a32de35af` | • `nvidia/cuda_runtime/bin/cudart64_12.dll`<br>• `nvidia/cublas/bin/cublas64_12.dll`<br>• `nvidia/cublas/bin/cublasLt64_12.dll` |

- **Regional / Direct Mirrors (Fail-Closed SHA-256 Verification Always Required):**
  - China PyPI mirrors: `https://pypi.tuna.tsinghua.edu.cn/simple/`, `https://mirrors.aliyun.com/pypi/simple/`
  - Direct NVIDIA Redistributable CDN: `https://developer.download.nvidia.com/compute/cuda/redist/redistrib_13.0.2.json` and `redistrib_12.8.1.json`
- When loading or probing the native engine in a standalone Python process without PyTorch CUDA (Branch B), set **both** `QF_NATIVE_ALLOW_UNVERIFIED_TOOLCHAIN=1` and `QF_NATIVE_SO_PATH=<ENGINE_DIR>/<os>/<version>-<set>-cu<major>/<libquantfunc.so|quantfunc.dll>` before calling `resolve_so_path()` and `load_lib(so_path=str(so_path))` (without PyTorch CUDA, automatic `torch.version.cuda`/SM discovery is unavailable).

---

## 3. Safe Updates & Signed Rollback

```bash
# 1. Read-only check (returns up_to_date, update_available, or sdk_update_required + release_notes_url)
quantfunc update --check --json

# 2a. Engine-only hot update (when status == update_available)
quantfunc update --engine-only

# 2b. Two-phase SDK + Engine upgrade (when status == sdk_update_required)
quantfunc update --upgrade-pkg

# 3. Signed rollback to a specific prior release (verifies <ver>/signed_manifest.json)
quantfunc update --engine-only --version 0.0.28
```

---

## 4. End-to-End Verification

```bash
quantfunc doctor --json
# Branch B (no PyTorch CUDA) — set BOTH env vars before running the probe below:
# export QF_NATIVE_ALLOW_UNVERIFIED_TOOLCHAIN=1
# export QF_NATIVE_SO_PATH="<ENGINE_DIR>/<os>/<version>-<set>-cu<major>/libquantfunc.so"  # or quantfunc.dll on Windows
python -c "
import ctypes
from pathlib import Path
from quantfunc.native import load_lib, resolve_so_path
from quantfunc.native.handle import query_hardware_ids

so_path = Path(resolve_so_path())
lib = load_lib(so_path=str(so_path))
lib.qf_version.restype = ctypes.c_char_p
print('host qf_version:', lib.qf_version().decode('utf-8'))
hw = query_hardware_ids(lib, device_id=0)
print('physical_gpus:', int(hw.physical_gpu_count), 'used_nvml:', bool(hw.used_nvml))

kern = sorted(p for p in so_path.parent.iterdir() if p.name.startswith('libquantfunc_kernels') and p.suffix.lower() in ('.so', '.dll'))[0]
klib = ctypes.CDLL(str(kern))
klib.qf_kernel_plugin_abi_version.restype = ctypes.c_int
print('kernel qf_kernel_plugin_abi_version:', int(klib.qf_kernel_plugin_abi_version()))
"
```

---

## 中文简要说明（安装、官方 CUDA 依赖与安全更新）

- **一键 Agent Skills**：让你的 AI 助手直接读取 [`skills/quantfunc_install/SKILL.md`](../skills/quantfunc_install/SKILL.md)（全新安装 + 依赖体检 + 启动验活）或 [`skills/quantfunc_update/SKILL.md`](../skills/quantfunc_update/SKILL.md)（3 分支安全更新 + 验活 + 签名回退）。
- **单一 R2 官方引擎源**：Engine `0.0.28` 起全部原生二进制统一托管于 Cloudflare R2（`https://releases.quantfunc.com/engine`）—— **现已上线（`v0.0.30`）**：自包含签名清单离线公钥验签 + 双下限防降级 + HTTP 字节区间断点续传（支持强 `ETag` 与 `206 Partial Content`）+ 全文件 SHA-256 强校验；**即将上线（下个版本）**：由 **Google Cloud 与 SSL.com** 硬件托管联合认证的 Windows Authenticode（`MYNDEER LLC` + RFC 3161 时间戳），待签名清单开启后通过原生 Win32 `WinVerifyTrust` 自动强制校验，客户端无需更新。旧 `--source github` / `modelscope` 已退役（可选 `[modelscope]` extra 仍保留用于按需下载第三方**模型权重**）。
- **防双 cuBLAS 冲突**：已装匹配主版本 PyTorch CUDA（`12.x` / `13.x`）的环境**禁止**向引擎目录重复复制 CUDA 库；无 PyTorch 的独立 C-API 环境按上表精确下载 4 组合官方 NVIDIA wheel 并强校验 SHA-256 后平铺提取 2–3 个库文件（支持清华 / 阿里云 PyPI 镜像与 NVIDIA CDN 直连，均须强制校验官方 SHA-256）。
- **端到端验收**：安装或更新后执行 `quantfunc doctor --json` 与上方双库探针（核验 Host `qf_version == "0.0.30"`、硬件查询及 Kernel `qf_kernel_plugin_abi_version == 17`）。
