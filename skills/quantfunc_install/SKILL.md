---
name: quantfunc_install
description: "Install QuantFunc Python SDK (v0.1.12) and cryptographically verified Engine 0.0.30 from Cloudflare R2 (https://releases.quantfunc.com/engine), configure official NVIDIA cu12/cu13 runtime dependencies without dual-cuBLAS conflicts, and run end-to-end startup verification with clean shutdown."
---

# QuantFunc Python SDK — Install Skill (`v0.1.12` · `Engine 0.0.30`)

Use this skill to install the **QuantFunc Python SDK** (`pip` / `uv` / `conda`) and its **Engine `0.0.30`** native libraries on Linux or Windows (`x86_64` / `AMD64`, consumer & workstation GPUs **SM75 / SM86 / SM89 / SM120**, CUDA `12` or `13`).

- **Official Engine Release Endpoint:** `https://releases.quantfunc.com/engine` (Cloudflare R2 — **live now (`v0.0.30`)**: signed single-file manifest verified offline against pinned release public keys, dual-floor anti-downgrade, strong-`ETag` HTTP Range resume (`206 Partial Content`), and whole-file SHA-256 verification; **coming soon (next release)**: hardware-backed **Google Cloud & SSL.com** Windows `MYNDEER LLC` Authenticode + RFC 3161 timestamp, automatically enforced via native Win32 `WinVerifyTrust` once enabled in the signed release manifest with zero client update required).
- **No Monolithic Runtime Archive:** Engine `>= 0.0.28` no longer depends on legacy monolithic CUDA math/vision runtime archives.
- **Zero Auto-Pull:** `import quantfunc` and `load_lib()` never download binaries automatically. All engine installs happen via explicit `quantfunc update` / `quantfunc install-engine` into a user-writable cache (never into `site-packages`).

---

## Step 1: Probe Target Environment

Collect OS, architecture, Python package manager (`pip` / `uv` / `conda`), NVIDIA driver, GPU SM, PyTorch CUDA runtime, and cache path before changing anything:

```bash
python -c "
import os, platform, shutil, subprocess, sys
print('os:', platform.system(), platform.machine(), 'python:', sys.version.split()[0])
print('executable:', sys.executable)
print('tools:', {k: bool(shutil.which(k)) for k in ('pip', 'uv', 'conda', 'nvidia-smi')})
try:
    import torch
    cap = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None
    print('torch:', torch.__version__, 'cuda:', torch.version.cuda, 'sm:', (cap[0]*10+cap[1]) if cap else None)
except Exception as exc:
    print('torch: unavailable', exc)
"
nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv,noheader
```

- **Default engine cache directories** (overridable via `QF_ENGINE_DIR`):
  - **Linux:** `~/.cache/quantfunc/engine/` (or `$XDG_CACHE_HOME/quantfunc/engine/`)
  - **Windows:** `%LOCALAPPDATA%\quantfunc\engine\`
- **Minimum NVIDIA driver:** `>= 580` for CUDA `13` (`cu13`), `>= 575` for CUDA `12` (`cu12`).
- **Supported GPUs:** SM `75`, `86`, `89`, `120` (6 GB+ VRAM).

---

## Step 2: Install QuantFunc Python SDK

Install into the target `venv` / `conda` / `uv` environment (never system-wide without user consent):

```bash
# Full install (pip)
pip install "quantfunc[all] @ git+https://github.com/QuantFunc/Quantfunc-Python-SDK.git"

# Or with uv
uv pip install "quantfunc[all] @ git+https://github.com/QuantFunc/Quantfunc-Python-SDK.git"

# Minimal or targeted optional extras (for example model weights via HF or ModelScope, or HTTP serving):
# pip install "quantfunc[diffusers,transformers,hf] @ git+https://github.com/QuantFunc/Quantfunc-Python-SDK.git"
# Extras available: [all], [diffusers], [transformers], [hf], [modelscope], [video], [serve], [vae-fast]
```

> Note: The `[modelscope]` extra is strictly optional and only used for downloading third-party **model weights** when requested by the user; native engine binaries are always distributed via `https://releases.quantfunc.com/engine`.

---

## Step 3: Download & Verify Engine `0.0.30` from Cloudflare R2

- **With PyTorch CUDA installed (auto-detects CUDA major and GPU SM):**
  ```bash
  quantfunc update --engine-only
  # Optional mirror/source controls:
  #   --mirror auto|global|cn   (defaults to QF_ENGINE_MIRROR, then global)
  #   --source auto|r2|cn       (retired --source github / modelscope fail closed)
  #   --base-url https://... [--allow-private-mirror]  (enterprise intranet mirror)
  #   QF_ENGINE_OFFLINE_MANIFEST=1                     (strict air-gap mode, 0 outbound HTTP)
  ```
- **Without PyTorch CUDA (Branch B — standalone C-API / minimal environment):**
  Pass `--cuda` and `--sm` explicitly because `torch` is absent:
  ```bash
  quantfunc update --engine-only --cuda 13 --sm 89
  # Replace --cuda 12|13 and --sm 75|86|89|120 to match the machine's driver and GPU.
  ```

---

## Step 4: Runtime Dependency Decision Tree (Anti-Duplicate cuBLAS Guard)

Because Linux engine libraries resolve siblings via `$ORIGIN` and Windows uses `LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR`, placing duplicate CUDA libraries beside the engine when PyTorch already provides them causes dual-cuBLAS family conflicts. Always classify the environment into **Branch A** or **Branch B**:

### Branch A — Target Python Already Has Matching PyTorch CUDA (`12.x` or `13.x`)

Check whether `torch.version.cuda` starts with `12.` or `13.` matching the installed engine pair and its CUDA runtime/cuBLAS libraries are present:

1. **DO NOT copy or extract any CUDA `.so` / `.dll` files into `<ENGINE_DIR>`.**
2. **Managed cache allowlist cleanup (only if stale auxiliary CUDA runtime files were manually copied earlier):**
   Inspect only the managed engine pair directory (`<ENGINE_DIR>/<os>/<version>-<set>-cu<major>/`). Delete **only** regular, non-symlink files matching this strict allowlist — **never** touch `torch/lib`, `site-packages/nvidia`, or system directories:
   - Linux: `libcudart.so.*`, `libcublas.so.*`, `libcublasLt.so.*`
   - Windows: `cudart64_*.dll`, `cublas64_*.dll`, `cublasLt64_*.dll`
3. **Verify OS-level libraries only:**
   - **Linux:** Ensure system `libcurl` and OpenSSL 3 are installed (`Ubuntu 24.04`: `libcurl4t64 libssl3t64`; `Ubuntu 22.04/Debian`: `libcurl4 libssl3`; `RHEL/Fedora`: `libcurl openssl-libs`). If running in a container without `sudo`/root privileges, do **not** attempt unsafe workarounds — report the exact `apt-get` / `dnf` package line for the user's Dockerfile or image administrator.
   - **Windows:** Ensure Microsoft Visual C++ 2015–2022 Redistributable (`x64`) is installed. If missing, download `https://aka.ms/vs/17/release/vc_redist.x64.exe`, **verify its Authenticode signature is valid and issued to `Microsoft Corporation` before running**, and inform the user that UAC administrator elevation is required to install it.

### Branch B — No PyTorch CUDA (or Portable Python Missing Matching cuBLAS / Standalone C-API)

Extract **only** the 2–3 exact CUDA shared libraries for the machine's OS and CUDA major into the managed engine pair directory (`<ENGINE_DIR>/<os>/<version>-<set>-cu<major>/`), flat by `basename`.

> **Critical Packaging Rules (Verified on Clean GPU Containers):**
> - **CUDA 13 packages do NOT carry a `-cu13` suffix:** always use `nvidia-cuda-runtime==13.0.96` and `nvidia-cublas==13.1.0.3`. Do **not** append `-cu13` to the package name (`0.0.1` placeholder packages on PyPI contain no libraries).
> - **CUDA 12 must pin `nvidia-cublas-cu12==12.8.4.1`:** newer `12.9.x` releases omit `win_amd64` wheels.
> - **Windows CUDA 13 wheel nests DLLs under `x86_64/`:** extract `nvidia/cu13/bin/x86_64/cublas64_13.dll` and `nvidia/cu13/bin/x86_64/cublasLt64_13.dll` flat by `basename`.

#### Authoritative 4-Combination Matrix (Official NVIDIA PyPI Packages & Verified SHA-256)

| Target | Official PyPI Package & Exact Wheel SHA-256 | Exact Wheel Member Paths (Flatten by `basename`) |
|---|---|---|
| **Linux `cu13`** | • `nvidia-cuda-runtime==13.0.96` (`manylinux2014_x86_64`, `2,243,632 B`)<br>`7f82250d7782aa23b6cfe765ecc7db554bd3c2870c43f3d1821f1d18aebf0548`<br>• `nvidia-cublas==13.1.0.3` (`manylinux_2_27_x86_64`, `423,133,236 B`)<br>`ee8722c1f0145ab246bccb9e452153b5e0515fd094c3678df50b2a0888b8b171` | • `nvidia/cu13/lib/libcudart.so.13`<br>• `nvidia/cu13/lib/libcublas.so.13`<br>• `nvidia/cu13/lib/libcublasLt.so.13` |
| **Linux `cu12`** | • `nvidia-cuda-runtime-cu12==12.8.90` (`manylinux2014_x86_64`, `954,765 B`)<br>`adade8dcbd0edf427b7204d480d6066d33902cab2a4707dcfc48a2d0fd44ab90`<br>• `nvidia-cublas-cu12==12.8.4.1` (`manylinux_2_27_x86_64`, `594,346,921 B`)<br>`8ac4e771d5a348c551b2a426eda6193c19aa630236b418086020df5ba9667142` | • `nvidia/cuda_runtime/lib/libcudart.so.12`<br>• `nvidia/cublas/lib/libcublas.so.12`<br>• `nvidia/cublas/lib/libcublasLt.so.12` |
| **Windows `cu13`** | • **Single package only:** `nvidia-cublas==13.1.0.3` (`win_amd64`, `404,355,960 B`)<br>`2a3b94a37def342471c59fad7856caee4926809a72dd5270155d6a31b5b277be` | • `nvidia/cu13/bin/x86_64/cublas64_13.dll`<br>• `nvidia/cu13/bin/x86_64/cublasLt64_13.dll` |
| **Windows `cu12`** | • `nvidia-cuda-runtime-cu12==12.8.90` (`win_amd64`, `944,318 B`)<br>`c0c6027f01505bfed6c3b21ec546f69c687689aad5f1a377554bc6ca4aa993a8`<br>• `nvidia-cublas-cu12==12.8.4.1` (`win_amd64`, `567,544,208 B`)<br>`47e9b82132fa8d2b4944e708049229601448aaad7e6f296f630f2d1a32de35af` | • `nvidia/cuda_runtime/bin/cudart64_12.dll`<br>• `nvidia/cublas/bin/cublas64_12.dll`<br>• `nvidia/cublas/bin/cublasLt64_12.dll` |

#### Alternate Official / Regional Download Mirrors (Fail-Closed SHA-256 Required)

- **PyPI JSON metadata:** `https://pypi.org/pypi/<pkg>/<ver>/json`
- **Optional China PyPI simple mirrors:** `https://pypi.tuna.tsinghua.edu.cn/simple/` or `https://mirrors.aliyun.com/pypi/simple/`
- **Direct NVIDIA Redistributable CDN (enterprise fallback):**
  - CUDA 13.0.2: `https://developer.download.nvidia.com/compute/cuda/redist/redistrib_13.0.2.json`
  - CUDA 12.8.1: `https://developer.download.nvidia.com/compute/cuda/redist/redistrib_12.8.1.json`

**Fail-Closed Extraction Rule:** Regardless of mirror, ALWAYS compute the downloaded wheel's SHA-256 and assert exact equality with the official digest in the table above before opening the archive. Extract using pure-Python `zipfile`: reject symlink zip entries (`(info.external_attr >> 16) & 0o170000 == 0o120000`), reject `..` / absolute paths, match exact member path allowlist, and write flat to `<PAIR_DIR>/<basename>` atomically.

Also verify OS dependencies (Linux `libcurl4`/`libssl3` with non-`sudo` container guidance; Windows `vc_redist.x64.exe` with `Microsoft Corporation` Authenticode verification + UAC notice).

> **Standalone C-API Note (No PyTorch CUDA):** When probing `resolve_so_path()` / `quantfunc.native.load_lib()` in a Python environment without PyTorch CUDA installed, set **both** `QF_NATIVE_ALLOW_UNVERIFIED_TOOLCHAIN=1` and `QF_NATIVE_SO_PATH=<ENGINE_DIR>/<os>/<version>-<set>-cu<major>/<libquantfunc.so|quantfunc.dll>` so path resolution and loading do not require `torch.version.cuda` or PyTorch GPU SM detection.

---

## Step 5: Mandatory End-to-End Startup Verification & Clean Shutdown

Never declare installation complete until **all** checks below pass:

### 5.1 CLI Diagnostics

```bash
quantfunc doctor --json
```

Confirm `sdk_version` is `0.1.12`, `engine_dir` points to the expected user cache, and `engine_status` has no error.

### 5.2 Isolated Dual-Library Native Probe (Host + Kernel Plugin)

Run in a fresh isolated Python subprocess (for **Branch B without PyTorch CUDA**, set **both** `QF_NATIVE_ALLOW_UNVERIFIED_TOOLCHAIN=1` and `QF_NATIVE_SO_PATH=<ENGINE_DIR>/<os>/<version>-<set>-cu<major>/<libquantfunc.so|quantfunc.dll>` before running):

```bash
# Branch B (no PyTorch CUDA) only:
# export QF_NATIVE_ALLOW_UNVERIFIED_TOOLCHAIN=1
# export QF_NATIVE_SO_PATH="<ENGINE_DIR>/<os>/<version>-<set>-cu<major>/libquantfunc.so"  # or quantfunc.dll on Windows
python -c "
import ctypes, os
from pathlib import Path
import quantfunc
from quantfunc.native import load_lib, resolve_so_path
from quantfunc.native.handle import query_hardware_ids

so_path = Path(resolve_so_path())
lib = load_lib(so_path=str(so_path))
lib.qf_version.restype = ctypes.c_char_p
host_ver = lib.qf_version().decode('utf-8')
assert host_ver == '0.0.30', f'unexpected host qf_version: {host_ver!r}'

hw = query_hardware_ids(lib, device_id=0)
print('host_ok:', {'so': str(so_path), 'qf_version': host_ver, 'physical_gpus': int(hw.physical_gpu_count), 'used_nvml': bool(hw.used_nvml)})

# Independently load sibling kernel plugin and verify ABI version == 17
kern_candidates = sorted(p for p in so_path.parent.iterdir() if p.name.startswith('libquantfunc_kernels') and p.suffix.lower() in ('.so', '.dll'))
assert kern_candidates, f'missing kernel plugin beside {so_path}'
klib = ctypes.CDLL(str(kern_candidates[0]))
klib.qf_kernel_plugin_abi_version.restype = ctypes.c_int
k_abi = int(klib.qf_kernel_plugin_abi_version())
assert k_abi == 17, f'unexpected kernel ABI: {k_abi}'
print('kernel_ok:', {'plugin': str(kern_candidates[0]), 'qf_kernel_plugin_abi_version': k_abi})
"
```

### 5.3 Optional HTTP Serving Probe (`[serve]`) & Exact-PID Clean Shutdown

If the user installed `[serve]` (or requests HTTP server verification) and has a local model checkpoint available, verify serving strictly on an **ephemeral free loopback port** and shut it down cleanly in `finally:`:

```python
import os, signal, socket, subprocess, sys, time, urllib.request

with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
    s.bind(("127.0.0.1", 0))
    free_port = s.getsockname()[1]

cmd = [
    sys.executable, "-m", "quantfunc.cli", "serve",
    "--host", "127.0.0.1", "--port", str(free_port),
    # pass user's --model, --model-id, --transformer-path
]
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
try:
    deadline = time.monotonic() + 60.0
    healthy = False
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"serve exited early with rc={proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{free_port}/health", timeout=2.0) as resp:
                if resp.status == 200:
                    healthy = True
                    break
        except Exception:
            time.sleep(0.5)
    assert healthy, f"GET /health did not return HTTP 200 on 127.0.0.1:{free_port}"
finally:
    # Terminate ONLY the spawned child PID (never kill unrelated processes)
    if proc.poll() is None:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], check=False)
        else:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)
    # Verify port is released and zero leftover process remains
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as check_s:
        check_s.bind(("127.0.0.1", free_port))
```

Confirm zero leftover temporary files or child processes before reporting completion to the user.
