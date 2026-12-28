---
name: quantfunc_update
description: "Safely update QuantFunc Python SDK packages (GitHub/PyPI) and cryptographically verified Cloudflare R2 (https://releases.quantfunc.com/engine) native engine binaries via 3-branch routing, verify cu12/cu13 dependency consistency, run dual-library startup verification with clean shutdown, and provide signed rollback instructions."
---

# QuantFunc Python SDK — Update Skill (`v0.1.12` · `Engine 0.0.30`)

Use this skill to safely check for and apply **QuantFunc Python SDK** and **native engine** updates from **Cloudflare R2 (`https://releases.quantfunc.com/engine`)** on Linux or Windows, verify runtime health, and leave zero lingering processes. (**Live now (`v0.0.30`)**: signed single-file manifest verified offline against pinned release public keys + dual-floor anti-downgrade + strong-`ETag` HTTP Range resume (`206 Partial Content`) + whole-file SHA-256; **coming soon (next release)**: hardware-backed **Google Cloud & SSL.com** Windows `MYNDEER LLC` Authenticode + RFC 3161 timestamp, automatically enforced via native Win32 `WinVerifyTrust` once flipped on in the signed release manifest with zero client update required.)

---

## Step 1: Capture Pre-Update Baseline (For Safe Rollback)

Before modifying any package or native library, record the currently installed SDK version, engine version (`<prev_ver>`), and cache directory:

```bash
quantfunc doctor --json
```

Note the current `sdk_version`, `engine_dir`, and active marker version (`<prev_ver>`) inside `<engine_dir>/<os>/.engine-*.json`.

---

## Step 2: Read-Only Check & 3-Branch Update Routing

Run the read-only update check against `https://releases.quantfunc.com/engine`:

```bash
quantfunc update --check --json
# Optional routing flags:
#   --mirror auto|global|cn   (defaults to QF_ENGINE_MIRROR, then global)
#   --source auto|r2|cn       (retired --source github / modelscope fail closed)
#   --base-url https://... [--allow-private-mirror]  (enterprise intranet mirror)
```

Inspect `engine.status`, `engine.update_available`, `engine.latest_version`, `engine.required_sdk_version`, and `engine.release_notes_url`, then follow the exact matching branch:

### Branch 1 — `status == "up_to_date"` (`update_available == false`)
- Both the Python SDK and native engine are already current.
- Report the installed versions and proceed to Step 4 only if the user asked for a health check or repair (use `quantfunc update --engine-only --force` only to repair the **same** version; `--force` never bypasses downgrade protection).

### Branch 2 — `status == "update_available"` (`update_available == true`)
- Display `engine.release_notes_url` and the version change (`installed_version -> latest_version`).
- Apply the **engine-only** update directly from R2 (no SDK package reinstall required):
  ```bash
  quantfunc update --engine-only
  # If running without PyTorch CUDA, pass explicit --cuda 12|13 --sm <75|86|89|120>
  ```

### Branch 3 — `status == "sdk_update_required"` (`update_available == false`, `required_sdk_version` set)
- The newest signed engine release requires a newer `quantfunc` Python SDK (`>= required_sdk_version`).
- Display `engine.required_sdk_version` and `engine.release_notes_url`, then run the two-phase upgrade (upgrades the Python package first via PEP 508 allowlisted spec, then re-execs the engine update phase):
  ```bash
  quantfunc update --upgrade-pkg
  # Or pin an explicit official package spec:
  # quantfunc update --upgrade-pkg --pkg-spec "quantfunc[all] @ git+https://github.com/QuantFunc/Quantfunc-Python-SDK.git"
  ```

> **Security Note:** If `quantfunc update --check` fails closed with a cryptographic signature, downgrade, or version substitution error, **stop immediately** — do not bypass verification or switch to an untrusted mirror.

---

## Step 3: Verify `cu12` / `cu13` Runtime Dependency Consistency

After updating, confirm that CUDA runtime dependencies still match the active engine pair and avoid dual-cuBLAS conflicts:

1. **Matching PyTorch CUDA (`12.x` or `13.x`) installed:**
   - Ensure no duplicate CUDA `.so`/`.dll` files sit inside `<ENGINE_DIR>/<os>/<version>-<set>-cu<major>/`.
   - If stale manually-copied auxiliary CUDA runtime files are present inside the managed engine pair directory, remove **only** regular non-symlink files matching the strict allowlist (`libcudart.so.*`, `libcublas.so.*`, `libcublasLt.so.*`, `cudart64_*.dll`, `cublas64_*.dll`, `cublasLt64_*.dll`) — never modify `torch/lib` or system directories.
2. **No PyTorch CUDA / missing standalone CUDA libraries:**
   - Follow **Branch B** of [`skills/quantfunc_install/SKILL.md`](../quantfunc_install/SKILL.md) to verify and extract the exact 2–3 libraries using the authoritative official NVIDIA PyPI packages and SHA-256 digests:
     - Linux `cu13`: `nvidia-cuda-runtime==13.0.96` (`7f82250d7782aa23b6cfe765ecc7db554bd3c2870c43f3d1821f1d18aebf0548`, `nvidia/cu13/lib/libcudart.so.13`), `nvidia-cublas==13.1.0.3` (`ee8722c1f0145ab246bccb9e452153b5e0515fd094c3678df50b2a0888b8b171`, `nvidia/cu13/lib/libcublas.so.13`, `nvidia/cu13/lib/libcublasLt.so.13`)
     - Linux `cu12`: `nvidia-cuda-runtime-cu12==12.8.90` (`adade8dcbd0edf427b7204d480d6066d33902cab2a4707dcfc48a2d0fd44ab90`, `nvidia/cuda_runtime/lib/libcudart.so.12`), `nvidia-cublas-cu12==12.8.4.1` (`8ac4e771d5a348c551b2a426eda6193c19aa630236b418086020df5ba9667142`, `nvidia/cublas/lib/libcublas.so.12`, `nvidia/cublas/lib/libcublasLt.so.12`)
     - Windows `cu13`: `nvidia-cublas==13.1.0.3` (`2a3b94a37def342471c59fad7856caee4926809a72dd5270155d6a31b5b277be`, `nvidia/cu13/bin/x86_64/cublas64_13.dll`, `nvidia/cu13/bin/x86_64/cublasLt64_13.dll`)
     - Windows `cu12`: `nvidia-cuda-runtime-cu12==12.8.90` (`c0c6027f01505bfed6c3b21ec546f69c687689aad5f1a377554bc6ca4aa993a8`, `nvidia/cuda_runtime/bin/cudart64_12.dll`), `nvidia-cublas-cu12==12.8.4.1` (`47e9b82132fa8d2b4944e708049229601448aaad7e6f296f630f2d1a32de35af`, `nvidia/cublas/bin/cublas64_12.dll`, `nvidia/cublas/bin/cublasLt64_12.dll`)
   - Windows OS check: if `vc_redist.x64.exe` is required, verify its `Microsoft Corporation` Authenticode signature before installing and note UAC elevation.

---

## Step 4: Mandatory End-to-End Startup Verification & Clean Shutdown

Verify the updated installation before finishing:

### 4.1 CLI Health Check

```bash
quantfunc doctor --json
```

### 4.2 Isolated Dual-Library Probe (Host + Kernel Plugin)

Run in a fresh Python process (when **PyTorch CUDA is absent / Branch B**, set **both** `QF_NATIVE_ALLOW_UNVERIFIED_TOOLCHAIN=1` and `QF_NATIVE_SO_PATH=<ENGINE_DIR>/<os>/<version>-<set>-cu<major>/<libquantfunc.so|quantfunc.dll>` before running):

```bash
# Branch B (no PyTorch CUDA) only:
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
host_ver = lib.qf_version().decode('utf-8')
assert host_ver, 'empty qf_version'
hw = query_hardware_ids(lib, device_id=0)
print('host_ok:', {'so': str(so_path), 'qf_version': host_ver, 'physical_gpus': int(hw.physical_gpu_count)})

kern_candidates = sorted(p for p in so_path.parent.iterdir() if p.name.startswith('libquantfunc_kernels') and p.suffix.lower() in ('.so', '.dll'))
assert kern_candidates, f'missing kernel plugin beside {so_path}'
klib = ctypes.CDLL(str(kern_candidates[0]))
klib.qf_kernel_plugin_abi_version.restype = ctypes.c_int
k_abi = int(klib.qf_kernel_plugin_abi_version())
assert k_abi == 17, f'unexpected kernel ABI: {k_abi}'
print('kernel_ok:', {'plugin': str(kern_candidates[0]), 'qf_kernel_plugin_abi_version': k_abi})
"
```

### 4.3 Optional `[serve]` Ephemeral Port Check & Exact-PID Shutdown

If `[serve]` is installed and serving verification is needed, bind an ephemeral `127.0.0.1:<free_port>` (`socket.bind(("127.0.0.1", 0))`), launch `quantfunc serve --host 127.0.0.1 --port <free_port> ...` inside `try ... finally`, poll `GET http://127.0.0.1:<free_port>/health` while checking `proc.poll() is None` each iteration until `HTTP 200`, and terminate **only** that child PID in `finally:` (`SIGTERM` → wait → `SIGKILL` on Linux; `taskkill /PID <pid> /T /F` on Windows), confirming port release and zero leftover processes.

---

## Step 5: Signed Rollback Instructions

If the updated engine causes a regression, roll back cleanly to the previously installed signed release `<prev_ver>`:

```bash
quantfunc update --engine-only --version <prev_ver>
```

- Explicit `--version <prev_ver>` downloads `<prev_ver>/signed_manifest.json` from `https://releases.quantfunc.com/engine`, verifies its cryptographic signature, enforces anti-substitution (`engine_version == <prev_ver>`), and verifies `min_sdk_version` compatibility before installing.
- Remind the user to restart any long-running Python / `quantfunc serve` processes so the updated native library takes effect.
