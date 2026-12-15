# Security Policy

We take the security of the QuantFunc Python SDK and its users seriously. All Python source code in this repository is open and auditable under the Apache-2.0 license, while the QuantFunc native engine binaries downloaded at install time are proprietary and verified before loading.

## Reporting a Vulnerability

Please report security issues **privately** — do **not** open a public GitHub issue for a suspected vulnerability.

- **Email:** `quantfunc@myndeer.net`

Please include:

- A clear description of the issue and its security impact.
- Minimal reproduction steps (affected SDK version, OS, Python / PyTorch version, GPU model if relevant).
- Relevant logs or crash traces (redacting any API keys or credentials).

## Response Targets

- **Acknowledgement:** within 3 business days.
- **Initial triage:** within 7 business days.
- **Status updates:** at least every 14 days while open.
- **Remediation:** High/Critical issues targeted within 90 days with coordinated disclosure.

## Security Guarantees in This SDK

### Network & Offline Guarantees

- **Single-GPU official & community-standard / non-commercial free baseline (`$0`, 100% offline):** Single-GPU (`world_size == 1`) inference with official formats (`INT8 ConvRot`, `A8W4 ConvRot`, `SM120 NVFP4`, dense `BF16/FP16`), legacy free 4-bit releases (`LTX-2.5`, `Krea-2`), and 4-bit weights for the 4 strictly non-commercial upstream families (`Ideogram 4.6 dev`, `Bria FIBO 2.0 / 1.5`, `Qwen-Image-2.1`, `FLUX.2 [dev]` & `[klein] 9B`, under upstream terms) executes **permanently free (`$0`) and 100% offline** with zero network checks, zero subscription, zero hostname collection, and no API key required.
- **`QuantFunc Pro 4-bit` & Multi-GPU Parallel Inference (`ParallelConfig` / `world_size > 1`) — Plan A Weighted GPU Seats:** New CUDA machines include an automatic **7-day API-key-free GPU-hardware-bound trial**. Paid subscriptions use weighted GPU seats (`1 seat = up to 2 GPUs`, `slots_consumed = max(1, ceil(gpu_count / 2))`) across **Personal** (`$12/mo` · `$120/yr`, 1 seat, `<= 2` consumer GPUs incl. GeForce RTX 20/30/40/50 & Tesla T4), **Studio** (`$69/mo` · `$690/yr`, 6 seats, `<= 4` GPUs incl. 4-SM workstation/pro cards & 30-day offline slot lock), **Team** (`$219/mo` · `$2,190/yr`, 20 seats, `<= 8` GPUs), and **Enterprise** (custom datacenter & cluster licensing), with self-service device unbinding at [`https://www.quantfunc.com/account`](https://www.quantfunc.com/account) and zero background inference heartbeats. Strict non-commercial upstream models remain permanently excluded from paid commercial tiers (`$0` free under upstream terms), while revenue-threshold community models (`FLUX.3 Image`, `MiniMax-H3`, `LTX-2.5`, `Krea-2`) follow their upstream threshold terms; see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
- **`quantfunc serve` Commercial Serving Terms:** Self-hosted and internal or authorized commercial HTTP serving via `quantfunc serve` / `ServingPipeline` is supported under **Studio**, **Team**, and **Enterprise** plans (subject to upstream model licenses). Sharing a single account key to resell API access to third parties or bypass weighted GPU seat metering is strictly prohibited.
- **Machine Hostname (`machine_name`) Privacy Disclosure & Ephemeral Cloud Leases (`QF_LICENSE_MODE=cloud_lease`):** Single-GPU free inference performs zero network calls and never collects hostnames. Only during network-authenticated activation, trial verification, binding, or renewal (`QuantFunc Pro 4-bit` or Multi-GPU), the client optionally includes a control-character-sanitized local OS hostname (`machine_name`, truncated to `<= 128` UTF-8 bytes) strictly so the Account Portal and seat-limit diagnostics display identifiable device names for self-service unbinding. For ephemeral cloud containers (AutoDL / RunPod / Modal), setting `QF_LICENSE_MODE=cloud_lease` with `QUANTFUNC_API_KEY` obtains temporary cloud leases that auto-release seats on expiry without consuming permanent unbind quotas.
- **Air-gapped / offline by default:** Bare `import quantfunc`, `load_lib()`, and `from_pretrained()` perform zero network I/O and spawn zero background update threads (`auto_install=False` by default); native engine updates happen only when explicitly invoked via `quantfunc update` / `quantfunc install-engine` (`QF_AUTO_UPDATE=0` is retained as a deprecated no-op alongside `QF_NATIVE_SO_PATH`).
- **Zero content collection:** Prompts, images, videos, audio, LoRA weights, and workflows are never transmitted remotely.

### API Key Handling

- Never commit API keys to source control, notebooks, or example scripts.
- Provide keys via the `QUANTFUNC_API_KEY` environment variable or save them using `quantfunc auth set-key` (interactive `getpass` prompt or `--stdin`; positional command-line arguments are rejected so keys do not leak to process listings or shell history).
- Saved credentials are stored in `~/.config/quantfunc/config.json` (parent directory `0o700`, file `0o600` on POSIX) using atomic temporary files (`O_WRONLY | O_CREAT | O_EXCL` with `O_NOFOLLOW` on POSIX).
- Exceptions, repr strings, and log messages never emit raw API keys.

### Engine Binary Verification

- Engine binaries are installed into a user-writable cache directory (`~/.cache/quantfunc/engine` or `QF_ENGINE_DIR`) and never written into `site-packages`.
- All manifest and binary fetches resolve direct HTTPS release URLs from bundled static `engine_manifest.json` (zero GitHub REST API calls, `--mirror auto|global|cn` with automatic fallback) and enforce strict URL + IP/DNS Anti-SSRF validation (rejecting non-HTTPS schemes, embedded credentials, query strings, fragments, plaintext redirects, non-global/private/metadata IPs, and unverified proxy tunnel targets; private/intranet HTTPS mirrors require explicit `--allow-private-mirror` or `QF_ALLOW_PRIVATE_MIRROR=1`).
- Optional SDK self-upgrade (`quantfunc update --upgrade-pkg`) enforces a strict PEP 508 allowlist on `--pkg-spec` and executes `pip` with `shell=False` and `--` argument separation.
- Every downloaded artifact is verified against its published SHA-256 digest before atomic replacement (never falling back to an untrusted mirror on checksum mismatch); official Windows/release artifacts also carry **AWS code signing / Windows `MYNDEER LLC` Authenticode** publisher verification.
- On Windows, the installer performs native `WinVerifyTrust` (`WINTRUST_ACTION_GENERIC_VERIFY_V2`, cache-only CRL/OCSP offline check) + `CryptQueryObject` Authenticode validation requiring publisher `MYNDEER LLC` with zero external shell subprocesses.
- On Linux and Windows, the loader verifies host/kernel build pairing, PyTorch CUDA major version alignment (CUDA 12 or 13), and `QF_KERNEL_PLUGIN_DIR` directory/file safety (rejecting symlinks and unsafe permissions on POSIX).

## Safe Harbor

Good-faith security research conducted in accordance with this policy—avoiding privacy violations, data destruction, and service disruption—is authorized.

## Legal & Related Policies

- **Publisher:** MYNDEER LLC (`quantfunc@myndeer.net`)
- **Terms of Service:** https://www.quantfunc.com/terms
- **Privacy Policy:** https://www.quantfunc.com/privacy
- **Network & Offline Policy:** [`docs/NETWORK.md`](docs/NETWORK.md)
- **Third-Party Notices & Model Licenses:** [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)
