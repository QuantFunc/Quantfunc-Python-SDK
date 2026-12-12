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

- **Official / standard quantized checkpoints (`INT8 ConvRot`, `A8W4 ConvRot`, `SM120 NVFP4`, dense `BF16/FP16`):** Execute **100% offline** with zero network requests and no API key required.
- **QuantFunc INT4 checkpoints:** Perform only a **one-time HTTPS metadata download on first load** and cache it locally; all subsequent loads and inference runs execute **100% offline** with zero background heartbeats and zero telemetry.
- **Air-gapped / offline by default:** Bare `import quantfunc`, `load_lib()`, and `from_pretrained()` perform zero network I/O and spawn zero background update threads (`auto_install=False` by default); native engine updates happen only when explicitly invoked via `quantfunc update` / `quantfunc install-engine` (`QF_AUTO_UPDATE=0` is retained as a deprecated no-op alongside `QF_NATIVE_SO_PATH`).
- **Zero content collection:** Prompts, images, videos, audio, LoRA weights, and workflows are never transmitted remotely.

### API Key Handling

- Never commit API keys to source control, notebooks, or example scripts.
- Provide keys via the `QUANTFUNC_API_KEY` environment variable or save them using `quantfunc auth set-key` (interactive `getpass` prompt or `--stdin`; positional command-line arguments are rejected so keys do not leak to process listings or shell history).
- Saved credentials are stored in `~/.config/quantfunc/config.json` (parent directory `0o700`, file `0o600` on POSIX) using atomic temporary files (`O_WRONLY | O_CREAT | O_EXCL` with `O_NOFOLLOW` on POSIX).
- Exceptions, repr strings, and log messages never emit raw API keys.

### Engine Binary Verification

- Engine binaries are installed into a user-writable cache directory (`~/.cache/quantfunc/engine` or `QF_ENGINE_DIR`) and never written into `site-packages`.
- All manifest and binary fetches require HTTPS (`https://`) with strict URL + IP/DNS Anti-SSRF validation (rejecting non-HTTPS schemes, embedded credentials, query strings, fragments, plaintext redirects, non-global/private/metadata IPs, and unverified proxy tunnel targets; private/intranet HTTPS mirrors require explicit `--allow-private-mirror` or `QF_ALLOW_PRIVATE_MIRROR=1`).
- Optional SDK self-upgrade (`quantfunc update --upgrade-pkg`) enforces a strict PEP 508 allowlist on `--pkg-spec` and executes `pip` with `shell=False` and `--` argument separation.
- Every downloaded artifact is verified against its published SHA-256 digest before atomic replacement.
- On Linux and Windows, the loader verifies host/kernel build pairing, PyTorch CUDA major version alignment (CUDA 12 or 13), and `QF_KERNEL_PLUGIN_DIR` directory/file safety (rejecting symlinks and unsafe permissions on POSIX).

## Safe Harbor

Good-faith security research conducted in accordance with this policy—avoiding privacy violations, data destruction, and service disruption—is authorized.

## Legal & Related Policies

- **Publisher:** MYNDEER LLC (`quantfunc@myndeer.net`)
- **Terms of Service:** https://www.quantfunc.com/terms
- **Privacy Policy:** https://www.quantfunc.com/privacy
- **Network & Offline Policy:** [`docs/NETWORK.md`](docs/NETWORK.md)
