<div align="center" style="margin-top: 32px;">
  <img src="https://raw.githubusercontent.com/QuantFunc/ComfyUI-QuantFunc/main/assets/logo.webp" width="300" alt="QuantFunc Logo">
</div>

<p align="center">
  🌐 <a href="https://www.quantfunc.com/">Website</a> &nbsp;|&nbsp;
  🤗 <a href="https://huggingface.co/QuantFunc">Hugging Face</a> &nbsp;|&nbsp;
  🤖 <a href="https://www.modelscope.cn/profile/QuantFunc">ModelScope</a> &nbsp;|&nbsp;
  💬 <a href="#wechat">WeChat (微信)</a> &nbsp;|&nbsp;
  🎮 <a href="https://discord.gg/jCp9TpFWcn">Discord</a>
</p>

# QuantFunc Python SDK

Drop-in, layered Python acceleration runtime for image, video, and audio-video diffusion pipelines built on `torch` and `diffusers`, powered by **QuantFunc PC Engine `0.0.22`** (`5.3–6.5 MiB` native engine download on Linux; `22.4–28.2 MiB` on Windows across SM75 / SM86 / SM89 / SM120, CUDA 12 & CUDA 13).

- **Pure-Python wheel (`py3-none-any`)**: lightweight `torch>=2.4` core with [`requirements.txt`](requirements.txt) and optional extras for `diffusers`, `transformers`, HuggingFace Hub, and ModelScope.
- **1–3 line drop-in**: replace a pipeline's `transformer` with a `QuantFunc*Transformer` and keep the rest of your `diffusers` workflow intact.
- **Fast startup & native kernel speed**: `~0.19 s` cold init, `0.54–1.49 s` NVMe model loads (`1.8 ms` LoRA hot-swap), **1.15×–1.56×** median linear speedup over `ComfyUI-Kitchen` (`int8_convrot`), and **1.61×–5.31×** median attention speedup over PyTorch SDPA (`int8` cosine similarity `0.9989–0.9999`, 4K normal `0.9990–0.9999`).
- **Zero-boilerplate session management**: automatic Tier-1 scheduler hooks (`attach_session_hooks`) and Tier-2 fallback tracking, without mutating `pipe.__class__`.
- **ComfyUI-aligned `res_multistep` default**: drop-in `FlowMatchResMultistepScheduler` (2nd-order exponential multistep, `eta=0.0`) enabled automatically by all pipeline loaders (`scheduler="res_multistep"` by default, with `scheduler="euler"` / `"keep"` and zero-cost online per-request switching via `sampler="euler" | "res_multistep"`).
- **Automatic native engine lifecycle**: zero-config install on first load, non-blocking background update checks with offline fallback, SHA-256 verification, Windows locked-DLL rename-aside, and fail-closed rollback.
- **Model-agnostic multi-stage sampling & LTX-2.5 AV conditioning**: generic `MultiStageRunner` for 2-stage and N-stage workflows, plus full LTX-2.5 `ref_audio` & per-frame video/audio mask support and thin presets for Krea-2, Qwen-Image-2.1, LTX-2.5 AV, and MiniMax-H3 AV.

---

## Quickstart

### 1. Image T2I (Krea-2)

```python
import torch
from diffusers import Krea2Pipeline
from quantfunc import QuantFuncKrea2Transformer2DModel, attach_session_hooks, enable_offload

transformer = QuantFuncKrea2Transformer2DModel.from_pretrained(
    "/path/to/krea2-quantfunc.safetensors",
    torch_dtype=torch.bfloat16,
)
pipe = Krea2Pipeline.from_pretrained(
    "krea/krea-2",
    transformer=transformer,
    torch_dtype=torch.bfloat16,
)
attach_session_hooks(pipe)
enable_offload(pipe, mode="model")

image = pipe("a cinematic mountain sunrise", num_inference_steps=8).images[0]
image.save("krea2.png")
```

### 2. Audio-Video Generation (LTX-2.5 AV)

```python
import torch
from diffusers import LTX2Pipeline
from quantfunc import (
    QuantFuncLTX25Transformer3DModel,
    SolConfig,
    apply_cache_on_pipe,
    apply_sol_on_pipe,
    ensure_deterministic_scheduler,
)

transformer = QuantFuncLTX25Transformer3DModel.from_pretrained(
    "/path/to/ltx25-quantfunc.safetensors",
    torch_dtype=torch.bfloat16,
)
pipe = LTX2Pipeline.from_pretrained(
    "Lightricks/LTX-2.5",
    transformer=transformer,
    torch_dtype=torch.bfloat16,
)
ensure_deterministic_scheduler(pipe)
apply_cache_on_pipe(pipe, block_cache=0.05, step_cache=0.12)
apply_sol_on_pipe(pipe, "balanced")  # unified Engine 0.0.22 profiles: "off" | "quality" | "balanced" | "fast"

out = pipe("ocean waves crashing at dusk", num_frames=121, num_inference_steps=20)
```

### 3. Automatic Architecture Discovery

```python
from quantfunc import AutoQuantFuncTransformer

transformer = AutoQuantFuncTransformer.from_pretrained("/path/to/checkpoint.safetensors")
```

---

## Installation & Authentication

```bash
# Option A: Clone and initialize the full bound dependency environment
git clone https://github.com/QuantFunc/Quantfunc-Python-SDK.git
cd Quantfunc-Python-SDK
pip install -r requirements.txt
pip install --no-deps -e .

# Option B: Direct install from GitHub (PEP 508 syntax, pip >= 25 compatible)
pip install "quantfunc[all] @ git+https://github.com/QuantFunc/Quantfunc-Python-SDK.git@v0.1.02-engine-0.0.22"

# Optional: pre-download native engine binaries (5.3–28.2 MiB per GPU) into ~/.cache/quantfunc/engine
quantfunc install-engine

# Store your QuantFunc API key safely (interactive prompt or --stdin; never passed in argv)
quantfunc auth set-key
# Or via stdin:
# printf '%s\n' "$QUANTFUNC_API_KEY" | quantfunc auth set-key --stdin

# Verify environment and configuration
quantfunc doctor
```

> **Note on PyTorch & CUDA:** Install a CUDA 12 or CUDA 13 build of `torch>=2.4` matching your NVIDIA driver before running `pip install -r requirements.txt` (or let your existing CUDA PyTorch environment satisfy `torch>=2.4`). For LTX-2.5 `diffusers` pipelines, `diffusers>=0.37` (or `diffusers@main`) is recommended; optional HTTP serving (`examples/12_http_fastapi_server.py`) uses `fastapi` and `uvicorn`.

API keys are resolved in strict precedence order: explicit `api_key=` argument > `QUANTFUNC_API_KEY` environment variable > `~/.config/quantfunc/config.json` (written atomically with POSIX `0o600` permissions).

---

## Native Engine Install & Update Lifecycle

The SDK aligns its native engine installation and update lifecycle with `ComfyUI-QuantFunc`:

- **User-writable cache**: engine binaries are stored in `~/.cache/quantfunc/engine` (or `$QF_ENGINE_DIR`), never inside `site-packages`.
- **Zero-config auto-install**: bare `import quantfunc` performs zero network I/O. On first native engine load (`load_lib(..., auto_install=True)`), missing engine binaries are downloaded and verified automatically.
- **Non-blocking background updates & offline fallback**: when binaries are already installed, `load_lib(..., check_updates=True)` checks remote release metadata asynchronously without blocking inference and falls back cleanly when offline.
- **Integrity & rollback**: every download validates HTTPS URLs, SHA-256 digests, ELF/PE host isolation, and toolchain compatibility, staging via atomic temporary files with rollback on failure and `.reinstalled` self-healing on recovery.
- **Manual checks & opt-out**:
  - Check or apply updates explicitly with `quantfunc update-engine --check`, `quantfunc update-engine`, or `quantfunc doctor --check-update`.
  - Disable automatic update checks with `QF_AUTO_UPDATE=0` or by placing a `.dev_lib_lock` marker inside the engine cache directory.

---

## Layered Architecture (`L0 -> L4`)

The SDK enforces a strict unidirectional 5-layer dependency DAG verified by AST tests:

```text
L4: quantfunc.pipelines / quantfunc.cli        Model loaders, two-stage presets, TE hooks, CLI
           |
           v
L3: quantfunc.accelerate / quantfunc.sampling  Instance-level pipe hooks, model-agnostic N-stage runner
           |
           v
L2: quantfunc.models                           Drop-in nn.Module transformers, AutoQuantFuncTransformer
           |
           v
L1: quantfunc.core                             SolConfig, EngineConfig, Sessions, LoRA, Presets, Registry
           |
           v
L0: quantfunc.native                           Frozen C-API bindings, secure installer/updater, RAII handle
```

| Layer | Package | Responsibility |
|---|---|---|
| **L0** | `quantfunc.native` | 25-symbol C-API, typed error hierarchy, HTTPS/SHA-256 installer & updater, RAII engine handle |
| **L1** | `quantfunc.core` | Model-agnostic `SolConfig`, `EngineConfig`, `RuntimeOverrides`, `AutoSessionTracker`, pure-stdlib LoRA converter & O(1) cache, preset metadata, `@register_model` |
| **L2** | `quantfunc.models` | `QuantFuncBaseTransformer` (meta/offload safe, per-request state reset) and Krea-2, Qwen-Image-2.1, LTX-2.5, MiniMax-H3 adapters |
| **L3** | `quantfunc.accelerate`, `quantfunc.sampling` | Instance-level scheduler hooks (`pipe.__class__` untouched), `request_scope` serving lock & override engine, `FlowMatchResMultistepScheduler` / `use_res_multistep_scheduler`, generic `MultiStageRunner` |
| **L4** | `quantfunc.pipelines`, `quantfunc.cli` | Model-specific pipeline loaders, two-stage factories, model-agnostic `ServingPipeline`, Qwen3-VL pre-norm helper, `quantfunc` CLI |

---

## Recipes

### Instant Hot-Swappable LoRA

```python
# Automatic Kohya / ai-toolkit / PEFT / BFL conversion with caching (LyCORIS/DoRA/OFT fail closed)
transformer.load_lora("/path/to/lightning.safetensors", scale=1.0)

# Compose multiple LoRAs without rebuilding the model
transformer.set_loras([
    ("/path/to/style.safetensors", 0.7),
    ("/path/to/detail.safetensors", 0.4),
])

# Clear active LoRAs instantaneously
transformer.unload_loras()
```

### Sol Sparse Attention, Block Cache (FBCache), Step Cache & Offload

```python
from quantfunc import SolConfig, apply_cache_on_pipe, apply_sol_on_pipe, enable_offload

apply_cache_on_pipe(pipe, block_cache=0.05, step_cache=0.12)
# Unified Engine 0.0.22 sparse profile ("off" | "quality" | "balanced" | "fast")
apply_sol_on_pipe(pipe, SolConfig.from_profile("balanced", min_sequence_length=4096))
# Shorthand string profile is also accepted: apply_sol_on_pipe(pipe, "balanced")
enable_offload(pipe, mode="low_vram")  # "model" or "low_vram" (unloads VRAM at end of loop)
```

### Generic Multi-Stage Sampling

```python
from quantfunc.sampling import (
    FlowMatchRenoise,
    InterpolateLatentUpscaler,
    MultiStageRunner,
    StageSpec,
)

runner = MultiStageRunner([
    StageSpec(name="base", width=1024, height=1024, num_inference_steps=8, output_type="latent"),
    StageSpec(
        name="refine",
        width=1536,
        height=1536,
        num_inference_steps=8,
        denoise=0.55,
        upscaler=InterpolateLatentUpscaler(scale_by=1.5, mode="bilinear", canvas_multiple=16),
        renoise=FlowMatchRenoise(),
        transformer_overrides={"quality_enhance": True},
        output_type="pil",
    ),
])
result = runner.run(pipe, prompt="a botanical greenhouse at golden hour")
```

### Default `res_multistep` Sampler (ComfyUI Parity)

All SDK pipeline loaders (`load_krea2_pipeline`, `load_qwenimage21_pipeline`, `load_ltx25_pipeline`, `load_minimax_h3_pipeline`) automatically upgrade `FlowMatchEulerDiscreteScheduler` to `FlowMatchResMultistepScheduler` (`scheduler="res_multistep"` by default), matching ComfyUI's deterministic `sample_res_multistep` (`eta=0.0`) while remaining a drop-in `FlowMatchEulerDiscreteScheduler` subclass:

```python
from quantfunc import load_krea2_pipeline, use_res_multistep_scheduler

# Default: automatic FlowMatchResMultistepScheduler (preserves shift / dynamic shifting)
pipe = load_krea2_pipeline("krea/krea-2", transformer_path="/path/to/krea2-quantfunc.safetensors")

# Opt out or pick Euler at load time (never hardcoded)
pipe_euler = load_krea2_pipeline("krea/krea-2", transformer_path="...", scheduler="euler")
pipe_orig = load_krea2_pipeline("krea/krea-2", transformer_path="...", scheduler="keep")

# Or upgrade any existing diffusers FlowMatch pipeline manually (idempotent)
use_res_multistep_scheduler(existing_pipe)
```

### Online HTTP Serving & Per-Request Parameter Switching

Keep a single warm pipeline resident in GPU memory and switch prompts, multimodal conditions (`image`, `video`, `audio`, `mask`, `ref_audio`, `av_conditions`, `ref_latents`, `image_slots`), acceleration dials (`sol`, `loras`, `quality_enhance`, `fbcache`/`block_cache`, `stepcache`/`step_cache`, `attention_backend`, `default_steps`, `sampler`), and single-stage vs multi-stage workflows per request with zero base-weight reloads:

```python
from quantfunc import ServingPipeline

server = ServingPipeline(
    pipe,
    lora_registry={"style": "/srv/loras/style.safetensors"},
    allowed_lora_roots=["/srv/loras"],
    sticky_loras=True,   # O(1) zero-overhead LoRA reuse across consecutive identical requests
    busy_timeout=30.0,   # raises EngineBusyError when overloaded instead of corrupting state
)

# Request 1: single-stage with LoRA alias, block cache, Sol, and quality_enhance
out1 = server.generate(
    "alpine sunrise over misty peaks",
    overrides={
        "loras": [{"name": "style", "scale": 0.8}],
        "fbcache": 0.05,
        "sol": "balanced",  # or {"profile": "balanced", "min_tokens": 4096}
        "quality_enhance": True,
        "attention_backend": "auto",  # Engine 0.0.22 auto-selects i4xi8 across SM75/SM86/SM89/SM120
    },
    width=1024,
    height=1024,
    num_inference_steps=8,
)

# Request 2: same LoRA stack hits O(1) cache (zero header reads / zero native rebind) + switches to two-stage
out2 = server.generate(
    "ocean waves at dusk",
    overrides={"loras": [{"name": "style", "scale": 0.8}]},
    stages=two_stage_specs,
)

# Request 3: omitting loras resets to default_loras; switch sampler per-request without reloading
out3 = server.generate("minimal desert dunes", sampler="euler", overrides={"sol": None})

# Async serving & non-blocking health/status inspection (never exposes host root directories)
out4 = await server.agenerate("starry observatory")
snapshot = server.status()
server.close()
```

For lower-level control around an existing `diffusers` call, use `with request_scope(pipe, overrides, ...):`.

**Deployment model**: run one worker process per GPU with a single warm `ServingPipeline` instance (concurrent threads and `asyncio` tasks are safely serialized by the built-in per-pipeline reentrant lock). Scale across multiple GPUs horizontally by launching one worker process per `CUDA_VISIBLE_DEVICES` device.

Run the pure-CPU HTTP serving self-test (works with or without optional `fastapi`/`uvicorn`):

```bash
python3 examples/12_http_fastapi_server.py --self-test
```

### CLI Reference

| Command | Purpose |
|---|---|
| `quantfunc doctor [--check-update] [--json]` | Inspect SDK, PyTorch, engine cache, auth status, and optional remote update status |
| `quantfunc install-engine [--force] [--device-idx N]` | Download and verify native engine binaries into the user cache |
| `quantfunc update-engine [--check] [--force] [--device N]` | Check for or apply native engine updates |
| `quantfunc convert-lora --in SRC --out DST [--model BASE]` | Convert Kohya/PEFT/BFL LoRA checkpoints to QuantFunc runtime format |
| `quantfunc estimate-vram WEIGHTS [--vram-budget-mb N]` | Estimate model and working-set VRAM requirements |
| `quantfunc auth set-key [--stdin]` / `quantfunc auth status` | Securely store or inspect API key configuration (never accepts raw key in argv) |

---

## Examples

All 12 runnable example scripts live under [`examples/`](examples/) and read credentials from `QUANTFUNC_API_KEY` or `~/.config/quantfunc/config.json`:

| Example | Workflow & Features |
|---|---|
| [`examples/krea2_t2i.py`](examples/krea2_t2i.py) | Krea-2 single-stage T2I drop-in with `attach_session_hooks`, offload, attention backend, and optional Sol |
| [`examples/krea2_t2i_two_stage.py`](examples/krea2_t2i_two_stage.py) | Krea-2 1.5x two-stage sampling via `make_krea2_two_stage_stages` + `MultiStageRunner` |
| [`examples/qwen_image21_t2i.py`](examples/qwen_image21_t2i.py) | Qwen-Image-2.1 6-step T2I with Lightning LoRA hot-load, `quality_enhance`, and `encode_qwen3_vl_pre_norm` |
| [`examples/qwen_image21_transparent.py`](examples/qwen_image21_transparent.py) | Qwen-Image-2.1 RGBA generation preserving the alpha channel to PNG |
| [`examples/qwen_image21_edit.py`](examples/qwen_image21_edit.py) | Qwen-Image-2.1 single- and multi-reference image editing with `image_slots` |
| [`examples/ltx25_t2v_two_stage.py`](examples/ltx25_t2v_two_stage.py) | LTX-2.5 AV two-stage generation with `LTX2NeuralLatentUpscaler`, cache, Sol, and frozen audio restore |
| [`examples/minimax_h3_fl2va.py`](examples/minimax_h3_fl2va.py) | MiniMax-H3 first/last keyframe audio-video generation (FL2VA) |
| [`examples/minimax_h3_fl2va_two_stage.py`](examples/minimax_h3_fl2va_two_stage.py) | MiniMax-H3 FL2VA two-stage sampling with `split_sigmas`, `video_only_upscaler`, and conditioning reuse |
| [`examples/minimax_h3_ref2va.py`](examples/minimax_h3_ref2va.py) | MiniMax-H3 multimodal reference audio-video generation (Ref2VA) |
| [`examples/minimax_h3_ref2va_two_stage.py`](examples/minimax_h3_ref2va_two_stage.py) | MiniMax-H3 Ref2VA two-stage high-resolution refinement |
| [`examples/custom_multi_stage.py`](examples/custom_multi_stage.py) | Custom 3-stage workflow (`draft -> mid -> high-res refine`) with a custom `LatentUpscaler` and per-stage overrides |
| [`examples/12_http_fastapi_server.py`](examples/12_http_fastapi_server.py) | Online HTTP / FastAPI server (with stdlib fallback & pure-CPU `--self-test`) demonstrating per-request dial/LoRA/stage switching and LFI/SSRF protection |

---

## Recent Updates

### Engine 0.0.22 · SDK 0.1.02

- **Unified sparse attention profiles & Engine `0.0.22` C-API parity:** synced `SPARSE_SUBKEY_ALLOWLIST` with all 36 Engine `0.0.22` `parseSparseObject` keys (`profile`, `last_layers_dense`, `last_steps_dense`, `cdf_temp`, `keep_min`, `keep_max`, etc.), added `SPARSE_PROFILES` (`"off" | "balanced" | "quality" | "fast"`), `SolConfig.from_profile(...)`, and profile-string shorthand across `apply_sol_on_pipe`, `set_sol`, and `RuntimeOverrides` / `ServingPipeline` (100% backward compatible with legacy `SolConfig`).
- **Smarter default attention (`auto` → `i4xi8`) & 4-SM end-to-end speedup:** `attention_backend="auto"` now selects `i4xi8` across all supported consumer NVIDIA GPUs (Turing SM75 through Blackwell SM120), backed by unified ABI v6 CompactSparse kernels, vectorized Norm/AdaLN/RoPE/Activation ops, and lossless exact-FP32 tiled FP16 reference attention (`~27×` faster LTX-2.5 text connectors). End-to-end measured speedups over Engine `0.0.21`: **SM120 `1.07×–1.18×`**, **SM89 `1.03×–1.11×`**, **SM86 `1.03×–1.05×`**, **SM75 `1.01×–1.09×`**.
- **Audio, visual & sparse accuracy hardening:** fixed SM75 MiniMax-H3 audio distortion (full BF16 path matching SM86/SM89/SM120), preserved exact INT8 `[0, Pg)` audio/text/reference prefix protection across SM89/SM86/SM75, fixed SM86 `IS_COMPACT` `o_i32` overflow rescale cadence, and unified SVDQ outlier guards (`kOutlierErrorTau = 4e-4`).

### Engine 0.0.19 · SDK 0.1.1

- **Automatic `atexit` native handle cleanup & cyclic-GC hardening:** tracks live `EngineHandle` instances in a weak registry (`WeakSet`) to drain native resources cleanly before CUDA teardown, and uses `threading.RLock` + `_destroying` guard to prevent cyclic-GC finalizer deadlocks.
- **Chunked Linux pinned-host allocations:** bounds large Linux `cudaHostRegister` calls to `<= 512 MiB` chunks with automatic cross-seam `memcpyAsync` splitting, eliminating multi-GiB pinned-host retention across repeated LTX-2.5 and MiniMax-H3 runs.

### Engine 0.0.18 · SDK 0.1.0

- **Initial layered `L0 -> L4` Python SDK release:** pure-Python `py3-none-any` wheel with 1–3 line `diffusers` drop-in adapters for Krea-2, Qwen-Image-2.1, LTX-2.5 AV, and MiniMax-H3 AV, ComfyUI-aligned `res_multistep` default, generic `MultiStageRunner`, online `ServingPipeline`, and automatic SHA-256-verified engine install with Windows locked-DLL rename-aside.

---

## Community

[Website](https://www.quantfunc.com/) · [Hugging Face](https://huggingface.co/QuantFunc) · [ModelScope](https://www.modelscope.cn/profile/QuantFunc) · [Discord](https://discord.gg/jCp9TpFWcn) · [ComfyUI Plugin](https://github.com/QuantFunc/ComfyUI-QuantFunc)

<div align="center" id="wechat">
  <img src="https://raw.githubusercontent.com/QuantFunc/ComfyUI-QuantFunc/main/assets/WeChat.jpg" width="220" alt="WeChat Group">
</div>

---

## License

Apache License 2.0 — see [LICENSE](LICENSE).
