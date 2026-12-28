# Third-Party Notices & Model License Disclosures

**QuantFunc Python SDK** source code in this repository is licensed under the **Apache License, Version 2.0** ([`LICENSE`](LICENSE)).  
The proprietary **QuantFunc PC Engine** native runtime binaries downloaded separately by the user are governed by [QuantFunc Terms](https://www.quantfunc.com/terms) and [Privacy Policy](https://www.quantfunc.com/privacy).

This repository distributes inference, adapter, and CUDA runtime wrapper code **only**. It does **not** include, host, or redistribute third-party generative model weights, super-resolution weights, or third-party face-analysis `.onnx` weights. Users must independently obtain model weights in accordance with each upstream provider's license terms.

---

## 1. QuantFunc Licensing Tiers & Offline Policy

1. **Permanently Free, 100% Offline, Zero-Subscription Single-GPU Baseline (`$0`):**
   - All single-GPU official non-INT4 checkpoint formats (**`INT8 ConvRot`**, **`A8W4 ConvRot`**, **`SM120 NVFP4`**, and **dense `BF16` / `FP16`** across supported architectures);
   - Legacy published free community 4-bit releases (**`LTX-2.5`**, **`Krea-2`**);
   - All 4-bit weights provided for the 4 strictly non-commercial upstream model families (**`Ideogram 4.6 dev`**, **`Bria FIBO 2.0` / `1.5`**, **`Qwen-Image-2.1`**, **`FLUX.2 [dev]`**, and **`FLUX.2 [klein] 9B`**, plus legacy `FLUX.1 [dev]` / `Kontext-dev` — **`$0`**, zero subscription, 100% offline with zero checks and zero hostname collection, subject strictly to upstream license terms);
   - Single-GPU **`QuantFuncFastVAE` / `QuantFuncVAE` / `QuantFuncAudioVAE` / `QuantFuncMiniMaxH3VideoVAE`**, **`QuantFuncFastCLIP`**, **`refs_speedup`**, **`Face Refine v2`** runtime, **`LatentResizer3D`**, and single-GPU super-resolution pipelines (`PS-SR`, `Open-H3-Regenerate`, `SeedVR2`, `RelayVSR`, `FlashVSR / FlashVSR+`).
2. **`QuantFunc Pro 4-bit`, Multi-GPU Parallel Inference (`ParallelConfig` / `world_size > 1`) & Plan A Weighted GPU Seats:**
   - Every new CUDA machine includes an automatic **7-day API-key-free GPU-hardware-bound free trial** covering **`QuantFunc Pro 4-bit`** and **Multi-GPU parallel inference** (`1.6–1.8×` consumer speedup).
   - Paid subscriptions use weighted GPU seats (`1 seat = up to 2 GPUs`, `slots_consumed = max(1, ceil(gpu_count / 2))`) across **Personal** (`$12/mo` · `$120/yr`, 1 seat, `<= 2` consumer GPUs incl. Tesla T4), **Studio** (`$69/mo` · `$690/yr`, 6 seats, `<= 4` GPUs incl. 4-SM workstation/pro cards & 30-day offline slot lock), **Team** (`$219/mo` · `$2,190/yr`, 20 seats, `<= 8` GPUs), and **Enterprise** (custom datacenter & large-cluster licensing), with self-service device unbinding at `https://www.quantfunc.com/account`, `QF_LICENSE_MODE=cloud_lease` for ephemeral cloud containers, and zero background inference telemetry. Self-hosted and internal or authorized commercial HTTP serving (`quantfunc serve`) is covered under Studio/Team/Enterprise plans; sharing single-account keys to resell third-party access or bypass seat limits is prohibited.

---

## 2. Upstream Generative, Text-Encoder & Super-Resolution Model Licenses

> **Commercial Eligibility & Free Non-Commercial 4-bit Notice:** QuantFunc **never** sells or paywalls strictly non-commercial upstream models inside paid commercial subscriptions. Both official weights and 4-bit builds of strictly non-commercial models remain **`$0` permanently free** on single GPU (100% offline, zero subscription) and strictly subject to each upstream provider's non-commercial or research license.

| Category | Model Family / Architecture | Upstream License & Key Terms | 4-bit / Engine Policy |
|---|---|---|---|
| **Strict Non-Commercial Upstream** | **Ideogram 4.6 dev** | `Ideogram 4.6 Non-Commercial License` (non-commercial use only; commercial use requires separate authorization from Ideogram AI, Inc.) | Official non-commercial weights `$0` / 100% offline; permanently excluded from paid commercial tiers |
| **Strict Non-Commercial Upstream** | **Bria FIBO 2.0 / 1.5** (`briaai/Fibo-2.0-dev`, `edit-turbo`) | Bria Non-Commercial / CC BY-NC 4.0 (commercial use requires Bria AI license) | **FREE (`$0`)**, zero subscription, 100% offline — subject to upstream non-commercial terms |
| **Strict Non-Commercial Upstream** | **Qwen-Image-2.1** | `Qwen Research License` (research / non-commercial unless separately licensed) | **FREE (`$0`)**, zero subscription, 100% offline — subject to Qwen Research License |
| **Strict Non-Commercial Upstream** | **FLUX.2 `[dev]`** & **FLUX.2 `[klein] 9B`** *(plus legacy `FLUX.1 [dev]` / `Kontext-dev`)* | Black Forest Labs FLUX Non-Commercial License | **FREE (`$0`)**, zero subscription, 100% offline — subject to upstream non-commercial terms |
| **Revenue-Threshold Community** | **FLUX.3 Image** (`5.6B Base` / `Distilled`) | `FLUX Kommunity License` (`< $5M` annual revenue threshold / upstream terms) | Commercial-eligible under upstream `< $5M` threshold terms; single-GPU official formats `$0` / offline |
| **Revenue-Threshold Community** | **Krea-2** (`Turbo` / `Base`) | Krea Community / Commercial Threshold (`< $1M`/yr revenue and `< 50` seats) | Community-standard / legacy free 4-bit **FREE (`$0`)**, 100% offline; subject to upstream `< $1M` / `< 50`-seat terms |
| **Revenue-Threshold Community** | **LTX-2.5** (`22B AV` + Connectors) | Lightricks LTX Community License (`< $10M`/yr revenue threshold) | Community-standard / legacy free 4-bit **FREE (`$0`)**, 100% offline; subject to upstream `< $10M` terms |
| **Revenue-Threshold Community** | **MiniMax-H3** / **MiniMax-H3-Image** | `MiniMax-H3 Community License` (`< $20M` threshold + applicable geographic & compliance terms) | `QuantFunc Pro 4-bit` subscription (subject to user's upstream compliance); single-GPU official formats `$0` / offline |
| **Permissive Apache-2.0** | **MOSS-Image** | `Apache License 2.0` | `QuantFunc Pro 4-bit` subscription; single-GPU official formats `$0` / offline |
| **Permissive Apache-2.0** | **FLUX.2 `[klein] 4B`**, **Qwen-Image** / **Qwen-Image-2512** / **Qwen-Image-Edit-2511**, **Wan 2.2** (A14B & TI2V-5B), **Z-Image** (Turbo / Base / Omni) | `Apache License 2.0` | Official formats `$0` / 100% offline |
| **Permissive Apache-2.0 / MIT** | **SCAIL-2** (`14B` video animation & replacement) | Upstream SCAIL-2 code under `Apache License 2.0` ([`zai-org/SCAIL-2`](https://github.com/zai-org/SCAIL-2)); pretrained weights under `MIT License` ([`zai-org/SCAIL-2`](https://huggingface.co/zai-org/SCAIL-2)); Wan 2.1 backbone under `Apache License 2.0` | Official formats `$0` / 100% offline on single GPU |
| **Super-Resolution & 4K Regeneration** | **NVIDIA Open-H3-Regenerate** (`2K` / `2K-IC` / `4K`), **PS-SR** (`HiDream-ai/PS-SR`), **SeedVR2**, **RelayVSR**, **FlashVSR / FlashVSR+**, **Kandinsky ImageSR 2.0** (`4B` / `Flash 2B`), **Kandinsky 6.0 Video SR 2.0** | Upstream Open-H3-Regenerate & MiniMax-H3 Community terms; `Apache License 2.0` for `PS-SR`, `SeedVR2`, `RelayVSR`, `FlashVSR` (`TCDecoder` under `MIT License`); `MIT License` / `Apache License 2.0` for `kandinskylab/kandinsky-image-sr`, `kandinskylab/kandinsky-video-sr`, `FLUX.1-schnell` VAE, and `KVAE-3D` | Open-source VSR & regeneration pipelines (`$0`, 100% offline) |
| **Text Encoders (`QuantFuncFastCLIP`)** | `Qwen3`, `Qwen3-VL`, `Qwen2.5-VL`, `Mistral-Small-3.1`, `Llama-3`, `Gemma-3`, `Gemma-4`, `UMT5-XXL` | Respective upstream model licenses (Apache-2.0 / Llama Community / Gemma Terms, etc.) | Local acceleration & offline conversion (`$0`, 100% offline) |

---

## 3. Face Refine v2 & InsightFace Non-Commercial Pretrained Weights Notice

`quantfunc.enhance` (Layer-3 Face Detect & Region Refinement) supports user-supplied local `.onnx` checkpoints compatible with InsightFace SCRFD face detection and ArcFace identity embedding:

- **Default Detector Filename (`DEFAULT_DETECTOR_FILENAME`):** `2.5g_bnkps.onnx` (`SCRFD-2.5G`)
- **Default Identity Encoder Filename (`FACE_ID_ONNX_FILENAME`):** `w600k_mbf.onnx` (`ArcFace` MobileFaceNet / WebFace600K)

**Important Upstream License Distinction (InsightFace / DeepInsight):**
- InsightFace upstream **source code** is licensed under the **MIT License**.
- The **pretrained ONNX model weights** (`2.5g_bnkps.onnx` / `det_2.5g.onnx` SCRFD-2.5G and `w600k_mbf.onnx` ArcFace, including weights from InsightFace `buffalo_m.zip` / model zoo) are strictly **Non-Commercial Research Only** under InsightFace terms.
- **QuantFunc Python SDK does not bundle, host, or automatically download any InsightFace `.onnx` weights.**
- For commercial deployments of `quantfunc.enhance` Face Refine v2, users must either obtain a separate commercial license from the upstream rights holders or provide independently licensed commercial detector/recognition models.

---

## 4. Open-Source Code & Component Attributions

- **PS-SR:** Compatible with [`HiDream-ai/PS-SR`](https://github.com/HiDream-ai/PS-SR) (**Apache-2.0**).
- **NVIDIA Open-H3-Regenerate:** Compatible with NVIDIA NVlabs / `Efficient-Large-Model/Open-H3-Regenerate-2K` & `Open-H3-Regenerate-2K-IC` (subject to upstream Open-H3-Regenerate & MiniMax-H3 Community License terms).
- **LatentResizer3D / MiniMax-H3 Latent Upscaler (`LBH-123-AI`):** `quantfunc/pipelines/h3_upscaler.py` draws architectural compatibility from [`LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler`](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler) (**MIT License**, Copyright (c) 2026 LBH-123-AI; upscaler weights **Apache-2.0**).
- **VSR Schemas (`SeedVR2`, `RelayVSR`, `FlashVSR`, `TCDecoder`):** Compatible schemas follow ByteDance Seed (`SeedVR2`, **Apache-2.0**), `Comfy-Org/RelayVSR` (**Apache-2.0**), and `OpenImagingLab/FlashVSR` (**Apache-2.0**, `TCDecoder` **MIT**).
- **SCAIL-2 (`QuantFuncScail2Transformer3DModel` / `QuantFuncScail2Pipeline`):** Compatible with upstream SCAIL-2 (`14B` pose-guided video animation & replacement: code under **Apache-2.0** at [`zai-org/SCAIL-2`](https://github.com/zai-org/SCAIL-2), pretrained weights under **MIT License** at [`huggingface.co/zai-org/SCAIL-2`](https://huggingface.co/zai-org/SCAIL-2)).
- **Kandinsky ImageSR 2.0 & Video SR 2.0 (`QuantFuncKandinskyImageSRPipeline` / `QuantFuncKandinskyVideoSRPipeline`):** Compatible with upstream [`kandinskylab/kandinsky-image-sr`](https://github.com/kandinskylab/kandinsky-image-sr) (**MIT License**), [`kandinskylab/kandinsky-video-sr`](https://github.com/kandinskylab/kandinsky-video-sr) (**MIT / Apache-2.0**), `FLUX.1-schnell` VAE (**Apache-2.0**), and `KVAE-3D` (**Apache-2.0**).
- **Non-Affiliation:** QuantFunc and this SDK are independent projects and are **not** affiliated with, endorsed by, or sponsored by NVIDIA, Ideogram AI, Inc., Black Forest Labs, Alibaba Qwen, MiniMax, Lightricks, Krea, Bria AI, HiDream-ai, OpenImagingLab, ByteDance Seed, Zhipu AI / Tsinghua KEG (SCAIL-2), Kandinsky Lab, DeepInsight / InsightFace, LBH-123-AI, or any other upstream model provider. All trademarks and model names belong to their respective owners.
