# ConvRot INT8 Checkpoint Inspector & Converter · 权重体检与转换指南

Bilingual guide for converting floating-point, FP8, and community or bare INT8 `.safetensors` checkpoints into QuantFunc Canonical **ConvRot-256 symmetric per-row INT8** format (`quantfunc.core.checkpoint_convert`, `quantfunc convert-checkpoint`, and alias `quantfunc convert-int8`).

> **Dependencies · 依赖要求**
> - `--inspect` (1 ms header diagnosis · 头部体检): **Python 3.10+ stdlib only** — **zero `torch`**, zero third-party packages, zero writes.
> - Conversion & `--verify` (转换与数值验算): **`torch` only** (no `safetensors`, `numpy`, or `diffusers` dependency).
>
> **Canonical Output Contract · 规范输出契约**
> - Quantized linear slots use symmetric per-row INT8 (`I8` `.weight`), ConvRot-256 orthogonal rotation (`groupsize=256`), strictly positive `F32 [N, 1]` `.weight_scale`, and canonical 72-byte UTF-8 `.comfy_quant` (`{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}`).
> - Residual `_quantization_metadata`, `quantization_config`, `.input_scale`, `.scaled_fp8`, and FP8 tensors are stripped or dequantized back to `--dense-dtype`; must-stay-dense layers are preserved; outputs are written via streaming chunks and atomic publish.

---

## English Guide

### 1. Entry Points

All three invocations share identical CLI options, JSON schemas, and exit codes (`0/2/3/4/5/130`):

```bash
# Primary QuantFunc CLI subcommand (with zero-torch overhead for --help / --inspect)
quantfunc convert-checkpoint --in model.safetensors --inspect [--json]
quantfunc convert-checkpoint --in model.safetensors --out model_int8_convrot.safetensors --verify

# Alias
quantfunc convert-int8 --in model.safetensors --out model_int8_convrot.safetensors --verify

# Direct module execution (reads bundled quantfunc/presets/checkpoint_convert.json; zero third-party deps for --inspect)
python3 -m quantfunc.core.checkpoint_convert --in model.safetensors --inspect --json
```

### 2. Supported 18 Model Targets

With `--family auto` (default), the safetensors header auto-detects the architecture across all 18 supported targets (13 DiT families, 1 standalone connector target, 1 video VAE target, and 3 convolutional VAE targets) and keeps sensitive/must-stay-dense modules (`txtfusion.*`, `adaln_*`, `final_layer.*`, `to_gate_logits`, `condition_proj`, `token_refiner.*`, embeddings, 1D norms/biases) unquantized:

| `--family` value | Target | Default Behavior |
|---|---|---|
| `krea2` | Krea-2 DiT (BFL/Comfy & Diffusers keys) | Quantizes `blocks.*.attn.{wq,wk,wv,gate,wo}` & `mlp.{gate,up,down}` (or Diffusers equivalents); keeps/dequantizes `txtfusion.*`, `mlp.*_proj`, norms |
| `ltx2` | LTX-2.5 DiT (with embedded connectors) | Quantizes `transformer_blocks.*` & native connector slots; skips non-native `*_embeddings_connector.transformer_blocks.*` |
| `ltx2-connectors` | LTX-2.5 Standalone Connectors | Supports `video_connector.*` / `audio_connector.*` aliases (strips outer wrapper) and `*_embeddings_connector.transformer_1d_blocks.*` |
| `minimax-h3` | MiniMax-H3 Audio-Video DiT | Normalizes legacy `transformer_blocks.*` to `blocks.*`; keeps `token_refiner.*` dense unless `--quantize-refiner` is set |
| `minimax-h3-image` | MiniMax-H3-Image DiT | Same as `minimax-h3`; keeps `token_refiner.*` dense unless `--quantize-refiner` is set |
| `qwenimage21` | Qwen-Image-2.1 DiT | Quantizes `transformer_blocks.*.{attn.{to_q,to_k,to_v,to_out.0},img_mlp.{gate_up,out}}` |
| `moss-image` | MOSS-Image DiT | Supports both fused (`qkv`) and unfused (`q`, `k`, `v`) projections |
| `h3-video-vae` | MiniMax-H3 Video VAE (lightweight / standard / refiner-prefixed) | Strips outer wrapper for lightweight/standard; preserves valid refiner prefix (`""` / `model.diffusion_model.` / `diffusion_model.`) |
| `flux2` | FLUX.2 DiT (`Klein 4B` / `Klein 9B` / `Dev`) | Quantizes `double_blocks.*` & `single_blocks.*` linear slots; keeps modulation/time/guidance/final layers dense |
| `flux3` | FLUX.3 Image DiT (`5.6B Base` / `Distilled`) | Quantizes transformer attention & feed-forward linear slots; keeps input/output embeddings and norms dense |
| `qwen-image` | Qwen-Image / Qwen-Image-Edit 2511 (60L) DiT | Quantizes `transformer_blocks.*` attention & MLP slots; keeps modulation/embeddings/norms dense |
| `wan` | Wan 2.2 DiT (`A14B` Dual-Expert & `TI2V-5B`) | Quantizes `blocks.*` self/cross attention & FFN linear slots; keeps embeddings/head/norms dense |
| `ideogram46` | Ideogram 4.6 dev DiT | Quantizes transformer block linear slots; keeps ref/image indicators, embeddings, and norms dense |
| `zimage` | Z-Image DiT (`Turbo` / `Base` / `Omni`) | Quantizes transformer attention & feed-forward slots; keeps pad tokens, embeddings, and norms dense |
| `fibo2` | FIBO 2.0 DiT (`dev` / `edit-turbo`) | Quantizes transformer block linear slots; keeps modulation, embeddings, and norms dense |
| `flux2-vae` | FLUX.2 32ch Image VAE | Quantizes aligned convolutional/attention slots in encoder & decoder; preserves sensitive norms and I/O layers |
| `flux1-vae` | FLUX.1 16ch Image VAE | Quantizes aligned convolutional/attention slots in encoder & decoder; preserves sensitive norms and I/O layers |
| `wan-vae` | Wan 2.1 / 2.2 Video VAE | Quantizes aligned 3D causal VAE linear/conv slots; preserves sensitive norms and I/O layers |

> **Fail-Closed Refusals (exit code `3`, zero output written):** packed INT4 / mixed-INT4 / encrypted or proprietary quantized checkpoints, NVFP4, `A8W4`, GPTQ/AWQ, bitsandbytes, GGUF, PyTorch `.pt`/`.pth` ZIP/pickle archives, sharded `.index.json` / `-00001-of-0000N.safetensors`, LoRA/LyCORIS adapters, Audio VAE, unsupported convolutional VAEs, and unsupported legacy architectures (SDXL/SD3/FLUX.1 DiT/Wan 2.1 DiT).

### 3. Common Workflows

#### Step A: 1 ms Inspection (`--inspect`)
```bash
quantfunc convert-checkpoint --in model.safetensors --inspect
quantfunc convert-checkpoint --in model.safetensors --inspect --json
```
Key report fields (`status` / `mode`):
- `already_canonical` / `canonical_noop`: already QuantFunc Canonical ConvRot-256 INT8.
- `ready` + `mode_a_quantize`: BF16/FP16/FP32 floating-point or FP8 (`E4M3`/`E5M2` across all 5 scale layouts, per-layer `.comfy_quant` FP8, or unscaled FP8).
- `ready` + `mode_b_lossless`: community ConvRot `gs=256` INT8 dialect with non-standard metadata, scale suffix, scale shape/dtype, or key wrapper — **bit-exact lossless repack (no re-quantization)**.
- `ready` + `mode_b_requantize`: unrotated `int8_tensorwise (convrot=false)` or another power-of-4 `convrot_groupsize` (`4`, `16`, `64`, `1024`, `4096`) — automatically unrotated and re-quantized to ConvRot `gs=256`.
- `blocked` (`rc=3`): unsupported container/format or bare INT8 missing rotation metadata.

#### Step B: Floating-Point (BF16/FP16/FP32) or FP8 -> Canonical INT8 ConvRot
```bash
# GPU-accelerated conversion + numerical verification
quantfunc convert-checkpoint \
  --in qwen_image_2.1_bf16.safetensors \
  --out qwen_image_2.1_int8_convrot.safetensors \
  --device cuda \
  --verify

# CPU-only streaming conversion (controllable peak memory via --chunk-rows)
quantfunc convert-checkpoint \
  --in minimax_h3_video_vae_fp16.safetensors \
  --out minimax_h3_video_vae_int8_convrot.safetensors \
  --device cpu \
  --chunk-rows 2048 \
  --verify
```

#### Step C: Community INT8 Dialect -> Canonical INT8 ConvRot
No extra flags required — lossless vs. re-quantize is auto-detected from metadata:
```bash
quantfunc convert-int8 \
  --in community_int8_model.safetensors \
  --out canonical_int8_convrot.safetensors \
  --device cuda \
  --verify
```

#### Step D: Bare INT8 Without Metadata (`--assume-unrotated` / `--assume-rotated-gs256`)
Weights without `.comfy_quant` or `_quantization_metadata` refuse by default (`rc=3`) to avoid silent double-rotation or unrotated runtime corruption. Declare the true provenance explicitly (mutually exclusive):
```bash
# Unrotated per-channel INT8 -> apply ConvRot-256 rotation and re-quantize
quantfunc convert-checkpoint \
  --in bare_int8.safetensors \
  --out canonical_int8_convrot.safetensors \
  --assume-unrotated \
  --device cuda \
  --verify

# Already ConvRot gs=256 rotated, metadata stripped -> lossless header repair
quantfunc convert-checkpoint \
  --in bare_convrot256.safetensors \
  --out canonical_int8_convrot.safetensors \
  --assume-rotated-gs256 \
  --verify
```

### 4. Full CLI Reference (18 Options)

| Flag | Default | Description |
|---|---|---|
| `--in PATH` | required | Input `.safetensors` file path |
| `--out PATH` | required unless `--inspect` | Output `.safetensors` path (atomic publish; refuses overwrite by default) |
| `--inspect` | off | Header-only inspection (`torch`-free, zero file writes) |
| `--family` | `auto` | Explicit target override (`auto` or one of the 18 targets above) |
| `--wrapper` | `auto` | Outer tensor prefix policy: `auto` / `strip` / `keep` / `model.diffusion_model.` / `transformer.` |
| `--device` | `auto` | Execution device: `auto` (`cuda` if available else `cpu`) / `cuda` / `cpu` |
| `--dense-dtype` | `bf16` | Target dtype when dequantizing FP8/INT8 dense or 1D weights: `bf16` / `fp16` / `fp32` |
| `--scale-semantics` | `auto` | Scale interpretation: `auto` (multiplicative dequant; warns if `.scale_inv`/`.weight_scale_inv` median > 10) / `mul` / `inv` |
| `--assume-unrotated` | off | Treat bare INT8 (missing ConvRot metadata) as unrotated and apply ConvRot-256 |
| `--assume-rotated-gs256` | off | Treat bare INT8 as already ConvRot `gs=256` rotated and repair headers losslessly |
| `--quantize-refiner` | off | `minimax-h3` / `minimax-h3-image` only: also quantize `token_refiner.blocks.*` |
| `--strict-slots` | off | Fail instead of leaving unaligned (`K % 256 != 0`) whitelist slots dense |
| `--overwrite` | off | Allow replacing an existing `--out` path |
| `--verify` | off | Sample quantized slots before atomic publish and check FP32-activation and W8A8 numerical parity |
| `--verify-samples N` | `8` | Number of quantized slots sampled by `--verify` |
| `--verify-seed S` | `0` | Deterministic RNG seed for `--verify` |
| `--chunk-rows R` | `4096` | Streaming row chunk size (bit-identical results across chunk sizes) |
| `--json` | off | Emit structured JSON report to stdout |

### 5. Exit Codes

| Exit Code | Meaning |
|---|---|
| `0` | Success (`--inspect` is convertible / canonical, or conversion + self-check / `--verify` passed) |
| `2` | Invalid CLI arguments (e.g., missing `--out`, mutually exclusive flags, invalid `--wrapper`) |
| `3` | Unsupported format/architecture/container, or bare INT8 missing `--assume-*` (fail-closed, zero output) |
| `4` | Data integrity or security check failed (corrupt header, NaN/Inf, invalid scale/shape/dtype, failed header self-check or `--verify`) |
| `5` | I/O or runtime environment error (destination exists without `--overwrite`, insufficient disk space, missing `torch` for convert, CUDA unavailable) |
| `130` | Interrupted by `SIGINT`/`SIGTERM` (temporary files cleaned up automatically) |

---

## 中文指南

### 1. 命令入口与依赖要求

以下三种入口共享完全一致的参数、JSON 输出结构与退出码（`0/2/3/4/5/130`）：

```bash
# QuantFunc CLI 子命令（--help 与 --inspect 零 torch 开销）
quantfunc convert-checkpoint --in model.safetensors --inspect [--json]
quantfunc convert-checkpoint --in model.safetensors --out model_int8_convrot.safetensors --verify

# 简短别名
quantfunc convert-int8 --in model.safetensors --out model_int8_convrot.safetensors --verify

# 直接以模块入口执行（读取随包分发的 quantfunc/presets/checkpoint_convert.json；--inspect 零第三方依赖）
python3 -m quantfunc.core.checkpoint_convert --in model.safetensors --inspect --json
```

- **`--inspect`（约 1 ms 头部体检）**：仅需 Python 3.10+ 标准库，**零 `torch` / 零第三方依赖 / 零磁盘写入**。
- **转换与 `--verify`**：仅需 `torch`（无需 `safetensors`、`numpy` 或 `diffusers`）。
- **输出规范**：QuantFunc 单一标准 `INT8 ConvRot`（256 组对称正交旋转基，`groupsize=256`，每量化槽位输出 `I8` `.weight` + 严格正 `F32 [N, 1]` `.weight_scale` + 72 字节标准 UTF-8 `.comfy_quant`；清除 `_quantization_metadata` / `quantization_config` 及 FP8 残留，必保稠密层反量化为 `--dense-dtype` 并流式分块原子发布）。

### 2. 支持的 18 个模型目标

`--family auto`（默认）会根据 safetensors 头部自动识别以下 18 个支持目标（13 个 DiT 模型家族 + 1 个独立连接器 + 1 个视频 VAE + 3 个卷积 VAE），并自动保护必须保持稠密的层（如 `txtfusion.*`、`adaln_*`、`final_layer.*`、`to_gate_logits`、`condition_proj`、`token_refiner.*`、embedding 及 1D norm/bias）：

| `--family` 值 | 模型目标 | 默认处理要点 |
|---|---|---|
| `krea2` | Krea-2 DiT（BFL/Comfy & Diffusers 命名） | 仅量化 `blocks.*.attn.{wq,wk,wv,gate,wo}` & `mlp.{gate,up,down}`（或 Diffusers 对等槽位）；反量化/保留 `txtfusion.*`、`mlp.*_proj` 等稠密层 |
| `ltx2` | LTX-2.5 DiT（含内嵌 Connectors） | 仅量化 `transformer_blocks.*` 与合法原生路径连接器；自动跳过非原生 `*_embeddings_connector.transformer_blocks.*` |
| `ltx2-connectors` | LTX-2.5 独立 Connectors | 支持短别名 `video_connector.*` / `audio_connector.*`（自动剥离外层前缀）与完整 `*_embeddings_connector.transformer_1d_blocks.*` |
| `minimax-h3` | MiniMax-H3 音视频 DiT | 自动将旧 `transformer_blocks.*` 规范为 `blocks.*`；默认保留 `token_refiner.*` 为稠密（可用 `--quantize-refiner` 开启量化） |
| `minimax-h3-image` | MiniMax-H3-Image DiT | 同 `minimax-h3`，默认保留 `token_refiner.*` 为稠密 |
| `qwenimage21` | Qwen-Image-2.1 DiT | 量化 `transformer_blocks.*.{attn.{to_q,to_k,to_v,to_out.0},img_mlp.{gate_up,out}}` |
| `moss-image` | MOSS-Image DiT | 兼容融合投影（`qkv`）与分离投影（`q` / `k` / `v`） |
| `h3-video-vae` | MiniMax-H3 Video VAE（轻量 / 标准 / Refiner 前缀） | 轻量/标准自动剥离外层包装；Refiner 前缀保留合法前缀（`""` / `model.diffusion_model.` / `diffusion_model.`） |
| `flux2` | FLUX.2 DiT（`Klein 4B` / `Klein 9B` / `Dev`） | 量化 `double_blocks.*` 与 `single_blocks.*` 线性层；保留调制/时间/引导/输出层为稠密 |
| `flux3` | FLUX.3 Image DiT（`5.6B Base` / `Distilled`） | 量化注意力与前馈线性层；保留输入/输出嵌入与归一化层为稠密 |
| `qwen-image` | Qwen-Image / Qwen-Image-Edit 2511（60L）DiT | 量化 `transformer_blocks.*` 注意力与 MLP 槽位；保留调制/嵌入/归一化层为稠密 |
| `wan` | Wan 2.2 DiT（`A14B` 双专家与 `TI2V-5B`） | 量化 `blocks.*` 自注意力/交叉注意力与 FFN 线性层；保留嵌入/头/归一化层为稠密 |
| `ideogram46` | Ideogram 4.6 dev DiT | 量化主干线性层；保留参考图指示层、嵌入与归一化层为稠密 |
| `zimage` | Z-Image DiT（`Turbo` / `Base` / `Omni`） | 量化注意力与前馈槽位；保留填充 token、嵌入与归一化层为稠密 |
| `fibo2` | FIBO 2.0 DiT（`dev` / `edit-turbo`） | 量化主干线性层；保留调制、嵌入与归一化层为稠密 |
| `flux2-vae` | FLUX.2 32 通道图像 VAE | 量化编解码器中对齐的卷积/注意力槽位；保留敏感归一化与首尾输入输出层 |
| `flux1-vae` | FLUX.1 16 通道图像 VAE | 量化编解码器中对齐的卷积/注意力槽位；保留敏感归一化与首尾输入输出层 |
| `wan-vae` | Wan 2.1 / 2.2 视频 VAE | 量化 3D 因果 VAE 中对齐的线性/卷积槽位；保留敏感归一化与首尾输入输出层 |

> **不支持且自动拒载（退出码 `3`，绝不产出坏文件）**：打包 INT4 / 混合 INT4 / 加密或专有量化模型、NVFP4、`A8W4`、GPTQ/AWQ、bitsandbytes、GGUF、PyTorch `.pt`/`.pth` pickle/ZIP、分片 `.index.json` / `-00001-of-0000N.safetensors`、LoRA/LyCORIS、Audio VAE、未列入的卷积 VAE 及旧架构（SDXL/SD3/FLUX.1 DiT/Wan 2.1 DiT）。

### 3. 常见使用场景

1. **先做 1 ms 体检（零 `torch`、不写文件）**
   ```bash
   quantfunc convert-checkpoint --in model.safetensors --inspect --json
   ```
   关注 `status` 与 `mode`：
   - `already_canonical` / `canonical_noop`：已是 QuantFunc 标准 `INT8 ConvRot`，无需转换。
   - `ready` + `mode_a_quantize`：BF16/FP16/FP32 浮点或 FP8（含 5 种 scale 布局、逐层 `.comfy_quant` FP8、无 scale 原始 FP8）。
   - `ready` + `mode_b_lossless`：社区非标 `INT8 ConvRot(gs=256)` 方言（如仅 `_quantization_metadata`、`.scale_weight`、`[N]`/`BF16` scale、外层前缀不规范等）→ **零重定量化无损重打包**。
   - `ready` + `mode_b_requantize`：未旋转 `int8_tensorwise (convrot=false)` 或其他 4 的幂 `convrot_groupsize`（`4/16/64/1024/4096`）→ 自动反旋转并重旋转定量化至 `gs=256`。
   - `blocked`（退出码 `3`）：不兼容格式或缺失旋转元数据的裸 INT8。

2. **BF16/FP16/FP32 浮点或 FP8 转 Canonical INT8 ConvRot**
   ```bash
   quantfunc convert-checkpoint \
     --in model_bf16_or_fp8.safetensors \
     --out model_int8_convrot.safetensors \
     --device cuda \
     --verify
   ```

3. **社区非标 INT8 自动规范化**
   ```bash
   quantfunc convert-int8 \
     --in community_int8.safetensors \
     --out canonical_int8_convrot.safetensors \
     --device cuda \
     --verify
   ```

4. **无元数据的裸 INT8（Fail-Closed，必须二选一显式声明）**
   ```bash
   # 未旋转 INT8 -> 执行 ConvRot-256 旋转并重定量化
   quantfunc convert-checkpoint --in bare.safetensors --out out.safetensors --assume-unrotated --verify

   # 已按 ConvRot gs=256 旋转仅丢失元数据 -> 零重定量化无损补齐头信息
   quantfunc convert-checkpoint --in bare_rot256.safetensors --out out.safetensors --assume-rotated-gs256 --verify
   ```

### 4. 退出码约定

| 退出码 | 含义 |
|---|---|
| `0` | 成功（`--inspect` 可转换/已标准，或转换并通过头自检与 `--verify`） |
| `2` | CLI 参数错误（缺少 `--out`、互斥参数冲突、非法 `--wrapper` 等） |
| `3` | 不支持的格式/架构/容器，或裸 INT8 未指定 `--assume-*`（fail-closed，零输出） |
| `4` | 数据完整性/安全校验失败（损坏 header、非法 dtype/shape/scale、NaN/Inf、NUL 注入、头自检或 `--verify` 未通过） |
| `5` | IO / 运行环境错误（目标已存在且未加 `--overwrite`、磁盘空间不足、缺少 `torch`、CUDA 不可用） |
| `130` | 收到 `SIGINT`/`SIGTERM` 中断（临时文件自动清理，不留半成品） |
