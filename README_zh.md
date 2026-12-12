<div align="center" style="margin-top: 32px;">
  <img src="https://raw.githubusercontent.com/QuantFunc/ComfyUI-QuantFunc/main/assets/logo.webp" width="300" alt="QuantFunc Logo">
</div>

<p align="center">
  <strong>最快 1–3 行无缝接入的 PyTorch &amp; Diffusers CUDA 加速 SDK —— 最高 2.86× 加速、4.5× 显存压缩，6 GB 以上显存即可运行</strong>
</p>

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <strong>简体中文</strong>
</p>

<p align="center">
  🌐 <a href="https://www.quantfunc.com/">官网</a> &nbsp;|&nbsp;
  📖 <a href="https://www.quantfunc.com/docs/python-sdk">文档</a> &nbsp;|&nbsp;
  🔬 <a href="https://www.quantfunc.com/methodology">评测方法</a> &nbsp;|&nbsp;
  🧩 <a href="https://www.quantfunc.com/docs/comfyui">ComfyUI 插件</a> &nbsp;|&nbsp;
  🤗 <a href="https://huggingface.co/QuantFunc">Hugging Face</a> &nbsp;|&nbsp;
  🤖 <a href="https://www.modelscope.cn/profile/QuantFunc">ModelScope</a> &nbsp;|&nbsp;
  💬 <a href="#wechat">微信群</a> &nbsp;|&nbsp;
  🎮 <a href="https://discord.gg/jCp9TpFWcn">Discord</a>
</p>

<p align="center">
  <a href="#核心亮点">核心亮点</a> &nbsp;·&nbsp;
  <a href="#性能基准对比-diffusers--comfyui">性能基准</a> &nbsp;·&nbsp;
  <a href="#画质与音视频实测">画质实测</a> &nbsp;·&nbsp;
  <a href="#快速上手">快速上手</a> &nbsp;·&nbsp;
  <a href="#安装指南">安装指南</a> &nbsp;·&nbsp;
  <a href="#进阶用法与线上服务">进阶用法</a> &nbsp;·&nbsp;
  <a href="#网络离线策略与用户条款">离线与条款</a> &nbsp;·&nbsp;
  <a href="CHANGELOG.md">更新日志</a>
</p>

---

# QuantFunc Python SDK

## 核心亮点

面向 `torch` 与 `diffusers` 的原生 C++/CUDA 加速运行时（`L0 -> L4` 分层架构，纯 Python Wheel `py3-none-any`），由 **QuantFunc PC Engine `0.0.27`** 驱动，覆盖 **SM75 / SM86 / SM89 / SM120**（Linux & Windows，CUDA 12/13），**1–3 行代码接入 13 大模型家族与通用高速 VAE**。

- **全格式极速推理：** `AutoQuantFuncTransformer` 1–3 行零转换加载 `QuantFunc INT4` 与官方 `INT8 ConvRot` / `A8W4` / `NVFP4` 权重 —— 较 Diffusers 快 **`1.50×–2.86×`**、较 Stock ComfyUI 快 **`1.09×–4.26×`**（SM75 T4 最高达 **`11.30×`**）；RTX 50 系（SM120）上 `QuantFunc INT4` 持平甚至反超原生 `NVFP4`（`1,008` vs `1,003 TFLOPS`，MiniMax-H3 `3.13 s` vs `4.06 s`），横扫 **17/17 GEMM** 与 **48/48 注意力**（较 ComfyUI `INT8` 快至 **`1.75×`**、较 SDPA **`5.33×`**，Blackwell 达 **`1,065 TFLOPS`**）。
- **低显存稳跑零 OOM：** 显存压降 **`4.5×`**（33B 驻留 **`14.6 GiB`**），`enable_offload(pipe, mode="low_vram")` 在 **`5.5 GiB`** 可用显存下零 OOM，RTX 5060 Ti 8 GB **`11/11`** 端到端通过。
- **通用高速 VAE（`QuantFuncVAE` / `load_vae`）：** 一行接入 2D/3D Conv-ResNet 与 MiniMax-H3 视频/图像 VAE，完整兼容 Diffusers `.decode`/`.encode`/分块 API；轻量视频 VAE 解码提速 **`1.31×–6.24×`**（`52.47–54.83 dB` PSNR），标准视频 VAE 峰值显存降 **`1.95×–2.15×`**（`52.72–55.75 dB`），图像 VAE 降 **`14.4%–19.0%`**，卸载后显存彻底释放。
- **更佳音画与区域精修：** 默认 `auto` 模式下 LTX-2.5 人声误差降低 **`65.6%`**（SM89）/ **`30.1%`**（SM120）/ **`28.7%`**（SM75）且步速持平；内置 10 款参考条件模型的 `refs_speedup` 一键提速与模型无关 `FaceRefineConfig` 区域精修。
- **线上服务与显式更新：** 无侵入 `attach_session_hooks`（双 Transformer 自动让权）、`1.8 ms` LoRA 热切换、`0.27 s` 中途取消（`768p`）、`MultiStageRunner` + `export_av_mp4` 及线程安全 `ServingPipeline` / `quantfunc serve`（`~0.19 s` 冷启动、`0.54–1.49 s` NVMe 加载）；彻底移除后台静默拉取，通过 `quantfunc update` 显式升级，官方格式 **100% 离线免 API Key**。

---

## 支持模型系列（13 大系列）

| # | 模型系列 | `QuantFunc INT4` | 范围与说明 | 任务类型 | 高速 VAE |
|---|---|:---:|---|---|---|
| 1 | **MiniMax-H3** | **✅ 已发布** | 音视频 DiT（`QuantFuncMiniMaxH3Transformer3DModel`） | FL2VA / Ref2VA 音视频 | `QuantFuncMiniMaxH3VideoVAE` |
| 2 | **LTX-2.5** | **✅ 已发布** | 22B 音视频 DiT + 96 层 Connectors（`QuantFuncLTX25Transformer3DModel`） | T2VA / I2VA 音视频 | 原生 Diffusers VAE |
| 3 | **Qwen-Image-2.1** | **✅ 已发布** | T2I / 编辑 / 透明通道 RGBA（`QuantFuncQwenImage21Transformer2DModel`） | 文生图 / 编辑 / 透明图 | `QuantFuncVAE` (`load_vae`) |
| 4 | **Krea-2 Turbo** | **✅ 已发布** | 单阶段与 8+3 两阶段（`QuantFuncKrea2Transformer2DModel`） | 文生图 | `QuantFuncVAE` (`load_vae`) |
| 5 | **MiniMax-H3-Image** | *敬请期待* | PDD 图像 DiT（`QuantFuncMiniMaxH3ImageTransformer2DModel`） | 文生图 / 图像编辑 | `QuantFuncMiniMaxH3VideoVAE` |
| 6 | **MOSS-Image** | *敬请期待* | 动态 1×–4× 通道 DiT（`QuantFuncMOSSImageTransformer2DModel`） | 文生图 / 多格式编辑 | `QuantFuncVAE` (`load_vae`) |
| 7 | **Qwen-Image / Qwen-Image-Edit 2511 (60L)** | *敬请期待* | **`0.0.27` 新增** — T2I / 2512 / Layered RGBA / Edit 2509 & 2511 | 文生图 / 编辑 / 分层 | `QuantFuncVAE` (`load_vae`) |
| 8 | **Wan 2.2** | *敬请期待* | **`0.0.27` 新增** — A14B T2V/I2V（双专家）& TI2V 5B（**仅支持 Wan 2.2，不支持 Wan 2.1**） | T2V / I2V / TI2V 视频 | `QuantFuncVAE` (Wan 2.1 & 2.2) |
| 9 | **FLUX.2** | *敬请期待* | **`0.0.27` 新增** — Klein 4B / 9B 与 Dev 32B（`QuantFuncFlux2Transformer2DModel`） | 文生图 / 多参考图编辑 | `QuantFuncVAE` (`load_vae`) |
| 10 | **FLUX.3 Image** | *敬请期待* | **`0.0.27` 新增** — 5.6B Base / Distilled（`QuantFuncFlux3Transformer2DModel`） | 文生图 / 参考编辑 | `QuantFuncVAE` (`load_vae`) |
| 11 | **Ideogram 4.6 dev** | *仅支持自备官方权重（非商协议）* | **`0.0.27` 新增** — **仅支持 4.6 dev（旧版 4.0 确定性拒载）** | 文生图 / 多参考图编辑 | `QuantFuncVAE` (`load_vae`) |
| 12 | **Z-Image** | *敬请期待* | **`0.0.27` 新增** — Turbo / Base / Omni（`QuantFuncZImageTransformer2DModel`） | 文生图 / Omni 参考编辑 | `QuantFuncVAE` (`load_vae`) |
| 13 | **FIBO 2.0** | *敬请期待* | **`0.0.27` 新增** — `briaai/Fibo-2.0-dev` 与 `edit-turbo`（`QuantFuncFibo2Transformer`） | 结构化文生图 / 编辑 | `QuantFuncVAE` (`load_vae`) |

> **高速 VAE 与参考加速：** **`QuantFuncVAE` / `load_vae`** 统一加速 2D/3D Conv-ResNet VAE 并自动委托 MiniMax-H3 VAE 至 `QuantFuncMiniMaxH3VideoVAE`；全部 **10 款**参考条件模型（`MiniMax-H3`、`MiniMax-H3-Image`、`Qwen-Image-2.1`、`MOSS-Image`、`Qwen-Image`、`FLUX.2`、`FLUX.3`、`Ideogram 4.6 dev`、`Z-Image Omni`、`FIBO 2.0`）均支持 `refs_speedup` 一键提速。下方为全量 **13 大模型家族 × 4 代 SM** 端到端真机实测数据。

---

## 性能基准（对比 Diffusers & ComfyUI）

### 1. 全 13 大模型家族 × 四代 SM 端到端对比 Stock ComfyUI（DiT + Fast VAE）

> **核心结论 —— 覆盖 SM75 / SM86 / SM89 / SM120 全四代显卡，端到端最高快至 `11.30×`：**
> 结合 **`QuantFuncFastVAE`** 等最新 `v0.0.27 / 0.1.8` 优化，**4 款已发布 `QuantFunc INT4` 模型**在四代显卡上较 Stock ComfyUI `INT8` 实现 **`1.26×–5.20×`** 端到端提速，并最高节省 **`13.5 GiB`** 峰值显存；**9 款新支持模型**（适用模型 `QuantFunc INT4` *敬请期待*，Ideogram 4.6 dev 仅支持自备官方权重）在官方权重上亦于 SM120/SM89/SM86 实现 **`1.10×–2.34×`** 加速，在 SM75 Tesla T4 上更达 **`11.30×`**（`FIBO 2.0`）、**`7.94×`**（`Qwen-Image / Qwen-Image-Edit 2511 (60L)`）与 **`2.58×`**（`FLUX.2`）。

Engine `0.0.27` + `QuantFuncFastVAE` 对比 Stock ComfyUI 稳态端到端总耗时（**DiT + VAE 编解码**）与峰值显存，覆盖 **SM120（RTX PRO 6000 96 GB）**、**SM89（L40S 48 GB）**、**SM86（A10G 24 GB）** 与 **SM75（Tesla T4 16 GB）**：

<table width="100%">
  <thead>
    <tr>
      <th align="left" width="175">模型系列</th>
      <th align="center" width="110"><code>QuantFunc INT4</code></th>
      <th align="right" width="180">SM120 · RTX PRO 6000</th>
      <th align="right" width="180">SM89 · L40S</th>
      <th align="right" width="180">SM86 · A10G</th>
      <th align="right" width="175">SM75 · Tesla T4</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td colspan="6" align="left"><strong>已发布 <code>QuantFunc INT4</code> 模型（4 大系列 · <code>QuantFunc INT4</code> + Fast VAE 对比 Stock ComfyUI <code>INT8</code>）</strong></td>
    </tr>
    <tr>
      <td align="left"><b>MiniMax-H3 FL2VA</b><br><i>(640²×73 帧 · 4 步 · FastVAE)</i></td>
      <td align="center"><b>✅ 已发布</b></td>
      <td align="right">$\color{#D92D20}{\mathbf{3.32\textsf{ s} \cdot 1.48\times}}$<br><i>(vs 4.92 s · 21.8 vs 25.2 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{5.75\textsf{ s} \cdot 1.56\times}}$<br><i>(vs 8.97 s · 21.1 vs 24.9 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{16.52\textsf{ s} \cdot 1.81\times}}$<br><i>(vs 29.91 s · 14.8 vs 21.6 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{55.09\textsf{ s} \cdot 5.20\times}}$<br><i>(vs 286.30 s · 14.1 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>LTX-2.5 (22B AV)</b>*<br><i>(768×512×49 帧 · 4 步 · 原生 VAE)</i></td>
      <td align="center"><b>✅ 已发布</b></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.83\textsf{ s} \cdot 1.43\times}}$<br><i>(16.6 vs 30.1 G · <b>省 13.5 G</b>)</i></td>
      <td align="right"><b>1.44 s · 1.78×</b>*<br><i>(vs 2.56 s · INT8)</i></td>
      <td align="right"><b>4.71 s</b>*<br><i>(3.49–3.61 G 低显存流式)</i></td>
      <td align="right"><b>13.30 s</b>*<br><i>(3.49–3.61 G 低显存流式)</i></td>
    </tr>
    <tr>
      <td align="left"><b>Qwen-Image-2.1</b><br><i>(1024² · 6 步 · FastVAE)</i></td>
      <td align="center"><b>✅ 已发布</b></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.69\textsf{ s} \cdot 1.26\times}}$<br><i>(vs 0.88 s · 10.0 vs 10.7 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.10\textsf{ s} \cdot 1.29\times}}$<br><i>(vs 1.42 s · 9.6 vs 10.8 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{3.37\textsf{ s} \cdot 1.32\times}}$<br><i>(vs 4.44 s · 9.2 vs 10.0 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{13.11\textsf{ s} \cdot 2.50\times}}$<br><i>(vs 32.74 s · 10.1 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>Krea-2 Turbo</b><br><i>(1024² · 8 步 · FastVAE)</i></td>
      <td align="center"><b>✅ 已发布</b></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.19\textsf{ s} \cdot 1.75\times}}$<br><i>(vs 2.07 s · 12.5 vs 16.3 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.97\textsf{ s} \cdot 1.80\times}}$<br><i>(vs 3.54 s · 11.8 vs 16.1 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{6.22\textsf{ s} \cdot 1.62\times}}$<br><i>(vs 10.10 s · 11.4 vs 15.7 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{20.68\textsf{ s} \cdot 1.79\times}}$<br><i>(vs 36.95 s · 11.4 vs 14.2 G)</i></td>
    </tr>
    <tr>
      <td colspan="6" align="left"><strong>新支持模型（9 大系列 · 官方 <code>INT8</code> / <code>A8W4</code> + <code>QuantFuncFastVAE</code> 对比 Stock ComfyUI）</strong></td>
    </tr>
    <tr>
      <td align="left"><b>MiniMax-H3-Image</b><br><i>(1024² · 6 步 · FastVAE)</i></td>
      <td align="center"><i>敬请期待</i></td>
      <td align="right"><b>0.48 s · 1.49×</b><br><i>(vs 0.71 s · 22.6 G)</i></td>
      <td align="right"><b>0.72 s · 1.36×</b><br><i>(vs 0.98 s · 22.4 G)</i></td>
      <td align="right">4.89 s · 0.80×<br><i>(vs 3.93 s · 20.7 vs 21.7 G)</i></td>
      <td align="right">19.47 s · 0.99×<br><i>(vs 19.33 s · 14.5 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>MOSS-Image</b><br><i>(1024² · 20 步 · FastVAE)</i></td>
      <td align="center"><i>敬请期待</i></td>
      <td align="right"><b>3.40 s · 1.10×</b><br><i>(vs 3.75 s · 8.5 G)</i></td>
      <td align="right"><b>4.97 s · 1.18×</b><br><i>(vs 5.86 s · 8.3 G)</i></td>
      <td align="right"><b>16.94 s · 1.19×</b><br><i>(vs 20.11 s · 7.9 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{48.89\textsf{ s} \cdot 1.76\times}}$<br><i>(vs 86.17 s · 8.8 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>FLUX.2 (Klein 4B)</b><br><i>(4 步 · refs_on · FastVAE)</i></td>
      <td align="center"><i>敬请期待</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.49\textsf{ s} \cdot 1.96\times}}$<br><i>(vs 0.96 s · 9.8 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.76\textsf{ s} \cdot 1.94\times}}$<br><i>(vs 1.47 s · 9.6 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{2.43\textsf{ s} \cdot 1.88\times}}$<br><i>(vs 4.56 s · 9.3 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{6.58\textsf{ s} \cdot 2.58\times}}$<br><i>(vs 16.97 s · 9.5 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>FLUX.3 (Image 5.6B)</b><br><i>(4 步 · refs_on · FastVAE)</i></td>
      <td align="center"><i>敬请期待</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.56\textsf{ s} \cdot 1.51\times}}$<br><i>(vs 0.85 s · 10.4 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.86\textsf{ s} \cdot 1.54\times}}$<br><i>(vs 1.32 s · 10.1 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{2.80\textsf{ s} \cdot 1.55\times}}$<br><i>(vs 4.33 s · 9.9 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{7.88\textsf{ s} \cdot 2.27\times}}$<br><i>(vs 17.86 s · 10.6 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>Qwen-Image / Qwen-Image-Edit 2511 (60L)</b>‡<br><i>(20 步 · refs_on · FastVAE)</i></td>
      <td align="center"><i>敬请期待</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{6.78\textsf{ s} \cdot 2.33\times}}$<br><i>(vs 15.76 s · 22.5 vs 23.4 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{11.37\textsf{ s} \cdot 2.34\times}}$<br><i>(vs 26.64 s · 22.3 vs 23.2 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{34.65\textsf{ s} \cdot 2.27\times}}$<br><i>(vs 78.67 s · 21.3 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{96.78\textsf{ s} \cdot 7.94\times}}$<br><i>(vs 768.59 s · 15.0 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>Wan 2.2 (A14B 双专家)</b><br><i>(20 步 · 双 Xfm · FastVAE)</i></td>
      <td align="center"><i>敬请期待</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{15.24\textsf{ s} \cdot 1.58\times}}$<br><i>(vs 24.03 s · 23.0 vs 26.3 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{27.22\textsf{ s} \cdot 1.58\times}}$<br><i>(vs 43.06 s · 22.8 vs 26.4 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{84.28\textsf{ s} \cdot 1.41\times}}$<br><i>(vs 118.91 s · 21.2 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{230.42\textsf{ s} \cdot 1.77\times}}$<br><i>(vs 407.30 s · 14.5 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>Z-Image (Turbo/Omni)</b><br><i>(8 步 · refs_on · FastVAE)</i></td>
      <td align="center"><i>敬请期待</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.98\textsf{ s} \cdot 1.85\times}}$<br><i>(vs 1.81 s · 10.1 vs 10.7 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.54\textsf{ s} \cdot 1.83\times}}$<br><i>(vs 2.83 s · 9.9 vs 10.4 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{5.10\textsf{ s} \cdot 1.74\times}}$<br><i>(vs 8.85 s · 9.7 vs 10.2 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{15.63\textsf{ s} \cdot 2.24\times}}$<br><i>(vs 34.95 s · 10.3 vs 10.7 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>FIBO 2.0 (edit-turbo)</b><br><i>(4 步 · refs_on · FastVAE)</i></td>
      <td align="center"><i>敬请期待</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.99\textsf{ s} \cdot 1.83\times}}$<br><i>(vs 1.81 s · 10.5 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.66\textsf{ s} \cdot 1.88\times}}$<br><i>(vs 3.12 s · 10.3 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{5.23\textsf{ s} \cdot 1.80\times}}$<br><i>(vs 9.44 s · 10.1 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{14.68\textsf{ s} \cdot 11.30\times}}$<br><i>(vs 165.86 s · 10.1 vs 10.9 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>Ideogram 4.6 dev</b>†<br><i>(12 步 · FastVAE)</i></td>
      <td align="center"><i>仅支持自备官方权重（非商协议）</i></td>
      <td align="right"><i>后续补充</i></td>
      <td align="right"><i>后续补充</i></td>
      <td align="right"><i>后续补充</i></td>
      <td align="right"><i>后续补充</i></td>
    </tr>
  </tbody>
</table>

*\*LTX-2.5 当前使用原生 Stock VAE（LTX-2.5 高速 VAE 将在后续版本支持）；此处保留经核验的 `v0.0.26` 稳态 DiT 真机实测数据（SM120 `QF INT4` `0.83 s` / `1.43×` 及 `NVFP4` `0.57 s` / `4.26×`、SM89 官方 `INT8` `1.44 s` vs `2.56 s` / `1.78×`、SM86 A10G 与 SM75 T4 `pinned_memory` 低显存流式 `INT8` 仅占 `3.49–3.61 GiB`），后续将同步补齐更新。*  
*†Ideogram 4.6 dev 受 Ideogram 4.6 非商业许可协议约束，仅支持用户按上游许可自行准备官方权重运行；四代 SM 端到端实测数据将在后续补充。*  
*‡基准测试采用官方 `Qwen-Image-Edit 2511` 权重（`qwen_image_edit_2511_int8_convrot.safetensors`）并开启 `refs_speedup` 实测，原生兼容 Qwen-Image (60L) 与 Qwen-Image-Edit 架构。*  
*SM75（T4 16 GB）上 Stock ComfyUI 在大模型场景会回退重度 CPU 卸载 / FP32 计算（`MiniMax-H3` `286.30 s`、`Qwen-Image / Qwen-Image-Edit 2511 (60L)` `768.59 s`、`FIBO 2.0` `165.86 s`），而 QuantFunc 直接运行原生 SM75 FP16 + INT4/INT8 Tensor Core（端到端提速 **`5.20×`** / **`7.94×`** / **`11.30×`**）。*

### 2. MiniMax-H3 FL2VA 四平台端到端延迟与峰值显存（对比 Diffusers）

> **核心结论 —— 较 HuggingFace Diffusers 快至 `2.86×`、显存直降 `4.5×`：**
> **QuantFunc INT4** 在每代显卡均以 **`13.8–14.6 GiB`** 全量驻留运行（较 Diffusers 快 `2.10×–2.86×`）；官方 `INT8`、`A8W4` 与 `NVFP4` 同样全平台领先 Diffusers（`1.50×–1.91×`）与 Stock ComfyUI。

<p align="center">
  <img src="assets/fig_4sm_h3_sdk_vs_diffusers.png" width="100%" alt="QuantFunc Python SDK vs HuggingFace Diffusers and Stock ComfyUI across 4 GPU Platforms">
</p>

4 代 GPU 同口径 `640×640`、73 帧、4 步 DiT 实测（`diffusers 0.44.0.dev0` 33.12B BF16/FP16：16–48 GB 启用 `group_offload`，96 GB SM120 为 65.2 GiB 全驻留；`cudaMemGetInfo` 峰值显存）：

<table width="100%">
  <thead>
    <tr>
      <th align="left" width="180">平台</th>
      <th align="right" width="145">Diffusers (33.12B)</th>
      <th align="right" width="175"><b>QF SDK <code>INT4</code></b></th>
      <th align="right" width="130">ComfyUI <code>INT8</code></th>
      <th align="right" width="225">QF <code>INT8</code> / <code>A8W4</code></th>
      <th align="right" width="145">QF <code>NVFP4</code></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left"><b>SM75 · Tesla T4</b> (16 GB)</td>
      <td align="right">125.8 s<br><i>(6.9 G 卸载)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{44.0\textsf{ s} \cdot 2.86\times}}$<br><i>(13.9 G 全驻留)</i></td>
      <td align="right">637.6 s<br><i>(14.4 G)</i></td>
      <td align="right"><b>67.0 s · 1.88×</b> / <b>67.0 s · 1.88×</b><br><i>(14.6 G)</i></td>
      <td align="right">—</td>
    </tr>
    <tr>
      <td align="left"><b>SM86 · NVIDIA A10</b> (24 GB)</td>
      <td align="right">35.01 s<br><i>(7.0 G 卸载)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{15.47\textsf{ s} \cdot 2.26\times}}$<br><i>(13.8 G 全驻留)</i></td>
      <td align="right">24.13 s<br><i>(21.5 G)</i></td>
      <td align="right"><b>22.90 s · 1.53×</b> / <b>22.83 s · 1.53×</b><br><i>(22.1 / 21.9 G)</i></td>
      <td align="right">—</td>
    </tr>
    <tr>
      <td align="left"><b>SM89 · NVIDIA L40S</b> (48 GB)</td>
      <td align="right">14.63 s<br><i>(7.2 G 卸载)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{5.38\textsf{ s} \cdot 2.72\times}}$<br><i>(14.1 G 全驻留)</i></td>
      <td align="right">7.74 s<br><i>(21.7 G)</i></td>
      <td align="right"><b>7.76 s · 1.89×</b> / <b>7.80 s · 1.88×</b><br><i>(26.3 / 21.7 G)</i></td>
      <td align="right">—</td>
    </tr>
    <tr>
      <td align="left"><b>SM120 · RTX PRO 6000</b> (96 GB)</td>
      <td align="right">6.58 s<br><i>(65.2 G 全驻留)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{3.13\textsf{ s} \cdot 2.10\times}}$<br><i>(14.6 G · <b>省 4.5×</b>)</i></td>
      <td align="right">4.50 s<br><i>(21.9 G)</i></td>
      <td align="right"><b>4.33 s · 1.52×</b> / <b>4.39 s · 1.50×</b><br><i>(25.2 / 20.8 G)</i></td>
      <td align="right"><b>3.45 s · 1.91×</b><br><i>(17.1 G · <b>省 3.8×</b>)</i></td>
    </tr>
  </tbody>
</table>

*加速比相对 Diffusers。SM75（T4）上 Stock ComfyUI 回退 FP32 + 128 层 CPU 卸载（`637.6 s`），而 QuantFunc 原生运行 SM75 FP16 + INT4/INT8 Tensor Core。*

### 3. 四款已发布模型 · 多格式端到端对比 Stock ComfyUI（SM120 · `QuantFunc INT4` / `INT8` / `A8W4` / `NVFP4`）

> **核心结论 —— 全模型全格式端到端更快、显存直降最高 `13.5 GiB`：**
> **QuantFunc INT4** 对比 Stock ComfyUI `INT8 ConvRot` 全线快 **`1.09×–1.74×`** 且显存直降最高 **`13.5 GiB`**（LTX-2.5 `16.6` vs `30.1 GiB`、Krea-2 `10.4` vs `19.4 GiB`、MiniMax-H3 `15.8` vs `23.0 GiB`）。直接跑官方 `INT8 ConvRot`、`A8W4` 与 `NVFP4` 权重亦 4/4 胜出（`INT8`/`A8W4` **`1.09×–1.66×`**，`NVFP4` **`1.32×–4.26×`**，最高省 **`11.0 GiB`**），且 100% 全离线、无需 API Key。

**RTX PRO 6000 Blackwell (SM120)** 同种子、同提示词、同潜空间与同 LoRA 4 步 DiT 稳态实测：

<table width="100%">
  <thead>
    <tr>
      <th align="left" width="180">模型 <i>(测试规格)</i></th>
      <th align="right" width="185"><b>QF <code>INT4</code></b><br><i>(对比 ComfyUI <code>INT8</code>)</i></th>
      <th align="right" width="210">官方 <code>INT8</code><br><i>(QF vs ComfyUI)</i></th>
      <th align="right" width="210">官方 <code>A8W4</code><br><i>(QF vs ComfyUI)</i></th>
      <th align="right" width="215">官方 <code>NVFP4</code> · SM120<br><i>(QF vs ComfyUI)</i></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left"><b>LTX-2.5 22B AV</b><br><i>(768×512, 49 帧)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.83\textsf{ s} \cdot 1.43\times}}$<br><i>(16.6 G · <b>省 13.5 G</b>)</i></td>
      <td align="right"><b>0.75 s</b> vs 1.18 s (<b>1.59×</b>)<br><i>(22.2 vs 30.1 G · <b>省 7.9 G</b>)</i></td>
      <td align="right"><b>0.79 s</b> vs 1.30 s (<b>1.66×</b>)<br><i>(22.2 vs 33.1 G · 30.8 dB)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.57\textsf{ s} \cdot 4.26\times}}$ <i>(vs 2.44 s)</i><br><i>(13.4 vs 24.4 G · <b>省 11.0 G</b>)</i></td>
    </tr>
    <tr>
      <td align="left"><b>Krea-2 Turbo</b><br><i>(1024×1024)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.64\textsf{ s} \cdot 1.58\times}}$<br><i>(10.4 G · <b>省 9.0 G</b>)</i></td>
      <td align="right"><b>0.72 s</b> vs 1.01 s (<b>1.40×</b>)<br><i>(14.9 vs 19.4 G · <b>省 4.5 G</b>)</i></td>
      <td align="right"><b>0.77 s</b> vs 1.06 s (<b>1.38×</b>)<br><i>(14.9 vs 22.7 G · <b>省 7.8 G</b>)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.52\textsf{ s} \cdot 1.63\times}}$ <i>(vs 0.84 s)</i><br><i>(9.7 vs 17.7 G · <b>+1.8 dB</b>)</i></td>
    </tr>
    <tr>
      <td align="left"><b>Qwen-Image-2.1</b><br><i>(1024² + LoRA)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.49\textsf{ s} \cdot 1.09\times}}$<br><i>(6.4 G · <b>省 1.7 G</b>)</i></td>
      <td align="right"><b>0.49 s</b> vs 0.53 s (<b>1.09×</b>)<br><i>(8.9 vs 8.1 G)</i></td>
      <td align="right"><b>0.52 s</b> vs 0.59 s (<b>1.12×</b>)<br><i>(8.8 vs 13.3 G · <b>省 4.5 G</b>)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.35\textsf{ s} \cdot 1.39\times}}$ <i>(vs 0.48 s)</i><br><i>(6.1 vs 10.4 G · <b>+1.3 dB</b>)</i></td>
    </tr>
    <tr>
      <td align="left"><b>MiniMax-H3 FL2VA</b><br><i>(640², 124 帧)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{5.21\textsf{ s} \cdot 1.74\times}}$<br><i>(15.8 G · <b>省 7.2 G</b>)</i></td>
      <td align="right"><b>7.75 s</b> vs 9.06 s (<b>1.17×</b>)<br><i>(27.8 dB / 0.839 SSIM)</i></td>
      <td align="right"><b>7.78 s</b> vs 9.40 s (<b>1.21×</b>)<br><i>(21.8 vs 21.9 dB)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{6.34\textsf{ s} \cdot 1.32\times}}$ <i>(vs 8.36 s)</i><br><i>(<b>+1.64 dB</b> · 清晰配乐)</i></td>
    </tr>
  </tbody>
</table>

- **跨代官方权重全胜（SM89 · L40S，4/4 模型）：** **LTX-2.5 22B AV** `INT8` **1.44 s vs 2.56 s（`1.78×`）** · **Qwen-Image-2.1** `INT8` **0.80 s vs 1.13 s（`1.42×`）**、`A8W4` **0.85 s vs 0.88 s（`1.03×`）** · **Krea-2 Turbo** `INT8` **1.31 s vs 1.75 s（`1.33×`）**。
- **高速 MiniMax-H3 视频与图像 VAE（`QuantFuncMiniMaxH3VideoVAE`）：** 全离线一行接入，覆盖全部 4 代消费级 GPU：轻量视频 VAE 解码提速 **`1.31×–6.24×`**（**`52.47–54.83 dB`** PSNR，`124` 帧 `768×768`），标准视频 VAE 提速 **`1.07×–1.33×`**（**`52.72–55.75 dB`** PSNR、**峰值显存少 `1.95×–2.15×`**），图像 VAE 达 **`54.77–71.5 dB`** PSNR 且**峰值显存降低 `14.4%–19.0%`**（`1024×1024`），卸载后显存彻底释放；通过 `vae_path=...` 直接启用。
- **6 GB 以上低显存流式实测（`enable_offload(mode="low_vram")`，SM75 T4 / SM86 A10）：** **Qwen-Image-2.1 `A8W4`** 仅 **`2.19–2.29 GiB`** · **Krea-2 `INT8`** 仅 **`2.97–3.03 GiB`** · **LTX-2.5 22B AV（含 96 层 Connectors）`INT8`** 仅 **`3.49–3.61 GiB`**；`AutoQuantFuncTransformer.from_pretrained()` 已实测 12/12 全自动识别并零 API Key 全离线前向通过。

### 4. 四平台量化 GEMM（`17 / 17` 全胜）与量化注意力（`48 / 48` 全胜）

> **核心结论 —— 全平台跨格式核函数压制：**
> **17/17 GEMM 全胜**（`QuantFunc INT4` **`1.30×–1.43×` / `1,008 TFLOPS`**，原生 SM120 `NVFP4` **`1.36×` / `1,421 TFLOPS`**）与 **48/48 注意力全胜**（`i4` **`1,065 TFLOPS`**，`i4xi8` **`1.35×–1.55×` 且 L2 `<= 0.98%`**，`i8` **`1.05×–1.24×` 且 L2 `0.25%–0.71%`**）。

<p align="center">
  <img src="assets/fig_4sm_gemm_vs_comfyui.png" width="100%" alt="4-Platform Quantized GEMM Benchmark vs Stock ComfyUI">
</p>

<table width="100%">
  <thead>
    <tr>
      <th align="left" width="185">GPU 平台</th>
      <th align="right" width="185">ComfyUI <code>INT8</code></th>
      <th align="right" width="170"><b>QF <code>INT4</code></b></th>
      <th align="right" width="145">QF <code>INT8</code></th>
      <th align="right" width="170">QF <code>A8W4</code> <i>(混合 / 非对称)</i></th>
      <th align="right" width="145">QF <code>NVFP4</code></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left"><b>SM75 · Tesla T4</b></td>
      <td align="right">50.3 T</td>
      <td align="right">$\color{#D92D20}{\mathbf{1.36\times \cdot 58.5\textsf{ T}}}$</td>
      <td align="right"><b>1.20×</b> (48.8 T)</td>
      <td align="right"><b>1.13×</b> / <b>7.28×</b></td>
      <td align="right">—</td>
    </tr>
    <tr>
      <td align="left"><b>SM86 · NVIDIA A10</b></td>
      <td align="right">174.3 T</td>
      <td align="right">$\color{#D92D20}{\mathbf{1.30\times \cdot 195.9\textsf{ T}}}$</td>
      <td align="right"><b>1.15×</b> (175.3 T)</td>
      <td align="right"><b>1.17×</b> / <b>1.15×</b></td>
      <td align="right">—</td>
    </tr>
    <tr>
      <td align="left"><b>SM89 · NVIDIA L40S</b></td>
      <td align="right">423.9 T</td>
      <td align="right">$\color{#D92D20}{\mathbf{1.43\times \cdot 586.7\textsf{ T}}}$</td>
      <td align="right"><b>1.31×</b> (493.0 T)</td>
      <td align="right"><b>1.19×</b> / <b>1.27×</b></td>
      <td align="right">—</td>
    </tr>
    <tr>
      <td align="left"><b>SM120 · RTX PRO 6000</b></td>
      <td align="right">656.3 T <i>(NVFP4 1,003 T)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.37\times \cdot 1,007.5\textsf{ T}}}$</td>
      <td align="right"><b>1.16×</b> (766.9 T)</td>
      <td align="right"><b>1.19×</b> / <b>1.21×</b></td>
      <td align="right"><b>1.36×</b> (1,421 T)</td>
    </tr>
  </tbody>
</table>

<p align="center">
  <img src="assets/fig_4sm_attn_vs_comfyui.png" width="100%" alt="4-Platform QuantFunc Attention i8, i4xi8, i4 vs ComfyUI INT8 Attention and PyTorch SDPA">
</p>

<table width="100%">
  <thead>
    <tr>
      <th align="left" width="180">平台</th>
      <th align="right" width="210">ComfyUI <code>INT8</code> <i>(SDPA)</i></th>
      <th align="right" width="205"><b>QF <code>i4</code></b> <i>(4-bit)</i></th>
      <th align="right" width="205"><b>QF <code>i4xi8</code></b> <i>(4b×8b)</i></th>
      <th align="right" width="200"><b>QF <code>i8</code></b> <i>(8-bit)</i></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left"><b>SM75 · T4</b></td>
      <td align="right">44.4 T <i>(13.2 T)</i><br><i>(cos 1.0000 · L2 0.07%)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.75\times \cdot 81.7\textsf{ T}}}$<br><i>(cos 0.99946 · L2 3.29%)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.55\times \cdot 68.4\textsf{ T}}}$<br><i>(cos 0.99995 · L2 0.98%)</i></td>
      <td align="right"><b>1.24× · 52.8 T</b><br><i>(cos 0.99998 · L2 0.71%)</i></td>
    </tr>
    <tr>
      <td align="left"><b>SM86 · A10G</b></td>
      <td align="right">115.4 T <i>(64.2 T)</i><br><i>(cos 1.0000 · L2 0.18%)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.34\times \cdot 159.9\textsf{ T}}}$<br><i>(cos 0.99989 · L2 1.46%)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.35\times \cdot 159.7\textsf{ T}}}$<br><i>(cos 0.99996 · L2 0.95%)</i></td>
      <td align="right"><b>1.05× · 121.1 T</b><br><i>(cos 0.99999 · L2 0.45%)</i></td>
    </tr>
    <tr>
      <td align="left"><b>SM89 · L40S</b></td>
      <td align="right">407.5 T <i>(218.8 T)</i><br><i>(cos 1.0000 · L2 0.18%)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.22\times \cdot 495.1\textsf{ T}}}$<br><i>(cos 0.99993 · L2 1.16%)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.45\times \cdot 584.6\textsf{ T}}}$<br><i>(cos 0.99996 · L2 0.90%)</i></td>
      <td align="right"><b>1.11× · 430.5 T</b><br><i>(cos 0.999997 · L2 0.25%)</i></td>
    </tr>
    <tr>
      <td align="left"><b>SM120 · RTX PRO 6000</b></td>
      <td align="right">621.8 T <i>(346.6 T)</i><br><i>(cos 1.0000 · L2 0.18%)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.65\times \cdot 1,065\textsf{ T}}}$<br><i>(cos 0.99994 · L2 1.10%)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.38\times \cdot 888.5\textsf{ T}}}$<br><i>(cos 0.99995 · L2 0.98%)</i></td>
      <td align="right"><b>1.18× · 717.2 T</b><br><i>(cos 0.999997 · L2 0.25%)</i></td>
    </tr>
  </tbody>
</table>

---

## 画质与音视频实测

> **核心结论 —— 完整 124 帧 360° 动态音视频，速度与保真兼得：**
> **QuantFunc INT4** 以 **`5.21 s`（快 `1.74×`）**与 **`15.8 GiB`** 输出流畅运镜与清晰配乐（`20.9 dB`；稠密 `21.8 dB`）。官方权重上 `INT8` 达 **`27.8 dB`**、`A8W4` 持平、SM120 `NVFP4` 高 **`+1.64 dB`** 且音频清晰。

<p align="center">
  <img src="assets/fig_h3_visual_comparison.png" width="100%" alt="MiniMax-H3 FL2VA Real 360-Degree Orbit Visual Fidelity Comparison across Quantization Formats">
</p>

RTX PRO 6000 实测完整 360° 环绕 MiniMax-H3 FL2VA（`640×640`、124 帧 / 5.2 s、4 步；上行 = 第 62 帧 180° 背面，下行 = 第 93 帧 270° 转身）。

---

## 快速上手

```python
import torch
from diffusers import Krea2Pipeline
from quantfunc import AutoQuantFuncTransformer, attach_session_hooks, enable_offload

# 自动识别全部 13 大模型家族（MiniMax-H3 / MiniMax-H3-Image / MOSS-Image / LTX-2.5 / Krea-2 /
# Qwen-Image-2.1 / Qwen-Image 60L / Wan 2.2 / FLUX.2 / FLUX.3 / Ideogram 4.6 dev / Z-Image / FIBO 2.0）
# 与格式（QuantFunc INT4、官方 INT8 ConvRot、A8W4 或 SM120 NVFP4）
transformer = AutoQuantFuncTransformer.from_pretrained(
    "/path/to/krea2_turbo_int8_convrot.safetensors",  # 100% 全离线，无需 API Key
    torch_dtype=torch.bfloat16,
)
pipe = Krea2Pipeline.from_pretrained("krea/krea-2", transformer=transformer, torch_dtype=torch.bfloat16)
attach_session_hooks(pipe)
enable_offload(pipe, mode="low_vram")  # 6 GB 以上显存显卡即可流畅运行

pipe("a cinematic mountain sunrise", num_inference_steps=8).images[0].save("krea2.png")
```

<details>
<summary><strong>LTX-2.5 AV 与线上服务（`ServingPipeline`）示例</strong></summary>

```python
from diffusers import LTX2Pipeline
from quantfunc import (
    QuantFuncLTX25Transformer3DModel, ServingPipeline,
    apply_cache_on_pipe, apply_sol_on_pipe, ensure_deterministic_scheduler,
)

transformer = QuantFuncLTX25Transformer3DModel.from_pretrained(
    "/path/to/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors",
    torch_dtype=torch.bfloat16,
)
pipe = LTX2Pipeline.from_pretrained("Lightricks/LTX-2.5", transformer=transformer, torch_dtype=torch.bfloat16)
ensure_deterministic_scheduler(pipe)
apply_cache_on_pipe(pipe, block_cache=0.05, step_cache=0.12)
apply_sol_on_pipe(pipe, "balanced")  # "off" | "quality" | "balanced" | "fast"

# 线程安全在线服务 + 1.8 ms LoRA 热切换
server = ServingPipeline(pipe, lora_registry={"style": "/srv/loras/style.safetensors"}, allowed_lora_roots=["/srv/loras"], sticky_loras=True)
out = server.generate("ocean waves at sunset", overrides={"loras": [{"name": "style", "scale": 0.8}], "sol": "balanced"}, num_frames=121, num_inference_steps=20)
```

</details>

---

## 安装指南

```bash
pip install "quantfunc[all] @ git+https://github.com/QuantFunc/Quantfunc-Python-SDK.git"
# 按需安装可选分组：[diffusers]、[transformers]、[hf]、[modelscope]、[video]、[serve]、[vae-fast]
quantfunc update           # 显式手动拉取并 SHA-256 校验 Engine 0.0.27 至 ~/.cache/quantfunc/engine/
quantfunc doctor           # 可选：`quantfunc auth set-key`（仅首次加载 QuantFunc INT4 拉取 metadata 需要）
```

**手动引擎更新与缓存路径（零后台自动拉取）：** `import quantfunc`、`load_lib()` 与 `from_pretrained()` 默认 100% 离线、绝不静默下载或启动后台线程（`auto_install=False`）。按需执行 `quantfunc update`（或 `quantfunc install-engine` / `quantfunc update-engine`；支持 `--upgrade-pkg` 先升级 SDK、`--check`、`--dry-run`），按 CUDA 12/13 自动匹配并 SHA-256 校验 Engine `0.0.27`，仅写入用户可写缓存目录（绝不写入 `site-packages`）：
- **Linux：** `~/.cache/quantfunc/engine/`（若设置 `XDG_CACHE_HOME` 则为 `$XDG_CACHE_HOME/quantfunc/engine/`）
- **Windows：** `%LOCALAPPDATA%\quantfunc\engine\`
- **镜像源与离线隔离：** 支持 `--source github|modelscope`、`--base-url <https://...>`（企业内网 HTTPS 镜像加 `--allow-private-mirror` / `QF_ALLOW_PRIVATE_MIRROR=1`）、`QF_ENGINE_DIR` 或 `QF_NATIVE_SO_PATH`。（`QF_AUTO_UPDATE=0` 保留为已废弃的兼容 no-op。）

**环境要求：** CUDA 12/13、`torch>=2.4`、**6 GB 以上显存** NVIDIA SM75 / SM86 / SM89 / SM120（Linux 或 Windows）。

---

## 进阶用法与线上服务

- **一键参考图加速（`refs_speedup`，要求 `Engine >= 0.0.26` / `0.0.27`）：** 覆盖全部 **10 款**参考条件模型（**MiniMax-H3** 自动适配单阶段与两阶段 `--split-step` 密集尾部调度、**MiniMax-H3-Image**、**Qwen-Image-2.1**、**MOSS-Image**、**Qwen-Image 60L**、**FLUX.2**、**FLUX.3**、**Ideogram 4.6 dev**、**Z-Image Omni** 与 **FIBO 2.0**），传入 `refs_speedup=True`（或 CLI `--refs-speedup` / 高级 `ConditionSelectConfig`），并支持 `ServingPipeline` / `POST /v1/generate` 单请求动态切换。
- **毫秒级 LoRA 热切换（`1.8 ms`）与预检：** `transformer.preflight_lora("style.safetensors")` 可在运行前无崩溃校验架构族与 `ref2v_` 主干兼容性；`transformer.set_loras([("style.safetensors", 0.7)])` · `transformer.unload_loras()`（自动转换 Kohya / PEFT / BFL，支持分域 LoRA 与 `rank > 512`）在 6 GB+ 低显存显卡上零画质损失稳跑（实测 `5.5 GiB` 可用显存零 OOM、RTX 5060 Ti 8 GB `11/11` 通过）。
- **MOSS-Image 与 MiniMax-H3-Image（要求 `Engine >= 0.0.25`）：** 使用 `load_moss_image_pipeline(..., vae_path=...)` 与 `load_minimax_h3_image_pipeline(..., vae_path=...)` 支持文生图与多参考图编辑，并原生加速 VAE 解码。
- **MiniMax-H3 两阶段高清音视频与高速 VAE（`QuantFuncMiniMaxH3VideoVAE` + `export_av_mp4`）：** 在 `load_minimax_h3_pipeline(..., vae_path="/path/to/minimax_h3_video_vae_int8_convrot.safetensors")` 一行接入（或调用 `QuantFuncMiniMaxH3VideoVAE.from_pretrained(...)`），全离线加速 MiniMax-H3 视频（轻量 **`1.31×–6.24×`** / 标准 **`1.07×–1.33×`** 且峰值显存少 **`1.95×–2.15×`**）与图像（峰值显存降 **`14.4%–19.0%`**）解码并支持卸载后完整释放显存；无缝搭配 `MiniMaxH3NeuralLatentUpscaler`、6–10 步调度（`build_h3_flex_sigmas`）、`resolve_video_resolution` 与原生 `H.264 + AAC` MP4 导出（`export_av_mp4`）。
- **快速中途取消（`CancelledError`）与加载进度回调（`set_load_progress_callback`）：** 通过 `quantfunc.native.set_cancel_callback(lib, fn)` 注册取消回调，可在推理步间快速中断（`768p` 约 **`0.27 s`**）并抛出 `quantfunc.CancelledError`，或通过 `quantfunc.set_load_progress_callback(lib, fn)` 监听权重加载进度，均向后兼容旧版引擎。
- **LTX-2.5、Krea-2 与 Qwen-Image-2.1 提示：** 默认 `auto` 模式下显著提升 LTX-2.5 音频保真度（人声误差 SM89 `−65.6%` / SM120 `−30.1%` / SM75 `−28.7%`），提供 `off`/`balanced`/`quality`/`fast` 速度与画质预设、Krea-2 8+3 两阶段（`denoise=0.3`），以及 Qwen-Image-2.1 步数建议（`t2i`/`edit` 配 4 步 Lightning LoRA 默认 **6 步**；`transparent` 透明图 **25 步且不挂接 Lightning LoRA** 以保证 Alpha 边缘纯净）。
- **HTTP 服务与 Agent Skill：** `quantfunc serve` / `quantfunc render` / `quantfunc auth clear-key`、共享 `quantfunc.pipelines.http_server`（`GET /health`、`GET /v1/status`、`POST /v1/generate`，缺失 FastAPI/Uvicorn 时自动回退 stdlib 服务；[`examples/12_http_fastapi_server.py`](examples/12_http_fastapi_server.py)）以及开发者/Agent 指南 [`skills/quantfunc/SKILL.md`](skills/quantfunc/SKILL.md)。
- <details><summary><strong>分层架构（`L0 -> L4`）、CLI 命令与全部可运行示例</strong></summary>

  <table width="100%">
    <thead>
      <tr>
        <th align="left" width="100">层级</th>
        <th align="left" width="260">模块包</th>
        <th align="left" width="640">职责</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td align="left"><b>L0</b></td>
        <td align="left"><code>quantfunc.native</code></td>
        <td align="left">冻结 57 符号 C-API（25 核心 + <code>qf_vae_*</code> 编解码 + 音频 VAE + 取消/进度/OOM 回调 + 4 个可选 <code>qf_enhance_*</code> 符号，要求 <code>Engine &gt;= 0.0.27</code>）、HTTPS/SHA-256 手动安装器、RAII 句柄</td>
      </tr>
      <tr>
        <td align="left"><b>L1</b></td>
        <td align="left"><code>quantfunc.core</code></td>
        <td align="left"><code>SolConfig</code>、<code>EngineConfig</code>、<code>RuntimeOverrides</code>、<code>clear_api_key</code>、LoRA 与权重转换器、<code>@register_model</code></td>
      </tr>
      <tr>
        <td align="left"><b>L2</b></td>
        <td align="left"><code>quantfunc.models</code></td>
        <td align="left"><code>QuantFuncBaseTransformer</code> 及全部 13 大模型家族（MiniMax-H3、MiniMax-H3-Image、MOSS-Image、LTX-2.5、Krea-2、Qwen-Image-2.1、Qwen-Image 60L、Wan 2.2、FLUX.2、FLUX.3、Ideogram 4.6 dev、Z-Image、FIBO 2.0）+ 通用 <code>QuantFuncVAE</code>（<code>load_vae</code>）与 <code>QuantFuncMiniMaxH3VideoVAE</code></td>
      </tr>
      <tr>
        <td align="left"><b>L3</b></td>
        <td align="left"><code>quantfunc.accelerate</code>, <code>quantfunc.sampling</code>, <code>quantfunc.enhance</code></td>
        <td align="left">实例级钩子、<code>request_scope</code>、<code>FlowMatchResMultistepScheduler</code>、<code>FlowMatchLCMScheduler</code>、<code>apply_image_cas</code>、<code>MultiStageRunner</code>、模型无关原生人脸/区域检测精修（<code>FaceRefineConfig</code>、<code>detect_face_tracks</code>、<code>refine_regions</code>）与渐进式音视频衔接（<code>solve_progressive_sigmas</code>、<code>progressive_handoff_av</code>）</td>
      </tr>
      <tr>
        <td align="left"><b>L4</b></td>
        <td align="left"><code>quantfunc.pipelines</code>, <code>quantfunc.cli</code></td>
        <td align="left">管线加载器（全 14 管线 <code>face_refine</code> 支持）、FP32 2D/3D <code>MiniMaxH3NeuralLatentUpscaler</code>（<code>SHARPNESS_DEFAULT=1</code>）、H3 4 步零重启渐进衔接、<code>export_av_mp4</code>、<code>ServingPipeline</code>、<code>http_server</code>、<code>quantfunc</code> 命令行</td>
      </tr>
    </tbody>
  </table>

  **CLI：** `quantfunc doctor` · `update` · `install-engine` · `update-engine` · `convert-lora` · `convert-checkpoint` · `estimate-vram` · `render` · `serve` · `auth set-key / status / clear-key`

  **示例（[`examples/`](examples/)）：** [`krea2_t2i.py`](examples/krea2_t2i.py) · [`krea2_t2i_two_stage.py`](examples/krea2_t2i_two_stage.py) · [`qwen_image21_t2i.py`](examples/qwen_image21_t2i.py) · [`qwen_image21_transparent.py`](examples/qwen_image21_transparent.py) · [`qwen_image21_edit.py`](examples/qwen_image21_edit.py) · [`ltx25_t2v_two_stage.py`](examples/ltx25_t2v_two_stage.py) · [`minimax_h3_fl2va.py`](examples/minimax_h3_fl2va.py) · [`minimax_h3_fl2va_two_stage.py`](examples/minimax_h3_fl2va_two_stage.py) · [`minimax_h3_ref2va.py`](examples/minimax_h3_ref2va.py) · [`minimax_h3_ref2va_two_stage.py`](examples/minimax_h3_ref2va_two_stage.py) · [`minimax_h3_image_t2i.py`](examples/minimax_h3_image_t2i.py) · [`moss_image_t2i.py`](examples/moss_image_t2i.py) · [`ideogram46_t2i.py`](examples/ideogram46_t2i.py) · [`zimage_t2i.py`](examples/zimage_t2i.py) · [`fibo2_t2i.py`](examples/fibo2_t2i.py) · [`fibo2_edit_turbo.py`](examples/fibo2_edit_turbo.py) · [`custom_multi_stage.py`](examples/custom_multi_stage.py) · [`12_http_fastapi_server.py`](examples/12_http_fastapi_server.py)

</details>

---

## 网络、离线策略与用户条款

> **核心结论 —— 官方格式 100% 全离线，QuantFunc INT4 仅首次加载缓存一次 metadata：**
> 零遥测、零后台心跳、绝不上传提示词或生成媒体。

<table width="100%">
  <thead>
    <tr>
      <th align="left" width="270">使用场景</th>
      <th align="left" width="200">网络行为</th>
      <th align="left" width="530">详细说明</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left"><b>官方 <code>INT8 ConvRot</code> / <code>A8W4</code> / <code>NVFP4</code> 模型</b></td>
      <td align="left"><b>100% 全离线</b></td>
      <td align="left">运行期零网络请求、无需 API Key、无需下载 metadata。</td>
    </tr>
    <tr>
      <td align="left"><b>QuantFunc <code>INT4</code> 系列模型</b></td>
      <td align="left"><b>仅首次加载联网一次</b></td>
      <td align="left">首次加载一次性 HTTPS 缓存 metadata；后续全程 100% 离线、零心跳。</td>
    </tr>
    <tr>
      <td align="left"><b>引擎手动安装 / 更新</b></td>
      <td align="left">仅显式 CLI 执行（HTTPS + SHA-256）</td>
      <td align="left"><code>import quantfunc</code>、<code>load_lib()</code> 与 <code>from_pretrained()</code> 零自动拉取；手动运行 <code>quantfunc update</code> 更新（<code>QF_AUTO_UPDATE=0</code> 保留为废弃兼容 no-op，可用 <code>QF_NATIVE_SO_PATH</code> 覆写）。</td>
    </tr>
  </tbody>
</table>

完整网络与离线策略：[`docs/NETWORK.md`](docs/NETWORK.md) · SDK 源码：**Apache-2.0**（[`LICENSE`](LICENSE)） · 原生引擎：[使用条款](https://www.quantfunc.com/terms) · [隐私政策](https://www.quantfunc.com/privacy) · 安全说明：[`SECURITY.md`](SECURITY.md) · Agent 技能文档：[`skills/quantfunc/SKILL.md`](skills/quantfunc/SKILL.md)

### 第三方模型许可与非关联声明

- **仅提供本地推理与加速代码，不分发受限权重：** 本 SDK 仅提供本地推理与 CUDA 加速接口代码，**不包含、不托管亦不分发**任何受限第三方模型权重。
- **上游模型许可义务（特别提示 Ideogram 4.6 dev）：** 第三方模型权重（包括但不限于 **Ideogram 4.6 dev**、**FLUX.2**、**FLUX.3**、**Qwen-Image / Qwen-Image-Edit**、**Wan 2.2**、**MiniMax-H3**、**FIBO 2.0**、**Z-Image** 与 **LTX-2.5** 等）须由用户按各自上游官方许可自行获取与遵守；特别提示 **Ideogram 4.6 dev** 权重受 **`Ideogram 4.6 Non-Commercial License`（Ideogram 4.6 非商业许可协议）** 约束，商业用途须另行获得 **Ideogram AI, Inc.** 授权。
- **非关联声明（Non-Affiliation）：** 本 SDK 及 QuantFunc 与上述任何第三方模型提供方（包括 **Ideogram AI, Inc.**）均无隶属、背书或赞助关系。所有第三方产品名、模型名与商标均归各自权利人所有。

---

## 最近更新

完整双语更新历史见 [`CHANGELOG.md`](CHANGELOG.md)。

### SDK 0.1.8 · Engine 0.0.27

- **13 大模型家族（全四代 SM 实测）、独立 FaceRefine V4、通用 `QuantFuncVAE`、音频 `refs_speedup`、双 Transformer 协作让权与 `quantfunc update` 手动更新（`0.1.8`）：** 新增 7 大模型系列（**Qwen-Image 60L**、**Wan 2.2** [A14B 与 TI2V 5B]、**FLUX.2** [Klein 4B/9B 与 Dev 32B]、**FLUX.3 Image**、**Ideogram 4.6 dev**、**Z-Image** [Turbo/Base/Omni] 与 **FIBO 2.0**）并补齐全 **SM75/SM86/SM89/SM120** 对比 Stock ComfyUI 端到端真机实测（最高 **`11.30×`**）、通用 2D/3D Conv-ResNet VAE **`QuantFuncVAE` / `load_vae(...)`**（内置对齐 H3 的空间/时间稀疏与 4D/5D `int8_tensorwise` 转换及 `--verify`）、模型无关原生 **`quantfunc.enhance`** 独立人脸/区域精修（`detect_face_tracks` / `refine_regions`，含硬切分镜隔离、自适应降噪、身份自锚定、精修期稠密 `int8` 注意力隔离与 4 档显存自适应时域分块，覆盖全 14 条管线）、将一键 `refs_speedup` 扩至全量 **10** 款参考模型并新增音频参考选择（`AudioSelectConfig`、`NativeAudioCodecProvider`）、新增双 Transformer 切换让权（`keep_host_backup`、`peer_handoff_context`、分模型相对游标），并彻底移除后台自动更新，改为 `quantfunc update` 显式手动更新（内置 Anti-SSRF、`--allow-private-mirror` 与 `--upgrade-pkg`）。

### SDK 0.1.7 · Engine 0.0.26

- **一键参考图加速 `refs_speedup` 与条件 Token 选择（`0.1.7`）：** 在 MiniMax-H3、MiniMax-H3-Image、Qwen-Image-2.1、MOSS-Image 及 `ServingPipeline` / HTTP 服务全面支持 `refs_speedup=True`、`ConditionSelectConfig`、`build_refs_speedup_config`、`resolve_refs_speedup_schedule` 与 CLI `--refs-speedup` / `--split-step`（`<= 5` 步 MiniMax-H3 两阶段默认 `split_step=1`）；导出 `set_load_progress_callback` / `has_load_progress_callback_api`；新增分域 LoRA、`rank > 512` 支持与文件名优先的 `ref2v_` 主干预检，全面对齐 `Engine 0.0.26` 原生 4-bit 与量化运行时增强。

### SDK 0.1.6 · Engine 0.0.25

- **ConvRot INT8 权重检查与转换（`0.1.6`）：** 新增 `quantfunc convert-checkpoint`（别名 `convert-int8` 及 `python3 -m quantfunc.core.checkpoint_convert`），支持零 `torch` 依赖的 `--inspect` 快速体检，并将 BF16/FP16/FP32 浮点、FP8（5 种 scale 布局）与社区/裸 INT8 safetensors 权重安全转换为 QuantFunc Canonical ConvRot-256 INT8 格式（覆盖 8 大模型家族，含原子写入、头自检与可选 `--verify` 数值验算），详见 [`docs/checkpoint-convert.md`](docs/checkpoint-convert.md)；直接复用 Engine `0.0.25`。

### SDK 0.1.5 · Engine 0.0.25

- **VAE 极速按需加载（`0.1.5`）：** `QuantFuncMiniMaxH3VideoVAE` 与 MiniMax-H3 管线默认按需加载（`1.85–4.85 GiB` 真实权重冷加载 **`9.75–163.66 ms`**，解码前 **`0 B`** 显存），参考图编码按需读权重更省 CPU 内存，卸载后显存彻底归零且重载完全一致，并加固多卡并发切换与默认关闭 `pinned_memory`（`False`）；直接复用 Engine `0.0.25`。

### SDK 0.1.4 · Engine 0.0.25

- **新增两大图像模型（`100% 离线、无需 API Key`）：** 新增 **MOSS-Image**（`load_moss_image_pipeline`，SM89 对比 Stock ComfyUI `1.20×`/`1.29×`）与 **MiniMax-H3-Image**（`load_minimax_h3_image_pipeline`，SM89 `1.11×`/`1.24×`），同步提供 CLI `render`/`serve` 支持与示例（[`moss_image_t2i.py`](examples/moss_image_t2i.py)、[`minimax_h3_image_t2i.py`](examples/minimax_h3_image_t2i.py)）。
- **高速 MiniMax-H3 视频与图像 VAE（`QuantFuncMiniMaxH3VideoVAE`）：** 一行 `vae_path=...` 接入全四代消费级 GPU：轻量视频 VAE 提速 **`1.31×–6.24×`**（`52.47–54.83 dB` PSNR），标准视频 VAE 提速 **`1.07×–1.33×`** 且峰值显存降低 **`1.95×–2.15×`**（`52.72–55.75 dB` PSNR），图像 VAE 峰值显存降低 **`14.4%–19.0%`**（`54.77–71.5 dB` PSNR），卸载后显存彻底释放。
- **6 GB+ 低显存与快速取消：** MiniMax-H3 `INT8` + LoRA + 原生视频 VAE 在 **`5.5 GiB`** 可用显存下零 OOM，RTX 5060 Ti 8 GB **`11/11`** 工作流通过；新增 `preflight_lora` 兼容性预检与约 **`0.27 s`** 中途取消（`CancelledError`）。
- **音频质量提升与安装加固：** 默认 `auto` 模式下 LTX-2.5 人声误差降低 **`65.6%`**（SM89）、**`30.1%`**（SM120）、**`28.7%`**（SM75），生成速度持平；改进 Linux & Windows CUDA 环境自动识别。
- **ComfyUI 特性对齐与在线服务：** 新增两阶段高清放大（`MiniMaxH3NeuralLatentUpscaler`）、6–10 步灵活调度、原生 `H.264 + AAC` MP4 导出（`export_av_mp4`）、`quantfunc serve`/`render`/`auth clear-key`、[`docs/NETWORK.md`](docs/NETWORK.md) 与 [`skills/quantfunc/SKILL.md`](skills/quantfunc/SKILL.md)。

### SDK 0.1.3 · Engine 0.0.24

- 全自动识别并原生四代 GPU 支持 ComfyUI 官方 `INT8 ConvRot`、`A8W4`（混合与非对称）与 SM120 `NVFP4`，覆盖 4 大模型系列（对比 Stock ComfyUI **`1.09×–4.26×`**、对比 Diffusers **`1.50×–2.86×`**、最高省 **`11.0 GiB`** 显存），**全程 100% 离线、无需 API Key**；通过 **6 GB+ 低显存流式实测**（`2.19–3.61 GiB`），新增中文文档 [`README_zh.md`](README_zh.md) 与 [`SECURITY.md`](SECURITY.md)。

---

## 社区与交流

[官网](https://www.quantfunc.com/) · [SDK 文档](https://www.quantfunc.com/docs/python-sdk) · [评测方法](https://www.quantfunc.com/methodology) · [ComfyUI 文档](https://www.quantfunc.com/docs/comfyui) · [使用条款](https://www.quantfunc.com/terms) · [隐私政策](https://www.quantfunc.com/privacy) · [Hugging Face](https://huggingface.co/QuantFunc) · [ModelScope](https://www.modelscope.cn/profile/QuantFunc) · [Discord](https://discord.gg/jCp9TpFWcn) · [ComfyUI 插件](https://github.com/QuantFunc/ComfyUI-QuantFunc)

<div align="center" id="wechat">
  <img src="https://raw.githubusercontent.com/QuantFunc/ComfyUI-QuantFunc/main/assets/WeChat.jpg" width="220" alt="微信群">
</div>
