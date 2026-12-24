"""MiniMax-H3 VAE Python encoder/decoder modules and tile/compute helpers."""

from __future__ import annotations

import ctypes
import json
import logging
import math
import operator
import os
import re
import stat
import sys
import threading
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from quantfunc.core.quant_ops import (
    DEFAULT_MAX_TILE_BATCH,
    Int8ConvRotLinear,
    QuantLinearMeta,
    ShiftedWindow3DPlan,
    build_nd_rope_table,
    build_periodic_3d_rope_for_grid,
    build_shifted_window_3d_plan,
    can_use_kitchen_conv3d_ndhwc,
    compute_vram_budget,
    fused_fp16_conv3d,
    fused_group_norm_silu_pad3d,
    fused_int8_attention,
    fused_rms_rope_split_half,
    linear_with_fused_act,
    next_oom_spatial_tile,
    next_oom_temporal_chunk,
    plan_ffn_chunk_rows,
    plan_temporal_chunk,
    plan_tile_batch,
    query_device_memory,
    run_with_oom_backoff,
)
from quantfunc.native.errors import UnsupportedError
from . import header_probe as _hp


def _build_encoder_state_dict(
    enc: nn.Module,
    get_tensor_fn: Callable[[str], torch.Tensor],
    available_keys: set[str],
    path_desc: Any,
    compute_dtype: torch.dtype,
) -> dict[str, torch.Tensor]:
    """Validate and prepare finite 5D EncoderFCN3D parameters without silent shape truncation."""
    enc_sd: dict[str, torch.Tensor] = {}
    for pname, param in enc.named_parameters():
        full_k = f"encoder.{pname}"
        if full_k not in available_keys:
            raise ValueError(f"Missing encoder parameter {full_k!r} in {path_desc!r}")
        t = get_tensor_fn(full_k)
        if not torch.isfinite(t.float()).all():
            raise ValueError(f"Checkpoint tensor {full_k!r} contains non-finite values")
        if t.ndim == 4 and param.ndim == 5 and int(param.shape[2]) == 1:
            t = t.unsqueeze(2)
        if tuple(t.shape) != tuple(param.shape):
            raise ValueError(
                f"Encoder parameter {full_k!r} shape {tuple(t.shape)} does not match "
                f"expected 5D EncoderFCN3D shape {tuple(param.shape)}"
            )
        enc_sd[pname] = t.to(dtype=compute_dtype)
    return enc_sd

class CausalConv3d(nn.Conv3d):
    """3D causal convolution: reflect spatial padding, front-only zero temporal padding."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int, int],
        stride: int | tuple[int, int, int] = 1,
        padding: int | tuple[int, int, int] = 0,
    ) -> None:
        super().__init__(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=0)
        self.causal_padding: tuple[int, int, int] = (
            (padding, padding, padding) if isinstance(padding, int) else tuple(padding)
        )

    def forward(
        self,
        x: torch.Tensor,
        pre_norm: nn.GroupNorm | None = None,
        spatial_pad: tuple[int, int, int, int] | None = None,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor:
        pad_t, pad_h, pad_w = self.causal_padding
        if spatial_pad is None:
            spatial_pad = (pad_w, pad_w, pad_h, pad_h)
        front = 0 if x.shape[2] == 1 else pad_t * 2

        ndhwc = can_use_kitchen_conv3d_ndhwc(x)
        used_kitchen_ndhwc = False
        if pre_norm is not None or front or any(spatial_pad):
            fused = fused_group_norm_silu_pad3d(x, pre_norm, spatial_pad, front) if ndhwc else None
            if fused is not None:
                x = fused
                used_kitchen_ndhwc = True
            else:
                if pre_norm is not None:
                    x = F.silu(pre_norm(x), inplace=True)
                if any(spatial_pad):
                    pl, pr, pt_s, pb = spatial_pad
                    pad_mode = (
                        "reflect"
                        if (x.shape[-1] > max(pl, pr) and x.shape[-2] > max(pt_s, pb))
                        else "replicate"
                    )
                    x = F.pad(x, (*spatial_pad, 0, 0), mode=pad_mode)
                if front:
                    x = F.pad(x, (0, 0, 0, 0, front, 0), mode="constant")
        else:
            used_kitchen_ndhwc = ndhwc

        w = self.weight.to(device=x.device, dtype=x.dtype)
        b = None if self.bias is None else self.bias.to(device=x.device, dtype=x.dtype)

        if x.shape[2] == 1 and pad_t:
            # Single-frame causal zero front-padding reduces to the final temporal kernel tap.
            w_t = w[:, :, -1:, :, :]
            out = F.conv3d(x, w_t, b, self.stride, self.padding, self.dilation, self.groups)
        elif used_kitchen_ndhwc:
            w_cl = w.contiguous(memory_format=torch.channels_last_3d)
            res_dev = None if residual is None else residual.to(device=x.device, dtype=x.dtype)
            out_fused = fused_fp16_conv3d(x, w_cl, b, res_dev, self.stride)
            if out_fused is not None:
                return out_fused
            out = F.conv3d(x, w_cl, b, self.stride, self.padding, self.dilation, self.groups)
        else:
            out = F.conv3d(x, w, b, self.stride, self.padding, self.dilation, self.groups)

        if residual is not None:
            out = out + residual.to(device=out.device, dtype=out.dtype)
        return out

class TemporalIsolatedGroupNorm(nn.GroupNorm):
    """Per-frame GroupNorm computing channel-group statistics independently per temporal frame."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 5:
            b, c, t, h, w = x.shape
            x_2d = x.permute(0, 2, 1, 3, 4).contiguous().view(b * t, c, 1, h, w)
            w_p = None if self.weight is None else self.weight.to(device=x.device, dtype=x.dtype)
            b_p = None if self.bias is None else self.bias.to(device=x.device, dtype=x.dtype)
            y = F.group_norm(x_2d, self.num_groups, w_p, b_p, self.eps)
            return y.view(b, t, c, h, w).permute(0, 2, 1, 3, 4).contiguous()
        return super().forward(x)

def _group_norm_3d(num_channels: int) -> TemporalIsolatedGroupNorm:
    if num_channels >= _hp._DEFAULT_ENCODER_GN_GROUPS and (num_channels % _hp._DEFAULT_ENCODER_GN_GROUPS) == 0:
        groups = _hp._DEFAULT_ENCODER_GN_GROUPS
    elif num_channels >= 2:
        groups = max(1, math.gcd(_hp._DEFAULT_ENCODER_GN_GROUPS, num_channels // 2))
    else:
        groups = 1
    return TemporalIsolatedGroupNorm(
        num_groups=groups,
        num_channels=num_channels,
        eps=1e-6,
        affine=True,
    )

class _Downsample3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, time_stride: int = 1, space_stride: int = 2) -> None:
        super().__init__()
        self.space_stride = space_stride
        self.conv = CausalConv3d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=(1, 0, 0),
            stride=(time_stride, space_stride, space_stride),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.space_stride == 2:
            return self.conv(x, spatial_pad=(0, 1, 0, 1))
        return self.conv(x)

class _ResnetBlock3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int | None = None) -> None:
        super().__init__()
        self.in_channels = in_channels
        out_c = in_channels if out_channels is None else out_channels
        self.out_channels = out_c
        self.norm1 = _group_norm_3d(in_channels)
        self.norm2 = _group_norm_3d(out_c)
        self.conv1 = CausalConv3d(in_channels, out_c, kernel_size=3, padding=1)
        self.conv2 = CausalConv3d(out_c, out_c, kernel_size=3, padding=1)
        if in_channels != out_c:
            self.nin_shortcut: CausalConv3d | None = CausalConv3d(in_channels, out_c, kernel_size=1)
        else:
            self.nin_shortcut = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x, pre_norm=self.norm1)
        if self.nin_shortcut is not None:
            x = self.nin_shortcut(x)
        return self.conv2(h, pre_norm=self.norm2, residual=x)

class EncoderFCN3D(nn.Module):
    """Standalone pure-PyTorch 3D causal CNN encoder (optional ``comfy_kitchen`` acceleration)."""

    def __init__(
        self,
        ch: int = _hp._DEFAULT_ENCODER_CH,
        ch_mult: Sequence[int] = _hp._DEFAULT_ENCODER_CH_MULT,
        space_down: Sequence[int] = _hp._DEFAULT_ENCODER_SPACE_DOWN,
        time_down: Sequence[int] = _hp._DEFAULT_ENCODER_TIME_DOWN,
        num_res_blocks: int | Sequence[int] = _hp._DEFAULT_ENCODER_NUM_RES_BLOCKS,
        in_channels: int = 3,
        z_channels: int = 24,
        double_z: bool = True,
    ) -> None:
        super().__init__()
        self.num_levels = len(ch_mult)
        if isinstance(num_res_blocks, int):
            res_per_level = [num_res_blocks] * self.num_levels
        else:
            res_per_level = [int(v) for v in num_res_blocks]
        self.num_res_blocks = res_per_level

        block_mid = [ch * int(ch_mult[i]) for i in range(self.num_levels)]
        block_in = [block_mid[0]] + block_mid[:-1]
        block_out = block_mid

        self.conv_in = CausalConv3d(in_channels, block_in[0], kernel_size=3, padding=1)
        self.down = nn.ModuleList()
        for i_level in range(self.num_levels):
            down = nn.Module()
            down.block = nn.ModuleList()
            for i in range(res_per_level[i_level]):
                down.block.append(
                    _ResnetBlock3D(
                        in_channels=block_in[i_level] if i == 0 else block_mid[i_level],
                        out_channels=block_mid[i_level],
                    )
                )
            if int(space_down[i_level]) * int(time_down[i_level]) > 1:
                down.downsample = _Downsample3D(
                    block_mid[i_level],
                    block_out[i_level],
                    time_stride=int(time_down[i_level]),
                    space_stride=int(space_down[i_level]),
                )
            self.down.append(down)

        self.norm_out = _group_norm_3d(block_out[-1])
        self.conv_out = CausalConv3d(
            block_out[-1],
            2 * z_channels if double_z else z_channels,
            kernel_size=3,
            padding=1,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv_in(x)
        for i_level in range(self.num_levels):
            level_mod = self.down[i_level]
            for blk in level_mod.block:
                h = blk(h)
            if hasattr(level_mod, "downsample"):
                h = level_mod.downsample(h)
        return self.conv_out(h, pre_norm=self.norm_out)

def _make_linear_layer(
    in_features: int,
    out_features: int,
    *,
    has_bias: bool,
    qmeta: QuantLinearMeta | None,
) -> nn.Module:
    if qmeta is not None:
        return Int8ConvRotLinear(
            in_features,
            out_features,
            bias=has_bias,
            convrot=qmeta.convrot,
            convrot_groupsize=qmeta.convrot_groupsize,
        )
    return nn.Linear(in_features, out_features, bias=has_bias)

class _H3AttentionModule(nn.Module):
    def __init__(
        self,
        heads: int,
        dim_head: int,
        *,
        qkv_meta: QuantLinearMeta | None,
        out_meta: QuantLinearMeta | None,
        qkv_bias: bool = True,
        out_bias: bool = True,
        eps: float = _hp._DEFAULT_EPS,
    ) -> None:
        super().__init__()
        self.heads = heads
        self.dim_head = dim_head
        self.eps = eps
        dim = heads * dim_head
        self.register_buffer("qk_norm_scale", torch.ones(dim_head, dtype=torch.float32), persistent=False)
        self.to_qkv = _make_linear_layer(dim, 3 * dim, has_bias=qkv_bias, qmeta=qkv_meta)
        self.to_out = _make_linear_layer(dim, dim, has_bias=out_bias, qmeta=out_meta)

class _H3FeedForwardModule(nn.Module):
    def __init__(
        self,
        dim: int,
        ffn_dim: int,
        *,
        w1_meta: QuantLinearMeta | None,
        w2_meta: QuantLinearMeta | None,
        w1_bias: bool = True,
        w2_bias: bool = True,
    ) -> None:
        super().__init__()
        self.w1 = _make_linear_layer(dim, 2 * ffn_dim, has_bias=w1_bias, qmeta=w1_meta)
        self.w2 = _make_linear_layer(ffn_dim, dim, has_bias=w2_bias, qmeta=w2_meta)

class _AffineRmsNorm(nn.Module):
    """Per-token affine rms_norm using ``F.rms_norm``."""

    def __init__(self, dim: int, eps: float = _hp._DEFAULT_EPS) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(
            x,
            (self.dim,),
            weight=self.weight.to(device=x.device, dtype=x.dtype),
            eps=self.eps,
        )

class _H3DecoderBlock(nn.Module):
    def __init__(
        self,
        heads: int,
        dim_head: int,
        ffn_dim: int,
        *,
        layer_metas: Mapping[str, QuantLinearMeta | None],
        layer_biases: Mapping[str, bool],
        eps: float = _hp._DEFAULT_EPS,
    ) -> None:
        super().__init__()
        dim = heads * dim_head
        self.norm1 = _AffineRmsNorm(dim, eps=eps)
        self.attn = _H3AttentionModule(
            heads=heads,
            dim_head=dim_head,
            qkv_meta=layer_metas.get("attn.to_qkv"),
            out_meta=layer_metas.get("attn.to_out"),
            qkv_bias=layer_biases.get("attn.to_qkv", True),
            out_bias=layer_biases.get("attn.to_out", True),
            eps=eps,
        )
        self.scale1 = nn.Parameter(torch.ones(dim))
        self.norm2 = _AffineRmsNorm(dim, eps=eps)
        self.ff = _H3FeedForwardModule(
            dim=dim,
            ffn_dim=ffn_dim,
            w1_meta=layer_metas.get("ff.w1"),
            w2_meta=layer_metas.get("ff.w2"),
            w1_bias=layer_biases.get("ff.w1", True),
            w2_bias=layer_biases.get("ff.w2", True),
        )
        self.scale2 = nn.Parameter(torch.ones(dim))

def _create_token_ids(
    patch_dims: Sequence[int],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    coords_list = []
    for dim_size in patch_dims:
        coords = torch.arange(0.5, float(dim_size), dtype=dtype, device=device)
        coords = (coords / float(dim_size)) * 2.0 - 1.0
        coords_list.append(coords)
    grid = torch.stack(torch.meshgrid(*coords_list, indexing="ij"), dim=-1)
    return grid.flatten(0, len(patch_dims) - 1).unsqueeze(0)

def _blend_along_dim(a: torch.Tensor, b: torch.Tensor, blend_extent: int, dim: int) -> torch.Tensor:
    """Linear overlap feathering along ``dim`` (caller guarantees ``blend_extent > 0``)."""
    extent = min(a.shape[dim], b.shape[dim], blend_extent)
    if extent <= 0:
        return b
    positions = torch.arange(extent, device=b.device, dtype=b.dtype)
    weight_a = 1.0 - positions / float(extent)
    weight_b = positions / float(extent)

    shape = [1] * a.ndim
    shape[dim] = extent
    weight_a = weight_a.view(shape)
    weight_b = weight_b.view(shape)

    slice_a: list[slice] = [slice(None)] * a.ndim
    slice_a[dim] = slice(-extent, None)
    slice_b: list[slice] = [slice(None)] * b.ndim
    slice_b[dim] = slice(0, extent)

    blended = a[tuple(slice_a)] * weight_a + b[tuple(slice_b)] * weight_b
    if extent < b.shape[dim]:
        slice_b_rest: list[slice] = [slice(None)] * b.ndim
        slice_b_rest[dim] = slice(extent, None)
        return torch.cat((blended, b[tuple(slice_b_rest)]), dim=dim)
    return blended

def _stitch_2d_tiles(
    decoded_grid: Sequence[Sequence[torch.Tensor]],
    y_idx: Sequence[int],
    y_len: Sequence[int],
    y_overlap: Sequence[int],
    x_idx: Sequence[int],
    x_len: Sequence[int],
    x_overlap: Sequence[int],
    height: int,
    width: int,
) -> torch.Tensor:
    """Stitch a 2D grid of decoded tiles onto a canvas; safely handles ``overlap == 0``."""
    canvas: torch.Tensor | None = None
    strip: torch.Tensor | None = None
    out_y = 0
    num_rows = len(y_idx)
    num_cols = len(x_idx)

    for i in range(num_rows):
        new_strip: torch.Tensor | None = None
        left_tail: torch.Tensor | None = None
        out_x = 0
        row_h = 0
        for j in range(num_cols):
            tile = decoded_grid[i][j]
            if i > 0:
                ov_up = y_overlap[i - 1]
                if ov_up > 0 and strip is not None:
                    tile = _blend_along_dim(
                        strip[..., :, x_idx[j] : x_idx[j] + x_len[j]],
                        tile,
                        ov_up,
                        dim=-2,
                    )
            if j > 0:
                ov_left = x_overlap[j - 1]
                if ov_left > 0 and left_tail is not None:
                    tile = _blend_along_dim(left_tail, tile, ov_left, dim=-1)

            if j < num_cols - 1:
                ov_right = x_overlap[j]
                if ov_right > 0:
                    left_tail = tile[..., :, -ov_right:].clone()
                    tile = tile[..., :, :-ov_right]
                else:
                    left_tail = None
            else:
                left_tail = None

            if canvas is None:
                canvas = torch.empty(
                    (*tile.shape[:-2], height, width),
                    dtype=tile.dtype,
                    device=tile.device,
                )

            if i < num_rows - 1:
                ov_down = y_overlap[i]
                if ov_down > 0:
                    if new_strip is None:
                        new_strip = torch.empty(
                            (*tile.shape[:-2], ov_down, width),
                            dtype=tile.dtype,
                            device=tile.device,
                        )
                    new_strip[..., :, out_x : out_x + tile.shape[-1]] = tile[..., -ov_down:, :]
                    tile = tile[..., :-ov_down, :]

            canvas[..., out_y : out_y + tile.shape[-2], out_x : out_x + tile.shape[-1]].copy_(tile)
            row_h = tile.shape[-2]
            out_x += tile.shape[-1]
        strip = new_strip
        out_y += row_h

    assert canvas is not None
    return canvas

def resolve_vae_compute_dtype(
    dtype: torch.dtype | str | None,
    device: torch.device | str,
) -> torch.dtype:
    """Resolve target VAE dtype for ``device`` (``auto`` -> fp16 on CUDA, fp32 on CPU).

    Explicit ``fp16``/``torch.float16`` on CPU is permitted at load time to support
    the standard ``from_pretrained(..., torch_dtype=torch.float16).to("cuda")``
    idiom; execution on CPU in ``float16`` is rejected fail-closed at runtime.
    """
    dev = torch.device(device)
    if dtype is None or (isinstance(dtype, str) and dtype.strip().lower() == "auto"):
        return torch.float16 if dev.type == "cuda" else torch.float32

    if isinstance(dtype, str):
        key = dtype.strip().lower()
        mapping = {
            "fp16": torch.float16,
            "float16": torch.float16,
            "half": torch.float16,
            "bf16": torch.bfloat16,
            "bfloat16": torch.bfloat16,
            "fp32": torch.float32,
            "float32": torch.float32,
            "float": torch.float32,
        }
        resolved = mapping.get(key)
        if resolved is None:
            raise ValueError(
                f"Unsupported dtype {dtype!r}; expected 'auto', 'fp16', 'bf16', or 'fp32'"
            )
    elif isinstance(dtype, torch.dtype):
        if dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError(f"Unsupported torch_dtype {dtype!r}; expected float16, bfloat16, or float32")
        resolved = dtype
    else:
        raise ValueError(f"Unsupported dtype specification {dtype!r}")

    return resolved

class _H3DecoderCore(nn.Module):
    """Unified lightweight (shifted-window + global) and standard full-attention VAE decoder backbone."""

    def __init__(
        self,
        info: H3VAECheckpointInfo,
        *,
        has_x_emb_bias: bool = True,
        has_norm_out_bias: bool = True,
        has_proj_out_bias: bool = True,
        block_biases: Sequence[Mapping[str, bool]] | None = None,
        eps: float = _hp._DEFAULT_EPS,
    ) -> None:
        super().__init__()
        self.arch = info.arch
        self.num_layers = info.num_layers
        self.dim = info.dim
        self.ffn_dim = info.ffn_dim
        self.heads = info.heads
        self.dim_head = info.dim_head
        self.rot_dim = info.rot_dim
        self.rope_theta = info.rope_theta
        self.patch_size = info.vae_ratio
        self.patch_size_t = info.vae_ratio_t
        self.out_channels = info.out_channels
        self.register_count = info.register_count
        self.globals_per_block = info.register_count + 1
        self.time_block = 1 if info.vae_ratio_t == 1 else _hp._DEFAULT_SOL_TIME_BLOCK
        self.window_size = _hp._DEFAULT_SOL_WINDOW
        self.time_shift = _hp._DEFAULT_SOL_TIME_SHIFT
        self.space_shift = _hp._DEFAULT_SOL_SPACE_SHIFT
        self.token_drop = 0 if info.vae_ratio_t == 1 else info.token_drop
        self.eps = eps
        self._proj_out_keep_fp32: bool = False

        self.x_embedder = nn.Linear(info.latent_channels, info.dim, bias=has_x_emb_bias)
        if info.register_count > 0:
            self.register_tokens: nn.Parameter | None = nn.Parameter(
                torch.zeros(1, info.register_count, info.dim)
            )
        else:
            self.register_parameter("register_tokens", None)

        blocks_list: list[nn.Module] = []
        for i in range(info.num_layers):
            b_prefix = f"{info.block_prefix}{i}."
            metas = {s: info.layer_quant.get(f"{b_prefix}{s}") for s in _hp._BLOCK_LINEAR_SUFFIXES}
            biases = (
                block_biases[i]
                if block_biases is not None
                else {s: True for s in _hp._BLOCK_LINEAR_SUFFIXES}
            )
            blocks_list.append(
                _H3DecoderBlock(
                    heads=info.heads,
                    dim_head=info.dim_head,
                    ffn_dim=info.ffn_dim,
                    layer_metas=metas,
                    layer_biases=biases,
                    eps=eps,
                )
            )
        self.blocks = nn.ModuleList(blocks_list)
        self.norm_out = nn.LayerNorm(info.dim, eps=eps, elementwise_affine=True)
        if not has_norm_out_bias:
            self.norm_out.bias = None  # type: ignore[assignment]
        out_proj_dim = info.out_channels * info.vae_ratio_t * info.vae_ratio * info.vae_ratio
        self.proj_out = nn.Linear(info.dim, out_proj_dim, bias=has_proj_out_bias)
        self._sol_geom_cache: OrderedDict[
            tuple[int, int, int, int, str],
            tuple[
                ShiftedWindow3DPlan,
                tuple[list[tuple[int, int, int, torch.Tensor, torch.Tensor]], ...],
                list[tuple[int, int, int, torch.Tensor, torch.Tensor]],
            ],
        ] = OrderedDict()

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True) -> _H3DecoderCore:
        probe_f32 = fn(torch.empty(0, dtype=torch.float32, device=self.x_embedder.weight.device))
        probe_f16 = fn(torch.empty(0, dtype=torch.float16, device=self.x_embedder.weight.device))
        target_device = probe_f32.device
        dtype_cast = probe_f32.dtype == probe_f16.dtype
        target_dtype = probe_f32.dtype if dtype_cast else None

        if target_dtype == torch.float16 and self.proj_out.weight.numel() > 0:
            max_abs = float(self.proj_out.weight.detach().float().abs().max().item())
            if self.arch in _hp._IMAGE_VAE_ARCHES or max_abs > _hp._DEFAULT_PROJ_OUT_FP16_MAX:
                self._proj_out_keep_fp32 = True

        if recurse:
            for name, module in self.named_children():
                if name == "proj_out" and self._proj_out_keep_fp32 and target_dtype == torch.float16:
                    module._apply(lambda t: t.to(device=target_device, dtype=torch.float32))
                else:
                    module._apply(fn)

        if self.register_tokens is not None:
            with torch.no_grad():
                rt_new = fn(self.register_tokens.detach())
            self.register_tokens = nn.Parameter(
                rt_new.detach(), requires_grad=self.register_tokens.requires_grad
            )

        self._sol_geom_cache.clear()
        return self

    def _get_sol_plan_on_device(
        self,
        t_len: int,
        h_len: int,
        w_len: int,
        t_global_offset: int,
        device: torch.device,
    ) -> tuple[
        ShiftedWindow3DPlan,
        tuple[list[tuple[int, int, int, torch.Tensor, torch.Tensor]], ...],
        list[tuple[int, int, int, torch.Tensor, torch.Tensor]],
    ]:
        cache_key = (t_len, h_len, w_len, t_global_offset, str(device))
        cached = self._sol_geom_cache.get(cache_key)
        if cached is not None:
            self._sol_geom_cache.move_to_end(cache_key)
            return cached

        plan = build_shifted_window_3d_plan(
            t_len,
            h_len,
            w_len,
            t_global_offset=t_global_offset,
            time_block=self.time_block,
            window_h=self.window_size,
            window_w=self.window_size,
            time_shift=self.time_shift,
            space_shift=self.space_shift,
            globals_per_block=self.globals_per_block,
            patch_t=self.patch_size_t,
            drop_first_frame_patches=self.token_drop,
        )

        local_dev: list[list[tuple[int, int, int, torch.Tensor, torch.Tensor]]] = []
        for parity in (0, 1):
            plist = [
                (
                    bk.query_length,
                    bk.key_length,
                    bk.sequences,
                    torch.tensor(bk.q_rows, device=device, dtype=torch.long),
                    torch.tensor(bk.k_rows, device=device, dtype=torch.long),
                )
                for bk in plan.local_buckets[parity]
            ]
            local_dev.append(plist)
        global_dev = [
            (
                bk.query_length,
                bk.key_length,
                bk.sequences,
                torch.tensor(bk.q_rows, device=device, dtype=torch.long),
                torch.tensor(bk.k_rows, device=device, dtype=torch.long),
            )
            for bk in plan.global_buckets
        ]
        result = (plan, (local_dev[0], local_dev[1]), global_dev)
        self._sol_geom_cache[cache_key] = result
        while len(self._sol_geom_cache) > _hp._GEOM_CACHE_MAX_ENTRIES:
            self._sol_geom_cache.popitem(last=False)
        return result

    def _run_norm_and_proj_out(self, h: torch.Tensor) -> torch.Tensor:
        out_dt = h.dtype
        h_norm = F.layer_norm(
            h.float(),
            (self.dim,),
            weight=self.norm_out.weight.to(device=h.device, dtype=torch.float32),
            bias=(
                None
                if self.norm_out.bias is None
                else self.norm_out.bias.to(device=h.device, dtype=torch.float32)
            ),
            eps=self.norm_out.eps,
        )
        if self._proj_out_keep_fp32:
            w_p = self.proj_out.weight.to(device=h.device, dtype=torch.float32)
            b_p = None if self.proj_out.bias is None else self.proj_out.bias.to(device=h.device, dtype=torch.float32)
            return F.linear(h_norm, w_p, b_p).to(dtype=out_dt)
        w_dt = self.proj_out.weight.dtype
        w_p = self.proj_out.weight.to(device=h.device)
        b_p = None if self.proj_out.bias is None else self.proj_out.bias.to(device=h.device, dtype=w_dt)
        return F.linear(h_norm.to(dtype=w_dt), w_p, b_p).to(dtype=out_dt)

    def _unpatchify(self, tokens: torch.Tensor, t_len: int, h_len: int, w_len: int) -> torch.Tensor:
        b = tokens.shape[0]
        out = tokens.view(
            b,
            t_len,
            h_len,
            w_len,
            self.out_channels,
            self.patch_size_t,
            self.patch_size,
            self.patch_size,
        )
        out = out.permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous()
        return out.reshape(
            b,
            self.out_channels,
            t_len * self.patch_size_t,
            h_len * self.patch_size,
            w_len * self.patch_size,
        )

    def forward_sol(
        self,
        z_sub: torch.Tensor,
        *,
        t_global_offset: int,
        attention_mode: str,
        budget_bytes: int,
        ffn_chunk_rows_override: int | None = None,
        emit_t_len: int | None = None,
    ) -> torch.Tensor:
        """Execute lightweight shifted-window + global transformer forward on latent subclip."""
        b, _, t_len, h_len, w_len = z_sub.shape
        device = z_sub.device
        compute_dt = self.x_embedder.weight.dtype

        z_flat = z_sub.flatten(2).transpose(1, 2).to(dtype=compute_dt)
        h_pix = self.x_embedder(z_flat)  # [B, N, D]
        plan, local_dev, global_dev = self._get_sol_plan_on_device(
            t_len, h_len, w_len, t_global_offset, device
        )

        # Build per-block global tokens: [register_tokens..., zero_token] repeated num_blocks times
        zero_row = torch.zeros((b, 1, self.dim), device=device, dtype=compute_dt)
        if self.register_tokens is not None and self.register_count > 0:
            reg = self.register_tokens.to(device=device, dtype=compute_dt).expand(b, -1, -1)
            one_block_glob = torch.cat((reg, zero_row), dim=1)
        else:
            one_block_glob = zero_row
        h_glob = one_block_glob.repeat(1, plan.num_blocks, 1)  # [B, nb * gpb, D]
        x = torch.cat((h_pix, h_glob), dim=1)  # [B, rows, D]
        del h_pix, h_glob

        freqs = (
            build_periodic_3d_rope_for_grid(
                t_len,
                h_len,
                w_len,
                time_block=self.time_block,
                window_h=self.window_size,
                window_w=self.window_size,
                time_shift=self.time_shift,
                space_shift=self.space_shift,
                rot_dim=self.rot_dim,
                theta=self.rope_theta,
                parity=0,
                t_global_offset=t_global_offset,
                num_globals=plan.globals,
                device=device,
                dtype=compute_dt,
            ),
            build_periodic_3d_rope_for_grid(
                t_len,
                h_len,
                w_len,
                time_block=self.time_block,
                window_h=self.window_size,
                window_w=self.window_size,
                time_shift=self.time_shift,
                space_shift=self.space_shift,
                rot_dim=self.rot_dim,
                theta=self.rope_theta,
                parity=1,
                t_global_offset=t_global_offset,
                num_globals=plan.globals,
                device=device,
                dtype=compute_dt,
            ),
        )

        chunk_rows = (
            max(1, min(plan.rows, int(ffn_chunk_rows_override)))
            if ffn_chunk_rows_override is not None
            else plan_ffn_chunk_rows(
                budget_bytes,
                plan.rows,
                self.dim,
                self.ffn_dim,
                x.element_size(),
            )
        )

        inplace_rope = not torch.is_grad_enabled()
        for layer_idx, blk in enumerate(self.blocks):
            parity = layer_idx & 1
            qkv = linear_with_fused_act(
                blk.attn.to_qkv,
                x,
                input_act="rms_norm",
                input_act_weight=blk.norm1.weight,
                input_act_eps=blk.norm1.eps,
                out_dtype=x.dtype,
            )
            qkv = qkv.view(b, plan.rows, self.heads, 3 * self.dim_head)
            q, k, v = torch.chunk(qkv, 3, dim=-1)
            q, k = fused_rms_rope_split_half(
                q,
                k,
                freqs[parity],
                blk.attn.qk_norm_scale,
                epsilon=self.eps,
                rot_dim=self.rot_dim,
                inplace=inplace_rope,
            )

            attn_out = torch.empty((b, plan.rows, self.dim), device=device, dtype=x.dtype)
            use_int8_local = attention_mode == "auto" and isinstance(blk.attn.to_qkv, Int8ConvRotLinear)

            for sq, sk, seqs, q_idx, k_idx in local_dev[parity]:
                qb = q.index_select(1, q_idx).view(b * seqs, sq, self.heads, self.dim_head).transpose(1, 2)
                kb = k.index_select(1, k_idx).view(b * seqs, sk, self.heads, self.dim_head).transpose(1, 2)
                vb = v.index_select(1, k_idx).view(b * seqs, sk, self.heads, self.dim_head).transpose(1, 2)
                ob = fused_int8_attention(qb, kb, vb, use_int8=use_int8_local)
                ob = ob.transpose(1, 2).reshape(b, seqs * sq, self.dim)
                attn_out.index_copy_(1, q_idx, ob)

            # Global buckets ALWAYS use exact FP16/BF16/FP32 SDPA (never INT8 attention)
            for sq, sk, seqs, q_idx, k_idx in global_dev:
                qb = q.index_select(1, q_idx).view(b * seqs, sq, self.heads, self.dim_head).transpose(1, 2)
                kb = k.index_select(1, k_idx).view(b * seqs, sk, self.heads, self.dim_head).transpose(1, 2)
                vb = v.index_select(1, k_idx).view(b * seqs, sk, self.heads, self.dim_head).transpose(1, 2)
                ob = fused_int8_attention(qb, kb, vb, use_int8=False)
                ob = ob.transpose(1, 2).reshape(b, seqs * sq, self.dim)
                attn_out.index_copy_(1, q_idx, ob)

            del qkv, q, k, v

            for r0 in range(0, plan.rows, chunk_rows):
                r1 = min(r0 + chunk_rows, plan.rows)
                x_sub = x[:, r0:r1, :]
                a_sub = attn_out[:, r0:r1, :]
                x_sub = linear_with_fused_act(
                    blk.attn.to_out,
                    a_sub,
                    residual=x_sub,
                    residual_scale=blk.scale1,
                    out_dtype=x.dtype,
                )
                h_sub = linear_with_fused_act(
                    blk.ff.w1,
                    x_sub,
                    input_act="rms_norm",
                    input_act_weight=blk.norm2.weight,
                    input_act_eps=blk.norm2.eps,
                    out_dtype=x.dtype,
                )
                x_sub = linear_with_fused_act(
                    blk.ff.w2,
                    h_sub,
                    input_act="swiglu",
                    residual=x_sub,
                    residual_scale=blk.scale2,
                    out_dtype=x.dtype,
                )
                x[:, r0:r1, :] = x_sub
            del attn_out

        # Output tail on pixel tokens only, streaming per temporal slice
        pix_tokens = x[:, : plan.pixels, :]
        hw = h_len * w_len
        out_chunks: list[torch.Tensor] = []
        t_emit = t_len if emit_t_len is None else min(t_len, max(1, emit_t_len))
        for tt in range(t_emit):
            tg = t_global_offset + tt
            tok_t = pix_tokens[:, tt * hw : (tt + 1) * hw, :]
            proj_t = self._run_norm_and_proj_out(tok_t)
            vid_t = self._unpatchify(proj_t, 1, h_len, w_len)
            if (tg % self.time_block) == 0:
                vid_t = vid_t[:, :, self.token_drop :, :, :]
            out_chunks.append(vid_t)
        return torch.cat(out_chunks, dim=2)

    def forward_vit3d(
        self,
        z_clip: torch.Tensor,
        *,
        attention_mode: str,
    ) -> torch.Tensor:
        """Execute full-attention decoder forward on a single tile/clip batch."""
        b, _, t_len, h_len, w_len = z_clip.shape
        if self.arch in _hp._IMAGE_VAE_ARCHES and t_len != 1:
            raise ValueError(f"{self.arch} decoder requires T=1, got T={t_len}")
        device = z_clip.device
        compute_dt = self.x_embedder.weight.dtype

        h = self.x_embedder(z_clip.flatten(2).transpose(1, 2).to(dtype=compute_dt))
        num_patches = h.shape[1]
        num_suffix = self.globals_per_block

        zero_row = torch.zeros((b, 1, self.dim), device=device, dtype=compute_dt)
        if self.register_tokens is not None and self.register_count > 0:
            reg = self.register_tokens.to(device=device, dtype=compute_dt).expand(b, -1, -1)
            h = torch.cat((h, reg, zero_row), dim=1)
        else:
            h = torch.cat((h, zero_row), dim=1)

        if self.arch == "image_2d":
            img_ids = _create_token_ids((h_len, w_len), device, compute_dt).expand(b, -1, -1)
            suffix_ids = torch.zeros((b, num_suffix, 2), device=device, dtype=compute_dt)
            coords = torch.cat((img_ids, suffix_ids), dim=1)
            rotary_pos_emb = build_nd_rope_table(
                coords, rot_dim=self.rot_dim, theta=self.rope_theta, n_dim=2, dtype=compute_dt
            )
        elif self.arch == "ph3_image":
            img_2d = _create_token_ids((h_len, w_len), device, compute_dt)
            t_col = torch.full(
                (1, img_2d.shape[1], 1),
                _hp._PH3_FIXED_T_COORD,
                device=device,
                dtype=compute_dt,
            )
            img_ids = torch.cat((t_col, img_2d), dim=-1).expand(b, -1, -1)
            suffix_ids = torch.zeros((b, num_suffix, 3), device=device, dtype=compute_dt)
            coords = torch.cat((img_ids, suffix_ids), dim=1)
            rotary_pos_emb = build_nd_rope_table(
                coords, rot_dim=self.rot_dim, theta=self.rope_theta, n_dim=3, dtype=compute_dt
            )
        else:
            img_ids = _create_token_ids((t_len, h_len, w_len), device, compute_dt).expand(b, -1, -1)
            suffix_ids = torch.zeros((b, num_suffix, 3), device=device, dtype=compute_dt)
            coords = torch.cat((img_ids, suffix_ids), dim=1)
            rotary_pos_emb = build_nd_rope_table(
                coords, rot_dim=self.rot_dim, theta=self.rope_theta, n_dim=3, dtype=compute_dt
            )

        seq_len = h.shape[1]
        inplace_rope = not torch.is_grad_enabled()
        for blk in self.blocks:
            qkv = linear_with_fused_act(
                blk.attn.to_qkv,
                h,
                input_act="rms_norm",
                input_act_weight=blk.norm1.weight,
                input_act_eps=blk.norm1.eps,
                out_dtype=h.dtype,
            )
            qkv = qkv.view(b, seq_len, self.heads, 3 * self.dim_head)
            q, k, v = torch.chunk(qkv, 3, dim=-1)
            q, k = fused_rms_rope_split_half(
                q,
                k,
                rotary_pos_emb,
                blk.attn.qk_norm_scale,
                epsilon=self.eps,
                rot_dim=self.rot_dim,
                inplace=inplace_rope,
            )
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            use_int8_attn = attention_mode == "auto" and isinstance(blk.attn.to_qkv, Int8ConvRotLinear)
            out = fused_int8_attention(q, k, v, use_int8=use_int8_attn)
            out = out.transpose(1, 2).reshape(b, seq_len, self.dim)
            del qkv, q, k, v

            h = linear_with_fused_act(
                blk.attn.to_out,
                out,
                residual=h,
                residual_scale=blk.scale1,
                out_dtype=h.dtype,
            )
            ff_h = linear_with_fused_act(
                blk.ff.w1,
                h,
                input_act="rms_norm",
                input_act_weight=blk.norm2.weight,
                input_act_eps=blk.norm2.eps,
                out_dtype=h.dtype,
            )
            h = linear_with_fused_act(
                blk.ff.w2,
                ff_h,
                input_act="swiglu",
                residual=h,
                residual_scale=blk.scale2,
                out_dtype=h.dtype,
            )

        proj = self._run_norm_and_proj_out(h[:, :num_patches, :])
        return self._unpatchify(proj, t_len, h_len, w_len)
