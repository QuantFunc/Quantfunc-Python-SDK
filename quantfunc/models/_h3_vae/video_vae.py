"""Main L2 MiniMax-H3 video/image VAE model class."""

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

from quantfunc.core.checkpoint import resolve_checkpoint
from quantfunc.core.config import (
    ParallelConfig,
    normalize_parallel_config,
    validate_runtime_memory_options,
)
from quantfunc.core.memory import cleanup_on_oom, validate_unload_bytes, validate_unload_mode
from quantfunc.core.quant_ops import (
    DEFAULT_MAX_TILE_BATCH,
    MAX_CHECKPOINT_HEADER_BYTES,
    Int8ConvRotLinear,
    QuantLinearMeta,
    parse_quantization_metadata_map,
)
from quantfunc.models.base import _BaseConfigMixin, _BaseModelMixin, _parse_to_args
from quantfunc.native.capi import (
    QF_DTYPE_BF16,
    QF_DTYPE_FP16,
    QF_DTYPE_FP32,
    QF_UINT64_MAX,
    QF_VAE_COLOR_RAW,
    QF_VAE_COLOR_RGB_01,
    QF_VAE_ENC_FLAG_APPLY_LATENT_NORM,
    QF_VAE_ENC_FLAG_OUTPUT_IS_HOST,
    QF_VAE_ENC_FLAG_PIXELS_IS_HOST,
    QF_VAE_ENC_FLAG_RETURN_MOMENTS,
    QF_VAE_FLAG_APPLY_LATENT_DENORM,
    QF_VAE_FLAG_LATENT_IS_HOST,
    QF_VAE_FLAG_OUTPUT_IS_HOST,
    QF_VAE_FLAG_STILL_FRAME_SINGLE,
    QF_VAE_LAYOUT_BCTHW,
    QF_VAE_TEMPORAL_AUTO,
    ColdNeed,
)
from quantfunc.native.errors import UnsupportedError
from . import audio_vae as _nv
from . import header_probe as _hp
from . import image_vae as _iv


class QuantFuncMiniMaxH3VideoVAE(_BaseModelMixin, _BaseConfigMixin):
    """Unified MiniMax-H3 video/image VAE (lightweight & standard architectures, INT8 ConvRot & dense).

    Strictly implements the ``diffusers`` ``AutoencoderKLMiniMaxH3`` contract:
    ``encode(x)`` consumes ImageNet-normalized inputs and emits unnormalized posterior moments;
    ``decode(z)`` consumes denormalized latents and emits ImageNet-normalized samples.
    """

    config_name: str = "config.json"
    pixel_norm_type: str = "imagenet"

    def __init__(
        self,
        info: H3VAECheckpointInfo,
        *,
        attention_mode: str = "auto",
        sparse_attention: str | bool = "auto",
        compute_dtype: torch.dtype = torch.float32,
        tiling: bool = True,
        tile_size: int | None = None,
        tile_overlap_min: int | None = None,
        vram_budget_bytes: int | None = None,
        has_x_emb_bias: bool = True,
        has_norm_out_bias: bool = True,
        has_proj_out_bias: bool = True,
        has_pqc_bias: bool = True,
        has_qc_bias: bool = True,
        block_biases: Sequence[Mapping[str, bool]] | None = None,
        latents_mean: Sequence[float] | None = None,
        latents_std: Sequence[float] | None = None,
        native_handle: _NativeVaeHandle | _LazyNativeVaeHandle | None = None,
        native_device: torch.device | None = None,
        checkpoint_path: Path | None = None,
        defer_encoder: bool = False,
        require_native: bool | None = None,
    ) -> None:
        super().__init__()
        if require_native is not None and not isinstance(require_native, bool):
            raise ValueError(f"require_native must be bool or None, got {require_native!r}")
        if require_native is False and info.arch == "crisp":
            raise UnsupportedError(
                "QuantFuncMiniMaxH3VideoVAE: CrispVAE checkpoints require native CUDA execution "
                "(require_native=False is unsupported)."
            )
        attention_mode, norm_sparse = _hp._validate_attention_and_sparse(attention_mode, sparse_attention)
        opts_require_native = _hp._options_require_native(attention_mode, norm_sparse)
        if vram_budget_bytes is not None and (type(vram_budget_bytes) is not int or vram_budget_bytes <= 0):
            raise ValueError(f"vram_budget_bytes must be a positive int, got {vram_budget_bytes!r}")
        if info.requires_native and native_handle is None:
            raise UnsupportedError(
                "This MiniMax-H3 VAE checkpoint requires a native CUDA engine handle."
            )
        if opts_require_native and native_handle is None:
            raise UnsupportedError(
                f"QuantFuncMiniMaxH3VideoVAE: attention_mode={attention_mode!r}, sparse_attention={norm_sparse!r} "
                "requires a native CUDA engine handle."
            )
        if native_handle is None and attention_mode == "sparse" and norm_sparse == "auto":
            _hp._logger.warning(
                "QuantFuncMiniMaxH3VideoVAE: Python fallback executes attention_mode='sparse' with exact SDPA."
            )

        self.arch = info.arch
        self.num_layers = info.num_layers
        self.quant = info.quant
        self.convrot_groupsize = info.convrot_groupsize
        self.attention_mode = attention_mode
        self.sparse_attention = norm_sparse
        self._compute_dtype = compute_dtype
        self._vram_budget_bytes = vram_budget_bytes
        self._ffn_chunk_rows_override: int | None = None
        self._tile_batch_override: int | None = None
        self._t_batch_override: int | None = None
        self._time_block = 1 if info.vae_ratio_t == 1 else _hp._DEFAULT_SOL_TIME_BLOCK

        self._native_handle: _nv._NativeVaeHandle | _nv._LazyNativeVaeHandle | None = native_handle
        self._native_device: torch.device | None = native_device
        self._checkpoint_path: Path | None = checkpoint_path
        self._checkpoint_info: _hp.H3VAECheckpointInfo | None = info
        self.sealed_arch_hint: str | None = info.sealed_arch_hint
        self._has_encoder: bool = bool(info.has_encoder)
        self._has_qc_bias: bool = bool(has_qc_bias)
        self._encoder_lock = threading.Lock()
        self._fallback_lock = threading.RLock()
        self._require_native: bool = bool((require_native is True) or info.requires_native or opts_require_native)
        self._parallel_rank_pin: int | None = None
        self._qf_is_native_vae: bool = native_handle is not None
        self.backend: str = "native" if native_handle is not None else "python"

        self.in_channels = info.in_channels
        self.out_channels = info.out_channels
        self.latent_channels = info.latent_channels
        self.vae_ratio = info.vae_ratio
        self.vae_ratio_t = info.vae_ratio_t
        self.spatial_compression_ratio = info.vae_ratio
        self.temporal_compression_ratio = info.vae_ratio_t

        if self.vae_ratio_t == 1:
            self.clip_length = 1
            self.token_drop = 0
            self.frame_pre_padding = 0
            self.tokens_chunk_size = 1
            self.token_overlap = 0
            self.frame_overlap = 0
        else:
            self.clip_length = info.clip_length
            self.token_drop = info.token_drop
            self.frame_pre_padding = (-self.clip_length) % self.vae_ratio_t
            self.tokens_chunk_size = math.ceil(self.clip_length / self.vae_ratio_t)
            self.token_overlap = (-self.token_drop) % self.tokens_chunk_size
            self.frame_overlap = max(self.token_overlap * self.vae_ratio_t - self.frame_pre_padding, 0)

        self.tiling = bool(tiling)
        self.tile_size = _hp._DEFAULT_TILE_SIZE if tile_size is None else int(tile_size)
        self.tile_overlap_min = (
            _hp._DEFAULT_TILE_OVERLAP_MIN if tile_overlap_min is None else int(tile_overlap_min)
        )

        # Encoder, quant_conv, post_quant_conv & Python decoder core (skipped when native handle owns decode)
        if native_handle is not None:
            self.encoder: _iv.EncoderFCN3D | None = None
            self.quant_conv: nn.Conv3d | None = None
            self.post_quant_conv: nn.Conv3d | None = None
            self.decoder: _iv._H3DecoderCore | None = None
        else:
            if info.has_encoder and not defer_encoder:
                self.encoder = _iv.EncoderFCN3D(
                    ch=info.encoder_ch,
                    ch_mult=info.encoder_ch_mult,
                    space_down=info.encoder_space_down,
                    time_down=info.encoder_time_down,
                    num_res_blocks=info.encoder_num_res_blocks,
                    in_channels=info.in_channels,
                    z_channels=info.latent_channels,
                    double_z=True,
                )
                self.quant_conv = nn.Conv3d(
                    2 * info.latent_channels,
                    2 * info.latent_channels,
                    kernel_size=1,
                    bias=has_qc_bias,
                )
            else:
                self.encoder = None
                self.quant_conv = None

            if info.post_quant_conv_key is not None:
                self.post_quant_conv = nn.Conv3d(
                    info.latent_channels,
                    info.latent_channels,
                    kernel_size=1,
                    bias=has_pqc_bias,
                )
            else:
                self.post_quant_conv = None

            self.decoder = _iv._H3DecoderCore(
                info,
                has_x_emb_bias=has_x_emb_bias,
                has_norm_out_bias=has_norm_out_bias,
                has_proj_out_bias=has_proj_out_bias,
                block_biases=block_biases,
            )

        # Resolve 1D [C] FP32 latents_mean / latents_std
        lm_vals, ls_vals = _nv._resolve_latents_stats(info, latents_mean, latents_std)
        lm_t, ls_t = _nv._validate_fp32_latents_stats(info.latent_channels, lm_vals, ls_vals)

        self.register_buffer("latents_mean", lm_t)
        self.register_buffer("latents_std", ls_t)
        self._native_latents_mean_init: torch.Tensor = lm_t.detach().to(device="cpu", dtype=torch.float32).clone()
        self._native_latents_std_init: torch.Tensor = ls_t.detach().to(device="cpu", dtype=torch.float32).clone()
        self.register_buffer(
            "pixel_mean",
            torch.tensor(_hp.IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "pixel_std",
            torch.tensor(_hp.IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1, 1),
            persistent=False,
        )

        self.register_to_config(
            arch=info.arch,
            num_layers=info.num_layers,
            quant=info.quant,
            convrot_groupsize=info.convrot_groupsize,
            latent_channels=info.latent_channels,
            in_channels=info.in_channels,
            out_channels=info.out_channels,
            clip_length=self.clip_length,
            token_drop=self.token_drop,
            vae_ratio=info.vae_ratio,
            vae_ratio_t=info.vae_ratio_t,
            spatial_compression_ratio=info.vae_ratio,
            temporal_compression_ratio=info.vae_ratio_t,
            pixel_norm_type=self.pixel_norm_type,
            latents_mean=list(lm_vals),
            latents_std=list(ls_vals),
            scaling_factor=1.0,
            shift_factor=0.0,
        )

    @property
    def _is_image_vae(self) -> bool:
        return self.vae_ratio_t == 1 or self.arch in _hp._IMAGE_VAE_ARCHES

    @property
    def device(self) -> torch.device:
        """Execution device of the VAE (works with or without ``diffusers``)."""
        if self.decoder is not None:
            return self.decoder.x_embedder.weight.device
        if self._native_device is not None:
            return self._native_device
        return self.latents_mean.device

    @property
    def dtype(self) -> torch.dtype:
        """Compute floating dtype of the VAE (works with or without ``diffusers``)."""
        return self._compute_dtype

    @property
    def materialized(self) -> bool:
        """Whether a lazy native VAE handle has materialized its ``qf_vae_t``."""
        nh = self._native_handle
        if nh is None:
            return False
        if isinstance(nh, _nv._LazyNativeVaeHandle):
            return nh.materialized
        return nh.vae is not None

    def unload_vram(
        self,
        bytes_requested: int | None = None,
        *,
        mode: str = "offload_to_ram",
    ) -> int:
        """Release up to ``bytes_requested`` bytes of native VAE VRAM via ``qf_vae_unload_vram``."""
        eff_mode = validate_unload_mode(mode)
        req = validate_unload_bytes(bytes_requested)
        if self._native_handle is None:
            return 0
        if eff_mode == "release_all":
            try:
                before = self.resident_vram_bytes()
            except Exception:  # noqa: BLE001
                before = 0
            self.close()
            return int(before)
        return self._native_handle.unload_vram(req)

    def resident_vram_bytes(self) -> int:
        """Query currently resident native VAE VRAM bytes via ``qf_vae_resident_vram_bytes``."""
        if self._native_handle is None:
            return 0
        return self._native_handle.resident_vram_bytes()

    def estimate_vram(self) -> ColdNeed:
        """Run header-only cold VRAM estimation via ``qf_vae_estimate_vram``."""
        if self._native_handle is None:
            return ColdNeed(None, "not backed by native handle")
        return self._native_handle.estimate_vram()

    def close(self) -> None:
        """Explicitly destroy the native VAE handle and free its VRAM."""
        nh = getattr(self, "_native_handle", None)
        if nh is not None:
            nh.destroy()

    def __del__(self, _sys: Any = sys) -> None:
        try:
            if _sys is None or _sys.is_finalizing():
                return
            nh = getattr(self, "_native_handle", None)
            if nh is not None:
                nh.destroy_nonblocking()
        except Exception:
            pass

    def __getattr__(self, name: str) -> Any:
        """Resolve PyTorch buffers/parameters/modules before diffusers ConfigMixin fallback."""
        buffers = self.__dict__.get("_buffers")
        if buffers is not None and name in buffers:
            return buffers[name]
        params = self.__dict__.get("_parameters")
        if params is not None and name in params:
            return params[name]
        modules = self.__dict__.get("_modules")
        if modules is not None and name in modules:
            return modules[name]
        return super().__getattr__(name)

    def to(self, *args: Any, **kwargs: Any) -> QuantFuncMiniMaxH3VideoVAE:
        """Move/cast VAE while managing native handle VRAM offload and cross-GPU migration."""
        if self._native_handle is not None:
            target_dev, target_dtype = _parse_to_args(*args, **kwargs)
            if target_dtype is not None:
                _nv._require_qf_vae_dtype(target_dtype, role="compute")
            if target_dev is not None and target_dev.type == "cpu":
                self.unload_vram(QF_UINT64_MAX)
                self._native_device = torch.device("cpu")
            elif target_dev is not None and target_dev.type == "cuda":
                if isinstance(self._native_handle, _nv._LazyNativeVaeHandle):
                    self._native_handle._require_not_closed("to()")
                new_dev_id = (
                    int(target_dev.index)
                    if target_dev.index is not None
                    else (int(torch.cuda.current_device()) if torch.cuda.is_available() else 0)
                )
                if new_dev_id != self._native_handle.device_id:
                    if isinstance(self._native_handle, _nv._LazyNativeVaeHandle):
                        self._native_handle.migrate_device(new_dev_id)
                    else:
                        old_handle = self._native_handle
                        lib = old_handle.lib
                        wpath = old_handle.weights_path
                        resolver = getattr(old_handle, "_wire_config_resolver", None)
                        on_before = getattr(old_handle, "_on_before_create", None)
                        cfg = (
                            dict(old_handle.create_cfg)
                            if resolver is not None
                            else _nv._build_wire_create_cfg(old_handle.create_cfg, old_handle._secret_api_key)
                        )
                        self._native_handle = None
                        old_handle.destroy()
                        self._native_handle = _nv._NativeVaeHandle.create(
                            lib,
                            weights_path=wpath,
                            device_id=new_dev_id,
                            config_dict=cfg,
                            on_before_create=on_before,
                            wire_config_resolver=resolver,
                        )
                self._native_device = torch.device("cuda", new_dev_id)
                if not _nv._is_physical_cuda_device(self._native_device):
                    if target_dtype is not None:
                        self._compute_dtype = target_dtype
                        if (
                            isinstance(self._native_handle, _nv._LazyNativeVaeHandle)
                            and not self._native_handle.materialized
                            and target_dtype in (torch.float16, torch.bfloat16, torch.float32)
                        ):
                            self._native_handle.create_cfg["compute_dtype"] = (
                                "fp16"
                                if target_dtype == torch.float16
                                else ("bf16" if target_dtype == torch.bfloat16 else "auto")
                            )
                        if self.encoder is not None:
                            self.encoder.to(dtype=target_dtype)
                        if self.quant_conv is not None:
                            self.quant_conv.to(dtype=target_dtype)
                    return self
        return nn.Module.to(self, *args, **kwargs)

    def _apply(
        self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True
    ) -> QuantFuncMiniMaxH3VideoVAE:
        probe_f32 = fn(torch.empty(0, dtype=torch.float32, device=self.latents_mean.device))
        probe_f16 = fn(torch.empty(0, dtype=torch.float16, device=self.latents_mean.device))
        target_device = probe_f32.device
        if probe_f32.dtype == probe_f16.dtype:
            if self._native_handle is not None:
                _nv._require_qf_vae_dtype(probe_f32.dtype, role="compute")
                if (
                    isinstance(self._native_handle, _nv._LazyNativeVaeHandle)
                    and not self._native_handle.materialized
                    and probe_f32.dtype in (torch.float16, torch.bfloat16, torch.float32)
                ):
                    self._native_handle.create_cfg["compute_dtype"] = (
                        "fp16"
                        if probe_f32.dtype == torch.float16
                        else ("bf16" if probe_f32.dtype == torch.bfloat16 else "auto")
                    )
            self._compute_dtype = probe_f32.dtype

        if recurse:
            for module in self.children():
                module._apply(fn)

        # Lock normalization statistics strictly to FP32 while following device migrations.
        self.latents_mean = self.latents_mean.to(device=target_device, dtype=torch.float32)
        self.latents_std = self.latents_std.to(device=target_device, dtype=torch.float32)
        self.pixel_mean = self.pixel_mean.to(device=target_device, dtype=torch.float32)
        self.pixel_std = self.pixel_std.to(device=target_device, dtype=torch.float32)
        return self

    # ── Explicit normalization convenience helpers ───────────────────────────

    def normalize_latents(self, z: torch.Tensor) -> torch.Tensor:
        """Normalize raw VAE latents (4D or 5D): ``(z - latents_mean) / latents_std``."""
        if z.ndim == 4:
            view_shape = (1, -1, 1, 1)
        elif z.ndim == 5:
            view_shape = (1, -1, 1, 1, 1)
        else:
            raise ValueError(f"Expected 4D or 5D latent tensor, got shape {tuple(z.shape)}")
        mean = self.latents_mean.view(*view_shape).to(device=z.device, dtype=torch.float32)
        std = self.latents_std.view(*view_shape).to(device=z.device, dtype=torch.float32)
        return ((z.float() - mean) / std).to(dtype=z.dtype)

    def denormalize_latents(self, z_norm: torch.Tensor) -> torch.Tensor:
        """Denormalize normalized diffusion latents (4D or 5D): ``z_norm * latents_std + latents_mean``."""
        if z_norm.ndim == 4:
            view_shape = (1, -1, 1, 1)
        elif z_norm.ndim == 5:
            view_shape = (1, -1, 1, 1, 1)
        else:
            raise ValueError(f"Expected 4D or 5D latent tensor, got shape {tuple(z_norm.shape)}")
        mean = self.latents_mean.view(*view_shape).to(device=z_norm.device, dtype=torch.float32)
        std = self.latents_std.view(*view_shape).to(device=z_norm.device, dtype=torch.float32)
        return (z_norm.float() * std + mean).to(dtype=z_norm.dtype)

    def normalize_pixels(self, pixels_0_1: torch.Tensor) -> torch.Tensor:
        """Convert ``[0, 1]`` RGB pixels (4D or 5D) into ImageNet-normalized VAE input space."""
        if pixels_0_1.ndim == 4:
            mean = self.pixel_mean.view(1, 3, 1, 1).to(device=pixels_0_1.device, dtype=torch.float32)
            std = self.pixel_std.view(1, 3, 1, 1).to(device=pixels_0_1.device, dtype=torch.float32)
        elif pixels_0_1.ndim == 5:
            mean = self.pixel_mean.to(device=pixels_0_1.device, dtype=torch.float32)
            std = self.pixel_std.to(device=pixels_0_1.device, dtype=torch.float32)
        else:
            raise ValueError(f"Expected 4D or 5D pixel tensor, got shape {tuple(pixels_0_1.shape)}")
        return ((pixels_0_1.float() - mean) / std).to(dtype=pixels_0_1.dtype)

    def denormalize_pixels(self, sample: torch.Tensor, *, clamp: bool = True) -> torch.Tensor:
        """Convert ImageNet-normalized decoder output (4D or 5D) into FP32 ``[0, 1]`` RGB pixels."""
        if sample.ndim == 4:
            mean = self.pixel_mean.view(1, 3, 1, 1).to(device=sample.device, dtype=torch.float32)
            std = self.pixel_std.view(1, 3, 1, 1).to(device=sample.device, dtype=torch.float32)
        elif sample.ndim == 5:
            mean = self.pixel_mean.to(device=sample.device, dtype=torch.float32)
            std = self.pixel_std.to(device=sample.device, dtype=torch.float32)
        else:
            raise ValueError(f"Expected 4D or 5D sample tensor, got shape {tuple(sample.shape)}")
        out = sample.float() * std + mean
        return out.clamp(0.0, 1.0) if clamp else out

    # ── Spatial & temporal tiling helpers ────────────────────────────────────

    def decode_output_shape(self, input_shape: Sequence[int]) -> tuple[int, ...]:
        """Compute exact decoded video/image shape ``(B, C_out, [F,] H*ratio, W*ratio)``."""
        if self._is_image_vae and len(input_shape) == 4:
            b, _, h, w = (int(v) for v in input_shape)
            if b <= 0 or h <= 0 or w <= 0:
                raise ValueError(f"Latent dimensions must be positive, got {tuple(input_shape)}")
            return (b, self.out_channels, h * self.vae_ratio, w * self.vae_ratio)
        if len(input_shape) != 5:
            raise ValueError(f"Expected 5D latent shape, got {tuple(input_shape)}")
        b, _, t, h, w = (int(v) for v in input_shape)
        if b <= 0 or t <= 0 or h <= 0 or w <= 0:
            raise ValueError(f"Latent dimensions must be positive, got {tuple(input_shape)}")
        if self._is_image_vae and t != 1:
            raise ValueError(f"Image VAE requires T=1 in latent shape, got {tuple(input_shape)}")
        tb = self._time_block if self.decoder is None else self.decoder.time_block
        token_drop = 0 if self.vae_ratio_t == 1 else self.token_drop
        frames = self.vae_ratio_t * t - token_drop * ((t + tb - 1) // tb)
        return (b, self.out_channels, frames, h * self.vae_ratio, w * self.vae_ratio)

    def split_tiles(
        self,
        input_len: int,
        *,
        tile_size: int | None = None,
        overlap_min: int | None = None,
    ) -> tuple[list[int], list[int], list[int]]:
        """Partition ``input_len`` pixels into uniform tiles aligned to ``vae_ratio``."""
        ts = self.tile_size if tile_size is None else int(tile_size)
        ov_min = self.tile_overlap_min if overlap_min is None else int(overlap_min)
        if ts <= 0 or (ts % self.vae_ratio) != 0:
            raise ValueError(f"tile_size ({ts}) must be a positive multiple of vae_ratio ({self.vae_ratio})")
        if ov_min < 0 or (ov_min % self.vae_ratio) != 0 or ov_min >= ts:
            raise ValueError(
                f"overlap_min ({ov_min}) must be in [0, tile_size) and a multiple of vae_ratio ({self.vae_ratio})"
            )
        if ts >= input_len:
            return [0], [input_len], []

        num_tiles = math.ceil(input_len / ts)
        while True:
            overlaps = [ov_min] * (num_tiles - 1)
            remaining = ts * num_tiles - sum(overlaps) - input_len
            if remaining < 0:
                num_tiles += 1
            else:
                break

        remaining_units = remaining // self.vae_ratio
        for i in range(remaining_units):
            overlaps[i % (num_tiles - 1)] += self.vae_ratio

        starts = [0]
        for i in range(num_tiles - 1):
            starts.append(starts[-1] + ts - overlaps[i])
        return starts, [ts] * num_tiles, overlaps

    def _apply_post_quant_conv(self, z: torch.Tensor) -> torch.Tensor:
        if self.post_quant_conv is None:
            return z.to(dtype=self._compute_dtype)
        w_dt = self.post_quant_conv.weight.dtype
        return self.post_quant_conv(z.to(device=self.device, dtype=w_dt))

    def _encode_moments_direct(self, x: torch.Tensor) -> torch.Tensor:
        assert self.encoder is not None and self.quant_conv is not None
        if _nv._is_physical_cuda_device(self.device):
            target_dev = (
                torch.device("cuda", torch.cuda.current_device())
                if self.device.index is None
                else self.device
            )
            if next(self.encoder.parameters()).device != target_dev:
                self.encoder.to(device=target_dev)
            if next(self.quant_conv.parameters()).device != target_dev:
                self.quant_conv.to(device=target_dev)
        enc_p = next(self.encoder.parameters())
        qc_p = next(self.quant_conv.parameters())
        h = self.encoder(x.to(device=enc_p.device, dtype=enc_p.dtype))
        return self.quant_conv(h.to(device=qc_p.device, dtype=qc_p.dtype))

    def _tiled_encode(self, x: torch.Tensor) -> torch.Tensor:
        height, width = x.shape[-2], x.shape[-1]
        y_idx, y_len, y_overlap = self.split_tiles(height)
        x_idx, x_len, x_overlap = self.split_tiles(width)

        rows: list[list[torch.Tensor]] = []
        for i_pos, i_len in zip(y_idx, y_len, strict=True):
            row: list[torch.Tensor] = []
            for j_pos, j_len in zip(x_idx, x_len, strict=True):
                tile = x[..., i_pos : i_pos + i_len, j_pos : j_pos + j_len]
                row.append(self._encode_moments_direct(tile))
            rows.append(row)

        lat_y_idx = [p // self.vae_ratio for p in y_idx]
        lat_y_len = [length // self.vae_ratio for length in y_len]
        lat_y_ov = [o // self.vae_ratio for o in y_overlap]
        lat_x_idx = [p // self.vae_ratio for p in x_idx]
        lat_x_len = [length // self.vae_ratio for length in x_len]
        lat_x_ov = [o // self.vae_ratio for o in x_overlap]

        return _iv._stitch_2d_tiles(
            rows,
            lat_y_idx,
            lat_y_len,
            lat_y_ov,
            lat_x_idx,
            lat_x_len,
            lat_x_ov,
            height // self.vae_ratio,
            width // self.vae_ratio,
        )

    def _adaptive_encode(self, x: torch.Tensor) -> torch.Tensor:
        if self.tiling and (x.shape[-2] > self.tile_size or x.shape[-1] > self.tile_size):
            return self._tiled_encode(x)
        return self._encode_moments_direct(x)

    def _current_budget_bytes(self, device: torch.device) -> int:
        free_b, total_b = _iv.query_device_memory(device)
        return _iv.compute_vram_budget(
            free_b, total_b, explicit_budget_bytes=self._vram_budget_bytes
        )

    # ── Lightweight video VAE decode with strictly monotonic OOM backoff ──────

    def _decode_sol_subclip(
        self,
        z_sub: torch.Tensor,
        *,
        t_global_offset: int,
        budget_bytes: int,
        emit_t_len: int | None = None,
    ) -> torch.Tensor:
        z_pqc = self._apply_post_quant_conv(z_sub)
        return self.decoder.forward_sol(
            z_pqc,
            t_global_offset=t_global_offset,
            attention_mode=self.attention_mode,
            budget_bytes=budget_bytes,
            ffn_chunk_rows_override=self._ffn_chunk_rows_override,
            emit_t_len=emit_t_len,
        )

    def _decode_sol_spatial_tiled(
        self,
        z_chunk: torch.Tensor,
        *,
        t_global_offset: int,
        tile_h_lat: int,
        tile_w_lat: int,
        overlap_h_lat: int,
        overlap_w_lat: int,
        budget_bytes: int,
        emit_t_len: int | None = None,
    ) -> torch.Tensor:
        h_lat, w_lat = z_chunk.shape[-2], z_chunk.shape[-1]
        height = h_lat * self.vae_ratio
        width = w_lat * self.vae_ratio

        y_idx, y_len, y_ov = self.split_tiles(
            height,
            tile_size=tile_h_lat * self.vae_ratio,
            overlap_min=min(overlap_h_lat, max(0, tile_h_lat - 1)) * self.vae_ratio,
        )
        x_idx, x_len, x_ov = self.split_tiles(
            width,
            tile_size=tile_w_lat * self.vae_ratio,
            overlap_min=min(overlap_w_lat, max(0, tile_w_lat - 1)) * self.vae_ratio,
        )

        grid: list[list[torch.Tensor]] = []
        for y0, yl in zip(y_idx, y_len, strict=True):
            zi = y0 // self.vae_ratio
            zl = yl // self.vae_ratio
            row: list[torch.Tensor] = []
            for x0, xl in zip(x_idx, x_len, strict=True):
                zj = x0 // self.vae_ratio
                zw = xl // self.vae_ratio
                tile_z = z_chunk[..., zi : zi + zl, zj : zj + zw]
                row.append(
                    self._decode_sol_subclip(
                        tile_z,
                        t_global_offset=t_global_offset,
                        budget_bytes=budget_bytes,
                        emit_t_len=emit_t_len,
                    )
                )
            grid.append(row)
        return _iv._stitch_2d_tiles(grid, y_idx, y_len, y_ov, x_idx, x_len, x_ov, height, width)

    def _decode_sol(self, z: torch.Tensor) -> torch.Tensor:
        b, _, orig_t_len, h_lat, w_lat = z.shape
        device = self.device
        time_block = self.decoder.time_block
        still_frame = orig_t_len == 1
        z_dev = z.to(device=device, dtype=self._compute_dtype)
        if still_frame:
            # Repeat a lone still latent to a full time_block so temporal attention sees
            # the full 5-latent block distribution, then emit only the first valid frame.
            z_dev = z_dev.repeat(1, 1, time_block, 1, 1)
        t_len = z_dev.shape[2]
        budget = self._current_budget_bytes(device)

        init_chunk_t = _iv.plan_temporal_chunk(
            budget,
            b,
            t_len,
            h_lat,
            w_lat,
            self.decoder.dim,
            self.decoder.ffn_dim,
            z_dev.element_size(),
            time_block=time_block,
            globals_per_block=self.decoder.globals_per_block,
            ffn_chunk_rows=self._ffn_chunk_rows_override,
        )
        initial_state: tuple[int, int, int | None, int | None] = (b, init_chunk_t, None, None)

        def _run_state(state: tuple[int, int, int | None, int | None]) -> torch.Tensor:
            cur_batch, chunk_t, tile_h, tile_w = state
            batch_outputs: list[torch.Tensor] = []
            for b0 in range(0, b, cur_batch):
                zb = z_dev[b0 : b0 + cur_batch]
                t_parts: list[torch.Tensor] = []
                for t0 in range(0, t_len, chunk_t):
                    z_chunk = zb[:, :, t0 : t0 + chunk_t, :, :]
                    emit_t = 1 if still_frame else None
                    if tile_h is None or tile_w is None:
                        part = self._decode_sol_subclip(
                            z_chunk,
                            t_global_offset=t0,
                            budget_bytes=budget,
                            emit_t_len=emit_t,
                        )
                    else:
                        ov_h = min(_hp._DEFAULT_SOL_SPATIAL_OVERLAP_LATENT, max(0, tile_h - 1))
                        ov_w = min(_hp._DEFAULT_SOL_SPATIAL_OVERLAP_LATENT, max(0, tile_w - 1))
                        part = self._decode_sol_spatial_tiled(
                            z_chunk,
                            t_global_offset=t0,
                            tile_h_lat=tile_h,
                            tile_w_lat=tile_w,
                            overlap_h_lat=ov_h,
                            overlap_w_lat=ov_w,
                            budget_bytes=budget,
                            emit_t_len=emit_t,
                        )
                    t_parts.append(part)
                    if still_frame:
                        break
                batch_outputs.append(torch.cat(t_parts, dim=2) if len(t_parts) > 1 else t_parts[0])
            return torch.cat(batch_outputs, dim=0) if len(batch_outputs) > 1 else batch_outputs[0]

        def _next_state(
            state: tuple[int, int, int | None, int | None],
        ) -> tuple[int, int, int | None, int | None] | None:
            cur_batch, chunk_t, tile_h, tile_w = state
            if cur_batch > 1:
                return (1, chunk_t, tile_h, tile_w)
            nxt_t = _iv.next_oom_temporal_chunk(chunk_t, time_block)
            if nxt_t is not None:
                return (cur_batch, nxt_t, tile_h, tile_w)
            if tile_h is None or tile_w is None:
                if h_lat <= 1 and w_lat <= 1:
                    return None
                init_th = max(1, (h_lat + 1) // 2)
                init_tw = max(1, (w_lat + 1) // 2)
                if init_th >= h_lat and h_lat > 1:
                    init_th = h_lat - 1
                if init_tw >= w_lat and w_lat > 1:
                    init_tw = w_lat - 1
                return (cur_batch, 1, init_th, init_tw)
            nxt_sp = _iv.next_oom_spatial_tile(tile_h, tile_w)
            if nxt_sp is None:
                return None
            return (cur_batch, 1, nxt_sp[0], nxt_sp[1])

        return _iv.run_with_oom_backoff(initial_state, _run_state, _next_state, device=device)

    # ── Standard video VAE adaptive 2D+T batch decode + OOM backoff ──────────

    def _decode_vit3d_direct(self, z_clip: torch.Tensor) -> torch.Tensor:
        z_pqc = self._apply_post_quant_conv(z_clip)
        return self.decoder.forward_vit3d(z_pqc, attention_mode=self.attention_mode)

    def _decode_temporal_chunks(self, z_len: int) -> tuple[int, int]:
        pseudo_total = z_len + self.token_drop
        pad_tokens = (-pseudo_total) % self.tokens_chunk_size
        pseudo_total += pad_tokens
        num_chunks = pseudo_total // self.tokens_chunk_size - int(self.token_drop > 0)
        if num_chunks < 1:
            pad_tokens += self.tokens_chunk_size
            num_chunks += 1
        return pad_tokens, num_chunks

    def _decode_vit3d_clip_batch(
        self,
        clips: Sequence[torch.Tensor],
        *,
        tile_size: int | None = None,
        overlap_min: int | None = None,
        force_tiling: bool | None = None,
    ) -> list[torch.Tensor]:
        """Decode one or more uniform-shape clips with adaptive 2D+T batching and OOM backoff."""
        assert len(clips) > 0
        ref = clips[0]
        b, _, t_clip, h_lat, w_lat = ref.shape
        device = self.device
        height = h_lat * self.vae_ratio
        width = w_lat * self.vae_ratio
        use_tiling = self.tiling if force_tiling is None else force_tiling

        if use_tiling:
            y_idx, y_len, y_ov = self.split_tiles(height, tile_size=tile_size, overlap_min=overlap_min)
            x_idx, x_len, x_ov = self.split_tiles(width, tile_size=tile_size, overlap_min=overlap_min)
        else:
            y_idx, y_len, y_ov = [0], [height], []
            x_idx, x_len, x_ov = [0], [width], []

        ny = len(y_idx)
        nx = len(x_idx)
        tiles_per_clip = ny * nx
        tile_h_lat = y_len[0] // self.vae_ratio
        tile_w_lat = x_len[0] // self.vae_ratio
        tokens_per_tile = t_clip * tile_h_lat * tile_w_lat + self.decoder.globals_per_block

        budget = self._current_budget_bytes(device)
        total_tiles_all = len(clips) * tiles_per_clip
        if self._tile_batch_override is not None:
            init_tile_batch = max(1, min(total_tiles_all, int(self._tile_batch_override)))
        else:
            init_tile_batch = _iv.plan_tile_batch(
                budget,
                b,
                tokens_per_tile,
                self.decoder.dim,
                self.decoder.ffn_dim,
                ref.element_size(),
                total_tiles=total_tiles_all,
                max_tile_batch=DEFAULT_MAX_TILE_BATCH,
            )

        if self._t_batch_override is not None:
            init_t_batch = max(1, min(len(clips), int(self._t_batch_override)))
        elif init_tile_batch > tiles_per_clip and len(clips) > 1:
            init_t_batch = max(1, min(len(clips), init_tile_batch // max(1, tiles_per_clip)))
        else:
            init_t_batch = 1

        def _run_group(group_clips: Sequence[torch.Tensor], tb: int) -> list[torch.Tensor]:
            flat_tiles: list[torch.Tensor] = []
            for clip_z in group_clips:
                for y0, yl in zip(y_idx, y_len, strict=True):
                    zi = y0 // self.vae_ratio
                    zl = yl // self.vae_ratio
                    for x0, xl in zip(x_idx, x_len, strict=True):
                        zj = x0 // self.vae_ratio
                        zw = xl // self.vae_ratio
                        flat_tiles.append(clip_z[..., zi : zi + zl, zj : zj + zw])

            decoded_flat: list[torch.Tensor] = []
            for k in range(0, len(flat_tiles), tb):
                batch_tiles = flat_tiles[k : k + tb]
                if len(batch_tiles) == 1:
                    decoded_flat.append(self._decode_vit3d_direct(batch_tiles[0]))
                else:
                    out_cat = self._decode_vit3d_direct(torch.cat(batch_tiles, dim=0))
                    decoded_flat.extend(out_cat.chunk(len(batch_tiles), dim=0))

            stitched_clips: list[torch.Tensor] = []
            cursor = 0
            for _ in group_clips:
                grid: list[list[torch.Tensor]] = []
                for _i in range(ny):
                    grid.append(decoded_flat[cursor : cursor + nx])
                    cursor += nx
                stitched_clips.append(
                    _iv._stitch_2d_tiles(grid, y_idx, y_len, y_ov, x_idx, x_len, x_ov, height, width)
                )
            return stitched_clips

        def _run_state(state: tuple[int, int]) -> list[torch.Tensor]:
            t_b, tile_b = state
            results: list[torch.Tensor] = []
            for c0 in range(0, len(clips), t_b):
                results.extend(_run_group(clips[c0 : c0 + t_b], tile_b))
            return results

        def _next_state(state: tuple[int, int]) -> tuple[int, int] | None:
            t_b, tile_b = state
            if t_b > 1:
                return (1, tile_b)
            if tile_b > 1:
                return (1, max(1, tile_b // 2))
            return None

        return _iv.run_with_oom_backoff((init_t_batch, init_tile_batch), _run_state, _next_state, device=device)

    def _decode_vit3d(
        self,
        z: torch.Tensor,
        *,
        tile_size: int | None = None,
        overlap_min: int | None = None,
        force_tiling: bool | None = None,
    ) -> torch.Tensor:
        z_dev = z.to(device=self.device, dtype=self._compute_dtype)
        t_len = z_dev.shape[2]
        if t_len == 1:
            if self._is_image_vae:
                decoded_list = self._decode_vit3d_clip_batch(
                    [z_dev], tile_size=tile_size, overlap_min=overlap_min, force_tiling=force_tiling
                )
                return decoded_list[0]
            # Repeat a lone still latent to a full temporal chunk (5) matching upstream
            # MiniMax-H3 VAE, then retain only the first valid frame after pre-padding.
            z_rep = z_dev.repeat(1, 1, self.tokens_chunk_size, 1, 1)
            decoded_list = self._decode_vit3d_clip_batch(
                [z_rep], tile_size=tile_size, overlap_min=overlap_min, force_tiling=force_tiling
            )
            f0 = self.frame_pre_padding
            return decoded_list[0][:, :, f0 : f0 + 1, :, :]

        expected_frames = self.decode_output_shape(z_dev.shape)[2]
        chunk_dec = self.tokens_chunk_size * self.vae_ratio_t
        split_count = int(self.token_drop > 0) + 1

        pad_tokens, num_chunks = self._decode_temporal_chunks(t_len)
        if pad_tokens > 0:
            z_pad = torch.cat((z_dev, z_dev[:, :, -1:, :, :].repeat(1, 1, pad_tokens, 1, 1)), dim=2)
        else:
            z_pad = z_dev

        clips: list[torch.Tensor] = []
        for i in range(num_chunks):
            t_start = i * self.tokens_chunk_size
            t_end = t_start + self.tokens_chunk_size + self.token_overlap
            clips.append(z_pad[:, :, t_start:t_end, :, :])

        out_parts: list[torch.Tensor] = []
        dec_overlap: torch.Tensor | None = None
        clip_idx = 0
        # Stream clip groups through adaptive 2D+T batching so completed clips are blended and freed promptly
        group_stride = (
            max(1, min(num_chunks, int(self._t_batch_override)))
            if self._t_batch_override is not None
            else min(num_chunks, DEFAULT_MAX_TILE_BATCH)
        )
        for g0 in range(0, num_chunks, group_stride):
            group_clips = clips[g0 : g0 + group_stride]
            decoded_group = self._decode_vit3d_clip_batch(
                group_clips, tile_size=tile_size, overlap_min=overlap_min, force_tiling=force_tiling
            )
            for clip_dec in decoded_group:
                for j in range(split_count):
                    f_start = j * chunk_dec
                    f_end = min(f_start + chunk_dec, clip_dec.shape[2])
                    part = clip_dec[:, :, f_start:f_end, :, :]
                    part = part[:, :, self.frame_pre_padding :, :, :]
                    if j == 0:
                        if dec_overlap is not None:
                            if self.frame_overlap > 0:
                                part = _iv._blend_along_dim(dec_overlap, part, self.frame_overlap, dim=-3)
                            else:
                                part = torch.cat((dec_overlap, part), dim=-3)
                            dec_overlap = None
                        if part.shape[2] > 0:
                            out_parts.append(part)
                    else:
                        dec_overlap = part.contiguous()
                if clip_idx == num_chunks - 1 and dec_overlap is not None:
                    if dec_overlap.shape[2] > 0:
                        out_parts.append(dec_overlap)
                    dec_overlap = None
                clip_idx += 1
            del decoded_group

        full = torch.cat(out_parts, dim=2)
        return full[:, :, :expected_frames, :, :]

    # ── Public Diffusers-contract encode / decode / tiled decode ─────────────

    def _check_compute_supported(self, caller: str) -> None:
        if self.device.type == "cpu" and self.dtype == torch.float16:
            raise ValueError(
                f"Cannot execute {caller} on CPU with float16 compute dtype; "
                "move the VAE to CUDA with `.to('cuda')` or load with dtype='auto', 'fp32', or 'bf16'."
            )

    def _load_python_decoder_from_checkpoint(
        self,
        *,
        sf: Any | None = None,
        keys: set[str] | None = None,
    ) -> None:
        """Selectively load ONLY decoder + post_quant_conv tensors (never encoder/quant_conv/comfy_quant/mask_token)."""
        if self._checkpoint_info is not None and self._checkpoint_info.requires_native:
            raise UnsupportedError(
                "This MiniMax-H3 VAE checkpoint requires native CUDA execution and cannot fall back to the Python decoder."
            )
        if sf is None:
            if self._checkpoint_path is None or self._checkpoint_info is None:
                raise RuntimeError(
                    "QuantFuncMiniMaxH3VideoVAE cannot fall back to Python without checkpoint path/info"
                )
            _nv._validate_regular_safetensors_path(self._checkpoint_path)
            from safetensors import safe_open  # type: ignore[import-not-found]

            with safe_open(os.fspath(self._checkpoint_path), framework="pt", device="cpu") as opened_sf:
                self._load_python_decoder_from_checkpoint(sf=opened_sf, keys=set(opened_sf.keys()))
            return

        if self._checkpoint_info is None:
            raise RuntimeError("QuantFuncMiniMaxH3VideoVAE missing checkpoint metadata for decoder load")
        info = self._checkpoint_info
        prefix = info.prefix
        compute_dtype = self._compute_dtype
        avail_keys = set(sf.keys()) if keys is None else keys

        def _get(name: str) -> torch.Tensor:
            return sf.get_tensor(name)

        def _check_finite(t: torch.Tensor, name: str) -> torch.Tensor:
            if not torch.isfinite(t.float()).all():
                raise ValueError(f"Checkpoint tensor {name!r} contains non-finite (NaN/Inf) values")
            return t

        pqc_bias_key = (
            info.post_quant_conv_key[: -len(".weight")] + ".bias"
            if info.post_quant_conv_key is not None
            else None
        )
        if self.post_quant_conv is None and info.post_quant_conv_key is not None:
            self.post_quant_conv = nn.Conv3d(
                info.latent_channels,
                info.latent_channels,
                kernel_size=1,
                bias=(pqc_bias_key in avail_keys) if pqc_bias_key else False,
            )
        if self.decoder is None:
            block_biases = [
                {s: (f"{info.block_prefix}{i}.{s}.bias" in avail_keys) for s in _hp._BLOCK_LINEAR_SUFFIXES}
                for i in range(info.num_layers)
            ]
            self.decoder = _iv._H3DecoderCore(
                info,
                has_x_emb_bias=(f"{prefix}x_embedder.bias" in avail_keys),
                has_norm_out_bias=(f"{prefix}norm_out.bias" in avail_keys),
                has_proj_out_bias=(f"{prefix}proj_out.bias" in avail_keys),
                block_biases=block_biases,
            )

        with torch.no_grad():
            # 1. Load decoder wrapper dense weights (validated finite + aligned to compute_dtype)
            x_w = _check_finite(_get(f"{prefix}x_embedder.weight"), f"{prefix}x_embedder.weight")
            self.decoder.x_embedder.weight = nn.Parameter(
                x_w.to(dtype=compute_dtype), requires_grad=False
            )
            if self.decoder.x_embedder.bias is not None:
                x_b = _check_finite(_get(f"{prefix}x_embedder.bias"), f"{prefix}x_embedder.bias")
                self.decoder.x_embedder.bias = nn.Parameter(
                    x_b.to(dtype=compute_dtype), requires_grad=False
                )

            if self.decoder.register_tokens is not None:
                rt = _check_finite(_get(f"{prefix}register_tokens"), f"{prefix}register_tokens")
                if rt.ndim == 2:
                    rt = rt.unsqueeze(0)
                self.decoder.register_tokens = nn.Parameter(
                    rt.to(dtype=compute_dtype), requires_grad=False
                )

            no_w = _check_finite(_get(f"{prefix}norm_out.weight"), f"{prefix}norm_out.weight")
            self.decoder.norm_out.weight = nn.Parameter(
                no_w.to(dtype=compute_dtype), requires_grad=False
            )
            if self.decoder.norm_out.bias is not None:
                no_b = _check_finite(_get(f"{prefix}norm_out.bias"), f"{prefix}norm_out.bias")
                self.decoder.norm_out.bias = nn.Parameter(
                    no_b.to(dtype=compute_dtype), requires_grad=False
                )

            po_w = _check_finite(_get(f"{prefix}proj_out.weight"), f"{prefix}proj_out.weight")
            po_b = (
                _check_finite(_get(f"{prefix}proj_out.bias"), f"{prefix}proj_out.bias")
                if self.decoder.proj_out.bias is not None
                else None
            )
            keep_po_fp32 = compute_dtype == torch.float16 and (
                info.arch in _hp._IMAGE_VAE_ARCHES
                or float(po_w.float().abs().max().item()) > _hp._DEFAULT_PROJ_OUT_FP16_MAX
            )
            self.decoder._proj_out_keep_fp32 = keep_po_fp32
            po_dt = torch.float32 if keep_po_fp32 else compute_dtype
            self.decoder.proj_out.weight = nn.Parameter(po_w.to(dtype=po_dt), requires_grad=False)
            if po_b is not None:
                self.decoder.proj_out.bias = nn.Parameter(po_b.to(dtype=po_dt), requires_grad=False)

            # 2. Load post_quant_conv
            if self.post_quant_conv is not None and info.post_quant_conv_key is not None:
                pqc_w = _check_finite(_get(info.post_quant_conv_key), info.post_quant_conv_key)
                if pqc_w.ndim == 2:
                    pqc_w = pqc_w.view(info.latent_channels, info.latent_channels, 1, 1, 1)
                elif pqc_w.ndim == 4:
                    pqc_w = pqc_w.unsqueeze(2)
                self.post_quant_conv.weight = nn.Parameter(
                    pqc_w.to(dtype=compute_dtype), requires_grad=False
                )
                if self.post_quant_conv.bias is not None and pqc_bias_key is not None:
                    pqc_b = _check_finite(_get(pqc_bias_key), pqc_bias_key)
                    self.post_quant_conv.bias = nn.Parameter(
                        pqc_b.to(dtype=compute_dtype), requires_grad=False
                    )

            # 3. Load transformer blocks (INT8 ConvRot/plain or dense)
            def _load_linear(mod: nn.Module, base_k: str) -> None:
                w_t = _get(f"{base_k}.weight")
                b_key = f"{base_k}.bias"
                if isinstance(mod, Int8ConvRotLinear):
                    if w_t.dtype != torch.int8:
                        raise ValueError(f"Expected int8 weight for {base_k}.weight, got {w_t.dtype}")
                    if tuple(w_t.shape) != (mod.out_features, mod.in_features):
                        raise ValueError(
                            f"Weight shape mismatch for {base_k}.weight: "
                            f"got {tuple(w_t.shape)}, expected {(mod.out_features, mod.in_features)}"
                        )
                    ws_t = _check_finite(_get(f"{base_k}.weight_scale"), f"{base_k}.weight_scale").float()
                    if not (ws_t > 0).all():
                        raise ValueError(f"Non-positive weight_scale in {base_k}.weight_scale")
                    if ws_t.numel() == mod.out_features:
                        ws_t = ws_t.reshape(mod.out_features, 1)
                    elif ws_t.numel() == 1:
                        ws_t = ws_t.reshape(1)
                    else:
                        raise ValueError(
                            f"weight_scale numel mismatch in {base_k}.weight_scale: {ws_t.numel()}"
                        )
                    mod.weight = w_t.contiguous()
                    mod.weight_scale = ws_t.contiguous()
                    if mod.bias is not None:
                        b_t = _check_finite(_get(b_key), b_key)
                        if tuple(b_t.shape) != (mod.out_features,):
                            raise ValueError(
                                f"Bias shape mismatch for {b_key}: "
                                f"got {tuple(b_t.shape)}, expected {(mod.out_features,)}"
                            )
                        mod.bias = nn.Parameter(b_t.to(dtype=compute_dtype), requires_grad=False)
                elif isinstance(mod, nn.Linear):
                    if tuple(w_t.shape) != (mod.out_features, mod.in_features):
                        raise ValueError(
                            f"Weight shape mismatch for {base_k}.weight: "
                            f"got {tuple(w_t.shape)}, expected {(mod.out_features, mod.in_features)}"
                        )
                    w_f = _check_finite(w_t, f"{base_k}.weight")
                    mod.weight = nn.Parameter(w_f.to(dtype=compute_dtype), requires_grad=False)
                    if mod.bias is not None:
                        b_t = _check_finite(_get(b_key), b_key)
                        if tuple(b_t.shape) != (mod.out_features,):
                            raise ValueError(
                                f"Bias shape mismatch for {b_key}: "
                                f"got {tuple(b_t.shape)}, expected {(mod.out_features,)}"
                            )
                        mod.bias = nn.Parameter(b_t.to(dtype=compute_dtype), requires_grad=False)

            for i, blk in enumerate(self.decoder.blocks):
                b_pfx = f"{info.block_prefix}{i}."
                blk.norm1.weight = nn.Parameter(
                    _check_finite(_get(f"{b_pfx}norm1.weight"), f"{b_pfx}norm1.weight").to(dtype=compute_dtype),
                    requires_grad=False,
                )
                blk.norm2.weight = nn.Parameter(
                    _check_finite(_get(f"{b_pfx}norm2.weight"), f"{b_pfx}norm2.weight").to(dtype=compute_dtype),
                    requires_grad=False,
                )
                blk.scale1 = nn.Parameter(
                    _check_finite(_get(f"{b_pfx}scale1"), f"{b_pfx}scale1").to(dtype=compute_dtype),
                    requires_grad=False,
                )
                blk.scale2 = nn.Parameter(
                    _check_finite(_get(f"{b_pfx}scale2"), f"{b_pfx}scale2").to(dtype=compute_dtype),
                    requires_grad=False,
                )
                blk.attn.qk_norm_scale = blk.attn.qk_norm_scale.to(dtype=compute_dtype)
                _load_linear(blk.attn.to_qkv, f"{b_pfx}attn.to_qkv")
                _load_linear(blk.attn.to_out, f"{b_pfx}attn.to_out")
                _load_linear(blk.ff.w1, f"{b_pfx}ff.w1")
                _load_linear(blk.ff.w2, f"{b_pfx}ff.w2")

    def _uses_default_pixel_norm(self) -> bool:
        if "normalize_pixels" in self.__dict__:
            return False
        if type(self).normalize_pixels is not QuantFuncMiniMaxH3VideoVAE.normalize_pixels:
            return False
        if not isinstance(self.pixel_mean, torch.Tensor) or not isinstance(self.pixel_std, torch.Tensor):
            return False
        pm = self.pixel_mean.detach().to(device="cpu", dtype=torch.float32)
        ps = self.pixel_std.detach().to(device="cpu", dtype=torch.float32)
        ref_pm = torch.tensor(_hp.IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1, 1)
        ref_ps = torch.tensor(_hp.IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1, 1)
        return bool(torch.equal(pm, ref_pm) and torch.equal(ps, ref_ps))

    def _uses_native_latents_stats(self) -> bool:
        if "normalize_latents" in self.__dict__:
            return False
        if type(self).normalize_latents is not QuantFuncMiniMaxH3VideoVAE.normalize_latents:
            return False
        if not isinstance(self.latents_mean, torch.Tensor) or not isinstance(self.latents_std, torch.Tensor):
            return False
        lm = self.latents_mean.detach().to(device="cpu", dtype=torch.float32)
        ls = self.latents_std.detach().to(device="cpu", dtype=torch.float32)
        return bool(
            torch.equal(lm, self._native_latents_mean_init)
            and torch.equal(ls, self._native_latents_std_init)
        )

    def _ensure_decoder(self) -> None:
        with self._fallback_lock:
            if self.decoder is not None:
                return
            try:
                self._load_python_decoder_from_checkpoint()
                eff_dev = (
                    self.device
                    if _nv._is_physical_cuda_device(self.device) or self.device.type != "cuda"
                    else torch.device("cpu")
                )
                self.decoder = self.decoder.to(device=eff_dev, dtype=self._compute_dtype).eval()
                if self.post_quant_conv is not None:
                    self.post_quant_conv = self.post_quant_conv.to(
                        device=eff_dev, dtype=self._compute_dtype
                    ).eval()
            except BaseException:
                self.decoder = None
                self.post_quant_conv = None
                raise

    def _ensure_native_or_fallback(self, *, load_decoder: bool = True) -> bool:
        if self._native_handle is None:
            return False
        with self._fallback_lock:
            nh = self._native_handle
            if nh is None:
                return False
            if isinstance(nh, _nv._LazyNativeVaeHandle):
                nh._require_not_closed("ensure()")
            if self.device.type != "cuda":
                raise RuntimeError(
                    f"Native QuantFuncMiniMaxH3VideoVAE.ensure() requires a CUDA device, got {self.device}; "
                    "move back with `.to('cuda')`."
                )
            if isinstance(nh, _nv._NativeVaeHandle):
                nh._require_live("ensure()")
                return True
            try:
                nh.ensure()
                return True
            except UnsupportedError as exc:
                if self._checkpoint_info is not None and self._checkpoint_info.requires_native:
                    raise
                if self._require_native:
                    raise RuntimeError(str(exc)) from exc
                _hp._logger.info(
                    "QuantFuncMiniMaxH3VideoVAE native backend unsupported during lazy init, falling back to Python: %s",
                    exc,
                )
                target_dev = self.device
                if load_decoder:
                    try:
                        self._load_python_decoder_from_checkpoint()
                    except BaseException:
                        self.decoder = None
                        self.post_quant_conv = None
                        raise
                self._native_handle = None
                self._native_device = None
                self._qf_is_native_vae = False
                self.backend = "python"
                eff_dev = target_dev if _nv._is_physical_cuda_device(target_dev) else torch.device("cpu")
                nn.Module.to(self, device=eff_dev, dtype=self._compute_dtype)
                return False

    def ensure(self) -> bool:
        """Materialize the lazy native VAE handle, or transparently fall back to Python in ``auto`` mode."""
        return self._ensure_native_or_fallback()

    def _ensure_encoder(self) -> None:
        if self._checkpoint_info is not None and self._checkpoint_info.requires_native:
            raise UnsupportedError(
                "This MiniMax-H3 VAE checkpoint requires native qf_vae_encode and cannot fall back to the Python encoder."
            )
        if not self._has_encoder or (self.encoder is not None and self.quant_conv is not None):
            return
        if self._checkpoint_path is None or self._checkpoint_info is None:
            return
        with self._encoder_lock:
            if self.encoder is not None and self.quant_conv is not None:
                return
            _nv._validate_regular_safetensors_path(self._checkpoint_path)
            from safetensors import safe_open  # type: ignore[import-not-found]

            info = self._checkpoint_info
            enc = _iv.EncoderFCN3D(
                ch=info.encoder_ch,
                ch_mult=info.encoder_ch_mult,
                space_down=info.encoder_space_down,
                time_down=info.encoder_time_down,
                num_res_blocks=info.encoder_num_res_blocks,
                in_channels=info.in_channels,
                z_channels=info.latent_channels,
                double_z=True,
            )
            qc = nn.Conv3d(
                2 * info.latent_channels,
                2 * info.latent_channels,
                kernel_size=1,
                bias=self._has_qc_bias,
            )
            with safe_open(os.fspath(self._checkpoint_path), framework="pt", device="cpu") as sf:
                keys = set(sf.keys())
                if info.quant_conv_key is not None:
                    qc_w = sf.get_tensor(info.quant_conv_key)
                    if not torch.isfinite(qc_w.float()).all():
                        raise ValueError(f"Checkpoint tensor {info.quant_conv_key!r} contains non-finite values")
                    if qc_w.ndim == 2:
                        qc_w = qc_w.view(2 * info.latent_channels, 2 * info.latent_channels, 1, 1, 1)
                    elif qc_w.ndim == 4:
                        qc_w = qc_w.unsqueeze(2)
                    if tuple(qc_w.shape) != tuple(qc.weight.shape):
                        raise ValueError(
                            f"Checkpoint tensor {info.quant_conv_key!r} shape {tuple(qc_w.shape)} does not match "
                            f"expected {tuple(qc.weight.shape)}"
                        )
                    qc.weight = nn.Parameter(qc_w.to(dtype=self._compute_dtype), requires_grad=False)
                    qc_bias_key = info.quant_conv_key[: -len(".weight")] + ".bias"
                    if qc.bias is not None and qc_bias_key in keys:
                        qc_b = sf.get_tensor(qc_bias_key)
                        if not torch.isfinite(qc_b.float()).all():
                            raise ValueError(f"Checkpoint tensor {qc_bias_key!r} contains non-finite values")
                        if tuple(qc_b.shape) != tuple(qc.bias.shape):
                            raise ValueError(
                                f"Checkpoint tensor {qc_bias_key!r} shape {tuple(qc_b.shape)} does not match "
                                f"expected {tuple(qc.bias.shape)}"
                            )
                        qc.bias = nn.Parameter(qc_b.to(dtype=self._compute_dtype), requires_grad=False)
                enc_sd = _iv._build_encoder_state_dict(
                    enc,
                    sf.get_tensor,
                    keys,
                    self._checkpoint_path,
                    self._compute_dtype,
                )
                enc.load_state_dict(enc_sd, strict=True)
            eff_dev = self.device if _nv._is_physical_cuda_device(self.device) or self.device.type != "cuda" else torch.device("cpu")
            self.encoder = enc.to(device=eff_dev, dtype=self._compute_dtype).eval()
            self.quant_conv = qc.to(device=eff_dev, dtype=self._compute_dtype).eval()

    def _validate_encode_pixels_5d(self, x_5d: torch.Tensor, caller: str) -> None:
        if not torch.is_tensor(x_5d):
            raise ValueError(f"Expected Tensor input to {caller}, got {type(x_5d).__name__}")
        if not x_5d.is_floating_point():
            raise ValueError(
                f"Expected floating-point input tensor to {caller}, got dtype={x_5d.dtype}"
            )
        if x_5d.ndim != 5:
            raise ValueError(f"Expected 4D or 5D input tensor to {caller}, got shape {tuple(x_5d.shape)}")
        if x_5d.shape[0] <= 0 or x_5d.shape[1] != self.in_channels or x_5d.shape[2] <= 0:
            raise ValueError(
                f"Invalid input shape {tuple(x_5d.shape)} for {caller} "
                f"(expected [B, {self.in_channels}, T, H, W])"
            )
        if self._is_image_vae and x_5d.shape[2] != 1:
            raise ValueError(
                f"Image VAE {caller} requires T=1 for 5D inputs, got shape {tuple(x_5d.shape)}"
            )
        h, w = int(x_5d.shape[-2]), int(x_5d.shape[-1])
        if h < self.vae_ratio or w < self.vae_ratio or (h % self.vae_ratio) != 0 or (w % self.vae_ratio) != 0:
            raise ValueError(
                f"Input spatial dimensions ({h}, {w}) must be positive multiples of "
                f"spatial_compression_ratio ({self.vae_ratio})"
            )
        if not torch.isfinite(x_5d).all():
            raise ValueError(f"Input tensor to {caller} contains non-finite (NaN/Inf) values")

    def _encode_native(
        self,
        x_5d: torch.Tensor,
        *,
        caller: str = "encode()",
        apply_norm: bool = False,
        color_space: int = QF_VAE_COLOR_RAW,
    ) -> torch.Tensor:
        """Run native ``qf_vae_encode`` returning unnormalized posterior moments (or normalized latents when ``apply_norm=True``)."""
        if self._native_handle is None:
            raise UnsupportedError(f"QuantFuncMiniMaxH3VideoVAE.{caller}: no native handle bound")
        if isinstance(self._native_handle, _nv._LazyNativeVaeHandle):
            self._native_handle._require_not_closed(caller)
        elif isinstance(self._native_handle, _nv._NativeVaeHandle):
            self._native_handle._require_live(caller)
        if self.device.type != "cuda":
            raise UnsupportedError(
                f"Native QuantFuncMiniMaxH3VideoVAE.{caller} requires a CUDA device, got {self.device}; "
                "move back with `.to('cuda')`."
            )
        if not self._ensure_native_or_fallback(load_decoder=False):
            raise UnsupportedError(
                f"QuantFuncMiniMaxH3VideoVAE.{caller}: native VAE backend is unavailable"
            )
        nh = self._native_handle
        assert nh is not None
        _nv.bind_optional_vae_encode(nh.lib)
        if not _nv.has_native_vae_encode_api(nh.lib):
            raise UnsupportedError(
                "QuantFuncMiniMaxH3VideoVAE: loaded QuantFunc engine does not expose native qf_vae_encode C-API "
                "(requires Engine >= 0.0.28); run `quantfunc update`."
            )
        if not nh.has_encoder():
            raise RuntimeError(
                "Cannot call encode() on a decoder-only MiniMax-H3 VAE checkpoint (native handle reports no encoder)."
            )

        in_qf_dt = _hp._TORCH_TO_QF_VAE_DTYPE.get(x_5d.dtype)
        if in_qf_dt is None:
            x_in = x_5d.to(dtype=self._compute_dtype)
            in_qf_dt = _nv._require_qf_vae_dtype(x_in.dtype, role="pixels")
        else:
            x_in = x_5d
        if x_in.is_cuda and int(x_in.device.index or 0) != nh.device_id:
            x_in = x_in.to(device=torch.device("cuda", nh.device_id))
        if not x_in.is_contiguous():
            x_in = x_in.contiguous()

        out_torch_dtype = self._compute_dtype
        out_qf_dt = _nv._require_qf_vae_dtype(out_torch_dtype, role="latent")
        is_real_cdll = isinstance(nh.lib, ctypes.CDLL)
        if x_in.is_cuda or (is_real_cdll and torch.cuda.is_available()):
            out_dev = torch.device("cuda", nh.device_id)
        else:
            out_dev = torch.device("cpu")

        params = nh.new_encode_params()
        if apply_norm:
            flags = (int(params.flags) & ~QF_VAE_ENC_FLAG_RETURN_MOMENTS) | QF_VAE_ENC_FLAG_APPLY_LATENT_NORM
        else:
            # Explicitly clear APPLY_LATENT_NORM (defaulted by qf_default_vae_encode_params) before setting RETURN_MOMENTS.
            flags = (int(params.flags) & ~QF_VAE_ENC_FLAG_APPLY_LATENT_NORM) | QF_VAE_ENC_FLAG_RETURN_MOMENTS
        if not x_in.is_cuda:
            flags |= QF_VAE_ENC_FLAG_PIXELS_IS_HOST
        else:
            flags &= ~QF_VAE_ENC_FLAG_PIXELS_IS_HOST
        if out_dev.type != "cuda":
            flags |= QF_VAE_ENC_FLAG_OUTPUT_IS_HOST
        else:
            flags &= ~QF_VAE_ENC_FLAG_OUTPUT_IS_HOST

        params.pixels_in = int(x_in.data_ptr())
        params.latent_out = None
        params.latent_out_capacity = 0
        params.dims = (ctypes.c_int32 * 5)(*(int(d) for d in x_in.shape))
        params.pixels_dtype = int(in_qf_dt)
        params.out_dtype = int(out_qf_dt)
        params.in_layout = QF_VAE_LAYOUT_BCTHW
        params.color_space = int(color_space)
        params.flags = int(flags)
        params.tile_h = 0
        params.tile_w = 0
        params.tile_overlap = 0
        params.producer_stream = _nv._resolve_vae_producer_stream(x_in)
        opts_bytes = self._build_native_options_bytes()
        params._opts = opts_bytes
        params.options_json = opts_bytes

        queried_dims, queried_bytes = nh.query_encode_output_shape(params)
        if not all(d > 0 for d in queried_dims):
            raise RuntimeError(
                f"QuantFuncMiniMaxH3VideoVAE.{caller}: qf_vae_query_encode_output_shape returned invalid dims {queried_dims!r}"
            )
        if apply_norm:
            expected_norm_c = int(self.latent_channels)
            if int(queried_dims[1]) != expected_norm_c:
                raise RuntimeError(
                    f"QuantFuncMiniMaxH3VideoVAE.{caller}: expected {expected_norm_c} normalized latent channels "
                    f"(latent_channels={self.latent_channels}), got shape {queried_dims!r}"
                )
        else:
            expected_moments_c = 2 * int(self.latent_channels)
            if int(queried_dims[1]) != expected_moments_c:
                raise RuntimeError(
                    f"QuantFuncMiniMaxH3VideoVAE.{caller}: expected {expected_moments_c} posterior moment channels "
                    f"(2 * latent_channels={self.latent_channels}), got shape {queried_dims!r}"
                )
        out_buf = torch.empty(queried_dims, dtype=out_torch_dtype, device=out_dev)
        buf_bytes = int(out_buf.numel()) * int(out_buf.element_size())
        if queried_bytes > 0 and buf_bytes < queried_bytes:
            raise RuntimeError(
                f"Allocated encode output buffer ({buf_bytes} B) smaller than native required size ({queried_bytes} B)"
            )
        params.latent_out = int(out_buf.data_ptr())
        params.latent_out_capacity = buf_bytes
        try:
            nh.encode(params)
        except BaseException as exc:
            cleanup_on_oom(self, exc)
            raise
        return out_buf

    def _is_decoder_only_encode_blocked(self) -> bool:
        """Return True when encode must fail fast due to missing encoder weights."""
        if self.encoder is not None and self.quant_conv is not None:
            return False
        if self.arch == "crisp" and not self._has_encoder:
            return True
        is_req_native = bool(
            self._checkpoint_info is not None and self._checkpoint_info.requires_native
        )
        return (not is_req_native) and (not self._has_encoder)

    def _try_encode_native(
        self,
        x_5d: torch.Tensor,
        *,
        caller: str,
        apply_norm: bool = False,
        color_space: int = QF_VAE_COLOR_RAW,
    ) -> tuple[bool, torch.Tensor | None]:
        must_native = bool(
            self._require_native
            or (self._checkpoint_info is not None and self._checkpoint_info.requires_native)
        )
        if self._native_handle is None:
            if must_native:
                raise UnsupportedError(f"QuantFuncMiniMaxH3VideoVAE.{caller}: no native handle bound")
            return (False, None)
        if isinstance(self._native_handle, _nv._LazyNativeVaeHandle):
            self._native_handle._require_not_closed(caller)
        elif isinstance(self._native_handle, _nv._NativeVaeHandle):
            self._native_handle._require_live(caller)
        if self._is_decoder_only_encode_blocked():
            raise RuntimeError(
                "Cannot call encode() on a decoder-only MiniMax-H3 VAE checkpoint (missing encoder weights)."
            )
        if self.device.type != "cuda":
            if must_native:
                raise UnsupportedError(
                    f"Native QuantFuncMiniMaxH3VideoVAE.{caller} requires a CUDA device, got {self.device}; "
                    "move back with `.to('cuda')`."
                )
            return (False, None)
        if self._checkpoint_info is not None and int(self._checkpoint_info.encoder_conv_in_ndim) != 5:
            if must_native:
                raise UnsupportedError(
                    f"QuantFuncMiniMaxH3VideoVAE.{caller}: native qf_vae_encode requires 5D encoder weights, "
                    f"got {self._checkpoint_info.encoder_conv_in_ndim}D."
                )
            return (False, None)
        self._check_compute_supported(caller)
        if not self._ensure_native_or_fallback(load_decoder=False):
            return (False, None)
        nh = self._native_handle
        assert nh is not None
        _nv.bind_optional_vae_encode(nh.lib)
        if not _nv.has_native_vae_encode_api(nh.lib):
            if must_native:
                raise UnsupportedError(
                    "QuantFuncMiniMaxH3VideoVAE: loaded QuantFunc engine does not expose native qf_vae_encode C-API "
                    "(requires Engine >= 0.0.28); run `quantfunc update`."
                )
            return (False, None)
        if not nh.has_encoder():
            if must_native:
                raise RuntimeError(
                    "Cannot call encode() on a decoder-only MiniMax-H3 VAE checkpoint (native handle reports no encoder)."
                )
            return (False, None)
        try:
            out = self._encode_native(
                x_5d,
                caller=caller,
                apply_norm=apply_norm,
                color_space=color_space,
            )
            return (True, out)
        except UnsupportedError as exc:
            if must_native:
                raise
            _hp._logger.info(
                "QuantFuncMiniMaxH3VideoVAE.%s native encode unsupported, falling back to Python: %s",
                caller,
                exc,
            )
            return (False, None)

    def encode(
        self,
        x: torch.Tensor,
        return_dict: bool = True,
    ) -> AutoencoderKLOutput | tuple[DiagonalGaussianDistribution]:
        """Encode ImageNet-normalized pixels ``[B, 3, (T,) H, W]`` into unnormalized posterior moments."""
        if self._native_handle is not None:
            if isinstance(self._native_handle, _nv._LazyNativeVaeHandle):
                self._native_handle._require_not_closed("encode()")
            elif isinstance(self._native_handle, _nv._NativeVaeHandle):
                self._native_handle._require_live("encode()")
        if self._is_decoder_only_encode_blocked():
            raise RuntimeError(
                "Cannot call encode() on a decoder-only MiniMax-H3 VAE checkpoint (missing encoder weights)."
            )
        if not torch.is_tensor(x):
            raise ValueError(f"Expected Tensor input to encode(), got {type(x).__name__}")
        if x.ndim == 4:
            x_5d = x.unsqueeze(2)
        elif x.ndim == 5:
            x_5d = x
        else:
            raise ValueError(f"Expected 4D or 5D input tensor to encode(), got shape {tuple(x.shape)}")
        self._validate_encode_pixels_5d(x_5d, "encode()")
        self._check_compute_supported("encode()")

        handled, native_moments = self._try_encode_native(
            x_5d,
            caller="encode()",
            apply_norm=False,
            color_space=QF_VAE_COLOR_RAW,
        )
        if handled:
            assert native_moments is not None
            posterior = _hp.DiagonalGaussianDistribution(native_moments)
            if not return_dict:
                return (posterior,)
            return _hp.AutoencoderKLOutput(latent_dist=posterior)

        self._ensure_encoder()
        if self.encoder is None or self.quant_conv is None:
            raise RuntimeError(
                "Cannot call encode() on a decoder-only MiniMax-H3 VAE checkpoint (missing encoder weights)."
            )

        if x_5d.shape[2] == 1:
            moments = self._adaptive_encode(x_5d)[:, :, -1:, :, :]
        else:
            z_list: list[torch.Tensor] = []
            num_clips = math.ceil(x_5d.shape[2] / self.clip_length)
            for i in range(num_clips):
                clip_x = x_5d[:, :, i * self.clip_length : (i + 1) * self.clip_length, :, :]
                if clip_x.shape[2] < self.clip_length:
                    pad_f = clip_x[:, :, -1:, :, :].repeat(1, 1, self.clip_length - clip_x.shape[2], 1, 1)
                    clip_x = torch.cat((clip_x, pad_f), dim=2)
                z_list.append(self._adaptive_encode(clip_x))
            moments = torch.cat(z_list, dim=2)
            if self.token_drop > 0:
                moments = moments[:, :, : -self.token_drop, :, :]

        posterior = _hp.DiagonalGaussianDistribution(moments)
        if not return_dict:
            return (posterior,)
        return _hp.AutoencoderKLOutput(latent_dist=posterior)

    def _normalize_latent_for_decode(self, z: torch.Tensor, caller: str) -> tuple[torch.Tensor, bool]:
        """Validate latent tensor and normalize image-VAE 4D ``[B, C, H, W]`` to 5D ``[B, C, 1, H, W]``."""
        if self._is_image_vae:
            if z.ndim == 4:
                z_5d = z.unsqueeze(2)
                was_4d = True
            elif z.ndim == 5:
                if int(z.shape[2]) != 1:
                    raise ValueError(
                        f"Image VAE {caller} requires T=1 for 5D latents, got shape {tuple(z.shape)}"
                    )
                z_5d = z
                was_4d = False
            else:
                raise ValueError(
                    f"Expected 4D or 5D latent tensor to {caller}, got shape {tuple(z.shape)}"
                )
        else:
            if z.ndim != 5:
                raise ValueError(f"Expected 5D latent tensor to {caller}, got shape {tuple(z.shape)}")
            z_5d = z
            was_4d = False

        if (
            z_5d.shape[0] <= 0
            or z_5d.shape[1] != self.latent_channels
            or z_5d.shape[2] <= 0
            or z_5d.shape[3] <= 0
            or z_5d.shape[4] <= 0
        ):
            raise ValueError(
                f"Invalid latent shape {tuple(z.shape)} for {caller} "
                f"(expected [B, {self.latent_channels}, T, H, W] with positive sizes)"
            )
        if not torch.isfinite(z_5d).all():
            raise ValueError(f"Input latent tensor to {caller} contains non-finite (NaN/Inf) values")
        return z_5d, was_4d

    def _validate_latent_tensor(self, z: torch.Tensor, caller: str) -> None:
        self._normalize_latent_for_decode(z, caller)

    def set_parallel_rank_pin(self, rank: int | None) -> int | None:
        """Pin native VAE decode calls to a multi-GPU rank (>= 0), or clear with None/-1."""
        if rank is None:
            prev = self._parallel_rank_pin
            self._parallel_rank_pin = None
            return prev
        if isinstance(rank, bool) or not isinstance(rank, int) or rank < -1:
            raise ValueError(f"parallel_rank_pin must be int >= -1 or None, got {rank!r}")
        prev = self._parallel_rank_pin
        self._parallel_rank_pin = None if rank < 0 else int(rank)
        return prev

    def _build_native_options_bytes(self, *, parallel_rank_pin: int | None = None) -> bytes | None:
        pin = self._parallel_rank_pin if parallel_rank_pin is None else int(parallel_rank_pin)
        if pin is None or pin < 0:
            return None
        return json.dumps({"parallel_rank_pin": int(pin)}, separators=(",", ":")).encode("utf-8")

    def _decode_native(
        self,
        z: torch.Tensor,
        *,
        caller: str,
        apply_denorm: bool,
        color_space: int,
        out_torch_dtype: torch.dtype,
        tile_h: int = 0,
        tile_w: int = 0,
        tile_overlap: int = 0,
        tile_t: int = 0,
        _validate: bool = True,
        parallel_rank_pin: int | None = None,
    ) -> torch.Tensor:
        if self._native_handle is None:
            raise RuntimeError(f"QuantFuncMiniMaxH3VideoVAE.{caller}: no native handle bound")
        self._native_handle._require_live(caller)
        if self.device.type != "cuda":
            raise RuntimeError(
                f"Native QuantFuncMiniMaxH3VideoVAE.{caller} requires a CUDA device, got {self.device}; "
                "move back with `.to('cuda')`."
            )
        if _validate:
            z_5d, was_4d = self._normalize_latent_for_decode(z, caller)
        else:
            was_4d = self._is_image_vae and z.ndim == 4
            z_5d = z.unsqueeze(2) if was_4d else z
        self._check_compute_supported(caller)

        in_qf_dt = _hp._TORCH_TO_QF_VAE_DTYPE.get(z_5d.dtype)
        if in_qf_dt is None:
            z_in = z_5d.to(dtype=self._compute_dtype)
            in_qf_dt = _nv._require_qf_vae_dtype(z_in.dtype, role="latent")
        else:
            z_in = z_5d
        if z_in.is_cuda and int(z_in.device.index or 0) != self._native_handle.device_id:
            z_in = z_in.to(device=torch.device("cuda", self._native_handle.device_id))
        if not z_in.is_contiguous():
            z_in = z_in.contiguous()

        out_qf_dt = _nv._require_qf_vae_dtype(out_torch_dtype, role="output")

        is_real_cdll = isinstance(self._native_handle.lib, ctypes.CDLL)
        if z_in.is_cuda or (is_real_cdll and torch.cuda.is_available()):
            out_dev = torch.device("cuda", self._native_handle.device_id)
        else:
            out_dev = torch.device("cpu")

        flags = 0
        if apply_denorm:
            flags |= QF_VAE_FLAG_APPLY_LATENT_DENORM
        if int(z_in.shape[2]) == 1 and not self._is_image_vae:
            flags |= QF_VAE_FLAG_STILL_FRAME_SINGLE
        if not z_in.is_cuda:
            flags |= QF_VAE_FLAG_LATENT_IS_HOST
        if out_dev.type != "cuda":
            flags |= QF_VAE_FLAG_OUTPUT_IS_HOST

        params = self._native_handle.new_decode_params()
        params.latent_in = int(z_in.data_ptr())
        params.pixels_out = None
        params.pixels_out_capacity = 0
        params.dims = (ctypes.c_int32 * 5)(*(int(d) for d in z_in.shape))
        params.latent_dtype = int(in_qf_dt)
        params.out_dtype = int(out_qf_dt)
        params.out_layout = QF_VAE_LAYOUT_BCTHW
        params.color_space = int(color_space)
        params.temporal_mode = QF_VAE_TEMPORAL_AUTO
        params.flags = int(flags)
        params.t_global_offset = 0
        params.tile_h = int(tile_h)
        params.tile_w = int(tile_w)
        params.tile_overlap = int(tile_overlap)
        params.tile_t = int(tile_t)
        opts_bytes = self._build_native_options_bytes(parallel_rank_pin=parallel_rank_pin)
        params.producer_stream = _nv._resolve_vae_producer_stream(z_in)
        params.options_json = opts_bytes

        queried_dims, queried_bytes = self._native_handle.query_output_shape(params)
        out_shape = (
            queried_dims
            if all(d > 0 for d in queried_dims)
            else self.decode_output_shape(z_in.shape)
        )
        out_buf = torch.empty(out_shape, dtype=out_torch_dtype, device=out_dev)
        buf_bytes = int(out_buf.numel()) * int(out_buf.element_size())
        if queried_bytes > 0 and buf_bytes < queried_bytes:
            raise RuntimeError(
                f"Allocated output buffer ({buf_bytes} B) smaller than native required size ({queried_bytes} B)"
            )
        params.pixels_out = int(out_buf.data_ptr())
        params.pixels_out_capacity = buf_bytes
        try:
            self._native_handle.decode(params)
        except BaseException as exc:
            cleanup_on_oom(self, exc)
            raise
        return out_buf.squeeze(2) if was_4d else out_buf

    def decode(
        self,
        z: torch.Tensor,
        return_dict: bool = True,
        *,
        parallel_rank_pin: int | None = None,
    ) -> DecoderOutput | tuple[torch.Tensor]:
        """Decode already-denormalized latents ``[B, C, (T,) H, W]`` into ImageNet-normalized samples."""
        if self._native_handle is not None:
            if isinstance(self._native_handle, _nv._LazyNativeVaeHandle):
                self._native_handle._require_not_closed("decode()")
            if self.device.type != "cuda":
                raise RuntimeError(
                    f"Native QuantFuncMiniMaxH3VideoVAE.decode() requires a CUDA device, got {self.device}; "
                    "move back with `.to('cuda')`."
                )
            z_5d, was_4d = self._normalize_latent_for_decode(z, "decode()")
            self._check_compute_supported("decode()")
            if self._ensure_native_or_fallback():
                sample = self._decode_native(
                    z_5d,
                    caller="decode()",
                    apply_denorm=False,
                    color_space=QF_VAE_COLOR_RAW,
                    out_torch_dtype=self._compute_dtype,
                    _validate=False,
                    parallel_rank_pin=parallel_rank_pin,
                )
                if was_4d:
                    sample = sample.squeeze(2)
                if not return_dict:
                    return (sample,)
                return _hp.DecoderOutput(sample=sample)

        if self._require_native or (
            self._checkpoint_info is not None and self._checkpoint_info.requires_native
        ):
            raise UnsupportedError(
                "QuantFuncMiniMaxH3VideoVAE.decode(): native CUDA execution is required and Python fallback is disabled."
            )

        z_5d, was_4d = self._normalize_latent_for_decode(z, "decode()")
        self._check_compute_supported("decode()")
        if self.arch == "crisp":
            raise UnsupportedError(
                "QuantFuncMiniMaxH3VideoVAE.decode(): CrispVAE requires native CUDA execution and has no Python fallback."
            )
        self._ensure_decoder()

        if self.arch == "sol":
            sample = self._decode_sol(z_5d)
        else:
            sample = self._decode_vit3d(z_5d)
        if was_4d:
            sample = sample.squeeze(2)

        if not return_dict:
            return (sample,)
        return _hp.DecoderOutput(sample=sample)

    def decode_tiled(
        self,
        z: torch.Tensor,
        *,
        tile_x: int | None = None,
        tile_y: int | None = None,
        overlap: int | None = None,
        tile_t: int | None = None,
        return_dict: bool = True,
    ) -> DecoderOutput | tuple[torch.Tensor]:
        """Tiled decode with latent-grid ``tile_x``/``tile_y``/``overlap`` (supports ``overlap == 0``)."""
        if self._native_handle is not None:
            if isinstance(self._native_handle, _nv._LazyNativeVaeHandle):
                self._native_handle._require_not_closed("decode_tiled()")
            if self.device.type != "cuda":
                raise RuntimeError(
                    f"Native QuantFuncMiniMaxH3VideoVAE.decode_tiled() requires a CUDA device, got {self.device}; "
                    "move back with `.to('cuda')`."
                )
            z_5d, was_4d = self._normalize_latent_for_decode(z, "decode_tiled()")
            for name, val, min_val in (
                ("tile_x", tile_x, 1),
                ("tile_y", tile_y, 1),
                ("overlap", overlap, 0),
                ("tile_t", tile_t, 0),
            ):
                if val is not None:
                    if isinstance(val, bool) or not isinstance(val, int) or val < min_val:
                        raise ValueError(f"{name} must be an int >= {min_val}, got {val!r}")
            self._check_compute_supported("decode_tiled()")
            if self._ensure_native_or_fallback():
                _b, _c, t_lat, h_lat, w_lat = (int(v) for v in z_5d.shape)
                is_native_rope_capped = (
                    self.arch not in ("sol", "crisp")
                    and self.sealed_arch_hint not in ("minimax_h3_sol", "minimax_h3_crisp")
                )
                max_tile_lat = max(1, int(self.tile_size) // max(1, int(self.vae_ratio)))
                if tile_x is not None or tile_y is not None:
                    th_lat = h_lat if tile_y is None else min(h_lat, int(tile_y))
                    tw_lat = w_lat if tile_x is None else min(w_lat, int(tile_x))
                    if is_native_rope_capped:
                        th_lat = min(th_lat, max_tile_lat)
                        tw_lat = min(tw_lat, max_tile_lat)
                        edge_min = min(th_lat, tw_lat)
                        max_ov = min(max(0, edge_min - 1), max(1, (edge_min - 1) // 2))
                        ov_lat = 0 if overlap is None else min(int(overlap), max_ov)
                    else:
                        ov_lat = 0 if overlap is None else min(int(overlap), max(0, min(th_lat, tw_lat) - 1))
                else:
                    th_lat = 0
                    tw_lat = 0
                    ov_lat = 0
                tt_lat = 0 if (t_lat == 1 or tile_t is None or int(tile_t) == 0) else min(t_lat, int(tile_t))
                sample = self._decode_native(
                    z_5d,
                    caller="decode_tiled()",
                    apply_denorm=False,
                    color_space=QF_VAE_COLOR_RAW,
                    out_torch_dtype=self._compute_dtype,
                    tile_h=th_lat,
                    tile_w=tw_lat,
                    tile_overlap=ov_lat,
                    tile_t=tt_lat,
                    _validate=False,
                )
                if was_4d:
                    sample = sample.squeeze(2)
                if not return_dict:
                    return (sample,)
                return _hp.DecoderOutput(sample=sample)

        if self._require_native or (
            self._checkpoint_info is not None and self._checkpoint_info.requires_native
        ):
            raise UnsupportedError(
                "QuantFuncMiniMaxH3VideoVAE.decode_tiled(): native CUDA execution is required and Python fallback is disabled."
            )

        if self.arch == "crisp":
            raise UnsupportedError(
                "QuantFuncMiniMaxH3VideoVAE.decode_tiled(): CrispVAE requires native CUDA execution and has no Python fallback."
            )
        z_5d, was_4d = self._normalize_latent_for_decode(z, "decode_tiled()")
        self._check_compute_supported("decode_tiled()")
        self._ensure_decoder()

        if self.arch == "sol":
            h_lat, w_lat = z_5d.shape[-2], z_5d.shape[-1]
            th = h_lat if tile_y is None else max(1, min(h_lat, int(tile_y)))
            tw = w_lat if tile_x is None else max(1, min(w_lat, int(tile_x)))
            ov = 0 if overlap is None else max(0, int(overlap))
            ov_h = min(ov, max(0, th - 1))
            ov_w = min(ov, max(0, tw - 1))
            still_frame = z_5d.shape[2] == 1
            z_dev = z_5d.to(device=self.device, dtype=self._compute_dtype)
            budget = self._current_budget_bytes(self.device)
            if still_frame:
                z_rep = z_dev.repeat(1, 1, self.decoder.time_block, 1, 1)
                sample = self._decode_sol_spatial_tiled(
                    z_rep,
                    t_global_offset=0,
                    tile_h_lat=th,
                    tile_w_lat=tw,
                    overlap_h_lat=ov_h,
                    overlap_w_lat=ov_w,
                    budget_bytes=budget,
                    emit_t_len=1,
                )
            else:
                t_len = z_dev.shape[2]
                ct = t_len if tile_t is None else max(1, int(tile_t))
                parts: list[torch.Tensor] = []
                for t0 in range(0, t_len, ct):
                    parts.append(
                        self._decode_sol_spatial_tiled(
                            z_dev[:, :, t0 : t0 + ct, :, :],
                            t_global_offset=t0,
                            tile_h_lat=th,
                            tile_w_lat=tw,
                            overlap_h_lat=ov_h,
                            overlap_w_lat=ov_w,
                            budget_bytes=budget,
                        )
                    )
                sample = torch.cat(parts, dim=2) if len(parts) > 1 else parts[0]
        else:
            ts_lat = tile_x if tile_x is not None else tile_y
            req_ts_px = self.tile_size if ts_lat is None else max(1, int(ts_lat)) * self.vae_ratio
            ts_px = min(req_ts_px, self.tile_size)
            ov_px = (
                min(self.tile_overlap_min, max(0, ts_px - self.vae_ratio))
                if overlap is None
                else min(max(0, int(overlap)) * self.vae_ratio, max(0, ts_px - self.vae_ratio))
            )
            sample = self._decode_vit3d(z_5d, tile_size=ts_px, overlap_min=ov_px, force_tiling=True)
        if was_4d:
            sample = sample.squeeze(2)

        if not return_dict:
            return (sample,)
        return _hp.DecoderOutput(sample=sample)

    def decode_normalized_latents_to_pixels(
        self,
        z_norm: torch.Tensor,
        *,
        clamp: bool = True,
        parallel_rank_pin: int | None = None,
    ) -> torch.Tensor:
        """End-to-end standalone decode: normalized latents -> FP32 ``[0, 1]`` RGB pixels."""
        z_5d, was_4d = self._normalize_latent_for_decode(z_norm, "decode_normalized_latents_to_pixels()")
        if self._native_handle is not None:
            if isinstance(self._native_handle, _nv._LazyNativeVaeHandle):
                self._native_handle._require_not_closed("decode_normalized_latents_to_pixels()")
            if self.device.type != "cuda":
                raise RuntimeError(
                    f"Native QuantFuncMiniMaxH3VideoVAE.decode_normalized_latents_to_pixels() requires a CUDA device, got {self.device}; "
                    "move back with `.to('cuda')`."
                )
            self._check_compute_supported("decode_normalized_latents_to_pixels()")
            if self._ensure_native_or_fallback():
                if clamp:
                    px = self._decode_native(
                        z_5d,
                        caller="decode_normalized_latents_to_pixels()",
                        apply_denorm=True,
                        color_space=QF_VAE_COLOR_RGB_01,
                        out_torch_dtype=torch.float32,
                        _validate=False,
                        parallel_rank_pin=parallel_rank_pin,
                    )
                else:
                    raw = self._decode_native(
                        z_5d,
                        caller="decode_normalized_latents_to_pixels()",
                        apply_denorm=True,
                        color_space=QF_VAE_COLOR_RAW,
                        out_torch_dtype=torch.float32,
                        _validate=False,
                        parallel_rank_pin=parallel_rank_pin,
                    )
                    px = self.denormalize_pixels(raw, clamp=False)
                return px.squeeze(2) if was_4d else px

        z_denorm = self.denormalize_latents(z_5d)
        raw = self.decode(z_denorm, return_dict=True).sample
        px = self.denormalize_pixels(raw, clamp=clamp)
        return px.squeeze(2) if was_4d else px

    def encode_pixels_to_normalized_latents(
        self,
        pixels_0_1: torch.Tensor,
        *,
        sample: bool = False,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """End-to-end standalone encode: ``[0, 1]`` RGB pixels -> normalized latents."""
        if not torch.is_tensor(pixels_0_1):
            raise ValueError(
                f"Expected Tensor input to encode_pixels_to_normalized_latents(), got {type(pixels_0_1).__name__}"
            )
        if pixels_0_1.ndim not in (4, 5):
            raise ValueError(
                f"Expected 4D [B, 3, H, W] or 5D [B, 3, T, H, W] pixels, got shape {tuple(pixels_0_1.shape)}"
            )
        if pixels_0_1.dtype == torch.uint8:
            pixels_f = pixels_0_1.float() / _hp._UINT8_MAX
        elif not pixels_0_1.is_floating_point():
            raise ValueError(
                f"Expected floating-point or uint8 pixel tensor, got dtype={pixels_0_1.dtype}"
            )
        else:
            pixels_f = pixels_0_1
        was_4d = pixels_f.ndim == 4
        x_5d = pixels_f.unsqueeze(2) if was_4d else pixels_f
        self._validate_encode_pixels_5d(x_5d, "encode_pixels_to_normalized_latents()")
        if self._native_handle is not None:
            if isinstance(self._native_handle, _nv._LazyNativeVaeHandle):
                self._native_handle._require_not_closed("encode_pixels_to_normalized_latents()")
            elif isinstance(self._native_handle, _nv._NativeVaeHandle):
                self._native_handle._require_live("encode_pixels_to_normalized_latents()")
        if self._is_decoder_only_encode_blocked():
            raise RuntimeError(
                "Cannot call encode() on a decoder-only MiniMax-H3 VAE checkpoint (missing encoder weights)."
            )

        x_norm_5d: torch.Tensor | None = None
        if not sample and self._native_handle is not None:
            use_rgb01 = self._uses_default_pixel_norm()
            use_apply_norm = self._uses_native_latents_stats()
            if use_rgb01:
                x_in = x_5d
            else:
                x_norm_5d = self.normalize_pixels(x_5d)
                self._validate_encode_pixels_5d(x_norm_5d, "encode_pixels_to_normalized_latents()")
                x_in = x_norm_5d
            color_space = QF_VAE_COLOR_RGB_01 if use_rgb01 else QF_VAE_COLOR_RAW
            handled, out = self._try_encode_native(
                x_in,
                caller="encode_pixels_to_normalized_latents()",
                apply_norm=use_apply_norm,
                color_space=color_space,
            )
            if handled:
                assert out is not None
                if not use_apply_norm:
                    raw_lat = _hp.DiagonalGaussianDistribution(out).mode()
                    out = self.normalize_latents(raw_lat)
                return out.squeeze(2) if was_4d else out

        x_norm = x_norm_5d if x_norm_5d is not None else self.normalize_pixels(pixels_f)
        posterior = self.encode(x_norm, return_dict=True).latent_dist
        raw_lat = posterior.sample(generator=generator) if sample else posterior.mode()
        return self.normalize_latents(raw_lat)

    # ── Checkpoint loading factory ───────────────────────────────────────────

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | os.PathLike[str],
        *,
        torch_dtype: torch.dtype | str | None = None,
        dtype: torch.dtype | str | None = "auto",
        device: torch.device | str | None = None,
        attention_mode: str = "auto",
        sparse_attention: str | bool = "auto",
        vram_budget_bytes: int | None = None,
        pinned_memory: bool = False,
        offload_mode: str = "auto",
        vram_budget_mb: int = 0,
        lazy: bool = True,
        tiling: bool = True,
        tile_size: int | None = None,
        tile_overlap_min: int | None = None,
        filename: str | None = None,
        source: str = "auto",
        revision: str | None = None,
        subfolder: str | None = None,
        cache_dir: str | os.PathLike[str] | None = None,
        token: str | None = None,
        api_key: str | None = None,
        server_url: str | None = None,
        license_path: str | os.PathLike[str] | None = None,
        backend: str = "auto",
        require_native: bool | None = None,
        parallel: ParallelConfig | Mapping[str, Any] | None = None,
        devices: int | Sequence[int] | str | None = None,
        gpu_devices: int | Sequence[int] | str | None = None,
    ) -> QuantFuncMiniMaxH3VideoVAE:
        """Load a MiniMax-H3 Video/Image VAE from a ``.safetensors`` file or Hub repository."""
        if require_native is not None and not isinstance(require_native, bool):
            raise ValueError(f"require_native must be bool or None, got {require_native!r}")
        eff_backend = _nv.resolve_vae_backend(backend)
        if require_native is True and eff_backend == "python":
            raise UnsupportedError(
                "QuantFuncMiniMaxH3VideoVAE: require_native=True conflicts with backend='python'."
            )
        if require_native is False and eff_backend == "native":
            raise UnsupportedError(
                "QuantFuncMiniMaxH3VideoVAE: require_native=False conflicts with backend='native'."
            )
        if require_native is True and eff_backend == "auto":
            eff_backend = "native"
        eff_par = normalize_parallel_config(parallel, devices=devices, gpu_devices=gpu_devices)
        attention_mode, norm_sparse = _hp._validate_attention_and_sparse(attention_mode, sparse_attention)
        opts_require_native = _hp._options_require_native(attention_mode, norm_sparse)
        if not isinstance(lazy, bool):
            raise ValueError(f"lazy must be bool, got {lazy!r}")
        pinned_memory, offload_mode, vram_budget_mb = validate_runtime_memory_options(
            pinned_memory=pinned_memory,
            offload_mode=offload_mode,
            vram_budget_mb=vram_budget_mb,
        )
        eff_budget_mb = _nv._resolve_vae_vram_budget_mb(vram_budget_bytes, vram_budget_mb)
        eff_vram_budget_bytes = (
            vram_budget_bytes
            if vram_budget_bytes is not None
            else (vram_budget_mb << 20 if vram_budget_mb > 0 else None)
        )

        raw_path = Path(os.path.expanduser(os.fspath(pretrained_model_name_or_path)))
        if (raw_path.exists() or raw_path.is_symlink()) and not raw_path.is_dir():
            ckpt_path = raw_path
        else:
            ckpt_path = resolve_checkpoint(
                pretrained_model_name_or_path,
                filename=filename,
                source=source,
                revision=revision,
                subfolder=subfolder,
                cache_dir=cache_dir,
                token=token,
            )

        info = _hp.detect_minimax_h3_vae_checkpoint(ckpt_path)
        if require_native is False and info.requires_native:
            raise UnsupportedError(
                f"QuantFuncMiniMaxH3VideoVAE: this MiniMax-H3 VAE checkpoint ({info.arch}) requires "
                "native CUDA execution (require_native=False is unsupported)."
            )

        auto_cuda_candidate = False
        if device is not None:
            target_device = torch.device(device)
            if (
                target_device.type == "cuda"
                and target_device.index is None
                and eff_par is not None
                and eff_par.devices
            ):
                target_device = torch.device("cuda", eff_par.primary_device)
        elif eff_par is not None and eff_par.devices and (torch.cuda.is_available() or eff_backend == "native"):
            target_device = torch.device("cuda", eff_par.primary_device)
        elif (info.requires_native or opts_require_native or eff_backend == "native") and torch.cuda.is_available():
            target_device = torch.device("cuda")
        elif eff_backend == "auto" and attention_mode != "sdpa" and torch.cuda.is_available():
            target_device = torch.device("cuda")
            auto_cuda_candidate = True
        else:
            target_device = torch.device("cpu")

        if torch_dtype is not None and dtype not in (None, "auto"):
            dt_a = _iv.resolve_vae_compute_dtype(torch_dtype, target_device)
            dt_b = _iv.resolve_vae_compute_dtype(dtype, target_device)
            if dt_a != dt_b:
                raise ValueError(f"Conflicting torch_dtype={torch_dtype!r} and dtype={dtype!r}")
            compute_dtype = dt_a
        else:
            compute_dtype = _iv.resolve_vae_compute_dtype(
                torch_dtype if torch_dtype is not None else dtype,
                target_device,
            )

        try:
            from safetensors import safe_open  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Loading MiniMax-H3 VAE checkpoints requires `safetensors`. "
                "Install `quantfunc[vae-fast]` or `pip install safetensors`."
            ) from exc

        _nv._validate_regular_safetensors_path(ckpt_path)
        with safe_open(os.fspath(ckpt_path), framework="pt", device="cpu") as sf:
            keys = set(sf.keys())

            def _get(name: str) -> torch.Tensor:
                return sf.get_tensor(name)

            def _check_finite(t: torch.Tensor, name: str) -> torch.Tensor:
                if not torch.isfinite(t.float()).all():
                    raise ValueError(f"Checkpoint tensor {name!r} contains non-finite (NaN/Inf) values")
                return t

            prefix = info.prefix
            pqc_bias_key = (
                info.post_quant_conv_key[: -len(".weight")] + ".bias"
                if info.post_quant_conv_key is not None
                else None
            )
            qc_bias_key = (
                info.quant_conv_key[: -len(".weight")] + ".bias"
                if info.quant_conv_key is not None
                else None
            )

            # Resolve latents_mean / latents_std (priority: checkpoint tensor -> metadata -> default)
            lat_mean_list: list[float] | None = None
            lat_std_list: list[float] | None = None
            if "latents_mean" in keys:
                lm_raw = _check_finite(_get("latents_mean"), "latents_mean").float().reshape(-1)
                if lm_raw.numel() != info.latent_channels:
                    raise ValueError(
                        f"latents_mean length {lm_raw.numel()} != latent_channels {info.latent_channels}"
                    )
                lat_mean_list = lm_raw.tolist()
            if "latents_std" in keys:
                ls_raw = _check_finite(_get("latents_std"), "latents_std").float().reshape(-1)
                if ls_raw.numel() != info.latent_channels:
                    raise ValueError(
                        f"latents_std length {ls_raw.numel()} != latent_channels {info.latent_channels}"
                    )
                if not (ls_raw > 0).all():
                    raise ValueError("Checkpoint latents_std contains non-positive values")
                lat_std_list = ls_raw.tolist()

            eff_lm, eff_ls = _nv._resolve_latents_stats(info, lat_mean_list, lat_std_list)
            _nv._validate_fp32_latents_stats(info.latent_channels, eff_lm, eff_ls)
            native_handle = _nv._try_load_native_vae_handle(
                info,
                ckpt_path,
                target_device,
                compute_dtype,
                dtype_arg=torch_dtype if torch_dtype is not None else dtype,
                attention_mode=attention_mode,
                sparse_attention=norm_sparse,
                eff_backend=eff_backend,
                vram_budget_bytes=None,
                latents_mean=eff_lm,
                latents_std=eff_ls,
                pinned_memory=pinned_memory,
                offload_mode=offload_mode,
                vram_budget_mb=eff_budget_mb,
                lazy=lazy,
                parallel_cfg=eff_par,
                cache_dir=cache_dir,
                api_key=api_key,
                server_url=server_url,
                license_path=license_path,
            )
            if native_handle is not None:
                try:
                    model = cls(
                        info,
                        attention_mode=attention_mode,
                        sparse_attention=norm_sparse,
                        compute_dtype=compute_dtype,
                        tiling=tiling,
                        tile_size=tile_size,
                        tile_overlap_min=tile_overlap_min,
                        vram_budget_bytes=eff_vram_budget_bytes,
                        has_qc_bias=(qc_bias_key in keys) if qc_bias_key else False,
                        latents_mean=eff_lm,
                        latents_std=eff_ls,
                        native_handle=native_handle,
                        native_device=torch.device("cuda", native_handle.device_id),
                        checkpoint_path=ckpt_path,
                        require_native=(
                            (eff_backend == "native")
                            or (require_native is True)
                            or info.requires_native
                            or opts_require_native
                        ),
                    )
                    if target_device.type != "cuda" or _nv._is_physical_cuda_device(
                        torch.device("cuda", native_handle.device_id)
                    ):
                        # Align device without overriding explicit dtype='auto' on lazy native handles
                        model.to(device=target_device)
                    model.eval()
                    return model
                except BaseException:
                    try:
                        native_handle.destroy()
                    except Exception:
                        pass
                    raise

            if info.requires_native:
                raise UnsupportedError(
                    "QuantFuncMiniMaxH3VideoVAE: this MiniMax-H3 VAE checkpoint requires the native QuantFunc CUDA engine; "
                    "Python fallback is not supported."
                )
            if opts_require_native:
                raise UnsupportedError(
                    f"QuantFuncMiniMaxH3VideoVAE: attention_mode={attention_mode!r}, sparse_attention={norm_sparse!r} "
                    "requires the native QuantFunc CUDA engine; Python fallback is not supported."
                )

            if auto_cuda_candidate:
                target_device = torch.device("cpu")
                if torch_dtype is not None and dtype not in (None, "auto"):
                    dt_a = _iv.resolve_vae_compute_dtype(torch_dtype, target_device)
                    dt_b = _iv.resolve_vae_compute_dtype(dtype, target_device)
                    if dt_a != dt_b:
                        raise ValueError(f"Conflicting torch_dtype={torch_dtype!r} and dtype={dtype!r}")
                    compute_dtype = dt_a
                else:
                    compute_dtype = _iv.resolve_vae_compute_dtype(
                        torch_dtype if torch_dtype is not None else dtype,
                        target_device,
                    )

            block_biases = [
                {s: (f"{info.block_prefix}{i}.{s}.bias" in keys) for s in _hp._BLOCK_LINEAR_SUFFIXES}
                for i in range(info.num_layers)
            ]

            model = cls(
                info,
                attention_mode=attention_mode,
                sparse_attention=norm_sparse,
                compute_dtype=compute_dtype,
                tiling=tiling,
                tile_size=tile_size,
                tile_overlap_min=tile_overlap_min,
                vram_budget_bytes=eff_vram_budget_bytes,
                has_x_emb_bias=(f"{prefix}x_embedder.bias" in keys),
                has_norm_out_bias=(f"{prefix}norm_out.bias" in keys),
                has_proj_out_bias=(f"{prefix}proj_out.bias" in keys),
                has_pqc_bias=(pqc_bias_key in keys) if pqc_bias_key else False,
                has_qc_bias=(qc_bias_key in keys) if qc_bias_key else False,
                block_biases=block_biases,
                latents_mean=lat_mean_list,
                latents_std=lat_std_list,
                checkpoint_path=ckpt_path,
                defer_encoder=True,
            )
            model._load_python_decoder_from_checkpoint(sf=sf, keys=keys)

        # Align remaining dense parameters/buffers uniformly to compute_dtype (INT8 & FP32 buffers locked)
        model.to(device=target_device, dtype=compute_dtype)
        model.eval()
        return model
