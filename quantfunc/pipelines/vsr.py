"""L4 high-level QuantFunc VSR Pipelines (SeedVR2, RelayVSR, FlashVSR / FlashVSR+).

Provides:
  - Fail-closed legacy ``.ckpt`` / ``.pth`` -> ``.safetensors`` conversion bridge
  - ``QuantFuncSeedVR2Pipeline`` (3B / 7B video & RGBA image upscaler)
  - ``QuantFuncRelayVSRPipeline`` (2x / 4x sparse-keyframe upscaler)
  - ``QuantFuncFlashVSRPipeline`` (1.3B streaming tiny_long / tiny / full upscaler)
  - ``upscale_video(...)`` with lossless audio passthrough via ``export_av_mp4``
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import secrets
import stat
import struct
import zipfile
from collections.abc import Callable, Mapping, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

from quantfunc.core import config as _cfg
from quantfunc.core.checkpoint import (
    is_reparse_point as _is_reparse_point,
    load_torch_weights_only_compat as _load_torch_weights_only_compat,
    sniff_safetensors_header as _sniff_safetensors_header,
)
from quantfunc.models import vsr as _mvsr
from quantfunc.native import loader as _loader
from .base_pipeline import BaseQuantFuncPipeline

_ENV_VSR_CACHE_DIR = "QF_VSR_CACHE_DIR"
_MAX_LEGACY_CKPT_BYTES: int = 1 << 31  # 2 GiB
_MAX_UNPACKED_BYTES: int = 1 << 32  # 4 GiB
_CACHE_KEY_HEX_LEN: int = 24
_CACHE_DIR_MODE: int = 0o700
_WRAPPER_KEYS: frozenset[str] = frozenset({"state_dict", "model"})


def _resolve_vsr_pipeline_parallel(
    parallel_config: Any,
    devices: int | Sequence[int] | str | None,
    gpu_devices: int | Sequence[int] | str | None,
) -> Any:
    if devices is None and gpu_devices is None:
        return parallel_config
    return _cfg.normalize_parallel_config(
        parallel_config=parallel_config,
        devices=devices,
        gpu_devices=gpu_devices,
    )


def _is_contained_in_roots(canon_path: str, allowed_roots: Sequence[str]) -> bool:
    for root in allowed_roots:
        canon_root = os.path.realpath(root)
        try:
            if os.path.commonpath([canon_path, canon_root]) == canon_root:
                return True
        except ValueError:
            continue
    return False


def _resolve_vsr_cache_dir(cache_dir: str | os.PathLike[str] | None = None) -> str:
    env_override = os.environ.get(_ENV_VSR_CACHE_DIR, "").strip()
    if cache_dir is not None:
        raw_dir = os.fspath(cache_dir)
    elif env_override:
        raw_dir = env_override
    else:
        raw_dir = os.path.join(_cfg.default_cache_dir(), "vsr_safetensors")

    parent = os.path.dirname(os.path.abspath(raw_dir))
    if parent and os.path.lexists(parent):
        pst = os.lstat(parent)
        if stat.S_ISLNK(pst.st_mode) or _is_reparse_point(pst):
            raise ValueError(f"VSR cache parent directory must not be a symlink/reparse point: {parent!r}")
    if os.path.lexists(raw_dir):
        cst = os.lstat(raw_dir)
        if stat.S_ISLNK(cst.st_mode) or _is_reparse_point(cst) or not stat.S_ISDIR(cst.st_mode):
            raise ValueError(f"VSR cache directory must be a non-symlink directory: {raw_dir!r}")
    else:
        os.makedirs(raw_dir, mode=_CACHE_DIR_MODE, exist_ok=True)
    return os.path.realpath(raw_dir)


def _torch_dtype_to_safetensors(dtype: Any, torch_mod: Any) -> str:
    table = {
        torch_mod.float32: "F32",
        torch_mod.float16: "F16",
        torch_mod.bfloat16: "BF16",
        torch_mod.float64: "F64",
        torch_mod.int64: "I64",
        torch_mod.int32: "I32",
        torch_mod.int16: "I16",
        torch_mod.int8: "I8",
        torch_mod.uint8: "U8",
        torch_mod.bool: "BOOL",
    }
    if dtype not in table:
        raise ValueError(f"Unsupported tensor dtype for safetensors conversion: {dtype!r}")
    return table[dtype]


def _write_safetensors_to_fd(fd: int, tensors: Mapping[str, Any], torch_mod: Any) -> None:
    import numpy as np  # noqa: PLC0415

    header: dict[str, Any] = {}
    payload_chunks: list[bytes] = []
    offset = 0
    for key in sorted(tensors.keys()):
        t = tensors[key].detach().cpu().contiguous()
        st_dtype = _torch_dtype_to_safetensors(t.dtype, torch_mod)
        raw = bytes(memoryview(t.view(torch_mod.uint8).numpy().reshape(-1))) if hasattr(np, "ndarray") else t.numpy().tobytes()
        end = offset + len(raw)
        header[key] = {
            "dtype": st_dtype,
            "shape": [int(d) for d in t.shape],
            "data_offsets": [offset, end],
        }
        payload_chunks.append(raw)
        offset = end

    hdr_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    pad_len = (-len(hdr_bytes)) % 8
    if pad_len:
        hdr_bytes += b" " * pad_len
    with os.fdopen(fd, "wb") as out_f:
        out_f.write(struct.pack("<Q", len(hdr_bytes)))
        out_f.write(hdr_bytes)
        for chunk in payload_chunks:
            out_f.write(chunk)
        out_f.flush()


def _extract_whitelisted_tensors(
    loaded: Any,
    *,
    single_tensor_key: str,
    torch_mod: Any,
    max_unpacked_bytes: int,
) -> dict[str, Any]:
    tensor_cls = torch_mod.Tensor
    if type(loaded) is tensor_cls:
        raw_dict: dict[Any, Any] = {single_tensor_key: loaded}
    elif isinstance(loaded, dict) and loaded:
        if all(type(v) is tensor_cls for v in loaded.values()):
            raw_dict = loaded
        elif set(loaded.keys()) <= _WRAPPER_KEYS:
            inner = loaded.get("state_dict") if isinstance(loaded.get("state_dict"), dict) else loaded.get("model")
            if not isinstance(inner, dict) or not inner:
                raise ValueError("Unsupported empty or missing state_dict/model wrapper in checkpoint")
            raw_dict = inner
        else:
            raise ValueError("Legacy checkpoint must be a flat tensor dict, a single Tensor, or wrapped dict")
    else:
        raise ValueError(f"Unsupported legacy checkpoint payload type: {type(loaded).__name__}")

    seen_storage: dict[int, int] = {}
    materialized = 0
    clean: dict[str, Any] = {}
    for key, tensor in raw_dict.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"Tensor key must be a non-empty string, got {key!r}")
        if type(tensor) is not tensor_cls:
            raise ValueError(f"Checkpoint entry {key!r} must be a plain torch.Tensor")
        if tensor.layout != torch_mod.strided:
            raise ValueError(f"Checkpoint tensor {key!r} must use torch.strided layout, got {tensor.layout}")
        if getattr(tensor, "is_nested", False) or getattr(tensor, "is_sparse", False):
            raise ValueError(f"Checkpoint tensor {key!r} must be dense and non-nested")
        st_obj = tensor.untyped_storage()
        ptr = int(st_obj.data_ptr())
        s_bytes = int(st_obj.nbytes())
        if ptr not in seen_storage or s_bytes > seen_storage[ptr]:
            seen_storage[ptr] = s_bytes
        materialized += int(tensor.numel()) * int(tensor.element_size())
        if sum(seen_storage.values()) > max_unpacked_bytes or materialized > max_unpacked_bytes:
            raise ValueError("Legacy checkpoint unpacked or aliased storage bytes exceed 4 GiB safety limit")
        clean[key] = tensor

    return {k: v.detach().cpu().contiguous().clone() for k, v in clean.items()}


def ensure_safetensors_artifact(
    src_path: str | os.PathLike[str],
    *,
    allowed_roots: Sequence[str | os.PathLike[str]] | None = None,
    cache_dir: str | os.PathLike[str] | None = None,
    single_tensor_key: str = "positive_conditioning",
    max_unpacked_bytes: int = _MAX_UNPACKED_BYTES,
    torch_mod: Any = None,
) -> str:
    """Validate artifact path and convert legacy ``.ckpt``/``.pth`` into cached ``.safetensors``."""
    if not isinstance(src_path, str | os.PathLike):
        raise ValueError(f"Artifact path must be str or PathLike, got {type(src_path).__name__}")
    raw_src = os.fspath(src_path)
    if not isinstance(raw_src, str) or not raw_src.strip() or "\x00" in raw_src:
        raise ValueError(f"Invalid artifact path: {src_path!r}")
    if ".." in raw_src.replace("\\", "/").split("/"):
        raise ValueError(f"Path traversal '..' is forbidden in artifact path: {raw_src!r}")

    ext = os.path.splitext(raw_src)[1].lower()
    if ext not in (".safetensors", ".ckpt", ".pth"):
        raise ValueError(f"Unsupported artifact extension {ext!r}; only .safetensors/.ckpt/.pth allowed")

    src_abs = os.path.abspath(raw_src)
    src_logical = os.path.join(os.path.realpath(os.path.dirname(src_abs)), os.path.basename(src_abs))
    src_real = os.path.realpath(raw_src)
    if allowed_roots is not None:
        roots = [os.fspath(r) for r in allowed_roots]
        if not roots or not _is_contained_in_roots(src_real, roots) or not _is_contained_in_roots(src_logical, roots):
            raise ValueError(f"Artifact path escapes allowed directories: {raw_src!r}")

    if ext == ".safetensors":
        st_st = os.stat(src_real)
        if not stat.S_ISREG(st_st.st_mode) or st_st.st_size <= 0:
            raise ValueError(f"Safetensors artifact is not a regular non-empty file: {raw_src!r}")
        _sniff_safetensors_header(src_real, validate_offsets=True)
        real_ext = os.path.splitext(src_real)[1].lower()
        return src_real if real_ext == ".safetensors" else src_logical

    lst = os.lstat(raw_src)
    if stat.S_ISLNK(lst.st_mode) or _is_reparse_point(lst):
        raise ValueError(f"Refusing symlink or reparse-point legacy checkpoint: {raw_src!r}")
    if not stat.S_ISREG(lst.st_mode):
        raise ValueError(f"Legacy checkpoint is not a regular file: {raw_src!r}")

    o_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(raw_src, o_flags)
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode):
            os.close(fd)
            raise ValueError(f"Opened checkpoint fd is not a regular file: {raw_src!r}")
        if (fst.st_dev, fst.st_ino) != (lst.st_dev, lst.st_ino):
            os.close(fd)
            raise ValueError(f"Anti-TOCTOU mismatch on checkpoint open: {raw_src!r}")
        if fst.st_size <= 0 or fst.st_size > _MAX_LEGACY_CKPT_BYTES:
            os.close(fd)
            raise ValueError(f"Legacy checkpoint size {fst.st_size} bytes exceeds 2 GiB safety limit")
    except Exception:
        try:
            os.close(fd)
        except OSError:
            pass
        raise

    if torch_mod is None:
        import torch as torch_mod  # noqa: PLC0415

    with os.fdopen(fd, "rb") as f:
        if zipfile.is_zipfile(f):
            f.seek(0)
            with zipfile.ZipFile(f, "r") as zf:
                total_uncompressed = sum(max(0, int(zi.file_size)) for zi in zf.infolist())
            if total_uncompressed > max_unpacked_bytes:
                raise ValueError(
                    f"Legacy ZIP checkpoint uncompressed size ({total_uncompressed} bytes) exceeds 4 GiB limit"
                )
        # Unconditional rewind outside ZIP branch so non-ZIP pickle .pth files do not EOFError
        loaded = _load_torch_weights_only_compat(
            f,
            torch_mod,
            max_unpacked_bytes=max_unpacked_bytes,
        )

    tensors = _extract_whitelisted_tensors(
        loaded,
        single_tensor_key=single_tensor_key,
        torch_mod=torch_mod,
        max_unpacked_bytes=max_unpacked_bytes,
    )

    resolved_cache = _resolve_vsr_cache_dir(cache_dir)
    digest = hashlib.sha256(
        f"{src_real}:{fst.st_size}:{fst.st_mtime_ns}:{single_tensor_key}".encode()
    ).hexdigest()[:_CACHE_KEY_HEX_LEN]
    stem = os.path.splitext(os.path.basename(src_real))[0]
    safe_stem = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in stem) or "artifact"
    final_path = os.path.join(resolved_cache, f"{safe_stem}.{digest}.safetensors")
    if os.path.isfile(final_path) and not os.path.islink(final_path) and os.path.getsize(final_path) > 0:
        return final_path

    tmp_path = os.path.join(resolved_cache, f".{safe_stem}.{digest}.tmp.{secrets.token_hex(6)}")
    tmp_flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
    tmp_fd = os.open(tmp_path, tmp_flags, 0o600)
    wrote_ok = False
    try:
        _write_safetensors_to_fd(tmp_fd, tensors, torch_mod)
        wrote_ok = True
        os.replace(tmp_path, final_path)
    finally:
        if not wrote_ok:
            try:
                os.close(tmp_fd)
            except OSError:
                pass
        if os.path.lexists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    return final_path


def _align_up(val: int, multiple: int) -> int:
    return ((int(val) + multiple - 1) // multiple) * multiple


def _validate_images(images: Any, *, min_dim: int, torch_mod: Any) -> tuple[Any, Any | None]:
    if not isinstance(images, torch_mod.Tensor) or images.ndim != 4:
        raise ValueError("frames must be a 4D torch.Tensor [F, H, W, C]")
    n, h, w, c = [int(d) for d in images.shape]
    if n < 1 or h < min_dim or w < min_dim:
        raise ValueError(f"frames shape {tuple(images.shape)} must have F >= 1 and H, W >= {min_dim}")
    if c not in (3, 4):
        raise ValueError(f"frames must have 3 (RGB) or 4 (RGBA) channels, got {c}")
    if not images.is_floating_point() or not bool(torch_mod.isfinite(images).all().item()):
        raise ValueError("frames must be finite floating-point tensors")
    return images[..., :3], (images[..., 3:4] if c == 4 else None)


def _feather_weights_1d(
    length: int,
    f_start: int,
    f_end: int,
    *,
    blend_curve: str = "linear",
    device: Any,
    torch_mod: Any,
) -> Any:
    from quantfunc.pipelines._tile_blend import make_axis_blend_weights_1d  # noqa: PLC0415

    return make_axis_blend_weights_1d(
        length,
        f_start,
        f_end,
        blend_curve=blend_curve,
        min_weight=1e-6,
        device=device,
        torch_mod=torch_mod,
    )


def _run_tiled_frames(
    rgb: Any,
    out_h: int,
    out_w: int,
    *,
    scale_factor: int | None,
    align_multiple: int,
    tile_size: int,
    tile_overlap: int,
    vram_budget_bytes: int,
    bytes_per_out_px: int,
    tile_fn: Callable[[Any, int, int, dict[str, int]], Any],
    lib: Any,
    torch_mod: Any,
    blend_curve: str = "linear",
    actual_overlap_feather: bool = False,
) -> Any:
    n_frames, in_h, in_w, _ = [int(d) for d in rgb.shape]
    int_scale = scale_factor
    if int_scale is None and out_h % in_h == 0 and out_w % in_w == 0 and (out_h // in_h) == (out_w // in_w):
        int_scale = out_h // in_h

    if int_scale is not None and int_scale >= 1:
        _, _, rects = _mvsr.plan_vsr_tiles(
            in_h,
            in_w,
            num_frames=n_frames,
            scale_factor=int_scale,
            align_multiple=align_multiple,
            tile_h=tile_size,
            tile_w=tile_size,
            overlap_h=tile_overlap,
            overlap_w=tile_overlap,
            vram_budget_bytes=vram_budget_bytes,
            bytes_per_out_px=bytes_per_out_px,
            lib=lib,
            actual_overlap_feather=actual_overlap_feather,
        )
        prop_map = False
    else:
        _, _, rects = _mvsr.plan_vsr_tiles(
            out_h,
            out_w,
            num_frames=n_frames,
            scale_factor=1,
            align_multiple=align_multiple,
            tile_h=tile_size,
            tile_w=tile_size,
            overlap_h=tile_overlap,
            overlap_w=tile_overlap,
            vram_budget_bytes=vram_budget_bytes,
            bytes_per_out_px=bytes_per_out_px,
            lib=lib,
            actual_overlap_feather=actual_overlap_feather,
        )
        prop_map = True

    max_tw = max((int(r["out_x1"] - r["out_x0"]) for r in rects), default=out_w)
    max_th = max((int(r["out_y1"] - r["out_y0"]) for r in rects), default=out_h)
    with _mvsr.vsr_session_scope(max_tile_w=max_tw, max_tile_h=max_th):
        if (
            len(rects) == 1
            and rects[0]["out_x0"] == 0
            and rects[0]["out_y0"] == 0
            and rects[0]["out_x1"] == out_w
            and rects[0]["out_y1"] == out_h
        ):
            return _mvsr._invoke_with_tile_step(tile_fn, 0, 1, rgb, out_h, out_w, rects[0])[:, :out_h, :out_w, :]

        accum = torch_mod.zeros((n_frames, out_h, out_w, 3), device=rgb.device, dtype=torch_mod.float32)
        weights = torch_mod.zeros((1, out_h, out_w, 1), device=rgb.device, dtype=torch_mod.float32)
        n_tiles = len(rects)
        for tile_pos, rect in enumerate(rects):
            ox0, oy0, ox1, oy1 = rect["out_x0"], rect["out_y0"], rect["out_x1"], rect["out_y1"]
            th, tw = oy1 - oy0, ox1 - ox0
            if prop_map:
                iy0 = (oy0 * in_h) // out_h
                ix0 = (ox0 * in_w) // out_w
                iy1 = min(in_h, max(iy0 + 1, math.ceil((oy1 * in_h) / out_h)))
                ix1 = min(in_w, max(ix0 + 1, math.ceil((ox1 * in_w) / out_w)))
            else:
                iy0, ix0, iy1, ix1 = rect["in_y0"], rect["in_x0"], rect["in_y1"], rect["in_x1"]
            tile_in = rgb[:, iy0:iy1, ix0:ix1, :].contiguous()
            pred = _mvsr._invoke_with_tile_step(tile_fn, tile_pos, n_tiles, tile_in, th, tw, rect).float()
            wy = _feather_weights_1d(
                th,
                rect["feather_top"],
                rect["feather_bottom"],
                blend_curve=blend_curve,
                device=rgb.device,
                torch_mod=torch_mod,
            )
            wx = _feather_weights_1d(
                tw,
                rect["feather_left"],
                rect["feather_right"],
                blend_curve=blend_curve,
                device=rgb.device,
                torch_mod=torch_mod,
            )
            w2d = wy.view(1, th, 1, 1) * wx.view(1, 1, tw, 1)
            accum[:, oy0:oy1, ox0:ox1, :] += pred[:, :th, :tw, :] * w2d
            weights[:, oy0:oy1, ox0:ox1, :] += w2d
        return (accum / weights.clamp(min=1e-6)).clamp(0.0, 1.0).to(dtype=rgb.dtype)


def _audio_frame_to_float_ch_first(aframe: Any, torch_mod: Any) -> Any:
    """Convert one PyAV AudioFrame into float32 ``[C, N]`` normalized to ``[-1, 1]``."""
    arr = aframe.to_ndarray()
    t = torch_mod.from_numpy(arr)
    if t.dtype == torch_mod.int16:
        t = t.float() / 32768.0
    elif t.dtype == torch_mod.int32:
        t = t.float() / 2147483648.0
    elif t.dtype == torch_mod.uint8:
        t = (t.float() - 128.0) / 128.0
    else:
        t = t.float()
    fmt = getattr(aframe, "format", None)
    layout = getattr(aframe, "layout", None)
    nb_ch = int(getattr(layout, "nb_channels", 0) or 0)
    if getattr(fmt, "is_packed", False) and nb_ch > 1:
        t = t.reshape(-1, nb_ch).transpose(0, 1).contiguous()
    elif t.ndim == 1:
        t = t.unsqueeze(0)
    return t


def _pts_to_seconds(pts: Any, time_base: Any) -> float | None:
    if pts is None or isinstance(pts, bool) or not isinstance(pts, int | float) or time_base is None:
        return None
    try:
        if isinstance(pts, int) and isinstance(time_base, Fraction):
            val = float(Fraction(pts) * time_base)
        else:
            val = float(pts) * float(time_base)
    except (TypeError, ValueError, ZeroDivisionError, OverflowError):
        return None
    return val if math.isfinite(val) else None


def _read_video_with_audio(
    path: str | os.PathLike[str],
    torch_mod: Any,
    *,
    include_audio: bool = True,
) -> tuple[Any, Fraction, Any | None, int]:
    """Decode video frames and optional audio in a single demux pass with exact ``Fraction`` FPS."""
    try:
        import av  # noqa: PLC0415
    except ImportError as exc:
        raise RuntimeError(
            "PyAV ('av') is required for upscale_video input decoding when no custom _video_reader is provided"
        ) from exc

    frames_list: list[Any] = []
    audio_chunks: list[Any] = []
    fps: Fraction = Fraction(24, 1)
    sr: int = 32000
    v_first_frame_seen = False
    a_first_frame_seen = False
    v_start_sec: float | None = None
    a_start_sec: float | None = None
    with av.open(os.fspath(path)) as container:
        v_stream = next((s for s in container.streams if s.type == "video"), None)
        if v_stream is None:
            raise ValueError(f"Video file contains no video stream: {path!r}")
        raw_rate = getattr(v_stream, "average_rate", None) or getattr(v_stream, "guessed_rate", None)
        if raw_rate is not None:
            if isinstance(raw_rate, Fraction):
                if raw_rate > 0:
                    fps = raw_rate
            else:
                try:
                    rate_f = Fraction(str(raw_rate))
                    if rate_f > 0:
                        fps = rate_f
                except (ValueError, ZeroDivisionError):
                    pass
        a_stream = (
            next((s for s in container.streams if s.type == "audio"), None)
            if include_audio
            else None
        )
        if a_stream is not None:
            raw_sr = getattr(a_stream, "sample_rate", None)
            if isinstance(raw_sr, bool) or not isinstance(raw_sr, int) or raw_sr <= 0:
                raise ValueError(f"Audio stream has invalid sample_rate={raw_sr!r} in {path!r}")
            sr = int(raw_sr)
        demux_streams = [v_stream] + ([a_stream] if a_stream is not None else [])
        eof_errors: tuple[type[BaseException], ...] = (EOFError,)
        av_err = getattr(av, "error", None)
        av_eof = getattr(av_err, "EOFError", None) if av_err is not None else None
        if isinstance(av_eof, type) and issubclass(av_eof, BaseException):
            eof_errors = (EOFError, av_eof)
        for packet in container.demux(demux_streams):
            try:
                decoded_frames = packet.decode()
            except eof_errors:
                continue
            stype = getattr(getattr(packet, "stream", None), "type", None)
            if stype == "video":
                for frame in decoded_frames:
                    if not v_first_frame_seen:
                        v_first_frame_seen = True
                        v_tb = getattr(frame, "time_base", None) or getattr(v_stream, "time_base", None)
                        v_start_sec = _pts_to_seconds(getattr(frame, "pts", None), v_tb)
                        if v_start_sec is None:
                            v_start_sec = _pts_to_seconds(
                                getattr(v_stream, "start_time", None),
                                getattr(v_stream, "time_base", None),
                            )
                    arr = frame.to_ndarray(format="rgb24")
                    frames_list.append(torch_mod.from_numpy(arr).float() / 255.0)
            elif stype == "audio":
                for aframe in decoded_frames:
                    chunk = _audio_frame_to_float_ch_first(aframe, torch_mod)
                    if chunk.numel() > 0:
                        if not a_first_frame_seen:
                            a_first_frame_seen = True
                            a_tb = getattr(aframe, "time_base", None) or getattr(a_stream, "time_base", None)
                            a_start_sec = _pts_to_seconds(getattr(aframe, "pts", None), a_tb)
                            if a_start_sec is None:
                                a_start_sec = _pts_to_seconds(
                                    getattr(a_stream, "start_time", None),
                                    getattr(a_stream, "time_base", None),
                                )
                        audio_chunks.append(chunk)

    if not frames_list:
        raise ValueError(f"Decoded 0 video frames from {path!r}")
    vid_tensor = torch_mod.stack(frames_list, dim=0)
    audio_waveform = torch_mod.cat(audio_chunks, dim=-1) if audio_chunks else None
    if audio_waveform is not None:
        if audio_waveform.numel() == 0 or not bool(torch_mod.isfinite(audio_waveform).all().item()):
            raise ValueError(f"Decoded audio waveform in {path!r} is empty or contains non-finite values")
        if v_start_sec is not None and a_start_sec is not None:
            delta_sec = a_start_sec - v_start_sec
            is_delayed = (a_start_sec > v_start_sec) if not math.isfinite(delta_sec) else (delta_sec > 0.0)
            if is_delayed:
                max_samples = int(round(len(frames_list) / float(fps) * sr)) + sr
                if not math.isfinite(delta_sec) or delta_sec >= (max_samples / float(sr)):
                    pad = max_samples
                else:
                    pad = min(int(round(delta_sec * sr)), max_samples)
                if pad > 0:
                    zeros = torch_mod.zeros(
                        (int(audio_waveform.shape[0]), pad),
                        dtype=audio_waveform.dtype,
                        device=audio_waveform.device,
                    )
                    audio_waveform = torch_mod.cat([zeros, audio_waveform], dim=-1)
            elif delta_sec < 0.0:
                cur_samples = int(audio_waveform.shape[-1])
                if not math.isfinite(delta_sec) or (-delta_sec) >= (cur_samples / float(sr)):
                    audio_waveform = None
                else:
                    trim = int(round(-delta_sec * sr))
                    if trim >= cur_samples:
                        audio_waveform = None
                    elif trim > 0:
                        audio_waveform = audio_waveform[..., trim:].contiguous()
    return vid_tensor, fps, audio_waveform, sr


class _BaseQuantFuncVsrPipeline(_mvsr._VsrNativeRuntimeCompatMixin, BaseQuantFuncPipeline):
    """Shared lifecycle, auth resolution, color_fix, RGBA, and audio-preserving video export."""

    arch: str = ""

    def __init__(
        self,
        transformer: _mvsr.QuantFuncVsrTransformerBase,
        *,
        api_key: str | None = None,
        cache_dir: str | os.PathLike[str] | None = None,
        lib: Any = None,
        runner: Callable[..., Any] | None = None,
        _auto_load_lib: bool | None = None,
    ) -> None:
        self.transformer = transformer
        self.vsr_config = transformer.vsr_config
        xfm_auth = getattr(transformer, "_auth", None)
        if api_key is None and cache_dir is None and xfm_auth is not None:
            self._auth = xfm_auth
        elif isinstance(xfm_auth, _cfg.AuthConfig):
            has_new_key = api_key is not None and bool(str(api_key).strip())
            has_new_cache = cache_dir is not None and bool(str(os.fspath(cache_dir)).strip())
            if (
                not has_new_key
                and bool(getattr(xfm_auth, "_custom_keyfile", False))
                and not (xfm_auth.api_key or "").strip()
            ):
                resolved_cache = (
                    os.path.abspath(os.path.expanduser(os.fspath(cache_dir)))
                    if has_new_cache
                    else xfm_auth.cache_dir
                )
                self._auth = dataclasses.replace(
                    xfm_auth,
                    cache_dir=resolved_cache,
                    _explicit_cache_dir=(
                        resolved_cache
                        if has_new_cache
                        else getattr(xfm_auth, "_explicit_cache_dir", None)
                    ),
                )
            else:
                resolved_auth = _cfg.resolve_auth(
                    api_key=api_key if has_new_key else (xfm_auth.api_key or None),
                    server_url=xfm_auth.server_url or None,
                    cache_dir=cache_dir if has_new_cache else (xfm_auth.cache_dir or None),
                    plugin_promo_code=xfm_auth.plugin_promo_code or None,
                    fallback_endpoints=xfm_auth.fallback_endpoints,
                )
                resolved_auth = dataclasses.replace(
                    resolved_auth,
                    source=(
                        resolved_auth.source
                        if has_new_key or not (xfm_auth.api_key or "").strip()
                        else xfm_auth.source
                    ),
                    _custom_keyfile=(
                        False
                        if has_new_key
                        else bool(getattr(xfm_auth, "_custom_keyfile", False))
                    ),
                    _explicit_server_url=getattr(xfm_auth, "_explicit_server_url", None),
                    _explicit_cache_dir=(
                        resolved_auth._explicit_cache_dir
                        if has_new_cache
                        else getattr(xfm_auth, "_explicit_cache_dir", None)
                    ),
                    _explicit_fallback_endpoints=getattr(xfm_auth, "_explicit_fallback_endpoints", None),
                    _explicit_plugin_promo_code=getattr(xfm_auth, "_explicit_plugin_promo_code", None),
                    _from_resolve_auth=True,
                )
                self._auth = resolved_auth
        else:
            self._auth = _cfg.resolve_auth(api_key=api_key, cache_dir=cache_dir)
        self._runner = runner
        skip_autoload = runner is not None or (_auto_load_lib is False)
        self._runtime = _mvsr.QuantFuncVsrRuntime(
            transformer=transformer,
            explicit_lib=lib,
            auth=self._auth,
            skip_autoload=skip_autoload,
        )

    def _run_native_vsr_tile(self, **step_kw: Any) -> Any:
        return self._runtime.run_native_vsr_tile(arch=self.arch, **step_kw)

    @property
    def api_key_present(self) -> bool:
        return bool(self._auth.api_key)

    def _finish_frames(
        self,
        rgb_src: Any,
        alpha: Any | None,
        upscaled_rgb: Any,
        *,
        color_mode: str,
        fidelity_blend: float,
        torch_mod: Any,
    ) -> Any:
        _, out_h, out_w, _ = [int(d) for d in upscaled_rgb.shape]
        upscaled_f32 = upscaled_rgb.float()
        ref_nchw = torch_mod.nn.functional.interpolate(
            rgb_src.permute(0, 3, 1, 2).float(),
            size=(out_h, out_w),
            mode="bicubic",
            align_corners=False,
        ).clamp(0.0, 1.0)
        ref = ref_nchw.permute(0, 2, 3, 1).contiguous()
        corrected = self._runtime.apply_color_fix(
            upscaled_f32,
            ref,
            mode=color_mode,
            luminance_weight=float(self.vsr_config["default_luminance_weight"]),
            fidelity_blend=fidelity_blend,
            wavelet_levels=int(self.vsr_config["default_wavelet_levels"]),
            torch_mod=torch_mod,
        ).float()
        if alpha is None:
            return corrected
        a_up = (
            torch_mod.nn.functional.interpolate(
                alpha.permute(0, 3, 1, 2).float(),
                size=(out_h, out_w),
                mode="bicubic",
                align_corners=False,
            )
            .clamp(0.0, 1.0)
            .permute(0, 2, 3, 1)
            .float()
        )
        return torch_mod.cat([corrected, a_up], dim=-1)

    def upscale_video(
        self,
        video_path: str | os.PathLike[str],
        output_path: str | os.PathLike[str] = "output.mp4",
        *,
        preserve_audio: bool = True,
        _video_reader: Callable[[str | os.PathLike[str]], tuple[Any, float, Any | None, int]] | None = None,
        _video_writer: Callable[..., Path] | None = None,
        **upscale_kwargs: Any,
    ) -> Path:
        """Upscale a video file end-to-end with optional lossless audio passthrough."""
        import torch  # noqa: PLC0415

        if _video_reader is not None:
            frames, fps, audio, sr = _video_reader(video_path)
        elif preserve_audio:
            frames, fps, audio, sr = _read_video_with_audio(video_path, torch)
        else:
            frames, fps, audio, sr = _read_video_with_audio(video_path, torch, include_audio=False)
        expected_f = int(frames.shape[0])
        out_frames = self(frames, **upscale_kwargs)
        actual_f = int(out_frames.shape[0])
        if actual_f != expected_f:
            raise ValueError(
                f"Audio/video frame count mismatch after VSR upscale: expected {expected_f}, got {actual_f}"
            )
        if _video_writer is not None:
            writer = _video_writer
        else:
            from quantfunc.pipelines import media as _media  # noqa: PLC0415

            writer = _media.export_av_mp4
        audio_to_write = audio if preserve_audio else None
        eff_sr = (
            int(sr)
            if (preserve_audio or (not isinstance(sr, bool) and isinstance(sr, int) and sr > 0))
            else 32000
        )
        return Path(
            writer(
                out_frames[..., :3],
                audio=audio_to_write,
                output_path=output_path,
                fps=float(fps),
                audio_sample_rate=eff_sr,
            )
        )


class QuantFuncSeedVR2Pipeline(_BaseQuantFuncVsrPipeline):
    """High-level L4 SeedVR2 video & image super-resolution pipeline."""

    arch = "seedvr2"

    @classmethod
    def from_pretrained(
        cls,
        dit_path: str | os.PathLike[str],
        vae_path: str | os.PathLike[str],
        *,
        variant: str = "auto",
        attention_backend: str = "auto",
        offload_mode: str = "auto",
        vram_budget_mb: int = 0,
        parallel_config: Any = None,
        license_path: str | os.PathLike[str] | None = None,
        api_key: str | None = None,
        cache_dir: str | os.PathLike[str] | None = None,
        allowed_roots: Sequence[str | os.PathLike[str]] | None = None,
        lib: Any = None,
        runner: Callable[..., Any] | None = None,
        sm_probe: Callable[[int], int | None] | None = None,
        device_count_probe: Callable[[], int | None] | None = None,
        devices: int | Sequence[int] | str | None = None,
        gpu_devices: int | Sequence[int] | str | None = None,
        pos_emb_path: str | os.PathLike[str] | None = None,
    ) -> QuantFuncSeedVR2Pipeline:
        eff_parallel_config = _resolve_vsr_pipeline_parallel(parallel_config, devices, gpu_devices)
        dit_st = ensure_safetensors_artifact(dit_path, allowed_roots=allowed_roots, cache_dir=cache_dir)
        vae_st = ensure_safetensors_artifact(vae_path, allowed_roots=allowed_roots, cache_dir=cache_dir)
        model = _mvsr.QuantFuncSeedVR2Transformer(
            dit_path=dit_st,
            vae_path=vae_st,
            variant=variant,
            attention_backend=attention_backend,
            offload_mode=offload_mode,
            vram_budget_mb=vram_budget_mb,
            parallel_config=eff_parallel_config,
            license_path=license_path,
            api_key=api_key,
            cache_dir=cache_dir,
            lib=lib,
            sm_probe=sm_probe,
            device_count_probe=device_count_probe,
            _auto_load_lib=(lib is None and runner is None),
            pos_emb_path=pos_emb_path,
        )
        return cls(model, api_key=api_key, cache_dir=cache_dir, lib=lib, runner=runner)

    def __call__(
        self,
        frames: Any,
        *,
        target_resolution: int = 2160,
        batch_size: int = 5,
        seed: int = 42,
        noise_scale: float | None = None,
        color_correction: str | None = None,
        fidelity_blend: float | None = None,
        tile_size: int | None = None,
        tile_overlap: int | None = None,
        context_emb: Any | None = None,
    ) -> Any:
        import torch  # noqa: PLC0415

        vcfg = self.vsr_config
        align = int(vcfg["align_multiple"])
        max_res = int(vcfg["max_resolution"])
        min_res = int(vcfg["min_resolution"])

        rgb, alpha = _validate_images(frames, min_dim=_mvsr.load_vsr_preset("relayvsr")[2]["min_resolution"], torch_mod=torch)
        n_frames, in_h, in_w, _ = [int(d) for d in rgb.shape]

        if isinstance(target_resolution, bool) or not isinstance(target_resolution, int) or not (min_res <= target_resolution <= max_res):
            raise ValueError(f"target_resolution={target_resolution!r} out of [{min_res}, {max_res}]")
        eff_sigma, noise_amp = _mvsr.resolve_seedvr2_sigma_and_amp(
            vcfg["default_sigma"] if noise_scale is None else noise_scale,
            name="noise_scale",
        )
        eff_ctx_emb = (
            context_emb
            if context_emb is not None
            else getattr(self.transformer, "default_context_emb", None)
        )
        if eff_ctx_emb is not None:
            _mvsr.validate_seedvr2_context_emb(
                eff_ctx_emb,
                expected_dim=int(vcfg.get("txt_in_dim", _mvsr.SEEDVR2_TXT_IN_DIM)),
                batch_size=1,
                torch_mod=torch,
            )
        elif (
            self._runner is None
            and bool(getattr(self.transformer, "_dit_header_populated", False))
            and not bool(getattr(self.transformer, "has_embedded_pos_cond", False))
        ):
            raise ValueError(
                f"SeedVR2 DiT checkpoint {os.path.basename(self.transformer.dit_path)!r} does not contain "
                "an embedded 'positive_conditioning' tensor and no external pos_emb/context_emb was found. "
                "Provide pos_emb.safetensors / pos_emb.pt via pos_emb_path=..., QF_SEEDVR2_POS_EMB_PATH, "
                "or pass context_emb=... at call time."
            )
        c_mode = str(vcfg["default_color_mode"] if color_correction is None else color_correction)
        _mvsr.color_mode_to_enum(c_mode)
        blend = _mvsr.validate_finite_range(
            vcfg["default_fidelity_blend"] if fidelity_blend is None else fidelity_blend,
            "fidelity_blend",
            0.0,
            1.0,
        )
        t_sz = int(vcfg["default_tile_h"] if tile_size is None else tile_size)
        t_ov = int(vcfg["default_overlap"] if tile_overlap is None else tile_overlap)
        t_sz, t_ov = _mvsr.validate_tile_params(t_sz, t_ov, align_multiple=align, max_res=max_res)

        ratio = float(target_resolution) / float(min(in_h, in_w))
        out_h = _align_up(max(align, math.ceil(in_h * ratio)), align)
        out_w = _align_up(max(align, math.ceil(in_w * ratio)), align)
        if out_h > max_res or out_w > max_res:
            raise ValueError(f"Target output dimensions {out_w}x{out_h} exceed {max_res}")

        budget_bytes = (
            self.transformer.vram_budget_mb * (1 << 20)
            if self.transformer.vram_budget_mb > 0
            else _mvsr.DEFAULT_VRAM_BUDGET_BYTES
        )
        bpp = int(vcfg["bytes_per_out_px"])
        step_size = 1 if n_frames == 1 else max(1, int(batch_size))
        chunk_starts = list(range(0, n_frames, step_size))
        n_chunks = len(chunk_starts)
        chunks: list[Any] = []
        with _mvsr.vsr_session_scope(max_tile_w=min(out_w, t_sz), max_tile_h=min(out_h, t_sz)):
            for chunk_idx, start in enumerate(chunk_starts):
                chunk = rgb[start : min(n_frames, start + step_size)]
                clen = int(chunk.shape[0])
                plen = _mvsr.seedvr2_padded_frame_count(clen)
                if plen > clen:
                    chunk_pad = torch.cat([chunk, chunk[-1:].repeat(plen - clen, 1, 1, 1)], dim=0)
                else:
                    chunk_pad = chunk

                def _tile_fn(
                    t_in: Any,
                    t_h: int,
                    t_w: int,
                    rect: dict[str, int],
                    _plen: int = plen,
                    _chunk_idx: int = chunk_idx,
                    _is_final: bool = (start + clen >= n_frames),
                ) -> Any:
                    if self._runner is not None:
                        runner_kw: dict[str, Any] = {
                            "arch": self.arch,
                            "frames": t_in,
                            "out_h": t_h,
                            "out_w": t_w,
                            "rect": rect,
                            "sigma": eff_sigma,
                            "seed": seed,
                            "padded_chunk_len": _plen,
                        }
                        if eff_ctx_emb is not None:
                            runner_kw["context_emb"] = eff_ctx_emb
                        return self._runner(**runner_kw)
                    return self._run_native_vsr_tile(
                        tile_rgb=t_in,
                        out_h=t_h,
                        out_w=t_w,
                        sigma=eff_sigma,
                        noise_amp=noise_amp,
                        seed=seed,
                        context_emb=eff_ctx_emb,
                        tile_index=int(rect["tile_index"]),
                        stream_chunk_index=_chunk_idx,
                        total_stream_chunks=n_chunks,
                        is_final_stream_chunk=_is_final,
                        torch_mod=torch,
                    )

                up_chunk = _run_tiled_frames(
                    chunk_pad,
                    out_h,
                    out_w,
                    scale_factor=None,
                    align_multiple=align,
                    tile_size=t_sz,
                    tile_overlap=t_ov,
                    vram_budget_bytes=budget_bytes,
                    bytes_per_out_px=bpp,
                    tile_fn=_tile_fn,
                    lib=self._runtime.lib,
                    torch_mod=torch,
                    blend_curve="raised_cosine",
                    actual_overlap_feather=True,
                )
                chunks.append(up_chunk[:clen])

        assembled = torch.cat(chunks, dim=0)
        return self._finish_frames(
            rgb,
            alpha,
            assembled,
            color_mode=c_mode,
            fidelity_blend=blend,
            torch_mod=torch,
        )


class QuantFuncRelayVSRPipeline(_BaseQuantFuncVsrPipeline):
    """High-level L4 RelayVSR (2x / 4x sparse-keyframe) super-resolution pipeline."""

    arch = "relayvsr"

    @classmethod
    def from_pretrained(
        cls,
        dit_path: str | os.PathLike[str],
        vae_path: str | os.PathLike[str],
        *,
        upscale_factor: int = 4,
        attention_backend: str = "auto",
        offload_mode: str = "auto",
        vram_budget_mb: int = 0,
        parallel_config: Any = None,
        license_path: str | os.PathLike[str] | None = None,
        api_key: str | None = None,
        cache_dir: str | os.PathLike[str] | None = None,
        allowed_roots: Sequence[str | os.PathLike[str]] | None = None,
        lib: Any = None,
        runner: Callable[..., Any] | None = None,
        sm_probe: Callable[[int], int | None] | None = None,
        device_count_probe: Callable[[], int | None] | None = None,
        devices: int | Sequence[int] | str | None = None,
        gpu_devices: int | Sequence[int] | str | None = None,
    ) -> QuantFuncRelayVSRPipeline:
        eff_parallel_config = _resolve_vsr_pipeline_parallel(parallel_config, devices, gpu_devices)
        dit_st = ensure_safetensors_artifact(dit_path, allowed_roots=allowed_roots, cache_dir=cache_dir)
        vae_st = ensure_safetensors_artifact(vae_path, allowed_roots=allowed_roots, cache_dir=cache_dir)
        model = _mvsr.QuantFuncRelayVSRTransformer(
            dit_path=dit_st,
            vae_path=vae_st,
            upscale_factor=upscale_factor,
            attention_backend=attention_backend,
            offload_mode=offload_mode,
            vram_budget_mb=vram_budget_mb,
            parallel_config=eff_parallel_config,
            license_path=license_path,
            api_key=api_key,
            cache_dir=cache_dir,
            lib=lib,
            sm_probe=sm_probe,
            device_count_probe=device_count_probe,
            _auto_load_lib=(lib is None and runner is None),
        )
        return cls(model, api_key=api_key, cache_dir=cache_dir, lib=lib, runner=runner)

    def __call__(
        self,
        frames: Any,
        *,
        detail: float | None = None,
        seed: int = 42,
        noise_scale: float | None = None,
        color_correction: str | None = None,
        fidelity_blend: float | None = None,
        tile_size: int | None = None,
        tile_overlap: int | None = None,
    ) -> Any:
        import torch  # noqa: PLC0415

        vcfg = self.vsr_config
        scale = int(getattr(self.transformer, "upscale_factor", vcfg["default_scale"]))
        align_in = int(vcfg["align_multiple_by_scale"][str(scale)])
        tile_align = int(vcfg["tile_align_multiple"])
        max_res = int(vcfg["max_resolution"])

        rgb, alpha = _validate_images(frames, min_dim=int(vcfg["min_resolution"]), torch_mod=torch)
        n_frames, in_h, in_w, _ = [int(d) for d in rgb.shape]

        det_val = _mvsr.validate_finite_range(
            vcfg["default_detail"] if detail is None else detail, "detail", 0.0, float(vcfg["max_detail"])
        )
        sigma = _mvsr.validate_finite_range(
            vcfg["default_sigma"] if noise_scale is None else noise_scale, "noise_scale", 0.0, 2.0
        )
        c_mode = str(vcfg["default_color_mode"] if color_correction is None else color_correction)
        _mvsr.color_mode_to_enum(c_mode)
        blend = _mvsr.validate_finite_range(
            vcfg["default_fidelity_blend"] if fidelity_blend is None else fidelity_blend,
            "fidelity_blend",
            0.0,
            1.0,
        )
        t_sz = int(vcfg["default_tile_h"] if tile_size is None else tile_size)
        t_ov = int(vcfg["default_overlap"] if tile_overlap is None else tile_overlap)
        t_sz, t_ov = _mvsr.validate_tile_params(t_sz, t_ov, align_multiple=tile_align, max_res=max_res)

        out_h, out_w = in_h * scale, in_w * scale
        if out_h > max_res or out_w > max_res:
            raise ValueError(f"Output dimensions {out_w}x{out_h} exceed {max_res}")
        pad_h = _align_up(in_h, align_in) - in_h
        pad_w = _align_up(in_w, align_in) - in_w
        work_rgb = (
            torch.nn.functional.pad(rgb.permute(0, 3, 1, 2), (0, pad_w, 0, pad_h), mode="replicate").permute(
                0, 2, 3, 1
            )
            if (pad_h > 0 or pad_w > 0)
            else rgb
        )
        keyframes = _mvsr.relayvsr_keyframes(n_frames)
        budget_bytes = (
            self.transformer.vram_budget_mb * (1 << 20)
            if self.transformer.vram_budget_mb > 0
            else _mvsr.DEFAULT_VRAM_BUDGET_BYTES
        )

        def _tile_fn(t_in: Any, t_h: int, t_w: int, rect: dict[str, int]) -> Any:
            if self._runner is not None:
                return self._runner(
                    arch=self.arch,
                    frames=t_in,
                    out_h=t_h,
                    out_w=t_w,
                    rect=rect,
                    scale_factor=scale,
                    detail=det_val,
                    keyframes=keyframes,
                    sigma=sigma,
                    seed=seed,
                )
            return self._run_native_vsr_tile(
                tile_rgb=t_in,
                out_h=t_h,
                out_w=t_w,
                sigma=sigma,
                seed=seed,
                tile_index=int(rect["tile_index"]),
                total_stream_chunks=1,
                upscale_factor=scale,
                detail=det_val,
                torch_mod=torch,
            )

        up_work = _run_tiled_frames(
            work_rgb,
            (in_h + pad_h) * scale,
            (in_w + pad_w) * scale,
            scale_factor=scale,
            align_multiple=tile_align,
            tile_size=t_sz,
            tile_overlap=t_ov,
            vram_budget_bytes=budget_bytes,
            bytes_per_out_px=int(vcfg["bytes_per_out_px"]),
            tile_fn=_tile_fn,
            lib=self._runtime.lib,
            torch_mod=torch,
        )
        return self._finish_frames(
            rgb,
            alpha,
            up_work[:, :out_h, :out_w, :],
            color_mode=c_mode,
            fidelity_blend=blend,
            torch_mod=torch,
        )


class QuantFuncFlashVSRPipeline(_BaseQuantFuncVsrPipeline):
    """High-level L4 FlashVSR / FlashVSR+ (1.3B streaming) super-resolution pipeline."""

    arch = "flashvsr"

    @classmethod
    def from_pretrained(
        cls,
        dit_path: str | os.PathLike[str],
        vae_or_tcdecoder_path: str | os.PathLike[str],
        *,
        lq_proj_path: str | os.PathLike[str] | None = None,
        prompt_emb_path: str | os.PathLike[str] | None = None,
        mode: str = "tiny_long",
        lq_proj_mode: str = "buffer",
        upscale_factor: int = 4,
        attention_backend: str = "auto",
        offload_mode: str = "auto",
        vram_budget_mb: int = 0,
        parallel_config: Any = None,
        license_path: str | os.PathLike[str] | None = None,
        api_key: str | None = None,
        cache_dir: str | os.PathLike[str] | None = None,
        allowed_roots: Sequence[str | os.PathLike[str]] | None = None,
        lib: Any = None,
        runner: Callable[..., Any] | None = None,
        sm_probe: Callable[[int], int | None] | None = None,
        device_count_probe: Callable[[], int | None] | None = None,
        devices: int | Sequence[int] | str | None = None,
        gpu_devices: int | Sequence[int] | str | None = None,
    ) -> QuantFuncFlashVSRPipeline:
        eff_parallel_config = _resolve_vsr_pipeline_parallel(parallel_config, devices, gpu_devices)
        dit_st = ensure_safetensors_artifact(dit_path, allowed_roots=allowed_roots, cache_dir=cache_dir)
        dec_st = ensure_safetensors_artifact(vae_or_tcdecoder_path, allowed_roots=allowed_roots, cache_dir=cache_dir)
        norm_lq_proj = _mvsr.normalize_vsr_optional_artifact_path(lq_proj_path)
        norm_prompt_emb = _mvsr.normalize_vsr_optional_artifact_path(prompt_emb_path)
        lq_st = (
            ensure_safetensors_artifact(norm_lq_proj, allowed_roots=allowed_roots, cache_dir=cache_dir)
            if norm_lq_proj is not None
            else None
        )
        prompt_st = (
            ensure_safetensors_artifact(
                norm_prompt_emb,
                allowed_roots=allowed_roots,
                cache_dir=cache_dir,
                single_tensor_key="positive_conditioning",
            )
            if norm_prompt_emb is not None
            else None
        )
        model = _mvsr.QuantFuncFlashVSRTransformer(
            dit_path=dit_st,
            vae_path=dec_st,
            lq_proj_path=lq_st,
            prompt_emb_path=prompt_st,
            mode=mode,
            lq_proj_mode=lq_proj_mode,
            upscale_factor=upscale_factor,
            attention_backend=attention_backend,
            offload_mode=offload_mode,
            vram_budget_mb=vram_budget_mb,
            parallel_config=eff_parallel_config,
            license_path=license_path,
            api_key=api_key,
            cache_dir=cache_dir,
            lib=lib,
            sm_probe=sm_probe,
            device_count_probe=device_count_probe,
            _auto_load_lib=(lib is None and runner is None),
        )
        return cls(model, api_key=api_key, cache_dir=cache_dir, lib=lib, runner=runner)

    def __call__(
        self,
        frames: Any,
        *,
        topk_ratio: float | None = None,
        kv_ratio: float | None = None,
        local_range: int | None = None,
        seed: int = 42,
        noise_scale: float | None = None,
        color_correction: str | None = None,
        fidelity_blend: float | None = None,
        tile_size: int | None = None,
        tile_overlap: int | None = None,
    ) -> Any:
        import torch  # noqa: PLC0415

        vcfg = self.vsr_config
        align = int(vcfg["align_multiple"])
        max_res = int(vcfg["max_resolution"])
        scale = int(getattr(self.transformer, "upscale_factor", vcfg["default_scale"]))

        rgb, alpha = _validate_images(frames, min_dim=int(vcfg["min_resolution"]), torch_mod=torch)
        n_frames, in_h, in_w, _ = [int(d) for d in rgb.shape]

        topk_val = _mvsr.validate_finite_range(
            vcfg["default_topk_ratio"] if topk_ratio is None else topk_ratio,
            "topk_ratio",
            0.0,
            float(vcfg["max_topk_ratio"]),
            strict_lo=True,
        )
        kv_val = _mvsr.validate_finite_range(
            vcfg["default_kv_ratio"] if kv_ratio is None else kv_ratio,
            "kv_ratio",
            float(vcfg["min_kv_ratio"]),
            float(vcfg["max_kv_ratio"]),
        )
        lr_val = int(vcfg["default_local_range"] if local_range is None else local_range)
        min_lr, max_lr = int(vcfg["min_local_range"]), int(vcfg["max_local_range"])
        if not (min_lr <= lr_val <= max_lr) or (lr_val % 2) == 0:
            raise ValueError(f"local_range must be odd in [{min_lr}, {max_lr}], got {lr_val!r}")
        sigma = _mvsr.validate_finite_range(
            vcfg["default_sigma"] if noise_scale is None else noise_scale, "noise_scale", 0.0, 2.0
        )
        c_mode = str(vcfg["default_color_mode"] if color_correction is None else color_correction)
        _mvsr.color_mode_to_enum(c_mode)
        blend = _mvsr.validate_finite_range(
            vcfg["default_fidelity_blend"] if fidelity_blend is None else fidelity_blend,
            "fidelity_blend",
            0.0,
            1.0,
        )
        t_sz = int(vcfg["default_tile_h"] if tile_size is None else tile_size)
        t_ov = int(vcfg["default_overlap"] if tile_overlap is None else tile_overlap)
        t_sz, t_ov = _mvsr.validate_tile_params(t_sz, t_ov, align_multiple=align, max_res=max_res)

        _mvsr.validate_vsr_session_options(
            {"vsr_lcsa": {"topk_ratio": topk_val, "kv_ratio": kv_val, "local_range": lr_val}}
        )

        out_h, out_w = in_h * scale, in_w * scale
        if out_h > max_res or out_w > max_res:
            raise ValueError(f"Output dimensions {out_w}x{out_h} exceed {max_res}")

        padded_count, effective_frames = _mvsr.flashvsr_frame_plan(n_frames)
        first_trim = int(vcfg["first_chunk_trim"])
        head = rgb[0:1].repeat(first_trim, 1, 1, 1)
        tail_n = max(0, effective_frames - first_trim - n_frames)
        work_rgb = (
            torch.cat([head, rgb, rgb[-1:].repeat(tail_n, 1, 1, 1)], dim=0)
            if tail_n > 0
            else torch.cat([head, rgb], dim=0)[:effective_frames]
        )
        in_align = max(1, align // scale)
        pad_in_h = _align_up(in_h, in_align) - in_h
        pad_in_w = _align_up(in_w, in_align) - in_w
        if pad_in_h > 0 or pad_in_w > 0:
            work_rgb = torch.nn.functional.pad(
                work_rgb.permute(0, 3, 1, 2), (0, pad_in_w, 0, pad_in_h), mode="replicate"
            ).permute(0, 2, 3, 1)

        budget_bytes = (
            self.transformer.vram_budget_mb * (1 << 20)
            if self.transformer.vram_budget_mb > 0
            else _mvsr.DEFAULT_VRAM_BUDGET_BYTES
        )

        def _tile_fn(t_in: Any, t_h: int, t_w: int, rect: dict[str, int]) -> Any:
            if self._runner is not None:
                return self._runner(
                    arch=self.arch,
                    frames=t_in,
                    out_h=t_h,
                    out_w=t_w,
                    rect=rect,
                    scale_factor=scale,
                    mode=getattr(self.transformer, "mode", "tiny_long"),
                    lq_proj_mode=getattr(self.transformer, "lq_proj_mode", "buffer"),
                    topk_ratio=topk_val,
                    kv_ratio=kv_val,
                    local_range=lr_val,
                    sigma=sigma,
                    seed=seed,
                    padded_count=padded_count,
                    effective_frames=effective_frames,
                )
            return self._run_native_vsr_tile(
                tile_rgb=t_in,
                out_h=t_h,
                out_w=t_w,
                sigma=sigma,
                seed=seed,
                tile_index=int(rect["tile_index"]),
                total_stream_chunks=1,
                topk_ratio=topk_val,
                kv_ratio=kv_val,
                local_range=lr_val,
                upscale_factor=scale,
                is_final_stream_chunk=True,
                torch_mod=torch,
            )

        up_work = _run_tiled_frames(
            work_rgb,
            (in_h + pad_in_h) * scale,
            (in_w + pad_in_w) * scale,
            scale_factor=scale,
            align_multiple=align,
            tile_size=t_sz,
            tile_overlap=t_ov,
            vram_budget_bytes=budget_bytes,
            bytes_per_out_px=int(vcfg["bytes_per_out_px"]),
            tile_fn=_tile_fn,
            lib=self._runtime.lib,
            torch_mod=torch,
        )
        return self._finish_frames(
            rgb,
            alpha,
            up_work[first_trim : first_trim + n_frames, :out_h, :out_w, :],
            color_mode=c_mode,
            fidelity_blend=blend,
            torch_mod=torch,
        )


__all__ = [
    "QuantFuncSeedVR2Pipeline",
    "QuantFuncRelayVSRPipeline",
    "QuantFuncFlashVSRPipeline",
    "ensure_safetensors_artifact",
]
