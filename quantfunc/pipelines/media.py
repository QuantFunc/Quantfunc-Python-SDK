"""Media resolution mapping, zero-loop image conversion, and native AV MP4 export.

Model-agnostic L4a helpers with zero top-level optional-dependency imports
(``av``, ``imageio_ffmpeg``, ``PIL``, and ``numpy`` are imported lazily only
when needed).
"""

from __future__ import annotations

import ctypes
import math
import os
import re
import secrets
import shutil
import subprocess
import tempfile
import wave
from collections.abc import Mapping, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal, NamedTuple

import torch

_OUTPUT_MULTIPLE: int = 64
_MIN_OUTPUT_DIM: int = 128
_STAGE1_MULTIPLE: int = 32
_UPSCALE_RATIO_MIN: float = 1.0
_UPSCALE_RATIO_MAX: float = 4.0

_VALID_NORMALIZE_MODES: tuple[str, ...] = ("neg1_pos1", "0_1", "none")
_VALID_EXPORT_BACKENDS: tuple[str, ...] = ("auto", "pyav", "ffmpeg")
_SAFE_CODEC_RE = re.compile(r"^[A-Za-z0-9_.-]+$")

_NEG1_POS1_THRESHOLD: float = -0.05
_INT16_DIVISOR: float = 32768.0
_PCM_INT16_SCALE: float = 32767.0
_AAC_FALLBACK_FRAME_SIZE: int = 1024
_FLOAT32_BYTES: int = 4
_RATE_MAX_DENOMINATOR: int = 10000
_MAX_CRF: int = 51
_MAX_STDERR_CHARS: int = 512

VIDEO_RESOLUTION_TIERS: dict[str, int] = {
    "320p": 576 * 320,
    "480p": 832 * 480,
    "720p": 1280 * 720,
    "768p": 1344 * 768,
    "1080p": 1920 * 1080,
}

VIDEO_ASPECT_RATIOS: dict[str, tuple[int, int]] = {
    "16:9": (16, 9),
    "9:16": (9, 16),
    "1:1": (1, 1),
    "4:3": (4, 3),
    "3:4": (3, 4),
    "3:2": (3, 2),
    "2:3": (2, 3),
    "21:9": (21, 9),
    "9:21": (9, 21),
}

_ASPECT_RATIO_ALIASES: dict[str, str] = {
    "16:9 (Widescreen)": "16:9",
    "9:16 (Portrait Widescreen)": "9:16",
    "1:1 (Square)": "1:1",
    "4:3 (Standard)": "4:3",
    "3:4 (Portrait Standard)": "3:4",
    "3:2 (Photo)": "3:2",
    "2:3 (Portrait Photo)": "2:3",
    "21:9 (Ultrawide)": "21:9",
    "9:21 (Portrait Ultrawide)": "9:21",
}


class VideoResolution(NamedTuple):
    """Constant-area grid-aligned Stage-1 and final video dimensions in pixels."""

    output_width: int
    output_height: int
    stage1_width: int
    stage1_height: int


def _round_half_up(value: float) -> int:
    return math.floor(value + 0.5)


def _stage1_dim(dim: int, ratio: float) -> int:
    if abs(ratio - 2.0) < 1e-9:
        return dim // 2
    if abs(ratio - 1.5) < 1e-9:
        return max(
            _STAGE1_MULTIPLE,
            ((2 * (dim // _STAGE1_MULTIPLE) + 1) // 3) * _STAGE1_MULTIPLE,
        )
    return max(
        _STAGE1_MULTIPLE,
        min(dim, _round_half_up((dim / ratio) / float(_STAGE1_MULTIPLE)) * _STAGE1_MULTIPLE),
    )


def resolve_video_resolution(
    resolution: str = "768p",
    aspect_ratio: str = "16:9",
    upscale_factor: float = 2.0,
) -> VideoResolution:
    """Resolve constant-area video output and Stage-1 pixel dimensions.

    Matches the universal resolution selector across all 5 tiers
    (``320p``/``480p``/``720p``/``768p``/``1080p``) and 9 aspect ratios (short
    tags such as ``"16:9"`` or full labels such as ``"16:9 (Widescreen)"``).
    """
    if not isinstance(resolution, str) or resolution not in VIDEO_RESOLUTION_TIERS:
        raise ValueError(
            f"resolution must be one of {list(VIDEO_RESOLUTION_TIERS)}, got {resolution!r}"
        )
    if not isinstance(aspect_ratio, str):
        raise ValueError(
            f"aspect_ratio must be one of {list(VIDEO_ASPECT_RATIOS)}, got {aspect_ratio!r}"
        )
    canonical_ratio = _ASPECT_RATIO_ALIASES.get(aspect_ratio, aspect_ratio)
    if canonical_ratio not in VIDEO_ASPECT_RATIOS:
        raise ValueError(
            f"aspect_ratio must be one of {list(VIDEO_ASPECT_RATIOS)}, got {aspect_ratio!r}"
        )

    if isinstance(upscale_factor, bool) or not isinstance(upscale_factor, int | float):
        raise ValueError(
            f"upscale_factor must be a number in [{_UPSCALE_RATIO_MIN}, {_UPSCALE_RATIO_MAX}], "
            f"got {upscale_factor!r}"
        )
    try:
        r_scale = float(upscale_factor)
    except OverflowError as exc:
        raise ValueError(
            f"upscale_factor out of range [{_UPSCALE_RATIO_MIN}, {_UPSCALE_RATIO_MAX}], "
            f"got {upscale_factor!r}"
        ) from exc
    if not math.isfinite(r_scale) or r_scale < _UPSCALE_RATIO_MIN or r_scale > _UPSCALE_RATIO_MAX:
        raise ValueError(
            f"upscale_factor must be in [{_UPSCALE_RATIO_MIN}, {_UPSCALE_RATIO_MAX}], "
            f"got {upscale_factor!r}"
        )

    w_ratio, h_ratio = VIDEO_ASPECT_RATIOS[canonical_ratio]
    target_pixels = VIDEO_RESOLUTION_TIERS[resolution]
    scale = math.sqrt(target_pixels / float(w_ratio * h_ratio))

    output_width = max(
        _MIN_OUTPUT_DIM,
        _round_half_up(w_ratio * scale / float(_OUTPUT_MULTIPLE)) * _OUTPUT_MULTIPLE,
    )
    output_height = max(
        _MIN_OUTPUT_DIM,
        _round_half_up(h_ratio * scale / float(_OUTPUT_MULTIPLE)) * _OUTPUT_MULTIPLE,
    )

    return VideoResolution(
        output_width=int(output_width),
        output_height=int(output_height),
        stage1_width=int(_stage1_dim(output_width, r_scale)),
        stage1_height=int(_stage1_dim(output_height, r_scale)),
    )


def _validate_size_pair(size: tuple[int, int]) -> tuple[int, int]:
    if isinstance(size, str | bytes) or not isinstance(size, Sequence) or len(size) != 2:
        raise ValueError(f"size must be a (width, height) 2-tuple, got {size!r}")
    w, h = size[0], size[1]
    if isinstance(w, bool) or isinstance(h, bool) or not isinstance(w, int) or not isinstance(h, int):
        raise ValueError(f"size dimensions must be positive integers, got {size!r}")
    if w <= 0 or h <= 0:
        raise ValueError(f"size dimensions must be positive integers, got {size!r}")
    return int(w), int(h)


def _is_pil_like(obj: Any) -> bool:
    return (
        callable(getattr(obj, "convert", None))
        and callable(getattr(obj, "tobytes", None))
        and isinstance(getattr(obj, "size", None), tuple)
        and len(obj.size) == 2
    )


def _pil_rgb_to_uint8_hwc(rgb: Any) -> torch.Tensor:
    w_img, h_img = rgb.size
    if w_img <= 0 or h_img <= 0:
        raise ValueError(f"Image dimensions must be positive, got {(w_img, h_img)}")
    raw_bytes = rgb.tobytes()
    expected = int(h_img) * int(w_img) * 3
    if len(raw_bytes) != expected:
        raise ValueError(f"Unexpected RGB byte length {len(raw_bytes)} for image size {(w_img, h_img)}")
    return torch.frombuffer(bytearray(raw_bytes), dtype=torch.uint8).reshape(int(h_img), int(w_img), 3)


def pil_to_tensor(
    image: Any,
    *,
    size: tuple[int, int] | None = None,
    dtype: torch.dtype = torch.float32,
    normalize: Literal["neg1_pos1", "0_1", "none"] = "neg1_pos1",
) -> torch.Tensor:
    """Convert a ``PIL.Image`` or image file path into a ``[1, 3, H, W]`` tensor without Python pixel loops.

    Uses ``torch.frombuffer(bytearray(rgb.tobytes()), dtype=torch.uint8)`` with zero
    Python per-pixel loops and zero NumPy dependency.
    """
    if not isinstance(normalize, str) or normalize not in _VALID_NORMALIZE_MODES:
        raise ValueError(
            f"normalize must be one of {_VALID_NORMALIZE_MODES}, got {normalize!r}"
        )
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"dtype must be a torch.dtype, got {dtype!r}")
    if normalize != "none" and not dtype.is_floating_point:
        raise ValueError(f"normalize={normalize!r} requires a floating-point dtype, got {dtype}")

    target_size = _validate_size_pair(size) if size is not None else None

    if isinstance(image, str | os.PathLike):
        raw_path = os.fspath(image)
        if not isinstance(raw_path, str) or not raw_path.strip() or "\x00" in raw_path:
            raise ValueError("image path must be a non-empty string without NUL bytes")
        try:
            from PIL import Image
        except ImportError as exc:
            raise ImportError(
                "Pillow is required to load image paths. Install with `pip install pillow`."
            ) from exc
        with Image.open(os.path.expanduser(raw_path)) as opened:
            rgb = opened.convert("RGB")
            if target_size is not None and rgb.size != target_size:
                rgb = rgb.resize(target_size)
    elif _is_pil_like(image):
        rgb = image.convert("RGB")
        if target_size is not None and rgb.size != target_size:
            rgb = rgb.resize(target_size)
    else:
        raise TypeError(
            f"pil_to_tensor expected a PIL.Image or path, got {type(image).__name__}"
        )

    hwc = _pil_rgb_to_uint8_hwc(rgb)
    chw = hwc.permute(2, 0, 1).unsqueeze(0).contiguous()

    if normalize == "none":
        return chw.to(dtype=dtype)
    if normalize == "0_1":
        return (chw.to(dtype=torch.float32) / 255.0).to(dtype=dtype)
    return (chw.to(dtype=torch.float32) / 127.5 - 1.0).to(dtype=dtype)


def _require_pos_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _tensor_to_bytes(tensor: torch.Tensor) -> bytes:
    cpu_contig = tensor.detach().cpu().contiguous()
    if cpu_contig.numel() == 0:
        return b""
    return ctypes.string_at(
        cpu_contig.data_ptr(),
        cpu_contig.numel() * cpu_contig.element_size(),
    )


def _to_cpu_tensor(obj: Any, *, name: str) -> torch.Tensor:
    if torch.is_tensor(obj):
        return obj.detach().cpu()
    if hasattr(obj, "__array__"):
        return torch.as_tensor(obj).detach().cpu()
    raise ValueError(f"{name} must be a torch.Tensor or array-like, got {type(obj).__name__}")


def _normalize_video_frames(frames: Any) -> torch.Tensor:
    """Normalize supported video frame representations into contiguous CPU uint8 ``[T, H, W, 3]``."""
    if frames is None or isinstance(frames, str | bytes | bool):
        raise ValueError(f"frames must be a non-empty tensor or frame sequence, got {type(frames).__name__}")

    tensor_4d: torch.Tensor | None = None
    if torch.is_tensor(frames) or hasattr(frames, "__array__"):
        t = _to_cpu_tensor(frames, name="frames")
        if t.ndim == 5:
            if int(t.shape[0]) != 1:
                raise ValueError(f"Expected batch size 1 for 5D frames tensor, got {int(t.shape[0])}")
            if int(t.shape[-1]) == 3:
                tensor_4d = t[0]
            elif int(t.shape[2]) == 3:
                tensor_4d = t[0].permute(0, 2, 3, 1)
            elif int(t.shape[1]) == 3:
                tensor_4d = t[0].permute(1, 2, 3, 0)
            else:
                raise ValueError(f"5D frames tensor must have 3 RGB channels, got shape {tuple(t.shape)}")
        elif t.ndim == 4:
            if int(t.shape[-1]) == 3:
                tensor_4d = t
            elif int(t.shape[1]) == 3:
                tensor_4d = t.permute(0, 2, 3, 1)
            else:
                raise ValueError(f"4D frames tensor must have 3 RGB channels, got shape {tuple(t.shape)}")
        else:
            raise ValueError(f"frames tensor must be 4D or 5D, got {t.ndim}D with shape {tuple(t.shape)}")
    elif isinstance(frames, Sequence):
        if not frames:
            raise ValueError("frames sequence must not be empty")
        seq: Sequence[Any] = frames
        first = seq[0]
        if (
            isinstance(first, Sequence)
            and not isinstance(first, str | bytes)
            and not torch.is_tensor(first)
            and not hasattr(first, "__array__")
        ):
            if len(seq) != 1:
                raise ValueError(f"Expected batch size 1 for nested frame sequences, got {len(seq)}")
            seq = first
            if not seq:
                raise ValueError("frames sequence must not be empty")
            first = seq[0]

        if _is_pil_like(first):
            hwc_list: list[torch.Tensor] = []
            expected_size: tuple[int, int] | None = None
            for idx, item in enumerate(seq):
                if not _is_pil_like(item):
                    raise ValueError(f"frames[{idx}] is not a PIL-compatible image")
                rgb = item.convert("RGB")
                if expected_size is None:
                    expected_size = (int(rgb.size[0]), int(rgb.size[1]))
                elif (int(rgb.size[0]), int(rgb.size[1])) != expected_size:
                    raise ValueError(
                        f"All video frames must share identical dimensions; "
                        f"expected {expected_size}, got {rgb.size} at frame {idx}"
                    )
                hwc_list.append(_pil_rgb_to_uint8_hwc(rgb))
            tensor_4d = torch.stack(hwc_list, dim=0)
        elif torch.is_tensor(first) or hasattr(first, "__array__"):
            frame_tensors: list[torch.Tensor] = []
            expected_hwc: tuple[int, int, int] | None = None
            for idx, item in enumerate(seq):
                ft = _to_cpu_tensor(item, name=f"frames[{idx}]")
                if ft.ndim != 3:
                    raise ValueError(f"frames[{idx}] must be 3D [H,W,3] or [3,H,W], got shape {tuple(ft.shape)}")
                if int(ft.shape[-1]) == 3:
                    hwc = ft
                elif int(ft.shape[0]) == 3:
                    hwc = ft.permute(1, 2, 0)
                else:
                    raise ValueError(f"frames[{idx}] must have 3 RGB channels, got shape {tuple(ft.shape)}")
                if expected_hwc is None:
                    expected_hwc = tuple(int(d) for d in hwc.shape)
                elif tuple(int(d) for d in hwc.shape) != expected_hwc:
                    raise ValueError(
                        f"All video frames must share identical dimensions; "
                        f"expected {expected_hwc}, got {tuple(hwc.shape)} at frame {idx}"
                    )
                frame_tensors.append(hwc)
            tensor_4d = torch.stack(frame_tensors, dim=0)
        else:
            raise ValueError(f"Unsupported frame element type: {type(first).__name__}")
    else:
        raise ValueError(f"Unsupported frames input type: {type(frames).__name__}")

    assert tensor_4d is not None
    t_count, h_dim, w_dim, c_dim = (int(d) for d in tensor_4d.shape)
    if t_count <= 0 or h_dim <= 0 or w_dim <= 0 or c_dim != 3:
        raise ValueError(f"Invalid video frames shape {tuple(tensor_4d.shape)}; expected non-empty [T, H, W, 3]")
    if (h_dim % 2) != 0 or (w_dim % 2) != 0:
        raise ValueError(
            f"Video dimensions must be positive even integers for yuv420p encoding, got {w_dim}x{h_dim}"
        )

    if tensor_4d.dtype == torch.uint8:
        return tensor_4d.contiguous()
    if tensor_4d.is_floating_point():
        f32 = tensor_4d.to(dtype=torch.float32)
        if not bool(torch.isfinite(f32).all()):
            raise ValueError("Video frames contain NaN or Inf values")
        if float(f32.min().item()) < _NEG1_POS1_THRESHOLD:
            f32 = (f32 + 1.0) * 0.5
        return f32.clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8).contiguous()
    raise ValueError(f"Unsupported video frames dtype: {tensor_4d.dtype}")


def _normalize_audio(audio: Any, default_sample_rate: int) -> tuple[torch.Tensor | None, int]:
    """Normalize supported audio inputs into ``(float32 [C, T] in [-1, 1], sample_rate)``."""
    eff_sr = _require_pos_int(default_sample_rate, "audio_sample_rate")
    if audio is None:
        return None, eff_sr

    raw_wav: Any
    if isinstance(audio, Mapping):
        if "waveform" not in audio:
            raise ValueError("audio mapping must include a 'waveform' entry")
        raw_wav = audio["waveform"]
        if audio.get("sample_rate") is not None:
            eff_sr = _require_pos_int(audio["sample_rate"], "audio['sample_rate']")
    elif (
        isinstance(audio, tuple)
        and len(audio) == 2
        and isinstance(audio[1], int)
        and not isinstance(audio[1], bool)
    ):
        raw_wav, sr_val = audio
        eff_sr = _require_pos_int(sr_val, "audio[1] (sample_rate)")
    else:
        raw_wav = audio

    wav = _to_cpu_tensor(raw_wav, name="audio")
    if wav.ndim == 1:
        wav_2d = wav.unsqueeze(0)
    elif wav.ndim == 2:
        c_dim, t_dim = int(wav.shape[0]), int(wav.shape[1])
        if c_dim > 2 and t_dim <= 2:
            raise ValueError(
                f"Ambiguous 2D audio shape {tuple(wav.shape)}; expected channels-first (C, T) with C in {{1, 2}}"
            )
        if c_dim not in (1, 2):
            raise ValueError(f"Expected 1 or 2 audio channels (C, T), got shape {tuple(wav.shape)}")
        wav_2d = wav
    elif wav.ndim == 3:
        if int(wav.shape[0]) != 1:
            raise ValueError(f"Expected audio batch size 1 for 3D tensor, got {int(wav.shape[0])}")
        wav_2d = wav[0]
        if int(wav_2d.shape[0]) not in (1, 2):
            raise ValueError(f"Expected 1 or 2 audio channels (B, C, T), got shape {tuple(wav.shape)}")
    else:
        raise ValueError(f"Audio tensor must be 1D, 2D, or 3D, got {wav.ndim}D with shape {tuple(wav.shape)}")

    if int(wav_2d.shape[1]) <= 0:
        raise ValueError("Audio waveform must not be empty")

    if wav_2d.dtype == torch.int16:
        wav_f32 = wav_2d.to(dtype=torch.float32) / _INT16_DIVISOR
    elif wav_2d.is_floating_point():
        wav_f32 = wav_2d.to(dtype=torch.float32)
        if not bool(torch.isfinite(wav_f32).all()):
            raise ValueError("Audio waveform contains NaN or Inf values")
    else:
        raise ValueError(f"Unsupported audio dtype: {wav_2d.dtype}")

    return wav_f32.clamp(-1.0, 1.0).contiguous(), eff_sr


def _export_pyav_mp4(
    frames_u8: torch.Tensor,
    audio_f32: torch.Tensor | None,
    *,
    tmp_mp4: Path,
    fps: float,
    sample_rate: int,
    video_codec: str,
    crf: int,
    audio_bitrate: int,
) -> None:
    import av

    num_frames, height, width, _ = (int(d) for d in frames_u8.shape)
    row_bytes = width * 3
    v_opts = {"crf": str(crf), "preset": "medium"} if video_codec in ("libx264", "libx265") else {}

    with av.open(str(tmp_mp4), mode="w", format="mp4", options={"movflags": "faststart"}) as container:
        vstream = container.add_stream(
            video_codec,
            rate=Fraction(fps).limit_denominator(_RATE_MAX_DENOMINATOR),
        )
        vstream.width = width
        vstream.height = height
        vstream.pix_fmt = "yuv420p"
        if v_opts:
            vstream.options = v_opts

        astream = None
        if audio_f32 is not None:
            channels = int(audio_f32.shape[0])
            astream = container.add_stream("aac", rate=sample_rate)
            astream.layout = "mono" if channels == 1 else "stereo"
            astream.bit_rate = audio_bitrate

        for idx in range(num_frames):
            vframe = av.VideoFrame(width, height, "rgb24")
            plane = vframe.planes[0]
            frame_hwc = frames_u8[idx]
            if plane.line_size == row_bytes and plane.buffer_size == height * row_bytes:
                plane.update(_tensor_to_bytes(frame_hwc))
            else:
                stride = int(plane.line_size)
                padded = torch.zeros((height, stride), dtype=torch.uint8)
                padded[:, :row_bytes].copy_(frame_hwc.reshape(height, row_bytes))
                raw_buf = _tensor_to_bytes(padded)
                if len(raw_buf) < plane.buffer_size:
                    raw_buf = raw_buf.ljust(plane.buffer_size, b"\x00")
                plane.update(raw_buf[: plane.buffer_size])
            vframe.pts = idx
            for pkt in vstream.encode(vframe):
                container.mux(pkt)
        for pkt in vstream.encode():
            container.mux(pkt)

        if astream is not None and audio_f32 is not None:
            channels, total_samples = int(audio_f32.shape[0]), int(audio_f32.shape[1])
            layout = "mono" if channels == 1 else "stereo"
            frame_size = int(getattr(astream.codec_context, "frame_size", 0) or _AAC_FALLBACK_FRAME_SIZE)
            a_time_base = Fraction(1, sample_rate)
            for offset in range(0, total_samples, frame_size):
                chunk_len = min(frame_size, total_samples - offset)
                aframe = av.AudioFrame(format="fltp", layout=layout, samples=chunk_len)
                aframe.sample_rate = sample_rate
                aframe.time_base = a_time_base
                aframe.pts = offset
                expected_bytes = chunk_len * _FLOAT32_BYTES
                for ch in range(channels):
                    raw_ch = _tensor_to_bytes(audio_f32[ch, offset : offset + chunk_len])
                    pl = aframe.planes[ch]
                    if len(raw_ch) < pl.buffer_size:
                        raw_ch = raw_ch.ljust(pl.buffer_size, b"\x00")
                    pl.update(raw_ch[:expected_bytes] if pl.buffer_size == expected_bytes else raw_ch[: pl.buffer_size])
                for pkt in astream.encode(aframe):
                    container.mux(pkt)
            for pkt in astream.encode():
                container.mux(pkt)


def _resolve_ffmpeg_exe() -> str:
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe:
            return str(exe)
    except ImportError:
        pass
    which_exe = shutil.which("ffmpeg")
    if which_exe:
        return which_exe
    raise RuntimeError(
        "Neither PyAV ('av') nor 'imageio-ffmpeg'/'ffmpeg' is available for MP4 export. "
        "Install with `pip install quantfunc[video]`."
    )


def _export_ffmpeg_mp4(
    frames_u8: torch.Tensor,
    audio_f32: torch.Tensor | None,
    *,
    tmp_mp4: Path,
    fps: float,
    sample_rate: int,
    video_codec: str,
    crf: int,
    audio_bitrate: int,
) -> None:
    ffmpeg_exe = _resolve_ffmpeg_exe()
    _, height, width, _ = (int(d) for d in frames_u8.shape)
    raw_rgb = _tensor_to_bytes(frames_u8)

    wav_path: Path | None = None
    try:
        if audio_f32 is not None:
            channels = int(audio_f32.shape[0])
            pcm_i16 = (audio_f32.transpose(0, 1).clamp(-1.0, 1.0) * _PCM_INT16_SCALE).round().to(torch.int16)
            pcm_bytes = _tensor_to_bytes(pcm_i16)
            fd, wav_name = tempfile.mkstemp(prefix=".tmp-wav-", suffix=".wav", dir=str(tmp_mp4.parent))
            os.close(fd)
            wav_path = Path(wav_name)
            # Write and close WAV handle strictly BEFORE spawning ffmpeg (Windows sharing safety).
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(channels)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate)
                wf.writeframes(pcm_bytes)

        cmd: list[str] = [
            ffmpeg_exe,
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            repr(float(fps)),
            "-i",
            "-",
        ]
        if wav_path is not None:
            cmd.extend(["-i", str(wav_path)])
        cmd.extend(["-c:v", video_codec, "-pix_fmt", "yuv420p"])
        if video_codec in ("libx264", "libx265"):
            cmd.extend(["-crf", str(crf)])
        if wav_path is not None:
            cmd.extend(["-c:a", "aac", "-b:a", str(audio_bitrate), "-ar", str(sample_rate)])
        cmd.extend(["-movflags", "+faststart", "-f", "mp4", str(tmp_mp4)])

        proc = subprocess.run(cmd, input=raw_rgb, shell=False, check=False, capture_output=True)
        if proc.returncode != 0:
            stderr_text = proc.stderr.decode("utf-8", errors="replace").strip()
            snippet = stderr_text[-_MAX_STDERR_CHARS:] if stderr_text else "no stderr output"
            raise RuntimeError(f"ffmpeg exited with code {proc.returncode}: {snippet}")
    finally:
        if wav_path is not None:
            try:
                wav_path.unlink(missing_ok=True)
            except OSError:
                pass


def export_av_mp4(
    frames: Sequence[Any] | torch.Tensor,
    audio: Any | None = None,
    output_path: str | os.PathLike[str] = "output.mp4",
    *,
    fps: float = 24.0,
    audio_sample_rate: int = 32000,
    video_codec: str = "libx264",
    crf: int = 18,
    audio_bitrate: int = 192000,
    backend: Literal["auto", "pyav", "ffmpeg"] = "auto",
) -> Path:
    """Export video frames and optional audio waveform into a faststart H.264/AAC MP4 file."""
    if (
        not isinstance(video_codec, str)
        or not video_codec
        or video_codec in (".", "..")
        or video_codec.startswith("-")
        or _SAFE_CODEC_RE.fullmatch(video_codec) is None
    ):
        raise ValueError(f"Invalid video_codec {video_codec!r}; expected [A-Za-z0-9_.-]+ without leading '-'")

    if isinstance(fps, bool) or not isinstance(fps, int | float) or not math.isfinite(float(fps)) or float(fps) <= 0.0:
        raise ValueError(f"fps must be a positive finite number, got {fps!r}")
    fps_f = float(fps)

    sr_int = _require_pos_int(audio_sample_rate, "audio_sample_rate")
    if isinstance(crf, bool) or not isinstance(crf, int) or not (0 <= crf <= _MAX_CRF):
        raise ValueError(f"crf must be an integer in [0, {_MAX_CRF}], got {crf!r}")
    bitrate_int = _require_pos_int(audio_bitrate, "audio_bitrate")

    if not isinstance(backend, str) or backend not in _VALID_EXPORT_BACKENDS:
        raise ValueError(f"backend must be one of {_VALID_EXPORT_BACKENDS}, got {backend!r}")

    if not isinstance(output_path, str | os.PathLike):
        raise ValueError(f"output_path must be a string or PathLike, got {type(output_path).__name__}")
    raw_out = os.fspath(output_path)
    if not isinstance(raw_out, str) or not raw_out.strip() or "\x00" in raw_out:
        raise ValueError("output_path must be a non-empty path without NUL bytes")
    dst = Path(os.path.abspath(os.path.expanduser(raw_out)))
    if dst.exists() and dst.is_dir():
        raise ValueError(f"output_path points to an existing directory: {dst}")

    frames_u8 = _normalize_video_frames(frames)
    audio_f32, eff_sr = _normalize_audio(audio, sr_int)

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp4 = dst.parent / f".tmp-{os.getpid()}-{secrets.token_hex(6)}.mp4"
    try:
        if backend == "pyav":
            try:
                _export_pyav_mp4(
                    frames_u8,
                    audio_f32,
                    tmp_mp4=tmp_mp4,
                    fps=fps_f,
                    sample_rate=eff_sr,
                    video_codec=video_codec,
                    crf=crf,
                    audio_bitrate=bitrate_int,
                )
            except ImportError as exc:
                raise RuntimeError("PyAV ('av') is not installed for backend='pyav'.") from exc
        elif backend == "ffmpeg":
            _export_ffmpeg_mp4(
                frames_u8,
                audio_f32,
                tmp_mp4=tmp_mp4,
                fps=fps_f,
                sample_rate=eff_sr,
                video_codec=video_codec,
                crf=crf,
                audio_bitrate=bitrate_int,
            )
        else:
            try:
                _export_pyav_mp4(
                    frames_u8,
                    audio_f32,
                    tmp_mp4=tmp_mp4,
                    fps=fps_f,
                    sample_rate=eff_sr,
                    video_codec=video_codec,
                    crf=crf,
                    audio_bitrate=bitrate_int,
                )
            except ImportError:
                _export_ffmpeg_mp4(
                    frames_u8,
                    audio_f32,
                    tmp_mp4=tmp_mp4,
                    fps=fps_f,
                    sample_rate=eff_sr,
                    video_codec=video_codec,
                    crf=crf,
                    audio_bitrate=bitrate_int,
                )
        os.replace(tmp_mp4, dst)
    finally:
        try:
            tmp_mp4.unlink(missing_ok=True)
        except OSError:
            pass
    return dst


__all__ = [
    "VIDEO_ASPECT_RATIOS",
    "VIDEO_RESOLUTION_TIERS",
    "VideoResolution",
    "export_av_mp4",
    "pil_to_tensor",
    "resolve_video_resolution",
]
