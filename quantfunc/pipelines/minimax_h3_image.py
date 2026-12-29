"""MiniMax-H3-Image pipeline loader, sigma interpolation helper, and PDD T2I/edit runner."""

from __future__ import annotations

from quantfunc.core.tensor_bytes import tensor_cpu_bytes_view
import dataclasses
import importlib
import logging
import math
import os
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import torch

from quantfunc.core.checkpoint import sniff_safetensors_header
from quantfunc.core.cond_select import ConditionKeepPlan, ConditionSelectConfig
from quantfunc.core.cond_select_providers import resolve_mask_provider, submit_condition_masks
from quantfunc.core.config import ParallelConfig
from quantfunc.core.sol import SolConfig
from quantfunc.enhance import (
    FaceRefineConfig,
    RegionRefineConfig,
    RegionTrackBundle,
    SdkRefineBackend,
)
from quantfunc.models.minimax_h3_image import QuantFuncMiniMaxH3ImageTransformer2DModel
from quantfunc.core._pipe_hooks import detach_session_hooks
from quantfunc.pipelines._common import (
    _TRANSFORMER_LOAD_KWARGS,
    _callable_accepts_kwarg,
    align_size,
    apply_loader_accel_options,
    apply_loader_cond_select_options,
    apply_loader_refine_options,
    resolve_pipeline_parallel_args,
    apply_optional_face_refine,
    attach_pipeline_face_refine,
    build_loader_xfm_accel_kwargs,
    close_pipeline_components,
    finalize_pipeline_load,
    infer_module_device_dtype,
    invoke_pipeline_face_refine,
    make_2d_serial_refine_backend,
    resolve_pipeline_execution_device,
    resolve_refine_prompt_context,
    validate_face_refine_args,
    validate_loader_accel_options,
    validate_loader_refine_options,
)
from quantfunc.pipelines.minimax_h3 import (
    _attach_pipeline_close_ownership,
    _decode_h3_latent_to_01,
    _DiffusersFastClipAdapter,
    _load_h3_fast_clip_adapter,
    _resolve_h3_text_encoder_device_id,
    _validate_h3_text_encoder_args,
    _validate_h3_vae_args,
    build_h3_vlm_text_keep_plan,
    encode_h3_image_latent,
)
from quantfunc.sampling.res_multistep import FlowMatchResMultistepScheduler, _sample_randn
from quantfunc.sampling.sigmas import build_linear_sigmas, interpolate_anchor_sigmas

_DEFAULT_SPATIAL_SCALE = 16
logger = logging.getLogger(__name__)
_DEFAULT_IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
_DEFAULT_IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
_VALID_OUTPUT_TYPES: tuple[str, ...] = ("pil", "pt", "latent", "np")
_VALID_H3_IMAGE_SCHEDULERS: tuple[str, ...] = ("euler", "res_multistep", "keep")
_MAX_SAFETENSORS_HEADER_BYTES: int = 64 * 1024 * 1024


class _EmbeddedJsonTokenizer:
    """Minimal tokenizer wrapper built from an embedded safetensors ``*_tokenizer_json`` string."""

    def __init__(self, tokenizer_obj: Any) -> None:
        self._tokenizer = tokenizer_obj
        pad_id: int | None = None
        padding_cfg = getattr(tokenizer_obj, "padding", None)
        if isinstance(padding_cfg, Mapping):
            cand = padding_cfg.get("pad_id")
            if isinstance(cand, int) and not isinstance(cand, bool) and cand >= 0:
                pad_id = int(cand)
        if pad_id is None:
            token_to_id = getattr(tokenizer_obj, "token_to_id", None)
            if callable(token_to_id):
                for tok in ("<|endoftext|>", "<pad>", "</s>"):
                    cand = token_to_id(tok)
                    if isinstance(cand, int) and not isinstance(cand, bool) and cand >= 0:
                        pad_id = int(cand)
                        break
        self.pad_token_id: int = 0 if pad_id is None else pad_id

        raw_max_len = getattr(tokenizer_obj, "model_max_length", None)
        if raw_max_len is None:
            trunc_cfg = getattr(tokenizer_obj, "truncation", None)
            if isinstance(trunc_cfg, Mapping):
                raw_max_len = trunc_cfg.get("max_length")
        if isinstance(raw_max_len, int) and not isinstance(raw_max_len, bool) and raw_max_len > 0:
            self.model_max_length: int | None = int(raw_max_len)
        else:
            self.model_max_length = None

    def __call__(
        self,
        text: str | Sequence[str],
        *,
        return_tensors: str | None = "pt",
        padding: bool | str = False,
        truncation: bool | str = False,
        max_length: int | None = None,
        **_unused: Any,
    ) -> dict[str, Any]:
        if return_tensors not in (None, "pt"):
            raise ValueError(f"Unsupported return_tensors={return_tensors!r}; expected None or 'pt'.")

        if isinstance(padding, bool):
            pad_mode = "longest" if padding else "do_not_pad"
        elif isinstance(padding, str) and padding.strip().lower() in ("longest", "max_length", "do_not_pad"):
            pad_mode = padding.strip().lower()
        else:
            raise ValueError(
                f"Unsupported padding={padding!r}; expected bool, 'longest', 'max_length', or 'do_not_pad'."
            )

        if isinstance(truncation, bool):
            do_truncate = truncation
        elif isinstance(truncation, str):
            norm_trunc = truncation.strip().lower()
            if norm_trunc in ("longest_first", "only_first", "only_second"):
                do_truncate = True
            elif norm_trunc == "do_not_truncate":
                do_truncate = False
            else:
                raise ValueError(
                    f"Unsupported truncation={truncation!r}; expected bool, 'longest_first', 'only_first', "
                    "'only_second', or 'do_not_truncate'."
                )
        else:
            raise ValueError(f"Unsupported truncation={truncation!r}; expected bool or valid strategy string.")

        if max_length is not None and (isinstance(max_length, bool) or not isinstance(max_length, int) or max_length <= 0):
            raise ValueError(f"max_length must be a positive integer or None, got {max_length!r}.")

        eff_max_length = max_length if max_length is not None else self.model_max_length
        if pad_mode == "max_length" and eff_max_length is None:
            raise ValueError("padding='max_length' requires a positive max_length or tokenizer model_max_length.")

        if isinstance(text, str):
            texts = [text]
        elif isinstance(text, bytes | bytearray) or text is None or not isinstance(text, Sequence):
            raise ValueError(f"text must be a str or non-empty sequence of str, got {type(text).__name__}.")
        else:
            texts = list(text)
            if not texts:
                raise ValueError("text sequence must not be empty.")
            for idx, item in enumerate(texts):
                if not isinstance(item, str):
                    raise ValueError(f"text[{idx}] must be str, got {type(item).__name__}.")

        ids_batch: list[list[int]] = []
        mask_batch: list[list[int]] = []
        for item in texts:
            enc = self._tokenizer.encode(item)
            ids = [int(x) for x in enc.ids]
            raw_mask = getattr(enc, "attention_mask", None)
            if raw_mask is not None:
                mask = [int(x) for x in raw_mask]
                if len(mask) != len(ids):
                    raise ValueError(
                        f"Tokenizer returned mismatched attention_mask length {len(mask)} for {len(ids)} tokens."
                    )
            else:
                mask = [1] * len(ids)
            if not ids:
                ids = [self.pad_token_id]
                mask = [1]
            if do_truncate and eff_max_length is not None and len(ids) > eff_max_length:
                ids = ids[:eff_max_length]
                mask = mask[:eff_max_length]
            ids_batch.append(ids)
            mask_batch.append(mask)

        if pad_mode == "longest":
            target_len = max(len(row) for row in ids_batch)
        elif pad_mode == "max_length":
            target_len = int(eff_max_length)  # type: ignore[arg-type]
        else:
            target_len = 0

        if target_len > 0:
            for row, mask in zip(ids_batch, mask_batch, strict=True):
                pad_n = target_len - len(row)
                if pad_n > 0:
                    row.extend([self.pad_token_id] * pad_n)
                    mask.extend([0] * pad_n)

        if return_tensors == "pt":
            return {
                "input_ids": torch.tensor(ids_batch, dtype=torch.long),
                "attention_mask": torch.tensor(mask_batch, dtype=torch.long),
            }
        return {"input_ids": ids_batch, "attention_mask": mask_batch}


def _try_load_dir_tokenizer(base_dir: Path) -> Any | None:
    if not base_dir.is_dir():
        return None
    if (base_dir / "tokenizer").is_dir():
        cand = base_dir / "tokenizer"
    elif (base_dir / "tokenizer_config.json").is_file() or (base_dir / "tokenizer.json").is_file():
        cand = base_dir
    else:
        return None
    try:
        transformers_mod = importlib.import_module("transformers")
        return transformers_mod.AutoTokenizer.from_pretrained(str(cand))
    except Exception:  # noqa: BLE001
        return None


def _try_load_embedded_safetensors_tokenizer(weights_path: Path) -> Any | None:
    if not weights_path.is_file():
        return None
    try:
        header = sniff_safetensors_header(
            weights_path,
            max_header_bytes=_MAX_SAFETENSORS_HEADER_BYTES,
            validate_offsets=False,
        )
        if not isinstance(header, dict):
            return None
        meta = header.get("__metadata__")
        if not isinstance(meta, dict):
            return None
        tokenizers_mod = importlib.import_module("tokenizers")
        for key in sorted(meta):
            if key.endswith("_tokenizer_json") and isinstance(meta[key], str) and meta[key].strip():
                try:
                    tok_obj = tokenizers_mod.Tokenizer.from_str(meta[key])
                    return _EmbeddedJsonTokenizer(tok_obj)
                except Exception:  # noqa: BLE001
                    continue
    except Exception:  # noqa: BLE001
        return None
    return None


def _resolve_h3_image_tokenizer(
    model_id_or_path: str | os.PathLike[str],
    text_encoder_path: str | os.PathLike[str],
) -> Any | None:
    raw_model = os.fspath(model_id_or_path)
    raw_te = os.fspath(text_encoder_path)
    if not isinstance(raw_model, str) or "\x00" in raw_model:
        raise ValueError("model_id_or_path must be a string without NUL bytes")
    if not isinstance(raw_te, str) or "\x00" in raw_te:
        raise ValueError("text_encoder_path must be a string without NUL bytes")
    model_dir = Path(os.path.expanduser(raw_model))
    tok = _try_load_dir_tokenizer(model_dir)
    if tok is not None:
        return tok
    te_path = Path(os.path.expanduser(raw_te))
    te_parent = te_path if te_path.is_dir() else te_path.parent
    tok = _try_load_dir_tokenizer(te_parent)
    if tok is not None:
        return tok
    return _try_load_embedded_safetensors_tokenizer(te_path)


def build_h3_image_sigmas(
    num_steps: int,
    pdd_sigmas: Sequence[float] | None = None,
) -> list[float]:
    """Build MiniMax-H3-Image sigmas (length ``num_steps + 1``, descending from 1.0 to 0.0).

    When ``pdd_sigmas`` is non-empty, delegates anchor knot interpolation directly to
    ``interpolate_anchor_sigmas(..., shift=1.0)``. When ``pdd_sigmas`` is ``None`` or
    empty (e.g., ``pdd_steps == 1``), delegates to ``build_linear_sigmas(..., shift=1.0)``.
    """
    if isinstance(num_steps, bool) or not isinstance(num_steps, int) or num_steps <= 0:
        raise ValueError(f"num_steps must be a positive integer, got {num_steps!r}.")

    if pdd_sigmas is not None:
        if isinstance(pdd_sigmas, str | bytes | bytearray) or not isinstance(pdd_sigmas, Sequence):
            raise ValueError(
                f"pdd_sigmas must be a numeric sequence or None, got {type(pdd_sigmas).__name__}."
            )
        if len(pdd_sigmas) > 0:
            return interpolate_anchor_sigmas(num_steps, pdd_sigmas, shift=1.0)

    return build_linear_sigmas(num_steps, shift=1.0)


def _normalize_h3_image_cond_select_override(
    override: ConditionSelectConfig | Mapping[str, Any] | None,
) -> ConditionSelectConfig | None:
    if override is None:
        return None
    if isinstance(override, ConditionSelectConfig):
        return override
    if isinstance(override, Mapping):
        return ConditionSelectConfig.from_dict(override)
    raise TypeError(
        "MiniMax-H3-Image condition_select must be ConditionSelectConfig, Mapping, or None, "
        f"got {type(override).__name__}."
    )


def _resolve_h3_image_cond_select(
    transformer: Any,
    override: ConditionSelectConfig | Mapping[str, Any] | None = None,
) -> ConditionSelectConfig | None:
    norm = _normalize_h3_image_cond_select_override(override)
    if norm is not None:
        return norm
    eff_fn = getattr(transformer, "effective_condition_select", None)
    if callable(eff_fn):
        return eff_fn()
    return getattr(transformer, "condition_select", None)


def _is_pil_image(obj: Any) -> bool:
    return (
        callable(getattr(obj, "convert", None))
        and callable(getattr(obj, "tobytes", None))
        and isinstance(getattr(obj, "size", None), tuple)
        and len(obj.size) == 2
    )


def _require_even_dim_multiple(value: Any, multiple: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"MiniMax-H3-Image {name} must be a positive integer, got {value!r}.")
    if (value % multiple) != 0:
        raise ValueError(
            f"MiniMax-H3-Image {name}={value} must be a positive multiple of {multiple}."
        )
    return int(value)


def _resolve_module_device(mod: Any, fallback: torch.device) -> torch.device:
    dev = getattr(mod, "device", None)
    if isinstance(dev, torch.device):
        return dev if dev.type != "meta" else fallback
    if isinstance(dev, str):
        parsed = torch.device(dev)
        return parsed if parsed.type != "meta" else fallback
    params_fn = getattr(mod, "parameters", None)
    if callable(params_fn):
        first = next(iter(params_fn()), None)
        if first is not None and first.device.type != "meta":
            return first.device
    return fallback


def _extract_hidden_states_tensor(out: Any) -> torch.Tensor:
    if torch.is_tensor(out):
        return out
    lhs = getattr(out, "last_hidden_state", None)
    if torch.is_tensor(lhs):
        return lhs
    hs = getattr(out, "hidden_states", None)
    if isinstance(hs, Sequence) and len(hs) > 0 and torch.is_tensor(hs[-1]):
        return hs[-1]
    if isinstance(out, Sequence) and len(out) > 0 and torch.is_tensor(out[0]):
        return out[0]
    raise RuntimeError(
        f"MiniMax-H3-Image text_encoder returned unsupported output type {type(out).__name__}."
    )


def _tensor_01_to_pil_list(pixels_4d: torch.Tensor) -> list[Any]:
    from PIL import Image

    images: list[Any] = []
    cpu_u8 = (
        pixels_4d.detach()
        .to(dtype=torch.float32)
        .clamp(0.0, 1.0)
        .mul(255.0)
        .round()
        .to(torch.uint8)
        .permute(0, 2, 3, 1)
        .cpu()
        .contiguous()
    )
    h_px, w_px = int(cpu_u8.shape[1]), int(cpu_u8.shape[2])
    for idx in range(int(cpu_u8.shape[0])):
        frame = cpu_u8[idx].contiguous()
        raw = tensor_cpu_bytes_view(frame)
        images.append(Image.frombytes("RGB", (w_px, h_px), raw))
    return images


def _coerce_explicit_sigmas(sigmas: Sequence[float] | torch.Tensor, num_steps: int) -> list[float]:
    if torch.is_tensor(sigmas):
        vals = [float(x) for x in sigmas.detach().cpu().reshape(-1).tolist()]
    elif isinstance(sigmas, Sequence) and not isinstance(sigmas, str | bytes | bytearray):
        vals = []
        for idx, item in enumerate(sigmas):
            if isinstance(item, bool) or not isinstance(item, int | float):
                raise ValueError(f"MiniMax-H3-Image sigmas[{idx}] must be numeric, got {item!r}.")
            vals.append(float(item))
    else:
        raise ValueError(f"MiniMax-H3-Image sigmas must be a sequence or tensor, got {type(sigmas).__name__}.")

    if len(vals) == num_steps:
        if len(vals) == 0:
            raise ValueError("MiniMax-H3-Image sigmas must be non-empty.")
        vals = [*vals, 0.0]
    elif len(vals) != num_steps + 1:
        raise ValueError(
            f"MiniMax-H3-Image sigmas length {len(vals)} must equal num_inference_steps ({num_steps}) "
            f"or num_inference_steps + 1 ({num_steps + 1})."
        )
    return vals


class QuantFuncMiniMaxH3ImagePipeline:
    """MiniMax-H3-Image T2I and multi-reference image editing pipeline (``euler`` + PDD sigmas)."""

    def __init__(
        self,
        transformer: QuantFuncMiniMaxH3ImageTransformer2DModel,
        vae: Any = None,
        scheduler: Any | None = None,
        text_encoder: Any | None = None,
        tokenizer: Any | None = None,
        image_processor: Any | None = None,
        _owned_components: Sequence[Any] = (),
    ) -> None:
        self.transformer = transformer
        self.vae = vae
        self.scheduler = (
            scheduler
            if scheduler is not None
            else FlowMatchResMultistepScheduler(sampler_mode="euler", shift=1.0)
        )
        self.text_encoder = text_encoder
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self._owned_components: tuple[Any, ...] = tuple(c for c in _owned_components if c is not None)
        self._closed: bool = False
        self.components: dict[str, Any] = {
            "transformer": self.transformer,
            "vae": self.vae,
            "scheduler": self.scheduler,
            "text_encoder": self.text_encoder,
            "tokenizer": self.tokenizer,
            "image_processor": self.image_processor,
        }

    def close(self) -> None:
        """Idempotently close pipeline-owned native components without touching caller-supplied objects."""
        if self._closed:
            return
        self._closed = True
        first_err: BaseException | None = None
        try:
            detach_session_hooks(self)
        except BaseException as exc:  # noqa: BLE001
            first_err = exc
        try:
            close_pipeline_components(*self._owned_components)
        except BaseException as exc:  # noqa: BLE001
            if first_err is None:
                first_err = exc
        if first_err is not None:
            raise first_err

    def __enter__(self) -> QuantFuncMiniMaxH3ImagePipeline:
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()

    def _spatial_scale(self) -> int:
        preset = getattr(self.transformer, "_preset", None)
        sc = getattr(preset, "spatial_compression", None)
        if sc is not None and int(sc) > 0:
            return int(sc)
        return _DEFAULT_SPATIAL_SCALE

    def _execution_device(
        self,
        *,
        latents: torch.Tensor | None = None,
        prompt_embeds: torch.Tensor | None = None,
    ) -> torch.device:
        return resolve_pipeline_execution_device(
            self.transformer,
            latents=latents,
            prompt_embeds=prompt_embeds,
        )

    def _model_dtype(self) -> torch.dtype:
        dt = getattr(self.transformer, "dtype", None)
        if isinstance(dt, torch.dtype) and dt.is_floating_point:
            return dt
        return torch.bfloat16

    def _encode_single_prompt(
        self,
        text: str,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, Any]:
        if self.tokenizer is None or self.text_encoder is None:
            raise RuntimeError(
                "MiniMax-H3-Image requires precomputed `prompt_embeds` or loaded `tokenizer` and `text_encoder`."
            )
        try:
            tokenized = self.tokenizer(text, return_tensors="pt", padding=True, truncation=True)
        except TypeError:
            tokenized = self.tokenizer(text, return_tensors="pt")

        is_host_te = isinstance(self.text_encoder, _DiffusersFastClipAdapter) or bool(
            getattr(self.text_encoder, "_accepts_host_tokens", False)
        )
        tags: Any = None
        if isinstance(tokenized, dict) or hasattr(tokenized, "get"):
            tags = tokenized.get("text_token_tags", tokenized.get("token_tags"))
            if is_host_te:
                tok_kwargs = {
                    k: v
                    for k, v in tokenized.items()
                    if k not in ("text_token_tags", "token_tags")
                }
            else:
                te_dev = _resolve_module_device(self.text_encoder, device)
                tok_kwargs = {
                    k: (v.to(device=te_dev) if torch.is_tensor(v) else v)
                    for k, v in tokenized.items()
                    if k not in ("text_token_tags", "token_tags")
                }
            with torch.no_grad():
                try:
                    te_out = self.text_encoder(**tok_kwargs)
                except TypeError:
                    te_out = self.text_encoder(tok_kwargs["input_ids"])
        else:
            if is_host_te:
                arg = tokenized
            else:
                te_dev = _resolve_module_device(self.text_encoder, device)
                arg = tokenized.to(device=te_dev) if torch.is_tensor(tokenized) else tokenized
            with torch.no_grad():
                te_out = self.text_encoder(arg)

        if tags is None:
            tags = getattr(te_out, "text_token_tags", getattr(te_out, "token_tags", None))
        embeds = _extract_hidden_states_tensor(te_out).to(device=device, dtype=dtype)
        return embeds, tags

    def encode_prompt(
        self,
        prompt: str | Sequence[str] | None,
        *,
        negative_prompt: str | Sequence[str] | None = None,
        prompt_embeds: torch.Tensor | None = None,
        negative_prompt_embeds: torch.Tensor | None = None,
        text_token_tags: Any = None,
        do_cfg: bool = False,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, Any]:
        """Resolve normalized ``(prompt_embeds, negative_prompt_embeds, text_token_tags)``."""
        eff_dev = device or self._execution_device(prompt_embeds=prompt_embeds)
        eff_dt = dtype or self._model_dtype()
        expected_dim = self.transformer._text_dim()

        def _check_embeds(emb: torch.Tensor, label: str) -> torch.Tensor:
            if not torch.is_tensor(emb) or emb.ndim != 3:
                raise ValueError(f"MiniMax-H3-Image {label} must be a 3D [1, S, {expected_dim}] tensor.")
            if int(emb.shape[0]) != 1 or int(emb.shape[1]) <= 0 or int(emb.shape[2]) != expected_dim:
                raise ValueError(
                    f"MiniMax-H3-Image {label} shape {tuple(emb.shape)} must be [1, S>=1, {expected_dim}]."
                )
            return emb.to(device=eff_dev, dtype=eff_dt)

        def _unwrap_single_str(raw: str | Sequence[str], label: str) -> str:
            if isinstance(raw, str):
                return raw
            if isinstance(raw, Sequence) and not isinstance(raw, bytes | bytearray):
                if len(raw) != 1 or not isinstance(raw[0], str):
                    raise ValueError(
                        f"MiniMax-H3-Image only supports batch size 1 for {label}, got len={len(raw)}."
                    )
                return raw[0]
            raise ValueError(f"MiniMax-H3-Image {label} must be a string or single-element sequence.")

        eff_tags = text_token_tags
        if prompt_embeds is not None:
            cond_emb = _check_embeds(prompt_embeds, "prompt_embeds")
        elif prompt is not None:
            text = _unwrap_single_str(prompt, "prompt")
            cond_emb, enc_tags = self._encode_single_prompt(text, device=eff_dev, dtype=eff_dt)
            cond_emb = _check_embeds(cond_emb, "prompt_embeds")
            if eff_tags is None:
                eff_tags = enc_tags
        else:
            raise ValueError("MiniMax-H3-Image requires `prompt` or `prompt_embeds`.")

        uncond_emb: torch.Tensor | None = None
        if do_cfg:
            if negative_prompt_embeds is not None:
                uncond_emb = _check_embeds(negative_prompt_embeds, "negative_prompt_embeds")
            else:
                neg_text = "" if negative_prompt is None else _unwrap_single_str(negative_prompt, "negative_prompt")
                uncond_emb, _ = self._encode_single_prompt(neg_text, device=eff_dev, dtype=eff_dt)
                uncond_emb = _check_embeds(uncond_emb, "negative_prompt_embeds")

        return cond_emb, uncond_emb, eff_tags

    def _prepare_ref_conditions(
        self,
        image: Any,
        *,
        target_width: int,
        target_height: int,
        device: torch.device,
        dtype: torch.dtype,
        condition_select: ConditionSelectConfig | Mapping[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        self._last_ref_keep_plan: ConditionKeepPlan | None = None
        if image is None:
            return []

        if torch.is_tensor(image) or isinstance(image, str | os.PathLike) or _is_pil_image(image):
            items = [image]
        elif isinstance(image, Sequence) and not isinstance(image, bytes | bytearray):
            items = list(image)
        else:
            raise TypeError(
                f"MiniMax-H3-Image `image` must be a PIL.Image, path, tensor, or sequence thereof; "
                f"got {type(image).__name__}"
            )

        spatial_scale = self._spatial_scale()
        _, ph, pw = self.transformer._patch_sizes()
        ref_mult_w = spatial_scale * pw
        ref_mult_h = spatial_scale * ph
        in_ch = self.transformer._video_in_channels()

        cp_cfg: ConditionSelectConfig | None = _resolve_h3_image_cond_select(
            self.transformer, override=condition_select
        )
        select_active = cp_cfg is not None and bool(cp_cfg.enabled)

        refs: list[dict[str, Any]] = []
        prepared_jobs: list[tuple[int, Any, int, int, Any | None]] = []
        mask_tasks: list[dict[str, Any]] = []

        for idx, item in enumerate(items):
            if torch.is_tensor(item):
                if item.ndim not in (4, 5):
                    raise ValueError(
                        f"MiniMax-H3-Image image[{idx}] tensor must be 4D or 5D, got {item.ndim}D."
                    )
                if int(item.shape[1]) == in_ch:
                    lat_5d = item.unsqueeze(2) if item.ndim == 4 else item
                    if int(lat_5d.shape[0]) != 1 or int(lat_5d.shape[2]) != 1:
                        raise ValueError(
                            f"MiniMax-H3-Image image[{idx}] latent must be [1, {in_ch}, 1, H, W], "
                            f"got {tuple(lat_5d.shape)}."
                        )
                    prepared_jobs.append((idx, None, 0, 0, lat_5d.to(device=device, dtype=dtype)))
                    continue
                if int(item.shape[1]) == 3:
                    raw_h, raw_w = int(item.shape[-2]), int(item.shape[-1])
                    ref_w = align_size(raw_w, ref_mult_w)
                    ref_h = align_size(raw_h, ref_mult_h)
                    prepared_jobs.append((idx, item, ref_w, ref_h, None))
                    if select_active:
                        mask_tasks.append(
                            {
                                "cond_index": idx,
                                "orig_grid": (1, ref_h // ref_mult_h, ref_w // ref_mult_w),
                                "pixels": item,
                                "is_video": False,
                            }
                        )
                    continue
                raise ValueError(
                    f"MiniMax-H3-Image image[{idx}] tensor channels={int(item.shape[1])} "
                    f"must match RGB (3) or latent ({in_ch})."
                )

            if _is_pil_image(item):
                raw_w, raw_h = int(item.size[0]), int(item.size[1])
                ref_w = align_size(raw_w, ref_mult_w)
                ref_h = align_size(raw_h, ref_mult_h)
                px_for_mask: Any = None
                if select_active:
                    from quantfunc.pipelines.media import pil_to_tensor

                    px_for_mask = pil_to_tensor(item, size=(ref_w, ref_h), dtype=torch.float32, normalize="0_1")
            elif isinstance(item, str | os.PathLike):
                from PIL import Image

                with Image.open(os.path.expanduser(os.fspath(item))) as opened:
                    raw_w, raw_h = int(opened.size[0]), int(opened.size[1])
                ref_w = align_size(raw_w, ref_mult_w)
                ref_h = align_size(raw_h, ref_mult_h)
                px_for_mask = None
                if select_active:
                    from quantfunc.pipelines.media import pil_to_tensor

                    px_for_mask = pil_to_tensor(item, size=(ref_w, ref_h), dtype=torch.float32, normalize="0_1")
            else:
                raise TypeError(
                    f"MiniMax-H3-Image image[{idx}] unsupported type {type(item).__name__}."
                )

            prepared_jobs.append((idx, item, ref_w, ref_h, None))
            if select_active and px_for_mask is not None:
                mask_tasks.append(
                    {
                        "cond_index": idx,
                        "orig_grid": (1, ref_h // ref_mult_h, ref_w // ref_mult_w),
                        "pixels": px_for_mask,
                        "is_video": False,
                    }
                )

        def _encode_jobs() -> list[dict[str, Any]]:
            out: list[dict[str, Any]] = []
            for _idx, src_item, rw, rh, pre_lat in prepared_jobs:
                if pre_lat is not None:
                    out.append({"kind": "image", "latent": pre_lat})
                else:
                    ref_lat = encode_h3_image_latent(
                        self.vae,
                        src_item,
                        rw,
                        rh,
                        device=device,
                        dtype=dtype,
                    )
                    out.append({"kind": "image", "latent": ref_lat})
            return out

        if select_active and cp_cfg is not None and mask_tasks:
            provider = resolve_mask_provider(cp_cfg)
            workers = min(len(mask_tasks), max(1, min(2, int(cp_cfg.max_workers))))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = submit_condition_masks(pool, mask_tasks, config=cp_cfg, provider=provider)
                refs = _encode_jobs()
                entries = tuple(f.result() for f in futures)
            plan = ConditionKeepPlan(
                provider=provider.name,
                entries=entries,
                schedule=cp_cfg.resolved_schedule,
            )
            self._last_ref_keep_plan = plan
            for ent in entries:
                if 0 <= ent.cond_index < len(refs):
                    refs[ent.cond_index]["keep_mask_b64"] = ent.keep_mask_b64
        else:
            refs = _encode_jobs()
        return refs

    def _decode_latents_to_01(self, latents: torch.Tensor) -> torch.Tensor:
        if self.vae is None:
            raise RuntimeError(
                "MiniMax-H3-Image requires a loaded VAE (`vae=` or `vae_path=`) when output_type != 'latent'."
            )
        is_native_vae = getattr(self.vae, "_native_handle", None) is not None
        if is_native_vae:
            z_in = latents
        else:
            vae_dev, vae_dtype = infer_module_device_dtype(self.vae)
            to_kw: dict[str, Any] = {}
            if vae_dev is not None and vae_dev != latents.device:
                to_kw["device"] = vae_dev
            if vae_dtype is not None and vae_dtype != latents.dtype:
                to_kw["dtype"] = vae_dtype
            z_in = latents.to(**to_kw) if to_kw else latents
        with torch.no_grad():
            if callable(getattr(self.vae, "decode_normalized_latents_to_pixels", None)):
                pixels = self.vae.decode_normalized_latents_to_pixels(z_in, clamp=True)
            else:
                z = z_in
                vae_cfg = getattr(self.vae, "config", None)
                raw_mean = getattr(self.vae, "latents_mean", None)
                if raw_mean is None and vae_cfg is not None:
                    raw_mean = getattr(vae_cfg, "latents_mean", None)
                raw_std = getattr(self.vae, "latents_std", None)
                if raw_std is None and vae_cfg is not None:
                    raw_std = getattr(vae_cfg, "latents_std", None)
                if raw_mean is not None and raw_std is not None:
                    ch = int(z.shape[1])
                    view = (1, ch) + (1,) * (z.ndim - 2)
                    m_t = torch.as_tensor(raw_mean, dtype=z.dtype, device=z.device).view(view)
                    s_t = torch.as_tensor(raw_std, dtype=z.dtype, device=z.device).view(view)
                    z = z * s_t + m_t
                else:
                    sc = getattr(vae_cfg, "scaling_factor", getattr(self.vae, "scaling_factor", None))
                    sf = getattr(vae_cfg, "shift_factor", getattr(self.vae, "shift_factor", None))
                    if sc is not None:
                        z = z / float(sc)
                    if sf is not None:
                        z = z + float(sf)
                decoded = self.vae.decode(z, return_dict=False)
                raw_px = decoded[0] if isinstance(decoded, tuple) else getattr(decoded, "sample", decoded)
                norm_mode = getattr(
                    self.vae,
                    "pixel_norm_type",
                    getattr(vae_cfg, "pixel_norm_type", None) if vae_cfg is not None else None,
                )
                if isinstance(norm_mode, str) and norm_mode.strip().lower() == "imagenet":
                    mean = torch.tensor(_DEFAULT_IMAGENET_MEAN, dtype=torch.float32, device=raw_px.device).view(
                        (1, 3) + (1,) * (raw_px.ndim - 2)
                    )
                    std = torch.tensor(_DEFAULT_IMAGENET_STD, dtype=torch.float32, device=raw_px.device).view(
                        (1, 3) + (1,) * (raw_px.ndim - 2)
                    )
                    pixels = (raw_px.float() * std + mean).clamp(0.0, 1.0)
                else:
                    pixels = (raw_px.float() * 0.5 + 0.5).clamp(0.0, 1.0)

        if pixels.ndim == 5:
            if int(pixels.shape[2]) != 1:
                raise RuntimeError(
                    f"MiniMax-H3-Image expected single-frame decoded output T=1, got shape {tuple(pixels.shape)}."
                )
            pixels = pixels[:, :, 0, :, :]
        elif pixels.ndim != 4:
            raise RuntimeError(
                f"MiniMax-H3-Image VAE decode returned invalid shape {tuple(pixels.shape)}."
            )
        return pixels.float().contiguous()

    def __call__(
        self,
        prompt: str | Sequence[str] | None = None,
        *,
        image: Any = None,
        width: int = 1024,
        height: int = 1024,
        num_inference_steps: int | None = None,
        sigmas: Sequence[float] | torch.Tensor | None = None,
        guidance_scale: float = 1.0,
        negative_prompt: str | Sequence[str] | None = None,
        prompt_embeds: torch.Tensor | None = None,
        negative_prompt_embeds: torch.Tensor | None = None,
        text_token_tags: Any = None,
        condition_select: ConditionSelectConfig | Mapping[str, Any] | None = None,
        generator: torch.Generator | None = None,
        latents: torch.Tensor | None = None,
        output_type: Literal["pil", "pt", "latent", "np"] = "pil",
        return_dict: bool = True,
        face_refine: FaceRefineConfig | RegionRefineConfig | None = None,
        region_track: RegionTrackBundle | Mapping[str, Any] | None = None,
        ref_images: Any = None,
    ) -> Any:
        """Run MiniMax-H3-Image denoising and optional single-frame VAE decode."""
        norm_per_call_cs = _normalize_h3_image_cond_select_override(condition_select)
        cp_cfg = _resolve_h3_image_cond_select(self.transformer, override=norm_per_call_cs)
        if not isinstance(output_type, str) or output_type not in _VALID_OUTPUT_TYPES:
            raise ValueError(
                f"MiniMax-H3-Image output_type must be one of {_VALID_OUTPUT_TYPES}, got {output_type!r}."
            )
        _, active_refine_cfg = validate_face_refine_args(
            face_refine,
            region_track,
            output_type=output_type,
            label="QuantFuncMiniMaxH3ImagePipeline",
        )
        if isinstance(guidance_scale, bool) or not isinstance(guidance_scale, int | float):
            raise ValueError(f"guidance_scale must be a finite number >= 1.0, got {guidance_scale!r}.")
        eff_cfg = float(guidance_scale)
        if not math.isfinite(eff_cfg) or eff_cfg < 1.0:
            raise ValueError(f"guidance_scale must be finite and >= 1.0, got {guidance_scale!r}.")
        do_cfg = eff_cfg > 1.0

        spatial_scale = self._spatial_scale()
        w_px = _require_even_dim_multiple(width, spatial_scale, "width")
        h_px = _require_even_dim_multiple(height, spatial_scale, "height")

        eff_steps = int(self.transformer.pdd_steps) if num_inference_steps is None else num_inference_steps
        if isinstance(eff_steps, bool) or not isinstance(eff_steps, int) or eff_steps <= 0:
            raise ValueError(f"num_inference_steps must be a positive integer, got {eff_steps!r}.")

        if sigmas is not None:
            full_sigmas = _coerce_explicit_sigmas(sigmas, eff_steps)
        else:
            anchors = self.transformer.pdd_sigmas if self.transformer.pdd_sigmas else None
            full_sigmas = build_h3_image_sigmas(eff_steps, pdd_sigmas=anchors)

        exec_dev = self._execution_device(latents=latents, prompt_embeds=prompt_embeds)
        model_dt = self._model_dtype()
        in_ch = self.transformer._video_in_channels()
        lat_h = h_px // spatial_scale
        lat_w = w_px // spatial_scale

        cond_embeds, uncond_embeds, eff_tags = self.encode_prompt(
            prompt,
            negative_prompt=negative_prompt,
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            text_token_tags=text_token_tags,
            do_cfg=do_cfg,
            device=exec_dev,
            dtype=model_dt,
        )
        ref_conds = self._prepare_ref_conditions(
            image,
            target_width=w_px,
            target_height=h_px,
            device=exec_dev,
            dtype=model_dt,
            condition_select=norm_per_call_cs,
        )

        if latents is None:
            latents_5d = _sample_randn(
                (1, in_ch, 1, lat_h, lat_w),
                device=exec_dev,
                dtype=model_dt,
                generator=generator,
            )
        else:
            if not torch.is_tensor(latents) or latents.ndim not in (4, 5):
                raise ValueError(f"MiniMax-H3-Image latents must be 4D or 5D, got {type(latents).__name__}.")
            latents_5d = latents.unsqueeze(2) if latents.ndim == 4 else latents
            if tuple(int(d) for d in latents_5d.shape) != (1, in_ch, 1, lat_h, lat_w):
                raise ValueError(
                    f"MiniMax-H3-Image latents shape {tuple(latents_5d.shape)} != expected {(1, in_ch, 1, lat_h, lat_w)}."
                )
            latents_5d = latents_5d.to(device=exec_dev, dtype=model_dt)

        self.scheduler.set_timesteps(
            num_inference_steps=eff_steps,
            sigmas=full_sigmas,
            device=exec_dev,
        )
        timesteps = self.scheduler.timesteps

        try:
            self.transformer.set_sample_sigmas(full_sigmas)
            cs_override: ConditionSelectConfig | None = norm_per_call_cs
            if ref_conds or eff_tags is not None:
                tkp: dict[str, Any] | None = None
                if cp_cfg is not None and cp_cfg.enabled and cp_cfg.select_vlm_vision:
                    if do_cfg and uncond_embeds is not None:
                        logger.warning(
                            "MiniMax-H3-Image pipeline: skipping session-level text_keep_plan when "
                            "do_cfg=True so uncond_embeds is never mismatched or compacted; visual "
                            "reference selection remains active."
                        )
                        cs_override = dataclasses.replace(cp_cfg, select_vlm_vision=False)
                    else:
                        tkp = build_h3_vlm_text_keep_plan(
                            eff_tags, getattr(self, "_last_ref_keep_plan", None)
                        )
                self.transformer.set_image_conditions(
                    refs=ref_conds,
                    text_token_tags=eff_tags,
                    text_keep_plan=tkp,
                    condition_select=cs_override,
                )

            xfm_step_kw: dict[str, Any] = {
                "sample_sigmas": full_sigmas,
                "return_dict": True,
            }
            if cs_override is not None or _callable_accepts_kwarg(self.transformer, "condition_select"):
                xfm_step_kw["condition_select"] = cs_override

            for t in timesteps:
                v_cond = self.transformer(
                    latents_5d,
                    encoder_hidden_states=cond_embeds,
                    timestep=t,
                    **xfm_step_kw,
                ).sample
                if do_cfg and uncond_embeds is not None:
                    v_uncond = self.transformer(
                        latents_5d,
                        encoder_hidden_states=uncond_embeds,
                        timestep=t,
                        **xfm_step_kw,
                    ).sample
                    noise_pred = v_uncond + eff_cfg * (v_cond - v_uncond)
                else:
                    noise_pred = v_cond
                latents_5d = self.scheduler.step(noise_pred, t, latents_5d, return_dict=True).prev_sample

            end_sess = getattr(self.transformer, "end_session_if_open", None)
            if callable(end_sess):
                end_sess()

            if output_type == "latent":
                images: Any = latents_5d
            else:
                pixels = self._decode_latents_to_01(latents_5d)
                if output_type == "pt":
                    images = pixels
                elif output_type == "np":
                    import numpy as np

                    images = pixels.permute(0, 2, 3, 1).cpu().numpy().astype(np.float32)
                else:
                    images = _tensor_01_to_pil_list(pixels)

                if active_refine_cfg is not None:
                    images = apply_optional_face_refine(
                        images,
                        face_refine=face_refine,
                        region_track=region_track,
                        ref_images=ref_images,
                        backend_factory=lambda: self._build_refine_backend(
                            prompt_embeds=cond_embeds,
                            negative_prompt_embeds=uncond_embeds,
                            ref_conds=ref_conds,
                            text_token_tags=eff_tags,
                        ),
                        lib=getattr(self, "_enhance_lib", None),
                        is_video=False,
                        label="QuantFuncMiniMaxH3ImagePipeline",
                    )
        finally:
            self._last_ref_keep_plan = None
            self.transformer.reset_request_state()

        if not return_dict:
            return (images,)
        return SimpleNamespace(images=images)

    def _build_refine_backend(
        self,
        *,
        prompt_embeds: torch.Tensor | None = None,
        negative_prompt_embeds: torch.Tensor | None = None,
        ref_conds: Sequence[Mapping[str, Any]] | None = None,
        text_token_tags: Any = None,
        **extra: Any,
    ) -> SdkRefineBackend:
        return build_minimax_h3_image_refine_backend(
            self,
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            ref_conds=ref_conds,
            text_token_tags=text_token_tags,
            **extra,
        )

    def apply_face_refine(
        self,
        output: Any,
        *,
        face_refine: FaceRefineConfig | RegionRefineConfig | None = None,
        region_track: RegionTrackBundle | Mapping[str, Any] | None = None,
        ref_images: Any = None,
        lib: Any = None,
        **backend_kwargs: Any,
    ) -> Any:
        return invoke_pipeline_face_refine(
            self,
            output,
            face_refine=face_refine,
            region_track=region_track,
            ref_images=ref_images,
            lib=lib,
            is_video=False,
            label="QuantFuncMiniMaxH3ImagePipeline",
            **backend_kwargs,
        )

    generate = __call__


def build_minimax_h3_image_refine_backend(
    pipe: Any,
    *,
    prompt: Any = None,
    negative_prompt: Any = None,
    prompt_embeds: torch.Tensor | None = None,
    negative_prompt_embeds: torch.Tensor | None = None,
    ref_conds: Sequence[Mapping[str, Any]] | None = None,
    text_token_tags: Any = None,
    **extra: Any,
) -> SdkRefineBackend:
    """Build a strict ``B=1`` 5D MiniMax-H3-Image ``SdkRefineBackend`` with PDD ``sample_sigmas`` & CFG ref mirroring."""
    xfm = getattr(pipe, "transformer", None)
    vae = getattr(pipe, "vae", None)
    if xfm is None or vae is None:
        raise ValueError("MiniMax-H3-Image refine backend requires pipe.transformer and pipe.vae.")

    resolved_ctx = resolve_refine_prompt_context(
        pipe,
        prompt=prompt,
        negative_prompt=negative_prompt,
        prompt_embeds=prompt_embeds,
        negative_prompt_embeds=negative_prompt_embeds,
        text_token_tags=text_token_tags,
        do_cfg=bool(extra.get("do_cfg", False)),
        skip_encode=bool(extra.get("_skip_prompt_encode", False)),
    )
    eff_prompt_embeds = resolved_ctx["prompt_embeds"]
    eff_neg_embeds = resolved_ctx["negative_prompt_embeds"]
    eff_tags = resolved_ctx["text_token_tags"]

    scale_fn = getattr(pipe, "_spatial_scale", None)
    scale = max(int(scale_fn()) if callable(scale_fn) else _DEFAULT_SPATIAL_SCALE, 16)
    dev = resolve_pipeline_execution_device(xfm, prompt_embeds=eff_prompt_embeds)
    act_dtype = xfm.dtype if getattr(xfm, "dtype", None) in (torch.float16, torch.bfloat16, torch.float32) else torch.bfloat16
    pos_ctx = eff_prompt_embeds[:1].to(device=dev, dtype=act_dtype) if torch.is_tensor(eff_prompt_embeds) else None
    neg_ctx = eff_neg_embeds[:1].to(device=dev, dtype=act_dtype) if torch.is_tensor(eff_neg_embeds) else None
    image_refs = [
        dict(r) for r in (ref_conds or ()) if isinstance(r, Mapping) and str(r.get("kind", "")).lower() == "image"
    ]
    accepts_sigmas = _callable_accepts_kwarg(xfm, "sample_sigmas")
    accepts_data_dir = _callable_accepts_kwarg(xfm, "data_direction")

    def _encode(frame_01_bchw: torch.Tensor) -> torch.Tensor:
        h_px, w_px = int(frame_01_bchw.shape[-2]), int(frame_01_bchw.shape[-1])
        lat = encode_h3_image_latent(
            vae, frame_01_bchw.clamp(0.0, 1.0), w_px, h_px, device=dev, dtype=act_dtype
        )
        return lat.unsqueeze(2) if lat.ndim == 4 else lat

    def _predict(
        x_cur: torch.Tensor,
        _orig: torch.Tensor,
        sigma: float,
        _idx: int,
        _total: int,
        cfg: float,
        *,
        sample_sigmas: Sequence[float] | None = None,
        anchor_latent: torch.Tensor | None = None,
    ) -> torch.Tensor:
        t_val = torch.tensor([sigma], device=dev, dtype=torch.float32)
        step_kw: dict[str, Any] = {"timestep": t_val, "return_dict": True}
        if sample_sigmas is not None and accepts_sigmas:
            step_kw["sample_sigmas"] = list(sample_sigmas)
        if accepts_data_dir:
            step_kw["data_direction"] = False
        if anchor_latent is not None:
            a_5d = anchor_latent.unsqueeze(2) if anchor_latent.ndim == 4 else anchor_latent[:, :, :1]
            eff_refs: list[dict[str, Any]] = [{"kind": "image", "latent": a_5d.to(device=dev, dtype=act_dtype)}]
            eff_tags_for_step: Any = None
        else:
            eff_refs = list(image_refs)
            eff_tags_for_step = eff_tags if eff_refs else None
        set_img_cond = getattr(xfm, "set_image_conditions", None)
        # Unconditionally update/clear image conditions per track so stale refs & text_vision_row_ranges never leak.
        if callable(set_img_cond):
            set_img_cond(refs=eff_refs, text_token_tags=eff_tags_for_step)
        if cfg > 1.0 and neg_ctx is not None:
            pos_v = xfm(x_cur, encoder_hidden_states=pos_ctx, **step_kw).sample
            if callable(set_img_cond):
                set_img_cond(refs=eff_refs, text_token_tags=None)
            neg_v = xfm(x_cur, encoder_hidden_states=neg_ctx, **step_kw).sample
            return neg_v + cfg * (pos_v - neg_v)
        return xfm(x_cur, encoder_hidden_states=pos_ctx, **step_kw).sample

    def _decode(lat: torch.Tensor) -> torch.Tensor:
        decode_fn = getattr(pipe, "_decode_latents_to_01", None)
        if callable(decode_fn):
            return decode_fn(lat)
        px = _decode_h3_latent_to_01(vae, lat)
        return px[:, :, 0] if (px.ndim == 5 and int(px.shape[2]) == 1) else px

    return make_2d_serial_refine_backend(
        spatial_multiple=scale,
        encode_frame=_encode,
        predict_velocity=_predict,
        decode_frame=_decode,
        transformers=(xfm,),
        spatial_compression=scale,
    )


_build_refine_backend = build_minimax_h3_image_refine_backend


def load_minimax_h3_image_pipeline(
    model_id_or_path: str | os.PathLike[str],
    *,
    transformer_path: str | os.PathLike[str] | None = None,
    vae_path: str | os.PathLike[str] | None = None,
    vae_dtype: torch.dtype | str | None = None,
    vae_attention_mode: str = "auto",
    vae_sparse_attention: str | bool = "auto",
    vae_pinned_memory: bool = False,
    vae_offload_mode: str = "auto",
    vae_vram_budget_mb: int = 0,
    vae_lazy: bool = True,
    text_encoder_path: str | os.PathLike[str] | None = None,
    text_encoder_attention_backend: str = "int8",
    text_encoder_sparse_attn: str = "off",
    text_encoder_offload_mode: str = "auto",
    text_encoder_vram_budget_mb: int = 0,
    text_encoder_unload_after_encode: bool | None = None,
    text_encoder_nvfp4_exec_mode: str = "auto",
    torch_dtype: torch.dtype | None = None,
    attention_backend: str = "auto",
    offload_mode: str | None = None,
    attach_hooks: bool = True,
    scheduler: str | None = "euler",
    refs_speedup: bool = False,
    condition_select: ConditionSelectConfig | Mapping[str, Any] | None = None,
    refine_steps: int | None = None,
    refine_step_pct: float | None = None,
    refine_step_anchor: str | None = None,
    parallel: ParallelConfig | Mapping[str, Any] | None = None,
    devices: int | Sequence[int] | str | None = None,
    license_path: str | os.PathLike[str] | None = None,
    weight_bit_mode: str = "auto",
    prefix_2x: str | None = None,
    cuda_graph_mode: str | None = None,
    pipeline_cls: Any | None = None,
    gpu_devices: int | Sequence[int] | str | None = None,
    vram_budget_mb: int = 0,
    step_cache_diff_beta: float = 0.0,
    step_cache: float = 0.0,
    block_cache: float = 0.0,
    sol_config: SolConfig | str | None = None,
    quality_enhance: bool = False,
    **kwargs: Any,
) -> QuantFuncMiniMaxH3ImagePipeline | Any:
    """Load a MiniMax-H3-Image pipeline with a QuantFunc transformer and optional QuantFunc VAE."""
    if not isinstance(refs_speedup, bool):
        raise ValueError(f"refs_speedup must be bool, got {refs_speedup!r}")
    validate_loader_accel_options(
        step_cache=step_cache,
        block_cache=block_cache,
        sol_config=sol_config,
        quality_enhance=quality_enhance,
        attention_backend=attention_backend,
        step_cache_diff_beta=step_cache_diff_beta,
        vram_budget_mb=vram_budget_mb,
        extra_kwargs=kwargs,
        loader_name="load_minimax_h3_image_pipeline()",
    )
    validate_loader_refine_options(
        refine_steps=refine_steps,
        refine_step_pct=refine_step_pct,
        refine_step_anchor=refine_step_anchor,
        extra_kwargs=kwargs,
        loader_name="load_minimax_h3_image_pipeline()",
    )
    eff_scheduler = "keep" if scheduler is None else scheduler
    if not isinstance(eff_scheduler, str) or eff_scheduler not in _VALID_H3_IMAGE_SCHEDULERS:
        raise ValueError(
            f"Unsupported MiniMax-H3-Image scheduler {scheduler!r}; "
            f"expected one of {_VALID_H3_IMAGE_SCHEDULERS}"
        )
    _validate_h3_vae_args(kwargs.get("vae"), vae_path)
    from quantfunc.models.minimax_h3_vae import _validate_attention_and_sparse

    vae_attention_mode, vae_sparse_attention = _validate_attention_and_sparse(
        vae_attention_mode, vae_sparse_attention
    )
    _validate_h3_text_encoder_args(
        kwargs.get("text_encoder"),
        text_encoder_path,
        text_encoder_attention_backend=text_encoder_attention_backend,
        text_encoder_sparse_attn=text_encoder_sparse_attn,
        text_encoder_offload_mode=text_encoder_offload_mode,
        text_encoder_vram_budget_mb=text_encoder_vram_budget_mb,
        text_encoder_unload_after_encode=text_encoder_unload_after_encode,
        text_encoder_nvfp4_exec_mode=text_encoder_nvfp4_exec_mode,
        loader_name="load_minimax_h3_image_pipeline()",
    )
    eff_parallel, eff_devices = resolve_pipeline_parallel_args(parallel, devices, gpu_devices)
    if text_encoder_path is not None:
        raw_model_id = os.fspath(model_id_or_path)
        if not isinstance(raw_model_id, str) or "\x00" in raw_model_id:
            raise ValueError("model_id_or_path must be a string without NUL bytes")
        _resolve_h3_text_encoder_device_id(
            device_id=kwargs.get("device_id"),
            devices=eff_devices,
            parallel=eff_parallel,
            gpu_devices=None,
            transformer=kwargs.get("transformer"),
        )

    pipe_kwargs: dict[str, Any] = dict(kwargs)
    transformer = pipe_kwargs.pop("transformer", None)
    vae = pipe_kwargs.pop("vae", None)
    text_encoder = pipe_kwargs.pop("text_encoder", None)
    tokenizer = pipe_kwargs.pop("tokenizer", None)
    image_processor = pipe_kwargs.pop("image_processor", None)

    xfm_extra: dict[str, Any] = {}
    _shared_diffusers_keys = {"cache_dir", "local_files_only", "subfolder"}
    for key in (_TRANSFORMER_LOAD_KWARGS | {"data_direction"}):
        if key in pipe_kwargs:
            if pipeline_cls is not None and key in _shared_diffusers_keys:
                xfm_extra[key] = pipe_kwargs[key]
            else:
                xfm_extra[key] = pipe_kwargs.pop(key)

    created_text_encoder: Any = None
    created_transformer: Any = None
    created_vae: Any = None
    try:
        if transformer is None:
            xfm_extra.update(
                build_loader_xfm_accel_kwargs(
                    vram_budget_mb=vram_budget_mb,
                    step_cache_diff_beta=step_cache_diff_beta,
                    step_cache=step_cache,
                    block_cache=block_cache,
                    sol_config=sol_config,
                    quality_enhance=quality_enhance,
                )
            )
            transformer = QuantFuncMiniMaxH3ImageTransformer2DModel.from_pretrained(
                transformer_path or model_id_or_path,
                torch_dtype=torch_dtype,
                attention_backend=attention_backend,
                refs_speedup=refs_speedup,
                condition_select=condition_select,
                refine_steps=refine_steps,
                refine_step_pct=refine_step_pct,
                refine_step_anchor=refine_step_anchor,
                parallel=eff_parallel,
                devices=eff_devices,
                license_path=license_path,
                weight_bit_mode=weight_bit_mode,
                prefix_2x=prefix_2x,
                cuda_graph_mode=cuda_graph_mode,
                **xfm_extra,
            )
            created_transformer = transformer
        else:
            apply_loader_accel_options(
                transformer,
                step_cache=step_cache,
                block_cache=block_cache,
                sol_config=sol_config,
                quality_enhance=quality_enhance,
                attention_backend=attention_backend,
                step_cache_diff_beta=step_cache_diff_beta,
                vram_budget_mb=vram_budget_mb,
            )
            apply_loader_cond_select_options(
                transformer,
                refs_speedup=refs_speedup,
                condition_select=condition_select,
            )
            apply_loader_refine_options(
                transformer,
                refine_steps=refine_steps,
                refine_step_pct=refine_step_pct,
                refine_step_anchor=refine_step_anchor,
            )

        if vae_path is not None:
            from quantfunc.models.minimax_h3_vae import QuantFuncMiniMaxH3VideoVAE

            eff_vae_dtype = vae_dtype if vae_dtype is not None else torch_dtype
            exec_dev = resolve_pipeline_execution_device(transformer)
            vae_dev = exec_dev
            vae = QuantFuncMiniMaxH3VideoVAE.from_pretrained(
                vae_path,
                torch_dtype=eff_vae_dtype,
                device=vae_dev,
                attention_mode=vae_attention_mode,
                sparse_attention=vae_sparse_attention,
                pinned_memory=vae_pinned_memory,
                offload_mode=vae_offload_mode,
                vram_budget_mb=vae_vram_budget_mb,
                lazy=vae_lazy,
                parallel=eff_parallel,
                devices=eff_devices,
                license_path=license_path,
            )
            created_vae = vae

        if text_encoder_path is not None:
            te_device_id = _resolve_h3_text_encoder_device_id(
                device_id=xfm_extra.get("device_id"),
                devices=eff_devices,
                parallel=eff_parallel,
                gpu_devices=None,
                transformer=transformer,
            )
            created_text_encoder = _load_h3_fast_clip_adapter(
                text_encoder_path,
                device_id=te_device_id,
                attention_backend=text_encoder_attention_backend,
                sparse_attn=text_encoder_sparse_attn,
                offload_mode=text_encoder_offload_mode,
                vram_budget_mb=text_encoder_vram_budget_mb,
                unload_after_encode=text_encoder_unload_after_encode,
                nvfp4_exec_mode=text_encoder_nvfp4_exec_mode,
                hf_config_source=model_id_or_path,
            )
            text_encoder = created_text_encoder
            if pipeline_cls is None and tokenizer is None:
                tokenizer = _resolve_h3_image_tokenizer(model_id_or_path, text_encoder_path)

        owned_components = (created_text_encoder, created_vae, created_transformer)
        if pipeline_cls is not None:
            if vae is not None:
                pipe_kwargs["vae"] = vae
            if torch_dtype is not None:
                pipe_kwargs["torch_dtype"] = torch_dtype
            if text_encoder is not None:
                pipe_kwargs["text_encoder"] = text_encoder
            if tokenizer is not None:
                pipe_kwargs["tokenizer"] = tokenizer
            if image_processor is not None:
                pipe_kwargs["image_processor"] = image_processor
            pipe = pipeline_cls.from_pretrained(model_id_or_path, transformer=transformer, **pipe_kwargs)
        else:
            if pipe_kwargs:
                raise ValueError(
                    f"MiniMax-H3-Image load_minimax_h3_image_pipeline unsupported kwargs: {sorted(pipe_kwargs)}"
                )
            pipe = QuantFuncMiniMaxH3ImagePipeline(
                transformer=transformer,
                vae=vae,
                scheduler=FlowMatchResMultistepScheduler(
                    sampler_mode=("res_multistep" if eff_scheduler == "res_multistep" else "euler"),
                    shift=1.0,
                ),
                text_encoder=text_encoder,
                tokenizer=tokenizer,
                image_processor=image_processor,
                _owned_components=owned_components,
            )

        pipe = finalize_pipeline_load(
            pipe,
            attach_hooks=attach_hooks,
            offload=offload_mode,
            scheduler=eff_scheduler,
        )
        if pipeline_cls is not None:
            pipe = attach_pipeline_face_refine(
                pipe,
                build_minimax_h3_image_refine_backend,
                is_video=False,
                label="MiniMaxH3ImagePipeline",
            )
            pipe = _attach_pipeline_close_ownership(pipe, owned_components)
        return pipe
    except BaseException:
        for obj in (created_text_encoder, created_vae, created_transformer):
            if obj is not None and callable(getattr(obj, "close", None)):
                try:
                    obj.close()
                except Exception:
                    pass
        raise


__all__ = [
    "QuantFuncMiniMaxH3ImagePipeline",
    "build_h3_image_sigmas",
    "load_minimax_h3_image_pipeline",
]
