"""Pure-stdlib model-agnostic condition token selection configuration, schedules, and bitmask codec.

Zero optional dependencies (no NumPy, no PyTorch) and zero model-specific logic.
"""

from __future__ import annotations

import base64
import binascii
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

NATIVE_MB_ALGO_VERSION: int = 1
NATIVE_AUDIO_ALGO_VERSION: int = 1

DEFAULT_REFS_SPEEDUP_TAU_M: float = 5.0
DEFAULT_REFS_SPEEDUP_TAU_R: float = 1.5
TERMINAL_SIGMA_EPS: float = 1e-6
_ADAPTIVE_TAIL2_MIN_STEPS: int = 6
_ADAPTIVE_TAIL1_MIN_STEPS: int = 2

MAX_COND_KEEP_TOKENS: int = 262144
MAX_TEXT_KEEP_TOKENS: int = 65536
MAX_STEP_REF_MASK_TOKENS: int = 65536
MAX_STEP_REFS: int = 16
MAX_DENSE_TAIL_STEPS: int = 1024
MAX_TARGET_DROP_RATIO: float = 0.99
MAX_AUDIO_DROP_RATIO: float = 0.60
MIN_KEEP_RATIO: float = 0.01
MAX_WORKERS_LIMIT: int = 32

DEFAULT_AUDIO_TAU_R: float = 0.65
DEFAULT_AUDIO_MAX_DROP_RATIO: float = 0.35
DEFAULT_AUDIO_SILENCE_DB_FLOOR: float = -55.0
DEFAULT_AUDIO_SILENCE_DB_MARGIN: float = 35.0
DEFAULT_AUDIO_BOUNDARY_PAD: int = 2
DEFAULT_AUDIO_ANCHOR_STRIDE: int = 8
DEFAULT_AUDIO_MIN_KEEP_FRAMES: int = 16

VALID_PROVIDERS: tuple[str, ...] = ("native_mb", "custom_mask")
VALID_MODES: tuple[str, ...] = ("threshold", "priority", "hybrid")
VALID_SCHEDULE_MODES: tuple[str, ...] = ("static", "prefix_sparse_tail_full", "step_mask_table")
WIRE_SCHEDULE_MODES: tuple[str, ...] = ("static", "prefix_sparse_tail_full")
VALID_PLAN_PROVIDERS: tuple[str, ...] = ("native_mb", "custom_mask", "off")

_FNV1A_64_OFFSET_BASIS: int = 0xCBF29CE484222325
_FNV1A_64_PRIME: int = 0x100000001B3
_UINT64_MASK: int = (1 << 64) - 1
_AUDIO_PLAN_HASH_DOMAIN_TAG: int = 0xA0D10C0DEC5A1701

_RESCALE_BASE_AREA: float = 480.0 * 640.0

_SCHEDULE_ALLOWED_KEYS: frozenset[str] = frozenset({"mode", "dense_tail_steps", "step_table"})
_AUDIO_CONFIG_ALLOWED_KEYS: frozenset[str] = frozenset(
    {
        "enabled",
        "mode",
        "tau_r",
        "max_drop_ratio",
        "target_drop_ratio",
        "silence_db_floor",
        "silence_db_margin",
        "boundary_pad",
        "anchor_stride",
        "min_keep_frames",
        "custom_masks",
    }
)
_CONFIG_ALLOWED_KEYS: frozenset[str] = frozenset(
    {
        "enabled",
        "provider",
        "mode",
        "tau_m",
        "tau_r",
        "image_tau_r",
        "target_drop_ratio",
        "keep_ratio",
        "priority_lambda",
        "schedule",
        "schedule_mode",
        "dense_tail_steps",
        "select_vlm_vision",
        "vlm_image_tau_scale",
        "min_keep_tokens",
        "image_deadzone",
        "video_intra_deadzone",
        "skip_sad",
        "max_workers",
        "custom_masks",
        "audio",
    }
)


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be bool, got {value!r}")
    return value


def _require_int(value: Any, name: str, *, min_val: int | None = None, max_val: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    out = int(value)
    if min_val is not None and out < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {out!r}")
    if max_val is not None and out > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {out!r}")
    return out


def _require_finite_float(
    value: Any,
    name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    try:
        out = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} out of float range: {value!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_val is not None and out < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {out!r}")
    if max_val is not None and out > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {out!r}")
    return 0.0 if out == 0.0 else out


def _fnv1a_64_update(h: int, data: bytes) -> int:
    for b in data:
        h ^= b
        h = (h * _FNV1A_64_PRIME) & _UINT64_MASK
    return h


def _fnv1a_64_u64(h: int, val: int) -> int:
    return _fnv1a_64_update(h, int(val & _UINT64_MASK).to_bytes(8, "little"))


def _flatten_bool_mask(mask: Any, *, name: str = "mask") -> list[bool]:
    """Convert a 1D/N-D bool or 0/1 sequence, array, or tensor into a flat list[bool] without importing optional deps."""
    if isinstance(mask, str | bytes | bytearray):
        raise ValueError(f"{name} must be a boolean sequence/array/tensor, not {type(mask).__name__}")
    raw: Any = mask
    if hasattr(raw, "detach") and callable(raw.detach):
        raw = raw.detach()
    if hasattr(raw, "cpu") and callable(raw.cpu):
        raw = raw.cpu()
    if hasattr(raw, "reshape") and callable(raw.reshape) and hasattr(raw, "tolist") and callable(raw.tolist):
        raw = raw.reshape(-1).tolist()
    elif hasattr(raw, "tolist") and callable(raw.tolist):
        raw = raw.tolist()

    out: list[bool] = []

    def _walk(item: Any) -> None:
        if isinstance(item, bool):
            out.append(item)
        elif isinstance(item, int):
            if item not in (0, 1):
                raise ValueError(f"{name} integer entries must be 0 or 1, got {item!r}")
            out.append(bool(item))
        elif isinstance(item, list | tuple):
            for sub in item:
                _walk(sub)
        else:
            raise ValueError(f"{name} entries must be bool or 0/1 int, got {type(item).__name__} ({item!r})")

    if isinstance(raw, list | tuple):
        _walk(raw)
    elif isinstance(raw, Sequence):
        for elem in raw:
            _walk(elem)
    else:
        raise ValueError(f"{name} must be a sequence, array, or tensor, got {type(mask).__name__}")
    return out


def expected_b64_length(orig_count: int) -> int:
    """Return the exact RFC 4648 base64 character length for an ``orig_count``-bit LSB-first bitset."""
    count = _require_int(orig_count, "orig_count", min_val=1)
    raw_bytes = (count + 7) // 8
    return ((raw_bytes + 2) // 3) * 4


def pack_keep_mask_b64(
    mask: Sequence[bool | int] | Any,
    *,
    max_tokens: int = MAX_COND_KEEP_TOKENS,
) -> str:
    """Pack a boolean keep mask into a canonical RFC 4648 LSB-first base64 bitset string.

    Trailing unused bits in the final byte are guaranteed zero. Rejects empty masks,
    all-zero masks, non-binary entries, and lengths exceeding ``max_tokens``.
    """
    max_tok = _require_int(max_tokens, "max_tokens", min_val=1)
    bits = _flatten_bool_mask(mask, name="keep_mask")
    orig_count = len(bits)
    if orig_count <= 0:
        raise ValueError("keep_mask must be non-empty")
    if orig_count > max_tok:
        raise ValueError(f"keep_mask length ({orig_count}) exceeds max_tokens ({max_tok})")

    raw_bytes = (orig_count + 7) // 8
    buf = bytearray(raw_bytes)
    kept = 0
    for idx, flag in enumerate(bits):
        if flag:
            buf[idx >> 3] |= 1 << (idx & 7)
            kept += 1
    if kept == 0:
        raise ValueError("keep_mask must retain at least 1 token (all-zero mask rejected)")
    return base64.b64encode(bytes(buf)).decode("ascii")


def unpack_keep_mask_b64(
    b64: str,
    orig_count: int,
    *,
    max_tokens: int = MAX_COND_KEEP_TOKENS,
) -> list[bool]:
    """Decode and strictly validate a canonical RFC 4648 LSB-first base64 keep bitset.

    Performs O(1) length checking before allocation, rejects non-canonical RFC 4648
    padding bits, rejects non-zero trailing unused bits ``[orig_count, 8*raw_bytes)``,
    and rejects all-zero masks.
    """
    max_tok = _require_int(max_tokens, "max_tokens", min_val=1)
    count = _require_int(orig_count, "orig_count", min_val=1, max_val=max_tok)
    if not isinstance(b64, str):
        raise ValueError(f"keep_mask_b64 must be a string, got {type(b64).__name__}")

    raw_bytes = (count + 7) // 8
    exp_b64 = expected_b64_length(count)
    if len(b64) != exp_b64:
        raise ValueError(
            f"keep_mask_b64 length ({len(b64)}) does not match expected {exp_b64} "
            f"for orig_count={count}"
        )
    try:
        b64_ascii = b64.encode("ascii")
        raw = base64.b64decode(b64_ascii, validate=True)
    except (UnicodeEncodeError, binascii.Error, ValueError) as exc:
        raise ValueError(f"Invalid RFC 4648 base64 keep_mask_b64: {exc}") from exc

    if len(raw) != raw_bytes:
        raise ValueError(f"Decoded keep_mask byte length ({len(raw)}) != expected {raw_bytes}")

    # Enforce strict RFC 4648 canonical encoding (rejects non-zero unused base64 pad bits).
    if base64.b64encode(raw).decode("ascii") != b64:
        raise ValueError("Non-canonical RFC 4648 keep_mask_b64 (non-zero base64 padding bits)")

    rem = count & 7
    if rem != 0:
        unused_mask = (~((1 << rem) - 1)) & 0xFF
        if raw[-1] & unused_mask:
            raise ValueError(
                f"keep_mask_b64 has non-zero unused trailing bits above orig_count={count}"
            )

    bits: list[bool] = [False] * count
    kept = 0
    for idx in range(count):
        if (raw[idx >> 3] >> (idx & 7)) & 1:
            bits[idx] = True
            kept += 1
    if kept == 0:
        raise ValueError("keep_mask_b64 must retain at least 1 token (all-zero mask rejected)")
    return bits


def rescale_thresholds(
    height: int,
    width: int,
    tau_m0: float,
    tau_r0: float,
    *,
    residual_short_side: int | None = None,
) -> tuple[float, float]:
    """Compute resolution-adaptive motion and residual thresholds ``(tau_m, tau_r)``.

    Motion threshold scales with ``sqrt((height * width) / (480 * 640))``.
    When ``residual_short_side`` is given, the residual threshold scales with
    ``sqrt(s0 / max(s0, min(height, width)))``.
    """
    h = _require_int(height, "height", min_val=1)
    w = _require_int(width, "width", min_val=1)
    tm0 = _require_finite_float(tau_m0, "tau_m0", min_val=0.0)
    tr0 = _require_finite_float(tau_r0, "tau_r0", min_val=0.0)

    tau_m = tm0 * math.sqrt((float(h) * float(w)) / _RESCALE_BASE_AREA)
    if residual_short_side is not None:
        s0 = _require_int(residual_short_side, "residual_short_side", min_val=1)
        short_side = min(h, w)
        tau_r = tr0 * math.sqrt(float(s0) / float(max(s0, short_side)))
    else:
        tau_r = tr0
    return float(tau_m), float(tau_r)


def project_contiguous_ranges(
    orig_ranges: Sequence[Sequence[int]],
    keep_mask: Sequence[bool | int],
) -> list[list[int]]:
    """Remap contiguous ``[start, length]`` spans from an uncompacted sequence onto kept positions."""
    bits = _flatten_bool_mask(keep_mask, name="keep_mask")
    orig_len = len(bits)
    if orig_len == 0:
        raise ValueError("keep_mask must be non-empty")

    prefix_sum: list[int] = [0] * (orig_len + 1)
    acc = 0
    for idx, flag in enumerate(bits):
        if flag:
            acc += 1
        prefix_sum[idx + 1] = acc

    projected: list[list[int]] = []
    for r_idx, span in enumerate(orig_ranges):
        if not isinstance(span, Sequence) or isinstance(span, str | bytes) or len(span) != 2:
            raise ValueError(f"orig_ranges[{r_idx}] must be a [start, length] pair, got {span!r}")
        start = _require_int(span[0], f"orig_ranges[{r_idx}][0]", min_val=0)
        length = _require_int(span[1], f"orig_ranges[{r_idx}][1]", min_val=0)
        end = start + length
        if end > orig_len:
            raise ValueError(
                f"orig_ranges[{r_idx}]=[{start}, {length}] exceeds orig_len={orig_len}"
            )
        new_start = prefix_sum[start]
        new_end = prefix_sum[end]
        if new_end > new_start:
            projected.append([new_start, new_end - new_start])
    return projected


def compute_cond_plan_hash(
    *,
    entries: Sequence[CondKeepEntry] = (),
    audio_entries: Sequence[AudioCondKeepEntry] = (),
    text_orig_len: int | None = None,
    text_keep_mask_b64: str | None = None,
    already_compacted: bool = False,
    schedule: ConditionSelectionSchedule | None = None,
) -> int:
    """Compute a deterministic 64-bit FNV-1a hash uniquely identifying a condition selection plan."""
    h = _FNV1A_64_OFFSET_BASIS
    h = _fnv1a_64_u64(h, len(entries))
    for entry in entries:
        h = _fnv1a_64_u64(h, entry.cond_index)
        for dim in entry.orig_grid:
            h = _fnv1a_64_u64(h, dim)
        h = _fnv1a_64_update(h, entry.keep_mask_b64.encode("ascii"))
    if text_orig_len is not None and text_keep_mask_b64 is not None:
        h = _fnv1a_64_u64(h, 1)
        h = _fnv1a_64_u64(h, text_orig_len)
        h = _fnv1a_64_u64(h, 1 if already_compacted else 0)
        h = _fnv1a_64_update(h, text_keep_mask_b64.encode("ascii"))
    else:
        h = _fnv1a_64_u64(h, 0)
    if schedule is not None:
        h = _fnv1a_64_update(h, schedule.mode.encode("ascii"))
        h = _fnv1a_64_u64(h, schedule.dense_tail_steps)
        if schedule.step_table is not None:
            h = _fnv1a_64_u64(h, len(schedule.step_table))
            h = _fnv1a_64_update(h, bytes(1 if f else 0 for f in schedule.step_table))
    if audio_entries:
        h = _fnv1a_64_u64(h, _AUDIO_PLAN_HASH_DOMAIN_TAG)
        h = _fnv1a_64_u64(h, len(audio_entries))
        for aent in audio_entries:
            h = _fnv1a_64_u64(h, aent.cond_index)
            h = _fnv1a_64_u64(h, aent.orig_frames)
            h = _fnv1a_64_update(h, aent.audio_keep_mask_b64.encode("ascii"))
    return h


@dataclass(frozen=True)
class ConditionSelectionSchedule:
    """Per-step condition selection schedule (static, prefix-sparse-tail-full, or explicit step table)."""

    mode: Literal["static", "prefix_sparse_tail_full", "step_mask_table"] = "static"
    dense_tail_steps: int = 0
    step_table: tuple[bool, ...] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.mode, str) or self.mode not in VALID_SCHEDULE_MODES:
            raise ValueError(
                f"ConditionSelectionSchedule.mode must be one of {VALID_SCHEDULE_MODES}, got {self.mode!r}"
            )
        dts = _require_int(
            self.dense_tail_steps,
            "ConditionSelectionSchedule.dense_tail_steps",
            min_val=0,
            max_val=MAX_DENSE_TAIL_STEPS,
        )
        object.__setattr__(self, "dense_tail_steps", dts)

        if self.mode == "step_mask_table":
            if self.step_table is None:
                raise ValueError(
                    "ConditionSelectionSchedule with mode='step_mask_table' requires non-empty step_table"
                )
            if isinstance(self.step_table, str | bytes | bytearray) or not isinstance(
                self.step_table, Sequence
            ):
                raise ValueError("ConditionSelectionSchedule.step_table must be a sequence of booleans")
            table = tuple(_require_bool(v, f"step_table[{i}]") for i, v in enumerate(self.step_table))
            if not table:
                raise ValueError("ConditionSelectionSchedule.step_table must be non-empty")
            object.__setattr__(self, "step_table", table)
        else:
            if self.step_table is not None:
                raise ValueError(
                    f"ConditionSelectionSchedule.step_table is only valid for mode='step_mask_table', got mode={self.mode!r}"
                )

    def is_sparse_step(self, step_index: int, total_steps: int) -> bool:
        """Return True when ``step_index`` should use sparse conditions, False for full dense conditions."""
        s_idx = _require_int(step_index, "step_index")
        t_steps = _require_int(total_steps, "total_steps")
        if self.mode == "static":
            return True
        if self.mode == "prefix_sparse_tail_full":
            if self.dense_tail_steps <= 0:
                return True
            if t_steps <= 0:
                return False
            return s_idx < (t_steps - self.dense_tail_steps)
        assert self.step_table is not None
        if s_idx < 0 or s_idx >= len(self.step_table):
            return False
        return bool(self.step_table[s_idx])

    def to_wire_dict(self) -> dict[str, Any]:
        """Serialize schedule to the wire ``options_json['cond_select_schedule']`` schema."""
        if self.mode in WIRE_SCHEDULE_MODES:
            return {"mode": self.mode, "dense_tail_steps": int(self.dense_tail_steps)}
        assert self.step_table is not None
        if all(self.step_table):
            return {"mode": "static", "dense_tail_steps": 0}
        # Detect pure prefix-sparse + contiguous dense-tail pattern.
        first_false = self.step_table.index(False)
        if all(not v for v in self.step_table[first_false:]):
            tail_steps = len(self.step_table) - first_false
            if tail_steps <= MAX_DENSE_TAIL_STEPS:
                return {"mode": "prefix_sparse_tail_full", "dense_tail_steps": tail_steps}
        raise ValueError(
            "Non-contiguous step_mask_table cannot be losslessly represented in wire cond_select_schedule; "
            "use mode='static' or 'prefix_sparse_tail_full'"
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "mode": self.mode,
            "dense_tail_steps": int(self.dense_tail_steps),
        }
        if self.step_table is not None:
            out["step_table"] = list(self.step_table)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ConditionSelectionSchedule:
        if not isinstance(data, Mapping):
            raise ValueError(
                f"ConditionSelectionSchedule.from_dict requires a mapping, got {type(data).__name__}"
            )
        unknown = sorted(k for k in data if not isinstance(k, str) or k not in _SCHEDULE_ALLOWED_KEYS)
        if unknown:
            raise ValueError(f"Unknown ConditionSelectionSchedule key(s): {unknown}")
        return cls(
            mode=data.get("mode", "static"),
            dense_tail_steps=data.get("dense_tail_steps", 0),
            step_table=data.get("step_table"),
        )


@dataclass(frozen=True)
class AudioSelectConfig:
    """Model-agnostic configuration for reference-audio token selection."""

    enabled: bool = True
    mode: Literal["threshold", "priority", "hybrid"] = "threshold"
    tau_r: float = DEFAULT_AUDIO_TAU_R
    max_drop_ratio: float = DEFAULT_AUDIO_MAX_DROP_RATIO
    target_drop_ratio: float | None = None
    silence_db_floor: float = DEFAULT_AUDIO_SILENCE_DB_FLOOR
    silence_db_margin: float = DEFAULT_AUDIO_SILENCE_DB_MARGIN
    boundary_pad: int = DEFAULT_AUDIO_BOUNDARY_PAD
    anchor_stride: int = DEFAULT_AUDIO_ANCHOR_STRIDE
    min_keep_frames: int = DEFAULT_AUDIO_MIN_KEEP_FRAMES
    custom_masks: Any = None

    def __post_init__(self) -> None:
        _require_bool(self.enabled, "AudioSelectConfig.enabled")
        if not isinstance(self.mode, str) or self.mode not in VALID_MODES:
            raise ValueError(
                f"AudioSelectConfig.mode must be one of {VALID_MODES}, got {self.mode!r}"
            )
        object.__setattr__(
            self,
            "tau_r",
            _require_finite_float(self.tau_r, "AudioSelectConfig.tau_r", min_val=0.0),
        )
        object.__setattr__(
            self,
            "max_drop_ratio",
            _require_finite_float(
                self.max_drop_ratio,
                "AudioSelectConfig.max_drop_ratio",
                min_val=0.0,
                max_val=MAX_AUDIO_DROP_RATIO,
            ),
        )
        if self.target_drop_ratio is not None:
            object.__setattr__(
                self,
                "target_drop_ratio",
                _require_finite_float(
                    self.target_drop_ratio,
                    "AudioSelectConfig.target_drop_ratio",
                    min_val=0.0,
                    max_val=MAX_TARGET_DROP_RATIO,
                ),
            )
        object.__setattr__(
            self,
            "silence_db_floor",
            _require_finite_float(self.silence_db_floor, "AudioSelectConfig.silence_db_floor"),
        )
        object.__setattr__(
            self,
            "silence_db_margin",
            _require_finite_float(
                self.silence_db_margin,
                "AudioSelectConfig.silence_db_margin",
                min_val=1e-3,
            ),
        )
        object.__setattr__(
            self,
            "boundary_pad",
            _require_int(
                self.boundary_pad,
                "AudioSelectConfig.boundary_pad",
                min_val=0,
                max_val=MAX_COND_KEEP_TOKENS,
            ),
        )
        object.__setattr__(
            self,
            "anchor_stride",
            _require_int(
                self.anchor_stride,
                "AudioSelectConfig.anchor_stride",
                min_val=1,
                max_val=MAX_COND_KEEP_TOKENS,
            ),
        )
        object.__setattr__(
            self,
            "min_keep_frames",
            _require_int(
                self.min_keep_frames,
                "AudioSelectConfig.min_keep_frames",
                min_val=1,
                max_val=MAX_COND_KEEP_TOKENS,
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize audio selection configuration to a JSON-compatible dictionary."""
        out: dict[str, Any] = {
            "enabled": bool(self.enabled),
            "mode": self.mode,
            "tau_r": float(self.tau_r),
            "max_drop_ratio": float(self.max_drop_ratio),
            "silence_db_floor": float(self.silence_db_floor),
            "silence_db_margin": float(self.silence_db_margin),
            "boundary_pad": int(self.boundary_pad),
            "anchor_stride": int(self.anchor_stride),
            "min_keep_frames": int(self.min_keep_frames),
        }
        if self.target_drop_ratio is not None:
            out["target_drop_ratio"] = float(self.target_drop_ratio)
        if self.custom_masks is not None:
            out["custom_masks"] = self.custom_masks
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AudioSelectConfig:
        """Parse a strict mapping into ``AudioSelectConfig``."""
        if not isinstance(data, Mapping):
            raise ValueError(
                f"AudioSelectConfig.from_dict requires a mapping, got {type(data).__name__}"
            )
        unknown = sorted(k for k in data if not isinstance(k, str) or k not in _AUDIO_CONFIG_ALLOWED_KEYS)
        if unknown:
            raise ValueError(f"Unknown AudioSelectConfig key(s): {unknown}")
        return cls(**dict(data))


@dataclass(frozen=True)
class ConditionSelectConfig:
    """Model-agnostic configuration for static/scheduled condition token selection."""

    enabled: bool = False
    provider: Literal["native_mb", "custom_mask"] = "native_mb"
    mode: Literal["threshold", "priority", "hybrid"] = "threshold"
    tau_m: float = 5.0
    tau_r: float = 1.0
    image_tau_r: float = 1.5
    target_drop_ratio: float | None = None
    keep_ratio: float | None = None
    priority_lambda: float = 1.0
    schedule: ConditionSelectionSchedule | Mapping[str, Any] | None = None
    schedule_mode: Literal["static", "prefix_sparse_tail_full", "step_mask_table"] = "static"
    dense_tail_steps: int = 0
    select_vlm_vision: bool = False
    vlm_image_tau_scale: float = 0.25
    min_keep_tokens: int = 1
    image_deadzone: float = 12.0
    video_intra_deadzone: float = 10.0
    skip_sad: float = 2.0
    max_workers: int = 2
    custom_masks: Any = None
    audio: AudioSelectConfig | Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        _require_bool(self.enabled, "ConditionSelectConfig.enabled")
        _require_bool(self.select_vlm_vision, "ConditionSelectConfig.select_vlm_vision")

        if not isinstance(self.provider, str) or self.provider not in VALID_PROVIDERS:
            raise ValueError(
                f"ConditionSelectConfig.provider must be one of {VALID_PROVIDERS}, got {self.provider!r}"
            )
        if not isinstance(self.mode, str) or self.mode not in VALID_MODES:
            raise ValueError(
                f"ConditionSelectConfig.mode must be one of {VALID_MODES}, got {self.mode!r}"
            )

        object.__setattr__(self, "tau_m", _require_finite_float(self.tau_m, "tau_m", min_val=0.0))
        object.__setattr__(self, "tau_r", _require_finite_float(self.tau_r, "tau_r", min_val=0.0))
        object.__setattr__(
            self, "image_tau_r", _require_finite_float(self.image_tau_r, "image_tau_r", min_val=0.0)
        )
        object.__setattr__(
            self,
            "priority_lambda",
            _require_finite_float(self.priority_lambda, "priority_lambda", min_val=0.0),
        )
        object.__setattr__(
            self,
            "vlm_image_tau_scale",
            _require_finite_float(
                self.vlm_image_tau_scale,
                "vlm_image_tau_scale",
                min_val=0.0,
                max_val=1.0,
            ),
        )
        object.__setattr__(
            self,
            "min_keep_tokens",
            _require_int(self.min_keep_tokens, "min_keep_tokens", min_val=1, max_val=MAX_COND_KEEP_TOKENS),
        )
        object.__setattr__(
            self,
            "image_deadzone",
            _require_finite_float(self.image_deadzone, "image_deadzone", min_val=0.0),
        )
        object.__setattr__(
            self,
            "video_intra_deadzone",
            _require_finite_float(self.video_intra_deadzone, "video_intra_deadzone", min_val=0.0),
        )
        object.__setattr__(
            self, "skip_sad", _require_finite_float(self.skip_sad, "skip_sad", min_val=0.0)
        )
        object.__setattr__(
            self,
            "max_workers",
            _require_int(self.max_workers, "max_workers", min_val=1, max_val=MAX_WORKERS_LIMIT),
        )

        drop_val: float | None = None
        if self.target_drop_ratio is not None:
            drop_val = _require_finite_float(
                self.target_drop_ratio,
                "target_drop_ratio",
                min_val=0.0,
                max_val=MAX_TARGET_DROP_RATIO,
            )
            object.__setattr__(self, "target_drop_ratio", drop_val)

        keep_val: float | None = None
        if self.keep_ratio is not None:
            keep_val = _require_finite_float(
                self.keep_ratio,
                "keep_ratio",
                min_val=MIN_KEEP_RATIO,
                max_val=1.0,
            )
            object.__setattr__(self, "keep_ratio", keep_val)

        if drop_val is not None and keep_val is not None:
            if abs((drop_val + keep_val) - 1.0) > 1e-6:
                raise ValueError(
                    f"Conflicting target_drop_ratio ({drop_val}) and keep_ratio ({keep_val}): "
                    "expected target_drop_ratio + keep_ratio == 1.0"
                )

        # Reconcile schedule object vs flat schedule_mode/dense_tail_steps fields.
        if self.schedule is not None:
            if isinstance(self.schedule, ConditionSelectionSchedule):
                sched = self.schedule
            elif isinstance(self.schedule, Mapping):
                sched = ConditionSelectionSchedule.from_dict(self.schedule)
            else:
                raise ValueError(
                    f"ConditionSelectConfig.schedule must be ConditionSelectionSchedule, mapping, or None, "
                    f"got {type(self.schedule).__name__}"
                )
            if not isinstance(self.schedule_mode, str) or self.schedule_mode not in VALID_SCHEDULE_MODES:
                raise ValueError(
                    f"ConditionSelectConfig.schedule_mode must be one of {VALID_SCHEDULE_MODES}, "
                    f"got {self.schedule_mode!r}"
                )
            dts = _require_int(
                self.dense_tail_steps,
                "dense_tail_steps",
                min_val=0,
                max_val=MAX_DENSE_TAIL_STEPS,
            )
            if self.schedule_mode != "static" and self.schedule_mode != sched.mode:
                raise ValueError(
                    f"Conflicting schedule_mode ({self.schedule_mode!r}) and schedule.mode ({sched.mode!r})"
                )
            if dts != 0 and dts != sched.dense_tail_steps:
                raise ValueError(
                    f"Conflicting dense_tail_steps ({dts}) and schedule.dense_tail_steps ({sched.dense_tail_steps})"
                )
            object.__setattr__(self, "schedule", sched)
            object.__setattr__(self, "schedule_mode", sched.mode)
            object.__setattr__(self, "dense_tail_steps", sched.dense_tail_steps)
        else:
            sched = ConditionSelectionSchedule(
                mode=self.schedule_mode,
                dense_tail_steps=self.dense_tail_steps,
            )
            object.__setattr__(self, "schedule", sched)
            object.__setattr__(self, "schedule_mode", sched.mode)
            object.__setattr__(self, "dense_tail_steps", sched.dense_tail_steps)

        if self.audio is not None:
            if isinstance(self.audio, AudioSelectConfig):
                aud_cfg = self.audio
            elif isinstance(self.audio, Mapping):
                aud_cfg = AudioSelectConfig.from_dict(self.audio)
            else:
                raise ValueError(
                    f"ConditionSelectConfig.audio must be AudioSelectConfig, mapping, or None, "
                    f"got {type(self.audio).__name__}"
                )
            object.__setattr__(self, "audio", aud_cfg)

    @property
    def effective_drop_ratio(self) -> float | None:
        """Resolved target drop ratio from ``target_drop_ratio`` or ``1.0 - keep_ratio``."""
        if self.target_drop_ratio is not None:
            return self.target_drop_ratio
        if self.keep_ratio is not None:
            return max(0.0, min(MAX_TARGET_DROP_RATIO, 1.0 - self.keep_ratio))
        return None

    @property
    def resolved_schedule(self) -> ConditionSelectionSchedule:
        assert isinstance(self.schedule, ConditionSelectionSchedule)
        return self.schedule

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a JSON-compatible dictionary."""
        out: dict[str, Any] = {
            "enabled": bool(self.enabled),
            "provider": self.provider,
            "mode": self.mode,
            "tau_m": float(self.tau_m),
            "tau_r": float(self.tau_r),
            "image_tau_r": float(self.image_tau_r),
            "priority_lambda": float(self.priority_lambda),
            "schedule": self.resolved_schedule.to_dict(),
            "select_vlm_vision": bool(self.select_vlm_vision),
            "vlm_image_tau_scale": float(self.vlm_image_tau_scale),
            "min_keep_tokens": int(self.min_keep_tokens),
            "image_deadzone": float(self.image_deadzone),
            "video_intra_deadzone": float(self.video_intra_deadzone),
            "skip_sad": float(self.skip_sad),
            "max_workers": int(self.max_workers),
        }
        if self.target_drop_ratio is not None:
            out["target_drop_ratio"] = float(self.target_drop_ratio)
        if self.keep_ratio is not None:
            out["keep_ratio"] = float(self.keep_ratio)
        if self.custom_masks is not None:
            out["custom_masks"] = self.custom_masks
        if self.audio is not None:
            assert isinstance(self.audio, AudioSelectConfig)
            out["audio"] = self.audio.to_dict()
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ConditionSelectConfig:
        """Parse a strict mapping into ``ConditionSelectConfig``."""
        if not isinstance(data, Mapping):
            raise ValueError(
                f"ConditionSelectConfig.from_dict requires a mapping, got {type(data).__name__}"
            )
        unknown = sorted(k for k in data if not isinstance(k, str) or k not in _CONFIG_ALLOWED_KEYS)
        if unknown:
            raise ValueError(f"Unknown ConditionSelectConfig key(s): {unknown}")
        return cls(**dict(data))


def resolve_refs_speedup_schedule(
    num_steps: int | None = None,
    *,
    is_terminal_stage: bool = True,
    last_sigma: float | None = None,
) -> ConditionSelectionSchedule:
    """Resolve the adaptive step schedule for one-switch ``refs_speedup`` mode.

    Mapping:
    - Non-terminal stage (``is_terminal_stage=False`` or ``last_sigma > TERMINAL_SIGMA_EPS``):
      ``ConditionSelectionSchedule(mode="static", dense_tail_steps=0)``.
    - Terminal stage with unknown ``num_steps is None`` or ``num_steps >= 6``:
      ``ConditionSelectionSchedule(mode="prefix_sparse_tail_full", dense_tail_steps=2)``.
    - Terminal stage with ``2 <= num_steps <= 5``:
      ``ConditionSelectionSchedule(mode="prefix_sparse_tail_full", dense_tail_steps=1)``.
    - Terminal stage with ``num_steps in (0, 1)``:
      ``ConditionSelectionSchedule(mode="static", dense_tail_steps=0)``.
    """
    is_terminal = _require_bool(is_terminal_stage, "is_terminal_stage")
    eff_steps: int | None = None
    if num_steps is not None:
        eff_steps = _require_int(num_steps, "num_steps", min_val=0)
    eff_last_sigma: float | None = None
    if last_sigma is not None:
        eff_last_sigma = _require_finite_float(last_sigma, "last_sigma", min_val=0.0)

    if not is_terminal or (eff_last_sigma is not None and eff_last_sigma > TERMINAL_SIGMA_EPS):
        return ConditionSelectionSchedule(mode="static", dense_tail_steps=0)
    if eff_steps is None or eff_steps >= _ADAPTIVE_TAIL2_MIN_STEPS:
        return ConditionSelectionSchedule(mode="prefix_sparse_tail_full", dense_tail_steps=2)
    if eff_steps >= _ADAPTIVE_TAIL1_MIN_STEPS:
        return ConditionSelectionSchedule(mode="prefix_sparse_tail_full", dense_tail_steps=1)
    return ConditionSelectionSchedule(mode="static", dense_tail_steps=0)


def build_refs_speedup_config(
    *,
    adaptive_schedule: bool = False,
    num_steps: int | None = None,
    is_terminal_stage: bool = True,
    last_sigma: float | None = None,
) -> ConditionSelectConfig:
    """Build the canonical ``ConditionSelectConfig`` recipe for one-switch ``refs_speedup=True``.

    Validates all schedule arguments eagerly even when ``adaptive_schedule=False``.
    """
    use_adaptive = _require_bool(adaptive_schedule, "adaptive_schedule")
    adaptive_sched = resolve_refs_speedup_schedule(
        num_steps,
        is_terminal_stage=is_terminal_stage,
        last_sigma=last_sigma,
    )
    sched = (
        adaptive_sched
        if use_adaptive
        else ConditionSelectionSchedule(mode="static", dense_tail_steps=0)
    )
    return ConditionSelectConfig(
        enabled=True,
        provider="native_mb",
        mode="threshold",
        tau_m=DEFAULT_REFS_SPEEDUP_TAU_M,
        tau_r=DEFAULT_REFS_SPEEDUP_TAU_R,
        image_tau_r=DEFAULT_REFS_SPEEDUP_TAU_R,
        target_drop_ratio=None,
        keep_ratio=None,
        schedule=sched,
        select_vlm_vision=False,
        audio=AudioSelectConfig(),
    )


@dataclass(frozen=True)
class CondKeepEntry:
    """Keep mask and metadata for a single visual reference condition."""

    cond_index: int
    orig_grid: tuple[int, int, int]
    keep_mask: tuple[bool, ...] | Sequence[bool | int] | Any
    vlm_keep_mask: tuple[bool, ...] | Sequence[bool | int] | Any | None = None
    vis_slot: int | None = None

    def __post_init__(self) -> None:
        cidx = _require_int(self.cond_index, "CondKeepEntry.cond_index", min_val=0)
        object.__setattr__(self, "cond_index", cidx)
        if self.vis_slot is not None:
            vslot = _require_int(self.vis_slot, "CondKeepEntry.vis_slot", min_val=0)
            object.__setattr__(self, "vis_slot", vslot)

        if (
            not isinstance(self.orig_grid, tuple | list)
            or len(self.orig_grid) != 3
        ):
            raise ValueError(
                f"CondKeepEntry.orig_grid must be a (T_tok, H_tok, W_tok) 3-tuple, got {self.orig_grid!r}"
            )
        grid = (
            _require_int(self.orig_grid[0], "orig_grid[0]", min_val=1),
            _require_int(self.orig_grid[1], "orig_grid[1]", min_val=1),
            _require_int(self.orig_grid[2], "orig_grid[2]", min_val=1),
        )
        expected = grid[0] * grid[1] * grid[2]
        if expected > MAX_COND_KEEP_TOKENS:
            raise ValueError(
                f"CondKeepEntry orig_grid token count ({expected}) exceeds MAX_COND_KEEP_TOKENS ({MAX_COND_KEEP_TOKENS})"
            )
        object.__setattr__(self, "orig_grid", grid)

        bits = tuple(_flatten_bool_mask(self.keep_mask, name="CondKeepEntry.keep_mask"))
        if len(bits) != expected:
            raise ValueError(
                f"CondKeepEntry.keep_mask length ({len(bits)}) does not match orig_grid product ({expected})"
            )
        if not any(bits):
            raise ValueError("CondKeepEntry.keep_mask must retain at least 1 token")
        object.__setattr__(self, "keep_mask", bits)

        if self.vlm_keep_mask is not None:
            vbits = tuple(_flatten_bool_mask(self.vlm_keep_mask, name="CondKeepEntry.vlm_keep_mask"))
            if not vbits or not any(vbits):
                raise ValueError("CondKeepEntry.vlm_keep_mask must be non-empty and retain at least 1 token")
            object.__setattr__(self, "vlm_keep_mask", vbits)

    @property
    def orig_tokens(self) -> int:
        return self.orig_grid[0] * self.orig_grid[1] * self.orig_grid[2]

    @property
    def kept_tokens(self) -> int:
        return sum(1 for flag in self.keep_mask if flag)

    @property
    def keep_ratio(self) -> float:
        return float(self.kept_tokens) / float(self.orig_tokens)

    @property
    def kept_indices(self) -> tuple[int, ...]:
        return tuple(idx for idx, flag in enumerate(self.keep_mask) if flag)

    @property
    def keep_mask_b64(self) -> str:
        return pack_keep_mask_b64(self.keep_mask, max_tokens=MAX_COND_KEEP_TOKENS)

    def to_step_ref_wire_dict(self) -> dict[str, Any]:
        """Serialize entry into a ``step_ref_keep_masks`` slot object."""
        if self.orig_tokens > MAX_STEP_REF_MASK_TOKENS:
            raise ValueError(
                f"Step-ref entry orig_tokens ({self.orig_tokens}) exceeds MAX_STEP_REF_MASK_TOKENS "
                f"({MAX_STEP_REF_MASK_TOKENS})"
            )
        return {
            "orig_tokens": int(self.orig_tokens),
            "keep_mask_b64": pack_keep_mask_b64(self.keep_mask, max_tokens=MAX_STEP_REF_MASK_TOKENS),
        }


@dataclass(frozen=True)
class AudioCondKeepEntry:
    """Keep mask and metadata for a single reference audio condition."""

    cond_index: int
    orig_frames: int
    keep_mask: tuple[bool, ...] | Sequence[bool | int] | Any
    audio_slot: int | None = None

    def __post_init__(self) -> None:
        cidx = _require_int(self.cond_index, "AudioCondKeepEntry.cond_index", min_val=0)
        object.__setattr__(self, "cond_index", cidx)
        frames = _require_int(
            self.orig_frames,
            "AudioCondKeepEntry.orig_frames",
            min_val=1,
            max_val=MAX_COND_KEEP_TOKENS,
        )
        object.__setattr__(self, "orig_frames", frames)
        if self.audio_slot is not None:
            aslot = _require_int(self.audio_slot, "AudioCondKeepEntry.audio_slot", min_val=0)
            object.__setattr__(self, "audio_slot", aslot)

        bits = tuple(_flatten_bool_mask(self.keep_mask, name="AudioCondKeepEntry.keep_mask"))
        if len(bits) != frames:
            raise ValueError(
                f"AudioCondKeepEntry.keep_mask length ({len(bits)}) does not match orig_frames ({frames})"
            )
        if not any(bits):
            raise ValueError("AudioCondKeepEntry.keep_mask must retain at least 1 frame")
        object.__setattr__(self, "keep_mask", bits)

    @property
    def orig_tokens(self) -> int:
        return self.orig_frames

    @property
    def kept_frames(self) -> int:
        return sum(1 for flag in self.keep_mask if flag)

    @property
    def kept_tokens(self) -> int:
        return self.kept_frames

    @property
    def keep_ratio(self) -> float:
        return float(self.kept_frames) / float(self.orig_frames)

    @property
    def kept_indices(self) -> tuple[int, ...]:
        return tuple(idx for idx, flag in enumerate(self.keep_mask) if flag)

    @property
    def audio_keep_mask_b64(self) -> str:
        return pack_keep_mask_b64(self.keep_mask, max_tokens=MAX_COND_KEEP_TOKENS)

    @property
    def keep_mask_b64(self) -> str:
        return self.audio_keep_mask_b64


@dataclass(frozen=True)
class ConditionKeepPlan:
    """Complete request-level condition keep plan ready for wire serialization."""

    provider: str = "native_mb"
    entries: tuple[CondKeepEntry, ...] = ()
    text_orig_len: int | None = None
    text_keep_mask: tuple[bool, ...] | Sequence[bool | int] | None = None
    text_keep_indices: tuple[int, ...] | Sequence[int] | None = None
    already_compacted: bool = False
    schedule: ConditionSelectionSchedule = field(default_factory=ConditionSelectionSchedule)
    step_schedule: str = "static"
    dense_tail_steps: int = 0
    audio_entries: tuple[AudioCondKeepEntry, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.provider, str) or self.provider not in VALID_PLAN_PROVIDERS:
            raise ValueError(
                f"ConditionKeepPlan.provider must be one of {VALID_PLAN_PROVIDERS}, got {self.provider!r}"
            )
        _require_bool(self.already_compacted, "ConditionKeepPlan.already_compacted")

        if isinstance(self.entries, list | tuple):
            norm_entries = tuple(self.entries)
        else:
            raise ValueError("ConditionKeepPlan.entries must be a sequence of CondKeepEntry")
        seen_idx: set[int] = set()
        seen_vis_slot: set[int] = set()
        for ent in norm_entries:
            if not isinstance(ent, CondKeepEntry):
                raise ValueError(f"Expected CondKeepEntry, got {type(ent).__name__}")
            if ent.cond_index in seen_idx:
                raise ValueError(f"Duplicate cond_index {ent.cond_index} in ConditionKeepPlan.entries")
            seen_idx.add(ent.cond_index)
            if ent.vis_slot is not None:
                if ent.vis_slot in seen_vis_slot:
                    raise ValueError(f"Duplicate vis_slot {ent.vis_slot} in ConditionKeepPlan.entries")
                seen_vis_slot.add(ent.vis_slot)
        object.__setattr__(self, "entries", norm_entries)

        if isinstance(self.audio_entries, list | tuple):
            norm_audio_entries = tuple(self.audio_entries)
        else:
            raise ValueError("ConditionKeepPlan.audio_entries must be a sequence of AudioCondKeepEntry")
        seen_audio_idx: set[int] = set()
        seen_audio_slot: set[int] = set()
        for aent in norm_audio_entries:
            if not isinstance(aent, AudioCondKeepEntry):
                raise ValueError(f"Expected AudioCondKeepEntry, got {type(aent).__name__}")
            if aent.cond_index in seen_audio_idx:
                raise ValueError(
                    f"Duplicate cond_index {aent.cond_index} in ConditionKeepPlan.audio_entries"
                )
            seen_audio_idx.add(aent.cond_index)
            if aent.audio_slot is not None:
                if aent.audio_slot in seen_audio_slot:
                    raise ValueError(
                        f"Duplicate audio_slot {aent.audio_slot} in ConditionKeepPlan.audio_entries"
                    )
                seen_audio_slot.add(aent.audio_slot)
        object.__setattr__(self, "audio_entries", norm_audio_entries)

        # Reconcile schedule vs flat step_schedule / dense_tail_steps
        if isinstance(self.schedule, Mapping):
            sched = ConditionSelectionSchedule.from_dict(self.schedule)
        elif isinstance(self.schedule, ConditionSelectionSchedule):
            sched = self.schedule
        else:
            raise ValueError(
                f"ConditionKeepPlan.schedule must be ConditionSelectionSchedule, got {type(self.schedule).__name__}"
            )
        if self.step_schedule != "static" or self.dense_tail_steps != 0:
            if sched == ConditionSelectionSchedule():
                sched = ConditionSelectionSchedule(
                    mode=self.step_schedule,  # type: ignore[arg-type]
                    dense_tail_steps=self.dense_tail_steps,
                )
            else:
                if self.step_schedule != "static" and self.step_schedule != sched.mode:
                    raise ValueError(
                        f"Conflicting step_schedule ({self.step_schedule!r}) and schedule.mode ({sched.mode!r})"
                    )
                if self.dense_tail_steps != 0 and self.dense_tail_steps != sched.dense_tail_steps:
                    raise ValueError(
                        f"Conflicting dense_tail_steps ({self.dense_tail_steps}) "
                        f"and schedule.dense_tail_steps ({sched.dense_tail_steps})"
                    )
        object.__setattr__(self, "schedule", sched)
        object.__setattr__(self, "step_schedule", sched.mode)
        object.__setattr__(self, "dense_tail_steps", sched.dense_tail_steps)

        # Reconcile text_orig_len / text_keep_mask / text_keep_indices
        has_text = (
            self.text_orig_len is not None
            or self.text_keep_mask is not None
            or self.text_keep_indices is not None
        )
        if has_text:
            if self.text_orig_len is None:
                if self.text_keep_mask is not None:
                    bits = tuple(_flatten_bool_mask(self.text_keep_mask, name="text_keep_mask"))
                    orig_len = _require_int(
                        len(bits), "text_orig_len", min_val=1, max_val=MAX_TEXT_KEEP_TOKENS
                    )
                else:
                    raise ValueError("text_orig_len is required when text_keep_indices is provided")
            else:
                orig_len = _require_int(
                    self.text_orig_len, "text_orig_len", min_val=1, max_val=MAX_TEXT_KEEP_TOKENS
                )

            if self.text_keep_mask is not None:
                t_bits = tuple(_flatten_bool_mask(self.text_keep_mask, name="text_keep_mask"))
                if len(t_bits) != orig_len:
                    raise ValueError(
                        f"text_keep_mask length ({len(t_bits)}) != text_orig_len ({orig_len})"
                    )
                if not any(t_bits):
                    raise ValueError("text_keep_mask must retain at least 1 token")
                derived_indices = tuple(i for i, f in enumerate(t_bits) if f)
                if self.text_keep_indices is not None:
                    given_indices = tuple(
                        _require_int(v, f"text_keep_indices[{i}]", min_val=0, max_val=orig_len - 1)
                        for i, v in enumerate(self.text_keep_indices)
                    )
                    if given_indices != derived_indices:
                        raise ValueError("Conflicting text_keep_mask and text_keep_indices")
                object.__setattr__(self, "text_orig_len", orig_len)
                object.__setattr__(self, "text_keep_mask", t_bits)
                object.__setattr__(self, "text_keep_indices", derived_indices)
            elif self.text_keep_indices is not None:
                if isinstance(self.text_keep_indices, str | bytes) or not isinstance(
                    self.text_keep_indices, Sequence
                ):
                    raise ValueError("text_keep_indices must be a sequence of strictly ascending ints")
                idxs = [
                    _require_int(v, f"text_keep_indices[{i}]", min_val=0, max_val=orig_len - 1)
                    for i, v in enumerate(self.text_keep_indices)
                ]
                if not idxs:
                    raise ValueError("text_keep_indices must be non-empty")
                for i in range(1, len(idxs)):
                    if idxs[i] <= idxs[i - 1]:
                        raise ValueError("text_keep_indices must be strictly ascending")
                mask_list = [False] * orig_len
                for idx in idxs:
                    mask_list[idx] = True
                object.__setattr__(self, "text_orig_len", orig_len)
                object.__setattr__(self, "text_keep_mask", tuple(mask_list))
                object.__setattr__(self, "text_keep_indices", tuple(idxs))
            else:
                raise ValueError(
                    "text_orig_len requires either text_keep_mask or text_keep_indices"
                )

    @property
    def total_cond_tokens(self) -> int:
        return sum(e.orig_tokens for e in self.entries)

    @property
    def kept_cond_tokens(self) -> int:
        return sum(e.kept_tokens for e in self.entries)

    @property
    def effective_keep_ratio(self) -> float:
        total = self.total_cond_tokens
        return 1.0 if total == 0 else float(self.kept_cond_tokens) / float(total)

    @property
    def total_audio_frames(self) -> int:
        return sum(e.orig_frames for e in self.audio_entries)

    @property
    def kept_audio_frames(self) -> int:
        return sum(e.kept_frames for e in self.audio_entries)

    @property
    def effective_audio_keep_ratio(self) -> float:
        total = self.total_audio_frames
        return 1.0 if total == 0 else float(self.kept_audio_frames) / float(total)

    @property
    def cond_plan_hash(self) -> int:
        text_b64: str | None = None
        if self.text_orig_len is not None and self.text_keep_mask is not None:
            text_b64 = pack_keep_mask_b64(self.text_keep_mask, max_tokens=MAX_TEXT_KEEP_TOKENS)
        return compute_cond_plan_hash(
            entries=self.entries,
            audio_entries=self.audio_entries,
            text_orig_len=self.text_orig_len,
            text_keep_mask_b64=text_b64,
            already_compacted=self.already_compacted,
            schedule=self.schedule,
        )

    def text_keep_plan_wire_dict(self) -> dict[str, Any] | None:
        if self.text_orig_len is None or self.text_keep_mask is None:
            return None
        return {
            "orig_len": int(self.text_orig_len),
            "keep_mask_b64": pack_keep_mask_b64(self.text_keep_mask, max_tokens=MAX_TEXT_KEEP_TOKENS),
            "already_compacted": bool(self.already_compacted),
        }

    def step_ref_keep_masks_wire(self, num_refs: int | None = None) -> list[dict[str, Any] | None]:
        """Build the wire ``step_ref_keep_masks`` list of length ``num_refs``."""
        if num_refs is None:
            if not self.entries:
                return []
            eff_n = max(e.cond_index for e in self.entries) + 1
        else:
            eff_n = _require_int(num_refs, "num_refs", min_val=0, max_val=MAX_STEP_REFS)
        if eff_n > MAX_STEP_REFS:
            raise ValueError(f"step_ref_keep_masks length ({eff_n}) exceeds MAX_STEP_REFS ({MAX_STEP_REFS})")
        slots: list[dict[str, Any] | None] = [None] * eff_n
        for ent in self.entries:
            if ent.cond_index >= eff_n:
                raise ValueError(
                    f"ConditionKeepPlan entry cond_index={ent.cond_index} out of bounds for num_refs={eff_n}"
                )
            slots[ent.cond_index] = ent.to_step_ref_wire_dict()
        return slots

    def apply_to_av_conds(self, av_conds: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        """Return a shallow copy of ``av_conds`` with visual/audio keep masks attached to matching entries."""
        by_idx = {e.cond_index: e for e in self.entries}
        audio_by_idx = {e.cond_index: e for e in self.audio_entries}
        out = [dict(rec) for rec in av_conds]
        for idx, ent in by_idx.items():
            if idx >= len(out):
                raise ValueError(
                    f"ConditionKeepPlan cond_index={idx} out of bounds for av_conds length {len(out)}"
                )
            if out[idx].get("kind") == "audio":
                raise ValueError(
                    f"ConditionKeepPlan cannot attach keep_mask_b64 to audio entry at index {idx}"
                )
            out[idx]["keep_mask_b64"] = ent.keep_mask_b64
        for idx, aent in audio_by_idx.items():
            if idx >= len(out):
                raise ValueError(
                    f"ConditionKeepPlan audio cond_index={idx} out of bounds for av_conds length {len(out)}"
                )
            if out[idx].get("kind") not in ("audio", "video_audio"):
                raise ValueError(
                    f"ConditionKeepPlan cannot attach audio_keep_mask_b64 to {out[idx].get('kind')!r} entry at index {idx}"
                )
            out[idx]["audio_keep_mask_b64"] = aent.audio_keep_mask_b64
        return out

    def to_wire_dict(
        self,
        *,
        style: Literal["step_refs", "av_conds"] = "step_refs",
        av_conds: Sequence[Mapping[str, Any]] | None = None,
        num_refs: int | None = None,
    ) -> dict[str, Any]:
        """Serialize active plan fields into native session ``options_json`` wire format."""
        out: dict[str, Any] = {}
        if style == "av_conds":
            if av_conds is None:
                raise ValueError(
                    "ConditionKeepPlan.to_wire_dict(style='av_conds') requires an 'av_conds' sequence"
                )
            out["av_conds"] = self.apply_to_av_conds(av_conds)
        elif style == "step_refs":
            if av_conds is not None:
                out["av_conds"] = self.apply_to_av_conds(av_conds)
            else:
                if self.audio_entries:
                    raise ValueError(
                        "ConditionKeepPlan with audio_entries requires style='av_conds' or an 'av_conds' sequence"
                    )
                if self.entries:
                    out["step_ref_keep_masks"] = self.step_ref_keep_masks_wire(num_refs=num_refs)
        else:
            raise ValueError(f"Unsupported wire style {style!r}; expected 'step_refs' or 'av_conds'")

        tkp = self.text_keep_plan_wire_dict()
        if tkp is not None:
            out["text_keep_plan"] = tkp

        has_active_selection = bool(self.entries) or bool(self.audio_entries) or (tkp is not None)
        if has_active_selection or self.schedule.mode != "static" or self.schedule.dense_tail_steps > 0:
            out["cond_select_schedule"] = self.schedule.to_wire_dict()
        return out


@runtime_checkable
class ConditionMaskProvider(Protocol):
    """Protocol for pluggable host-side condition mask providers."""

    name: str

    def compute_entry(
        self,
        pixels: Any,
        *,
        cond_index: int,
        orig_grid: tuple[int, int, int],
        config: ConditionSelectConfig,
        is_video: bool = False,
        temporal_grid: tuple[int, int | None] | None = None,
    ) -> CondKeepEntry: ...

    def compute_plan(
        self,
        items: Sequence[Mapping[str, Any]],
        *,
        config: ConditionSelectConfig,
    ) -> ConditionKeepPlan: ...


__all__ = [
    "NATIVE_MB_ALGO_VERSION",
    "NATIVE_AUDIO_ALGO_VERSION",
    "DEFAULT_REFS_SPEEDUP_TAU_M",
    "DEFAULT_REFS_SPEEDUP_TAU_R",
    "DEFAULT_AUDIO_TAU_R",
    "DEFAULT_AUDIO_MAX_DROP_RATIO",
    "DEFAULT_AUDIO_SILENCE_DB_FLOOR",
    "DEFAULT_AUDIO_SILENCE_DB_MARGIN",
    "DEFAULT_AUDIO_BOUNDARY_PAD",
    "DEFAULT_AUDIO_ANCHOR_STRIDE",
    "DEFAULT_AUDIO_MIN_KEEP_FRAMES",
    "TERMINAL_SIGMA_EPS",
    "MAX_COND_KEEP_TOKENS",
    "MAX_TEXT_KEEP_TOKENS",
    "MAX_STEP_REF_MASK_TOKENS",
    "MAX_STEP_REFS",
    "MAX_DENSE_TAIL_STEPS",
    "MAX_TARGET_DROP_RATIO",
    "MAX_AUDIO_DROP_RATIO",
    "MIN_KEEP_RATIO",
    "VALID_PROVIDERS",
    "VALID_MODES",
    "VALID_SCHEDULE_MODES",
    "WIRE_SCHEDULE_MODES",
    "expected_b64_length",
    "pack_keep_mask_b64",
    "unpack_keep_mask_b64",
    "rescale_thresholds",
    "project_contiguous_ranges",
    "compute_cond_plan_hash",
    "resolve_refs_speedup_schedule",
    "build_refs_speedup_config",
    "ConditionSelectionSchedule",
    "AudioSelectConfig",
    "ConditionSelectConfig",
    "CondKeepEntry",
    "AudioCondKeepEntry",
    "ConditionKeepPlan",
    "ConditionMaskProvider",
]
