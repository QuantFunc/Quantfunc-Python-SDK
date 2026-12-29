"""Continuous dimensionless proportional VRAM & Host-RAM co-residency policy (0 hardcoded GB cliffs).

Shared L1 source of truth for Python SDK preload & residency decisions:
- Identical dimensionless ratios to ComfyUI `cuda_warmup.py`:
  `alpha=0.88/0.82`, `alpha_unk=0.50/0.45`, `beta_unk=0.025`, `k_ram=1.25/1.50`, `rho_ram=0.10/0.15`.
- Always deducts `known_active_reserve_bytes + pending_inflight_reserve_bytes` first (including
  when `unknown_next_stage=True`).
- Under WDDM (`sys.platform == "win32"` or `QF_WDDM_SIMULATE=1`), caps free VRAM by
  `min(cuda_free, dxgi_dedicated_avail)` when DXGI telemetry is available.
- Reuses `quantfunc.core.memory._read_host_ram_readonly()` read-only for `effective_available_bytes`.
"""
from __future__ import annotations

from collections.abc import Mapping
import os
import sys
from typing import Any

from quantfunc.core import memory as _qf_mem

_MIB_SHIFT = 20

CO_RES_ALPHA_LINUX: float = 0.88
CO_RES_ALPHA_WDDM: float = 0.82
CO_RES_ALPHA_UNK_LINUX: float = 0.50
CO_RES_ALPHA_UNK_WDDM: float = 0.45
CO_RES_BETA_UNK: float = 0.025
CO_RES_K_RAM_LINUX: float = 1.25
CO_RES_K_RAM_WDDM: float = 1.50
CO_RES_RHO_RAM_LINUX: float = 0.10
CO_RES_RHO_RAM_WDDM: float = 0.15

_TRUTHY_PRELOAD_ENV_VALUES: frozenset[str] = frozenset({"", "auto", "1", "true", "yes", "on"})
_FALSY_ENV_VALUES: frozenset[str] = frozenset({"0", "false", "no", "off"})


def is_wddm_mode() -> bool:
    """Return True on Windows or when `QF_WDDM_SIMULATE` is enabled."""
    wddm_sim = (os.environ.get("QF_WDDM_SIMULATE") or "").strip().lower() in ("1", "true", "yes", "on")
    return sys.platform == "win32" or wddm_sim


def effective_vram_budget_bytes(node_budget_mb: int = 0) -> int:
    """Return strictest positive VRAM budget in bytes across `QF_VRAM_BUDGET_MB` and `node_budget_mb`."""
    pos: list[int] = []
    raw_env = (os.environ.get("QF_VRAM_BUDGET_MB") or "").strip()
    if raw_env:
        try:
            env_mb = int(raw_env)
            if env_mb > 0:
                pos.append(env_mb)
        except ValueError:
            pass
    if isinstance(node_budget_mb, int) and not isinstance(node_budget_mb, bool) and node_budget_mb > 0:
        pos.append(int(node_budget_mb))
    return (min(pos) << _MIB_SHIFT) if pos else 0


def _query_dxgi_dedicated_avail_bytes(dev_id: int, *, lib: Any = None) -> int | None:
    """Read-only DXGI dedicated VRAM availability via #97 when already loaded (never loads DLL)."""
    try:
        target_lib = lib
        if target_lib is None:
            from quantfunc.native import loader as _loader  # noqa: PLC0415

            target_lib = getattr(_loader, "_LIB", None)
            if target_lib is None:
                return None
            has_tel = getattr(_loader, "has_native_vram_telemetry_api", None)
            if callable(has_tel) and not has_tel(target_lib):
                return None
        payload = _qf_mem.get_vram_telemetry(int(dev_id), lib=target_lib)
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(payload, Mapping):
        return None
    devices = payload.get("devices")
    if not isinstance(devices, list):
        return None
    for entry in devices:
        if not isinstance(entry, Mapping):
            continue
        if entry.get("device_id") != int(dev_id):
            continue
        raw_dxgi = entry.get("dxgi_dedicated_avail_bytes")
        if isinstance(raw_dxgi, int) and not isinstance(raw_dxgi, bool) and raw_dxgi >= 0:
            return int(raw_dxgi)
    return None


def query_effective_cuda_vram(
    dev_id: int,
    torch_mod: Any = None,
    *,
    vram_budget_mb: int = 0,
    extra_used_bytes: int = 0,
    dxgi_dedicated_avail_bytes: int | None = None,
    lib: Any = None,
    require_cuda_available: bool = True,
) -> tuple[int, int] | None:
    """Return `(eff_free_bytes, eff_total_bytes)` respecting physical VRAM, WDDM DXGI cap, and logical budget."""
    tmod = torch_mod if torch_mod is not None else sys.modules.get("torch")
    cuda_mod = getattr(tmod, "cuda", None) if tmod is not None else None
    if cuda_mod is None:
        return None
    if require_cuda_available:
        is_avail = getattr(cuda_mod, "is_available", None)
        if callable(is_avail) and not is_avail():
            return None
    mem_fn = getattr(cuda_mod, "mem_get_info", None)
    if not callable(mem_fn):
        return None
    try:
        phys_free, phys_total = mem_fn(int(dev_id))
        phys_free_b = max(0, int(phys_free))
        phys_total_b = max(0, int(phys_total))
    except Exception:  # noqa: BLE001
        return None
    dxgi_cap: int | None = None
    if isinstance(dxgi_dedicated_avail_bytes, int) and not isinstance(dxgi_dedicated_avail_bytes, bool):
        if dxgi_dedicated_avail_bytes >= 0:
            dxgi_cap = int(dxgi_dedicated_avail_bytes)
    elif is_wddm_mode():
        dxgi_cap = _query_dxgi_dedicated_avail_bytes(int(dev_id), lib=lib)
    if dxgi_cap is not None:
        phys_free_b = min(phys_free_b, dxgi_cap)
    extra_b = max(0, int(extra_used_bytes or 0))
    phys_free_adj = max(0, phys_free_b - extra_b)
    eff_budget_b = effective_vram_budget_bytes(vram_budget_mb)
    if eff_budget_b > 0:
        eff_total_b = min(phys_total_b, eff_budget_b)
        used_est = max(0, phys_total_b - phys_free_b) + extra_b
        eff_free_b = min(phys_free_adj, max(0, eff_budget_b - used_est))
    else:
        eff_total_b = phys_total_b
        eff_free_b = phys_free_adj
    return eff_free_b, eff_total_b


def check_host_ram_headroom(
    candidate_bytes: int,
    *,
    is_wddm: bool | None = None,
    min_ram_mult: float = 0.0,
    ram_info: Mapping[str, Any] | None = None,
) -> bool:
    """Proportional host RAM check reusing `quantfunc.core.memory._read_host_ram_readonly()`."""
    if candidate_bytes is None or isinstance(candidate_bytes, bool):
        return False
    cand = int(candidate_bytes)
    if cand < 0:
        return False
    info = ram_info
    if info is None:
        try:
            info = _qf_mem._read_host_ram_readonly()  # noqa: SLF001
        except Exception:  # noqa: BLE001
            return False
    if not isinstance(info, Mapping):
        return False
    eff_ram = info.get("effective_available_bytes")
    if eff_ram is None:
        eff_ram = info.get("available_bytes")
    total_ram = info.get("total_bytes")
    if (
        eff_ram is None
        or isinstance(eff_ram, bool)
        or not isinstance(eff_ram, int)
        or eff_ram < 0
        or total_ram is None
        or isinstance(total_ram, bool)
        or not isinstance(total_ram, int)
        or total_ram <= 0
    ):
        return False
    wddm = is_wddm_mode() if is_wddm is None else bool(is_wddm)
    k_ram = max(float(min_ram_mult or 0.0), CO_RES_K_RAM_WDDM if wddm else CO_RES_K_RAM_LINUX)
    rho_ram = CO_RES_RHO_RAM_WDDM if wddm else CO_RES_RHO_RAM_LINUX
    return bool(eff_ram >= k_ram * cand and (eff_ram - cand) >= rho_ram * total_ram)


def can_admit_co_residency(
    dev_id: int,
    *,
    candidate_bytes: int | None,
    known_active_reserve_bytes: int = 0,
    pending_inflight_reserve_bytes: int = 0,
    next_stage_need_bytes: int | None = 0,
    unknown_next_stage: bool = False,
    candidate_already_resident: bool = False,
    vram_budget_mb: int = 0,
    vram_budget_bytes: int = 0,
    torch_mod: Any = None,
    dxgi_dedicated_avail_bytes: int | None = None,
    check_host_ram: bool | None = None,
    ram_info: Mapping[str, Any] | None = None,
    lib: Any = None,
    require_cuda_available: bool = True,
) -> bool:
    """Dimensionless proportional VRAM & Host-RAM co-residency gate (0 hardcoded GB cliffs)."""
    if candidate_bytes is None or isinstance(candidate_bytes, bool):
        return False
    cand = int(candidate_bytes)
    if cand <= 0:
        return False
    budget_mb_vals: list[int] = []
    if isinstance(vram_budget_mb, int) and not isinstance(vram_budget_mb, bool) and vram_budget_mb > 0:
        budget_mb_vals.append(int(vram_budget_mb))
    if isinstance(vram_budget_bytes, int) and not isinstance(vram_budget_bytes, bool) and vram_budget_bytes > 0:
        budget_mb_vals.append(max(1, int(vram_budget_bytes) >> _MIB_SHIFT))
    node_mb = min(budget_mb_vals) if budget_mb_vals else 0

    qecv_kw: dict[str, Any] = {"vram_budget_mb": node_mb}
    if dxgi_dedicated_avail_bytes is not None:
        qecv_kw["dxgi_dedicated_avail_bytes"] = dxgi_dedicated_avail_bytes
    if lib is not None:
        qecv_kw["lib"] = lib
    if not require_cuda_available:
        qecv_kw["require_cuda_available"] = False
    mem_pair = query_effective_cuda_vram(int(dev_id), torch_mod, **qecv_kw)
    if mem_pair is None:
        return False
    eff_free_b, eff_total_b = mem_pair
    if eff_total_b <= 0 or eff_free_b < 0:
        return False

    wddm = is_wddm_mode()
    alpha = CO_RES_ALPHA_WDDM if wddm else CO_RES_ALPHA_LINUX
    alpha_unk = CO_RES_ALPHA_UNK_WDDM if wddm else CO_RES_ALPHA_UNK_LINUX
    beta_unk = CO_RES_BETA_UNK

    live_used = max(0, eff_total_b - eff_free_b)
    known_active = max(0, int(known_active_reserve_bytes or 0))
    pending_inflight = max(0, int(pending_inflight_reserve_bytes or 0))
    known_reserved = known_active + pending_inflight
    used_plus_known = live_used + known_reserved
    cand_delta = 0 if candidate_already_resident else cand

    if unknown_next_stage or next_stage_need_bytes is None:
        if cand > beta_unk * eff_total_b:
            return False
        if (used_plus_known + cand_delta) > alpha_unk * eff_total_b:
            return False
        if (known_reserved + cand_delta) > alpha_unk * eff_free_b:
            return False
    else:
        if isinstance(next_stage_need_bytes, bool):
            return False
        next_need = max(0, int(next_stage_need_bytes))
        if (used_plus_known + cand_delta + next_need) > alpha * eff_total_b:
            return False
        if (known_reserved + cand_delta + next_need) > alpha * eff_free_b:
            return False

    do_ram_check = check_host_ram if check_host_ram is not None else ((not candidate_already_resident) or wddm)
    if do_ram_check:
        if not check_host_ram_headroom(cand, is_wddm=wddm, ram_info=ram_info):
            return False
    return True


def bg_preload_env_disabled(*, component: str = "upscaler") -> bool:
    """Return True if global `QF_ASYNC_PRELOAD` or component-specific bg preload env var disables preloading."""
    raw_global = (os.environ.get("QF_ASYNC_PRELOAD") or "").strip().lower()
    if raw_global not in _TRUTHY_PRELOAD_ENV_VALUES:
        return True
    env_name = "QF_BG_UPSCALER_PRELOAD" if str(component).strip().lower() == "upscaler" else "QF_BG_DIT_PRELOAD"
    raw_comp = (os.environ.get(env_name) or "").strip().lower()
    return raw_comp not in _TRUTHY_PRELOAD_ENV_VALUES


def is_cuda_graph_capturing_observable(dev_id: int = 0, *, torch_mod: Any = None, lib: Any = None) -> bool:
    """Real observable CUDA graph capture probe using PyTorch stream capture state."""
    del lib
    tmod = torch_mod if torch_mod is not None else sys.modules.get("torch")
    cuda_mod = getattr(tmod, "cuda", None) if tmod is not None else None
    if cuda_mod is not None:
        is_init = getattr(cuda_mod, "is_initialized", None)
        cap_fn = getattr(cuda_mod, "is_current_stream_capturing", None)
        if callable(cap_fn) and (not callable(is_init) or is_init()):
            try:
                dev_ctx = getattr(cuda_mod, "device", None)
                if callable(dev_ctx):
                    with dev_ctx(int(dev_id)):
                        if bool(cap_fn()):
                            return True
                elif bool(cap_fn()):
                    return True
            except Exception:  # noqa: BLE001
                return True
    return False


def should_trigger_stage1_upscaler_preload(
    *,
    step_idx: int,
    total_steps: int,
    graph_mode: str = "auto",
    dev_id: int = 0,
    torch_mod: Any = None,
    lib: Any = None,
) -> bool:
    """Real observable Stage-1 Upscaler async preload gate matching ComfyUI semantics."""
    if bg_preload_env_disabled(component="upscaler"):
        return False
    if is_cuda_graph_capturing_observable(dev_id, torch_mod=torch_mod, lib=lib):
        return False
    gmode = str(graph_mode or "auto").strip().lower()
    if gmode in ("off", "0", "false", "disabled"):
        return int(step_idx) >= 1
    return int(total_steps) >= 4 and int(step_idx) >= 2


def classify_torch_vision_warmup_action(
    vision_cap: Mapping[str, Any] | None,
    *,
    has_caller_deepstack_indexes: bool = False,
) -> str:
    """Strict 3-state `#95` static vision capability classification (`'skip'`, `'run'`, or `'defer'`)."""
    raw_native_env = (os.environ.get("QF_NATIVE_VISION_TOWER") or "").strip().lower()
    if raw_native_env in _FALSY_ENV_VALUES:
        return "run"
    if not isinstance(vision_cap, Mapping):
        return "defer"
    native = vision_cap.get("vision_tower_native_supported", None)
    req_cfg = vision_cap.get("vision_tower_requires_config", None)
    if native is True or (req_cfg is True and bool(has_caller_deepstack_indexes)):
        return "skip"
    if native is False and req_cfg is not True:
        return "run"
    return "defer"


__all__ = [
    "CO_RES_ALPHA_LINUX",
    "CO_RES_ALPHA_WDDM",
    "CO_RES_ALPHA_UNK_LINUX",
    "CO_RES_ALPHA_UNK_WDDM",
    "CO_RES_BETA_UNK",
    "CO_RES_K_RAM_LINUX",
    "CO_RES_K_RAM_WDDM",
    "CO_RES_RHO_RAM_LINUX",
    "CO_RES_RHO_RAM_WDDM",
    "bg_preload_env_disabled",
    "can_admit_co_residency",
    "check_host_ram_headroom",
    "classify_torch_vision_warmup_action",
    "effective_vram_budget_bytes",
    "is_cuda_graph_capturing_observable",
    "is_wddm_mode",
    "query_effective_cuda_vram",
    "should_trigger_stage1_upscaler_preload",
]
