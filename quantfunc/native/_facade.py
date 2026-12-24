"""Zero-state backward-compatible module facade for decomposed SDK monoliths (L0).

Pure stdlib (types + collections.abc + sys) with zero torch/CUDA dependencies.
Ensures unittest.mock.patch(..., create=True), pytest.MonkeyPatch, delattr,
exec(..., mod.__dict__), dict(mod.__dict__), and 100+ repeated attribute swaps
proxy cleanly to owning submodules with zero stale shadows and zero memory leaks.
"""

from __future__ import annotations

import sys
import types
from collections.abc import Mapping
from typing import Any

_INTERNAL_KEYS: frozenset[str] = frozenset(
    {
        "__qf_facade_owners__",
        "__qf_facade_default_owner__",
        "__qf_facade_dict_view__",
        "__name__",
        "__doc__",
        "__package__",
        "__loader__",
        "__spec__",
        "__path__",
        "__file__",
        "__cached__",
        "__builtins__",
        "__annotations__",
        "__all__",
    }
)


class _FacadeDictView(dict):
    """Zero-state live dict subclass proxying module __dict__ directly to owning submodules."""

    def __init__(
        self,
        raw_dict: dict[str, Any],
        owners: dict[str, types.ModuleType],
        default_owner: types.ModuleType | None,
    ) -> None:
        super().__init__()
        self._raw = raw_dict
        self._owners = owners
        self._default = default_owner
        self._dynamic_keys: set[str] = set()
        self._sync_internal_keys_only()

    def _sync_internal_keys_only(self) -> None:
        super().clear()
        for k in _INTERNAL_KEYS:
            if not k.startswith("__qf_facade_") and k in self._raw:
                super().__setitem__(k, self._raw[k])

    def _owner_for(self, key: str) -> types.ModuleType | None:
        if key in _INTERNAL_KEYS:
            return None
        owner = self._owners.get(key)
        if owner is not None:
            return owner
        if self._default is not None and hasattr(self._default, key):
            return self._default
        return None

    def _merged(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            k: v for k, v in self._raw.items() if not k.startswith("__qf_facade_")
        }
        if self._default is not None:
            out.update(
                {k: v for k, v in self._default.__dict__.items() if not k.startswith("__")}
            )
        for sym, owner in self._owners.items():
            if hasattr(owner, sym):
                out[sym] = getattr(owner, sym)
        return out

    def _sync_snapshot_for_c_exec(self) -> None:
        super().clear()
        super().update(self._merged())

    def __getitem__(self, key: str) -> Any:
        if key in _INTERNAL_KEYS:
            return self._raw[key]
        owner = self._owner_for(key)
        if owner is not None and hasattr(owner, key):
            return getattr(owner, key)
        if key in self._raw:
            return self._raw[key]
        raise KeyError(key)

    def __setitem__(self, key: str, value: Any) -> None:
        self._sync_internal_keys_only()
        if key in _INTERNAL_KEYS:
            self._raw[key] = value
            if not key.startswith("__qf_facade_"):
                super().__setitem__(key, value)
            return
        owner = self._owners.get(key) or self._default
        if owner is not None:
            if key not in self._owners:
                self._dynamic_keys.add(key)
            self._owners[key] = owner
            setattr(owner, key, value)
            self._raw.pop(key, None)
            return
        self._raw[key] = value

    def __delitem__(self, key: str) -> None:
        self._sync_internal_keys_only()
        if key in _INTERNAL_KEYS:
            del self._raw[key]
            super().pop(key, None)
            return
        owner = self._owner_for(key)
        if owner is not None and hasattr(owner, key):
            delattr(owner, key)
            if key in self._dynamic_keys:
                self._dynamic_keys.discard(key)
                self._owners.pop(key, None)
            return
        if key in self._raw:
            del self._raw[key]
            return
        raise KeyError(key)

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        if key in _INTERNAL_KEYS:
            return key in self._raw
        owner = self._owner_for(key)
        return (owner is not None and hasattr(owner, key)) or (key in self._raw)

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self[key]
        except KeyError:
            return default

    def keys(self):  # type: ignore[override]
        return self._merged().keys()

    def items(self):  # type: ignore[override]
        return self._merged().items()

    def values(self):  # type: ignore[override]
        return self._merged().values()

    def __iter__(self):
        return iter(self._merged())

    def __len__(self) -> int:
        return len(self._merged())

    def copy(self) -> dict[str, Any]:
        return self._merged()

    def pop(self, key: str, *default: Any) -> Any:
        if len(default) > 1:
            raise TypeError(f"pop expected at most 2 arguments, got {1 + len(default)}")
        try:
            val = self[key]
        except KeyError:
            if default:
                return default[0]
            raise
        del self[key]
        return val

    def setdefault(self, key: str, default: Any = None) -> Any:
        try:
            return self[key]
        except KeyError:
            self[key] = default
            return default

    def update(self, *args: Any, **kwargs: Any) -> None:
        if len(args) > 1:
            raise TypeError(f"update expected at most 1 argument, got {len(args)}")
        if args:
            other = args[0]
            items = other.items() if hasattr(other, "items") else other
            for k, v in items:
                self[k] = v
        for k, v in kwargs.items():
            self[k] = v


class _BackwardCompatFacadeModule(types.ModuleType):
    """Module subclass delegating attribute reads/writes/deletes to owning submodules."""

    def install_routes(
        self,
        symbol_to_owner: Mapping[str, types.ModuleType],
        default_owner: types.ModuleType | None = None,
    ) -> None:
        raw = object.__getattribute__(self, "__dict__")
        owners = dict(symbol_to_owner)
        for k in list(owners.keys()):
            if k not in _INTERNAL_KEYS:
                raw.pop(k, None)
        raw["__qf_facade_owners__"] = owners
        raw["__qf_facade_default_owner__"] = default_owner
        raw["__qf_facade_dict_view__"] = _FacadeDictView(raw, owners, default_owner)

    def __getattribute__(self, name: str) -> Any:
        if name == "__dict__":
            raw = object.__getattribute__(self, "__dict__")
            view = raw.get("__qf_facade_dict_view__")
            if view is not None:
                view._sync_snapshot_for_c_exec()
                return view
            return raw
        return object.__getattribute__(self, name)

    def __getattr__(self, name: str) -> Any:
        raw = object.__getattribute__(self, "__dict__")
        view = raw.get("__qf_facade_dict_view__")
        if view is not None:
            try:
                return view[name]
            except KeyError:
                pass
        default_owner = raw.get("__qf_facade_default_owner__")
        if default_owner is not None:
            sub_getattr = default_owner.__dict__.get("__getattr__")
            if callable(sub_getattr):
                return sub_getattr(name)
        raise AttributeError(f"module {self.__name__!r} has no attribute {name!r}")

    def __setattr__(self, name: str, value: Any) -> None:
        raw = object.__getattribute__(self, "__dict__")
        if name == "__spec__" and value is not raw.get("__spec__"):
            # CPython importlib.reload() sets __spec__ in _init_module_attrs strictly BEFORE
            # SourceFileLoader.exec_module reads mod.__dict__. Detach the facade cleanly so
            # reloaded top-level statements execute into raw __dict__ with ZERO default_owner pollution;
            # the reloaded facade's trailing install_facade(...) cleanly re-attaches routing.
            raw.pop("__qf_facade_dict_view__", None)
            object.__setattr__(self, "__class__", types.ModuleType)
            raw["__spec__"] = value
            return
        if name in _INTERNAL_KEYS:
            object.__setattr__(self, name, value)
            return
        view = raw.get("__qf_facade_dict_view__")
        if view is not None:
            view[name] = value
            return
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        view = object.__getattribute__(self, "__dict__").get("__qf_facade_dict_view__")
        if view is not None:
            try:
                del view[name]
                return
            except KeyError as exc:
                raise AttributeError(name) from exc
        object.__delattr__(self, name)

    def __dir__(self) -> list[str]:
        raw = object.__getattribute__(self, "__dict__")
        view = raw.get("__qf_facade_dict_view__")
        return sorted(view.keys()) if view is not None else sorted(raw.keys())


def build_symbol_owner_map(
    *submodules: types.ModuleType,
    extra: Mapping[str, types.ModuleType] | None = None,
) -> dict[str, types.ModuleType]:
    """Build symbol -> owner mapping from submodules (later modules override earlier ones)."""
    owners: dict[str, types.ModuleType] = {}
    for sub in submodules:
        for name in sub.__dict__:
            if name in _INTERNAL_KEYS:
                continue
            if name.startswith("__") and name.endswith("__"):
                continue
            owners[name] = sub
    if extra:
        owners.update(extra)
    return owners


def install_facade(
    module_name: str,
    symbol_to_owner: Mapping[str, types.ModuleType],
    default_owner: types.ModuleType | None = None,
) -> _BackwardCompatFacadeModule:
    """Upgrade an already-imported module in sys.modules to a zero-shadow facade."""
    mod = sys.modules[module_name]
    mod.__class__ = _BackwardCompatFacadeModule
    assert isinstance(mod, _BackwardCompatFacadeModule)
    mod.install_routes(symbol_to_owner, default_owner=default_owner)
    return mod


__all__ = [
    "_INTERNAL_KEYS",
    "_FacadeDictView",
    "_BackwardCompatFacadeModule",
    "build_symbol_owner_map",
    "install_facade",
]
