"""Pattern registry: every Pattern subclass in a module of this package is discovered automatically."""
from __future__ import annotations

import importlib
import pkgutil

from .base import Pattern


def registry() -> dict[str, type[Pattern]]:
    out: dict[str, type[Pattern]] = {}
    for m in pkgutil.iter_modules(__path__):
        if m.name == "base":
            continue
        mod = importlib.import_module(f"{__name__}.{m.name}")
        for obj in vars(mod).values():
            if isinstance(obj, type) and issubclass(obj, Pattern) and obj is not Pattern and obj.name:
                out[obj.name] = obj
    return dict(sorted(out.items()))
