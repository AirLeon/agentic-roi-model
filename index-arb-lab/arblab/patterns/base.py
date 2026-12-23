"""Pattern contract. One subclass per trade structure, one module per pattern (auto-discovered)."""
from __future__ import annotations

from abc import ABC, abstractmethod

from ..types import MarketData, PatternOutput


class Pattern(ABC):
    name: str = ""                  # unique snake_case id, equals the module name
    family: str = ""                # 'carry' | 'statarb' | 'event' | 'vol'
    legs: tuple[str, ...] = ()      # subset of types.LEG_CLASSES
    requires: tuple[str, ...] = ()  # OPTIONAL MarketData fields this pattern needs (e.g. 'iv30', 'index_iv30')
    thesis: str = ""
    failure_mode: str = ""

    def __init__(self, **params):
        self.params = {**self.default_params(), **params}

    @classmethod
    def default_params(cls) -> dict:
        return {}

    @classmethod
    def param_grid(cls) -> list[dict]:
        """Small grid of alternative parameter dicts for walk-forward tuning. Every entry counts as a trial."""
        return [cls.default_params()]

    def available(self, md: MarketData) -> bool:
        return md.has(*self.requires)

    @abstractmethod
    def run(self, md: MarketData) -> PatternOutput:
        """Must be causal: output rows <= t may depend only on md rows <= t (truncation invariance).
        Must return frames indexed by md.dates. Never fit on the full sample."""
