"""Shared data contracts. Every module builds against these. Do not change field names.

Timing convention (hard rule): everything stored at row t is known at the CLOSE of day t.
A position decided from row t earns the return from t to t+1, never earlier.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from typing import Optional

import numpy as np
import pandas as pd

LEG_CLASSES = ("stock", "etf", "future", "option")
INDEX_KEY = "INDEX"  # column key for index-level (non single-name) candidates


@dataclass
class MarketData:
    """Daily panel. DataFrames are date x ticker, Series are indexed by date."""

    dates: pd.DatetimeIndex
    close: pd.DataFrame                  # total-return adjusted stock closes
    dollar_volume: pd.DataFrame          # daily traded dollars per stock
    index_level: pd.Series               # cash index (price index consistent with weights)
    index_weights: pd.DataFrame          # constituent weights, each row sums to ~1
    etf_price: pd.Series                 # ETF close
    etf_nav: pd.Series                   # ETF NAV per share, same day
    fut_price: pd.Series                 # front index future close
    fut_dte: pd.Series                   # calendar days to front-future expiry
    rate: pd.Series                      # annualized continuously compounded financing rate
    index_div_yield: pd.Series           # annualized continuous index dividend yield
    # ---- optional layers (None when the data source lacks them) ----
    iv30: Optional[pd.DataFrame] = None          # ATM 30-calendar-day implied vol per stock (decimal, 0.25 = 25%)
    index_iv30: Optional[pd.Series] = None       # ATM 30d implied vol of the index
    skew25: Optional[pd.DataFrame] = None        # IV(25-delta put) - IV(25-delta call), 30d, per stock
    index_skew25: Optional[pd.Series] = None
    implied_fwd_gap: Optional[pd.DataFrame] = None  # annualized (option-implied 30d forward / carry forward - 1);
                                                    # negative = options imply extra borrow cost
    borrow_fee: Optional[pd.DataFrame] = None    # annualized stock borrow fee (decimal)
    earnings: Optional[pd.DataFrame] = None      # bool, True on the first session that trades on the earnings news
    index_events: Optional[pd.DataFrame] = None  # columns: ticker, announce_date, effective_date, kind('add'|'delete'),
                                                 # demand_adv (index-fund demand in multiples of ADV, signed)
    sector: Optional[pd.Series] = None           # ticker -> sector label
    meta: dict = field(default_factory=dict)

    _PANEL = ("close", "dollar_volume", "index_level", "index_weights", "etf_price", "etf_nav", "fut_price",
              "fut_dte", "rate", "index_div_yield", "iv30", "index_iv30", "skew25", "index_skew25",
              "implied_fwd_gap", "borrow_fee", "earnings")

    @property
    def tickers(self) -> list[str]:
        return list(self.close.columns)

    def has(self, *names: str) -> bool:
        return all(getattr(self, n, None) is not None for n in names)

    def upto(self, t) -> "MarketData":
        """Copy truncated to rows with date <= t (t = Timestamp or integer position).
        Index events are kept only if announced on or before t. Used by lookahead tests."""
        if isinstance(t, (int, np.integer)):
            t = self.dates[int(t)]
        t = pd.Timestamp(t)
        kw = {}
        for name in self._PANEL:
            v = getattr(self, name)
            kw[name] = None if v is None else v.loc[:t].copy()
        ev = self.index_events
        if ev is not None:
            ev = ev[pd.to_datetime(ev["announce_date"]) <= t].copy()
        return replace(self, dates=self.dates[self.dates <= t], index_events=ev, **kw)

    def validate(self) -> None:
        n = len(self.dates)
        assert self.dates.is_monotonic_increasing and self.dates.is_unique
        for name in self._PANEL:
            v = getattr(self, name)
            if v is None:
                continue
            assert len(v) == n and v.index.equals(self.dates), f"{name}: index mismatch"
        assert list(self.index_weights.columns) == self.tickers, "weights columns must equal close columns"


@dataclass
class PatternOutput:
    """Result of running one pattern over a MarketData panel.

    gross[t, key]    : gross return realized over (t-1 -> t), per unit of capital allocated to `key`,
                       from positions that were decided using data up to close t-1 at the latest.
    turnover[leg]    : date x key, notional traded on day t per unit capital, for leg in LEG_CLASSES.
                       For 'option' the unit is VEGA traded: PnL per 1.00 change in implied vol, per unit capital.
    short_stock      : date x key, short stock notional held over (t-1 -> t) per unit capital (for borrow cost).
    signal[t, key]   : standardized edge estimate known at close t (sign = direction, 0 = flat). Used by the scan.
    Keys are tickers, or INDEX_KEY for index-level trades. Missing leg classes mean zero turnover.

    meta keys the engine reads (all optional, date x key frames per unit capital):
      'exposure'              : {leg: notional (vega for options) carried out of each close}, legs from
                                LEG_CLASSES plus 'option_index'. Gives the exact holdings for financing
                                and futures roll, tells the backtest which keys hold a position, and
                                prices what a book trades when it is liquidated or established.
      'option_index_turnover' : the part of turnover['option'] that is INDEX option vega (costed at the
                                index option spread and vega ADV; the rest is single-name vega).
      'capacity_turnover'     : {leg: binding per-instrument turnover} when a key aggregates several
                                instruments (for example the largest single-name vega of a basket).
      'held_cash', 'held_future' : explicit notionals held over (t-1 -> t), overriding 'exposure'.
    """

    pattern: str
    gross: pd.DataFrame
    turnover: dict[str, pd.DataFrame]
    signal: pd.DataFrame
    short_stock: Optional[pd.DataFrame] = None
    params: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)


@dataclass
class Candidate:
    """One ranked (ticker, pattern) opportunity produced by the scan."""

    rank: int
    key: str
    pattern: str
    score: float
    direction: int                 # +1 / -1 / 0 from the latest signal
    signal_z: float
    exp_net_bps_day: float         # shrunk expected net return, bps of allocated capital per day
    net_sharpe: float
    psr: float                     # probabilistic Sharpe ratio vs 0
    dsr: float                     # deflated Sharpe ratio (trial-count adjusted)
    capacity_usd: float
    n_obs: int
    rationale: str = ""
    extra: dict = field(default_factory=dict)
