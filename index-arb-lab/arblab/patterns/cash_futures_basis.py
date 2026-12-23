"""Pattern 1: cash and carry basis between the front index future and the index ETF.

This module also hosts the small causal helpers shared by the carry and statarb patterns
(hysteresis_state, dt_years, cash_carry, fut_returns, etf_returns). They are plain functions, so the
registry ignores them.

Funding convention (all cash-versus-future patterns): a future return already embeds carry, so a cash leg
booked against it must be a FUNDED EXCESS return, cash return minus rate * dt (a short cash leg earns the
rate on its proceeds). The benchmark rate is therefore counted exactly once, in gross; the cost model only
adds the financing SPREAD over that rate and the borrow fee.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..types import INDEX_KEY, MarketData, PatternOutput
from ..utils import held, rolling_z, traded
from .base import Pattern


def hysteresis_state(z, entry: float, exit: float):
    """Causal two-sided no-trade band on a z-score (Series or DataFrame, same shape returned).

    Returns +1 once z > entry and until z < exit, -1 once z < -entry and until z > -exit, else 0.
    NaN z counts as 0 (flat). Requires 0 <= exit <= entry, so the two latches are mutually exclusive.
    The state at row t depends on z rows <= t only.
    """
    if not 0.0 <= exit <= entry:
        raise ValueError("need 0 <= exit <= entry")
    zz = z.fillna(0.0)

    def _latch(x):
        ev = (x * np.nan).mask(x > entry, 1.0).mask(x < exit, 0.0)
        return ev.ffill().fillna(0.0)

    return _latch(zz) - _latch(-zz)


def dt_years(dates: pd.DatetimeIndex) -> pd.Series:
    """Calendar-day gap between row t-1 and row t, in years (ACT/365). First row is 0."""
    d = pd.Series(dates, index=dates).diff().dt.days.fillna(0.0)
    return d / 365.0


def cash_carry(md: MarketData) -> pd.Series:
    """Benchmark financing cost of 1.0 of cash notional held over (t-1 -> t): rate_{t-1} * dt (ACT/365).
    Subtract it from a long cash return (add it for a short) to get the funded excess return. First row 0."""
    return (md.rate.shift(1) * dt_years(md.dates)).fillna(0.0)


def fut_returns(md: MarketData) -> pd.Series:
    """Simple daily return of the front future, with roll days patched.

    On a roll day (fut_dte increases versus the prior row) the raw price change compares two different
    contracts and is not a tradable return. APPROXIMATION: on those days the return is replaced by the
    fair-value return of a held contract, index return minus (rate - div) * dt, i.e. zero basis change
    is assumed across the roll. Uses rows t-1 and t only. First row is NaN.
    """
    raw = md.fut_price.pct_change()
    roll = md.fut_dte.diff() > 0
    carry = (md.rate.shift(1) - md.index_div_yield.shift(1)) * dt_years(md.dates)
    proxy = md.index_level.pct_change() - carry
    return raw.where(~roll, proxy)


def etf_returns(md: MarketData, fund_cash_leg: bool) -> pd.Series:
    """Simple daily ETF price return. With fund_cash_leg the return is turned into a funded excess
    return, ret + (div - rate) * dt using row t-1 yields, which is what a future on the same index
    earns at fair value. APPROXIMATION: assumes etf_price is a price-return series that accrues the
    index dividend yield continuously, ignores the ETF fee and margin interest. When the panel says the
    ETF series is dividend adjusted (meta['etf_price_adjusted'], the live panels), the dividend is
    already in the return and only the rate is subtracted."""
    r = md.etf_price.pct_change()
    if fund_cash_leg:
        div = 0.0 if md.meta.get("etf_price_adjusted") else md.index_div_yield.shift(1)
        r = r + (div - md.rate.shift(1)) * dt_years(md.dates)
    return r


def index_frame(s: pd.Series) -> pd.DataFrame:
    """Series -> one-column frame keyed INDEX_KEY, NaN filled with 0."""
    return s.fillna(0.0).astype(float).to_frame(INDEX_KEY)


class CashFuturesBasis(Pattern):
    """Future versus ETF convergence trade on the carry-adjusted basis.

    Mispricing m_t = ln(fut_t) - ln(index_t) - (rate_t - div_t) * dte_t / 365 (log units, dimensionless).
    z_t = (m_t - trailing mean) / trailing std over `window` rows ending at t. De-meaning absorbs a
    constant dividend-yield or rate error. Band: z > entry -> short future, long ETF; z < -entry ->
    long future, short ETF; flat once |z| < exit.

    Execution lag: the mispricing is built from the same future and index prints the trade would fill
    at, so iid quote noise at row t would be both the signal and the fill. With exec_lag = 1 (default)
    the decision made on row t-1 quotes is executed at the close of row t: everything this pattern
    reports at row t (signal, position, turnover) is that executed position. exec_lag = 0 is the
    same-print version, kept as a diagnostic only.

    Sizing: 1.0 notional in each leg per unit capital when on (2.0 gross, market neutral).
    gross_t = pos_{t-1} * (ret_fut_t - ret_etf_t), pos = +1 meaning long future and short ETF.
    The ETF leg is booked as a funded excess return (fund_cash_leg=True, default; see etf_returns and
    the module docstring), so a position at fair value earns zero. fund_cash_leg=False books the raw
    ETF price return, which leaves a phantom drift of (rate - div) * dt: a diagnostic, not a PnL.
    Short ETF positions are reported in short_stock so the cost model charges borrow on them.
    Roll days use fut_returns() (see its docstring).
    """

    name = "cash_futures_basis"
    family = "carry"
    legs = ("future", "etf")
    requires = ()
    thesis = ("The front future deviates from index spot plus carry because of futures-specific flow; "
              "arbitrage capital pulls the carry-adjusted basis back to its recent mean.")
    failure_mode = ("Funding stress or a dividend surprise shifts fair value persistently, so the basis "
                    "does not revert inside the holding window; ETF premium noise swamps the edge.")

    @classmethod
    def default_params(cls) -> dict:
        return {"window": 60, "entry": 1.5, "exit": 0.5, "fund_cash_leg": True, "exec_lag": 1}

    @classmethod
    def param_grid(cls) -> list[dict]:
        base = cls.default_params()
        return [
            base,
            {**base, "window": 20, "entry": 1.5, "exit": 0.5},
            {**base, "window": 120, "entry": 1.5, "exit": 0.5},
            {**base, "window": 60, "entry": 2.0, "exit": 0.5},
            {**base, "window": 60, "entry": 1.0, "exit": 0.0},
        ]

    def mispricing(self, md: MarketData) -> pd.Series:
        """Carry-adjusted log basis m_t, known at close t."""
        carry = (md.rate - md.index_div_yield) * md.fut_dte / 365.0
        return np.log(md.fut_price) - np.log(md.index_level) - carry

    def run(self, md: MarketData) -> PatternOutput:
        p = self.params
        z = rolling_z(self.mispricing(md), int(p["window"])).shift(int(p["exec_lag"]))
        state = hysteresis_state(z, float(p["entry"]), float(p["exit"]))
        pos = -state  # +1 = long future, short ETF
        spread_ret = fut_returns(md) - etf_returns(md, bool(p["fund_cash_leg"]))
        gross = held(pos) * spread_ret
        trd = index_frame(traded(pos))
        signal = pos * z.abs().fillna(0.0)
        return PatternOutput(
            pattern=self.name,
            gross=index_frame(gross),
            turnover={"future": trd, "etf": trd.copy()},
            signal=index_frame(signal),
            short_stock=index_frame(held(pos.clip(lower=0.0))),      # pos +1 is short the ETF
            params=dict(p),
            meta={"notional_per_leg": 1.0, "position": index_frame(pos), "z": index_frame(z),
                  "exposure": {"etf": index_frame(pos.abs()), "future": index_frame(pos.abs())}},
        )
