"""Pattern 11: earnings_vol_rv. Implied earnings move vs the stock's own realized earnings history."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..types import MarketData, PatternOutput
from ..utils import simple_returns, var_swap_pnl
from .base import Pattern
from .dispersion import _beta_vol, _clean, _days_since, _hedged_var_legs, _state_machine

QUARTER_DAYS = 63  # approx trading days between earnings reports


class EarningsVolRv(Pattern):
    """Sell (buy) stock variance into earnings when the implied earnings move is rich (cheap) versus
    the stock's own past earnings-day moves, hedged with index variance.

    Realized: mean of squared close-to-close returns on PAST earnings rows (expanding, needs
    `min_events`), minus an EW estimate of ordinary daily variance (floored at 25% of the raw mean).
    Implied: base = trailing median iv30 over `base_window`; jump_var = max(iv^2 - base^2, 0) * 30/365
    (approximation: treats all excess 30d variance as one earnings-day jump and ignores the one
    ordinary day it replaces). ratio = sqrt(implied jump_var / realized jump_var).
    Next earnings date is forecast by seasonality: 63 trading rows after the last OBSERVED earnings
    row. Trade window: rows since last earnings in [63 - pre_days, 63 + late_days]. Keep pre_days
    below the 21 day variance tenor, otherwise the run-up itself is traded.
    Position +1 (ratio > rich_ratio, until ratio < rich_exit): short 1.0 vega stock variance, long
    beta_vol vega index variance. Position -1 (ratio < cheap_ratio, until ratio > cheap_exit, and
    only if iv/base - 1 >= min_runup so the market shows it is pricing an event): the mirror image.
    Always flat once the earnings row is observed (rows-since resets to 0, outside the window), so
    the position decided at the prior close is the last one and it earns the earnings-day return.
    Vega 1.0 = 1 vol point is 1% of capital. Variance PnL = utils.var_swap_pnl times vega, with one
    correction on the stock leg: on rows before the report, the constant-maturity proxy accrues the
    event excess (iv^2 - base^2) / 21 per day as carry, which a fixed-expiry position does not earn
    (the event variance stays in the option until the report). That term, max(iv_{t-1}^2 -
    base_{t-1}^2, 0) / 21 / (2 iv_{t-1}), is added back to the long-variance PnL on non-earnings
    rows, so the whole event premium is settled on the earnings row against the realized move and the
    IV crush. Still an approximation: it assumes the excess over base is one event on one day.
    Turnover (option leg) = abs vega changes on both legs plus 1/21 of held vega per day (roll).
    Signal = sign(pos) * |ln(ratio)| / sig_scale while on (sig_scale is a fixed scale, not estimated).
    """

    name = "earnings_vol_rv"
    family = "event"
    legs = ("option",)
    requires = ("iv30", "index_iv30", "earnings")
    thesis = ("Options overprice or underprice the earnings jump relative to what the stock has actually done "
              "on past reports. Trade the implied to realized earnings move ratio, index variance hedged.")
    failure_mode = ("Few past events make the realized estimate noisy. A shifted report date breaks the seasonality "
                    "forecast. One outsized earnings move wipes out many small short-variance gains.")

    @classmethod
    def default_params(cls) -> dict:
        return {"pre_days": 10, "late_days": 5, "min_events": 4, "base_window": 63, "var_hl": 63,
                "rich_ratio": 1.25, "rich_exit": 1.10, "cheap_ratio": 0.80, "cheap_exit": 0.90,
                "min_runup": 0.02, "beta_window": 120, "allow_long": True, "sig_scale": 0.25}

    @classmethod
    def param_grid(cls) -> list[dict]:
        d = cls.default_params()
        return [d,
                {**d, "rich_ratio": 1.5, "rich_exit": 1.25, "cheap_ratio": 0.67, "cheap_exit": 0.8},
                {**d, "pre_days": 5},
                {**d, "min_events": 6},
                {**d, "allow_long": False}]

    def run(self, md: MarketData) -> PatternOutput:
        p = self.params
        iv, iiv = md.iv30, md.index_iv30
        earn = md.earnings.astype(bool)
        ret, iret = simple_returns(md.close), simple_returns(md.index_level)

        r2 = ret.pow(2)
        ev_mean = r2.where(earn).expanding(min_periods=1).mean()              # past earnings rows only
        n_ev = (earn & r2.notna()).cumsum()
        day_var = r2.where(~earn).ewm(halflife=p["var_hl"], min_periods=10).mean()
        real_jump = (ev_mean - day_var.fillna(0.0)).clip(lower=0.25 * ev_mean)
        base = iv.rolling(p["base_window"], min_periods=max(10, p["base_window"] // 2)).median()
        imp_jump = (iv.pow(2) - base.pow(2)).clip(lower=0.0) * 30.0 / 365.0
        ratio = (imp_jump / real_jump.where(real_jump > 0)).pow(0.5).where(n_ev >= p["min_events"])

        dsl = _days_since(earn)
        in_win = (dsl >= QUARTER_DAYS - p["pre_days"]) & (dsl <= QUARTER_DAYS + p["late_days"]) & ratio.notna()
        runup = (iv / base - 1.0) >= p["min_runup"]
        rv, win = ratio.to_numpy(dtype=float), in_win.to_numpy(dtype=bool)
        with np.errstate(invalid="ignore"):
            state = _state_machine(win & (rv > p["rich_ratio"]),
                                   win & (rv < p["cheap_ratio"]) & runup.to_numpy(dtype=bool) & bool(p["allow_long"]),
                                   ~win | ~(rv > p["rich_exit"]),
                                   ~win | ~(rv < p["cheap_exit"]))
        pos = pd.DataFrame(state, index=iv.index, columns=iv.columns)

        beta = _beta_vol(iv, iiv, p["beta_window"])
        k, kb = iv.shift(1), base.shift(1)
        event_carry = ((k.pow(2) - kb.pow(2)).clip(lower=0.0) / 21.0 / (2.0 * k)).where(~earn, 0.0)
        vs = var_swap_pnl(ret, iv) + event_carry.fillna(0.0)
        gross, turn, legs = _hedged_var_legs(-pos, beta, vs, var_swap_pnl(iret, iiv))
        lz = np.log(ratio.clip(lower=1e-3)).abs() / p["sig_scale"]
        signal = _clean(np.sign(pos) * lz.where(pos != 0, 0.0))
        return PatternOutput(pattern=self.name, gross=gross, turnover={"option": turn}, signal=signal,
                             params=dict(p), meta={"ratio": ratio, **legs})
