"""Pattern 6: slow names that under-react (or over-react) to the index future."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..types import MarketData, PatternOutput
from ..utils import held, traded
from .base import Pattern
from .cash_futures_basis import cash_carry, fut_returns, hysteresis_state


def lagged_loading(y: pd.DataFrame, f: pd.Series, window: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Trailing OLS of y_t = a + beta * f_t + gamma * f_{t-1} + e_t over `window` rows ending at t.

    Returns (beta, gamma, t_stat_of_gamma), each date x column. Classical (homoskedastic) standard
    error with window - 3 degrees of freedom. NaN until a full window of valid rows exists.
    """
    f1 = f.shift(1)
    f = f.where(f1.notna())
    roll ={"window": window, "min_periods": window}

    def mean(v):
        return v.rolling(**roll).mean()

    m1, m2 = mean(f), mean(f1)
    v11 = mean(f * f) - m1 * m1
    v22 = mean(f1 * f1) - m2 * m2
    c12 = mean(f * f1) - m1 * m2
    yv = y.mask(~f1.notna(), axis=0)  # same sample for every moment
    my = mean(yv)
    c1y = mean(yv.mul(f, axis=0)).sub(my.mul(m1, axis=0))
    c2y = mean(yv.mul(f1, axis=0)).sub(my.mul(m2, axis=0))
    vyy = mean(yv * yv) - my * my
    det = (v11 * v22 - c12 * c12).where(lambda d: d > 1e-20)
    beta = (c1y.mul(v22, axis=0) - c2y.mul(c12, axis=0)).div(det, axis=0)
    gamma = (c2y.mul(v11, axis=0) - c1y.mul(c12, axis=0)).div(det, axis=0)
    resid_var = (vyy - beta * c1y - gamma * c2y).clip(lower=0.0) * window / (window - 3.0)
    se = np.sqrt(resid_var.mul(v11 / (window * det), axis=0))
    return beta, gamma, gamma / se.where(se > 0.0)


class LeadLag(Pattern):
    """Partial-adjustment trade: the future leads, selected stocks follow one day later.

    Trailing regression over `window` rows (see lagged_loading) gives each stock's contemporaneous
    beta and its loading gamma on yesterday's future return. If |t-stat(gamma)_t| > t_min, the
    expected next-day residual is gamma_t * fut_ret_t and the standardized signal is
        z_t = gamma_t * fut_ret_t / (|gamma_t| * sigma_f_t) = sign(gamma_t) * fut_ret_t / sigma_f_t,
    sigma_f = trailing `window` std of future returns; z = 0 when the t-stat gate fails.
    Band on z (entry, exit hysteresis); when on, position_t = sign(z_t) * min(|z_t| / z_full, 1).

    Sizing: up to 1.0 stock notional per unit capital, hedged with -beta_t * position in the future.
    gross_t = pos_{t-1} * (stock_ret_t - rate_{t-1} * dt - beta_{t-1} * fut_ret_t): the stock leg is a
    funded excess return because the future embeds carry (see cash_futures_basis module docstring).
    APPROXIMATION: closes are assumed synchronous and tradable; with stale or non-synchronous closes
    part of the measured lead-lag is not capturable. The two-sided t gate is applied per name per day
    with no multiple-testing correction here; the lab's deflated Sharpe gate handles that.
    """

    name = "lead_lag"
    family = "statarb"
    legs = ("stock", "future")
    requires = ()
    thesis = ("Index futures absorb macro news first; less liquid or less followed constituents adjust "
              "with a lag, so yesterday's future return predicts today's beta-hedged stock return.")
    failure_mode = ("The measured lag is stale-price or bid-ask bounce and vanishes at tradable prices; "
                    "the loading is a multiple-testing artifact or decays once crowded.")

    @classmethod
    def default_params(cls) -> dict:
        return {"window": 120, "t_min": 2.0, "entry": 0.75, "exit": 0.25, "z_full": 2.0}

    @classmethod
    def param_grid(cls) -> list[dict]:
        base = cls.default_params()
        return [
            base,
            {**base, "window": 60},
            {**base, "window": 250},
            {**base, "t_min": 3.0},
            {**base, "entry": 1.25, "exit": 0.5},
        ]

    def run(self, md: MarketData) -> PatternOutput:
        p = self.params
        win = int(p["window"])
        rets = md.close.pct_change()
        fut = fut_returns(md)
        beta, gamma, tstat = lagged_loading(rets, fut, win)
        sigma_f = fut.rolling(win, min_periods=win).std()
        shock = (fut / sigma_f.where(sigma_f > 0.0)).fillna(0.0)
        gate = tstat.abs() > float(p["t_min"])
        z = np.sign(gamma).where(gate, 0.0).fillna(0.0).mul(shock, axis=0)
        state = hysteresis_state(z, float(p["entry"]), float(p["exit"]))
        pos = state * (z.abs() / float(p["z_full"])).clip(upper=1.0)
        beta_f = beta.clip(-1.0, 4.0).fillna(0.0)
        hedged = (rets.fillna(0.0).sub(cash_carry(md), axis=0)
                  - held(beta_f).fillna(0.0).mul(fut.fillna(0.0), axis=0))
        gross = (held(pos) * hedged).fillna(0.0)
        return PatternOutput(
            pattern=self.name,
            gross=gross,
            turnover={"stock": traded(pos), "future": traded(pos * beta_f)},
            signal=state * z.abs(),
            short_stock=held((-pos).clip(lower=0.0)).fillna(0.0),
            params=dict(p),
            meta={"position": pos, "beta": beta, "gamma": gamma, "t_stat": tstat,
                  "exposure": {"stock": pos.abs(), "future": (pos * beta_f).abs()},
                  "frac_gated_on": float(gate.to_numpy().mean()) if gate.size else 0.0},
        )
