"""Pattern 5: Avellaneda-Lee residual reversion with an online hedge ratio."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..types import MarketData, PatternOutput
from ..utils import held, traded
from .base import Pattern
from .cash_futures_basis import cash_carry, etf_returns, hysteresis_state


def ew_beta(y: pd.DataFrame, x: pd.Series, halflife: float) -> pd.DataFrame:
    """Exponentially weighted least-squares slope of each column of y on x (with intercept).

    Closed form of the EW recursive least squares recursion with forgetting factor 0.5 ** (1 / halflife):
    beta_t = EWcov(y, x)_t / EWvar(x)_t using rows <= t.
    """
    kw = {"halflife": halflife, "min_periods": int(max(5, halflife))}
    mx = x.ewm(**kw).mean()
    mxx = (x * x).ewm(**kw).mean()
    my = y.ewm(**kw).mean()
    mxy = y.mul(x, axis=0).ewm(**kw).mean()
    var = (mxx - mx * mx).where(lambda v: v > 1e-14)
    return mxy.sub(my.mul(mx, axis=0)).div(var, axis=0)


def ou_score(cum: pd.DataFrame, window: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Trailing AR(1) fit of a cumulative residual, returned as (s_score, half_life_days).

    Over the last `window` pairs ending at t: X_k = a + b * X_{k-1} + zeta. Then
    m = a / (1 - b), sigma_eq = sqrt(var(zeta) / (1 - b^2)), s_t = (X_t - m) / sigma_eq and
    half_life = ln 2 / (-ln b) rows. Both are NaN unless 0 < b < 1. The fit is invariant to the
    level offset of X, so a global cumulative sum can be used instead of a per-window one.
    APPROXIMATION: OLS b is biased downward in short windows, so half-lives read short.
    """
    x = cum.shift(1)
    roll = {"window": window, "min_periods": window}
    mx, my = x.rolling(**roll).mean(), cum.rolling(**roll).mean()
    vx = (x * x).rolling(**roll).mean() - mx * mx
    vy = (cum * cum).rolling(**roll).mean() - my * my
    cxy = (x * cum).rolling(**roll).mean() - mx * my
    b = (cxy / vx.where(vx > 1e-16)).where(lambda v: (v > 0.0) & (v < 1.0))
    a = my - b * mx
    m = a / (1.0 - b)
    var_zeta = (vy - b * b * vx).clip(lower=0.0)
    sigma_eq = np.sqrt(var_zeta / (1.0 - b * b))
    s = (cum - m) / sigma_eq.where(sigma_eq > 1e-12)
    half_life = np.log(2.0) / (-np.log(b))
    return s, half_life


class ResidualReversion(Pattern):
    """Beta-hedged single-stock residual traded as an OU process.

    beta_t: EW recursive least squares slope of stock return on ETF return (halflife `beta_halflife`).
    Residual eps_t = stock_ret_t - beta_{t-1} * etf_ret_t (the realized hedged return, lagged beta).
    X = cumulative eps; trailing AR(1) fit over `window` rows gives the s-score and half-life
    (see ou_score). A name is tradable at close t only if hl_min <= half_life_t <= hl_max; otherwise
    its score is set to 0, which closes any open position.
    Band: s < -entry -> long residual (long stock, short beta ETF); s > entry -> short residual;
    flat once |s| < exit.

    Sizing: 1.0 stock notional per unit capital when on, ETF hedge of beta_t notional.
    gross_t = pos_{t-1} * [(stock_ret_t - rate_{t-1} dt) - beta_{t-1} * (etf_ret_t + (div - rate)_{t-1} dt)]:
    both cash legs are funded excess returns (the short ETF hedge pays the dividend and earns the rate),
    so a position with beta 1 in a market at fair value earns zero. The s-score is built from the raw
    residual. The short side of either leg (stock, or the ETF hedge of a long stock) is in short_stock.
    APPROXIMATION: the ETF contains the stock, so beta is slightly inflated for heavyweights; no
    drift correction of the s-score (the Avellaneda-Lee modified score) is applied.
    """

    name = "residual_reversion"
    family = "statarb"
    legs = ("stock", "etf")
    requires = ()
    thesis = ("After removing index beta, the stock's cumulative residual behaves like an OU process "
              "driven by liquidity shocks; extreme s-scores decay at the fitted mean-reversion speed.")
    failure_mode = ("The residual move is information (earnings, M and A, guidance), not liquidity, so "
                    "it trends; mean-reversion speed collapses in momentum or crisis regimes.")

    @classmethod
    def default_params(cls) -> dict:
        return {"beta_halflife": 60, "window": 60, "entry": 1.25, "exit": 0.5,
                "hl_min": 1.0, "hl_max": 30.0}

    @classmethod
    def param_grid(cls) -> list[dict]:
        base = cls.default_params()
        return [
            base,
            {**base, "window": 40},
            {**base, "window": 90},
            {**base, "entry": 1.75, "exit": 0.5},
            {**base, "entry": 1.25, "exit": 0.0, "hl_max": 15.0},
        ]

    def run(self, md: MarketData) -> PatternOutput:
        p = self.params
        rets = md.close.pct_change()
        etf = md.etf_price.pct_change()
        beta = ew_beta(rets, etf, float(p["beta_halflife"])).clip(-1.0, 4.0)
        eps = rets - held(beta).mul(etf, axis=0)
        s, hl = ou_score(eps.cumsum(), int(p["window"]))
        ok = (hl >= float(p["hl_min"])) & (hl <= float(p["hl_max"]))
        s_eff = s.where(ok, 0.0).fillna(0.0)
        state = hysteresis_state(s_eff, float(p["entry"]), float(p["exit"]))
        pos = -state  # +1 = long stock, short beta ETF
        beta_f = beta.fillna(0.0)
        funded = (rets.sub(cash_carry(md), axis=0) - held(beta).mul(etf_returns(md, True), axis=0))
        gross = (held(pos) * funded).fillna(0.0)
        short = (-pos).clip(lower=0.0) + (pos * beta_f).clip(lower=0.0)   # short stock + short ETF hedge
        return PatternOutput(
            pattern=self.name,
            gross=gross,
            turnover={"stock": traded(pos), "etf": traded(pos * beta_f)},
            signal=pos * s_eff.abs(),
            short_stock=held(short).fillna(0.0),
            params=dict(p),
            meta={"position": pos, "beta": beta, "s_score": s, "half_life": hl,
                  "exposure": {"stock": pos.abs(), "etf": (pos * beta_f).abs()},
                  "frac_tradable": float(ok.to_numpy().mean()) if ok.size else 0.0},
        )
