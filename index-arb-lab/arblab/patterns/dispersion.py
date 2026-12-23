"""Pattern 7: dispersion. Short index variance vs long single-name variance when implied correlation is rich.

This module also hosts the private helpers shared by the volatility patterns (state machine, implied
correlation, vol beta, hedged variance legs). They are all causal: row t uses rows <= t only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..types import MarketData, PatternOutput
from ..utils import TRADING_DAYS, held, rolling_z, simple_returns, traded, var_swap_pnl
from .base import Pattern

ROLL_FRACTION = 1.0 / 21.0  # share of held constant-maturity vega re-traded per day to keep the tenor
QUARTER_DAYS = 63            # approx trading rows between earnings reports
TENOR_DAYS = 21              # trading rows covered by the 30 calendar day implied vol


# --------------------------------------------------------------------------- shared private helpers
def _state_machine(enter_pos: np.ndarray, enter_neg: np.ndarray,
                   exit_pos: np.ndarray, exit_neg: np.ndarray) -> np.ndarray:
    """Causal hysteresis state machine on (T x K) boolean arrays, state in {-1, 0, +1}.

    Row t: a +1 state leaves when exit_pos[t], a -1 state leaves when exit_neg[t]; a flat state
    enters +1 when enter_pos[t], else -1 when enter_neg[t]. Exit and opposite entry can happen
    on the same row. Vectorized across keys, one pass over time.
    """
    n_t, n_k = enter_pos.shape
    out = np.zeros((n_t, n_k), dtype=float)
    s = np.zeros(n_k, dtype=float)
    for t in range(n_t):
        s = np.where((s > 0) & exit_pos[t], 0.0, s)
        s = np.where((s < 0) & exit_neg[t], 0.0, s)
        s = np.where((s == 0) & enter_pos[t], 1.0, s)
        s = np.where((s == 0) & enter_neg[t], -1.0, s)
        out[t] = s
    return out


def _hysteresis(z: pd.DataFrame, entry: float, exit_: float, allow_pos: bool = True,
                allow_neg: bool = True, block: pd.DataFrame | None = None) -> pd.DataFrame:
    """Band state for a z-score frame: +1 after z > entry until z < exit_, -1 after z < -entry
    until z > -exit_. NaN z or block=True forces flat. Output is known at close t."""
    zv = z.to_numpy(dtype=float)
    blk = np.zeros(zv.shape, dtype=bool) if block is None else block.to_numpy(dtype=bool)
    with np.errstate(invalid="ignore"):
        e_pos = (zv > entry) & ~blk & allow_pos
        e_neg = (zv < -entry) & ~blk & allow_neg
        x_pos = ~(zv > exit_) | blk
        x_neg = ~(zv < -exit_) | blk
    return pd.DataFrame(_state_machine(e_pos, e_neg, x_pos, x_neg), index=z.index, columns=z.columns)


def _implied_corr(index_vol: pd.Series, vols: pd.DataFrame, weights: pd.DataFrame) -> pd.Series:
    """Average pairwise correlation implied by index vol and constituent vols (exact identity for
    an equicorrelated basket): rho = (sI^2 - sum w^2 s^2) / ((sum w s)^2 - sum w^2 s^2).

    Weights are renormalized each row over names with a vol. Not clipped: rho > 1 means the index
    vol is above the perfectly correlated bound. Works for implied or realized vols alike.
    """
    ok = vols.notna() & weights.notna()
    w = weights.where(ok, 0.0)
    w = w.div(w.sum(axis=1).replace(0.0, np.nan), axis=0)
    s = vols.where(ok, 0.0)
    own = (w.pow(2) * s.pow(2)).sum(axis=1)
    cross = (w * s).sum(axis=1).pow(2) - own
    return (index_vol.pow(2) - own) / cross.where(cross > 1e-12)


def _beta_vol(iv: pd.DataFrame, index_iv: pd.Series, window: int,
              lo: float = 0.3, hi: float = 2.5) -> pd.DataFrame:
    """Trailing OLS slope of daily stock IV changes on index IV changes (vol points per vol point),
    window ending at t, clipped to [lo, hi]; 1.0 until enough history."""
    dx = index_iv.diff()
    dy = iv.diff()
    mp = max(10, window // 2)
    mx = dx.rolling(window, min_periods=mp).mean()
    my = dy.rolling(window, min_periods=mp).mean()
    mxy = dy.mul(dx, axis=0).rolling(window, min_periods=mp).mean()
    mxx = dx.pow(2).rolling(window, min_periods=mp).mean()
    var = (mxx - mx.pow(2))
    beta = (mxy - my.mul(mx, axis=0)).div(var.where(var > 1e-14), axis=0)
    return beta.clip(lo, hi).fillna(1.0)


def _hedged_var_legs(stock_vega: pd.DataFrame, beta: pd.DataFrame, vs: pd.DataFrame,
                     vs_index: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Gross PnL, option turnover and leg bookkeeping of: stock variance with vega `stock_vega` (signed,
    decided at close t) against index variance with vega -stock_vega * beta (ratio frozen at decision
    time).

    gross[t] = held(v)[t] * vs[t] - held(v * beta)[t] * vs_index[t]   (fraction of capital, since
    vega 1.0 = PnL of 1.00 per 1.00 vol change per unit capital and vs is in vol units).
    turnover = |d v| + |d (v beta)| + ROLL_FRACTION * (|held v| + |held v beta|)  (vega traded).
    The third return value goes into PatternOutput.meta: 'option_index_turnover' is the part of the
    turnover that is INDEX option vega (the cost model prices it at the index option spread and vega
    ADV, the rest at the single-name ones) and 'exposure' the vega carried out of each close per leg.
    """
    idx_vega = stock_vega * beta
    hv, hi = held(stock_vega).fillna(0.0), held(idx_vega).fillna(0.0)
    gross = hv * vs.fillna(0.0) - hi.mul(vs_index.fillna(0.0), axis=0)
    turn_idx = traded(idx_vega) + ROLL_FRACTION * hi.abs()
    turn = traded(stock_vega) + ROLL_FRACTION * hv.abs() + turn_idx
    legs = {"option_index_turnover": _clean(turn_idx),
            "exposure": {"option": _clean(stock_vega.abs()), "option_index": _clean(idx_vega.abs())}}
    return _clean(gross), _clean(turn), legs


def _clean(x: pd.DataFrame) -> pd.DataFrame:
    """Replace NaN and inf with 0."""
    return x.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def _days_since(event: pd.DataFrame) -> pd.DataFrame:
    """Trading rows since the last True in a bool frame (0 on the event row, NaN before the first)."""
    pos = pd.Series(np.arange(len(event), dtype=float), index=event.index)
    last = event.astype(bool).mul(pos, axis=0).where(event.astype(bool)).ffill()
    return (-last).add(pos, axis=0)


def _earnings_in_tenor(earnings: pd.DataFrame | None, buffer: int) -> pd.DataFrame | None:
    """True where the NEXT earnings report, forecast causally as 63 rows after the last observed
    earnings row, is expected inside the 21 row option tenor (plus/minus `buffer` rows).

    Why it matters: iv30 then contains an earnings jump premium, and the constant-maturity proxy
    utils.var_swap_pnl would book that premium as daily carry before the event (a real fixed-expiry
    position does not earn it). Names in this state are kept out of plain variance carry trades.
    Returns None when there is no earnings data. Never reads future rows.
    """
    if earnings is None:
        return None
    dsl = _days_since(earnings)
    return (dsl >= QUARTER_DAYS - TENOR_DAYS - buffer) & (dsl <= QUARTER_DAYS + buffer)


# --------------------------------------------------------------------------- the pattern
class Dispersion(Pattern):
    """Correlation-rich dispersion with beta-vol index hedge per name.

    Sizing: per active ticker, long 1.0 vega of 30d stock variance vs short beta_vol vega of index
    variance, per unit capital. Vega 1.0 in the contract unit means a 1 vol point (0.01) move in the
    stock IV is 1% of capital. Variance PnL is utils.var_swap_pnl times vega (multiplier 1.0), an
    approximation of a daily rolled, delta-hedged constant-maturity variance position.
    Signal sign: +z = dispersion on (long stock var, short index var); negative = reverse dispersion.
    Turnover (option leg) = abs vega changes on both legs plus 1/21 of held vega per day for the roll.
    If earnings data exists (optional), a name is flat while its forecast next report sits inside the
    option tenor (see _earnings_in_tenor), so fewer than n_names can be active.
    The pattern reads md.index_weights (uses_index_weights) for the implied correlation and the name
    pick; on a panel with a static weight snapshot it is not lookahead clean.
    """

    name = "dispersion"
    uses_index_weights = True
    family = "vol"
    legs = ("option",)
    requires = ("iv30", "index_iv30")
    thesis = ("Index options carry a correlation premium: implied correlation exceeds realized. When it is rich "
              "versus its own history and versus trailing realized correlation, sell index variance and buy "
              "constituent variance, vega-beta matched.")
    failure_mode = ("Correlation spikes in a selloff: short index variance loses more than long single-name "
                    "variance gains. Single-name vega spreads and the daily roll can eat the whole premium.")

    @classmethod
    def default_params(cls) -> dict:
        return {"z_window": 60, "rc_window": 60, "entry": 1.0, "exit": 0.25, "min_premium": 0.0,
                "n_names": 5, "rebal_days": 21, "beta_window": 120, "allow_reverse": True, "earn_buffer": 3}

    @classmethod
    def param_grid(cls) -> list[dict]:
        d = cls.default_params()
        return [d,
                {**d, "entry": 1.5, "exit": 0.5},
                {**d, "z_window": 120, "rc_window": 120},
                {**d, "n_names": 3},
                {**d, "min_premium": 0.05, "allow_reverse": False}]

    def run(self, md: MarketData) -> PatternOutput:
        p = self.params
        iv, iiv, w = md.iv30, md.index_iv30, md.index_weights
        ret, iret = simple_returns(md.close), simple_returns(md.index_level)
        ann = np.sqrt(TRADING_DAYS)
        mp = max(10, p["rc_window"] // 2)
        rv = ret.rolling(p["rc_window"], min_periods=mp).std() * ann
        irv = iret.rolling(p["rc_window"], min_periods=mp).std() * ann

        ic = _implied_corr(iiv, iv, w)
        rc = _implied_corr(irv, rv, w)
        z = rolling_z(ic, p["z_window"])
        prem = ic - rc
        zv, pv = z.to_numpy()[:, None], prem.to_numpy()[:, None]
        with np.errstate(invalid="ignore"):
            state = _state_machine((zv > p["entry"]) & (pv > p["min_premium"]),
                                   (zv < -p["entry"]) & (pv < -p["min_premium"]) & bool(p["allow_reverse"]),
                                   ~(zv > p["exit"]), ~(zv < -p["exit"]))[:, 0]
        state = pd.Series(state, index=md.dates)

        # causal name selection, refreshed every rebal_days rows (row position counted from the start)
        cheap = (rv - iv).where(iv.notna() & w.notna())          # realized minus implied vol: + = cheap vol
        is_rebal = pd.Series(np.arange(len(md.dates)) % int(p["rebal_days"]) == 0, index=md.dates)

        def pick(c: pd.DataFrame) -> pd.DataFrame:
            score = w * c.rank(axis=1, pct=True)
            top = (score.rank(axis=1, ascending=False, method="first") <= p["n_names"]).astype(float)
            top[~(score.notna().any(axis=1) & is_rebal)] = np.nan   # not a rebalance row, or no data yet
            return top.ffill().fillna(0.0)

        sel_long, sel_short = pick(cheap), pick(-cheap)          # buy cheapest vol / sell richest vol
        pos = sel_long.mul(state.clip(lower=0.0), axis=0) + sel_short.mul(state.clip(upper=0.0), axis=0)
        pos = pos.where(iv.notna(), 0.0)
        block = _earnings_in_tenor(md.earnings, p["earn_buffer"])
        if block is not None:
            pos = pos.where(~block, 0.0)

        beta = _beta_vol(iv, iiv, p["beta_window"])
        gross, turn, legs = _hedged_var_legs(pos, beta, var_swap_pnl(ret, iv), var_swap_pnl(iret, iiv))
        signal = _clean((pos != 0).astype(float).mul(z, axis=0))
        return PatternOutput(pattern=self.name, gross=gross, turnover={"option": turn}, signal=signal,
                             params=dict(p),
                             meta={"implied_corr": ic, "realized_corr": rc, "state": state, **legs})
