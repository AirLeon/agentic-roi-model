"""Pattern 8: implied_corr_timing. Index-level correlation premium trade, sized continuously."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..types import INDEX_KEY, MarketData, PatternOutput
from ..utils import ewm_vol, held, simple_returns, traded, var_swap_pnl
from .base import Pattern
from .dispersion import ROLL_FRACTION, _clean, _earnings_in_tenor, _hysteresis, _implied_corr


def _band_update(target: np.ndarray, band: float) -> np.ndarray:
    """Causal no-trade band: the position follows `target` only when it differs by more than `band`;
    a zero target always closes the position."""
    out = np.zeros_like(target)
    cur = 0.0
    for t, x in enumerate(target):
        if not np.isfinite(x) or x == 0.0:
            cur = 0.0
        elif abs(x - cur) > band:
            cur = float(x)
        out[t] = cur
    return out


class ImpliedCorrTiming(Pattern):
    """Short index variance vs long the vega-weighted constituent variance basket, sized by the
    implied minus forecast realized correlation premium.

    premium_t = implied_corr_t - forecast_corr_t, forecast_corr from EW vols (halflife `hl`).
    z_t = (premium_t - demean * trailing mean) / trailing std of premium (window `z_window`). With
    demean False (default) a persistent premium keeps a persistent position.
    Position u_t = sign(z) * min(|z| / z_scale, cap) while the hysteresis band is on, updated only
    when the target moves by more than `trade_band`.
    Sizing: u = 1 is short 1.0 vega of index variance and long 1.0 vega of the basket, split
    v_i = w_i s_i / sum_j w_j s_j across names (so 1 index vol point is 1% of capital at u = 1).
    Variance PnL uses utils.var_swap_pnl times vega (multiplier 1.0), an approximation.
    Turnover (option leg, key INDEX) = sum_i |d(u v_i)| + |d u| + (2 |held u|) / 21 for the daily roll.
    The single-name basket and the index leg are different instruments: meta['option_index_turnover'] is
    the index part (|d u| + |held u| / 21), costed at the index option spread; the basket part is costed
    at the single-name spread. meta['capacity_turnover'] gives the largest single-name vega traded per
    day, which is what binds capacity against the single-name vega ADV.
    The pattern reads md.index_weights (uses_index_weights): not lookahead clean on a static snapshot.
    Signal = z while a position is on, else 0. Positive = short index variance, long constituents.
    If earnings data exists (optional), names whose forecast next report sits inside the option tenor
    are dropped from both the correlation estimate and the basket (weights renormalized), because their
    iv30 carries an event premium that the variance proxy would misbook as carry.
    """

    name = "implied_corr_timing"
    uses_index_weights = True
    family = "vol"
    legs = ("option",)
    requires = ("iv30", "index_iv30")
    thesis = ("The gap between implied correlation and a forecast of realized correlation is the expected carry "
              "of an index-vs-basket variance spread. Scale the spread with the standardized gap.")
    failure_mode = ("Realized correlation jumps above the forecast in a crash, exactly when the short index leg "
                    "is largest. The EW forecast lags regime changes.")

    @classmethod
    def default_params(cls) -> dict:
        return {"hl": 30, "z_window": 120, "entry": 1.0, "exit": 0.5, "z_scale": 2.0, "cap": 1.5,
                "trade_band": 0.25, "demean": False, "earn_buffer": 3}

    @classmethod
    def param_grid(cls) -> list[dict]:
        d = cls.default_params()
        return [d,
                {**d, "hl": 15},
                {**d, "hl": 60, "z_window": 250},
                {**d, "entry": 1.5, "exit": 0.75},
                {**d, "demean": True}]

    def run(self, md: MarketData) -> PatternOutput:
        p = self.params
        iv, iiv, w = md.iv30, md.index_iv30, md.index_weights
        ret, iret = simple_returns(md.close), simple_returns(md.index_level)
        block = _earnings_in_tenor(md.earnings, p["earn_buffer"])
        iv_all = iv
        if block is not None:
            iv = iv.where(~block)

        ic = _implied_corr(iiv, iv, w)
        fc = _implied_corr(ewm_vol(iret, p["hl"]), ewm_vol(ret, p["hl"]).where(iv.notna()), w)
        prem = ic - fc
        mp = max(10, p["z_window"] // 2)
        sd = prem.rolling(p["z_window"], min_periods=mp).std()
        mu = prem.rolling(p["z_window"], min_periods=mp).mean() if p["demean"] else 0.0
        z = ((prem - mu) / sd.where(sd > 1e-12)).to_frame(INDEX_KEY)

        state = _hysteresis(z, p["entry"], p["exit"])
        target = state * (z.abs() / p["z_scale"]).clip(upper=p["cap"]).fillna(0.0)
        u = pd.Series(_band_update(target[INDEX_KEY].to_numpy(dtype=float), p["trade_band"]), index=md.dates)

        ok = iv.notna() & w.notna()
        ws = (w * iv).where(ok, 0.0)
        v = ws.div(ws.sum(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0)   # basket vega weights, sum 1
        u = u.where(v.sum(axis=1) > 0, 0.0)
        leg = v.mul(u, axis=0)                                                # long vega per name
        basket = (held(leg).fillna(0.0) * var_swap_pnl(ret, iv_all).fillna(0.0)).sum(axis=1)
        hu = held(u).fillna(0.0)
        gross = (basket - hu * var_swap_pnl(iret, iiv).fillna(0.0)).to_frame(INDEX_KEY)
        name_turn = traded(leg) + ROLL_FRACTION * held(leg).fillna(0.0).abs()      # vega traded per name
        turn_idx = (traded(u) + ROLL_FRACTION * hu.abs()).to_frame(INDEX_KEY)
        turn = name_turn.sum(axis=1).to_frame(INDEX_KEY) + turn_idx
        signal = z.where(u.to_frame(INDEX_KEY) != 0, 0.0)
        return PatternOutput(pattern=self.name, gross=_clean(gross), turnover={"option": _clean(turn)},
                             signal=_clean(signal), params=dict(p),
                             meta={"implied_corr": ic, "forecast_corr": fc, "position": u,
                                   "option_index_turnover": _clean(turn_idx),
                                   "capacity_turnover": {"option": _clean(name_turn.max(axis=1).to_frame(INDEX_KEY)),
                                                         "option_index": _clean(turn_idx)},
                                   "exposure": {"option": _clean(leg.abs().sum(axis=1).to_frame(INDEX_KEY)),
                                                "option_index": _clean(u.abs().to_frame(INDEX_KEY))}})
