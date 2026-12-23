"""Pattern 4: index add and delete events, pre-effective drift then post-effective reversal."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..types import MarketData, PatternOutput
from ..utils import held, traded
from .base import Pattern
from .cash_futures_basis import cash_carry, fut_returns

SIGNAL_AT_FULL_SIZE = 2.0  # signal value assigned to a full-size (1.0 notional) position


def rolling_beta(y: pd.DataFrame, x: pd.Series, window: int) -> pd.DataFrame:
    """Trailing OLS slope of each column of y on x over `window` rows ending at t (with intercept)."""
    mp = max(5, window // 2)
    mx = x.rolling(window, min_periods=mp).mean()
    mxx = (x * x).rolling(window, min_periods=mp).mean()
    my = y.rolling(window, min_periods=mp).mean()
    mxy = y.mul(x, axis=0).rolling(window, min_periods=mp).mean()
    var = (mxx - mx * mx).where(lambda v: v > 1e-14)
    return mxy.sub(my.mul(mx, axis=0)).div(var, axis=0)


class IndexRebalance(Pattern):
    """Front-run forced index-fund demand, then fade it, beta-hedged with the future.

    For each event with announce_date <= date_t (only announced events are ever used):
      drift leg:    position = dir * size at every close t with announce_date <= date_t and at least
                    two weekdays in [date_t, effective_date), i.e. it earns returns from the announce
                    close to the close of the session before effective_date and is flat after that.
      reversal leg: position = -dir * size * revert_scale for `revert_days` rows starting at the first
                    close on or after effective_date (or at the close of the session before it when
                    revert_from_pre_close=True, the close where index funds trade).
    dir = +1 for kind 'add', -1 for 'delete' (sign of demand_adv for any other kind).
    size = clip(|demand_adv| / demand_ref, 0, 1): demand_ref multiples of ADV map to full size.
    Overlapping events on one ticker add and are clipped to [-1, 1].

    Sizing: up to 1.0 stock notional per unit capital, hedged with -beta * position in the future,
    beta = trailing `beta_window` OLS slope of stock return on future return, clipped to [0, 3],
    1.0 during warmup.
    gross_t = pos_{t-1} * (stock_ret_t - rate_{t-1} * dt - beta_{t-1} * fut_ret_t): the stock leg is a
    funded excess return because the future already embeds carry (see cash_futures_basis module
    docstring); the financing spread and the borrow fee belong to the cost model. APPROXIMATION: "session before effective_date" is detected with
    a weekday calendar (np.busday_count, no holidays) because future sessions are not known causally;
    around a holiday the exit can be one session late. signal = SIGNAL_AT_FULL_SIZE * position, a
    fixed mapping of size to z units, not an estimated z-score.
    """

    name = "index_rebalance"
    family = "event"
    legs = ("stock", "future")
    requires = ("index_events",)
    thesis = ("Index funds must buy adds and sell deletes at the effective close whatever the price; "
              "the stock drifts with that demand after the announcement and partly reverts afterwards.")
    failure_mode = ("The effect is crowded and front-loaded into the announcement gap, so drift after "
                    "the announce close is small or negative; single-name news dominates the window.")

    @classmethod
    def default_params(cls) -> dict:
        return {"demand_ref": 2.0, "revert_days": 5, "revert_scale": 0.5, "beta_window": 60,
                "revert_from_pre_close": False}

    @classmethod
    def param_grid(cls) -> list[dict]:
        base = cls.default_params()
        return [
            base,
            {**base, "revert_days": 10},
            {**base, "revert_scale": 0.0},
            {**base, "revert_from_pre_close": True},
            {**base, "demand_ref": 4.0},
        ]

    def positions(self, md: MarketData) -> pd.DataFrame:
        """Date x ticker stock position decided at each close (per unit capital)."""
        p = self.params
        n = len(md.dates)
        col = {tk: j for j, tk in enumerate(md.tickers)}
        pos = np.zeros((n, len(col)))
        ev = md.index_events
        if ev is None or len(ev) == 0 or n == 0:
            return pd.DataFrame(pos, index=md.dates, columns=md.tickers)
        days = md.dates.values.astype("datetime64[D]")
        k_start = 1 if p["revert_from_pre_close"] else 0
        for tk, ann, eff, kind, dem in zip(ev["ticker"], pd.to_datetime(ev["announce_date"]),
                                           pd.to_datetime(ev["effective_date"]), ev["kind"],
                                           ev["demand_adv"].astype(float)):
            if tk not in col or pd.isna(ann) or pd.isna(eff) or not np.isfinite(dem):
                continue
            direction = {"add": 1.0, "delete": -1.0}.get(str(kind), float(np.sign(dem)))
            size = float(np.clip(abs(dem) / float(p["demand_ref"]), 0.0, 1.0))
            known = days >= ann.to_datetime64().astype("datetime64[D]")
            left = np.busday_count(days, eff.to_datetime64().astype("datetime64[D]"))
            j = col[tk]
            pos[known & (left >= 2), j] += direction * size
            start = np.flatnonzero(known & (left <= k_start))
            if start.size:
                s = int(start[0])
                pos[s: s + int(p["revert_days"]), j] -= direction * size * float(p["revert_scale"])
        return pd.DataFrame(np.clip(pos, -1.0, 1.0), index=md.dates, columns=md.tickers)

    def run(self, md: MarketData) -> PatternOutput:
        p = self.params
        pos = self.positions(md)
        rets = md.close.pct_change()
        fut = fut_returns(md)
        beta = rolling_beta(rets, fut, int(p["beta_window"])).clip(0.0, 3.0).fillna(1.0)
        hedged = (rets.fillna(0.0).sub(cash_carry(md), axis=0)
                  - held(beta).fillna(1.0).mul(fut.fillna(0.0), axis=0))
        gross = (held(pos) * hedged).fillna(0.0)
        return PatternOutput(
            pattern=self.name,
            gross=gross,
            turnover={"stock": traded(pos), "future": traded(pos * beta)},
            signal=pos * SIGNAL_AT_FULL_SIZE,
            short_stock=held((-pos).clip(lower=0.0)).fillna(0.0),
            params=dict(p),
            meta={"position": pos, "beta": beta,
                  "exposure": {"stock": pos.abs(), "future": (pos * beta).abs()},
                  "n_events_used": 0 if md.index_events is None else int(
                      md.index_events["ticker"].isin(md.tickers).sum())},
        )
