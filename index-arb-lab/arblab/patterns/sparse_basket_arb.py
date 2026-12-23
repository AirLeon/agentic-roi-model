"""Pattern 3: sparse top-K constituent basket versus the index future."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from ..types import MarketData, PatternOutput
from ..utils import TRADING_DAYS, held, rolling_z, traded
from .base import Pattern
from .cash_futures_basis import cash_carry, fut_returns, hysteresis_state, index_frame


def tracking_weights(x: np.ndarray, y: np.ndarray, w0: np.ndarray, ridge: float) -> np.ndarray:
    """Non-negative ridge tracking weights, normalized to sum to 1.

    Solves min_w ||y - x w||^2 + lam * ||w - w0||^2 subject to w >= 0, with
    lam = ridge * trace(x'x) / K (scale free), then rescales w to sum to 1. The prior w0 is the
    renormalized index weight of the K names. Falls back to w0 if the solution is degenerate.
    """
    k = x.shape[1]
    lam = ridge * float(np.einsum("ij,ij->", x, x)) / k
    root = np.sqrt(max(lam, 1e-18))
    a = np.vstack([x, root * np.eye(k)])
    b = np.concatenate([y, root * w0])
    w, _ = nnls(a, b)
    tot = w.sum()
    return w / tot if tot > 1e-12 else w0.copy()


class SparseBasketArb(Pattern):
    """Top-K replication basket traded against the future on a tracking-spread z-score.

    Every `rebalance_every` rows (row positions counted from the start of the panel, first at row
    `fit_window`) the K largest index weights at close t are selected and tracking weights are fitted
    on the trailing `fit_window` daily returns ending at t (see tracking_weights). Weights are held
    fixed until the next rebalance. APPROXIMATION: the basket is treated as rebalanced daily to those
    fixed weights (intra-period weight drift ignored).

    Spread return d_t = basket_ret_t - ref_ret_t with basket_ret_t = w_{t-1} . stock_ret_t. The
    reference is the future return (spread_vs='future', default, the tradable hedge) or the cash index
    return (spread_vs='index'). c_t = sum of d over the trailing `spread_window` rows, z_t = trailing
    z-score of c over `z_window`. Band: z > entry -> short basket, long future; z < -entry -> long
    basket, short future; flat once |z| < exit.

    Sizing: 1.0 basket notional and 1.0 future notional per unit capital when on.
    gross_t = pos_{t-1} * (basket_ret_t - rate_{t-1} * dt - fut_ret_t), pos = +1 meaning long basket
    and short future. The basket is booked as a funded excess return because the future embeds carry
    (see cash_futures_basis module docstring); the cost model adds only the financing spread.
    The pattern reads md.index_weights (uses_index_weights): on a panel whose weights are a static
    snapshot the top-K selection knows future index membership and the result is not lookahead clean.
    meta['tracking_error_ann'] is the annualized std of (basket_ret - index_ret) realized out of
    sample after each fit (diagnostic only, never used for decisions).
    """

    name = "sparse_basket_arb"
    uses_index_weights = True
    family = "statarb"
    legs = ("stock", "future")
    requires = ()
    thesis = ("A handful of heavyweights replicate most index variance; when that basket is rich or "
              "cheap to the future beyond tracking noise, the gap closes as arbitrageurs lean on it.")
    failure_mode = ("Idiosyncratic news in one heavyweight dominates the spread, tracking error exceeds "
                    "the basis edge, or an index reweighting breaks the fitted weights.")

    @classmethod
    def default_params(cls) -> dict:
        return {"top_k": 10, "fit_window": 120, "rebalance_every": 21, "ridge": 0.1,
                "spread_window": 10, "z_window": 60, "entry": 1.5, "exit": 0.5, "spread_vs": "future"}

    @classmethod
    def param_grid(cls) -> list[dict]:
        base = cls.default_params()
        return [
            base,
            {**base, "top_k": 5},
            {**base, "top_k": 20},
            {**base, "spread_window": 5, "z_window": 40},
            {**base, "entry": 2.0, "exit": 0.5},
            {**base, "spread_vs": "index"},
        ]

    def basket_weights(self, md: MarketData) -> tuple[pd.DataFrame, int]:
        """Causal date x ticker basket weights (zero before the first rebalance) and rebalance count."""
        p = self.params
        fit, step = int(p["fit_window"]), int(p["rebalance_every"])
        rets = md.close.pct_change().to_numpy(dtype=float)
        idx = md.index_level.pct_change().to_numpy(dtype=float)
        wts = md.index_weights.to_numpy(dtype=float)
        n, m = rets.shape
        k = min(int(p["top_k"]), m)
        out = np.full((n, m), np.nan)
        count = 0
        for t in range(fit, n, step):
            w_t = np.nan_to_num(wts[t])
            top = np.argsort(-w_t, kind="stable")[:k]
            if w_t[top].sum() <= 0:
                continue
            x = np.nan_to_num(rets[t - fit + 1: t + 1][:, top])
            y = np.nan_to_num(idx[t - fit + 1: t + 1])
            w0 = w_t[top] / w_t[top].sum()
            row = np.zeros(m)
            row[top] = tracking_weights(x, y, w0, float(p["ridge"]))
            out[t] = row
            count += 1
        w = pd.DataFrame(out, index=md.dates, columns=md.tickers).ffill().fillna(0.0)
        return w, count

    def run(self, md: MarketData) -> PatternOutput:
        p = self.params
        w, n_reb = self.basket_weights(md)
        rets = md.close.pct_change().fillna(0.0)
        active = held(w).sum(axis=1) > 0
        basket_ret = (held(w).fillna(0.0) * rets).sum(axis=1)
        fut_ret = fut_returns(md).fillna(0.0)
        idx_ret = md.index_level.pct_change().fillna(0.0)
        ref = fut_ret if p["spread_vs"] == "future" else idx_ret
        d = (basket_ret - ref).where(active)
        c = d.rolling(int(p["spread_window"]), min_periods=int(p["spread_window"])).sum()
        z = rolling_z(c, int(p["z_window"]))
        state = hysteresis_state(z, float(p["entry"]), float(p["exit"]))
        pos = -state  # +1 = long basket, short future
        gross = held(pos) * (basket_ret - cash_carry(md) - fut_ret)
        stock_pos = w.mul(pos, axis=0)
        stock_trd = traded(stock_pos).sum(axis=1)
        te = (basket_ret - idx_ret).where(active)
        te_ann = float(te.std() * np.sqrt(TRADING_DAYS)) if active.sum() > 2 else float("nan")
        signal = pos * z.abs().fillna(0.0)
        return PatternOutput(
            pattern=self.name,
            gross=index_frame(gross),
            turnover={"stock": index_frame(stock_trd), "future": index_frame(traded(pos))},
            signal=index_frame(signal),
            short_stock=index_frame(held((-pos).clip(lower=0.0))),
            params=dict(p),
            meta={"tracking_error_ann": te_ann, "n_rebalances": n_reb, "weights": w,
                  "position": index_frame(pos), "z": index_frame(z), "notional_per_leg": 1.0,
                  "exposure": {"stock": index_frame(pos.abs() * (w.sum(axis=1) > 0)),
                               "future": index_frame(pos.abs())}},
        )
