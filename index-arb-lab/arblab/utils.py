"""Small shared helpers. All rolling statistics here use data up to and including row t only."""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def log_returns(px):
    return np.log(px).diff()


def simple_returns(px):
    return px.pct_change()


def rolling_z(x, window: int, min_periods: int | None = None):
    """z-score of x[t] against the trailing window ending at t (inclusive)."""
    mp = min_periods or max(5, window // 2)
    m = x.rolling(window, min_periods=mp).mean()
    s = x.rolling(window, min_periods=mp).std()
    return (x - m) / s.replace(0.0, np.nan)


def ewm_vol(ret, halflife: int = 20, annualize: bool = True):
    v = ret.pow(2).ewm(halflife=halflife, min_periods=max(5, halflife // 2)).mean().pow(0.5)
    return v * np.sqrt(TRADING_DAYS) if annualize else v


def held(position):
    """Position decided at close t -> exposure earning the (t -> t+1) return, i.e. aligned with returns at t+1."""
    return position.shift(1)


def traded(position):
    """Absolute change in position on each day (first day trades the full position)."""
    return position.diff().abs().fillna(position.abs())


def var_swap_pnl(ret, iv, tenor_days: int = 21):
    """Daily PnL of LONG one unit of vega notional of constant-maturity variance, rolled daily.

    Unit: PnL in vol units (1.00 = 100 vol points) per unit vega notional. Approximates a delta-hedged
    ATM straddle / variance swap. PnL booked at t uses iv[t-1] as strike (position set at close t-1):
        accrual = (252 * r_t^2 - iv_{t-1}^2) / tenor
        mtm     = (iv_t^2 - iv_{t-1}^2) * (tenor - 1) / tenor
        pnl_t   = (accrual + mtm) / (2 * iv_{t-1})
    Works on Series or DataFrames (ret = simple or log daily returns, iv = annualized decimal vol).
    """
    k = iv.shift(1)
    accrual = (TRADING_DAYS * ret.pow(2) - k.pow(2)) / tenor_days
    mtm = (iv.pow(2) - k.pow(2)) * (tenor_days - 1) / tenor_days
    return (accrual + mtm) / (2.0 * k)
