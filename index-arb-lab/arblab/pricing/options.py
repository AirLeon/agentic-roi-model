"""Vectorized option pricing helpers: Black-Scholes-Merton, implied vol, parity, correlation.

Units: spot/strike/prices in currency, T in years, r and q annualized continuously compounded,
vols annualized decimals (0.25 = 25%). `cp` is +1 for calls and -1 for puts (arrays allowed).
All functions broadcast numpy style. If the result has the same shape as a pandas input, it is
returned with that input's labels, otherwise as ndarray (0-d results as float).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.special import ndtr

TRADING_DAYS = 252
_SQRT_2PI = np.sqrt(2.0 * np.pi)


def _wrap(res: np.ndarray, *inputs: Any):
    """Return `res` labelled like the first pandas input of identical shape, else ndarray / float."""
    res = np.asarray(res, dtype=float)
    for x in inputs:
        if isinstance(x, (pd.Series, pd.DataFrame)) and x.shape == res.shape:
            return x._constructor(res, index=x.index, **({"columns": x.columns} if x.ndim == 2 else {}))
    return float(res) if res.ndim == 0 else res


def _arr(*xs: Any) -> list[np.ndarray]:
    return [np.asarray(x, dtype=float) for x in xs]


def _pdf(x: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * x * x) / _SQRT_2PI


def _d1d2(S, K, T, r, sigma, q):
    """d1, d2 and sigma*sqrt(T); NaN where T <= 0 or sigma <= 0 (callers handle the limit)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        sv = sigma * np.sqrt(np.where(T > 0, T, np.nan))
        sv = np.where(sv > 0, sv, np.nan)
        d1 = (np.log(S / K) + (r - q) * T) / sv + 0.5 * sv
    return d1, d1 - sv, sv


def bs_price(S, K, T, r, sigma, q=0.0, cp=1):
    """Black-Scholes-Merton price of a European option. With T <= 0 or sigma <= 0 returns the
    discounted intrinsic value of the forward, max(cp * (S e^{-qT} - K e^{-rT}), 0)."""
    S_, K_, T_, r_, s_, q_, cp_ = _arr(S, K, T, r, sigma, q, cp)
    Tp = np.maximum(T_, 0.0)
    d1, d2, _ = _d1d2(S_, K_, T_, r_, s_, q_)
    dfq, dfr = np.exp(-q_ * Tp), np.exp(-r_ * Tp)
    with np.errstate(invalid="ignore"):
        px = cp_ * (S_ * dfq * ndtr(cp_ * d1) - K_ * dfr * ndtr(cp_ * d2))
    intrinsic = np.maximum(cp_ * (S_ * dfq - K_ * dfr), 0.0)
    bad_in = np.isnan(S_ + K_ + T_ + r_ + s_ + q_)
    px = np.where(np.isnan(d1), intrinsic, px)
    return _wrap(np.where(bad_in, np.nan, px), S, K, T, sigma, r, q)


def bs_delta(S, K, T, r, sigma, q=0.0, cp=1):
    """Spot delta dV/dS = cp * e^{-qT} * N(cp * d1). NaN when T <= 0 or sigma <= 0."""
    S_, K_, T_, r_, s_, q_, cp_ = _arr(S, K, T, r, sigma, q, cp)
    d1, _, _ = _d1d2(S_, K_, T_, r_, s_, q_)
    return _wrap(cp_ * np.exp(-q_ * T_) * ndtr(cp_ * d1), S, K, T, sigma, r, q)


def bs_gamma(S, K, T, r, sigma, q=0.0):
    """Gamma d2V/dS2 = e^{-qT} n(d1) / (S sigma sqrt(T)); same for calls and puts."""
    S_, K_, T_, r_, s_, q_ = _arr(S, K, T, r, sigma, q)
    d1, _, sv = _d1d2(S_, K_, T_, r_, s_, q_)
    return _wrap(np.exp(-q_ * T_) * _pdf(d1) / (S_ * sv), S, K, T, sigma, r, q)


def bs_vega(S, K, T, r, sigma, q=0.0):
    """Vega dV/dsigma per 1.00 change in vol (divide by 100 for per vol point); calls = puts."""
    S_, K_, T_, r_, s_, q_ = _arr(S, K, T, r, sigma, q)
    d1, _, _ = _d1d2(S_, K_, T_, r_, s_, q_)
    with np.errstate(invalid="ignore"):
        v = S_ * np.exp(-q_ * T_) * _pdf(d1) * np.sqrt(T_)
    return _wrap(v, S, K, T, sigma, r, q)


def bs_theta(S, K, T, r, sigma, q=0.0, cp=1):
    """Theta dV/dt per YEAR of calendar time passing (divide by 365 for per calendar day)."""
    S_, K_, T_, r_, s_, q_, cp_ = _arr(S, K, T, r, sigma, q, cp)
    d1, d2, _ = _d1d2(S_, K_, T_, r_, s_, q_)
    dfq, dfr = np.exp(-q_ * T_), np.exp(-r_ * T_)
    with np.errstate(invalid="ignore"):
        th = (-S_ * dfq * _pdf(d1) * s_ / (2.0 * np.sqrt(T_))
              - cp_ * r_ * K_ * dfr * ndtr(cp_ * d2) + cp_ * q_ * S_ * dfq * ndtr(cp_ * d1))
    return _wrap(th, S, K, T, sigma, r, q)


def implied_vol(price, S, K, T, r, q=0.0, cp=1, tol: float = 1e-10, max_iter: int = 100,
                lo: float = 1e-6, hi: float = 10.0):
    """Implied vol by bracketed Newton: Newton steps on vega, bisection whenever a step leaves the
    bracket [lo, hi] or vega vanishes; stops when the vol step is below `tol`. Accuracy in vol is limited to
    about (float error of the price) / vega, so deep wings with negligible vega are ill-conditioned. Returns NaN where the price violates no-arbitrage bounds
    (below discounted intrinsic, above the vol = `hi` price) or inputs are invalid (T <= 0)."""
    p, S_, K_, T_, r_, q_, cp_ = np.broadcast_arrays(*_arr(price, S, K, T, r, q, cp))
    shape = p.shape
    p, S_, K_, T_, r_, q_, cp_ = (a.ravel().astype(float) for a in (p, S_, K_, T_, r_, q_, cp_))
    out = np.full(p.shape, np.nan)
    with np.errstate(invalid="ignore"):
        p_lo = bs_price(S_, K_, T_, r_, np.full_like(p, lo), q_, cp_)
        p_hi = bs_price(S_, K_, T_, r_, np.full_like(p, hi), q_, cp_)
        ok = np.isfinite(p + S_ + K_ + T_ + r_ + q_) & (T_ > 0) & (S_ > 0) & (K_ > 0) & (p >= p_lo) & (p <= p_hi)
    if ok.any():
        p, S_, K_, T_, r_, q_, cp_ = (a[ok] for a in (p, S_, K_, T_, r_, q_, cp_))
        a, b = np.full(p.shape, lo), np.full(p.shape, hi)
        # start at the inflection point of price in vol (Manaster-Koehler), which keeps Newton monotone
        x = np.clip(np.sqrt(2.0 * np.abs(np.log(S_ / K_) + (r_ - q_) * T_) / T_), 0.05, 3.0)
        for _ in range(max_iter):
            f = np.asarray(bs_price(S_, K_, T_, r_, x, q_, cp_)) - p
            a = np.where(f < 0, x, a)
            b = np.where(f >= 0, x, b)
            v = np.asarray(bs_vega(S_, K_, T_, r_, x, q_))
            with np.errstate(divide="ignore", invalid="ignore"):
                xn = x - f / v
            use_bis = ~np.isfinite(xn) | (xn <= a) | (xn >= b)
            xn = np.where(use_bis, 0.5 * (a + b), xn)
            done = (f == 0.0) | (np.abs(xn - x) <= tol) | (b - a <= tol)
            x = np.where(done, x, xn)
            if done.all():
                break
        out[ok] = x
    return _wrap(out.reshape(shape), price, S, K, T)


# ---------------------------------------------------------------- put-call parity

def parity_forward(call, put, K, T, r):
    """Option-implied forward from European put-call parity: F = K + (C - P) e^{rT}."""
    c, p, K_, T_, r_ = _arr(call, put, K, T, r)
    return _wrap(K_ + (c - p) * np.exp(r_ * T_), call, put, K)


def implied_div_yield(call, put, S, K, T, r):
    """Total implied carry drag q* = r - ln(F/S)/T with F the parity forward (annualized, continuous).
    q* is dividend yield PLUS stock borrow fee; European parity only (American early exercise biases it)."""
    F = np.asarray(parity_forward(call, put, K, T, r), dtype=float)
    S_, T_, r_ = _arr(S, T, r)
    with np.errstate(divide="ignore", invalid="ignore"):
        qs = r_ - np.log(F / S_) / np.where(T_ > 0, T_, np.nan)
    return _wrap(qs, call, put, S, K)


def implied_borrow(call, put, S, K, T, r, q=0.0):
    """Implied annualized borrow fee = implied_div_yield - known dividend yield q.
    Positive = options price in a cost to short the stock (forward below the carry forward)."""
    qs = np.asarray(implied_div_yield(call, put, S, K, T, r), dtype=float)
    return _wrap(qs - np.asarray(q, dtype=float), call, put, S, K)


def box_spread_rate(call_lo, put_lo, call_hi, put_hi, K_lo, K_hi, T):
    """Annualized continuous rate implied by a box spread (long K_lo call, short K_lo put, short K_hi call,
    long K_hi put): cost = (C_lo - P_lo) - (C_hi - P_hi), payoff K_hi - K_lo at T, r = ln(payoff / cost) / T."""
    c1, p1, c2, p2, k1, k2, T_ = _arr(call_lo, put_lo, call_hi, put_hi, K_lo, K_hi, T)
    cost = (c1 - p1) - (c2 - p2)
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = np.log((k2 - k1) / np.where(cost > 0, cost, np.nan)) / np.where(T_ > 0, T_, np.nan)
    return _wrap(rate, call_lo, put_lo, call_hi, put_hi)


# ---------------------------------------------------------------- breakevens

def straddle_implied_vol(straddle, spot, T):
    """Brenner-Subrahmanyam APPROXIMATION for an at-the-money-forward straddle:
    sigma ~ (straddle / spot) * sqrt(pi / (2 T)). Accurate to about 1% for sigma*sqrt(T) < 0.5."""
    s, S_, T_ = _arr(straddle, spot, T)
    with np.errstate(divide="ignore", invalid="ignore"):
        v = s / S_ * np.sqrt(np.pi / (2.0 * np.where(T_ > 0, T_, np.nan)))
    return _wrap(v, straddle, spot, T)


def breakeven_daily_move(iv=None, straddle=None, spot=None, T=None, trading_days: int = TRADING_DAYS):
    """Daily return magnitude (decimal, 0.01 = 1%) at which a delta-hedged option's gamma gain equals its
    theta: |move| = iv / sqrt(trading_days). Pass `iv`, or (`straddle`, `spot`, `T`) to back the vol out of
    an ATM straddle via straddle_implied_vol (approximation)."""
    if iv is None:
        if straddle is None or spot is None or T is None:
            raise ValueError("pass iv, or straddle with spot and T")
        iv = straddle_implied_vol(straddle, spot, T)
    return _wrap(np.asarray(iv, dtype=float) / np.sqrt(trading_days), iv)


def straddle_breakeven_move(straddle, spot):
    """Move to expiry (decimal fraction of spot) needed for an unhedged long ATM straddle to break even."""
    s, S_ = _arr(straddle, spot)
    return _wrap(s / S_, straddle, spot)


# ---------------------------------------------------------------- correlation

def implied_correlation(index_iv, weights, stock_ivs, min_coverage: float = 0.5, clip: bool = False):
    """Average pairwise implied correlation from index and constituent vols, exact identity under a single
    common correlation:  rho = (sigma_I^2 - sum w_i^2 s_i^2) / ((sum w_i s_i)^2 - sum w_i^2 s_i^2).

    Row-wise on date x ticker frames (index_iv: Series by date; weights: frame or a static Series by
    ticker). Names with NaN vol or NaN/zero weight are dropped and the remaining weights renormalized to
    sum to 1; this is an approximation when coverage is partial, so rows whose usable weight is below
    `min_coverage` of the row's total weight return NaN. 1-D inputs (one cross-section) return a float.
    The raw value can leave [-1, 1] when inputs are inconsistent; `clip=True` clips it.
    """
    one_row = not isinstance(stock_ivs, pd.DataFrame)
    if one_row:
        s = pd.DataFrame([np.asarray(stock_ivs, dtype=float)])
        w = pd.DataFrame([np.asarray(weights, dtype=float)])
        idx = pd.Series([float(index_iv)])
    else:
        s = stock_ivs.astype(float)
        if isinstance(weights, pd.Series):
            w = pd.DataFrame(np.broadcast_to(weights.reindex(s.columns).to_numpy(dtype=float), s.shape),
                             index=s.index, columns=s.columns)
        else:
            w = weights.reindex(index=s.index, columns=s.columns).astype(float)
        idx = (index_iv.reindex(s.index) if isinstance(index_iv, pd.Series)
               else pd.Series(np.broadcast_to(np.asarray(index_iv, dtype=float), (len(s),)), index=s.index))
    sv, wv, iv = s.to_numpy(), w.to_numpy(), idx.to_numpy(dtype=float)
    ok = np.isfinite(sv) & np.isfinite(wv) & (wv != 0.0)
    w_all = np.nansum(np.abs(wv), axis=1)
    w_ok = np.where(ok, wv, 0.0)
    tot = w_ok.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        wn = w_ok / tot[:, None]
        ws = wn * np.where(ok, sv, 0.0)
        own = (ws * ws).sum(axis=1)
        den = ws.sum(axis=1) ** 2 - own
        rho = (iv * iv - own) / np.where(den > 1e-18, den, np.nan)
        cover = np.abs(w_ok).sum(axis=1) / np.where(w_all > 0, w_all, np.nan)
    rho = np.where((cover >= min_coverage) & (tot > 0), rho, np.nan)
    if clip:
        rho = np.clip(rho, -1.0, 1.0)
    return float(rho[0]) if one_row else pd.Series(rho, index=s.index, name="implied_corr")


def realized_correlation(returns: pd.DataFrame, weights, window: int, index_returns: pd.Series | None = None,
                         min_periods: int | None = None, min_coverage: float = 0.5,
                         clip: bool = False) -> pd.Series:
    """Average pairwise realized correlation, same identity as implied_correlation applied to trailing
    realized vols over rows (t - window, t] (causal, annualized with sqrt(252), sample std).

    `returns` is date x ticker daily returns. If `index_returns` is None the index return at t is built as
    sum_i w_{i,t-1} r_{i,t} with weights lagged one row (weights renormalized over names with a return).
    The identity is exact only for constant weights within the window; drifting weights make it an
    approximation.
    """
    mp = min_periods or max(5, window // 2)
    if isinstance(weights, pd.Series):
        w = pd.DataFrame(np.broadcast_to(weights.reindex(returns.columns).to_numpy(dtype=float), returns.shape),
                         index=returns.index, columns=returns.columns)
        w_lag = w
    else:
        w = weights.reindex(index=returns.index, columns=returns.columns).astype(float)
        w_lag = w.shift(1)
    if index_returns is None:
        ok = returns.notna() & w_lag.notna()
        wl = w_lag.where(ok, 0.0)
        den = wl.sum(axis=1)
        index_returns = (wl * returns.fillna(0.0)).sum(axis=1) / den.where(den > 0)
    ann = np.sqrt(TRADING_DAYS)
    stock_vol = returns.rolling(window, min_periods=mp).std() * ann
    index_vol = index_returns.reindex(returns.index).rolling(window, min_periods=mp).std() * ann
    out = implied_correlation(index_vol, w, stock_vol, min_coverage=min_coverage, clip=clip)
    return out.rename("realized_corr")
