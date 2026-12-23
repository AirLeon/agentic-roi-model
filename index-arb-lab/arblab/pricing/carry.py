"""Cost-of-carry fair values: index futures basis and ETF premium / creation-redemption bands.

Units: prices in currency, r and q annualized continuously compounded, dte in CALENDAR days
(T = dte / 365), outputs in basis points (1 bp = 1e-4) where named `_bps`.
Works on scalars, numpy arrays and aligned pandas objects.
"""
from __future__ import annotations

import numpy as np

DAYS_PER_YEAR = 365.0


def _T(dte):
    return dte / DAYS_PER_YEAR


def futures_fair_value(spot, r, q, dte):
    """Carry fair value F* = S * exp((r - q) * dte / 365), continuous dividend yield (approximation:
    real index dividends are lumpy, so q should be the yield over the life of the contract)."""
    return spot * np.exp((r - q) * _T(dte))


def basis_bps(fut, spot, r, q, dte):
    """Mispricing of the future vs carry fair value, bps: 1e4 * (F / F* - 1). Positive = future rich."""
    return 1e4 * (fut / futures_fair_value(spot, r, q, dte) - 1.0)


def implied_financing_rate(fut, spot, q, dte):
    """Financing rate that makes the future fair: r_impl = ln(F / S) / T + q. NaN when dte <= 0."""
    T = _T(np.where(np.asarray(dte, dtype=float) > 0, dte, np.nan))
    return np.log(fut / spot) / T + q


def implied_div_yield_from_future(fut, spot, r, dte):
    """Dividend yield implied by the future given financing r: q_impl = r - ln(F / S) / T."""
    T = _T(np.where(np.asarray(dte, dtype=float) > 0, dte, np.nan))
    return r - np.log(fut / spot) / T


def etf_premium_bps(price, nav):
    """ETF premium to NAV in bps: 1e4 * (price / nav - 1). Negative = discount."""
    return 1e4 * (price / nav - 1.0)


def creation_redemption_band_bps(creation_fee_bps: float = 1.0, redemption_fee_bps: float = 1.0,
                                 basket_cost_bps: float = 2.0, etf_cost_bps: float = 0.5,
                                 other_cost_bps: float = 0.0) -> tuple[float, float]:
    """No-arbitrage band for the ETF premium, bps of NAV, as (lower, upper).

    Creation arb (ETF rich): buy basket, create, sell ETF; profitable above
    upper = creation_fee + basket_cost + etf_cost + other. Redemption arb (ETF cheap): buy ETF, redeem,
    sell basket; profitable below lower = -(redemption_fee + basket_cost + etf_cost + other).
    All costs are one-way, in bps of notional; `other` covers financing, taxes and hedge slippage.
    First-order approximation (costs add linearly).
    """
    common = basket_cost_bps + etf_cost_bps + other_cost_bps
    return -(redemption_fee_bps + common), creation_fee_bps + common


def creation_redemption_band(nav, creation_fee_bps: float = 1.0, redemption_fee_bps: float = 1.0,
                             basket_cost_bps: float = 2.0, etf_cost_bps: float = 0.5,
                             other_cost_bps: float = 0.0):
    """Price band (lower, upper) around NAV inside which an authorized participant cannot profit."""
    lo, hi = creation_redemption_band_bps(creation_fee_bps, redemption_fee_bps, basket_cost_bps,
                                          etf_cost_bps, other_cost_bps)
    return nav * (1.0 + lo / 1e4), nav * (1.0 + hi / 1e4)


def creation_redemption_edge_bps(price, nav, creation_fee_bps: float = 1.0, redemption_fee_bps: float = 1.0,
                                 basket_cost_bps: float = 2.0, etf_cost_bps: float = 0.5,
                                 other_cost_bps: float = 0.0):
    """Signed premium in excess of the band, bps: > 0 means sell ETF / create, < 0 means buy ETF / redeem,
    0 inside the band. The magnitude is the locked-in arbitrage profit after the modelled costs."""
    lo, hi = creation_redemption_band_bps(creation_fee_bps, redemption_fee_bps, basket_cost_bps,
                                          etf_cost_bps, other_cost_bps)
    prem = etf_premium_bps(price, nav)
    return np.maximum(prem - hi, 0.0) + np.minimum(prem - lo, 0.0)
