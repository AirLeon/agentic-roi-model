"""Tests for arblab.pricing.options, arblab.pricing.carry and arblab.costs."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from arblab.costs import CostBreakdown, CostModel
from arblab.pricing import carry
from arblab.pricing import options as opt
from arblab.types import INDEX_KEY, MarketData, PatternOutput


# ---------------------------------------------------------------- options

def test_bs_known_values():
    # Hull: S=42, K=40, r=10%, sigma=20%, T=0.5 -> call 4.76, put 0.81
    assert opt.bs_price(42, 40, 0.5, 0.10, 0.20, cp=1) == pytest.approx(4.7594, abs=1e-4)
    assert opt.bs_price(42, 40, 0.5, 0.10, 0.20, cp=-1) == pytest.approx(0.8086, abs=1e-4)
    # S=K=100, T=1, r=5%, sigma=20%, q=0 -> 10.4506
    assert opt.bs_price(100, 100, 1.0, 0.05, 0.20) == pytest.approx(10.450584, abs=1e-5)
    assert opt.bs_delta(100, 100, 1.0, 0.05, 0.20) == pytest.approx(0.636831, abs=1e-5)
    assert opt.bs_vega(100, 100, 1.0, 0.05, 0.20) == pytest.approx(37.524035, abs=1e-4)
    assert opt.bs_gamma(100, 100, 1.0, 0.05, 0.20) == pytest.approx(0.018762, abs=1e-6)
    assert opt.bs_theta(100, 100, 1.0, 0.05, 0.20) == pytest.approx(-6.414028, abs=1e-4)


def test_parity_and_greeks_by_finite_difference():
    S, K, T, r, q, s = 100.0, np.array([80.0, 100.0, 125.0]), 0.4, 0.03, 0.015, 0.3
    c, p = opt.bs_price(S, K, T, r, s, q, 1), opt.bs_price(S, K, T, r, s, q, -1)
    np.testing.assert_allclose(c - p, S * np.exp(-q * T) - K * np.exp(-r * T), atol=1e-10)
    np.testing.assert_allclose(opt.parity_forward(c, p, K, T, r), S * np.exp((r - q) * T), rtol=1e-12)
    np.testing.assert_allclose(opt.implied_div_yield(c, p, S, K, T, r), q, atol=1e-10)
    np.testing.assert_allclose(opt.implied_borrow(c, p, S, K, T, r, q=0.01), 0.005, atol=1e-10)
    h = 1e-4
    for cp in (1, -1):
        f = lambda S_=S, T_=T, s_=s: opt.bs_price(S_, K, T_, r, s_, q, cp)  # noqa: E731
        np.testing.assert_allclose(opt.bs_delta(S, K, T, r, s, q, cp), (f(S + h) - f(S - h)) / (2 * h), atol=1e-6)
        np.testing.assert_allclose(opt.bs_gamma(S, K, T, r, s, q), (f(S + h) - 2 * f() + f(S - h)) / h**2, atol=1e-4)
        np.testing.assert_allclose(opt.bs_vega(S, K, T, r, s, q), (f(s_=s + h) - f(s_=s - h)) / (2 * h), atol=1e-5)
        np.testing.assert_allclose(opt.bs_theta(S, K, T, r, s, q, cp), -(f(T_=T + h) - f(T_=T - h)) / (2 * h), atol=1e-5)


def test_bs_degenerate_and_pandas():
    assert opt.bs_price(110, 100, 0.0, 0.05, 0.2) == pytest.approx(10.0)
    assert opt.bs_price(90, 100, 0.0, 0.05, 0.2, cp=-1) == pytest.approx(10.0)
    S = pd.Series([90.0, 100.0, np.nan], index=list("abc"))
    px = opt.bs_price(S, 100.0, 0.5, 0.02, 0.25)
    assert isinstance(px, pd.Series) and list(px.index) == list("abc") and np.isnan(px["c"])


def test_implied_vol_round_trip():
    K = np.linspace(50, 200, 31)
    for T in (5 / 365, 0.25, 2.0):
        for sig in (0.05, 0.2, 0.8, 2.5):
            for cp in (1, -1):
                px = opt.bs_price(100.0, K, T, 0.03, sig, 0.01, cp)
                iv = opt.implied_vol(px, 100.0, K, T, 0.03, 0.01, cp)
                # deep wings can carry less time value than float precision: require recovery where vega is material
                mat = opt.bs_vega(100.0, K, T, 0.03, sig, 0.01) > 1e-6
                assert mat.sum() >= 1
                np.testing.assert_allclose(iv[mat], sig, rtol=1e-5)
                reprice = opt.bs_price(100.0, K, T, 0.03, np.where(np.isnan(iv), sig, iv), 0.01, cp)
                np.testing.assert_allclose(reprice, px, atol=1e-7)


def test_implied_vol_invalid():
    iv = opt.implied_vol(np.array([0.5, 200.0, np.nan, 5.0]), 100.0, 90.0, 0.5, 0.02)  # below intrinsic, above spot
    assert np.isnan(iv[:3]).all() and np.isnan(opt.implied_vol(5.0, 100.0, 100.0, 0.0, 0.02))
    frame = pd.DataFrame({"x": [8.0, 12.0], "y": [9.0, np.nan]})
    out = opt.implied_vol(frame, 100.0, 100.0, 1.0, 0.02)
    assert isinstance(out, pd.DataFrame) and np.isnan(out.loc[1, "y"]) and out.loc[0, "x"] > 0


def _equicorr_index_vol(w, s, rho):
    cov = rho * np.outer(s, s)
    np.fill_diagonal(cov, s**2)
    return float(np.sqrt(w @ cov @ w))


def test_implied_correlation_recovers_rho():
    rng = np.random.default_rng(0)
    n, rho = 12, 0.37
    w = rng.dirichlet(np.ones(n))
    s = rng.uniform(0.15, 0.6, n)
    assert opt.implied_correlation(_equicorr_index_vol(w, s, rho), w, s) == pytest.approx(rho, abs=1e-12)
    dates = pd.bdate_range("2024-01-01", periods=4)
    cols = [f"S{i}" for i in range(n)]
    rhos = np.array([0.1, 0.5, 0.9, 0.3])
    W = pd.DataFrame(rng.dirichlet(np.ones(n), size=4), index=dates, columns=cols)
    S = pd.DataFrame(rng.uniform(0.15, 0.6, (4, n)), index=dates, columns=cols)
    I = pd.Series([_equicorr_index_vol(W.iloc[i].values, S.iloc[i].values, rhos[i]) for i in range(4)], index=dates)
    np.testing.assert_allclose(opt.implied_correlation(I, W, S).values, rhos, atol=1e-12)
    # NaN handling: equal vols make the renormalized subset exact as well
    S2 = pd.DataFrame(0.3, index=dates, columns=cols)
    I2 = pd.Series([_equicorr_index_vol(np.full(n - 2, 1 / (n - 2)), np.full(n - 2, 0.3), r) for r in rhos], index=dates)
    S2.iloc[:, :2] = np.nan
    W2 = pd.DataFrame(1.0 / n, index=dates, columns=cols)
    np.testing.assert_allclose(opt.implied_correlation(I2, W2, S2).values, rhos, atol=1e-12)
    S2.iloc[0, :9] = np.nan  # coverage 3/12 < 0.5
    assert np.isnan(opt.implied_correlation(I2, W2, S2).iloc[0])


def test_realized_correlation_causal_and_accurate():
    rng = np.random.default_rng(1)
    n, T, rho = 8, 3000, 0.4
    cov = np.full((n, n), rho) + (1 - rho) * np.eye(n)
    vols = rng.uniform(0.01, 0.03, n)
    r = rng.standard_normal((T, n)) @ np.linalg.cholesky(cov).T * vols
    dates = pd.bdate_range("2010-01-01", periods=T)
    R = pd.DataFrame(r, index=dates, columns=[f"S{i}" for i in range(n)])
    w = pd.Series(rng.dirichlet(np.ones(n) * 5), index=R.columns)
    rc = opt.realized_correlation(R, w, window=2500)
    assert rc.iloc[-1] == pytest.approx(rho, abs=0.05)
    # exact identity check against the window's sample covariance
    win = R.iloc[-60:]
    c = win.cov().values
    sd = np.sqrt(np.diag(c))
    wv = w.values
    exact = (wv @ c @ wv - (wv**2 * sd**2).sum()) / ((wv * sd).sum() ** 2 - (wv**2 * sd**2).sum())
    assert opt.realized_correlation(R, w, window=60).iloc[-1] == pytest.approx(exact, abs=1e-10)
    # causal: truncating the sample does not change earlier values
    cut = opt.realized_correlation(R.iloc[:500], w, window=60)
    pd.testing.assert_series_equal(cut, opt.realized_correlation(R, w, window=60).iloc[:500])
    Wf = pd.DataFrame(np.tile(w.values, (T, 1)), index=dates, columns=R.columns)
    assert np.isfinite(opt.realized_correlation(R, Wf, window=60).iloc[-1])


def test_breakeven_and_box():
    assert opt.breakeven_daily_move(0.16) == pytest.approx(0.16 / np.sqrt(252))
    S, T, sig = 100.0, 30 / 365, 0.25
    straddle = opt.bs_price(S, S, T, 0.0, sig, 0.0, 1) + opt.bs_price(S, S, T, 0.0, sig, 0.0, -1)
    assert opt.straddle_implied_vol(straddle, S, T) == pytest.approx(sig, rel=0.01)
    assert opt.breakeven_daily_move(straddle=straddle, spot=S, T=T) == pytest.approx(sig / np.sqrt(252), rel=0.01)
    assert opt.straddle_breakeven_move(straddle, S) == pytest.approx(straddle / S)
    with pytest.raises(ValueError):
        opt.breakeven_daily_move()
    r, q, T = 0.045, 0.01, 0.75
    px = lambda K, cp: opt.bs_price(100.0, K, T, r, 0.3, q, cp)  # noqa: E731
    assert opt.box_spread_rate(px(90, 1), px(90, -1), px(110, 1), px(110, -1), 90, 110, T) == pytest.approx(r, abs=1e-10)


# ---------------------------------------------------------------- carry

def test_carry_identities():
    S, r, q, dte = 5000.0, 0.05, 0.015, 73
    F = carry.futures_fair_value(S, r, q, dte)
    assert F == pytest.approx(S * np.exp((r - q) * dte / 365))
    assert carry.basis_bps(F, S, r, q, dte) == pytest.approx(0.0, abs=1e-9)
    assert carry.basis_bps(F * 1.001, S, r, q, dte) == pytest.approx(10.0, abs=1e-9)
    assert carry.implied_financing_rate(F, S, q, dte) == pytest.approx(r)
    assert carry.implied_div_yield_from_future(F, S, r, dte) == pytest.approx(q)
    assert np.isnan(carry.implied_financing_rate(F, S, q, 0))
    idx = pd.bdate_range("2024-01-01", periods=3)
    s = pd.Series([5000.0, 5010.0, 4990.0], index=idx)
    d = pd.Series([30, 29, 28], index=idx)
    b = carry.basis_bps(carry.futures_fair_value(s, r, q, d), s, r, q, d)
    assert isinstance(b, pd.Series) and np.allclose(b, 0.0)


def test_etf_premium_and_band():
    assert carry.etf_premium_bps(100.05, 100.0) == pytest.approx(5.0)
    lo, hi = carry.creation_redemption_band_bps(1.0, 2.0, 2.0, 0.5, 0.5)
    assert (lo, hi) == (-5.0, 4.0)
    plo, phi = carry.creation_redemption_band(100.0, 1.0, 2.0, 2.0, 0.5, 0.5)
    assert plo == pytest.approx(99.95) and phi == pytest.approx(100.04)
    px = np.array([99.90, 99.97, 100.0, 100.03, 100.10])
    edge = carry.creation_redemption_edge_bps(px, 100.0, 1.0, 2.0, 2.0, 0.5, 0.5)
    np.testing.assert_allclose(edge, [-5.0, 0.0, 0.0, 0.0, 6.0], atol=1e-9)


# ---------------------------------------------------------------- costs

N = 60
DATES = pd.bdate_range("2024-01-02", periods=N)
TICKERS = ["BIG", "SMALL"]


def make_md(borrow: bool = False) -> MarketData:
    rng = np.random.default_rng(7)
    ret = rng.normal(0.0, [0.01, 0.03], size=(N, 2))
    close = pd.DataFrame(100 * np.exp(np.cumsum(ret, axis=0)), index=DATES, columns=TICKERS)
    dv = pd.DataFrame({"BIG": 2e9, "SMALL": 2e7}, index=DATES) * rng.uniform(0.8, 1.2, size=(N, 2))
    idx = pd.Series(5000 * np.exp(np.cumsum(rng.normal(0, 0.008, N))), index=DATES)
    dte = pd.Series([(40 - i) % 45 + 1 for i in range(N)], index=DATES, dtype=float)  # one roll inside the sample
    one = pd.Series(1.0, index=DATES)
    md = MarketData(
        dates=DATES, close=close, dollar_volume=dv, index_level=idx,
        index_weights=pd.DataFrame({"BIG": 0.7, "SMALL": 0.3}, index=DATES),
        etf_price=idx / 10, etf_nav=idx / 10, fut_price=idx * 1.002, fut_dte=dte,
        rate=one * 0.05, index_div_yield=one * 0.015,
        borrow_fee=pd.DataFrame({"BIG": 0.0025, "SMALL": 0.08}, index=DATES) if borrow else None,
    )
    md.validate()
    return md


def frame(value: float = 0.0, keys=("BIG", "SMALL", INDEX_KEY)) -> pd.DataFrame:
    return pd.DataFrame(value, index=DATES, columns=list(keys))


def make_out(stock=0.0, etf=0.0, future=0.0, option=0.0, short=None, gross=0.001) -> PatternOutput:
    tv = {"stock": frame(stock), "etf": frame(etf), "future": frame(future), "option": frame(option)}
    tv = {k: v for k, v in tv.items() if (v.values != 0).any()}
    return PatternOutput(pattern="t", gross=frame(gross), turnover=tv, signal=frame(1.0),
                         short_stock=None if short is None else frame(short))


def test_costs_non_negative_and_net_identity():
    md = make_md(borrow=True)
    out = make_out(stock=0.2, etf=0.1, future=0.1, option=0.05, short=0.5)
    cb = CostModel().apply(out, md)
    assert isinstance(cb, CostBreakdown)
    for f in (cb.spread, cb.impact, cb.borrow, cb.financing, cb.total):
        assert f.shape == out.gross.shape and f.index.equals(DATES) and (f.values >= 0).all()
        assert np.isfinite(f.values).all()
    pd.testing.assert_frame_equal(cb.total, cb.spread + cb.impact + cb.borrow + cb.financing)
    pd.testing.assert_frame_equal(cb.net, out.gross - cb.total)
    pd.testing.assert_frame_equal(sum(cb.by_leg.values()), cb.spread + cb.impact)
    assert (cb.total.mean() > 0).all() and set(cb.summary_bps().columns) >= {"spread", "impact", "total"}
    zero = CostModel().apply(make_out(), md)
    assert (zero.total.values == 0).all()


def test_costs_scale_with_turnover_and_liquidity():
    md = make_md()
    cm = CostModel(financing_spread=0.0)
    a, b = cm.apply(make_out(stock=0.1), md), cm.apply(make_out(stock=0.2), md)
    np.testing.assert_allclose(b.spread.values, 2 * a.spread.values, rtol=1e-12)   # spread linear in turnover
    np.testing.assert_allclose(b.impact.values, 2**1.5 * a.impact.values, rtol=1e-12)  # impact ~ turnover^1.5
    assert (b.total.values > a.total.values).all()
    # liquidity ordering: SMALL (20m ADV) costs more than BIG (2bn ADV); BIG pays the 1bp floor
    assert (a.total["SMALL"] > a.total["BIG"]).all()
    np.testing.assert_allclose(a.spread["BIG"].values, 0.1 * 1e-4, rtol=1e-12)
    assert a.spread["SMALL"].iloc[-1] == pytest.approx(0.1 * 1e-4 * np.sqrt(1e9 / md.dollar_volume["SMALL"].iloc[-20:].mean()))


def test_impact_grows_with_sqrt_of_size():
    md = make_md()
    cm = CostModel()
    out = make_out(stock=0.2)
    i1 = cm.apply(out, md, capital_usd=1e6).impact
    i4 = cm.apply(out, md, capital_usd=4e6).impact
    np.testing.assert_allclose(i4.values, 2.0 * i1.values, rtol=1e-12)  # per unit capital: sqrt(4) = 2
    # explicit square-root law on the last day for SMALL
    adv = md.dollar_volume["SMALL"].iloc[-20:].mean()
    sig = md.close["SMALL"].pct_change().iloc[-20:].std()
    assert i1["SMALL"].iloc[-1] == pytest.approx(0.2 * 0.5 * sig * np.sqrt(0.2 * 1e6 / adv), rel=1e-10)


def test_option_etf_future_and_carry_costs():
    md = make_md(borrow=True)
    cm = CostModel(financing_spread=0.0)
    o = cm.apply(make_out(option=0.05), md)
    np.testing.assert_allclose(o.total["BIG"].values, 0.05 * 0.004)
    np.testing.assert_allclose(o.total[INDEX_KEY].values, 0.05 * 0.0015)
    e = cm.apply(make_out(etf=0.3), md)
    np.testing.assert_allclose(e.spread.values, 0.3 * 0.5e-4)
    f = cm.apply(make_out(future=0.3), md)
    roll = md.fut_dte.diff() > 0
    assert roll.sum() == 1
    np.testing.assert_allclose(f.spread.loc[~roll].values, 0.3 * 0.25e-4)
    np.testing.assert_allclose(f.spread.loc[roll].values, 0.3 * 0.25e-4 + 1.0 * 0.5e-4)  # held proxy capped at 1x
    b = cm.apply(make_out(short=0.5), md)
    np.testing.assert_allclose(b.borrow["SMALL"].values, 0.5 * 0.08 / 252)
    np.testing.assert_allclose(b.borrow["BIG"].values, 0.5 * 0.0025 / 252)
    np.testing.assert_allclose(b.borrow[INDEX_KEY].values, 0.5 * 0.003 / 252)  # default fee
    np.testing.assert_allclose(cm.apply(make_out(short=0.5), make_md()).borrow.values, 0.5 * 0.003 / 252)
    fin = CostModel().apply(make_out(stock=0.5), md).financing
    assert fin.iloc[0].eq(0).all() and fin.iloc[-1, 0] == pytest.approx(2.0 * 0.004 / 252)


def test_costs_are_causal():
    md, out = make_md(borrow=True), make_out(stock=0.2, etf=0.1, future=0.1, option=0.05, short=0.5)
    full = CostModel().apply(out, md).total
    k = 35
    cut_out = PatternOutput(pattern="t", gross=out.gross.iloc[:k], turnover={a: v.iloc[:k] for a, v in out.turnover.items()},
                            signal=out.signal.iloc[:k], short_stock=out.short_stock.iloc[:k])
    pd.testing.assert_frame_equal(CostModel().apply(cut_out, md.upto(k - 1)).total, full.iloc[:k])


def test_scaled_and_breakeven():
    md, out = make_md(), make_out(stock=0.2, option=0.05, short=0.3)
    cm = CostModel()
    pd.testing.assert_frame_equal(cm.scaled(2.0).apply(out, md).total, 2.0 * cm.apply(out, md).total, check_exact=False)
    assert cm.mult["stock"] == 1.0  # original untouched
    be = cm.breakeven_edge_bps({"stock": 1.0, "future": 1.0})
    manual = 2 * 1e4 * (1.0 * (1e-4 + 0.5 * 0.02 * np.sqrt(1e6 / 1e9)) + 1.0 * (0.25e-4 + 0.5 * 0.01 * np.sqrt(1e6 / 1e11)))
    assert be == pytest.approx(manual)
    assert cm.breakeven_edge_bps({"option": 0.1}, round_trip=False) == pytest.approx(0.1 * 0.004 * 1e4)
    assert cm.breakeven_edge_bps({"option": 0.1}, index_key=True, round_trip=False) == pytest.approx(0.1 * 0.0015 * 1e4)
    assert cm.breakeven_edge_bps({"stock": 1.0}, adv_usd=1e7) > cm.breakeven_edge_bps({"stock": 1.0})
    assert cm.scaled(3.0).breakeven_edge_bps({"stock": 1.0}) == pytest.approx(3 * cm.breakeven_edge_bps({"stock": 1.0}))
    with pytest.raises(ValueError):
        cm.breakeven_edge_bps({"swap": 1.0})


def test_capacity():
    md = make_md()
    cm = CostModel()
    cap = cm.capacity_usd(make_out(stock=0.25), md, max_adv_frac=0.02)
    assert cap["BIG"] > cap["SMALL"] > 0
    adv = md.dollar_volume["SMALL"].rolling(20, min_periods=1).mean()
    assert cap["SMALL"] == pytest.approx(0.02 / (0.25 / adv).quantile(0.95))
    assert cap[INDEX_KEY] == pytest.approx(0.02 * 2e10 / 0.25)
    assert cm.capacity_usd(make_out(stock=0.25), md, max_adv_frac=0.04)["SMALL"] == pytest.approx(2 * cap["SMALL"])
    assert cm.capacity_usd(make_out(stock=0.25, option=0.05), md)["BIG"] == pytest.approx(0.02 * 5e6 / 0.05)
    assert cm.capacity_usd(make_out(), md).isna().all()


def test_recalibrate_moves_toward_observed_ratio():
    rng = np.random.default_rng(3)
    n = 80
    model = rng.uniform(1.0, 5.0, n)
    fills = pd.DataFrame({"leg": "stock", "key": "BIG", "notional": 1e5, "model_cost_bps": model,
                          "realized_cost_bps": model * 1.8 * rng.uniform(0.95, 1.05, n)})
    fills.loc[0, "realized_cost_bps"] = 1e6  # outlier must not matter
    opt_fills = pd.DataFrame({"leg": "option", "key": "BIG", "notional": 1e3, "model_cost_bps": [40.0] * 5,
                              "realized_cost_bps": [20.0] * 5})
    cm = CostModel()
    new = cm.recalibrate(pd.concat([fills, opt_fills], ignore_index=True))
    assert cm.mult["stock"] == 1.0 and new is not cm
    w = n / (n + 20)
    assert 1.0 < new.mult["stock"] < 1.8
    assert new.mult["stock"] == pytest.approx(w * 1.8 + (1 - w), rel=0.02)
    assert new.mult["option"] == pytest.approx(0.2 * 0.5 + 0.8)      # 5 fills: weight 5/25
    assert new.mult["etf"] == 1.0 and new.mult["future"] == 1.0      # no fills, unchanged
    # more fills move the multiplier closer; repeated recalibration compounds
    few = cm.recalibrate(fills.iloc[1:6])
    assert 1.0 < few.mult["stock"] < new.mult["stock"]
    assert new.recalibrate(fills).mult["stock"] > new.mult["stock"]
    # applied costs follow the multiplier
    md, out = make_md(), make_out(stock=0.2)
    assert new.apply(out, md).by_leg["stock"].values.sum() == pytest.approx(
        new.mult["stock"] * cm.apply(out, md).by_leg["stock"].values.sum())
    assert cm.recalibrate(fills.iloc[:0]).mult == cm.mult
    with pytest.raises(ValueError):
        cm.recalibrate(pd.DataFrame({"leg": ["stock"]}))
