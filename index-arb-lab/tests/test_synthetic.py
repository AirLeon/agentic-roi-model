"""Tests for the synthetic market simulator: contract, determinism, null efficiency, planted edges."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest

from arblab.data.synthetic import ALL_EDGES, null_market, simulate_market
from arblab.types import MarketData

OPTIONAL = ("iv30", "index_iv30", "skew25", "index_skew25", "implied_fwd_gap", "borrow_fee", "earnings",
            "index_events", "sector")


@pytest.fixture(scope="module")
def planted() -> MarketData:
    return simulate_market(seed=3)


@pytest.fixture(scope="module")
def null() -> MarketData:
    return null_market(seed=3)


def _ac1(x) -> float:
    x = np.asarray(x, dtype=float)
    return float(np.corrcoef(x[:-1], x[1:])[0, 1])


def _basis(md: MarketData) -> pd.Series:
    fair = md.index_level * np.exp((md.rate - md.index_div_yield) * md.fut_dte / 365.0)
    return md.fut_price / fair - 1.0


def _premium(md: MarketData) -> pd.Series:
    return md.etf_price / md.etf_nav - 1.0


def _var_gap(md: MarketData, cols=None) -> float:
    """Mean of (iv^2 - realized variance over the next 21 sessions), relative to mean iv^2."""
    cols = md.tickers if cols is None else cols
    r2 = md.close[cols].pct_change().pow(2)
    fwd = 252.0 * r2.rolling(21).mean().shift(-21)
    iv2 = md.iv30[cols].pow(2)
    ok = fwd.notna().values
    return float((iv2.values[ok] - fwd.values[ok]).mean() / iv2.values[ok].mean())


def _resid(md: MarketData) -> pd.DataFrame:
    """Stock return minus truth beta times index return (test-only use of the true beta)."""
    r = md.close.pct_change()
    return r.sub(np.outer(md.index_level.pct_change(), md.meta["truth"]["beta"]))


def test_contract_and_fields(planted, null):
    for md in (planted, null):
        md.validate()
        assert md.has(*OPTIONAL)
        assert len(md.dates) == 1500 and len(md.tickers) == 60
        for name in MarketData._PANEL:
            assert np.isfinite(np.asarray(getattr(md, name), dtype=float)).all(), name
        assert np.allclose(md.index_weights.sum(axis=1), 1.0)
        assert (md.close > 0).all().all() and (md.iv30 > 0).all().all() and (md.fut_dte >= 0).all()
        assert md.earnings.dtypes.eq(bool).all()
        assert set(md.sector.index) == set(md.tickers)
    assert planted.meta["edges"] == ALL_EDGES and set(planted.meta["planted"]) == set(ALL_EDGES)
    assert null.meta["edges"] == () and null.meta["planted"] == {}


def test_levels_plausible(null):
    assert abs(null.rate.mean() - 0.04) < 0.01
    assert abs(null.index_div_yield.mean() - 0.013) < 0.005
    assert np.allclose(null.etf_nav.iloc[0], null.index_level.iloc[0] / 10.0)
    assert 0.08 < null.index_iv30.mean() < 0.30
    assert 0.15 < null.iv30.mean().mean() < 0.50
    assert (null.borrow_fee.iloc[-1] > 0.01).sum() >= 1
    assert np.isclose(null.borrow_fee.median().median(), 0.0025)
    assert null.fut_dte.max() <= 100 and (null.fut_dte == 0).sum() >= 20
    per_year = null.earnings.sum().mean() / (1500 / 252)
    assert 3.5 < per_year < 4.5


def test_index_matches_weighted_returns(null):
    r = null.close.pct_change()
    exp = (null.index_weights.shift(1) * r).sum(axis=1) - null.index_div_yield.shift(1) / 252.0
    got = null.index_level.pct_change()
    assert np.allclose(got.iloc[1:], exp.iloc[1:], atol=1e-12)


def test_events_schema(planted):
    ev = planted.index_events
    assert list(ev.columns) == ["ticker", "announce_date", "effective_date", "kind", "demand_adv"]
    assert 15 <= len(ev) <= 30 and set(ev["kind"]) == {"add", "delete"}
    pos = {d: i for i, d in enumerate(planted.dates)}
    lag = np.array([pos[e] - pos[a] for a, e in zip(ev["announce_date"], ev["effective_date"])])
    assert lag.min() >= 5 and lag.max() <= 10
    assert (np.sign(ev["demand_adv"]) == np.where(ev["kind"] == "add", 1, -1)).all()
    row = ev[ev["kind"] == "add"].iloc[0]
    w = planted.index_weights[row["ticker"]]
    assert (w[w.index < row["effective_date"]] == 0).all() and (w[w.index >= row["effective_date"]] > 0).all()


def test_deterministic_and_seed_sensitive():
    a = simulate_market(n_days=300, n_stocks=24, seed=11)
    b = simulate_market(n_days=300, n_stocks=24, seed=11)
    c = simulate_market(n_days=300, n_stocks=24, seed=12)
    for name in MarketData._PANEL:
        pd.testing.assert_frame_equal(pd.DataFrame(getattr(a, name)), pd.DataFrame(getattr(b, name)))
    pd.testing.assert_frame_equal(a.index_events, b.index_events)
    assert not np.allclose(a.close.values, c.close.values)


def test_edges_switch_independently():
    base = null_market(n_days=400, n_stocks=24, seed=5)
    one = simulate_market(n_days=400, n_stocks=24, seed=5, edges={"etf_premium_mr"})
    assert one.meta["edges"] == ("etf_premium_mr",)
    pd.testing.assert_frame_equal(base.close, one.close)
    pd.testing.assert_series_equal(base.fut_price, one.fut_price)
    pd.testing.assert_frame_equal(base.iv30, one.iv30)
    assert not np.allclose(base.etf_price, one.etf_price)
    with pytest.raises(ValueError):
        simulate_market(n_days=100, n_stocks=12, edges={"nope"})
    with pytest.raises(TypeError):
        simulate_market(n_days=100, n_stocks=12, not_a_param=1)


def test_null_basis_and_premium_are_white(null):
    b, pr = _basis(null), _premium(null)
    assert abs(_ac1(b)) < 0.08 and abs(_ac1(pr)) < 0.08
    assert b.std() < 3e-4 and pr.std() < 3e-4


def test_planted_basis_and_premium_persist(planted):
    b, pr = _basis(planted), _premium(planted)
    assert _ac1(b) > 0.7 and _ac1(pr) > 0.6
    assert 8e-4 < b.std() < 25e-4 and 5e-4 < pr.std() < 18e-4


def test_null_iv_unbiased(null):
    assert abs(_var_gap(null)) < 0.05
    iv2 = null.index_iv30.pow(2)
    fwd = 252.0 * null.index_level.pct_change().pow(2).rolling(21).mean().shift(-21)
    ok = fwd.notna()
    assert abs((iv2[ok] - fwd[ok]).mean() / iv2[ok].mean()) < 0.15


def test_planted_vrp_and_corr_premium(planted, null):
    vt = planted.meta["planted"]["vrp"]["tickers"]
    assert _var_gap(planted, vt) > 0.10
    gap_pts = (planted.iv30[vt] - null.iv30[vt]).mean().mean()
    assert 0.02 < gap_pts < 0.04
    rich = (planted.index_iv30.pow(2) - null.index_iv30.pow(2)).mean() / null.index_iv30.pow(2).mean()
    assert rich > 0.10
    assert abs(planted.meta["truth"]["corr_premium"].mean() - 0.08) < 0.03
    assert (null.meta["truth"]["corr_premium"] == 0).all()


def test_residual_ou_and_lead_lag(planted, null):
    ou = planted.meta["planted"]["residual_ou"]["tickers"]

    def vr20(md):
        """Variance ratio of 20-day to 1-day residual returns (1 = random walk, below 1 = reverting)."""
        e = _resid(md)[ou].iloc[1:]
        return float((e.rolling(20).sum().var() / (20.0 * e.var())).mean())

    assert vr20(planted) < 0.90 and abs(vr20(null) - 1.0) < 0.10

    ll = planted.meta["planted"]["lead_lag"]["tickers"]

    def slope(md):
        x = md.index_level.pct_change().shift(1).iloc[2:]
        yv = _resid(md)[ll].mean(axis=1).iloc[2:]
        return float(np.polyfit(x, yv, 1)[0])

    assert slope(planted) - slope(null) > 0.05 and abs(slope(null)) < 0.04


def test_rebalance_drift(planted, null):
    def run_up(md):
        px, pos = md.close, {d: i for i, d in enumerate(md.dates)}
        out = []
        for _, e in md.index_events.iterrows():
            a, f = pos[e["announce_date"]], pos[e["effective_date"]]
            idx = md.index_level.iloc[f] / md.index_level.iloc[a] - 1.0
            beta = md.meta["truth"]["beta"][e["ticker"]]
            out.append(np.sign(e["demand_adv"]) * (px[e["ticker"]].iloc[f] / px[e["ticker"]].iloc[a] - 1.0 - beta * idx))
        return float(np.mean(out))

    pd.testing.assert_frame_equal(planted.index_events, null.index_events)
    assert run_up(planted) - run_up(null) > 0.02
    assert abs(run_up(null)) < 0.03


def test_borrow_gap(planted, null):
    dev_n = null.implied_fwd_gap + null.borrow_fee
    assert abs(dev_n.mean().mean()) < 2e-4 and abs(np.mean([_ac1(dev_n[t]) for t in null.tickers])) < 0.03
    gt = planted.meta["planted"]["borrow_gap"]["tickers"]
    dev_p = (planted.implied_fwd_gap + planted.borrow_fee)[gt]
    assert np.mean([_ac1(dev_p[t]) for t in gt]) > 0.8
    assert 0.005 < dev_p.std().mean() < 0.02


def test_earnings_implied_move(planted, null):
    """Implied earnings variance = IV^2 step into the window; ratio to the true jump variance."""
    def ratio(md, cols):
        e = md.earnings[cols]
        pre = md.iv30[cols].shift(1)[e]          # close before the event: event inside the window
        post = md.iv30[cols][e]                  # close after: event out of the window
        implied = ((pre.pow(2) - post.pow(2)) * 21.0 / 252.0).mean()
        return float((implied / md.meta["truth"]["earnings_jump_sd"][cols].pow(2)).mean())

    et = planted.meta["planted"]["earnings_rich"]["tickers"]
    assert abs(ratio(null, et) - 1.0) < 0.25
    assert ratio(planted, et) - ratio(null, et) > 0.25
    r = null.close.pct_change().values[1:]
    e = null.earnings.values[1:]
    assert r[e].std() > 2.0 * r[~e].std()


def test_skew(planted, null):
    st = planted.meta["planted"]["skew_mr"]["tickers"]
    sp_n = null.skew25[st].sub(null.index_skew25, axis=0)
    sp_p = planted.skew25[st].sub(planted.index_skew25, axis=0)
    assert sp_p.std().mean() > 3.0 * sp_n.diff().std().mean() / np.sqrt(2.0)
    # spread predicts the next-day return in the planted world only
    def pred(md, sp):
        z = sp - sp.rolling(60).mean()
        nxt = md.close[st].pct_change().shift(-1)
        ok = (z.notna() & nxt.notna()).values
        return float(np.corrcoef(z.values[ok], nxt.values[ok])[0, 1])

    assert pred(planted, sp_p) - pred(null, sp_n) > 0.02 and abs(pred(null, sp_n)) < 0.025


def test_upto(planted):
    cut = planted.upto(700)
    cut.validate()
    assert len(cut.dates) == 701 and cut.dates[-1] == planted.dates[700]
    assert (pd.to_datetime(cut.index_events["announce_date"]) <= planted.dates[700]).all()
    assert 0 < len(cut.index_events) < len(planted.index_events)
    pd.testing.assert_frame_equal(cut.close, planted.close.iloc[:701])
    by_date = planted.upto(planted.dates[700])
    pd.testing.assert_series_equal(by_date.fut_price, cut.fut_price)


def test_small_panels_and_runtime():
    md = simulate_market(n_days=60, n_stocks=8, seed=1)
    md.validate()
    assert len(md.index_events) == 0 and list(md.index_events.columns)[0] == "ticker"
    t0 = time.perf_counter()
    simulate_market()
    assert time.perf_counter() - t0 < 3.0
