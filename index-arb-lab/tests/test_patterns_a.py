"""Tests for the carry, statarb and event patterns (cash_futures_basis ... lead_lag).

The fixture is a small self-contained toy market with edges planted on purpose:
AR(1) futures basis noise, AR(1) ETF premium, OU idiosyncratic residuals, a lagged factor loading
on four names, and drift then reversal around index add and delete events.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from arblab.patterns.cash_futures_basis import CashFuturesBasis, fut_returns, hysteresis_state
from arblab.patterns.etf_nav_premium import EtfNavPremium
from arblab.patterns.index_rebalance import IndexRebalance
from arblab.patterns.lead_lag import LeadLag
from arblab.patterns.residual_reversion import ResidualReversion
from arblab.patterns.sparse_basket_arb import SparseBasketArb, tracking_weights
from arblab.types import INDEX_KEY, LEG_CLASSES, MarketData

T, N = 600, 12
LAGGERS = 4          # first 4 tickers load on yesterday's factor return
EVENT_GAP = 6        # sessions between announce and effective


def _ar1(rng: np.random.Generator, n: int, phi: float, sd: float) -> np.ndarray:
    out = np.zeros(n)
    eps = rng.normal(0.0, sd, n)
    for i in range(1, n):
        out[i] = phi * out[i - 1] + eps[i]
    return out


def make_md(seed: int = 7) -> MarketData:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-04", periods=T)
    tickers = [f"S{i:02d}" for i in range(N)]
    factor = rng.normal(0.0003, 0.01, T)
    betas = rng.uniform(0.7, 1.3, N)
    ou = np.column_stack([_ar1(rng, T, 0.9, 0.008) for _ in range(N)])
    idio = np.vstack([np.zeros(N), np.diff(ou, axis=0)])
    rets = factor[:, None] * betas[None, :] + idio
    lag_f = np.concatenate([[0.0], factor[:-1]])
    rets[:, :LAGGERS] += 0.5 * lag_f[:, None]

    events = []
    for k, a in enumerate(range(150, 560, 45)):
        j = LAGGERS + 2 + (k % (N - LAGGERS - 2))
        sign = 1.0 if k % 2 == 0 else -1.0
        e = a + EVENT_GAP
        rets[a + 1: e, j] += sign * 0.012           # drift, announce close to pre-effective close
        rets[e + 1: e + 6, j] -= sign * 0.006       # reversal after the effective close
        events.append({"ticker": tickers[j], "announce_date": dates[a], "effective_date": dates[e],
                       "kind": "add" if sign > 0 else "delete", "demand_adv": sign * 3.0})
    rets[0] = 0.0

    close = pd.DataFrame(100.0 * np.cumprod(1.0 + rets, axis=0), index=dates, columns=tickers)
    caps = rng.uniform(1.0, 10.0, N)
    w = close * caps
    weights = w.div(w.sum(axis=1), axis=0)
    idx_ret = (weights.shift(1) * close.pct_change()).sum(axis=1)
    index_level = 1000.0 * (1.0 + idx_ret).cumprod()
    etf_nav = index_level / 10.0
    etf_price = etf_nav * (1.0 + _ar1(rng, T, 0.8, 0.0004))
    step = np.arange(T) % 63
    fut_dte = pd.Series(np.round((62 - step) * 365.0 / 252.0) + 1.0, index=dates)
    rate = pd.Series(0.03, index=dates)
    div = pd.Series(0.015, index=dates)
    fut_price = index_level * np.exp((rate - div) * fut_dte / 365.0) * (1.0 + _ar1(rng, T, 0.8, 0.0005))
    md = MarketData(
        dates=dates, close=close,
        dollar_volume=pd.DataFrame(1e8, index=dates, columns=tickers),
        index_level=index_level, index_weights=weights, etf_price=etf_price, etf_nav=etf_nav,
        fut_price=fut_price, fut_dte=fut_dte, rate=rate, index_div_yield=div,
        index_events=pd.DataFrame(events),
    )
    md.validate()
    return md


@pytest.fixture(scope="module")
def md() -> MarketData:
    return make_md()


PATTERNS = {
    "cash_futures_basis": (CashFuturesBasis, {}),
    "etf_nav_premium": (EtfNavPremium, {}),
    "sparse_basket_arb": (SparseBasketArb, {"top_k": N}),
    "index_rebalance": (IndexRebalance, {}),
    "residual_reversion": (ResidualReversion, {}),
    "lead_lag": (LeadLag, {}),
}
INDEX_LEVEL = {"cash_futures_basis", "etf_nav_premium", "sparse_basket_arb"}


@pytest.fixture(scope="module")
def outputs(md):
    return {name: cls(**kw).run(md) for name, (cls, kw) in PATTERNS.items()}


@pytest.mark.parametrize("name", list(PATTERNS))
def test_contract_metadata(name):
    cls, _ = PATTERNS[name]
    assert cls.name == name == cls.__module__.rsplit(".", 1)[-1]
    assert cls.family in {"carry", "statarb", "event", "vol"}
    assert cls.legs and set(cls.legs) <= set(LEG_CLASSES)
    assert cls.thesis and cls.failure_mode
    grid = cls.param_grid()
    assert 3 <= len(grid) <= 6
    assert all(set(g) == set(cls.default_params()) for g in grid)
    for text in (cls.thesis, cls.failure_mode, cls.__doc__ or ""):
        assert "\u2014" not in text


@pytest.mark.parametrize("name", list(PATTERNS))
def test_shapes_and_no_nan(name, md, outputs):
    out = outputs[name]
    cols = [INDEX_KEY] if name in INDEX_LEVEL else md.tickers
    frames = {"gross": out.gross, "signal": out.signal, **{f"to_{k}": v for k, v in out.turnover.items()}}
    if out.short_stock is not None:
        frames["short_stock"] = out.short_stock
    for label, f in frames.items():
        assert f.index.equals(md.dates), label
        assert list(f.columns) == cols, label
        assert np.isfinite(f.to_numpy()).all(), label
    assert out.pattern == name
    assert set(out.turnover) == set(PATTERNS[name][0].legs)
    for f in out.turnover.values():
        assert (f.to_numpy() >= 0).all()
    if out.short_stock is not None:
        assert (out.short_stock.to_numpy() >= 0).all()
    assert (out.gross.iloc[0] == 0).all()
    assert np.abs(out.signal.to_numpy()).sum() > 0, "pattern never trades on the toy market"


@pytest.mark.parametrize("name", list(PATTERNS))
def test_truncation_invariance(name, md, outputs):
    cls, kw = PATTERNS[name]
    full = outputs[name]
    for cut in (233, 388, 517):
        part = cls(**kw).run(md.upto(cut))
        t = md.dates[cut]
        assert len(part.gross) == cut + 1
        for attr in ("gross", "signal"):
            a, b = getattr(part, attr), getattr(full, attr).loc[:t]
            assert a.index.equals(b.index)
            assert np.allclose(a.to_numpy(), b.to_numpy(), atol=1e-10, rtol=0.0), (name, attr, cut)
        for leg in full.turnover:
            # the last truncated row is included: no decision may depend on later rows
            assert np.allclose(part.turnover[leg].to_numpy(), full.turnover[leg].loc[:t].to_numpy(),
                               atol=1e-10, rtol=0.0), (name, leg, cut)


@pytest.mark.parametrize("name", list(PATTERNS))
def test_flat_signal_means_zero_turnover(name, md):
    cls, kw = PATTERNS[name]
    if name == "index_rebalance":
        flat_md = replace(md, index_events=md.index_events.iloc[0:0])
        out = cls(**kw).run(flat_md)
    else:
        out = cls(**{**kw, "entry": 1e9, "exit": 0.0}).run(md)
    assert (out.signal.to_numpy() == 0).all()
    assert (out.gross.to_numpy() == 0).all()
    for f in out.turnover.values():
        assert (f.to_numpy() == 0).all()
    if out.short_stock is not None:
        assert (out.short_stock.to_numpy() == 0).all()


@pytest.mark.parametrize("name", list(PATTERNS))
def test_turnover_only_when_position_changes(name, md, outputs):
    out = outputs[name]
    pos = out.meta["position"]
    quiet = (pos.diff().abs().fillna(pos.abs()) == 0) & (pos == 0)
    for f in out.turnover.values():
        assert (f.to_numpy()[quiet.to_numpy()] == 0).all()


@pytest.mark.parametrize("name", list(PATTERNS))
def test_planted_edge_gross_mean_positive(name, outputs):
    """Soft sanity check: the toy market has an edge planted for every pattern."""
    g = outputs[name].gross
    assert g.to_numpy().mean() > 0, f"{name}: mean gross {g.to_numpy().mean():.2e}"


def test_lead_lag_edge_is_in_the_planted_names(md, outputs):
    g = outputs["lead_lag"].gross.sum()
    assert g.iloc[:LAGGERS].sum() > 0
    assert g.iloc[:LAGGERS].sum() > g.iloc[LAGGERS:].sum()


def test_hysteresis_state_machine():
    z = pd.Series([0.0, 1.0, 2.1, 1.0, 0.6, 0.4, 1.0, -2.5, -1.0, 0.2, np.nan, -3.0, 3.0])
    got = hysteresis_state(z, entry=2.0, exit=0.5).tolist()
    assert got == [0, 0, 1, 1, 1, 0, 0, -1, -1, 0, 0, -1, 1]
    with pytest.raises(ValueError):
        hysteresis_state(z, entry=1.0, exit=2.0)


def test_fut_returns_patches_roll_days(md):
    r = fut_returns(md)
    roll = md.fut_dte.diff() > 0
    assert roll.sum() >= 8
    raw = md.fut_price.pct_change()
    # the raw series jumps by about the carry at each roll, the patched one does not
    assert (raw[roll] - md.index_level.pct_change()[roll]).abs().mean() > 0.002
    assert (r[roll] - md.index_level.pct_change()[roll]).abs().max() < 5e-4
    assert np.allclose(r[~roll].dropna(), raw[~roll].dropna())


def test_tracking_weights_nonnegative_normalized():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.01, (120, 5))
    true_w = np.array([0.4, 0.3, 0.2, 0.1, 0.0])
    w = tracking_weights(x, x @ true_w, np.full(5, 0.2), ridge=1e-6)
    assert (w >= 0).all() and abs(w.sum() - 1.0) < 1e-12
    assert np.allclose(w, true_w, atol=1e-3)


def test_sparse_basket_meta_and_weights(md, outputs):
    out = outputs["sparse_basket_arb"]
    w = out.meta["weights"]
    assert (w.to_numpy() >= 0).all()
    sums = w.sum(axis=1)
    assert set(np.round(sums.unique(), 10)) <= {0.0, 1.0}
    assert out.meta["n_rebalances"] > 5
    assert 0.0 <= out.meta["tracking_error_ann"] < 0.05
    sparse = SparseBasketArb(top_k=4).run(md)
    assert (sparse.meta["weights"] > 0).sum(axis=1).max() <= 4
    assert sparse.meta["tracking_error_ann"] > out.meta["tracking_error_ann"]


def test_index_rebalance_positions_follow_the_event_clock(md):
    pat = IndexRebalance()
    pos = pat.positions(md)
    ev = md.index_events.iloc[0]
    a, e = md.dates.get_loc(ev["announce_date"]), md.dates.get_loc(ev["effective_date"])
    col = pos[ev["ticker"]]
    assert (col.iloc[:a] == 0).all()                       # nothing before the announcement
    assert (col.iloc[a: e - 1] == 1.0).all()               # full size, demand 3 ADV vs ref 2
    assert col.iloc[e - 1] == 0.0                          # flat over the effective open
    assert (col.iloc[e: e + 5] == -0.5).all()              # reversal at half size
    assert col.iloc[e + 5] == 0.0
    out = pat.run(md)
    assert (out.short_stock.to_numpy() <= 1.0).all()
    assert out.short_stock[ev["ticker"]].iloc[e + 1] == 0.5


def test_residual_reversion_half_life_filter(md):
    none = ResidualReversion(hl_min=1000.0, hl_max=2000.0).run(md)
    assert (none.signal.to_numpy() == 0).all()
    out = ResidualReversion().run(md)
    hl = out.meta["half_life"].stack()
    assert 2.0 < hl.median() < 15.0                        # planted OU half-life is about 6.6 days
