"""Offline tests for arblab.data.live (no network: fetchers are injected or monkeypatched)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from arblab.data import adapters as ad
from arblab.data import live
from arblab.patterns import registry

N = 320
DATES = pd.bdate_range("2023-01-02", periods=N)
STOCKS = ["AAPL", "AMZN", "GOOGL", "GS", "IBM", "BRK.B", "XOM", "NEWCO", "GAPPY"]
SECTORS = {"AAPL": "Information Technology", "AMZN": "Consumer Discretionary", "GOOGL": "Communication Services",
           "GS": "Financials", "IBM": "Information Technology", "BRK.B": "Financials", "XOM": "Energy"}


def bars(dates, close, volume=1e6, adj=None) -> pd.DataFrame:
    close = pd.Series(close, index=dates, dtype=float)
    return pd.DataFrame({"open": close, "high": close, "low": close, "close": close,
                         "adjclose": close if adj is None else pd.Series(adj, index=dates, dtype=float),
                         "volume": float(volume), "dividend": 0.0, "split": 1.0}, index=dates)


def make_world(seed: int = 3) -> dict:
    """Yahoo-style frames keyed by Yahoo symbol, with an in-progress bar after the last full session."""
    rng = np.random.default_rng(seed)
    mkt = rng.normal(0.0004, 0.01, N)
    idx = 4000 * np.exp(np.cumsum(mkt))
    px = {"^GSPC": bars(DATES, idx, 0), "SPY": bars(DATES, idx * 0.1, 5e7, adj=idx * 0.099),
          "^IRX": bars(DATES, np.linspace(1.0, 5.0, N), 0), "^VIX": bars(DATES, 15 + 5 * rng.random(N), 0),
          "ES=F": bars(DATES, idx * 1.004, 1e6)}
    for i, t in enumerate(STOCKS):
        beta = 0.6 + 0.2 * i
        ret = beta * mkt + rng.normal(0, 0.012, N)
        c = 50 * (i + 1) * np.exp(np.cumsum(ret))
        px[ad.yahoo_symbol(t)] = bars(DATES, c, 1e6 * (i + 1), adj=c * 0.97)
    px["NEWCO"] = px["NEWCO"].iloc[150:]                                     # short history
    px["GAPPY"] = px["GAPPY"].drop(DATES[40:60])                             # 6% of sessions missing
    px["XOM"] = px["XOM"].drop(DATES[100])                                   # one missing session: kept, filled
    for t, sym in live.VOL_INDEX.items():
        px[sym] = bars(DATES, 25 + 10 * rng.random(N), 0)
    px["^VXAPL"] = px["^VXAPL"].drop(DATES[200:202])                         # 2-session gap: forward filled
    px["^VXGS"] = px["^VXGS"].drop(DATES[220:225])                           # 5-session gap: 2 sessions dropped
    px["^VXIBM"].loc[DATES[250], "close"] = 0.0                              # a zero print is missing, then filled
    for k, sym in live.MARKET_STATE.items():
        px[sym] = bars(DATES, 20.0 + rng.random(N), 0)
    px["^DSPX"] = px["^DSPX"].iloc[160:]
    return px


def fetchers(px: dict, calls: list | None = None):
    def fetch_prices(symbols, range="5y", **kw):
        symbols = list(symbols)
        if calls is not None:
            calls.append(symbols)
        return {s: px[ad.yahoo_symbol(s)] for s in symbols if ad.yahoo_symbol(s) in px}

    def fetch_holdings(**kw):
        w = [0.07, 0.04, 0.03, 0.005, 0.004, 0.02, 0.01, 0.009, 0.008]
        return pd.DataFrame({"ticker": STOCKS, "name": STOCKS, "weight": w})

    def fetch_sectors(**kw):
        return pd.DataFrame({"ticker": list(SECTORS), "name": list(SECTORS), "sector": list(SECTORS.values()),
                             "weight": np.nan})

    return dict(fetch_prices=fetch_prices, fetch_holdings=fetch_holdings, fetch_sectors=fetch_sectors)


@pytest.fixture(scope="module")
def panels() -> dict:
    return live.build_live_panels(n_stocks=9, asof=DATES[-2], **fetchers(make_world()))


# ---------------------------------------------------------------- equity panel
def test_equity_panel_contract(panels):
    md, q = panels["equity"], panels["quality"]
    md.validate()
    assert md.dates[-1] == DATES[-2]                                         # the in-progress bar is dropped
    assert md.tickers == ["AAPL", "AMZN", "GOOGL", "BRK.B", "XOM", "GS", "IBM"]   # by weight, bad names dropped
    assert set(q["dropped"]) == {"NEWCO", "GAPPY"}
    assert "short history" in q["dropped"]["NEWCO"] and "missing bars" in q["dropped"]["GAPPY"]
    assert q["requested"] == 9 and q["kept"] == 7 and q["symbol_map"] == {"BRK.B": "BRK-B"}
    assert q["missing_share"]["GAPPY"] == pytest.approx(20 / (N - 1)) and q["missing_share"]["AAPL"] == 0.0
    w = md.index_weights
    assert np.allclose(w.sum(axis=1), 1.0) and (w.nunique() == 1).all()      # static, renormalized
    assert w["AAPL"].iloc[0] == pytest.approx(0.07 / 0.179) and md.meta["weights_coverage"] == pytest.approx(0.179)
    assert md.meta["weights_static"] is True and "biased" in md.meta["weights_note"]
    assert md.sector["BRK.B"] == "Financials" and md.sector["XOM"] == "Energy"
    assert md.meta["source"] == "live" and md.meta["panel"] == "equity"
    for name in ("index_events", "earnings", "skew25", "index_skew25", "implied_fwd_gap", "borrow_fee", "iv30"):
        assert getattr(md, name) is None
    assert not md.close.isna().any().any()                                   # XOM's missing session is filled
    assert md.dollar_volume.loc[DATES[100], "XOM"] == 0.0                    # and shows no volume that day


def test_prices_rates_and_units(panels):
    md, px = panels["equity"], make_world()
    assert np.allclose(md.close["AAPL"], px["AAPL"]["adjclose"].reindex(md.dates))          # adjusted closes
    assert np.allclose(md.dollar_volume["AAPL"], (px["AAPL"]["close"] * px["AAPL"]["volume"]).reindex(md.dates))
    assert np.allclose(md.index_level, px["^GSPC"]["close"].reindex(md.dates))
    assert np.allclose(md.etf_price, px["SPY"]["adjclose"].reindex(md.dates))               # adjusted ETF
    assert np.allclose(md.rate, ad.discount_yield_to_continuous(px["^IRX"]["close"]).reindex(md.dates), atol=1e-11)
    assert np.allclose(md.index_div_yield, 0.012, atol=1e-15)
    assert np.allclose(md.index_iv30, px["^VIX"]["close"].reindex(md.dates) / 100.0)
    assert md.fut_dte.min() >= 8 and (md.fut_dte.diff() > 0).sum() >= 4                     # quarterly rolls


def test_unmeasurable_patterns_are_recorded_and_cannot_trade(panels):
    md = panels["equity"]
    assert set(md.meta["unmeasurable"]) == {"cash_futures_basis", "etf_nav_premium"}
    assert "non-synchronous" in md.meta["unmeasurable"]["cash_futures_basis"]
    assert "intraday" in md.meta["unmeasurable"]["etf_nav_premium"]
    assert md.meta["synthetic_future"] is True and "fair carry" in md.meta["hedge_note"]
    assert md.etf_nav.equals(md.etf_price.rename("etf_nav"))
    basis = live.carry_basis(md.fut_price, md.index_level, md.rate, md.index_div_yield, md.fut_dte)
    assert (basis == 0.0).all() and md.meta["basis_exact_zero_rows"] == len(md.dates)       # exact, not just small
    fair = md.index_level * np.exp((md.rate - md.index_div_yield) * md.fut_dte / 365.0)
    assert np.allclose(md.fut_price, fair, rtol=1e-12) and md.meta["rate_max_adjustment"] < 1e-11
    reg = registry()
    for name in ("cash_futures_basis", "etf_nav_premium"):
        for params in reg[name].param_grid():
            for panel in (md, md.upto(150), panels["vol"]):
                out = reg[name](**params).run(panel)
                assert sum(float(v.abs().sum().sum()) for v in out.turnover.values()) == 0.0
                assert float(out.signal.abs().sum().sum()) == 0.0 and float(out.gross.abs().sum().sum()) == 0.0
    assert live.live_patterns(md) == ["residual_reversion", "lead_lag", "sparse_basket_arb"]
    assert live.live_patterns(panels["vol"]) == ["dispersion", "implied_corr_timing", "vrp_index_hedged"]
    for name in live.live_patterns(md) + live.live_patterns(panels["vol"]):
        assert name in reg


def test_synthetic_future_is_exact_on_awkward_inputs():
    d = pd.bdate_range("2022-01-03", periods=400)
    rng = np.random.default_rng(0)
    idx = pd.Series(4000 * np.exp(np.cumsum(rng.normal(0, 0.01, len(d)))), index=d)
    rate = pd.Series(np.linspace(0.0003, 0.05, len(d)), index=d)             # crosses the dividend yield
    div = pd.Series(0.012, index=d)
    dte = ad.front_future_dte(d)
    fut, r2, d2 = live.synthetic_future(idx, rate, div, dte)
    assert (live.carry_basis(fut, idx, r2, d2, dte) == 0.0).all()
    assert (r2 - rate).abs().max() < 1e-11 and (d2 - div).abs().max() < 1e-15
    assert np.allclose(fut, idx * np.exp((rate - div) * dte / 365.0), rtol=1e-12)


# ---------------------------------------------------------------- vol panel
def test_vol_panel(panels):
    md, q = panels["vol"], panels["quality"]
    md.validate()
    assert md.tickers == list(live.VOL_INDEX) and md.meta["panel"] == "vol"
    assert md.meta["vol_universe_5_names"] is True and "NOT the index implied correlation" in md.meta["implied_corr_note"]
    assert set(md.meta["unmeasurable"]) == {"cash_futures_basis", "etf_nav_premium"}
    assert np.allclose(md.index_weights.sum(axis=1), 1.0)
    assert md.index_weights["AAPL"].iloc[-1] == pytest.approx(0.07 / 0.149)
    px = make_world()
    # 2-session gap: both sessions carry the last print (known at their close), nothing from the future
    last = px["^VXAPL"]["close"].loc[DATES[199]] / 100.0
    assert md.iv30.loc[DATES[200], "AAPL"] == last and md.iv30.loc[DATES[201], "AAPL"] == last
    # 5-session gap: 3 sessions filled, 2 dropped from the panel
    gone = [d for d in DATES[220:225] if d not in md.dates]
    assert gone == list(DATES[223:225]) and q["vol_days_dropped"] == 2 and md.meta["sessions_dropped"] == 2
    assert md.iv30.loc[DATES[250], "IBM"] == px["^VXIBM"]["close"].loc[DATES[249]] / 100.0  # zero print ignored
    assert q["vol_cells_filled"] == 2 + 3 + 1
    assert md.iv30.notna().all().all() and md.index_iv30.notna().all()
    assert float(md.iv30.min().min()) >= 0.25 and float(md.iv30.max().max()) <= 0.35 and q["checks"]["iv30_within_0.1_1.0"]
    assert np.allclose(md.close["GS"], px["GS"]["adjclose"].reindex(md.dates))


def test_market_state_and_quality(panels):
    q = panels["quality"]
    ms = q["market_state"]
    assert set(ms) == set(live.MARKET_STATE)
    eq = panels["equity"]
    assert all(s.index.equals(eq.dates) for s in ms.values())
    assert ms["dspx"].isna().sum() == 160 and ms["vvix"].notna().all()       # late start stays NaN, never backfilled
    assert q["equity"]["rows"] == N - 1 and q["equity"]["start"] == "2023-01-02"
    assert q["equity"]["basket_vs_index"]["corr"] > 0.8 and q["equity"]["max_abs_etf_premium_bps"] == 0.0
    assert q["checks"]["synthetic_basis_is_zero"] and q["checks"]["etf_premium_is_zero"]
    assert q["es_async"]["basis_std_bps"] >= 0 and q["failed_symbols"] == []
    text = live.format_quality(q)
    assert "dropped NEWCO" in text and "[vol]" in text and "check synthetic_basis_is_zero: PASS" in text


# ---------------------------------------------------------------- timing
def test_build_is_causal():
    """A build as of an earlier date equals the later build truncated: no row uses later data."""
    px = make_world()
    full = live.build_live_panels(n_stocks=7, asof=DATES[-2], **fetchers(px))
    cut = DATES[260]
    early_px = {s: f.loc[:cut] for s, f in px.items()}
    early = live.build_live_panels(n_stocks=7, asof=cut, **fetchers(early_px))
    for name in ("equity", "vol"):
        a, b = early[name], full[name].upto(cut)
        assert a.dates.equals(b.dates) and a.tickers == b.tickers
        for f in ("close", "dollar_volume", "index_level", "etf_price", "etf_nav", "fut_price", "fut_dte", "rate",
                  "index_iv30"):
            assert np.allclose(getattr(a, f), getattr(b, f), rtol=1e-12, equal_nan=True), f
    assert np.allclose(early["vol"].iv30, full["vol"].upto(cut).iv30)


def test_on_never_fills_backward_and_respects_the_limit():
    d = pd.bdate_range("2024-01-01", periods=10)
    s = pd.Series([1.0, 2.0], index=[d[2], d[8]])
    out = live._on(s, d, 3)
    assert out.isna().tolist() == [True, True, False, False, False, False, True, True, False, False]
    assert out.iloc[5] == 1.0 and out.iloc[9] == 2.0
    assert live._on(s, d, None).iloc[7] == 1.0 and live._on(s, d, 0).notna().sum() == 2


# ---------------------------------------------------------------- failures and politeness
def test_fetch_plan_and_failures():
    px, calls = make_world(), []
    live.build_live_panels(n_stocks=3, asof=DATES[-2], **fetchers(px, calls))
    assert len(calls) == 1                                                   # one pass, every symbol once
    syms = calls[0]
    assert len(syms) == len(set(syms)) and {"^GSPC", "SPY", "^IRX", "^VIX", "^VXGOG", "^DSPX", "GS", "IBM"} <= set(syms)
    many = dict(fetchers(px, calls), fetch_holdings=lambda **kw: pd.DataFrame(
        {"ticker": [f"T{i}" for i in range(200)], "name": "x", "weight": 0.001}))
    with pytest.raises(ValueError, match="polite limit"):
        live.build_live_panels(n_stocks=200, **many)
    assert len(calls) == 1                                                   # refused before any download
    no_index = {k: v for k, v in px.items() if k != "^GSPC"}
    with pytest.raises(ad.FetchError, match="core series missing"):
        live.build_live_panels(n_stocks=3, **fetchers(no_index))
    no_vx = {k: v for k, v in px.items() if k != "^VXGS"}
    p = live.build_live_panels(n_stocks=9, asof=DATES[-2], **fetchers(no_vx))
    assert p["vol"].tickers == ["AAPL", "AMZN", "GOOGL", "IBM"] and "GS" in p["quality"]["vol_dropped"]
    assert "^VXGS" in p["quality"]["failed_symbols"]


# ---------------------------------------------------------------- snapshot table
def test_live_snapshot_table(panels):
    t = live.live_snapshot_table(panels)
    eq, vol = panels["equity"], panels["vol"]
    assert list(t.index) == eq.tickers and t.index.name == "ticker"         # sorted by weight
    for c in ("weight", "sector", "rv20", "rv60", "beta120", "corr120", "idio_share", "adv_usd", "iv30",
              "iv30_minus_rv20"):
        assert c in t.columns
    r = eq.close["AAPL"].pct_change()
    i = eq.index_level.pct_change()
    assert t.loc["AAPL", "rv20"] == pytest.approx(r.iloc[-20:].std() * np.sqrt(252))
    assert t.loc["AAPL", "rv60"] == pytest.approx(r.iloc[-60:].std() * np.sqrt(252))
    c = np.corrcoef(r.iloc[-120:], i.iloc[-120:])[0, 1]
    assert t.loc["AAPL", "corr120"] == pytest.approx(c) and t.loc["AAPL", "idio_share"] == pytest.approx(1 - c * c)
    assert t.loc["AAPL", "beta120"] == pytest.approx(np.cov(r.iloc[-120:], i.iloc[-120:])[0, 1] / i.iloc[-120:].var())
    assert t.loc["AAPL", "adv_usd"] == pytest.approx(eq.dollar_volume["AAPL"].iloc[-20:].mean())
    assert t.loc["AAPL", "weight"] == pytest.approx(0.07 / 0.179) and t.loc["XOM", "sector"] == "Energy"
    assert t["iv30"].notna().sum() == 5 and np.isnan(t.loc["XOM", "iv30"])
    assert t.loc["GS", "iv30"] == vol.iv30["GS"].iloc[-1]
    assert t.loc["GS", "iv30_minus_rv20"] == pytest.approx(t.loc["GS", "iv30"] - t.loc["GS", "rv20"])
    # a vol name outside the equity universe is still listed, without a comparable weight
    small = live.build_live_panels(n_stocks=3, asof=DATES[-2], **fetchers(make_world()))
    t2 = live.live_snapshot_table(small)
    assert set(t2.index) == {"AAPL", "AMZN", "GOOGL", "GS", "IBM"} and np.isnan(t2.loc["GS", "weight"])
    assert t2.loc["GS", "panel"] == "vol" and t2.loc["GS", "iv30"] > 0


# ---------------------------------------------------------------- persistence
def test_save_load_round_trip_offline(panels, tmp_path, monkeypatch):
    def no_network(*a, **kw):
        raise AssertionError("network used")

    monkeypatch.setattr(ad, "http_get", no_network)
    monkeypatch.setattr(ad, "_urlopen", no_network)
    with pytest.raises(FileNotFoundError, match="arblab.data.live"):
        live.load_panels(tmp_path / "empty")
    path = live.save_panels(panels, tmp_path)
    assert path == tmp_path / "panels.pkl" and (tmp_path / "snapshot.csv").exists()
    back = live.load_panels(tmp_path)
    for name in ("equity", "vol"):
        assert back[name].close.equals(panels[name].close) and back[name].meta == panels[name].meta
        assert back[name].fut_price.equals(panels[name].fut_price)
    csv = pd.read_csv(tmp_path / "snapshot.csv", index_col="ticker")
    assert list(csv.index) == panels["equity"].tickers and csv.loc["AAPL", "sector"] == "Information Technology"
    monkeypatch.setenv("ARBLAB_LIVE_DIR", str(tmp_path))
    assert live.panels_path() == path
    monkeypatch.setattr(live, "build_live_panels", no_network)
    assert live.get_live_panels()["equity"].tickers == panels["equity"].tickers   # served from disk
    with pytest.raises(AssertionError, match="network used"):
        live.get_live_panels(refresh=True)


def test_load_panels_restores_an_inexact_basis(panels, tmp_path):
    md = panels["equity"]
    broken = dict(panels)
    from dataclasses import replace
    broken["equity"] = replace(md, fut_price=md.fut_price * (1 + 1e-15))
    live.save_panels(broken, tmp_path)
    back = live.load_panels(tmp_path)["equity"]
    assert (live.carry_basis(back.fut_price, back.index_level, back.rate, back.index_div_yield, back.fut_dte) == 0).all()


def test_no_em_dashes_in_owned_files():
    root = Path(__file__).resolve().parents[1]
    for rel in ("arblab/data/live.py", "arblab/data/adapters.py", "arblab/data/snapshots.py", "tests/test_live.py",
                "tests/test_adapters.py"):
        assert "\u2014" not in (root / rel).read_text(encoding="utf-8"), rel
