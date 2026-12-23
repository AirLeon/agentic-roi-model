"""Offline tests for arblab.data.adapters and arblab.data.snapshots (no network)."""
from __future__ import annotations

import io
import json
import urllib.error
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from arblab.data import adapters as ad
from arblab.data import snapshots as snap

FIX = Path(__file__).parent / "fixtures"


# ---------------------------------------------------------------- helpers
def bs(spot, k, t, r, q, vol, cp):
    """Black-Scholes price and spot delta with continuous dividend yield q."""
    d1 = (np.log(spot / k) + (r - q + 0.5 * vol ** 2) * t) / (vol * np.sqrt(t))
    d2 = d1 - vol * np.sqrt(t)
    if cp == "C":
        return (spot * np.exp(-q * t) * norm.cdf(d1) - k * np.exp(-r * t) * norm.cdf(d2),
                np.exp(-q * t) * norm.cdf(d1))
    return (k * np.exp(-r * t) * norm.cdf(-d2) - spot * np.exp(-q * t) * norm.cdf(-d1),
            -np.exp(-q * t) * norm.cdf(-d1))


def synth_chain(asof, spot=100.0, r=0.04, q=0.0, vol=0.25, dtes=(16, 44, 72), slope=0.0, with_delta=True):
    """Chain with IV = vol + slope * ln(K / spot), quotes at mid -/+ 1%."""
    rows = []
    for dte in dtes:
        t = dte / 365.0
        for k in np.arange(60.0, 142.5, 2.5):
            iv = vol + slope * np.log(k / spot)
            for cp in "CP":
                px, delta = bs(spot, k, t, r, q, iv, cp)
                rows.append(dict(root="SYN", expiry=asof + pd.Timedelta(days=dte), cp=cp, strike=k, bid=px * 0.99,
                                 ask=px * 1.01, mid=px, iv=iv, delta=delta if with_delta else np.nan, vega=0.1,
                                 oi=10.0, volume=1.0))
    return pd.DataFrame(rows)


def make_xlsx(rows, shared=True):
    """Minimal xlsx: one sheet, strings via sharedStrings (or inline), numbers as plain values."""
    ns = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    from xml.sax.saxutils import escape
    rows = [[escape(v) if isinstance(v, str) else v for v in row] for row in rows]
    strings, body = [], []
    for i, row in enumerate(rows, start=1):
        cells = []
        for j, v in enumerate(row):
            if v is None:
                continue
            ref = f"{chr(65 + j)}{i}"
            if isinstance(v, str) and shared:
                if v not in strings:
                    strings.append(v)
                cells.append(f'<c r="{ref}" t="s"><v>{strings.index(v)}</v></c>')
            elif isinstance(v, str):
                cells.append(f'<c r="{ref}" t="inlineStr"><is><t>{v}</t></is></c>')
            else:
                cells.append(f'<c r="{ref}"><v>{v}</v></c>')
        body.append(f'<row r="{i}">{"".join(cells)}</row>')
    sheet = f'<?xml version="1.0"?><worksheet {ns}><sheetData>{"".join(body)}</sheetData></worksheet>'
    sst = (f'<?xml version="1.0"?><sst {ns}>' + "".join(
        f"<si><r><t>{s[:1]}</t></r><r><t>{s[1:]}</t></r></si>" if k % 2 else f"<si><t>{s}</t></si>"
        for k, s in enumerate(strings)) + "</sst>")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("xl/worksheets/sheet1.xml", sheet)
        if shared:
            z.writestr("xl/sharedStrings.xml", sst)
    return buf.getvalue()


HOLDINGS_ROWS = [
    ["Fund Name:", "SPDR S&P 500 ETF Trust"],
    ["Ticker Symbol:", "SPY"],
    ["Holdings:", "As of 05-Jan-2024"],
    [],
    ["Name", "Ticker", "Identifier", "SEDOL", "Weight", "Sector", "Shares Held", "Local Currency"],
    ["APPLE INC", "AAPL", "037833100", "2046251", 7.0, "-", 100.0, "USD"],
    ["MICROSOFT CORP", "MSFT", "594918104", "2588173", 6.5, "-", 90.0, "USD"],
    ["BERKSHIRE HATHAWAY INC CL B", "BRK.B", "084670702", "2073390", 1.5, "-", 10.0, "USD"],
    ["US DOLLAR", "-", "999USDZ92", "-", 0.05, "-", 5.0, "USD"],
    [],
    ["Past performance is not a reliable indicator of future performance."],
]


def bars(dates, close, volume=1e6, adj=None):
    close = pd.Series(close, index=dates, dtype=float)
    return pd.DataFrame({"close": close, "adjclose": close if adj is None else adj, "volume": float(volume)})


# ---------------------------------------------------------------- OCC symbols
@pytest.mark.parametrize("sym,exp", [
    ("AAPL240119C00150000", ("AAPL", "2024-01-19", "C", 150.0)),
    ("SPXW241220P05800000", ("SPXW", "2024-12-20", "P", 5800.0)),
    ("BRKB250117C00362500", ("BRKB", "2025-01-17", "C", 362.5)),
    ("F260116P00012500", ("F", "2026-01-16", "P", 12.5)),
    ("AAPL  240119C00150000", ("AAPL", "2024-01-19", "C", 150.0)),
    ("AAPL1240119C00037500", ("AAPL1", "2024-01-19", "C", 37.5)),
])
def test_parse_occ_symbol(sym, exp):
    root, expiry, cp, strike = ad.parse_occ_symbol(sym)
    assert (root, expiry, cp, strike) == (exp[0], pd.Timestamp(exp[1]), exp[2], exp[3])


@pytest.mark.parametrize("bad", ["", "AAPL", "240119C00150000", "AAPL240119X00150000", "AAPL241319C00150000", None])
def test_parse_occ_symbol_rejects(bad):
    with pytest.raises(ValueError):
        ad.parse_occ_symbol(bad)


def test_cboe_symbol():
    assert ad.cboe_symbol("spx") == "_SPX" and ad.cboe_symbol("^NDX") == "_NDX"
    assert ad.cboe_symbol("AAPL") == "AAPL" and ad.cboe_symbol("BRK-B") == "BRK.B" and ad.cboe_symbol("_SPX") == "_SPX"


# ---------------------------------------------------------------- Cboe chain parser
def test_parse_cboe_chain_fixture():
    chain = ad.parse_cboe_chain((FIX / "cboe_chain_sample.json").read_bytes())
    assert list(chain.columns) == ad.CHAIN_COLUMNS
    assert len(chain) == 5                       # garbage, missing symbol and null rows dropped
    assert chain.attrs["spot"] == 100.5 and chain.attrs["asof"] == pd.Timestamp("2024-01-05 16:59:58")
    c = chain[(chain.cp == "C") & (chain.strike == 100.0)].iloc[0]
    assert c.expiry == pd.Timestamp("2024-02-16") and c.mid == pytest.approx(4.0) and c.oi == 1200.0
    dead = chain[chain.strike == 105.0].iloc[0]
    assert np.isnan(dead.mid) and np.isnan(dead.iv)   # zero quote and zero iv are missing, not zero
    assert np.isnan(chain[chain.strike == 95.0].iloc[0].mid)  # null ask
    assert chain[chain.root == "BRKB"].iloc[0].mid == pytest.approx(5.7)  # numeric strings tolerated
    m = ad.chain_metrics(chain, chain.attrs["spot"], 0.04, chain.attrs["asof"])
    assert m["iv30"] == pytest.approx(0.255) and m["straddle_mid"] == pytest.approx(7.1)
    assert m["straddle_width"] == pytest.approx(0.4 / 7.1) and m["total_oi"] == 2110.0


def test_parse_cboe_chain_empty_payloads():
    for payload in ({}, {"data": None}, {"data": {"options": None}}, b"{}"):
        chain = ad.parse_cboe_chain(payload)
        assert chain.empty and list(chain.columns) == ad.CHAIN_COLUMNS
        m = ad.chain_metrics(chain, 100.0, 0.04, "2024-01-05")
        assert np.isnan(m["iv30"]) and m["total_oi"] == 0.0


# ---------------------------------------------------------------- chain metrics
ASOF = pd.Timestamp("2024-01-05")


def test_chain_metrics_flat_vol():
    chain = synth_chain(ASOF)
    m = ad.chain_metrics(chain, 100.0, 0.04, ASOF)
    assert m["iv30"] == pytest.approx(0.25, abs=1e-9)
    assert m["skew25"] == pytest.approx(0.0, abs=1e-9)
    assert m["implied_fwd_gap"] == pytest.approx(0.0, abs=1e-9)
    assert m["near_dte"] == 16 and m["far_dte"] == 44 and m["n_expiries"] == 3 and not m["extrapolated"]
    assert m["total_oi"] == 10.0 * len(chain)
    assert m["straddle_width"] == pytest.approx(0.02, abs=1e-9)      # quotes are mid -/+ 1%
    c, _ = bs(100.0, 100.0, 16 / 365, 0.04, 0.0, 0.25, "C")
    p, _ = bs(100.0, 100.0, 16 / 365, 0.04, 0.0, 0.25, "P")
    assert m["straddle_mid"] == pytest.approx(c + p)                 # 16d and 44d tie: the nearer expiry wins
    fwd = m["forwards"][ASOF + pd.Timedelta(days=44)]
    assert fwd == pytest.approx(100.0 * np.exp(0.04 * 44 / 365))


def test_chain_metrics_dividend_gap_and_div_yield_argument():
    chain = synth_chain(ASOF, q=0.02)
    gap = ad.chain_metrics(chain, 100.0, 0.04, ASOF)["implied_fwd_gap"]
    assert gap == pytest.approx(-0.02, abs=2e-4)       # dividends ignored: gap is about minus the yield
    gap_q = ad.chain_metrics(chain, 100.0, 0.04, ASOF, div_yield=0.02)["implied_fwd_gap"]
    assert gap_q == pytest.approx(0.0, abs=1e-9)


def test_chain_metrics_term_structure_interpolates_total_variance():
    a = synth_chain(ASOF, vol=0.20, dtes=(16,))
    b = synth_chain(ASOF, vol=0.30, dtes=(44,))
    m = ad.chain_metrics(pd.concat([a, b], ignore_index=True), 100.0, 0.04, ASOF)
    w = np.interp(30.0, [16.0, 44.0], [0.2 ** 2 * 16, 0.3 ** 2 * 44])
    assert m["iv30"] == pytest.approx(np.sqrt(w / 30.0), abs=1e-9)


def test_chain_metrics_skew_sign_and_delta_fallback():
    chain = synth_chain(ASOF, slope=-0.3)              # lower strikes carry higher vol
    m = ad.chain_metrics(chain, 100.0, 0.04, ASOF)
    assert 0.02 < m["skew25"] < 0.08
    assert m["iv30"] == pytest.approx(0.25, abs=0.01)
    m2 = ad.chain_metrics(synth_chain(ASOF, slope=-0.3, with_delta=False), 100.0, 0.04, ASOF)
    assert m2["skew25"] == pytest.approx(m["skew25"], abs=3e-3)   # Black forward delta fallback


def test_chain_metrics_extrapolation_and_short_dte_filter():
    m = ad.chain_metrics(synth_chain(ASOF, dtes=(3, 60)), 100.0, 0.04, ASOF)
    assert m["extrapolated"] and m["n_expiries"] == 1 and m["iv30"] == pytest.approx(0.25, abs=1e-9)
    assert np.isnan(m["near_dte"]) and m["far_dte"] == 60
    m = ad.chain_metrics(synth_chain(ASOF, dtes=(3,)), 100.0, 0.04, ASOF)   # nothing past min_dte: use what exists
    assert m["n_expiries"] == 1 and np.isfinite(m["iv30"])
    assert np.isnan(ad.chain_metrics(synth_chain(ASOF), float("nan"), 0.04, ASOF)["iv30"])


def test_chain_metrics_tolerates_missing_quotes():
    chain = synth_chain(ASOF)
    chain.loc[chain.cp == "P", ["bid", "ask", "mid"]] = np.nan      # no parity possible
    m = ad.chain_metrics(chain, 100.0, 0.04, ASOF)
    assert np.isnan(m["implied_fwd_gap"]) and np.isnan(m["straddle_mid"])
    assert m["iv30"] == pytest.approx(0.25, abs=1e-9)


# ---------------------------------------------------------------- Yahoo chart parser
def test_parse_yahoo_chart_fixture():
    df = ad.parse_yahoo_chart(json.loads((FIX / "yahoo_chart_sample.json").read_text()))
    assert list(df.columns) == ad.PRICE_COLUMNS
    assert list(df.index) == list(pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-08"]))
    assert df.loc["2024-01-02", "close"] == 185.64 and df.loc["2024-01-08", "adjclose"] == 185.10
    assert df.loc["2024-01-03", "volume"] == 58414500
    assert df.loc["2024-01-04", "dividend"] == 0.24 and df["dividend"].sum() == pytest.approx(0.24)
    assert df.loc["2024-01-03", "split"] == 4.0 and df.loc["2024-01-02", "split"] == 1.0
    assert df.attrs["symbol"] == "AAPL"


def test_parse_yahoo_chart_tolerant_and_errors():
    payload = {"chart": {"result": [{"meta": {}, "timestamp": [1704205800, 1704292200],
                                     "indicators": {"quote": [{"close": [1.0, 2.0]}]}}]}}
    df = ad.parse_yahoo_chart(payload)
    assert df["adjclose"].tolist() == [1.0, 2.0] and df["volume"].isna().all() and (df["split"] == 1).all()
    empty = ad.parse_yahoo_chart({"chart": {"result": [{"meta": {}, "indicators": {}}]}})
    assert empty.empty and list(empty.columns) == ad.PRICE_COLUMNS
    with pytest.raises(ValueError, match="Not Found"):
        ad.parse_yahoo_chart((FIX / "yahoo_chart_error.json").read_bytes())
    with pytest.raises(ValueError):
        ad.parse_yahoo_chart({})


def test_yahoo_symbol():
    assert ad.yahoo_symbol("brk.b") == "BRK-B" and ad.yahoo_symbol("^GSPC") == "^GSPC" and ad.yahoo_symbol("ES=F") == "ES=F"


# ---------------------------------------------------------------- xlsx and constituents
@pytest.mark.parametrize("shared", [True, False])
def test_parse_ssga_holdings(shared):
    blob = make_xlsx(HOLDINGS_ROWS, shared=shared)
    rows = ad.read_xlsx_rows(blob)
    assert rows[0] == ["Fund Name:", "SPDR S&P 500 ETF Trust"] and rows[3] == [] and rows[4][1] == "Ticker"
    h = ad.parse_ssga_holdings(blob)
    assert list(h.columns) == ["ticker", "name", "weight"]
    assert h["ticker"].tolist() == ["AAPL", "MSFT", "BRK.B"]
    assert h["weight"].tolist() == pytest.approx([0.07, 0.065, 0.015])
    assert h.loc[0, "name"] == "APPLE INC"


def test_parse_ssga_holdings_sparse_cells_and_missing_header():
    rows = [["x"], ["Name", "Ticker", None, None, "Weight"], ["A CORP", "AAA", None, None, 60.0],
            ["B CORP", "BBB", None, None, "n/a"], ["C CORP", None, None, None, 40.0]]
    h = ad.parse_ssga_holdings(make_xlsx(rows))
    assert h["ticker"].tolist() == ["AAA"] and h["weight"].tolist() == [0.6]
    with pytest.raises(ValueError, match="Ticker"):
        ad.parse_ssga_holdings(make_xlsx([["a", "b"], ["c", "d"]]))


def test_parse_constituents_csv():
    df = ad.parse_constituents_csv((FIX / "constituents_sample.csv").read_bytes())
    assert df["ticker"].tolist() == ["MMM", "AAPL", "BRK.B"]
    assert df.loc[1, "sector"] == "Information Technology" and df["weight"].isna().all()


# ---------------------------------------------------------------- futures calendar and rate
def test_third_friday_and_quarterly_cycle():
    assert ad.third_friday(2024, 3) == pd.Timestamp("2024-03-15")
    assert ad.third_friday(2024, 6) == pd.Timestamp("2024-06-21")
    assert ad.third_friday(2024, 11) == pd.Timestamp("2024-11-15")     # month starting on a Friday
    assert ad.third_friday(2025, 12) == pd.Timestamp("2025-12-19")
    q = ad.quarterly_expiries("2024-01-01", "2024-12-31")
    assert (q.dayofweek == 4).all() and set(q.month) == {3, 6, 9, 12} and q.is_monotonic_increasing


def test_front_future_dte_roll():
    d = pd.to_datetime(["2024-01-02", "2024-03-06", "2024-03-07", "2024-03-08", "2024-03-15", "2024-12-31"])
    dte = ad.front_future_dte(d, roll_days=8)
    assert dte.tolist() == [73.0, 9.0, 8.0, 105.0, 98.0, 80.0]      # roll once fewer than 8 days remain
    allday = ad.front_future_dte(pd.bdate_range("2019-01-01", "2025-12-31"))
    assert allday.min() >= 8 and allday.max() <= 8 + 98
    assert (allday.diff().dropna() < 0).mean() > 0.95 and ad.front_future_dte(pd.DatetimeIndex([])).empty


def test_discount_yield_to_continuous():
    r = ad.discount_yield_to_continuous(5.0)
    price = 1 - 0.05 * 91 / 360
    assert np.exp(-r * 91 / 365) == pytest.approx(price) and 0.0505 < r < 0.052
    s = ad.discount_yield_to_continuous(pd.Series([0.0, 5.0]))
    assert s.iloc[0] == 0.0 and s.iloc[1] == pytest.approx(r)


def test_last_complete_session():
    assert ad.last_complete_session(pd.Timestamp("2024-01-05 12:00")) == pd.Timestamp("2024-01-04")
    assert ad.last_complete_session(pd.Timestamp("2024-01-05 17:30")) == pd.Timestamp("2024-01-05")


# ---------------------------------------------------------------- http_get
def test_http_get_cache_retry_and_errors(tmp_path, monkeypatch):
    monkeypatch.setenv("ARBLAB_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(ad, "MIN_HOST_INTERVAL", 0.0)
    monkeypatch.setattr(ad.time, "sleep", lambda s: None)
    calls = []

    def flaky(url, timeout):
        calls.append(url)
        if len(calls) == 1:
            raise urllib.error.URLError("temporary failure")
        return b"payload"

    monkeypatch.setattr(ad, "_urlopen", flaky)
    url = "https://example.invalid/a?b=1"
    assert ad.http_get(url, 5, 3) == b"payload" and len(calls) == 2
    assert ad.http_get(url, 5, 3) == b"payload" and len(calls) == 2          # served from disk cache
    assert ad.http_get(url, 5, 3, max_age=None) == b"payload" and len(calls) == 3
    assert ad.cache_dir() == tmp_path / "cache"

    def down(url, timeout):
        calls.append(url)
        raise urllib.error.URLError("blocked")

    monkeypatch.setattr(ad, "_urlopen", down)
    n = len(calls)
    with pytest.raises(ad.FetchError, match="example.invalid") as e:
        ad.http_get("https://example.invalid/other", 5, 3)
    assert len(calls) == n + 3 and e.value.host == "example.invalid"

    def gone(url, timeout):
        calls.append(url)
        raise urllib.error.HTTPError(url, 404, "Not Found", None, None)

    monkeypatch.setattr(ad, "_urlopen", gone)
    n = len(calls)
    with pytest.raises(ad.FetchError, match="HTTP 404"):
        ad.http_get("https://example.invalid/missing", 5, 3)
    assert len(calls) == n + 1                                                # 4xx is not retried


def test_fetchers_use_http_get(monkeypatch):
    seen = []
    payloads = {"finance.yahoo": (FIX / "yahoo_chart_sample.json").read_bytes(),
                "cboe": (FIX / "cboe_chain_sample.json").read_bytes(),
                "ssga": make_xlsx(HOLDINGS_ROWS),
                "github": (FIX / "constituents_sample.csv").read_bytes()}

    def fake(url, timeout=20.0, retries=3, **kw):
        seen.append(url)
        if "BAD" in url:
            raise ad.FetchError(ad.YAHOO_HOST, url, "HTTP 404")
        return next(v for k, v in payloads.items() if k in url)

    monkeypatch.setattr(ad, "http_get", fake)
    with pytest.warns(UserWarning, match="BAD"):
        px = ad.fetch_prices(["AAPL", "^GSPC", "ES=F", "BAD"], "1mo")
    assert set(px) == {"AAPL", "^GSPC", "ES=F"} and {"close", "adjclose", "volume"} <= set(px["AAPL"].columns)
    assert "%5EGSPC?range=1mo" in seen[1] and "ES%3DF" in seen[2]
    with pytest.raises(ad.FetchError):
        ad.fetch_prices(["BAD"])
    assert seen[0].startswith("https://query2.finance.yahoo.com/v8/finance/chart/AAPL?")
    assert ad.USER_AGENT == "Mozilla/5.0"                                    # plain client, no browser imitation
    assert len(ad.fetch_chain("spx")) == 5 and seen[-1].endswith("/_SPX.json")
    assert ad.fetch_spy_holdings()["ticker"].tolist() == ["AAPL", "MSFT", "BRK.B"]
    assert len(ad.fetch_constituents_github()) == 3


def test_fetch_chain_reports_a_block_clearly(tmp_path, monkeypatch):
    monkeypatch.setenv("ARBLAB_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(ad, "MIN_HOST_INTERVAL", 0.0)
    monkeypatch.setattr(ad.time, "sleep", lambda s: None)
    calls = []

    def refused(url, timeout):
        calls.append(url)
        raise urllib.error.HTTPError(url, 403, "Forbidden", None, None)

    monkeypatch.setattr(ad, "_urlopen", refused)
    with pytest.raises(ad.FetchError, match="deliberate block") as e:
        ad.fetch_chain("AAPL")
    assert len(calls) == 1 and e.value.host == "cdn.cboe.com"               # one request, no retry, no alternate

    monkeypatch.setattr(ad, "_urlopen", lambda url, timeout: b"<!DOCTYPE html><html>Just a moment...</html>")
    with pytest.raises(ad.FetchError, match="not JSON"):
        ad.fetch_chain("AAPL")
    assert not list((tmp_path / "cache").glob("cdn.cboe.com_*.bin"))         # the block page is not cached

    def busy(url, timeout):
        calls.append(url)
        raise urllib.error.HTTPError(url, 429, "Too Many Requests", None, None)

    monkeypatch.setattr(ad, "_urlopen", busy)
    n = len(calls)
    with pytest.raises(ad.FetchError, match="HTTP 429"):
        ad.http_get("https://example.invalid/busy", 5, 3)
    assert len(calls) == n + 3                                                # 429 is retried with backoff


# ---------------------------------------------------------------- MarketData assembly
def make_prices(n=150, seed=7):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=n)
    idx = pd.Series(4000 * np.exp(np.cumsum(rng.normal(0, 0.01, n))), index=dates)
    prices = {"^GSPC": bars(dates, idx, 0), "SPY": bars(dates, idx * 0.1002, 5e7),
              "ES=F": bars(dates, idx * 1.004, 1e6), "^VIX": bars(dates, 18.0, 0), "^IRX": bars(dates, 5.0, 0)}
    for i, t in enumerate(["AAA", "BBB-B", "CCC"]):
        px = 50 * (i + 1) * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
        prices[t] = bars(dates, px, 1e6 * (i + 1), adj=pd.Series(px * 0.98, index=dates))
    prices["CCC"] = prices["CCC"].iloc[40:]          # listed later
    prices["AAA"] = prices["AAA"].drop(dates[100])   # one missing session
    return dates, idx, prices


def test_assemble_market_data(tmp_path):
    dates, idx, prices = make_prices()
    weights = pd.Series({"AAA": 0.06, "BBB.B": 0.03, "CCC": 0.01, "ZZZ": 0.9})
    snap.save_snapshot(dates[-1], pd.DataFrame({"iv30": [0.3, 0.2, 0.15], "skew25": [0.05, 0.04, 0.06],
                                                "implied_fwd_gap": [-0.01, 0.0, 0.0]}, index=["AAA", "CCC", "SPX"]),
                       tmp_path)
    md = ad.assemble_market_data(prices, ["aaa", "BBB.B", "CCC", "NOPE"], weights, "SPX",
                                 history=snap.load_history(tmp_path), sector=pd.Series({"AAA": "Tech"}))
    md.validate()
    assert md.tickers == ["AAA", "BBB.B", "CCC"] and md.meta["missing_tickers"] == ["NOPE"]
    assert md.dates[0] == dates[20] and md.dates[-1] == dates[-1]           # 20-row NAV warmup trimmed
    for k in ("weights_static", "nav_proxy", "div_yield_constant", "async_closes"):
        assert md.meta[k] is True
    assert md.meta["weights_equal"] is False and md.meta["weights_coverage"] == pytest.approx(0.10)
    assert np.allclose(md.index_weights.sum(axis=1), 1.0)
    assert md.index_weights.iloc[0].tolist() == pytest.approx([0.6, 0.3, 0.1])
    assert (md.index_weights.nunique() == 1).all()
    assert np.allclose(md.etf_nav, md.etf_price, rtol=1e-9)                  # constant ratio: proxy is exact
    assert np.allclose(md.rate, ad.discount_yield_to_continuous(5.0)) and (md.index_div_yield == 0.013).all()
    assert np.allclose(md.index_iv30, 0.18) and md.fut_dte.min() >= 8
    assert md.close["CCC"].loc[:dates[39]].isna().all() and md.close["CCC"].loc[dates[40]:].notna().all()
    assert md.close.loc[dates[100], "AAA"] == md.close.loc[dates[99], "AAA"]   # gap forward filled
    assert md.dollar_volume.loc[dates[100], "AAA"] == 0.0
    t = dates[60]
    assert md.dollar_volume.loc[t, "BBB.B"] == pytest.approx(prices["BBB-B"].loc[t, "close"] * 2e6)
    assert md.close.loc[t, "BBB.B"] == pytest.approx(prices["BBB-B"].loc[t, "adjclose"])
    assert md.iv30.loc[dates[-1]].tolist()[::2] == [0.3, 0.2] and md.iv30.iloc[:-1].isna().all().all()
    assert md.index_skew25.loc[dates[-1]] == 0.06 and md.skew25.shape == md.close.shape
    assert md.sector["AAA"] == "Tech" and md.borrow_fee is None and md.earnings is None


def test_assemble_is_causal_and_handles_missing_inputs():
    dates, idx, prices = make_prices()
    full = ad.assemble_market_data(prices, ["AAA", "CCC"], None, "SPX")
    assert full.meta["weights_equal"] is True and np.allclose(full.index_weights, 0.5)
    assert full.iv30 is None and full.skew25 is None and full.implied_fwd_gap is None
    cut = dates[90]
    part = ad.assemble_market_data({k: v.loc[:cut] for k, v in prices.items()}, ["AAA", "CCC"], None, "SPX")
    ref = full.upto(cut)
    for name in ("close", "dollar_volume", "etf_nav", "fut_dte", "rate", "index_iv30", "fut_price"):
        pd.testing.assert_frame_equal(pd.DataFrame(getattr(part, name)), pd.DataFrame(getattr(ref, name)))
    asof = ad.assemble_market_data(prices, ["AAA", "CCC"], None, "SPX", asof=cut)
    pd.testing.assert_series_equal(asof.etf_nav, ref.etf_nav)
    with pytest.raises(ValueError, match="ES=F"):
        ad.assemble_market_data({k: v for k, v in prices.items() if k != "ES=F"}, ["AAA"], None, "SPX")
    with pytest.raises(ValueError, match="no price history"):
        ad.assemble_market_data(prices, ["NOPE"], None, "SPX")
    no_vix = ad.assemble_market_data({k: v for k, v in prices.items() if k != "^VIX"}, ["AAA"], None, "SPX")
    assert no_vix.index_iv30 is None


def test_nav_proxy_lags_the_ratio():
    dates, idx, prices = make_prices()
    prices["SPY"] = bars(dates, idx * 0.1002 * np.where(np.arange(len(dates)) == 120, 1.01, 1.0), 5e7)
    md = ad.assemble_market_data(prices, ["AAA"], None, "SPX")
    prem = md.etf_price / md.etf_nav - 1
    assert prem.loc[dates[120]] == pytest.approx(0.01) and abs(prem.drop(dates[120])).max() < 1e-9


def test_build_market_data_offline(tmp_path, monkeypatch):
    dates, idx, prices = make_prices()
    monkeypatch.setattr(ad, "fetch_prices", lambda symbols, range="5y", **kw: {s: prices[ad.yahoo_symbol(s)]
                                                                               for s in symbols
                                                                               if ad.yahoo_symbol(s) in prices})
    monkeypatch.setattr(ad, "fetch_spy_holdings", lambda **kw: pd.DataFrame(
        {"ticker": ["AAA", "BBB.B"], "name": ["a", "b"], "weight": [0.03, 0.01]}))
    monkeypatch.setattr(ad, "fetch_constituents_github", lambda **kw: pd.DataFrame(
        {"ticker": ["AAA"], "name": ["a"], "sector": ["Tech"], "weight": [np.nan]}))
    md = ad.build_market_data(["AAA", "BBB.B"], snapshot_dir=tmp_path, asof=dates[-2])
    assert md.dates[-1] == dates[-2] and md.meta["weights_source"] == "ssga"
    assert md.index_weights.iloc[-1].tolist() == pytest.approx([0.75, 0.25])
    assert md.sector["AAA"] == "Tech" and md.iv30 is None

    def no_holdings(**kw):
        raise ad.FetchError("www.ssga.com", ad.SSGA_SPY_URL, "HTTP 403")

    monkeypatch.setattr(ad, "fetch_spy_holdings", no_holdings)
    with pytest.warns(UserWarning, match="www.ssga.com"):
        md = ad.build_market_data(["AAA", "BBB.B"], snapshot_dir=tmp_path, asof=dates[-1])
    assert md.meta["weights_source"] == "equal" and md.meta["weights_equal"] is True


# ---------------------------------------------------------------- snapshots
def test_snapshot_round_trip_and_append_only(tmp_path):
    assert all(snap.load_history(tmp_path / "none")[k].empty for k in snap.SNAPSHOT_FIELDS)
    d1, d2 = pd.Timestamp("2024-01-04"), pd.Timestamp("2024-01-05")
    a = pd.DataFrame({"iv30": [0.25, 0.40], "skew25": [0.03, 0.05], "implied_fwd_gap": [0.0, -0.02],
                      "straddle_width": [0.01, 0.04]}, index=["aapl", "TSLA"])
    p = snap.save_snapshot(d1, a, tmp_path)
    assert p.name == "2024-01-04.csv"
    snap.save_snapshot(d2, a.assign(iv30=[0.26, 0.41]).iloc[:1], tmp_path)
    # second save for d1: AAPL must keep its stored value, MSFT is appended
    snap.save_snapshot(d1, pd.DataFrame({"ticker": ["AAPL", "MSFT"], "iv30": [9.9, 0.2]}), tmp_path)
    h = snap.load_history(tmp_path)
    assert set(h) == set(snap.SNAPSHOT_FIELDS)
    assert list(h["iv30"].index) == [d1, d2] and list(h["iv30"].columns) == ["AAPL", "MSFT", "TSLA"]
    assert h["iv30"].loc[d1].tolist() == [0.25, 0.2, 0.40]
    assert h["iv30"].loc[d2, "AAPL"] == 0.26 and np.isnan(h["iv30"].loc[d2, "TSLA"])
    assert h["implied_fwd_gap"].loc[d1, "TSLA"] == -0.02 and h["straddle_width"].loc[d1, "AAPL"] == 0.01
    assert np.isnan(h["skew25"].loc[d1, "MSFT"])
    (tmp_path / "notes.csv").write_text("not,a,snapshot\n")           # foreign files are ignored
    assert list(snap.load_history(tmp_path)["iv30"].index) == [d1, d2]


def test_collect_continues_on_failure(tmp_path):
    def fetch(t):
        if t == "BAD":
            raise ad.FetchError("cdn.cboe.com", "u", "HTTP 404")
        chain = synth_chain(ASOF, vol=0.25 if t == "AAA" else 0.35)
        chain.attrs.update(spot=100.0 if t != "NOSPOT" else float("nan"), asof=ASOF + pd.Timedelta(hours=16))
        return chain

    out = snap.collect(["aaa", "BAD", "_SPX", "NOSPOT"], rate=0.04, directory=tmp_path, fetch=fetch)
    assert list(out.index) == ["AAA", "BAD", "SPX", "NOSPOT"]
    assert out.loc["AAA", "iv30"] == pytest.approx(0.25) and out.loc["SPX", "iv30"] == pytest.approx(0.35)
    assert out.loc["AAA", "error"] == "" and "cdn.cboe.com" in out.loc["BAD", "error"]
    assert "underlying price" in out.loc["NOSPOT", "error"] and np.isnan(out.loc["BAD", "iv30"])
    assert out.attrs["date"] == ASOF and out.attrs["path"].name == "2024-01-05.csv"
    h = snap.load_history(tmp_path)
    assert list(h["iv30"].columns) == ["AAA", "SPX"] and h["skew25"].loc[ASOF, "AAA"] == pytest.approx(0.0, abs=1e-9)
    dry = snap.collect(["AAA"], rate=0.04, save=False, directory=tmp_path / "x", fetch=fetch)
    assert dry.attrs["path"] is None and not (tmp_path / "x").exists()
