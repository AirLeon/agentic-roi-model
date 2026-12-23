"""Live panels from free daily data: Yahoo chart bars, SSGA SPY holdings, GitHub GICS sectors.

`build_live_panels()` downloads about 115 symbols once (disk cached, rate limited, see adapters.http_get)
and returns two validated MarketData panels plus a data-quality dict:

  'equity'  top SPY holdings by weight. Feeds the cash-layer patterns (residual_reversion, lead_lag,
            sparse_basket_arb).
  'vol'     the 5 names that have a Cboe single-stock 30-day implied vol index on Yahoo
            (AAPL, AMZN, GOOGL, GS, IBM). Feeds dispersion, implied_corr_timing, vrp_index_hedged.
  'quality' row counts, dropped tickers, missing shares, sanity checks, 'market_state' series.

Timing: a daily bar dated t is known at the close of t. Nothing here shifts data backward, and the
in-progress session bar is dropped (adapters.last_complete_session).

What daily free data CANNOT measure (recorded in meta['unmeasurable'], pattern -> reason):
  cash_futures_basis  Yahoo's ES=F daily bar closes later than the 16:00 ET cash close, so a daily
                      future-versus-cash basis is mostly non-synchronous price noise.
  etf_nav_premium     no history of the published ETF NAV is available.
Both need synchronized intraday quotes. So the panels carry a SYNTHETIC synchronous future,
fut_price = index_level * exp((rate - div) * fut_dte / 365), and etf_nav = etf_price (zero premium).
Those two patterns then see a zero signal and place no trades. Every hedge leg that uses the future
is therefore a hedge with the index at fair carry, with no basis risk and no roll slippage.

Other approximations, all flagged in meta:
  weights_static      today's SPY weights, renormalized over the kept names, held constant back in
                      time. Today's large weights are yesterday's winners, so anything weight
                      sensitive (basket versus index, implied correlation) is biased, and the
                      universe itself is survivorship selected.
  index_div_yield     constant 0.012.
  iv30                vol index / 100: a 30-day variance-swap style vol, not an ATM implied vol.
  vol_universe_5_names  implied correlation from 5 names is NOT the index implied correlation.
"""
from __future__ import annotations

import os
import pickle
import warnings
from pathlib import Path
from typing import Callable, Mapping, Optional

import numpy as np
import pandas as pd

from ..pricing.carry import futures_fair_value
from ..types import MarketData
from . import adapters

INDEX_SYMBOL, ETF_SYMBOL, VIX_SYMBOL, FUTURE_SYMBOL = "^GSPC", "SPY", "^VIX", "ES=F"
RATE_SYMBOL = adapters.RATE_SYMBOL
# Underlying -> Cboe single-stock 30-day implied vol index on Yahoo.
# ^VXGOG: the share class of the option set is not verifiable from here (Cboe is not reachable).
# GOOGL is used; GOOG and GOOGL daily returns are close to identical (reported in quality).
VOL_INDEX: dict[str, str] = {"AAPL": "^VXAPL", "AMZN": "^VXAZN", "GOOGL": "^VXGOG", "GS": "^VXGS", "IBM": "^VXIBM"}
MARKET_STATE: dict[str, str] = {"dspx": "^DSPX", "vix3m": "^VIX3M", "vix9d": "^VIX9D", "skew": "^SKEW",
                                "vvix": "^VVIX"}
DIV_YIELD = 0.012
MAX_MISSING = 0.02        # a stock is dropped when it lacks a bar on more than this share of sessions
IV_FFILL_DAYS = 3         # a stale vol index print is carried at most this many sessions
PRICE_FFILL_DAYS = 5
MAX_SYMBOLS = 150
TRADING_DAYS = 252.0

UNMEASURABLE: dict[str, str] = {
    "cash_futures_basis": ("Yahoo ES=F daily bars close later than the 16:00 ET cash index close, so a daily "
                           "future versus cash basis is non-synchronous price noise. Needs synchronized intraday "
                           "quotes. The panel carries a synthetic fair-value future, so this pattern has no signal."),
    "etf_nav_premium": ("No history of the published ETF NAV in free daily data. Needs intraday ETF quotes against "
                        "an intraday indicative NAV. The panel sets etf_nav = etf_price, so the premium is zero."),
}
UNAVAILABLE: dict[str, str] = {
    "index_rebalance": "index_events is None: no free feed of index adds and deletes with announce dates",
    "parity_borrow": "implied_fwd_gap is None: needs option chains (Cboe refuses this client; use the snapshot store)",
    "earnings_vol_rv": "earnings is None: no free earnings calendar with history",
    "skew_rv": "skew25 is None: needs option chains (Cboe refuses this client; use the snapshot store)",
}
# Patterns each panel can support. Everything else is unmeasurable, unavailable, or meaningless there
# (for example a 5-name basket against the index on the vol panel).
PANEL_PATTERNS: dict[str, tuple[str, ...]] = {
    "equity": ("residual_reversion", "lead_lag", "sparse_basket_arb"),
    "vol": ("dispersion", "implied_corr_timing", "vrp_index_hedged"),
}
HEDGE_NOTE = ("fut_price is synthetic: index_level * exp((rate - index_div_yield) * fut_dte / 365) on the quarterly "
              "third-Friday calendar. Hedging with it equals hedging with the cash index at fair carry: no basis "
              "risk, no roll slippage, no asynchronous-close noise. Real futures hedges will be noisier.")
WEIGHTS_NOTE = ("index_weights are today's SPY weights renormalized over the kept names and held constant back in "
                "time. Today's large weights are past winners, so weight-sensitive results (sparse_basket_arb, "
                "implied correlation, dispersion weights) are biased, and the universe is survivorship selected.")


def live_patterns(md: MarketData) -> list[str]:
    """Pattern names worth running on a live panel: PANEL_PATTERNS for its kind (meta['panel']),
    minus anything listed in meta['unmeasurable']. Pass the result to pipeline.run_research(patterns=...)."""
    names = PANEL_PATTERNS.get(md.meta.get("panel", "equity"), PANEL_PATTERNS["equity"])
    return [n for n in names if n not in (md.meta.get("unmeasurable") or {})]


# --------------------------------------------------------------------------------------
# cache location
# --------------------------------------------------------------------------------------
def live_dir(directory: Optional[str | os.PathLike] = None) -> Path:
    """Directory of the saved panels: argument, else env ARBLAB_LIVE_DIR, else <repo>/data/live."""
    return Path(directory or os.environ.get("ARBLAB_LIVE_DIR") or Path(__file__).resolve().parents[2] / "data" / "live")


def panels_path(directory: Optional[str | os.PathLike] = None) -> Path:
    return live_dir(directory) / "panels.pkl"


# --------------------------------------------------------------------------------------
# small pure helpers
# --------------------------------------------------------------------------------------
def _clean(frame: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    if frame is None or len(frame) == 0:
        return None
    return frame[~frame.index.duplicated(keep="last")].sort_index()


def _on(s: pd.Series, dates: pd.DatetimeIndex, limit: Optional[int]) -> pd.Series:
    """Series on `dates`, carrying the last known value forward at most `limit` sessions (None = no cap).
    Forward fill only: row t never sees a value dated after t."""
    s = s[~s.index.duplicated(keep="last")].sort_index().dropna()
    out = s.reindex(s.index.union(dates)).ffill().reindex(dates)
    if limit is None:
        return out
    have = pd.Series(np.where(dates.isin(s.index), np.arange(len(dates)), np.nan), index=dates).ffill()
    stale = pd.Series(np.arange(len(dates)), index=dates) - have       # sessions since the last own print
    return out.where((stale <= limit) | dates.isin(s.index))


def missing_share(frame: Optional[pd.DataFrame], dates: pd.DatetimeIndex) -> float:
    """Share of `dates` on which the symbol has no bar (1.0 when it has no data at all)."""
    if frame is None or len(dates) == 0:
        return 1.0
    return float(1.0 - frame["close"].dropna().index.isin(dates).sum() / len(dates))


def select_universe(prices: Mapping[str, pd.DataFrame], tickers: list[str], dates: pd.DatetimeIndex,
                    max_missing: float = MAX_MISSING) -> tuple[list[str], dict[str, str], dict[str, float]]:
    """Split `tickers` into kept and dropped. Returns (kept, {dropped: reason}, {ticker: missing share}).

    Dropped when no bars came back, when the first bar is later than `max_missing` of the window
    (short history) or when more than `max_missing` of the sessions have no bar.
    """
    kept, dropped, miss = [], {}, {}
    n = len(dates)
    for t in tickers:
        f = _clean(prices.get(t))
        if f is None:
            dropped[t], miss[t] = "no data returned", 1.0
            continue
        m = missing_share(f, dates)
        miss[t] = m
        first = f["close"].dropna().index.min()
        lead = int((dates < first).sum())
        if lead > max_missing * n:
            dropped[t] = f"short history: first bar {first.date()}, {lead} of {n} sessions before it"
        elif m > max_missing:
            dropped[t] = f"missing bars on {m:.1%} of sessions"
        else:
            kept.append(t)
    return kept, dropped, miss


def _static_weights(weights: pd.Series, tickers: list[str], dates: pd.DatetimeIndex) -> tuple[pd.DataFrame, float]:
    w = pd.Series(weights, dtype=float).reindex(tickers).fillna(0.0).clip(lower=0.0)
    cover = float(w.sum())
    if cover <= 0:
        raise ValueError("no positive index weight among the kept tickers")
    w = w / cover
    return pd.DataFrame(np.tile(w.to_numpy(), (len(dates), 1)), index=dates, columns=tickers), cover


def _ulps(x, k: int):
    """x moved by k units in the last place."""
    return x + k * np.spacing(np.abs(x))


def carry_basis(fut: pd.Series, idx: pd.Series, rate: pd.Series, div: pd.Series, dte: pd.Series) -> pd.Series:
    """Carry-adjusted log basis, written exactly as patterns.cash_futures_basis computes it."""
    return np.log(fut) - np.log(idx) - (rate - div) * dte / 365.0


def _zero_basis_search(a: np.ndarray, carry: np.ndarray, div: np.ndarray, dte: np.ndarray, shifts) -> tuple:
    """Per row: (fut, rate) with ln(fut) - a == (rate - div) * dte / 365 exactly, NaN where not found.
    Tries targets ln(fut) = a + carry moved by each of `shifts` units in the last place."""
    f_out, r_out = np.full(a.shape, np.nan), np.full(a.shape, np.nan)
    steps = sorted(range(-40, 41), key=abs)
    for kb in shifts:
        todo = np.isnan(f_out)
        if not todo.any():
            break
        b = _ulps(a[todo] + carry[todo], kb)       # a representable ln(fut) near a + carry
        cp = b - a[todo]                           # the carry that target implies (exact subtraction)
        d, n = div[todo], dte[todo]
        f0, r0 = np.exp(b), cp * 365.0 / n + d
        f_hit, r_hit = np.full(b.shape, np.nan), np.full(b.shape, np.nan)
        for k in steps:
            f, r = _ulps(f0, k), _ulps(r0, k)
            f_hit = np.where(np.isnan(f_hit) & (np.log(f) == b), f, f_hit)
            r_hit = np.where(np.isnan(r_hit) & ((r - d) * n / 365.0 == cp), r, r_hit)
        ok = ~np.isnan(f_hit) & ~np.isnan(r_hit)
        rows = np.flatnonzero(todo)[ok]
        f_out[rows], r_out[rows] = f_hit[ok], r_hit[ok]
    return f_out, r_out


def synthetic_future(idx: pd.Series, rate: pd.Series, div: pd.Series, dte: pd.Series,
                     max_shift: int = 300) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Synchronous fair-value future, with rate and dividend yield nudged so that its carry-adjusted
    basis is EXACTLY 0.0.

    fut = idx * exp((rate - div) * dte / 365). In floating point that leaves a basis of about 1e-16,
    and a z-score of rounding noise would trade. So `fut`, `rate` and (only where needed) `div` are
    moved by a few units in the last place (relative change below 1e-9, far inside the quote
    precision of ^IRX) until ln(fut) - ln(idx) - (rate - div) * dte / 365 == 0.0 in every row. The
    basis pattern then sees a zero-variance signal and holds no position.
    Returns (fut_price, rate, index_div_yield). A row that cannot be solved keeps the plain fair value
    (none expected; meta['basis_exact_zero_rows'] counts the solved rows).
    """
    plain = pd.Series(futures_fair_value(idx.to_numpy(), rate.to_numpy(), div.to_numpy(), dte.to_numpy()),
                      index=idx.index)
    a, n = np.log(idx).to_numpy(), dte.to_numpy(dtype=float)
    shifts = sorted(range(-int(max_shift), int(max_shift) + 1), key=abs)
    f, r = np.full(a.shape, np.nan), np.full(a.shape, np.nan)
    d = div.to_numpy(dtype=float).copy()
    for kd in sorted(range(-8, 9), key=abs):       # the dividend lever is used only for rows still unsolved
        todo = np.isnan(f)
        if not todo.any():
            break
        dk = _ulps(div.to_numpy(dtype=float)[todo], kd)
        carry = (rate.to_numpy()[todo] - dk) * n[todo] / 365.0
        fk, rk = _zero_basis_search(a[todo], carry, dk, n[todo], shifts)
        hit = ~np.isnan(fk)
        rows = np.flatnonzero(todo)[hit]
        f[rows], r[rows], d[rows] = fk[hit], rk[hit], dk[hit]
    fut = pd.Series(f, index=idx.index).fillna(plain)
    new_rate = pd.Series(r, index=idx.index).fillna(rate)
    new_div = pd.Series(d, index=idx.index)
    bad = carry_basis(fut, idx, new_rate, new_div, dte) != 0.0     # verify with the pattern's own expression
    return (fut.where(~bad, plain).rename("fut_price"), new_rate.where(~bad, rate).rename("rate"),
            new_div.where(~bad, div).rename("index_div_yield"))


def assemble_panel(prices: Mapping[str, pd.DataFrame], tickers: list[str], weights: pd.Series,
                   dates: pd.DatetimeIndex, *, sector: Optional[pd.Series] = None,
                   iv30: Optional[pd.DataFrame] = None, div_yield: float = DIV_YIELD,
                   roll_days: int = 8, meta: Optional[dict] = None) -> MarketData:
    """Pure assembly of one live panel on `dates` (no network, no selection: `tickers` are final).

    `prices` maps ticker / symbol to adapters.parse_yahoo_chart frames and must hold ^GSPC, SPY, ^IRX
    and ^VIX. close = adjclose (split and dividend adjusted), dollar_volume = split-adjusted close
    times volume (dividend adjustment would understate past dollars), etf_price = SPY adjclose,
    etf_nav = etf_price, fut_price = synthetic fair value (see synthetic_future). See the module docstring.
    """
    def col(sym: str, name: str) -> pd.Series:
        f = _clean(prices.get(sym))
        if f is None:
            raise ValueError(f"missing core series {sym}")
        return f[name]

    idx = _on(col(INDEX_SYMBOL, "close"), dates, 0).rename("index_level")
    etf = _on(col(ETF_SYMBOL, "adjclose"), dates, PRICE_FFILL_DAYS).rename("etf_price")
    rate = adapters.discount_yield_to_continuous(_on(col(RATE_SYMBOL, "close"), dates, None)).rename("rate")
    vix = (_on(col(VIX_SYMBOL, "close").where(lambda x: x > 0), dates, IV_FFILL_DAYS) / 100.0).rename("index_iv30")
    div = pd.Series(float(div_yield), index=dates, name="index_div_yield")
    dte = adapters.front_future_dte(dates, roll_days)
    raw_rate = rate
    fut, rate, div = synthetic_future(idx, rate, div, dte)

    frames = {t: _clean(prices[t]) for t in tickers}
    close = pd.DataFrame({t: _on(frames[t]["adjclose"], dates, PRICE_FFILL_DAYS) for t in tickers})
    raw = pd.DataFrame({t: _on(frames[t]["close"], dates, PRICE_FFILL_DAYS) for t in tickers})
    volume = pd.DataFrame({t: frames[t]["volume"] for t in tickers}).reindex(dates).fillna(0.0)
    index_weights, cover = _static_weights(weights, tickers, dates)
    sec = None
    if sector is not None:
        sec = pd.Series(sector).copy()
        sec.index = [str(i).strip().upper() for i in sec.index]
        sec = sec[~sec.index.duplicated()].reindex(tickers).fillna("Unknown")
    m = dict(source="live", index="SPX", asof=str(dates[-1].date()), weights_static=True, weights_note=WEIGHTS_NOTE,
             weights_coverage=cover, synthetic_future=True, hedge_note=HEDGE_NOTE, etf_nav_is_price=True,
             etf_price_adjusted=True, div_yield_constant=True, close_is_adjclose=True,
             index_iv30_is_vix=True, unmeasurable=dict(UNMEASURABLE), unavailable=dict(UNAVAILABLE))
    m["rate_max_adjustment"] = float((rate - raw_rate).abs().max())   # last-place snap, see synthetic_future
    m["basis_exact_zero_rows"] = int((carry_basis(fut, idx, rate, div, dte) == 0.0).sum())
    m.update(meta or {})
    md = MarketData(dates=dates, close=close, dollar_volume=raw * volume, index_level=idx, index_weights=index_weights,
                    etf_price=etf, etf_nav=etf.rename("etf_nav").copy(), fut_price=fut, fut_dte=dte, rate=rate,
                    index_div_yield=div, iv30=iv30, index_iv30=vix, skew25=None, index_skew25=None,
                    implied_fwd_gap=None, borrow_fee=None, earnings=None, index_events=None, sector=sec, meta=m)
    md.validate()
    return md


def vol_frame(prices: Mapping[str, pd.DataFrame], dates: pd.DatetimeIndex,
              vol_index: Mapping[str, str] = VOL_INDEX) -> tuple[pd.DataFrame, dict]:
    """iv30 = vol index / 100 per underlying on `dates`, forward filled at most IV_FFILL_DAYS sessions.
    Non-positive prints are treated as missing. Returns (frame, {ticker: stats})."""
    cols, stats = {}, {}
    for t, sym in vol_index.items():
        f = _clean(prices.get(sym))
        if f is None:
            stats[t] = dict(symbol=sym, error="no data returned")
            continue
        own = f["close"].where(f["close"] > 0).dropna()
        s = _on(own, dates, IV_FFILL_DAYS) / 100.0
        cols[t] = s
        stats[t] = dict(symbol=sym, rows=int(own.index.isin(dates).sum()),
                        missing_before_fill=float(1.0 - own.index.isin(dates).sum() / max(len(dates), 1)),
                        filled=int(s.notna().sum() - own.index.isin(dates).sum()))
    return pd.DataFrame(cols, index=dates), stats


# --------------------------------------------------------------------------------------
# quality checks
# --------------------------------------------------------------------------------------
def basket_index_stats(md: MarketData) -> dict:
    """Weighted constituent return versus index return: correlation, beta, annualized tracking error.
    Weights of names without a return that day are renormalized over the rest."""
    r = md.close.pct_change(fill_method=None)
    w = md.index_weights.where(r.notna(), 0.0)
    b = (r.fillna(0.0) * w).sum(axis=1) / w.sum(axis=1).replace(0.0, np.nan)
    i = md.index_level.pct_change(fill_method=None)
    ok = b.notna() & i.notna()
    b, i = b[ok], i[ok]
    if len(b) < 3:
        return dict(corr=np.nan, beta=np.nan, tracking_error_ann=np.nan, n=int(len(b)))
    return dict(corr=float(np.corrcoef(b, i)[0, 1]), beta=float(np.cov(b, i)[0, 1] / i.var()),
                tracking_error_ann=float((b - i).std() * np.sqrt(TRADING_DAYS)), n=int(len(b)))


def panel_quality(md: MarketData) -> dict:
    """Row counts, date range, NaN shares and sanity numbers for one panel."""
    q = dict(rows=int(len(md.dates)), tickers=int(len(md.tickers)),
             start=str(md.dates[0].date()), end=str(md.dates[-1].date()),
             nan_share_close=float(md.close.isna().to_numpy().mean()),
             zero_volume_share=float((md.dollar_volume <= 0).to_numpy().mean()),
             weights_coverage=float(md.meta.get("weights_coverage", np.nan)),
             basket_vs_index=basket_index_stats(md),
             max_abs_synthetic_basis_bps=float((1e4 * carry_basis(md.fut_price, md.index_level, md.rate,
                                                                  md.index_div_yield, md.fut_dte)).abs().max()),
             max_abs_etf_premium_bps=float((1e4 * (md.etf_price / md.etf_nav - 1.0)).abs().max()),
             rate_range=(float(md.rate.min()), float(md.rate.max())),
             index_iv30_range=(float(md.index_iv30.min()), float(md.index_iv30.max())),
             index_iv30_nan=int(md.index_iv30.isna().sum()))
    if md.iv30 is not None:
        q["iv30_min"] = {t: float(v) for t, v in md.iv30.min().items()}
        q["iv30_max"] = {t: float(v) for t, v in md.iv30.max().items()}
        q["iv30_last"] = {t: float(v) for t, v in md.iv30.iloc[-1].items()}
        q["iv30_in_0p1_1p0_share"] = float(((md.iv30 >= 0.1) & (md.iv30 <= 1.0)).to_numpy().mean())
        rv = md.close.pct_change(fill_method=None).rolling(21).std() * np.sqrt(TRADING_DAYS)
        q["iv30_minus_rv21_mean"] = {t: float(v) for t, v in (md.iv30 - rv).mean().items()}
    return q


def format_quality(q: Mapping) -> str:
    """Human-readable summary of the quality dict returned by build_live_panels."""
    lines = []
    for name in ("equity", "vol"):
        p = q.get(name)
        if not p:
            continue
        b = p["basket_vs_index"]
        lines.append(f"[{name}] {p['rows']} rows x {p['tickers']} tickers, {p['start']} to {p['end']}; "
                     f"NaN close share {p['nan_share_close']:.4%}; weights cover {p['weights_coverage']:.1%} of SPY")
        lines.append(f"  basket vs index: corr {b['corr']:.4f}, beta {b['beta']:.3f}, "
                     f"tracking error {b['tracking_error_ann']:.2%} a year")
        lines.append(f"  index_iv30 {p['index_iv30_range'][0]:.3f} to {p['index_iv30_range'][1]:.3f}; "
                     f"rate {p['rate_range'][0]:.4f} to {p['rate_range'][1]:.4f}; synthetic basis max "
                     f"{p['max_abs_synthetic_basis_bps']:.2e} bps; ETF premium max {p['max_abs_etf_premium_bps']:.2e} bps")
        if "iv30_min" in p:
            lines.append("  iv30 min/last/max: " + ", ".join(
                f"{t} {p['iv30_min'][t]:.2f}/{p['iv30_last'][t]:.2f}/{p['iv30_max'][t]:.2f}" for t in p["iv30_min"]))
            lines.append(f"  iv30 inside [0.1, 1.0]: {p['iv30_in_0p1_1p0_share']:.2%} of cells; mean iv30 minus 21d "
                         "realized: " + ", ".join(f"{t} {v:+.3f}" for t, v in p["iv30_minus_rv21_mean"].items()))
    if "requested" in q:
        lines.append(f"requested {q['requested']} stocks, kept {q['kept']}, dropped {len(q['dropped'])}")
        for t, why in q["dropped"].items():
            lines.append(f"  dropped {t}: {why}")
        worst = sorted(q.get("missing_share", {}).items(), key=lambda kv: -kv[1])[:5]
        lines.append("  largest missing shares among requested: " + ", ".join(f"{t} {m:.2%}" for t, m in worst))
    if q.get("vol_dropped"):
        lines.append(f"vol names dropped: {q['vol_dropped']}")
    if "vol_days_dropped" in q:
        lines.append(f"vol panel: {q['vol_days_dropped']} sessions dropped for a stale or missing vol index, "
                     f"{q.get('vol_cells_filled', 0)} cells forward filled (limit {IV_FFILL_DAYS})")
    if q.get("weekdays_without_index_bar_at_end"):
        lines.append(f"panel ends {q['asof']}: the source has no usable index close yet for "
                     f"{q['weekdays_without_index_bar_at_end']} (holiday, or a null bar at fetch time)")
    if q.get("failed_symbols"):
        lines.append(f"symbols that returned nothing: {q['failed_symbols']}")
    if q.get("symbol_map"):
        lines.append(f"ticker to Yahoo symbol changes: {q['symbol_map']}")
    if q.get("es_async"):
        e = q["es_async"]
        lines.append(f"ES=F diagnostic (not in the panels): daily basis vs fair value std {e['basis_std_bps']:.1f} bps, "
                     f"corr of basis change with next-day index return {e['corr_basis_change_next_index_ret']:+.2f}, "
                     f"with same-day index return {e['corr_basis_change_same_index_ret']:+.2f}")
    ms = q.get("market_state") or {}
    if ms:
        lines.append("market state (last, rows): " + ", ".join(
            f"{k} {s.dropna().iloc[-1]:.2f} ({int(s.notna().sum())})" for k, s in ms.items() if s.notna().any()))
    for name, ok in (q.get("checks") or {}).items():
        lines.append(f"check {name}: {'PASS' if ok else 'FAIL'}")
    return "\n".join(lines)


def _es_async_diagnostic(prices: Mapping[str, pd.DataFrame], md: MarketData) -> Optional[dict]:
    """Evidence for the unmeasurable flag: size of the daily ES=F basis and how it co-moves with the index.
    ES=F never enters a panel."""
    f = _clean(prices.get(FUTURE_SYMBOL))
    if f is None:
        return None
    es = f["close"].reindex(md.dates)
    basis = 1e4 * (np.log(es) - np.log(md.fut_price))
    roll = md.fut_dte.diff() > 0
    d = basis.diff().where(~roll)
    r = md.index_level.pct_change(fill_method=None)
    return dict(rows=int(es.notna().sum()), basis_std_bps=float(basis.std()), basis_abs_median_bps=float(basis.abs().median()),
                basis_change_std_bps=float(d.std()),
                corr_basis_change_next_index_ret=float(d.corr(r.shift(-1))),   # diagnostic only, never traded
                corr_basis_change_same_index_ret=float(d.corr(r)))


# --------------------------------------------------------------------------------------
# build
# --------------------------------------------------------------------------------------
def build_live_panels(n_stocks: int = 100, range: str = "5y", *, max_missing: float = MAX_MISSING,
                      div_yield: float = DIV_YIELD, asof: Optional[pd.Timestamp] = None,
                      fetch_prices: Optional[Callable] = None, fetch_holdings: Optional[Callable] = None,
                      fetch_sectors: Optional[Callable] = None) -> dict:
    """Download and assemble the live panels. Network required (hosts: query2.finance.yahoo.com,
    www.ssga.com, raw.githubusercontent.com). Returns {'equity': MarketData, 'vol': MarketData,
    'quality': dict}. The fetchers can be injected for offline tests.

    Equity: top `n_stocks` SPY holdings by weight; a name is dropped (and reported) when its history
    is short or more than `max_missing` of sessions lack a bar. Vol: the VOL_INDEX names with
    iv30 = vol index / 100, forward filled at most IV_FFILL_DAYS sessions, other sessions dropped.
    """
    fetch_prices = fetch_prices or adapters.fetch_prices
    fetch_holdings = fetch_holdings or adapters.fetch_spy_holdings
    fetch_sectors = fetch_sectors or adapters.fetch_constituents_github
    hold = fetch_holdings()
    hold = hold.assign(ticker=hold["ticker"].astype(str).str.strip().str.upper())
    hold = hold.drop_duplicates("ticker").sort_values("weight", ascending=False, kind="stable")
    all_w = hold.set_index("ticker")["weight"].astype(float)
    top = list(hold["ticker"].head(int(n_stocks)))
    vol_names = [t for t in VOL_INDEX if t in all_w.index]
    try:
        sector = fetch_sectors().set_index("ticker")["sector"]
    except (adapters.FetchError, ValueError, KeyError) as e:
        warnings.warn(f"sectors unavailable ({e})", stacklevel=2)
        sector = None

    stocks = list(dict.fromkeys(top + vol_names))
    core = [INDEX_SYMBOL, ETF_SYMBOL, RATE_SYMBOL, VIX_SYMBOL, FUTURE_SYMBOL]
    symbols = stocks + core + [VOL_INDEX[t] for t in vol_names] + list(MARKET_STATE.values())
    if len(symbols) > MAX_SYMBOLS:
        raise ValueError(f"{len(symbols)} symbols requested, the polite limit is {MAX_SYMBOLS}; lower n_stocks")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        prices = fetch_prices(symbols, range)
    failed = sorted(s for s in symbols if _clean(prices.get(s)) is None)
    for wmsg in caught:
        if "fetch_prices skipped" not in str(wmsg.message):
            warnings.warn(wmsg.message, stacklevel=2)
    need = [s for s in core[:4] if s in failed]
    if need:
        raise adapters.FetchError(adapters.YAHOO_HOST, adapters.YAHOO_CHART_URL, f"core series missing: {need}")

    cut = pd.Timestamp(asof) if asof is not None else adapters.last_complete_session()
    idx = _clean(prices[INDEX_SYMBOL])["close"].dropna().loc[:cut]
    dates = pd.DatetimeIndex(idx.index)
    etf = _on(_clean(prices[ETF_SYMBOL])["adjclose"], dates, PRICE_FFILL_DAYS)
    irx = _on(_clean(prices[RATE_SYMBOL])["close"], dates, None)
    have = etf.notna() & irx.notna()
    if not have.any():
        raise ValueError("no session has the index, the ETF and the rate together")
    dates = dates[dates >= have.idxmax()]

    kept, dropped, miss = select_universe(prices, top, dates, max_missing)
    if not kept:
        raise ValueError("every requested stock was dropped")
    common = dict(range=range, n_requested=int(n_stocks), dropped=dict(dropped), index_div_yield_value=float(div_yield))
    equity = assemble_panel(prices, kept, all_w, dates, sector=sector, div_yield=div_yield,
                            meta=dict(common, panel="equity"))

    # ---- vol panel
    v_kept, v_dropped, _ = select_universe(prices, vol_names, dates, max_missing)
    v_dropped.update({t: "not in the SPY holdings file" for t in VOL_INDEX if t not in all_w.index})
    iv, iv_stats = vol_frame(prices, dates, {t: VOL_INDEX[t] for t in v_kept})
    for t in [t for t in v_kept if t not in iv.columns]:
        v_dropped[t] = f"vol index {VOL_INDEX[t]} returned no data"
    v_kept = [t for t in v_kept if t in iv.columns]
    vol, vol_days_dropped = None, 0
    if v_kept:
        vix = _on(_clean(prices[VIX_SYMBOL])["close"].where(lambda x: x > 0), dates, IV_FFILL_DAYS)
        ok = iv[v_kept].notna().all(axis=1) & vix.notna()
        v_dates = dates[ok.to_numpy()]
        vol_days_dropped = int(len(dates) - len(v_dates))
        vol = assemble_panel(prices, v_kept, all_w, v_dates, sector=sector, iv30=iv.loc[v_dates, v_kept],
                             div_yield=div_yield,
                             meta=dict(common, panel="vol", dropped=dict(v_dropped), vol_universe_5_names=True,
                                       vol_index_symbols={t: VOL_INDEX[t] for t in v_kept},
                                       iv30_is_vol_index=True, iv_ffill_days=IV_FFILL_DAYS,
                                       sessions_dropped=vol_days_dropped,
                                       implied_corr_note=("implied correlation computed from these names is NOT the "
                                                          "index implied correlation (the names cover a small share "
                                                          "of index weight and are all large caps), so "
                                                          "implied_corr_timing and dispersion are indicative only"),
                                       vxgog_underlying_note=("^VXGOG is paired with GOOGL; the option share class "
                                                              "behind the index is not verified")))

    state = {k: _on(_clean(prices[s])["close"], dates, IV_FFILL_DAYS).rename(k)
             for k, s in MARKET_STATE.items() if _clean(prices.get(s)) is not None}
    late = pd.bdate_range(dates[-1], cut)[1:]   # weekdays after the last usable index bar (holidays included)
    quality = dict(asof=str(dates[-1].date()), expected_last_session=str(pd.Timestamp(cut).date()),
                   weekdays_without_index_bar_at_end=[str(d.date()) for d in late], requested=int(n_stocks), kept=len(kept), dropped=dropped,
                   missing_share=miss, vol_dropped=v_dropped, vol_days_dropped=vol_days_dropped,
                   vol_cells_filled=int(sum(s.get("filled", 0) for s in iv_stats.values())), vol_index_stats=iv_stats,
                   failed_symbols=failed, n_symbols=len(symbols),
                   symbol_map={t: adapters.yahoo_symbol(t) for t in stocks if adapters.yahoo_symbol(t) != t},
                   no_sector=[t for t in kept if equity.sector is None or equity.sector.get(t) == "Unknown"],
                   equity=panel_quality(equity), vol=panel_quality(vol) if vol is not None else None,
                   es_async=_es_async_diagnostic(prices, equity), market_state=state,
                   unmeasurable=dict(UNMEASURABLE), unavailable=dict(UNAVAILABLE))
    g = {t: _clean(prices.get(t)) for t in ("GOOG", "GOOGL")}
    if g["GOOG"] is not None and g["GOOGL"] is not None:
        a, b = g["GOOG"]["adjclose"].pct_change(), g["GOOGL"]["adjclose"].pct_change()
        quality["goog_googl_return_corr"] = float(a.corr(b))
    checks = {"basket_index_corr_above_0.97": bool(quality["equity"]["basket_vs_index"]["corr"] > 0.97),
              "synthetic_basis_is_zero": bool(quality["equity"]["max_abs_synthetic_basis_bps"] == 0.0),
              "etf_premium_is_zero": bool(quality["equity"]["max_abs_etf_premium_bps"] == 0.0),
              "index_iv30_looks_like_vol": bool(0.05 < quality["equity"]["index_iv30_range"][0]
                                                and quality["equity"]["index_iv30_range"][1] < 1.0)}
    if vol is not None:
        checks["iv30_within_0.1_1.0"] = bool(min(quality["vol"]["iv30_min"].values()) >= 0.1
                                             and max(quality["vol"]["iv30_max"].values()) <= 1.0)
    quality["checks"] = checks
    return {"equity": equity, "vol": vol, "quality": quality}


# --------------------------------------------------------------------------------------
# snapshot table
# --------------------------------------------------------------------------------------
def live_snapshot_table(panels: Mapping, beta_window: int = 120) -> pd.DataFrame:
    """Per-ticker current facts as of the last row of each panel (uses data up to that close only).

    Index = ticker (equity universe, plus vol names outside it). Columns:
      weight          today's SPY weight renormalized over the equity universe (fraction)
      sector          GICS sector
      rv20, rv60      realized vol of daily returns over the last 20 / 60 sessions, annualized with 252
      beta120, corr120  OLS beta and correlation to the index return over the last `beta_window` sessions
      idio_share      1 - corr120^2: share of the stock's variance not explained by the index
      adv_usd         mean daily dollar volume over the last 20 sessions
      iv30            vol index / 100 (vol names only)
      iv30_minus_rv20 iv30 - rv20 (vol names only); positive = implied above recent realized
      last_close, asof
    """
    rows = []
    for name in ("equity", "vol"):
        md = panels.get(name)
        if md is None:
            continue
        r = md.close.pct_change(fill_method=None)
        i = md.index_level.pct_change(fill_method=None)
        rw, iw = r.iloc[-beta_window:], i.iloc[-beta_window:]
        corr = rw.corrwith(iw)
        beta = rw.apply(lambda c: c.cov(iw)) / iw.var()
        t = pd.DataFrame({
            "weight": md.index_weights.iloc[-1],
            "sector": md.sector if md.sector is not None else "",
            "rv20": r.iloc[-20:].std() * np.sqrt(TRADING_DAYS),
            "rv60": r.iloc[-60:].std() * np.sqrt(TRADING_DAYS),
            f"beta{beta_window}": beta, f"corr{beta_window}": corr, "idio_share": 1.0 - corr ** 2,
            "adv_usd": md.dollar_volume.iloc[-20:].mean(),
            "iv30": md.iv30.iloc[-1] if md.iv30 is not None else np.nan,
            "last_close": md.close.iloc[-1], "asof": str(md.dates[-1].date()), "panel": name})
        t["iv30_minus_rv20"] = t["iv30"] - t["rv20"]
        rows.append(t)
    if not rows:
        raise ValueError("no panel to summarize")
    out = rows[0]
    if len(rows) > 1:
        v = rows[1]
        both = v.index.intersection(out.index)
        out.loc[both, ["iv30", "iv30_minus_rv20"]] = v.loc[both, ["iv30", "iv30_minus_rv20"]]
        extra = v.loc[v.index.difference(out.index)].copy()
        extra["weight"] = np.nan   # the vol-panel weight is on a different base: not comparable
        out = pd.concat([out, extra]) if len(extra) else out
    out.index.name = "ticker"
    cols = ["weight", "sector", "rv20", "rv60", f"beta{beta_window}", f"corr{beta_window}", "idio_share", "adv_usd",
            "iv30", "iv30_minus_rv20", "last_close", "asof", "panel"]
    return out[cols].sort_values("weight", ascending=False, na_position="last")


# --------------------------------------------------------------------------------------
# persistence
# --------------------------------------------------------------------------------------
def save_panels(panels: Mapping, directory: Optional[str | os.PathLike] = None) -> Path:
    """Pickle the panels dict to <dir>/panels.pkl and write <dir>/snapshot.csv. Returns the pickle path."""
    path = panels_path(directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(dict(panels), f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)
    live_snapshot_table(panels).to_csv(path.parent / "snapshot.csv")
    return path


def load_panels(directory: Optional[str | os.PathLike] = None) -> dict:
    """Panels saved by save_panels. No network. Only load files this package wrote (pickle)."""
    path = panels_path(directory)
    if not path.exists():
        raise FileNotFoundError(f"no saved live panels at {path}; run `python -m arblab.data.live` with network access")
    with open(path, "rb") as f:
        panels = pickle.load(f)
    for name in ("equity", "vol"):
        md = panels.get(name)
        if md is None:
            continue
        md.validate()
        if (carry_basis(md.fut_price, md.index_level, md.rate, md.index_div_yield, md.fut_dte) != 0.0).any():
            # another math library can round ln() differently: restore the exact zero basis on this machine
            md.fut_price, md.rate, md.index_div_yield = synthetic_future(md.index_level, md.rate,
                                                                         md.index_div_yield, md.fut_dte)
    return panels


def get_live_panels(refresh: bool = False, n_stocks: int = 100, range: str = "5y",
                    directory: Optional[str | os.PathLike] = None) -> dict:
    """Saved panels when present (offline), else build and save. `refresh=True` always rebuilds."""
    if not refresh and panels_path(directory).exists():
        return load_panels(directory)
    panels = build_live_panels(n_stocks=n_stocks, range=range)
    save_panels(panels, directory)
    return panels


def main(argv: Optional[list[str]] = None) -> int:
    """`python -m arblab.data.live [--n 100] [--range 5y] [--dir DIR] [--cached]`: build, check, save."""
    import argparse

    ap = argparse.ArgumentParser(prog="python -m arblab.data.live", description="Build and save the live panels.")
    ap.add_argument("--n", type=int, default=100, help="number of top SPY holdings")
    ap.add_argument("--range", default="5y")
    ap.add_argument("--dir", default=None, help="output directory (default data/live)")
    ap.add_argument("--cached", action="store_true", help="print the saved panels instead of downloading")
    a = ap.parse_args(argv)
    if a.cached:
        panels = load_panels(a.dir)
    else:
        try:
            panels = build_live_panels(n_stocks=a.n, range=a.range)
        except adapters.FetchError as e:
            raise SystemExit(f"live data unavailable: {e}")
        print(f"wrote {save_panels(panels, a.dir)}")
    print(format_quality(panels["quality"]))
    with pd.option_context("display.width", 220, "display.max_columns", 20, "display.max_rows", 30,
                           "display.float_format", lambda v: f"{v:,.3f}" if abs(v) < 1e5 else f"{v:,.3g}"):
        print(live_snapshot_table(panels).drop(columns=["asof", "panel"]).head(25).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
