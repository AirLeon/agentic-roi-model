"""Real-data adapters: Yahoo daily bars, Cboe delayed option chains, SSGA ETF holdings.

Standard library HTTP only (urllib). Every network call goes through `http_get`, which adds a
disk cache, per-host rate limiting, retries and error messages that name the failing host.
Parsers are pure functions of the payload so they can be tested offline.

Units: prices in USD, vols and rates as decimals (0.25 = 25%), weights as fractions summing to 1,
times in years on an ACT/365 calendar-day basis unless stated.

Timing: a daily bar dated t is treated as known at the close of t. Sources close at different
clock times (cash index 16:00 ET, VIX 16:15 ET, ES/NQ settlement later), so cross-layer series
from this module are not perfectly synchronous. `build_market_data` flags that in `meta`.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
import warnings
import zipfile
from pathlib import Path
from typing import Callable, Iterable, Mapping, Optional
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd

from ..types import MarketData

USER_AGENT = "Mozilla/5.0"   # plain client string; this module never imitates a full browser
YAHOO_HOST = "query2.finance.yahoo.com"   # query1 is not reachable from every network; query2 serves the same API
YAHOO_CHART_URL = "https://" + YAHOO_HOST + "/v8/finance/chart/{symbol}?range={range}&interval=1d&events=div,splits"
CBOE_CHAIN_URL = "https://cdn.cboe.com/api/global/delayed_quotes/options/{symbol}.json"
SSGA_SPY_URL = ("https://www.ssga.com/us/en/intermediary/library-content/products/fund-data/etfs/us/"
                "holdings-daily-us-en-spy.xlsx")
GITHUB_CONSTITUENTS_URL = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"

CBOE_BLOCKED_HINT = ("Cboe refused this client (bot protection in front of the delayed quotes). This is a deliberate "
                     "block by the site: do not work around it. Run `python -m arblab collect` from a machine "
                     "Cboe serves; the daily snapshot store then feeds iv30, skew25 and implied_fwd_gap.")

CBOE_INDEX_SYMBOLS = frozenset({"SPX", "NDX", "RUT", "VIX", "XSP", "DJX", "OEX", "XEO", "MRUT", "XND"})
INDEX_SOURCES: dict[str, dict[str, str]] = {
    "SPX": {"index": "^GSPC", "future": "ES=F", "etf": "SPY", "vol": "^VIX"},
    "NDX": {"index": "^NDX", "future": "NQ=F", "etf": "QQQ", "vol": "^VXN"},
}
RATE_SYMBOL = "^IRX"
MIN_HOST_INTERVAL = 0.5   # seconds between two requests to the same host
DAYS_PER_YEAR = 365.0

_last_call: dict[str, float] = {}


class FetchError(RuntimeError):
    """A download failed. `host` names the server that failed."""

    def __init__(self, host: str, url: str, reason: str):
        self.host, self.url, self.reason = host, url, reason
        super().__init__(f"fetch failed for host {host}: {reason} (url: {url})")


# --------------------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------------------
def cache_dir() -> Path:
    """Cache directory: env ARBLAB_CACHE, default ~/.cache/arblab. Created on demand."""
    d = Path(os.environ.get("ARBLAB_CACHE") or (Path.home() / ".cache" / "arblab"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def _cache_path(url: str) -> Path:
    host = urllib.parse.urlsplit(url).hostname or "unknown"
    return cache_dir() / f"{host}_{hashlib.sha256(url.encode()).hexdigest()[:24]}.bin"


def _ssl_context() -> ssl.SSLContext:
    """Default verifying context. Loads the CA bundle in SSL_CERT_FILE when that file exists."""
    ctx = ssl.create_default_context()
    ca = os.environ.get("SSL_CERT_FILE")
    if ca and os.path.isfile(ca):
        ctx.load_verify_locations(cafile=ca)
    return ctx


def _urlopen(url: str, timeout: float) -> bytes:
    """One raw GET. urllib reads HTTPS_PROXY / HTTP_PROXY from the environment by default."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*",
                                               "Accept-Language": "en-US,en;q=0.9"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler(),
                                         urllib.request.HTTPSHandler(context=_ssl_context()))
    with opener.open(req, timeout=timeout) as resp:
        return resp.read()


def _throttle(host: str) -> None:
    wait = _last_call.get(host, 0.0) + MIN_HOST_INTERVAL - time.monotonic()
    if wait > 0:
        time.sleep(wait)
    _last_call[host] = time.monotonic()


def http_get(url: str, timeout: float = 20.0, retries: int = 3, *, max_age: Optional[float] = 3600.0,
             backoff: float = 1.0) -> bytes:
    """GET `url` and return the body bytes. The only network entry point of the package.

    Disk cache keyed by URL: a cached body younger than `max_age` seconds is returned without a
    request (`max_age=None` disables reading the cache, the response is still stored).
    Polite: at least MIN_HOST_INTERVAL seconds between calls to one host, exponential backoff
    (`backoff * 2**attempt` seconds) between retries. HTTP 429 and 5xx are retried; other 4xx
    (except 408) are not, because a refusal is an answer and not a transient fault.
    Raises FetchError naming the host. Stale cache is never served silently.
    """
    host = urllib.parse.urlsplit(url).hostname or "unknown"
    path = _cache_path(url)
    if max_age is not None and path.exists() and time.time() - path.stat().st_mtime <= max_age:
        return path.read_bytes()
    reason = "no attempt made"
    for attempt in range(max(1, int(retries))):
        _throttle(host)
        try:
            body = _urlopen(url, timeout)
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(body)
            tmp.replace(path)
            return body
        except urllib.error.HTTPError as e:
            reason = f"HTTP {e.code} {e.reason}"
            if 400 <= e.code < 500 and e.code not in (408, 429):
                break
        except (urllib.error.URLError, TimeoutError, ConnectionError, ssl.SSLError, OSError) as e:
            reason = f"{type(e).__name__}: {getattr(e, 'reason', e)}"
        if attempt + 1 < retries:
            time.sleep(backoff * 2 ** attempt)
    raise FetchError(host, url, reason)


# --------------------------------------------------------------------------------------
# small tolerant helpers
# --------------------------------------------------------------------------------------
def _num(x) -> float:
    """float(x) or NaN for None / blanks / junk."""
    try:
        if x is None or x == "":
            return np.nan
        return float(str(x).replace(",", "")) if isinstance(x, str) else float(x)
    except (TypeError, ValueError):
        return np.nan


def _col(seq, n: int) -> np.ndarray:
    """Payload list -> float array of length n (missing or short lists become NaN)."""
    out = np.full(n, np.nan)
    if isinstance(seq, list):
        vals = [_num(v) for v in seq[:n]]
        out[: len(vals)] = vals
    return out


def yahoo_symbol(ticker: str) -> str:
    """Holdings-file ticker -> Yahoo symbol (BRK.B -> BRK-B). Index and futures symbols pass through."""
    t = str(ticker).strip().upper()
    return t if t.startswith("^") or "=" in t else t.replace(".", "-").replace("/", "-")


# --------------------------------------------------------------------------------------
# (1) Yahoo chart API
# --------------------------------------------------------------------------------------
PRICE_COLUMNS = ["open", "high", "low", "close", "adjclose", "volume", "dividend", "split"]


def parse_yahoo_chart(payload: Mapping | str | bytes) -> pd.DataFrame:
    """Yahoo v8 chart payload -> daily DataFrame indexed by exchange-local date.

    Columns: open, high, low, close (split adjusted, as Yahoo reports), adjclose (split and
    dividend adjusted), volume (shares), dividend (cash per share on the ex date, else 0),
    split (ratio numerator/denominator on the split date, else 1).
    Rows with a null close are dropped; adjclose falls back to close when absent.
    Raises ValueError when Yahoo returns an error object or no result.
    """
    if isinstance(payload, (bytes, str)):
        payload = json.loads(payload)
    chart = (payload or {}).get("chart") or {}
    if chart.get("error"):
        err = chart["error"]
        raise ValueError(f"yahoo chart error: {err.get('code')}: {err.get('description')}")
    result = chart.get("result") or []
    if not result or not result[0]:
        raise ValueError("yahoo chart payload has no result")
    res = result[0]
    meta = res.get("meta") or {}
    off = int(_num(meta.get("gmtoffset")) if np.isfinite(_num(meta.get("gmtoffset"))) else 0)

    def to_date(ts) -> pd.DatetimeIndex:
        return pd.to_datetime(np.asarray(ts, dtype="int64") + off, unit="s").normalize()

    ts = [t for t in (res.get("timestamp") or []) if t is not None]
    n = len(ts)
    ind = res.get("indicators") or {}
    q = ((ind.get("quote") or [{}])[0]) or {}
    adj = ((ind.get("adjclose") or [{}])[0]) or {}
    df = pd.DataFrame({k: _col(q.get(k), n) for k in ("open", "high", "low", "close", "volume")},
                      index=to_date(ts) if n else pd.DatetimeIndex([]))
    df.insert(4, "adjclose", _col(adj.get("adjclose"), n))
    df["adjclose"] = df["adjclose"].fillna(df["close"])
    df["dividend"], df["split"] = 0.0, 1.0
    df = df[df["close"].notna()]
    df = df[~df.index.duplicated(keep="last")].sort_index()
    ev = res.get("events") or {}
    for d in (ev.get("dividends") or {}).values():
        day = to_date([int(_num((d or {}).get("date")))])[0] if np.isfinite(_num((d or {}).get("date"))) else None
        if day is not None and day in df.index:
            df.loc[day, "dividend"] = _num(d.get("amount"))
    for s in (ev.get("splits") or {}).values():
        s = s or {}
        num, den = _num(s.get("numerator")), _num(s.get("denominator"))
        if np.isfinite(_num(s.get("date"))) and np.isfinite(num) and den and np.isfinite(den):
            day = to_date([int(_num(s.get("date")))])[0]
            if day in df.index:
                df.loc[day, "split"] = num / den
    df.index.name = "date"
    df.attrs["symbol"] = meta.get("symbol")
    df.attrs["currency"] = meta.get("currency")
    return df[PRICE_COLUMNS]


def fetch_prices(symbols: Iterable[str], range: str = "5y", *, errors: str = "skip",
                 max_age: Optional[float] = 6 * 3600.0) -> dict[str, pd.DataFrame]:
    """Daily bars per symbol from the Yahoo chart API. Keys are the symbols as passed.

    Each frame has at least close, adjclose, volume (see parse_yahoo_chart for all columns).
    errors='skip': a failing symbol is left out and named in a warning. errors='raise': the first
    failure propagates.
    Raises FetchError when every symbol fails.
    """
    out: dict[str, pd.DataFrame] = {}
    failed: dict[str, str] = {}
    for sym in dict.fromkeys(symbols):
        url = YAHOO_CHART_URL.format(symbol=urllib.parse.quote(yahoo_symbol(sym), safe=""), range=range)
        try:
            out[sym] = parse_yahoo_chart(http_get(url, max_age=max_age))
        except (FetchError, ValueError) as e:
            if errors == "raise":
                raise
            failed[sym] = str(e)
    if failed:
        if not out:
            raise FetchError(YAHOO_HOST, YAHOO_CHART_URL,
                             f"all {len(failed)} symbols failed, first: {next(iter(failed.values()))}")
        warnings.warn(f"fetch_prices skipped {len(failed)} symbols: {sorted(failed)}", stacklevel=2)
    return out


# --------------------------------------------------------------------------------------
# (2) Cboe delayed option chains
# --------------------------------------------------------------------------------------
CHAIN_COLUMNS = ["root", "expiry", "cp", "strike", "bid", "ask", "mid", "iv", "delta", "vega", "oi", "volume"]
_OCC_TAIL = re.compile(r"^(\d{6})([CP])(\d{8})$")


def parse_occ_symbol(symbol: str) -> tuple[str, pd.Timestamp, str, float]:
    """OCC option symbol -> (root, expiry, 'C'|'P', strike).

    Format: root (1 to 6 chars, optional padding spaces) + YYMMDD + C/P + strike * 1000 as 8 digits.
    Example: 'AAPL240119C00150000' -> ('AAPL', 2024-01-19, 'C', 150.0). Raises ValueError otherwise.
    """
    s = str(symbol).strip().upper()
    m = _OCC_TAIL.match(s[-15:]) if len(s) > 15 else None
    root = s[:-15].strip()
    if not m or not root:
        raise ValueError(f"not an OCC option symbol: {symbol!r}")
    try:
        expiry = pd.Timestamp(year=2000 + int(m.group(1)[:2]), month=int(m.group(1)[2:4]), day=int(m.group(1)[4:]))
    except ValueError as e:
        raise ValueError(f"bad expiry in OCC option symbol: {symbol!r}") from e
    return root, expiry, m.group(2), int(m.group(3)) / 1000.0


def parse_cboe_chain(payload: Mapping | str | bytes) -> pd.DataFrame:
    """Cboe delayed-quotes payload -> chain DataFrame, one row per listed option.

    Columns: root, expiry (Timestamp), cp ('C'/'P'), strike, bid, ask, mid, iv (decimal, annualized),
    delta, vega, oi (open interest, contracts), volume (contracts).
    mid = (bid + ask) / 2 only where ask > 0 and ask >= bid >= 0, else NaN. iv <= 0 becomes NaN
    (Cboe reports 0 when it cannot solve). Unparseable rows are dropped.
    attrs: 'spot' (data.current_price), 'asof' (payload timestamp, Timestamp or None), 'symbol'.
    """
    if isinstance(payload, (bytes, str)):
        payload = json.loads(payload)
    data = (payload or {}).get("data") or {}
    rows = []
    for o in data.get("options") or []:
        try:
            root, expiry, cp, strike = parse_occ_symbol((o or {}).get("option"))
        except ValueError:
            continue
        rows.append((root, expiry, cp, strike, _num(o.get("bid")), _num(o.get("ask")), _num(o.get("iv")),
                     _num(o.get("delta")), _num(o.get("vega")), _num(o.get("open_interest")), _num(o.get("volume"))))
    df = pd.DataFrame(rows, columns=["root", "expiry", "cp", "strike", "bid", "ask", "iv", "delta", "vega",
                                     "oi", "volume"])
    df["expiry"] = pd.to_datetime(df["expiry"])
    ok = (df["ask"] > 0) & (df["bid"] >= 0) & (df["ask"] >= df["bid"])
    df["mid"] = ((df["bid"] + df["ask"]) / 2.0).where(ok)
    df["iv"] = df["iv"].where(df["iv"] > 0)
    df = df[CHAIN_COLUMNS].sort_values(["expiry", "strike", "cp"]).reset_index(drop=True)
    stamp = (payload or {}).get("timestamp") or data.get("last_trade_time")
    asof = pd.to_datetime(stamp, errors="coerce") if stamp else pd.NaT
    df.attrs["asof"] = None if pd.isna(asof) else pd.Timestamp(asof).tz_localize(None)
    df.attrs["spot"] = _num(data.get("current_price") if data.get("current_price") is not None else data.get("close"))
    df.attrs["symbol"] = data.get("symbol")
    return df


def cboe_symbol(symbol: str) -> str:
    """Ticker -> Cboe URL symbol: upper case, index symbols prefixed with an underscore (_SPX)."""
    s = str(symbol).strip().upper().lstrip("^").replace("-", ".")
    if s.startswith("_"):
        return s
    return "_" + s if s in CBOE_INDEX_SYMBOLS else s


def fetch_chain(symbol: str, *, max_age: Optional[float] = 900.0) -> pd.DataFrame:
    """Delayed option chain for one underlying from cdn.cboe.com (quotes delayed about 15 minutes).

    Returns the parse_cboe_chain frame (expiry, cp, strike, bid, ask, mid, iv, delta, vega, oi,
    volume, plus root). Raises FetchError or ValueError (empty chain).
    When Cboe answers with a refusal (HTTP 401/403) or a bot-check page instead of JSON, the
    FetchError carries CBOE_BLOCKED_HINT. No alternate host or header trick is attempted.
    """
    url = CBOE_CHAIN_URL.format(symbol=urllib.parse.quote(cboe_symbol(symbol), safe="_."))
    host = urllib.parse.urlsplit(url).hostname or "cdn.cboe.com"
    try:
        body = http_get(url, max_age=max_age)
    except FetchError as e:
        if "HTTP 401" in e.reason or "HTTP 403" in e.reason:
            raise FetchError(e.host, e.url, f"{e.reason}. {CBOE_BLOCKED_HINT}") from e
        raise
    if isinstance(body, (bytes, bytearray)) and bytes(body).lstrip()[:1] not in (b"{", b"["):
        _cache_path(url).unlink(missing_ok=True)   # never keep a block page as if it were data
        raise FetchError(host, url, f"response is not JSON (block or challenge page). {CBOE_BLOCKED_HINT}")
    chain = parse_cboe_chain(body)
    if chain.empty:
        raise ValueError(f"cdn.cboe.com returned an empty option chain for {symbol}")
    return chain


def _interp_total_var(t: np.ndarray, vol: np.ndarray, t0: float) -> tuple[float, bool]:
    """Vol at maturity t0 by linear interpolation of total variance vol^2 * t between the two
    bracketing maturities. Outside the listed range the nearest vol is used flat (flag True)."""
    ok = np.isfinite(t) & np.isfinite(vol) & (t > 0)
    t, vol = t[ok], vol[ok]
    if t.size == 0:
        return np.nan, False
    order = np.argsort(t)
    t, vol = t[order], vol[order]
    if t0 <= t[0]:
        return float(vol[0]), bool(t0 < t[0])
    if t0 >= t[-1]:
        return float(vol[-1]), bool(t0 > t[-1])
    return float(np.sqrt(np.interp(t0, t, vol ** 2 * t) / t0)), False


def _interp_linear(t: np.ndarray, y: np.ndarray, t0: float) -> float:
    """Linear interpolation in maturity, flat outside the listed range, NaN tolerant."""
    ok = np.isfinite(t) & np.isfinite(y)
    if not ok.any():
        return np.nan
    order = np.argsort(t[ok])
    return float(np.interp(t0, t[ok][order], y[ok][order]))


def _iv_at_delta(delta: np.ndarray, iv: np.ndarray, target: float) -> float:
    """IV at a target delta by linear interpolation in delta. NaN when the target is not bracketed."""
    ok = np.isfinite(delta) & np.isfinite(iv)
    if ok.sum() < 2:
        return np.nan
    order = np.argsort(delta[ok])
    d, v = delta[ok][order], iv[ok][order]
    keep = np.concatenate(([True], np.diff(d) > 0))
    d, v = d[keep], v[keep]
    if d.size < 2 or target < d[0] or target > d[-1]:
        return np.nan
    return float(np.interp(target, d, v))


def _norm_cdf(x: np.ndarray) -> np.ndarray:
    from scipy.special import ndtr
    return ndtr(x)


def _expiry_stats(g: pd.DataFrame, spot: float, rate: float, div_yield: float, t: float, n_parity: int) -> dict:
    """Per-expiry forward, ATM vol, 25-delta vols and ATM straddle. `g` holds one expiry."""
    out = dict(T=t, fwd=np.nan, gap=np.nan, atm_strike=np.nan, atm_iv=np.nan, put25=np.nan, call25=np.nan,
               straddle_mid=np.nan, straddle_width=np.nan, parity_strikes=0)
    carry = spot * np.exp((rate - div_yield) * t)
    w = g.pivot_table(index="strike", columns="cp", values=["bid", "ask", "mid", "iv", "delta"], aggfunc="first")
    w = w.reindex(columns=pd.MultiIndex.from_product([["bid", "ask", "mid", "iv", "delta"], ["C", "P"]]))
    k = w.index.to_numpy(dtype=float)
    cm, pm = w[("mid", "C")].to_numpy(), w[("mid", "P")].to_numpy()
    both = np.isfinite(cm) & np.isfinite(pm)
    fwd = carry
    if both.any():
        # put-call parity forward per strike, median over the strikes nearest the forward (2 passes)
        f_k = k + np.exp(rate * t) * (cm - pm)
        for _ in range(2):
            idx = np.flatnonzero(both)
            idx = idx[np.argsort(np.abs(k[idx] - fwd), kind="stable")[:n_parity]]
            fwd = float(np.median(f_k[idx]))
        out.update(fwd=fwd, gap=(fwd / carry - 1.0) / t, parity_strikes=int(idx.size))
    civ, piv = w[("iv", "C")].to_numpy(), w[("iv", "P")].to_numpy()
    have_iv = np.isfinite(civ) | np.isfinite(piv)
    if have_iv.any():
        idx = np.flatnonzero(have_iv)
        a = idx[np.argmin(np.abs(k[idx] - fwd))]
        out.update(atm_strike=float(k[a]), atm_iv=float(np.nanmean([civ[a], piv[a]])))
        if both[a]:
            width = (w[("ask", "C")].iloc[a] + w[("ask", "P")].iloc[a]
                     - w[("bid", "C")].iloc[a] - w[("bid", "P")].iloc[a])
            mid = cm[a] + pm[a]
            out.update(straddle_mid=float(mid), straddle_width=float(width / mid) if mid > 0 else np.nan)
    # deltas: use the vendor value, fall back to an undiscounted Black forward delta N(d1)
    with np.errstate(divide="ignore", invalid="ignore"):
        def d1(iv):
            return (np.log(fwd / k) + 0.5 * iv ** 2 * t) / (iv * np.sqrt(t))
        cd = np.where(np.isfinite(w[("delta", "C")].to_numpy()), w[("delta", "C")].to_numpy(), _norm_cdf(d1(civ)))
        pd_ = np.where(np.isfinite(w[("delta", "P")].to_numpy()), w[("delta", "P")].to_numpy(),
                       _norm_cdf(d1(piv)) - 1.0)
    out["call25"] = _iv_at_delta(cd, civ, 0.25)
    out["put25"] = _iv_at_delta(pd_, piv, -0.25)
    return out


def chain_metrics(chain: pd.DataFrame, spot: float, rate: float, asof, div_yield: float = 0.0, *,
                  target_days: float = 30.0, min_dte: int = 7, n_parity: int = 5) -> dict:
    """Constant-maturity option metrics from one chain snapshot.

    Inputs: `chain` as returned by parse_cboe_chain, `spot` underlying price, `rate` annualized
    continuously compounded rate, `asof` valuation date, `div_yield` annualized continuous dividend
    yield used ONLY in the carry forward (default 0: dividends are ignored, so for a dividend payer
    implied_fwd_gap is roughly minus the dividend yield before any borrow effect).
    T = calendar days to expiry / 365. Expiries with fewer than `min_dte` days are ignored (all
    expiries are used if that leaves none).

    Returns a dict:
      iv30            ATM implied vol at `target_days`: per expiry ATM = strike nearest the implied
                      forward, IV = mean of call and put IV there; interpolated linearly in total
                      variance between the two bracketing expiries (flat vol if not bracketed).
      skew25          IV(25-delta put) - IV(25-delta call) at `target_days`; each wing interpolated
                      linearly in delta per expiry, then in total variance across expiries.
      implied_fwd_gap annualized (implied forward / carry forward - 1), linear in T to `target_days`.
                      Implied forward per expiry F = K + exp(rT) (C - P), median over the `n_parity`
                      (3 to 5 advised) strikes nearest the forward; carry forward = S exp((r - q) T).
                      Negative = options price in extra carry cost (borrow or dividends).
      straddle_mid    ATM call mid + put mid at the expiry nearest `target_days` (USD per share).
      straddle_width  (ask - bid of the straddle) / straddle_mid at that expiry (fraction).
      total_oi        open interest summed over the whole chain (contracts).
      plus diagnostics: spot, n_expiries, near_dte, far_dte, extrapolated, forwards {expiry: F}.

    Approximations: parity is exact for European options only; American single-stock options carry
    an early-exercise premium that biases F slightly. Mids of delayed quotes stand in for tradable
    prices. Vendor deltas are used as given (Black forward delta as fallback).
    """
    nan = float("nan")
    out = dict(iv30=nan, skew25=nan, implied_fwd_gap=nan, straddle_mid=nan, straddle_width=nan,
               total_oi=float(np.nansum(chain["oi"].to_numpy(dtype=float))) if len(chain) and "oi" in chain else 0.0,
               spot=float(spot), n_expiries=0, near_dte=nan, far_dte=nan, extrapolated=False, forwards={})
    if chain is None or len(chain) == 0 or not np.isfinite(spot) or spot <= 0:
        return out
    c = chain.copy()
    if "mid" not in c:
        c["mid"] = (c["bid"] + c["ask"]) / 2.0
    for name in ("iv", "delta"):
        if name not in c:
            c[name] = np.nan
    c["dte"] = (pd.to_datetime(c["expiry"]) - pd.Timestamp(asof).normalize()).dt.days
    live = c[c["dte"] >= min_dte]
    if live.empty:
        live = c[c["dte"] >= 1]
    if live.empty:
        return out
    if "oi" in live:   # one row per (expiry, cp, strike): keep the most open contract (SPX vs SPXW)
        live = live.sort_values("oi", ascending=False, na_position="last")
    live = live.drop_duplicates(["expiry", "cp", "strike"]).sort_values(["expiry", "strike"])
    stats = [(exp, _expiry_stats(g, float(spot), float(rate), float(div_yield), dte / DAYS_PER_YEAR, int(n_parity)))
             for (exp, dte), g in live.groupby(["expiry", "dte"], sort=True)]
    t = np.array([s["T"] for _, s in stats])
    t0 = target_days / DAYS_PER_YEAR

    def arr(key: str) -> np.ndarray:
        return np.array([s[key] for _, s in stats], dtype=float)

    out["iv30"], out["extrapolated"] = _interp_total_var(t, arr("atm_iv"), t0)
    put30, _ = _interp_total_var(t, arr("put25"), t0)
    call30, _ = _interp_total_var(t, arr("call25"), t0)
    out["skew25"] = put30 - call30
    out["implied_fwd_gap"] = _interp_linear(t, arr("gap"), t0)
    sm = arr("straddle_mid")
    if np.isfinite(sm).any():
        i = int(np.flatnonzero(np.isfinite(sm))[np.argmin(np.abs(t[np.isfinite(sm)] - t0))])
        out["straddle_mid"], out["straddle_width"] = float(sm[i]), float(arr("straddle_width")[i])
    dte = t * DAYS_PER_YEAR
    below, above = dte[dte <= target_days], dte[dte >= target_days]
    out.update(n_expiries=len(stats), near_dte=float(below.max()) if below.size else nan,
               far_dte=float(above.min()) if above.size else nan,
               forwards={pd.Timestamp(e): s["fwd"] for e, s in stats})
    return out


# --------------------------------------------------------------------------------------
# (3) Holdings: SSGA xlsx and the GitHub constituents CSV
# --------------------------------------------------------------------------------------
_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def _col_index(ref: str) -> int:
    """Cell reference 'AB12' -> zero-based column index 27."""
    n = 0
    for ch in ref:
        if ch.isalpha():
            n = n * 26 + (ord(ch.upper()) - 64)
        else:
            break
    return n - 1


def read_xlsx_rows(blob: bytes, sheet: str = "xl/worksheets/sheet1.xml") -> list[list[str]]:
    """Minimal xlsx reader (zipfile + xml.etree): cell text of the first sheet, row by row.

    Handles shared strings (including rich-text runs), inline strings and plain values. Numbers
    come back as their stored text. No styles, dates or formulas (cached values are returned).
    """
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        names = z.namelist()
        shared: list[str] = []
        if "xl/sharedStrings.xml" in names:
            for si in ET.fromstring(z.read("xl/sharedStrings.xml")).iter(f"{_NS}si"):
                shared.append("".join(t.text or "" for t in si.iter(f"{_NS}t")))
        if sheet not in names:
            sheets = sorted(n for n in names if n.startswith("xl/worksheets/") and n.endswith(".xml"))
            if not sheets:
                raise ValueError("xlsx has no worksheet")
            sheet = sheets[0]
        root = ET.fromstring(z.read(sheet))
    rows: list[list[str]] = []
    for row in root.iter(f"{_NS}row"):
        cells: dict[int, str] = {}
        for pos, c in enumerate(row.iter(f"{_NS}c")):
            j = _col_index(c.get("r", "")) if c.get("r") else pos
            v = c.find(f"{_NS}v")
            kind = c.get("t")
            if kind == "s" and v is not None and v.text is not None:
                i = int(v.text)
                text = shared[i] if 0 <= i < len(shared) else ""
            elif kind == "inlineStr":
                text = "".join(t.text or "" for t in c.iter(f"{_NS}t"))
            else:
                text = v.text if v is not None and v.text is not None else ""
            cells[j] = text
        rows.append([cells.get(j, "") for j in range(max(cells) + 1)] if cells else [])
    return rows


def parse_ssga_holdings(blob: bytes) -> pd.DataFrame:
    """SSGA daily holdings xlsx -> DataFrame(ticker, name, weight[, sector]).

    Header rows are skipped until the row containing a 'Ticker' cell. `weight` is converted from
    the file's percent to a fraction (7.01 -> 0.0701) and NOT renormalized (cash rows and rows
    without a usable ticker or weight are dropped, so the sum can be slightly below 1).
    """
    rows = read_xlsx_rows(blob)
    head = next((i for i, r in enumerate(rows) if any(str(c).strip().lower() == "ticker" for c in r)), None)
    if head is None:
        raise ValueError("holdings sheet has no header row containing 'Ticker'")
    cols = {str(c).strip().lower(): j for j, c in enumerate(rows[head])}
    jt, jn, jw, js = cols["ticker"], cols.get("name"), cols.get("weight"), cols.get("sector")
    if jw is None:
        raise ValueError("holdings sheet has no 'Weight' column")

    def cell(r: list[str], j: Optional[int]) -> str:
        return str(r[j]).strip() if j is not None and j < len(r) else ""

    recs = []
    for r in rows[head + 1:]:
        tick, w = cell(r, jt).upper(), _num(cell(r, jw))
        if not tick or tick in ("-", "--") or not np.isfinite(w) or tick.startswith("CASH") or " " in tick:
            continue
        sec = cell(r, js)
        recs.append((tick, cell(r, jn), w / 100.0, "" if sec in ("-", "--") else sec))
    df = pd.DataFrame(recs, columns=["ticker", "name", "weight", "sector"])
    df = df.groupby("ticker", as_index=False, sort=False).agg(name=("name", "first"), weight=("weight", "sum"),
                                                              sector=("sector", "first"))
    if not df["sector"].astype(bool).any():
        df = df.drop(columns="sector")
    return df.sort_values("weight", ascending=False, kind="stable").reset_index(drop=True)


def fetch_spy_holdings(*, max_age: Optional[float] = 12 * 3600.0) -> pd.DataFrame:
    """Today's SPY holdings from www.ssga.com: DataFrame(ticker, name, weight) with weight a fraction."""
    return parse_ssga_holdings(http_get(SSGA_SPY_URL, timeout=30.0, max_age=max_age))


def parse_constituents_csv(text: str | bytes) -> pd.DataFrame:
    """datasets/s-and-p-500-companies CSV -> DataFrame(ticker, name, sector, weight=NaN)."""
    if isinstance(text, bytes):
        text = text.decode("utf-8-sig", errors="replace")
    recs = [((r.get("Symbol") or "").strip().upper(), (r.get("Security") or r.get("Name") or "").strip(),
             (r.get("GICS Sector") or r.get("Sector") or "").strip())
            for r in csv.DictReader(io.StringIO(text))]
    df = pd.DataFrame([r for r in recs if r[0]], columns=["ticker", "name", "sector"])
    df["weight"] = np.nan
    return df.drop_duplicates("ticker").reset_index(drop=True)


def fetch_constituents_github(*, max_age: Optional[float] = 24 * 3600.0) -> pd.DataFrame:
    """Fallback constituent list (tickers and GICS sectors, weights NaN) from raw.githubusercontent.com."""
    return parse_constituents_csv(http_get(GITHUB_CONSTITUENTS_URL, max_age=max_age))


# --------------------------------------------------------------------------------------
# Futures calendar and rate conversion
# --------------------------------------------------------------------------------------
def third_friday(year: int, month: int) -> pd.Timestamp:
    """Third Friday of the month (expiry day of quarterly equity index futures)."""
    first = pd.Timestamp(year=year, month=month, day=1)
    return first + pd.Timedelta(days=(4 - first.dayofweek) % 7 + 14)


def quarterly_expiries(start, end) -> pd.DatetimeIndex:
    """Third Fridays of Mar/Jun/Sep/Dec from the quarter of `start` through the year after `end`."""
    y0, y1 = pd.Timestamp(start).year, pd.Timestamp(end).year + 1
    return pd.DatetimeIndex([third_friday(y, m) for y in range(y0, y1 + 1) for m in (3, 6, 9, 12)])


def front_future_dte(dates: pd.DatetimeIndex, roll_days: int = 8) -> pd.Series:
    """Calendar days to expiry of the front quarterly index future on each date.

    The front contract is the nearest quarterly expiry at least `roll_days` calendar days away:
    the position rolls to the next contract `roll_days` days before expiry, so the result is always
    >= roll_days. Exchange holidays moving an expiry are ignored (approximation).
    """
    dates = pd.DatetimeIndex(dates)
    if len(dates) == 0:
        return pd.Series(dtype=float, index=dates)
    exp = quarterly_expiries(dates.min(), dates.max())
    i = np.searchsorted(exp.values, (dates + pd.Timedelta(days=roll_days)).values, side="left")
    return pd.Series((exp[i] - dates).days.astype(float), index=dates, name="fut_dte")


def discount_yield_to_continuous(discount_pct: pd.Series | float, days: int = 91):
    """13-week T-bill bank-discount yield in percent (the ^IRX quote) -> continuous ACT/365 rate.

    Price per 1 of face = 1 - d * days / 360, so r = -ln(price) * 365 / days.
    """
    d = np.asarray(discount_pct, dtype=float) / 100.0
    r = -np.log(1.0 - d * days / 360.0) * DAYS_PER_YEAR / days
    return pd.Series(r, index=discount_pct.index, name="rate") if isinstance(discount_pct, pd.Series) else float(r)


def last_complete_session(now: Optional[pd.Timestamp] = None) -> pd.Timestamp:
    """Latest date whose daily bar is final: today in New York after 17:15 local, else yesterday.

    Used to drop the in-progress bar Yahoo appends during the session. Weekends and holidays need no
    special case because no bar exists for them.
    """
    if now is None:
        try:
            now = pd.Timestamp.now(tz="America/New_York")
        except Exception:  # no tz database: fixed UTC-5 offset (off by one hour in summer)
            now = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=5)).tz_localize(None)
    now = pd.Timestamp(now)
    now = now.tz_localize(None) if now.tzinfo is not None else now
    day = now.normalize()
    return day if (now.hour, now.minute) >= (17, 15) else day - pd.Timedelta(days=1)


# --------------------------------------------------------------------------------------
# MarketData assembly
# --------------------------------------------------------------------------------------
def assemble_market_data(prices: Mapping[str, pd.DataFrame], tickers: Iterable[str],
                         weights: Optional[pd.Series] = None, index: str = "SPX", *,
                         div_yield: float = 0.013, nav_window: int = 60, roll_days: int = 8,
                         history: Optional[Mapping[str, pd.DataFrame]] = None,
                         sector: Optional[pd.Series] = None,
                         asof: Optional[pd.Timestamp] = None) -> MarketData:
    """Pure assembly of a MarketData panel from already-fetched frames (no network).

    `prices` maps symbols (tickers as given or Yahoo style) to parse_yahoo_chart frames and must hold the index, future, ETF and
    ^IRX series of INDEX_SOURCES[index]; the vol index is optional. `weights` maps ticker -> weight
    (any scale); `history` is the dict from snapshots.load_history. Rows after `asof` are dropped.

    Construction and its approximations (each flagged in meta):
      close           adjclose panel (total-return adjusted), forward filled at most 5 sessions.
      dollar_volume   split-adjusted close * volume, USD per day.
      index_weights   `weights` renormalized over the tickers present and held CONSTANT back in time
                      (meta['weights_static']); equal weights if none usable (meta['weights_equal']).
                      Today's weights applied to the past embed survivorship and drift lookahead.
      etf_nav         index_level[t] * median(etf/index over the `nav_window` sessions ending t-1):
                      a proxy, not the published NAV (meta['nav_proxy']). It cannot see a premium
                      that persists longer than the window.
      fut_price       Yahoo continuous front contract. Yahoo rolls on its own schedule, so inside
                      the last `roll_days` days before an expiry fut_dte refers to the next contract
                      while the price may still be the expiring one (meta['fut_roll_mismatch_days']).
      rate            ^IRX bank-discount yield converted to a continuous ACT/365 rate.
      index_div_yield constant `div_yield` (meta['div_yield_constant']).
      index_iv30      vol index / 100: a 30-day variance-swap style vol, not ATM IV.
    Leading rows without a NAV proxy are trimmed. Stocks listed later keep NaN before their first bar.
    """
    src = INDEX_SOURCES[index.upper()]
    need = [src["index"], src["future"], src["etf"], RATE_SYMBOL]
    missing_core = [s for s in need if s not in prices or prices[s].empty]
    if missing_core:
        raise ValueError(f"missing core series for {index}: {missing_core}")
    idx = prices[src["index"]]["close"].dropna()
    if asof is not None:
        idx = idx.loc[:pd.Timestamp(asof)]
    dates = pd.DatetimeIndex(idx.index)

    def on_dates(s: pd.Series, limit: Optional[int] = 5) -> pd.Series:
        s = s[~s.index.duplicated(keep="last")].sort_index()
        return s.reindex(s.index.union(dates)).ffill(limit=limit).reindex(dates)

    etf = on_dates(prices[src["etf"]]["close"])
    fut = on_dates(prices[src["future"]]["close"])
    rate = discount_yield_to_continuous(on_dates(prices[RATE_SYMBOL]["close"], limit=None))
    ratio = (etf / idx).shift(1).rolling(nav_window, min_periods=min(20, nav_window)).median()
    nav = idx * ratio

    tickers = list(dict.fromkeys(str(t).strip().upper() for t in tickers))

    def px(t: str) -> Optional[pd.DataFrame]:
        """Frame for a ticker, keyed either as given (BRK.B) or as the Yahoo symbol (BRK-B)."""
        f = prices.get(t, prices.get(yahoo_symbol(t)))
        return None if f is None or f.empty else f[~f.index.duplicated(keep="last")]

    have = [t for t in tickers if px(t) is not None]
    if not have:
        raise ValueError("no price history for any requested ticker")
    close = pd.DataFrame({t: on_dates(px(t)["adjclose"]) for t in have})
    raw = pd.DataFrame({t: on_dates(px(t)["close"]) for t in have})
    vol = pd.DataFrame({t: px(t)["volume"] for t in have}).reindex(dates).fillna(0.0)
    dollar_volume = raw * vol

    meta: dict = dict(source="yahoo+cboe+ssga", index=index.upper(), weights_static=True, nav_proxy=True,
                      nav_window=nav_window, div_yield_constant=True, async_closes=True,
                      fut_roll_days=roll_days, fut_roll_mismatch_days=roll_days,
                      missing_tickers=[t for t in tickers if t not in have])
    w = pd.Series(np.nan, index=have) if weights is None else pd.Series(weights, dtype=float)
    w.index = [str(i).strip().upper() for i in w.index]
    w = w[~w.index.duplicated()].reindex(have)
    if not (w.fillna(0.0) > 0).any():
        w = pd.Series(1.0, index=have)
        meta["weights_equal"] = True
    else:
        w = w.fillna(0.0).clip(lower=0.0)
        meta["weights_equal"] = False
        meta["weights_coverage"] = float(w.sum())   # share of the source weights covered by the tickers
    w = w / w.sum()

    keep = nav.notna() & etf.notna() & fut.notna() & rate.notna()
    start = keep.idxmax() if keep.any() else dates[0]
    dates = dates[dates >= start]

    def cut(x):
        return x.loc[dates]

    index_weights = pd.DataFrame(np.tile(w.to_numpy(), (len(dates), 1)), index=dates, columns=have)
    vsym = src.get("vol")
    index_iv30 = cut(on_dates(prices[vsym]["close"]) / 100.0) if vsym in prices and not prices[vsym].empty else None

    opt: dict[str, Optional[pd.DataFrame]] = dict(iv30=None, skew25=None, implied_fwd_gap=None)
    index_skew = None
    if history:
        for name in opt:
            h = history.get(name)
            if h is not None and len(h) and len(h.index.intersection(dates)):
                h = h.copy()
                h.index = pd.DatetimeIndex(h.index)
                h.columns = [str(c).upper() for c in h.columns]
                opt[name] = h.reindex(index=dates, columns=have)
                if name == "skew25" and index.upper() in h.columns:
                    index_skew = h[index.upper()].reindex(dates)
        meta["snapshot_days"] = int(len(pd.DatetimeIndex(history.get("iv30", pd.DataFrame()).index).intersection(dates))
                                    ) if history.get("iv30") is not None else 0
    sec = None
    if sector is not None:
        sec = pd.Series(sector).copy()
        sec.index = [str(i).strip().upper() for i in sec.index]
        sec = sec[~sec.index.duplicated()].reindex(have)

    md = MarketData(
        dates=dates, close=cut(close), dollar_volume=cut(dollar_volume), index_level=cut(idx).rename("index_level"),
        index_weights=index_weights, etf_price=cut(etf).rename("etf_price"), etf_nav=cut(nav).rename("etf_nav"),
        fut_price=cut(fut).rename("fut_price"), fut_dte=front_future_dte(dates, roll_days),
        rate=cut(rate).rename("rate"),
        index_div_yield=pd.Series(float(div_yield), index=dates, name="index_div_yield"),
        iv30=opt["iv30"], index_iv30=index_iv30, skew25=opt["skew25"], index_skew25=index_skew,
        implied_fwd_gap=opt["implied_fwd_gap"], sector=sec, meta=meta)
    md.validate()
    return md


def build_market_data(tickers: Iterable[str], index: str = "SPX", range: str = "5y", *,
                      div_yield: float = 0.013, weights: Optional[pd.Series] = None,
                      snapshot_dir: Optional[str | os.PathLike] = None,
                      asof: Optional[pd.Timestamp] = None) -> MarketData:
    """Download everything and assemble a MarketData panel for `tickers` (network required).

    Prices: Yahoo daily bars for the tickers plus the index, future, ETF, vol index and ^IRX of
    INDEX_SOURCES[index]. Weights: `weights` if given; else for SPX today's SPY holdings from SSGA,
    falling back to the GitHub constituent list (weights NaN, so equal weights). For other indices
    without `weights`, equal weights. Option history (iv30, skew25, implied_fwd_gap) comes from the
    snapshot store when it has dates overlapping the panel, otherwise those fields are None.
    The in-progress session bar is dropped (`asof` defaults to last_complete_session()).
    See assemble_market_data for every approximation and the meta flags.
    """
    from . import snapshots

    tickers = list(dict.fromkeys(str(t).strip().upper() for t in tickers))
    src = INDEX_SOURCES[index.upper()]
    sector, wsource = None, "argument"
    if weights is None:
        wsource = "equal"
        if index.upper() == "SPX":
            try:
                h = fetch_spy_holdings()
                weights, wsource = h.set_index("ticker")["weight"], "ssga"
                sector = h.set_index("ticker")["sector"] if "sector" in h else None
            except (FetchError, ValueError, KeyError, zipfile.BadZipFile, ET.ParseError) as e:
                warnings.warn(f"SPY holdings unavailable ({e}); falling back to equal weights", stacklevel=2)
        if sector is None:
            try:
                sector = fetch_constituents_github().set_index("ticker")["sector"]
            except (FetchError, ValueError) as e:
                warnings.warn(f"constituent sectors unavailable ({e})", stacklevel=2)
    prices = fetch_prices(tickers + [src["index"], src["future"], src["etf"], src["vol"], RATE_SYMBOL], range)
    history = snapshots.load_history(snapshot_dir)
    md = assemble_market_data(prices, tickers, weights, index, div_yield=div_yield, history=history, sector=sector,
                              asof=last_complete_session() if asof is None else asof)
    md.meta["weights_source"] = wsource
    md.meta["range"] = range
    return md
