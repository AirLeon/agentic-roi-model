"""Append-only daily store of option metrics, so option history accrues from free delayed data.

One CSV per day (YYYY-MM-DD.csv) under a directory (argument, else env ARBLAB_SNAPSHOTS, else
data/snapshots relative to the working directory). One row per ticker. Rows already stored for a
(date, ticker) are never rewritten: a second save for the same day only adds new tickers.

Timing: a snapshot dated t must be collected during or after the session of t and is treated as
known at the close of t. Cboe quotes are delayed about 15 minutes; collect near or after the close.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, Iterable, Optional

import numpy as np
import pandas as pd

from . import adapters

SNAPSHOT_FIELDS = ("iv30", "skew25", "implied_fwd_gap", "straddle_width")
SNAPSHOT_COLUMNS = ["ticker", "iv30", "skew25", "implied_fwd_gap", "straddle_width", "straddle_mid", "total_oi",
                    "spot", "rate", "n_expiries", "error"]
DEFAULT_RATE = 0.04   # used only when no rate is given and ^IRX cannot be fetched


def snapshot_dir(directory: Optional[str | os.PathLike] = None) -> Path:
    """Resolve the store directory (not created here)."""
    return Path(directory or os.environ.get("ARBLAB_SNAPSHOTS") or Path("data") / "snapshots")


def _path(date, directory: Optional[str | os.PathLike]) -> Path:
    return snapshot_dir(directory) / f"{pd.Timestamp(date).strftime('%Y-%m-%d')}.csv"


def _tidy(df: pd.DataFrame) -> pd.DataFrame:
    """Frame indexed by ticker or with a ticker column -> SNAPSHOT_COLUMNS first, upper-case tickers."""
    out = df.copy()
    if "ticker" not in out.columns:
        out = out.rename_axis("ticker").reset_index()
    out["ticker"] = out["ticker"].astype(str).str.strip().str.upper()
    for c in SNAPSHOT_COLUMNS:
        if c not in out.columns:
            out[c] = "" if c == "error" else np.nan
    extra = [c for c in out.columns if c not in SNAPSHOT_COLUMNS]
    return out[SNAPSHOT_COLUMNS + extra].drop_duplicates("ticker")


def save_snapshot(date, df: pd.DataFrame, directory: Optional[str | os.PathLike] = None) -> Path:
    """Append one day's metrics (rows = tickers) to the store and return the file path.

    `df` is indexed by ticker (or has a 'ticker' column) with any of SNAPSHOT_COLUMNS. Append-only:
    tickers already in that day's file keep their stored row; only new tickers are added.
    """
    path = _path(date, directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = _tidy(df)
    if path.exists():
        old = pd.read_csv(path, dtype={"ticker": str, "error": str}, keep_default_na=True)
        new = new[~new["ticker"].isin(old["ticker"].astype(str).str.upper())]
        new = pd.concat([old, new.reindex(columns=old.columns)], ignore_index=True) if len(new) else old
    tmp = path.with_suffix(".tmp")
    new.to_csv(tmp, index=False)
    tmp.replace(path)
    return path


def load_history(directory: Optional[str | os.PathLike] = None) -> dict[str, pd.DataFrame]:
    """All stored days as {field: date x ticker DataFrame} for each of SNAPSHOT_FIELDS.

    Always returns the four keys; frames are empty when the store has no data. Days are sorted,
    missing (date, ticker) cells are NaN, nothing is forward filled.
    """
    d = snapshot_dir(directory)
    parts = []
    for f in sorted(d.glob("????-??-??.csv")) if d.is_dir() else []:
        try:
            day = pd.Timestamp(f.stem)
            x = pd.read_csv(f, dtype={"ticker": str, "error": str})
        except (ValueError, pd.errors.ParserError, pd.errors.EmptyDataError):
            continue
        if "ticker" not in x.columns or x.empty:
            continue
        x["ticker"] = x["ticker"].str.upper()
        x["date"] = day
        parts.append(x.drop_duplicates("ticker"))
    out: dict[str, pd.DataFrame] = {}
    allx = pd.concat(parts, ignore_index=True) if parts else None
    for name in SNAPSHOT_FIELDS:
        if allx is None or name not in allx.columns:
            out[name] = pd.DataFrame(index=pd.DatetimeIndex([], name="date"), dtype=float)
            continue
        frame = allx.pivot(index="date", columns="ticker", values=name).astype(float).sort_index()
        frame.columns.name = None
        out[name] = frame
    return out


def latest_rate() -> tuple[float, str]:
    """(continuous annualized rate, source). Latest ^IRX from Yahoo, else DEFAULT_RATE."""
    try:
        px = adapters.fetch_prices([adapters.RATE_SYMBOL], "5d", errors="raise")[adapters.RATE_SYMBOL]
        return float(adapters.discount_yield_to_continuous(float(px["close"].dropna().iloc[-1]))), "^IRX"
    except Exception:  # any failure falls back to the stated default
        return DEFAULT_RATE, "default"


def collect(tickers: Iterable[str], *, rate: Optional[float] = None, asof=None, save: bool = True,
            directory: Optional[str | os.PathLike] = None,
            fetch: Callable[[str], pd.DataFrame] = adapters.fetch_chain) -> pd.DataFrame:
    """Fetch each ticker's delayed chain, compute chain_metrics, optionally append to the store.

    Returns a DataFrame indexed by ticker with SNAPSHOT_COLUMNS (minus ticker). A ticker that fails
    keeps NaN metrics and its message in `error`; the loop continues. Failed tickers are not saved,
    so a later retry the same day can still fill them. Index symbols are stored without the Cboe
    underscore (SPX). `rate`: continuous annualized; None fetches ^IRX (fallback DEFAULT_RATE).
    `asof`: valuation date; None uses each chain's own timestamp (today in UTC if absent).
    attrs: 'date' (snapshot date), 'rate', 'rate_source', 'path' (file written or None).
    """
    rate_source = "argument"
    if rate is None:
        rate, rate_source = latest_rate()
    rows, stamps = [], []
    for t in dict.fromkeys(str(x).strip().upper().lstrip("_^") for x in tickers):
        row = {c: np.nan for c in SNAPSHOT_COLUMNS[1:-1]}
        row.update(ticker=t, rate=float(rate), error="")
        try:
            chain = fetch(t)
            when = pd.Timestamp(asof) if asof is not None else (chain.attrs.get("asof") or pd.Timestamp.now("UTC")
                                                                .tz_localize(None))
            spot = float(chain.attrs.get("spot", np.nan))
            if not np.isfinite(spot) or spot <= 0:
                raise ValueError("chain has no usable underlying price")
            m = adapters.chain_metrics(chain, spot, float(rate), when)
            row.update({k: m[k] for k in row if k in m})
            stamps.append(pd.Timestamp(when).normalize())
        except Exception as e:  # per-ticker isolation: record and continue
            row["error"] = f"{type(e).__name__}: {e}"
        rows.append(row)
    out = pd.DataFrame(rows, columns=SNAPSHOT_COLUMNS).set_index("ticker")
    date = pd.Timestamp(asof).normalize() if asof is not None else (max(stamps) if stamps else None)
    good = out[out["error"] == ""]
    path = save_snapshot(date, good, directory) if save and date is not None and len(good) else None
    out.attrs.update(date=date, rate=float(rate), rate_source=rate_source, path=path)
    return out
