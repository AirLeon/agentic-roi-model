"""Research pipeline: every available pattern through truncation check, walk-forward, costs and metrics.

Timing: all series follow the lab convention (row t known at close t, a position decided at close t earns
t -> t+1). Nothing here fits on the full sample: parameters and the key universe of every test window are
chosen from the preceding train window only.

Two pattern-level out-of-sample (OOS) series are produced:
  raw  : equal weight over every key the chosen config holds (WalkForwardResult.oos_net).
  book : the same, restricted per fold to keys that pass the UNIVERSE GATE. This is the series the lab
         would trade and the one the adapt loop consumes.
Universe gate (causal): on the train window of a fold, each key's mean net return per active day is shrunk
toward the pattern mean (empirical Bayes, see universe_gate); a key is traded in the following test window
only if its posterior mean is at least GATE_Z posterior standard deviations above zero. Keys with fewer
than MIN_GATE_OBS active train days carry no evidence of their own and inherit the pattern-level prior.

Book construction obeys the timing rule: the weight of a key's return on day t depends only on positions
carried into day t (backtest.book_weights). What the stitched books trade at a fold boundary (a config
switch, or a key entering or leaving the gate while it holds a position) is costed on the first test row.

Trial counting: pattern-level Deflated Sharpe uses the ledger's cumulative number of trials; per-key
Deflated Sharpe uses the cumulative number of (config, key) candidate trials, because the scan surfaces
the best of all evaluated pairs.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from . import metrics
from .backtest import (DEFAULT_CAPITAL_USD, TrialLedger, TruncationReport, WalkForwardResult, book_weights,
                       evaluate_all, truncation_check)
from .costs import CostModel
from .patterns import registry
from .patterns.base import Pattern
from .types import MarketData

GATE_Z = 1.0              # posterior z-score a key needs on the train window to be traded in the test window
MIN_GATE_OBS = 5          # active train days a key needs before its own mean enters the universe gate
MIN_CANDIDATE_OBS = 5     # active OOS days a (key, pattern) pair needs to be listed by the scan
MIN_TEST_OBS = 30         # active OOS days a pair needs before it gets a p-value (below: never promoted)
STATIC_WEIGHTS_NOTE = ("index weights are a static snapshot (today's weights on every historical row), so "
                       "patterns that read them know future index membership and weight drift")

__all__ = ["ResearchResult", "AdaptResult", "run_research", "run_adapt", "universe_gate", "combine_results",
           "GATE_Z", "MIN_GATE_OBS", "MIN_CANDIDATE_OBS", "MIN_TEST_OBS"]


@dataclass(repr=False)
class ResearchResult:
    """Everything the scan, the adapt loop and the report need. Returns are fractions of allocated capital
    per day; *_bps columns are basis points per day; Sharpe numbers are annualized (252).

    patterns   : one row per evaluated pattern (index = pattern name). Columns: family, legs, truncation_ok,
                 data_lookahead (the pattern reads data that is not point-in-time on this panel, see
                 STATIC_WEIGHTS_NOTE), n_configs, n_folds, n_oos, n_keys (keys active OOS before the gate),
                 n_keys_traded (after the gate), is_sharpe, oos_gross_sharpe, oos_sharpe_raw, psr_raw,
                 dsr_raw, oos_sharpe, psr, dsr, sharpe_gap, net_bps_day, cost_bps_day, switch_cost_bps
                 (total fold-boundary cost of the gated book), max_drawdown, pbo, pbo_pre,
                 alpha_half_life_days, capacity_usd, realloc_cost (cost, as a fraction of the capital
                 moved, of shifting capital into or out of the book), live_params, panel.
                 Unsuffixed oos_sharpe / psr / dsr / net_bps_day refer to the gated book series.
    candidates : one row per (pattern, key) with at least one active OOS day. Columns: pattern, key,
                 n_obs (active OOS days), n_oos, mean_net_bps, se_bps (per active day), net_bps_cal
                 (per calendar OOS day), net_sharpe, psr, dsr (deflated by n_candidate_trials), sr_pp,
                 skew, kurt (per-period Sharpe and moments over active days, enough to re-deflate),
                 capacity_usd, signal_z, direction, truncation_ok, data_lookahead, gate_frac (share of
                 OOS days on which the key passed the universe gate), panel.
    folds      : walk-forward folds of every pattern plus n_selected (keys passing the gate).
    oos_net    : date x pattern, gated book net returns (input to the adapt loop).
    oos_net_raw: date x pattern, ungated net returns.
    n_trials   : cumulative parameter-set trials in the ledger (pattern-level deflation).
    n_candidate_trials : cumulative (config, key) candidate trials in the ledger (per-key deflation).
    var_sr_trials      : the ledger's cross-trial Sharpe variance, a diagnostic only (not in any hurdle).
    """

    patterns: pd.DataFrame
    candidates: pd.DataFrame
    folds: pd.DataFrame
    oos_net: pd.DataFrame
    oos_net_raw: pd.DataFrame
    truncation: dict[str, TruncationReport]
    walk: dict[str, WalkForwardResult]
    skipped: dict[str, str]
    n_trials: int
    var_sr_trials: float
    meta: dict = field(default_factory=dict)
    n_candidate_trials: int = 0

    @property
    def pattern_names(self) -> list[str]:
        return list(self.patterns.index)

    def __repr__(self) -> str:  # the default dataclass repr would print every frame of every config
        return (f"ResearchResult(patterns={len(self.patterns)}, candidates={len(self.candidates)}, "
                f"oos_days={len(self.oos_net)}, n_trials={self.n_trials}, "
                f"n_candidate_trials={self.n_candidate_trials}, source={self.meta.get('source')!r})")


# --------------------------------------------------------------------------------------------------------------
# universe gate
# --------------------------------------------------------------------------------------------------------------
def _key_moments(net: pd.DataFrame, active: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
    """(active days, mean net per active day, standard error of that mean) per key."""
    x = net.where(active)
    n = active.sum()
    mean = x.mean()
    se = x.std(ddof=1) / np.sqrt(n.where(n > 1))
    return n, mean, se


def universe_gate(net: pd.DataFrame, active: pd.DataFrame, min_obs: int = MIN_GATE_OBS,
                  gate_z: float = GATE_Z) -> pd.Series:
    """Bool per key: True if the key's net edge on the given window is positive with posterior z-score
    >= gate_z under the empirical-Bayes normal-normal model (same estimator as metrics.shrink_means).

    m_i = mean net return per active day, se_i its standard error. tau^2 = metrics.between_variance(m,
    se^2) (precision weighted, so one noisy key cannot zero it),
    mu = precision-weighted mean with weights w_i = 1 / (tau^2 + se_i^2), B_i = tau^2 / (tau^2 + se_i^2).
      posterior mean_i = mu + B_i (m_i - mu)
      posterior var_i  = B_i se_i^2 + (1 - B_i)^2 / sum(w)      (second term: uncertainty of mu)
    Keys with fewer than `min_obs` active days or zero variance have no evidence of their own: they get
    mean mu and variance tau^2 + 1 / sum(w) (a fresh draw from the prior). So a pattern with a clearly
    positive pooled edge keeps its sparse keys, and a pattern whose keys are all noise trades nothing.
    APPROXIMATION: the normal prior is a poor fit when a few keys carry an edge and the rest do not; the
    gate then shrinks the good keys hard and errs on the side of not trading.
    Call it with train-window rows only; it does not look at anything else."""
    n, mean, se = _key_moments(net, active)
    ok = (n >= min_obs) & np.isfinite(se) & (se > 0)
    out = pd.Series(False, index=net.columns)
    if not bool(ok.any()):
        return out
    m, v = mean[ok].to_numpy(dtype=float), se[ok].to_numpy(dtype=float) ** 2
    tau2 = metrics.between_variance(m, v)
    w = 1.0 / (tau2 + v)
    mu, var_mu = float((w * m).sum() / w.sum()), float(1.0 / w.sum())
    b = tau2 / (tau2 + v)
    post_mean = mu + b * (m - mu)
    post_var = b * v + (1.0 - b) ** 2 * var_mu
    z = pd.Series(mu / np.sqrt(tau2 + var_mu), index=net.columns)
    z[ok[ok].index] = post_mean / np.sqrt(np.maximum(post_var, 1e-300))
    return z >= gate_z


def _gated_book(wf: WalkForwardResult) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame, list[int], list[float]]:
    """Gated OOS book of one pattern: (net series on test rows, bool frame of keys passing the gate on test
    rows, bool frame of keys passing the gate AND active, keys passing the gate per fold, fold-boundary
    cost per fold).

    Weights follow backtest.book_weights on the gated keys, so the return of day t is scaled only by
    positions carried into day t. At a fold boundary the gated book trades: with the same config, keys
    that leave the gate while holding a position are liquidated and keys that enter it with the config
    already in a position are established; with a new config the old gated book is liquidated and the
    new one established. That cost (WalkForwardResult.meta['liquidation_cost']) is charged on the first
    test row of the fold."""
    idx = wf.returns_matrix.index
    liq = wf.meta.get("liquidation_cost") or {}
    parts, sels, acts, counts, switches = [], [], [], [], []
    prev: Optional[tuple[int, np.ndarray]] = None
    for row in wf.folds.itertuples(index=False):
        k = int(row.chosen)
        r = wf.results[k]
        a, b = idx.get_loc(row.train_start), idx.get_loc(row.train_end) + 1
        c, d = idx.get_loc(row.test_start), idx.get_loc(row.test_end) + 1
        sel = universe_gate(r.net.iloc[a:b], r.active.iloc[a:b])
        selv = sel.to_numpy(dtype=bool)
        mask = lambda f: f.iloc[c:d] & selv[None, :]      # noqa: E731
        act = mask(r.active)
        w = book_weights(mask(r.held), mask(r.pos_on), act)
        part = (r.net.iloc[c:d] * w).sum(axis=1)
        switch = 0.0
        if prev is not None and c > 0:
            kp, selp = prev
            on_new = r.pos_on.iloc[c - 1].to_numpy(dtype=bool) & selv
            on_old = wf.results[kp].pos_on.iloc[c - 1].to_numpy(dtype=bool) & selp
            if kp == k:
                trades = [(k, on_old & ~on_new, on_old), (k, on_new & ~on_old, on_new)]
            else:
                trades = [(kp, on_old, on_old), (k, on_new, on_new)]
            for kk, m, book in trades:
                if liq.get(kk) is not None and m.any():
                    switch += float(liq[kk].loc[idx[c - 1]].to_numpy()[m].sum()) / max(int(book.sum()), 1)
            part.iloc[0] -= switch
        prev = (k, selv)
        parts.append(part)
        sels.append(pd.DataFrame(np.broadcast_to(selv, act.shape), index=act.index, columns=act.columns))
        acts.append(act)
        counts.append(int(sel.sum()))
        switches.append(switch)
    if not parts:
        return wf.oos_net.iloc[:0].rename("book"), wf.oos_active.iloc[:0], wf.oos_active.iloc[:0], counts, switches
    return pd.concat(parts).rename("book"), pd.concat(sels), pd.concat(acts), counts, switches


# --------------------------------------------------------------------------------------------------------------
# research run
# --------------------------------------------------------------------------------------------------------------
def _deflated(x: pd.Series, n_trials: int, var_all: Optional[float] = None) -> float:
    """Deflated Sharpe of x against `n_trials` zero-edge trials, each with the null sampling variance
    1 / (n - 1) of a Sharpe estimate on this sample length (same convention as backtest.walk_forward).
    `var_all` is accepted for backward compatibility and ignored: the ledger's cross-trial variance is a
    diagnostic, not a null dispersion."""
    n = int(pd.Series(x).notna().sum())
    if n < 3:
        return float("nan")
    return metrics.dsr(x, n_trials, 1.0 / (n - 1))


def _realloc_cost(live, cm_has_parts: bool = True) -> float:
    """Cost of moving one unit of capital into (or out of) a pattern book, as a fraction of that capital:
    trading cost per unit of turnover of the live config times its mean exposure per unit capital while a
    position is on (2.0, two legs, when the pattern reports no exposures). A coarse estimate, used only
    to charge the adapt loop for its weight changes."""
    out, br = live.output, live.breakdown
    idx, cols = live.gross.index, live.gross.columns
    turn = pd.DataFrame(0.0, index=idx, columns=cols)
    for leg in out.turnover.values():
        turn = turn + leg.reindex(index=idx, columns=cols).abs().fillna(0.0)
    tot_turn = float(turn.to_numpy().sum())
    if not tot_turn > 0:
        return 0.0
    if isinstance(getattr(br, "spread", None), pd.DataFrame) and isinstance(getattr(br, "impact", None), pd.DataFrame):
        trade_cost = float((br.spread + br.impact).reindex(index=idx, columns=cols).fillna(0.0).to_numpy().sum())
    else:
        trade_cost = float(live.cost.to_numpy().sum())
    expo = out.meta.get("exposure") if isinstance(out.meta, dict) else None
    level = 2.0
    if isinstance(expo, dict) and expo:
        tot = sum(f.reindex(index=idx, columns=cols).abs().fillna(0.0) for f in expo.values())
        on = tot.to_numpy() > 0
        level = float(tot.to_numpy()[on].mean()) if on.any() else 0.0
    return trade_cost / tot_turn * level


def _pbo(matrix: pd.DataFrame) -> float:
    if matrix.shape[1] < 2 or len(matrix) < 40:
        return float("nan")
    try:
        return float(metrics.pbo_cscv(matrix)["pbo"])
    except Exception:  # degenerate matrices (all flat) have no defined PBO
        return float("nan")


def run_research(md: MarketData, cost_model: Optional[CostModel] = None, capital_usd: float = DEFAULT_CAPITAL_USD,
                 ledger_path: Optional[str | os.PathLike] = None, *, train_days: int = 504, test_days: int = 63,
                 step: int = 63, patterns: Optional[Mapping[str, type[Pattern]] | Iterable[str]] = None,
                 n_cuts: int = 3, seed: int = 0) -> ResearchResult:
    """Run the whole lab on one panel.

    For every registered pattern whose optional data is present: truncation check (default parameters,
    `n_cuts` seeded cuts), walk-forward over the parameter grid with costs, universe gate, per-key OOS
    statistics, PSR, Deflated Sharpe against the CUMULATIVE trial count in the ledger (parameter-set
    trials for a pattern book, (config, key) candidate trials for a key), PBO across the grid and
    capacity. `ledger_path` names a JSON trial ledger that persists across runs (a TrialLedger instance
    is also accepted, to share one ledger between panels); None counts only the trials of this call.
    `capital_usd` is the capital per key used by the impact model and by nothing else.

    Data lookahead: when md.meta['weights_static'] is true (real-data panels built from today's index
    weights), every pattern with `uses_index_weights` is flagged data_lookahead. The truncation check
    cannot see this (a constant frame is truncation invariant), so the flag is set from the panel's own
    declaration. The scan refuses flagged candidates exactly like truncation failures.

    pbo is CSCV over the whole panel; pbo_pre uses only the first `train_days` rows (pre-OOS evidence, safe
    to hand to the adapt replay). capacity_usd per pattern is the median over its traded keys.
    Patterns with missing data are listed in `skipped`. A pattern that fails the truncation check is still
    evaluated but flagged (truncation_ok False); the scan refuses its candidates.
    """
    cm = CostModel() if cost_model is None else cost_model
    reg = registry()
    if patterns is None:
        classes = dict(reg)
    elif isinstance(patterns, Mapping):
        classes = dict(patterns)
    else:
        classes = {p: reg[p] for p in patterns}
    skipped = {n: "missing data: " + ", ".join(f for f in c.requires if not md.has(f))
               for n, c in classes.items() if not c().available(md)}
    classes = {n: c for n, c in classes.items() if n not in skipped}

    trunc = {n: truncation_check(c(), md, n_cuts=n_cuts, seed=seed) for n, c in classes.items()}
    ledger = ledger_path if isinstance(ledger_path, TrialLedger) else TrialLedger(ledger_path)
    walk = evaluate_all(md, cm, patterns=classes, ledger=ledger, train_days=train_days, test_days=test_days,
                        step=step, capital_usd=capital_usd)
    static_w = bool(md.meta.get("weights_static")) if isinstance(md.meta, dict) else False
    panel = str(md.meta.get("panel", "")) if isinstance(md.meta, dict) else ""

    # first pass: gated books, per-key moments, and the candidate-trial count (needs every pattern)
    staged: dict[str, dict[str, Any]] = {}
    for name, wf in walk.items():
        book, selected, held_sel, counts, switches = _gated_book(wf)
        net, act = wf.oos_net_by_key, wf.oos_active
        n_act, mean, se = _key_moments(net, act)
        keys = [k for k in net.columns if n_act[k] > 0]
        ledger.record_candidates(name, int((n_act >= MIN_CANDIDATE_OBS).sum()), wf.meta.get("context"))
        staged[name] = dict(book=book, selected=selected, held_sel=held_sel, counts=counts, switches=switches,
                            n_act=n_act, mean=mean, se=se, keys=keys)
    n_trials, var_all = ledger.total, ledger.var_sr()
    n_cand = max(ledger.n_candidate_trials, n_trials)

    prow: dict[str, dict[str, Any]] = {}
    cand_rows: list[pd.DataFrame] = []
    fold_rows: list[pd.DataFrame] = []
    books: dict[str, pd.Series] = {}
    raws: dict[str, pd.Series] = {}
    for name, wf in walk.items():
        cls = classes[name]
        st = staged[name]
        book, selected, held_sel, counts = st["book"], st["selected"], st["held_sel"], st["counts"]
        lookahead = static_w and bool(getattr(cls, "uses_index_weights", False))
        books[name], raws[name] = book, wf.oos_net
        folds = wf.folds.copy()
        folds.insert(0, "pattern", name)
        folds["n_selected"] = counts
        folds["gate_switch_cost"] = st["switches"]
        fold_rows.append(folds)

        live = wf.live_result
        try:
            cap = cm.capacity_usd(live.output, md)
        except Exception:  # capacity is descriptive; never let it break a run
            cap = pd.Series(np.nan, index=live.net.columns)
        net, act = wf.oos_net_by_key, wf.oos_active
        n_act, mean, se, keys = st["n_act"], st["mean"], st["se"], st["keys"]
        sig = live.signal.iloc[-1] if len(live.signal) else pd.Series(dtype=float)
        rows = []
        for k in keys:
            x_act = net[k][act[k]]
            rows.append({
                "pattern": name, "key": k, "n_obs": int(n_act[k]), "n_oos": int(len(net)),
                "mean_net_bps": float(mean[k] * 1e4), "se_bps": float(se[k] * 1e4) if np.isfinite(se[k]) else np.nan,
                "net_bps_cal": float(net[k].mean() * 1e4), "net_sharpe": metrics.sharpe(net[k]),
                "psr": metrics.psr(x_act), "dsr": _deflated(x_act, n_cand),
                "sr_pp": metrics.sharpe_per_period(x_act), "skew": metrics.skewness(x_act),
                "kurt": metrics.kurtosis(x_act),
                "capacity_usd": float(cap.get(k, np.nan)),
                "signal_z": float(np.nan_to_num(sig.get(k, 0.0))),
                "direction": int(np.sign(np.nan_to_num(sig.get(k, 0.0)))),
                "truncation_ok": bool(trunc[name]), "data_lookahead": lookahead,
                "gate_frac": float(selected[k].mean()) if len(selected) else 0.0, "panel": panel,
            })
        if rows:
            cand_rows.append(pd.DataFrame(rows))

        n_oos = int(book.notna().sum())
        traded_keys = [k for k in keys if k in cap.index and np.isfinite(cap[k])]
        pre = wf.returns_matrix.iloc[:train_days]
        prow[name] = {
            "family": cls.family, "legs": "+".join(cls.legs), "truncation_ok": bool(trunc[name]),
            "data_lookahead": lookahead,
            "n_configs": wf.n_trials_run, "n_folds": wf.n_folds, "n_oos": n_oos,
            "n_keys": len(keys), "n_keys_traded": int(held_sel.any().sum()) if len(held_sel) else 0,
            "is_sharpe": wf.is_sharpe, "oos_gross_sharpe": metrics.sharpe(wf.oos_gross),
            "oos_sharpe_raw": wf.oos_sharpe, "psr_raw": wf.psr, "dsr_raw": _deflated(wf.oos_net, n_trials),
            "oos_sharpe": metrics.sharpe(book) if n_oos else float("nan"),
            "psr": metrics.psr(book), "dsr": _deflated(book, n_trials),
            "sharpe_gap": wf.sharpe_gap, "net_bps_day": float(book.mean() * 1e4) if n_oos else float("nan"),
            "cost_bps_day": float(wf.oos_cost.mean() * 1e4) if n_oos else float("nan"),
            "switch_cost_bps": float(np.sum(st["switches"]) * 1e4),
            "max_drawdown": metrics.max_drawdown(book) if n_oos else float("nan"),
            "pbo": _pbo(wf.returns_matrix), "pbo_pre": _pbo(pre),
            "alpha_half_life_days": metrics.alpha_half_life(book) if n_oos else float("nan"),
            "capacity_usd": float(cap[traded_keys].median()) if traded_keys else float("nan"),
            "realloc_cost": _realloc_cost(live),
            "live_params": dict(wf.live_params), "panel": panel,
        }

    cand_cols = ["pattern", "key", "n_obs", "n_oos", "mean_net_bps", "se_bps", "net_bps_cal", "net_sharpe", "psr",
                 "dsr", "sr_pp", "skew", "kurt", "capacity_usd", "signal_z", "direction", "truncation_ok",
                 "data_lookahead", "gate_frac", "panel"]
    candidates = pd.concat(cand_rows, ignore_index=True) if cand_rows else pd.DataFrame(columns=cand_cols)
    return ResearchResult(
        patterns=pd.DataFrame.from_dict(prow, orient="index"),
        candidates=candidates[cand_cols],
        folds=pd.concat(fold_rows, ignore_index=True) if fold_rows else pd.DataFrame(),
        oos_net=pd.DataFrame(books), oos_net_raw=pd.DataFrame(raws), truncation=trunc, walk=walk, skipped=skipped,
        n_trials=n_trials, var_sr_trials=float(var_all) if var_all is not None else float("nan"),
        meta={"capital_usd": capital_usd, "train_days": train_days, "test_days": test_days, "step": step,
              "ledger_path": ledger.path,
              "source": md.meta.get("source", "unknown"), "asof": str(md.dates[-1].date()) if len(md.dates) else "",
              "n_days": len(md.dates), "n_tickers": len(md.tickers), "edges": md.meta.get("edges"),
              "panel": panel, "weights_static": static_w,
              "data_lookahead": sorted(n for n, r in prow.items() if r["data_lookahead"]),
              "caveats": ([STATIC_WEIGHTS_NOTE] if static_w else [])},
        n_candidate_trials=int(n_cand),
    )


def combine_results(results: Sequence[ResearchResult], labels: Optional[Sequence[str]] = None) -> ResearchResult:
    """Merge research runs on several panels (for example the live 'equity' and 'vol' panels) into one
    result, so that one scan ranks every pair and ONE Benjamini-Hochberg pass covers the merged table.

    The runs must share one trial ledger. Because the ledger grows as panels are processed, every
    Deflated Sharpe is recomputed here against the final cumulative counts (parameter-set trials for the
    pattern books, candidate trials for the keys), so the outcome does not depend on the panel order.
    A pattern evaluated on more than one panel is renamed 'pattern@label'."""
    results = list(results)
    if not results:
        raise ValueError("nothing to combine")
    labels = [str(x) for x in (labels if labels is not None else
                               [r.meta.get("panel") or f"panel{i}" for i, r in enumerate(results)])]
    n_trials = max(r.n_trials for r in results)
    n_cand = max(max(r.n_candidate_trials for r in results), n_trials)
    seen: dict[str, int] = {}
    for r in results:
        for n in r.patterns.index:
            seen[n] = seen.get(n, 0) + 1
    pats, cands, folds, books, raws = [], [], [], [], []
    trunc, walk, skipped = {}, {}, {}
    for r, lab in zip(results, labels):
        ren = {n: (f"{n}@{lab}" if seen[n] > 1 else n) for n in r.patterns.index}
        p = r.patterns.rename(index=ren).copy()
        p["panel"] = lab
        book, raw = r.oos_net.rename(columns=ren), r.oos_net_raw.rename(columns=ren)
        for n in p.index:
            if n in book:
                p.loc[n, "dsr"] = _deflated(book[n], n_trials)
            if n in raw:
                p.loc[n, "dsr_raw"] = _deflated(raw[n], n_trials)
        c = r.candidates.copy()
        if len(c):
            c["pattern"] = c["pattern"].map(lambda n: ren.get(n, n))
            c["panel"] = lab
            if {"sr_pp", "skew", "kurt"} <= set(c.columns):
                c["dsr"] = metrics.dsr_from_moments(c["sr_pp"], c["skew"], c["kurt"], c["n_obs"], n_cand)
        f = r.folds.copy()
        if len(f):
            f["pattern"] = f["pattern"].map(lambda n: ren.get(n, n))
        pats.append(p), cands.append(c), folds.append(f), books.append(book), raws.append(raw)
        trunc.update({ren.get(k, k): v for k, v in r.truncation.items()})
        walk.update({ren.get(k, k): v for k, v in r.walk.items()})
        skipped.update({(f"{k}@{lab}" if k in skipped else k): v for k, v in r.skipped.items()})
    metas = [dict(r.meta, panel=lab) for r, lab in zip(results, labels)]
    first = results[0].meta
    caveats = sorted({c for m in metas for c in (m.get("caveats") or [])})
    meta = dict(first, panels=metas, panel="+".join(labels),
                asof=max(str(m.get("asof", "")) for m in metas),
                n_days=max(int(m.get("n_days", 0)) for m in metas),
                n_tickers=sum(int(m.get("n_tickers", 0)) for m in metas),
                weights_static=any(m.get("weights_static") for m in metas),
                data_lookahead=sorted({n for p in pats for n in p.index[p["data_lookahead"].astype(bool)]}
                                      if all("data_lookahead" in p for p in pats) else []),
                caveats=caveats)
    return ResearchResult(
        patterns=pd.concat(pats), candidates=pd.concat(cands, ignore_index=True),
        folds=pd.concat(folds, ignore_index=True), oos_net=pd.concat(books, axis=1, sort=True),
        oos_net_raw=pd.concat(raws, axis=1, sort=True), truncation=trunc, walk=walk, skipped=skipped,
        n_trials=int(n_trials), var_sr_trials=results[-1].var_sr_trials, meta=meta, n_candidate_trials=int(n_cand))


# --------------------------------------------------------------------------------------------------------------
# adapt replay
# --------------------------------------------------------------------------------------------------------------
@dataclass
class AdaptResult:
    """Outcome of replaying the AdaptiveController over the book returns.

    weights[t] are decided at close t and earn the returns of t+1. `adaptive` and `equal_weight` are daily
    portfolio returns on the same dates and cover the WHOLE history of the controller state (earlier runs
    are read back from the returns file next to the state), so a resumed run reports the same series a
    single replay would. Equal weight puts 1/N of capital in every pattern book from the first day, so
    it is fully invested while the adaptive book starts in cash.

    Reallocation cost: moving capital between pattern books trades their positions. `adaptive` is net of
    realloc_cost[t] = sum over books of |weight change at close t| x that book's cost per unit of capital
    moved (ResearchResult.patterns['realloc_cost']: trading cost per unit turnover of the live config
    times its mean exposure, a coarse estimate). Equal weight never changes weights and pays nothing,
    its initial build included, which favors the benchmark slightly."""

    weights: pd.DataFrame
    transitions: pd.DataFrame
    adaptive: pd.Series
    equal_weight: pd.Series
    lifecycle: pd.DataFrame          # one row per strategy: state, since, trials, alarms, capital_multiplier
    state_path: str
    log_path: str
    n_steps: int
    resumed: bool
    realloc_cost: Optional[pd.Series] = None
    returns_path: str = ""

    def performance(self) -> pd.DataFrame:
        """Scorecard of adaptive vs equal weight over the full history (net of pattern costs; the adaptive
        book is also net of its reallocation cost; annualized where applicable)."""
        rows = {}
        for name, x in (("adaptive", self.adaptive), ("equal_weight", self.equal_weight)):
            s = metrics.summary(x)
            rows[name] = {k: s[k] for k in ("n_obs", "ann_return", "ann_vol", "sharpe", "max_drawdown", "psr")}
        out = pd.DataFrame.from_dict(rows, orient="index")
        cost = self.realloc_cost
        out["realloc_cost_ann"] = [float(cost.mean() * 252) if cost is not None and len(cost) else 0.0, 0.0]
        return out


def run_adapt(result: ResearchResult, md: MarketData, state_path: str | os.PathLike = "state/controller.json",
              config: Any = None, reset: bool = False) -> AdaptResult:
    """Replay the self-adaptation loop over the gated per-pattern OOS net returns and persist its state.

    Context handed to the controller is causal: regime labels come from the causal RegimeDetector on the
    index return and index implied vol, and the only backtest evidence passed is pbo_pre (computed on rows
    before the first OOS day) plus the cumulative research trial count (result.n_trials), which the
    controller's promotion gate deflates by. Promotion therefore rests on the Deflated Sharpe the
    controller computes itself from the returns it observes. If `state_path` already holds a state, only
    dates after its last step are replayed (the loop resumes): the weights decided at the last close of
    the previous run are carried into the first new day, and the daily returns of every run are appended
    to `<state>.returns.csv`, so replay-then-resume equals one replay. `reset=True` deletes the state,
    the log and the returns file first.
    """
    from .adapt.controller import AdaptiveController, portfolio_returns
    from .adapt.regime import RegimeDetector

    path = Path(state_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    log = path.with_suffix(".log.jsonl")
    hist_path = path.with_suffix(".returns.csv")
    if reset:
        for p in (path, log, hist_path):
            if p.exists():
                p.unlink()
    resumed = path.exists()
    ctl = AdaptiveController(path, config)
    net = result.oos_net.dropna(how="all").fillna(0.0)
    if ctl.last_date is not None:
        net = net[net.index > pd.Timestamp(ctl.last_date)]
    prev_weights = {k: float(v) for k, v in ctl.last_weights.items()}      # decided at the last saved close
    labels = RegimeDetector().classify(md.index_level.pct_change().fillna(0.0), md.index_iv30)
    bt = {n: {"pbo": float(v)} for n, v in result.patterns["pbo_pre"].items() if np.isfinite(v)}
    cols = ["adaptive", "equal_weight", "realloc_cost"]
    if len(net):
        weights, trans = ctl.replay(net, {"regime": labels, "backtest": bt, "n_trials": int(result.n_trials)})
        # carry the previous run's last weights into the first new day (zero on a fresh start)
        w0 = pd.DataFrame([pd.Series(prev_weights, dtype=float).reindex(weights.columns).fillna(0.0)],
                          index=[net.index[0] - pd.Timedelta(days=1)])
        w_full = pd.concat([w0, weights])
        net_full = pd.concat([pd.DataFrame(0.0, index=w0.index, columns=net.columns), net])
        gross_ad = portfolio_returns(w_full, net_full).iloc[1:]
        rate = (result.patterns["realloc_cost"] if "realloc_cost" in result.patterns
                else pd.Series(0.0, index=result.patterns.index)).reindex(weights.columns).fillna(0.0)
        realloc = (w_full.diff().abs().iloc[1:] * rate).sum(axis=1)
        new = pd.DataFrame({"adaptive": gross_ad - realloc, "equal_weight": net.mean(axis=1),
                            "realloc_cost": realloc})[cols]
    else:
        weights = pd.DataFrame(columns=sorted(ctl.records))
        trans = pd.DataFrame(columns=["date", "strategy", "from", "to", "reason"])
        new = pd.DataFrame(columns=cols, dtype=float)
        ctl.save()
    hist = new
    if resumed and hist_path.exists():
        old = pd.read_csv(hist_path, index_col=0, parse_dates=True)
        old = old[~old.index.isin(new.index)]
        hist = pd.concat([old[cols], new]) if len(new) else old[cols]
    hist.index.name = "date"
    hist.to_csv(hist_path)
    life = pd.DataFrame.from_dict(
        {sid: {"state": r.state, "since": r.since, "days_in_state": r.days_in_state, "trials": r.trials,
               "alarms": r.alarms, "capital_multiplier": r.capital_multiplier,
               "weight": float(ctl.last_weights.get(sid, 0.0))} for sid, r in sorted(ctl.records.items())},
        orient="index")
    return AdaptResult(weights=weights, transitions=trans, adaptive=hist["adaptive"].astype(float).rename("adaptive"),
                       equal_weight=hist["equal_weight"].astype(float).rename("equal_weight"), lifecycle=life,
                       state_path=str(path), log_path=str(log), n_steps=len(net), resumed=resumed,
                       realloc_cost=hist["realloc_cost"].astype(float).rename("realloc_cost"),
                       returns_path=str(hist_path))
