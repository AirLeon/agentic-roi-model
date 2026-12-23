"""Backtest engine: single run, walk-forward selection, trial ledger, truncation-invariance test.

Timing: PatternOutput.gross[t] is the return over (t-1 -> t) of positions decided at close t-1 or earlier.
The walk-forward therefore needs no embargo: parameters for a test window starting at row b are chosen from
returns at rows < b only, and patterns are causal, so each parameter set is run once on the full panel and
sliced. `truncation_check` is the test that makes the "patterns are causal" premise falsifiable.

Cost model contract (duck-typed, arblab.costs is written separately):
    breakdown = cost_model.apply(out, md, capital_usd)
    breakdown.net   : date x key DataFrame, net return per unit capital
    breakdown.total : date x key DataFrame, total cost per unit capital (net = gross - total)
Any other DataFrame attribute of the breakdown is treated as a named cost component.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import tempfile
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Optional

import numpy as np
import pandas as pd

from . import metrics
from .patterns.base import Pattern
from .types import MarketData, PatternOutput

DEFAULT_CAPITAL_USD = 1_000_000.0
LEDGER_ENV = "ARBLAB_TRIAL_LEDGER"

MAX_TRIAL_VAR_MULT = 25.0     # cap_trial_variance=False refuses a ledger variance above this multiple of the null

__all__ = [
    "BacktestResult", "WalkForwardResult", "TrialLedger", "TruncationReport", "default_ledger",
    "run_pattern", "walk_forward", "truncation_check", "evaluate_all", "book_weights", "trial_context",
    "data_fingerprint", "liquidation_cost",
]


# --------------------------------------------------------------------------------------------------------------
# trial identity
# --------------------------------------------------------------------------------------------------------------
def _digest(obj: Any) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:12]


def data_fingerprint(md: MarketData) -> str:
    """Identity of a data set for trial counting: source, simulator seed, edges and parameters (when the
    panel is synthetic), panel kind, first date and the ticker list. The END date is deliberately left
    out: appending new sessions to the same panel (the daily loop) is not a new draw from the space of
    strategies, while a different universe, start date, source or simulated world is."""
    m = md.meta if isinstance(md.meta, dict) else {}
    start = str(md.dates[0].date()) if len(md.dates) else ""
    return _digest([m.get("source"), m.get("seed"), m.get("edges"), m.get("params"), m.get("panel"),
                    m.get("index"), start, list(md.close.columns)])


def _cost_fingerprint(cost_model: Any) -> str:
    if dataclasses.is_dataclass(cost_model) and not isinstance(cost_model, type):
        body: Any = {f.name: getattr(cost_model, f.name) for f in dataclasses.fields(cost_model)}
    else:
        body = {k: v for k, v in sorted(vars(cost_model).items())} if hasattr(cost_model, "__dict__") else {}
    body = {k: v for k, v in body.items() if not str(k).startswith("_")}      # caches are not parameters
    return _digest([type(cost_model).__name__, body])


def trial_context(md: MarketData, cost_model: Any, *, train_days: int, test_days: int, step: int,
                  expanding: bool, objective: str, capital_usd: float) -> str:
    """Fingerprint of everything besides the pattern parameters that changes an out-of-sample series:
    the walk-forward settings, the objective, the capital per key, the cost model and the data set.
    Two walk-forwards that differ in any of these are different trials of every config in the grid."""
    return _digest({"wf": [int(train_days), int(test_days), int(step), bool(expanding), str(objective),
                           float(capital_usd)],
                    "cost": _cost_fingerprint(cost_model), "data": data_fingerprint(md)})


# --------------------------------------------------------------------------------------------------------------
# trial ledger
# --------------------------------------------------------------------------------------------------------------
class TrialLedger:
    """Counts every parameter set ever evaluated, across runs, so the Deflated Sharpe cannot be gamed by
    re-tuning.

    A trial is a distinct (pattern name, parameter dict, context). The context (see trial_context) is a
    fingerprint of the walk-forward settings, the objective, the capital, the cost model and the data
    set, so re-tuning the walk-forward itself (another train window, another objective, other costs,
    another universe) adds len(grid) trials, exactly like trying new parameters would. Re-evaluating the
    SAME configuration in the same context (for example the daily adapt loop on a panel that only grew
    by a few sessions) increments its evaluation count but not the number of trials, because it is not
    a new draw from the space of strategies. Set count_repeats=True for the stricter view where every
    evaluation counts. With a `path`, state is loaded on construction and written atomically on every
    record_many(); with path=None the ledger lives in memory only.

    Candidate-level trials: a scan evaluates every (config, key) pair and surfaces the best, so the
    per-key Deflated Sharpe must be deflated by the number of such pairs, not by the number of configs.
    record_candidates() stores, per (pattern, context), the number of keys evaluated;
    n_candidate_trials = sum over (pattern, context) of configs x keys, cumulative across runs.

    The ledger also keeps the latest full-sample PER-PERIOD net Sharpe of each trial. var_sr() is their
    plain variance, kept as a DIAGNOSTIC only: it mixes systematic cost differences between patterns
    and is far above the sampling variance of a zero-edge Sharpe, so the Deflated Sharpe does not use it
    (see walk_forward).
    """

    def __init__(self, path: str | os.PathLike | None = None, count_repeats: bool = False):
        self.path = None if path is None else os.fspath(path)
        self.count_repeats = count_repeats
        self.evals: dict[str, int] = {}
        self.sharpes: dict[str, float] = {}
        self.cands: dict[str, int] = {}
        if self.path and os.path.exists(self.path):
            self.load()

    @staticmethod
    def key(pattern: str, params: Mapping[str, Any], context: str | None = None) -> str:
        k = f"{pattern}|{json.dumps(dict(params), sort_keys=True, default=str)}"
        return f"{k}|ctx={context}" if context else k

    def record(self, pattern: str, params: Mapping[str, Any], sharpe_per_period: float | None = None,
               context: str | None = None) -> None:
        """Register one evaluated configuration (and its per-period Sharpe, if known). Does not save."""
        k = self.key(pattern, params, context)
        self.evals[k] = self.evals.get(k, 0) + 1
        if sharpe_per_period is not None and np.isfinite(sharpe_per_period):
            self.sharpes[k] = float(sharpe_per_period)

    def record_many(self, pattern: str, grid: Iterable[Mapping[str, Any]],
                    sharpes: Iterable[float] | None = None, context: str | None = None) -> None:
        """Register a whole grid, then persist once."""
        grid = list(grid)
        srs = [None] * len(grid) if sharpes is None else list(sharpes)
        for p, s in zip(grid, srs):
            self.record(pattern, p, s, context)
        self.save()

    def record_candidates(self, pattern: str, n_keys: int, context: str | None = None) -> None:
        """Register that `n_keys` keys of `pattern` were evaluated as candidates in `context`. Repeating
        the same (pattern, context) keeps the largest key count; it does not add. Persists."""
        k = f"{pattern}|ctx={context}" if context else pattern
        self.cands[k] = max(int(n_keys), self.cands.get(k, 0))
        self.save()

    def _n_configs(self, cand_key: str) -> int:
        pattern, _, ctx = cand_key.partition("|ctx=")
        pre, suf = f"{pattern}|", (f"|ctx={ctx}" if ctx else None)
        n = sum(1 for k in self.evals if k.startswith(pre) and (k.endswith(suf) if suf else "|ctx=" not in k))
        return max(n, 1)

    @property
    def n_candidate_trials(self) -> int:
        """Cumulative number of (config, key) pairs evaluated as candidates: sum of configs x keys."""
        return int(sum(n * self._n_configs(k) for k, n in self.cands.items()))

    @property
    def total(self) -> int:
        """Cumulative number of trials (distinct configs, or all evaluations if count_repeats)."""
        return int(sum(self.evals.values())) if self.count_repeats else len(self.evals)

    @property
    def n_evaluations(self) -> int:
        return int(sum(self.evals.values()))

    def count(self, pattern: str) -> int:
        """Trials recorded for one pattern."""
        pre = f"{pattern}|"
        vals = [v for k, v in self.evals.items() if k.startswith(pre)]
        return int(sum(vals)) if self.count_repeats else len(vals)

    def var_sr(self) -> float | None:
        """Sample variance of per-period Sharpes across recorded trials; None with fewer than 2.
        Diagnostic only (see the class docstring): not an estimate of the null dispersion."""
        if len(self.sharpes) < 2:
            return None
        return float(np.var(list(self.sharpes.values()), ddof=1))

    def to_dict(self) -> dict:
        return {"version": 2, "count_repeats": self.count_repeats, "total": self.total,
                "n_candidate_trials": self.n_candidate_trials,
                "evals": dict(sorted(self.evals.items())), "sharpes": dict(sorted(self.sharpes.items())),
                "cands": dict(sorted(self.cands.items()))}

    def save(self) -> None:
        if not self.path:
            return
        d = os.path.dirname(os.path.abspath(self.path))
        os.makedirs(d, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=d, suffix=".tmp")
        with os.fdopen(fd, "w") as f:
            json.dump(self.to_dict(), f, indent=1)
        os.replace(tmp, self.path)

    def load(self) -> None:
        with open(self.path) as f:
            d = json.load(f)
        self.evals = {str(k): int(v) for k, v in d.get("evals", {}).items()}
        self.sharpes = {str(k): float(v) for k, v in d.get("sharpes", {}).items()}
        self.cands = {str(k): int(v) for k, v in d.get("cands", {}).items()}

    def reset(self) -> None:
        self.evals, self.sharpes, self.cands = {}, {}, {}
        self.save()


_DEFAULT_LEDGER: TrialLedger | None = None


def default_ledger() -> TrialLedger:
    """Module-level ledger used when none is passed. Persists to the JSON file named by the environment
    variable ARBLAB_TRIAL_LEDGER if it is set when first used, otherwise it lives in memory for the process."""
    global _DEFAULT_LEDGER
    if _DEFAULT_LEDGER is None:
        _DEFAULT_LEDGER = TrialLedger(os.environ.get(LEDGER_ENV) or None)
    return _DEFAULT_LEDGER


# --------------------------------------------------------------------------------------------------------------
# single run
# --------------------------------------------------------------------------------------------------------------
@dataclass
class BacktestResult:
    """One pattern, one parameter set, full panel. Frames are date x key, Series are portfolio level.

    Portfolio = equal capital per key that CARRIED a position over (t-1 -> t); 0 on days with none. The
    weights (see book_weights) depend only on positions decided at close t-1 or earlier for everything
    that earns a return on day t, so the book obeys the timing rule. Three bool frames describe a key:
      pos_on[t] : a position is carried out of close t (decided at close t). From the exposures the
                  pattern reports in output.meta['exposure'], else from a nonzero signal.
      held[t]   : a position was carried over (t-1 -> t): pos_on[t-1], or a nonzero gross return on t.
      active[t] : the key has any PnL on day t: held, or a cost booked on t (for example the entry cost
                  of a position opened at close t). Per-key statistics ("per active day") use this.
    All returns are per unit of allocated capital.
    """

    pattern: str
    params: dict
    gross: pd.DataFrame
    net: pd.DataFrame
    cost: pd.DataFrame
    active: pd.DataFrame
    portfolio_gross: pd.Series
    portfolio_net: pd.Series
    portfolio_cost: pd.Series
    portfolio_turnover: pd.Series            # summed over leg classes; option leg is in vega units
    cost_components: dict[str, pd.Series]    # portfolio-level series per named cost component
    signal: pd.DataFrame
    breakdown: Any = None
    output: Optional[PatternOutput] = None
    held: Optional[pd.DataFrame] = None
    pos_on: Optional[pd.DataFrame] = None
    weight: Optional[pd.DataFrame] = None    # book weight per key and day; portfolio = (frame * weight).sum(1)

    @property
    def n_active(self) -> pd.Series:
        return self.active.sum(axis=1)

    def summary(self) -> dict:
        """metrics.summary of the net portfolio plus gross Sharpe and turnover-adjusted stats."""
        s = metrics.summary(self.portfolio_net)
        s["gross_sharpe"] = metrics.sharpe(self.portfolio_gross)
        s.update(metrics.turnover_stats(self.portfolio_gross, self.portfolio_net, self.portfolio_turnover))
        return s


def _position_frames(out: PatternOutput, gross: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(pos_on, held) bool frames of a pattern run, see BacktestResult."""
    idx, cols = gross.index, gross.columns
    expo = out.meta.get("exposure") if isinstance(out.meta, dict) else None
    if isinstance(expo, dict) and expo:
        tot = pd.DataFrame(0.0, index=idx, columns=cols)
        for f in expo.values():
            tot = tot + f.reindex(index=idx, columns=cols).abs().fillna(0.0)
        pos_on = tot > 0.0
    else:
        pos_on = out.signal.reindex(index=idx, columns=cols).fillna(0.0) != 0.0
    held = pos_on.shift(1, fill_value=False).astype(bool) | (gross != 0.0)
    return pos_on, held


def book_weights(held: pd.DataFrame, pos_on: pd.DataFrame, active: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Capital weight of each key on each day for an equal-capital book.

    A key that carried a position over (t-1 -> t) has weight 1 / n_held[t], n_held = number of such keys.
    That denominator is fixed at close t-1, so the return earned on day t is never rescaled by anything
    decided at close t. A key that only ENTERS at close t (pos_on, not held: it books an entry cost and
    no return) is charged at the weight it will have in tomorrow's book, 1 / n_on[t]. Any other cell with
    PnL (`active`, for example a cost booked after a position closed) uses 1 / max(n_held, n_on, 1).
    """
    h = held.to_numpy(dtype=bool)
    on = pos_on.to_numpy(dtype=bool)
    n_held = h.sum(axis=1, keepdims=True)
    n_on = on.sum(axis=1, keepdims=True)
    entering = on & ~h
    w = h / np.maximum(n_held, 1) + entering / np.maximum(n_on, 1)
    if active is not None:
        other = active.to_numpy(dtype=bool) & ~h & ~entering
        if other.any():
            w = w + other / np.maximum(np.maximum(n_held, n_on), 1)
    return pd.DataFrame(w, index=held.index, columns=held.columns)


def _weighted(frame: pd.DataFrame, weight: pd.DataFrame) -> pd.Series:
    return (frame * weight).sum(axis=1)


def liquidation_cost(result: "BacktestResult", rows: Iterable[int], cost_model, md: MarketData,
                     capital_usd: float = DEFAULT_CAPITAL_USD) -> Optional[pd.DataFrame]:
    """Trading cost per key of putting on (or taking off) the WHOLE position a config carries out of the
    close of each row position in `rows`, per unit of the key's capital. Index = the dates of `rows`.

    Built from the exposures the pattern reports (output.meta['exposure'], leg -> notional or vega), run
    through the cost model as one-off turnover, with no financing or roll. None when the pattern does not
    report exposures. Used to charge what a stitched walk-forward book actually trades at a fold boundary
    when the chosen config or the key universe changes."""
    out = result.output
    expo = out.meta.get("exposure") if out is not None and isinstance(out.meta, dict) else None
    rows = sorted({int(r) for r in rows})
    if not isinstance(expo, dict) or not expo or not rows:
        return None
    idx, cols = result.gross.index, result.gross.columns
    mask = np.zeros(len(idx))
    mask[rows] = 1.0
    zero = pd.DataFrame(0.0, index=idx, columns=cols)
    turn: dict[str, pd.DataFrame] = {}
    index_vega = zero
    for leg, f in expo.items():
        f = f.reindex(index=idx, columns=cols).abs().fillna(0.0) * mask[:, None]
        name = "option" if leg == "option_index" else leg
        if leg == "option_index":
            index_vega = index_vega + f
        turn[name] = turn.get(name, zero) + f
    synth = PatternOutput(pattern=out.pattern, gross=zero, turnover=turn, signal=zero, short_stock=None,
                          params=dict(out.params),
                          meta={"held_cash": zero, "held_future": zero, "option_index_turnover": index_vega})
    total = cost_model.apply(synth, md, capital_usd).total
    return total.reindex(index=idx, columns=cols).astype(float).fillna(0.0).iloc[rows]


def run_pattern(pattern: Pattern, md: MarketData, cost_model,
                capital_usd: float = DEFAULT_CAPITAL_USD) -> BacktestResult:
    """Run one pattern instance and apply costs. `capital_usd` is the capital allocated to EACH key and is
    only used by the cost model (impact scales with size); returns stay per unit capital."""
    out = pattern.run(md)
    br = cost_model.apply(out, md, capital_usd)
    idx, cols = out.gross.index, out.gross.columns
    gross = out.gross.astype(float).fillna(0.0)
    cost = br.total.reindex(index=idx, columns=cols).astype(float).fillna(0.0)
    net = br.net.reindex(index=idx, columns=cols).astype(float).fillna(0.0)
    pos_on, held = _position_frames(out, gross)
    active = held | (cost != 0.0)
    weight = book_weights(held, pos_on, active)

    turn = pd.DataFrame(0.0, index=idx, columns=cols)
    for leg in out.turnover.values():
        turn = turn + leg.reindex(index=idx, columns=cols).abs().fillna(0.0)

    comps: dict[str, pd.Series] = {}
    for name, v in getattr(br, "__dict__", {}).items():
        if name in ("net", "total") or name.startswith("_") or not isinstance(v, pd.DataFrame):
            continue
        comps[name] = _weighted(v.reindex(index=idx, columns=cols).astype(float).fillna(0.0), weight)

    return BacktestResult(
        pattern=out.pattern or pattern.name, params=dict(pattern.params), gross=gross, net=net, cost=cost,
        active=active, portfolio_gross=_weighted(gross, weight).rename("gross"),
        portfolio_net=_weighted(net, weight).rename("net"),
        portfolio_cost=_weighted(cost, weight).rename("cost"),
        portfolio_turnover=_weighted(turn, weight).rename("turnover"),
        cost_components=comps, signal=out.signal, breakdown=br, output=out, held=held, pos_on=pos_on,
        weight=weight,
    )


# --------------------------------------------------------------------------------------------------------------
# walk-forward
# --------------------------------------------------------------------------------------------------------------
@dataclass
class WalkForwardResult:
    """Walk-forward outcome for one pattern class.

    oos_* are stitched out-of-sample series: each test window uses the parameters that were best on the
    preceding train window only. When the chosen config changes between two folds, the stitched book
    liquidates the old config's positions and establishes the new one's at the last close before the
    test window; that cost (see liquidation_cost) is charged on the first test row and listed in
    folds['switch_cost']. Sharpe numbers are annualized unless the name says per period.
    """

    pattern: str
    grid: list[dict]
    folds: pd.DataFrame                  # one row per fold: bounds, chosen config, IS objective, IS/OOS Sharpe
    oos_net: pd.Series
    oos_gross: pd.Series
    oos_cost: pd.Series
    oos_net_by_key: pd.DataFrame         # per-key net returns of the chosen config, test rows only
    oos_active: pd.DataFrame             # per-key active mask on the same rows
    returns_matrix: pd.DataFrame         # date x config full-sample portfolio net returns (input to PBO)
    results: list[BacktestResult]        # full-panel run of every config, same order as grid
    chosen: list[int]                    # grid index per fold
    live_idx: int                        # config best on the LAST train_days rows: what would trade tomorrow
    n_trials_run: int                    # grid size evaluated in this call
    n_trials_cumulative: int             # ledger total after this call (all patterns, all runs)
    var_sr_trials: float                 # per-period Sharpe variance used for the Deflated Sharpe
    is_sharpe: float                     # mean over folds of the chosen config's train-window net Sharpe
    oos_sharpe: float                    # net Sharpe of the stitched OOS series
    sharpe_gap: float                    # is_sharpe - oos_sharpe (positive = decay out of sample)
    psr: float
    dsr: float
    objective: str = "net_sharpe"
    meta: dict = field(default_factory=dict)

    @property
    def n_folds(self) -> int:
        return len(self.folds)

    @property
    def live_params(self) -> dict:
        return self.grid[self.live_idx]

    @property
    def live_result(self) -> BacktestResult:
        return self.results[self.live_idx]

    def pbo(self, n_splits: int = 10) -> dict:
        """Probability of Backtest Overfitting across the grid (NaN pbo for a single-config grid)."""
        return metrics.pbo_cscv(self.returns_matrix, n_splits=n_splits)

    def summary(self) -> dict:
        s = metrics.summary(self.oos_net)
        s.update({"pattern": self.pattern, "n_folds": self.n_folds, "is_sharpe": self.is_sharpe,
                  "oos_sharpe": self.oos_sharpe, "sharpe_gap": self.sharpe_gap, "dsr": self.dsr,
                  "n_trials_run": self.n_trials_run, "n_trials_cumulative": self.n_trials_cumulative,
                  "oos_gross_sharpe": metrics.sharpe(self.oos_gross), "pbo": self.pbo()["pbo"]})
        return s


def _resolve_objective(objective: str | Callable[[pd.Series], float]) -> tuple[str, Callable, str]:
    """-> (label, statistic, 'net' | 'gross')."""
    if callable(objective):
        return getattr(objective, "__name__", "custom"), objective, "net"
    side, _, stat = objective.partition("_")
    if side not in ("net", "gross") or not stat:
        raise ValueError(f"objective must look like 'net_sharpe' or 'gross_sharpe', got {objective!r}")
    return objective, metrics._objective(stat), side


def _fold_bounds(n: int, train_days: int, test_days: int, step: int, expanding: bool) -> list[tuple[int, int, int, int]]:
    """Row positions (train_start, train_end, test_start, test_end), end exclusive. The last test window may
    be shorter than test_days."""
    out = []
    b = train_days
    while b < n:
        out.append((0 if expanding else b - train_days, b, b, min(b + test_days, n)))
        b += step
    return out


def walk_forward(pattern_cls: type[Pattern], md: MarketData, cost_model, train_days: int = 504,
                 test_days: int = 63, step: int = 63, objective: str | Callable[[pd.Series], float] = "net_sharpe",
                 ledger: TrialLedger | None = None, capital_usd: float = DEFAULT_CAPITAL_USD,
                 grid: list[dict] | None = None, expanding: bool = False,
                 cap_trial_variance: bool = True) -> WalkForwardResult:
    """Walk-forward parameter selection.

    Every dict in pattern_cls.param_grid() (or `grid`) is run ONCE on the full panel (patterns are causal and
    handle their own warmup). For each fold the config with the best `objective` on the train rows only is
    selected (ties go to the earliest grid entry) and its returns on the following test rows are recorded.
    Objective: 'net_sharpe' (default), 'net_sortino', 'net_mean', 'net_calmar', 'net_psr', the same with
    'gross_', or a callable Series -> float applied to the net portfolio series.

    Every config is recorded in `ledger` (default: module-level ledger) under a context that fingerprints
    the walk-forward settings, objective, capital, cost model and data set (trial_context), so each
    distinct way of running the walk-forward adds len(grid) trials. The Deflated Sharpe of the stitched
    OOS series uses the ledger's CUMULATIVE trial count.

    Cross-trial Sharpe variance: with cap_trial_variance=True (default) the hurdle uses 1 / (n_oos - 1),
    the sampling variance of a zero-edge Sharpe estimate on this sample length. The ledger's own
    cross-trial variance is NOT used: it is dominated by systematic cost differences between patterns,
    not by luck (a stated deviation from the textbook estimator). cap_trial_variance=False uses the
    ledger variance instead and raises ValueError when it exceeds MAX_TRIAL_VAR_MULT times the null
    variance, because such a value is not an estimate of the null dispersion and would drive every
    Deflated Sharpe to zero.

    Fold-boundary costs: when the config chosen for a fold differs from the previous fold's, the old
    book is liquidated and the new one established at the close before the test window; the cost is
    charged on the first test row (conservative: both books are traded in full even where they overlap).

    Requires step >= test_days so that test windows never overlap. If the panel has no room for a single
    fold, the result has zero folds, empty OOS series and NaN psr/dsr.
    """
    if step < test_days:
        raise ValueError("step must be >= test_days (overlapping test windows would double count OOS days)")
    if min(train_days, test_days, step) < 1:
        raise ValueError("train_days, test_days and step must be positive")
    grid = [dict(g) for g in (pattern_cls.param_grid() if grid is None else grid)]
    if not grid:
        raise ValueError("empty parameter grid")
    ledger = default_ledger() if ledger is None else ledger
    label, stat, side = _resolve_objective(objective)

    results = [run_pattern(pattern_cls(**p), md, cost_model, capital_usd) for p in grid]
    names = [f"cfg{i}" for i in range(len(grid))]
    rm = pd.concat([r.portfolio_net for r in results], axis=1, keys=names)
    sel = rm if side == "net" else pd.concat([r.portfolio_gross for r in results], axis=1, keys=names)
    context = trial_context(md, cost_model, train_days=train_days, test_days=test_days, step=step,
                            expanding=expanding, objective=label, capital_usd=capital_usd)
    ledger.record_many(pattern_cls.name, grid, [metrics.sharpe_per_period(rm[c]) for c in names], context)

    def pick(a: int, b: int) -> tuple[int, float]:
        obj = np.array([stat(sel[c].iloc[a:b]) for c in names], dtype=float)
        obj = np.where(np.isfinite(obj), obj, -np.inf)
        k = int(obj.argmax())
        return k, float(obj[k])

    n = len(rm)
    rows, chosen = [], []
    parts: dict[str, list] = {"net": [], "gross": [], "cost": [], "key": [], "act": []}
    bounds = _fold_bounds(n, train_days, test_days, step, expanding)
    picks = [pick(a, b) for (a, b, _, _) in bounds]
    liq: dict[int, Optional[pd.DataFrame]] = {}
    if len(bounds) > 1:
        boundary_rows = [c - 1 for (_, _, c, _) in bounds[1:]]
        liq = {k: liquidation_cost(results[k], boundary_rows, cost_model, md, capital_usd)
               for k in sorted({k for k, _ in picks})}
    for f, (a, b, c, d) in enumerate(bounds):
        k, obj = picks[f]
        r = results[k]
        net_f, cost_f = r.portfolio_net.iloc[c:d].copy(), r.portfolio_cost.iloc[c:d].copy()
        key_f, act_f = r.net.iloc[c:d].copy(), r.active.iloc[c:d].copy()
        switch = 0.0
        if f > 0 and chosen[-1] != k:
            per_key = pd.Series(0.0, index=key_f.columns)
            for kk in (chosen[-1], k):                      # liquidate the old book, establish the new one
                if liq.get(kk) is None:
                    continue
                on = results[kk].pos_on.iloc[c - 1]
                cost_k = liq[kk].loc[rm.index[c - 1]].where(on, 0.0)
                switch += float(cost_k.sum()) / max(int(on.sum()), 1)
                per_key = per_key + cost_k
            net_f.iloc[0] -= switch
            cost_f.iloc[0] += switch
            key_f.iloc[0] = key_f.iloc[0] - per_key
            act_f.iloc[0] = act_f.iloc[0] | (per_key > 0.0)
        chosen.append(k)
        parts["net"].append(net_f)
        parts["gross"].append(r.portfolio_gross.iloc[c:d])
        parts["cost"].append(cost_f)
        parts["key"].append(key_f)
        parts["act"].append(act_f)
        rows.append({"fold": f, "train_start": rm.index[a], "train_end": rm.index[b - 1],
                     "test_start": rm.index[c], "test_end": rm.index[d - 1], "chosen": k, "is_objective": obj,
                     "is_sharpe": metrics.sharpe(r.portfolio_net.iloc[a:b]),
                     "oos_sharpe": metrics.sharpe(net_f), "n_test": d - c, "switch_cost": switch})

    cat = lambda xs, empty: pd.concat(xs) if xs else empty  # noqa: E731
    oos_net = cat(parts["net"], rm.iloc[:0, 0]).rename("oos_net")
    oos_gross = cat(parts["gross"], rm.iloc[:0, 0]).rename("oos_gross")
    oos_cost = cat(parts["cost"], rm.iloc[:0, 0]).rename("oos_cost")
    by_key = cat(parts["key"], results[0].net.iloc[:0])
    act = cat(parts["act"], results[0].active.iloc[:0]).reindex(columns=by_key.columns).fillna(False).astype(bool)

    live_idx = pick(0 if expanding else max(n - train_days, 0), n)[0]
    folds = pd.DataFrame(rows, columns=["fold", "train_start", "train_end", "test_start", "test_end", "chosen",
                                        "is_objective", "is_sharpe", "oos_sharpe", "n_test", "switch_cost"])
    n_oos = int(oos_net.notna().sum())
    var = _trial_variance(ledger, n_oos, cap_trial_variance)
    is_sr = float(folds["is_sharpe"].mean()) if len(folds) else float("nan")
    oos_sr = metrics.sharpe(oos_net) if n_oos else float("nan")

    return WalkForwardResult(
        pattern=pattern_cls.name, grid=grid, folds=folds, oos_net=oos_net, oos_gross=oos_gross,
        oos_cost=oos_cost, oos_net_by_key=by_key, oos_active=act, returns_matrix=rm, results=results,
        chosen=chosen, live_idx=live_idx, n_trials_run=len(grid), n_trials_cumulative=ledger.total,
        var_sr_trials=float(var), is_sharpe=is_sr, oos_sharpe=oos_sr, sharpe_gap=is_sr - oos_sr,
        psr=metrics.psr(oos_net), dsr=metrics.dsr(oos_net, ledger.total, var if np.isfinite(var) else None),
        objective=label,
        meta={"train_days": train_days, "test_days": test_days, "step": step, "expanding": expanding,
              "capital_usd": capital_usd, "context": context, "liquidation_cost": liq},
    )


def _trial_variance(ledger: TrialLedger, n_oos: int, cap_trial_variance: bool) -> float:
    """Per-period Sharpe variance for the Deflated Sharpe hurdle (see walk_forward)."""
    null_var = 1.0 / (n_oos - 1) if n_oos > 1 else float("nan")
    if cap_trial_variance or not np.isfinite(null_var):
        return null_var
    var = ledger.var_sr()
    if var is None or not var > 0.0:
        return null_var
    if var > MAX_TRIAL_VAR_MULT * null_var:
        raise ValueError(
            f"cross-trial Sharpe variance in the ledger ({var:.3g}) is more than {MAX_TRIAL_VAR_MULT:g}x the "
            f"sampling variance of a zero-edge Sharpe ({null_var:.3g}); it reflects systematic differences "
            "between trials, not luck, and cannot be used as the null dispersion of the Deflated Sharpe")
    return float(var)


# --------------------------------------------------------------------------------------------------------------
# truncation invariance
# --------------------------------------------------------------------------------------------------------------
@dataclass
class TruncationReport:
    """Outcome of the truncation-invariance (no-lookahead) test. Truthy when every cut matched."""

    pattern: str
    ok: bool
    cuts: list[pd.Timestamp]
    max_abs_diff: dict[str, float]       # worst absolute difference per compared field (inf = NaN mismatch)
    failures: list[str]

    def __bool__(self) -> bool:
        return self.ok


def _frame_diff(full: pd.DataFrame, part: pd.DataFrame, t: pd.Timestamp) -> float:
    """Largest absolute difference between `part` and `full` on rows <= t. inf if shape, labels or the NaN
    pattern differ."""
    ref = full.loc[:t]
    if not (ref.index.equals(part.index) and list(ref.columns) == list(part.columns)):
        return float("inf")
    a, b = ref.to_numpy(dtype=float), part.to_numpy(dtype=float)
    na, nb = np.isnan(a), np.isnan(b)
    if (na != nb).any():
        return float("inf")
    d = np.abs(np.where(na, 0.0, a) - np.where(nb, 0.0, b))
    return float(d.max()) if d.size else 0.0


def truncation_check(pattern: Pattern, md: MarketData, n_cuts: int = 3, seed: int = 0, atol: float = 1e-9,
                     min_frac: float = 0.5) -> TruncationReport:
    """Truncation-invariance test. The pattern is run on the full panel and on md.upto(t) for n_cuts random
    cut dates t (seeded, drawn from the last 1 - min_frac of the sample, never the final row). gross, signal,
    every turnover leg and short_stock must agree with the full run on all rows <= t within atol, including
    where they are NaN. A pattern that reads any row after t (shift(-1), full-sample normalization, centered
    windows) cannot pass. The returned report is truthy on success.
    """
    n = len(md.dates)
    full = pattern.run(md)
    lo, hi = max(int(n * min_frac), 1), n - 1                      # cut positions in [lo, hi)
    name = full.pattern or pattern.name
    if hi <= lo:
        return TruncationReport(name, False, [], {}, ["panel too short to cut"])
    rng = np.random.default_rng(seed)
    pos = np.sort(rng.choice(np.arange(lo, hi), size=min(n_cuts, hi - lo), replace=False))
    worst: dict[str, float] = {}
    failures: list[str] = []
    cuts = [md.dates[int(p)] for p in pos]

    def fields(o: PatternOutput) -> dict[str, pd.DataFrame]:
        f = {"gross": o.gross, "signal": o.signal}
        f.update({f"turnover.{k}": v for k, v in o.turnover.items()})
        if o.short_stock is not None:
            f["short_stock"] = o.short_stock
        return f

    ref = fields(full)
    for t in cuts:
        try:
            part = fields(pattern.run(md.upto(t)))
        except Exception as e:  # a pattern that cannot run on shorter history fails the test, loudly
            failures.append(f"{t.date()}: run raised {type(e).__name__}: {e}")
            continue
        for k in sorted(set(ref) | set(part)):
            d = _frame_diff(ref[k], part[k], t) if k in ref and k in part else float("inf")
            worst[k] = max(worst.get(k, 0.0), d)
            if not d <= atol:
                failures.append(f"{t.date()}: {k} differs from the full run (max abs diff {d:.3g})")
    return TruncationReport(name, not failures, cuts, worst, failures)


# --------------------------------------------------------------------------------------------------------------
# all patterns
# --------------------------------------------------------------------------------------------------------------
def evaluate_all(md: MarketData, cost_model,
                 patterns: Mapping[str, type[Pattern]] | Iterable[type[Pattern] | str] | None = None,
                 ledger: TrialLedger | None = None, **walk_forward_kwargs) -> dict[str, WalkForwardResult]:
    """Walk-forward every pattern whose optional data is present in `md`.

    patterns: None (the whole arblab.patterns.registry()), a mapping name -> class, or an iterable of
    classes and/or registry names. Patterns where `not cls().available(md)` are skipped. All patterns share
    one ledger. Because the ledger grows as patterns are processed, the dsr of every result is recomputed
    at the end against the final cumulative trial count and variance, so results do not depend on order.
    """
    if patterns is None or not isinstance(patterns, Mapping):
        from .patterns import registry

        patterns = None if patterns is None else list(patterns)
        reg = registry() if patterns is None or any(isinstance(p, str) for p in patterns) else {}
        if patterns is None:
            patterns = reg
        else:
            patterns = {(p if isinstance(p, str) else p.name): (reg[p] if isinstance(p, str) else p)
                        for p in patterns}
    ledger = default_ledger() if ledger is None else ledger
    cap = walk_forward_kwargs.get("cap_trial_variance", True)
    out: dict[str, WalkForwardResult] = {}
    for name, cls in patterns.items():
        if not cls().available(md):
            continue
        out[name] = walk_forward(cls, md, cost_model, ledger=ledger, **walk_forward_kwargs)
    for res in out.values():
        n_oos = int(res.oos_net.notna().sum())
        if n_oos < 3:
            continue
        var = _trial_variance(ledger, n_oos, cap)
        res.var_sr_trials = float(var)
        res.n_trials_cumulative = ledger.total
        res.dsr = metrics.dsr(res.oos_net, ledger.total, var)
    return out
