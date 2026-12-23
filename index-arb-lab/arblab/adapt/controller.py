"""Adaptive controller: drift monitors -> lifecycle -> regime multiplier -> bandit -> final weights.

Timing: step(date, net_returns, context) consumes what is known at the close of `date` and returns the
capital weights to hold from that close; they earn the returns of the next day. replay() drives
step() over a history one day at a time, so the adaptation itself is backtested with no lookahead.
Research and paper trading only.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import pandas as pd

from ..utils import held
from .bandit import Allocator, AllocatorConfig, _enforce_caps, _group
from .drift import (CusumDetector, DrawdownGuard, PageHinkley, RealityGap, SharpeDecayMonitor,
                    _deflated_sharpe_prob, _moments_from_sums)
from .lifecycle import Evidence, Gates, State, StrategyRecord, advance
from .regime import LABELS, RegimeConfig, RegimeDetector, RegimeLedger

_MONITORS = {"page_hinkley": PageHinkley, "cusum": CusumDetector, "sharpe_decay": SharpeDecayMonitor,
             "drawdown_guard": DrawdownGuard}
_HOLDING = (State.LIVE.value, State.PROBATION.value)


@dataclass
class ControllerConfig:
    """Controller parameters. Nested configs are plain dicts so the whole thing is JSON-serializable."""

    policy: str = "thompson"
    gross_cap: float = 1.0               # cap on the sum of final weights (long-only capital fractions)
    use_regime: bool = True
    regime_prior_obs: float = 60.0
    initial_state: str = State.INCUBATE.value   # state of a strategy id first seen (context can override)
    min_ref_obs: int = 20                # own observations needed for a fallback drift reference
    ref_se_mult: float = 1.0             # standard errors taken off a reference mean estimated from own returns
    default_pbo: Optional[float] = None  # PBO used when the caller supplies none (None fails the gate)
    ph_delta: float = 0.15
    ph_threshold: float = 20.0
    cusum_k: float = 0.15
    cusum_h: float = 20.0
    sharpe_window: int = 126
    sharpe_min_obs: int = 30
    sharpe_alpha: float = 0.001
    dd_k: float = 2.0
    dd_horizon: int = 252
    allocator: dict = field(default_factory=lambda: asdict(AllocatorConfig()))
    gates: dict = field(default_factory=lambda: asdict(Gates()))
    regime: dict = field(default_factory=lambda: asdict(RegimeConfig()))


@dataclass
class Decision:
    """Output of one step. All Series are indexed by strategy id."""

    date: str
    weights: pd.Series                 # final capital weights to hold from this close
    cash: float                        # 1 - sum(weights)
    regime: str
    allocator_weights: pd.Series
    lifecycle_multiplier: pd.Series
    regime_multiplier: pd.Series
    transitions: list                  # [{date, strategy, from, to, reason}]
    alarms: dict                       # strategy -> [detector names that fired today]
    changes: list                      # human-readable reasons for everything that changed

    def to_dict(self) -> dict:
        return {"date": self.date, "regime": self.regime, "cash": round(self.cash, 6),
                "weights": {k: round(float(v), 6) for k, v in self.weights.items()},
                "transitions": self.transitions, "alarms": self.alarms, "changes": self.changes}


class AdaptiveController:
    """Self-adaptation loop over daily NET strategy returns.

    step() context keys (all optional):
      'regime'       : label in regime.LABELS known at this close. If absent, 'index_return' (plus
                       optional 'index_iv30', 'avg_corr') scalars for the day are appended to an internal
                       history and classified with the causal RegimeDetector. Neither -> 'normal'.
      'backtest'     : {strategy id: {'mean', 'std' (daily net return moments expected from the
                       backtest), 'n_obs', 'dsr_prob', 'pbo', 'skew', 'kurt'}}. mean/std anchor the drift
                       detectors; dsr_prob/n_obs/pbo feed the INCUBATE gate on the FIRST trial only.
                       Without mean/std the reference is frozen from the strategy's own returns observed
                       before the monitors start. That reference is an ESTIMATE from n_ref observations,
                       so its error is accounted for: the mean handed to Page-Hinkley, CUSUM and the
                       drawdown guard is lowered by ref_se_mult standard errors (std / sqrt(n_ref)), and
                       the Sharpe monitor gets backtest_n = n_ref. Without dsr_prob (and always on
                       re-entry after retirement) the controller computes a deflated Sharpe probability
                       from the returns it has observed since (re)incubation. It deflates by
                       max(context 'n_trials', strategies and re-entries tracked) plus the number of
                       times this strategy's gate was already evaluated, and it evaluates the gate only
                       every gates.gate_every observations.
      'n_trials'     : cumulative research trial count (TrialLedger.total). Every parameter set the
                       research ever tried is a trial the promotion gate must deflate by.
      'costs'        : {strategy id: {'modeled', 'realized', 'expected_pnl', 'realized_pnl'}} for the
                       reality-gap ledger.
      'initial_state': {strategy id: state name} for ids seen for the first time (for example to seed
                       an already-live book).

    Final weight = allocator weight * lifecycle multiplier * regime multiplier, then clipped to the
    allocator's per-strategy and per-group caps and to gross_cap (the regime multiplier can exceed 1, so
    the caps are enforced on the FINAL weights, not only inside the allocator). It is never scaled up:
    idle capital stays in cash. The allocator only
    allocates across LIVE and PROBATION strategies but learns from every reported return.

    State is saved as JSON at state_path after every step (atomic replace); a decision log is appended
    as JSON lines at log_path (default: state_path with suffix '.log.jsonl'). A controller constructed
    on an existing state_path resumes from it.
    """

    def __init__(self, state_path: Union[str, os.PathLike], config: Optional[ControllerConfig] = None,
                 log_path: Union[str, os.PathLike, None] = None):
        self.state_path = Path(state_path)
        self.log_path = Path(log_path) if log_path is not None else self.state_path.with_suffix(".log.jsonl")
        self.config = config or ControllerConfig()
        self.records: dict[str, StrategyRecord] = {}
        self.monitors: dict[str, dict[str, Any]] = {}
        self.regime_ledger = RegimeLedger()
        self.reality_gap = RealityGap()
        self.regime_label: str = "normal"
        self.regime_history: dict[str, list] = {"index_return": [], "index_iv30": [], "avg_corr": []}
        self.last_date: Optional[str] = None
        self.last_weights: dict[str, float] = {}
        self._log_buffer: list[str] = []
        if self.state_path.exists():
            self._load(config)
        else:
            self.allocator = Allocator(self.config.policy, AllocatorConfig(**self.config.allocator))
        self.gates = Gates(**self.config.gates)
        self.detector = RegimeDetector(RegimeConfig(**self.config.regime))

    # ------------------------------------------------------------------ persistence
    def to_state(self) -> dict:
        """Full JSON-serializable state."""
        return {"version": 1, "config": asdict(self.config), "last_date": self.last_date,
                "regime_label": self.regime_label, "regime_history": self.regime_history,
                "records": {k: r.to_dict() for k, r in self.records.items()},
                "monitors": {k: {n: m.to_state() for n, m in d.items()} for k, d in self.monitors.items()},
                "allocator": self.allocator.to_state(), "regime_ledger": self.regime_ledger.to_state(),
                "reality_gap": self.reality_gap.to_state(), "last_weights": self.last_weights}

    def _load(self, config: Optional[ControllerConfig]) -> None:
        st = json.loads(self.state_path.read_text())
        if config is None:
            self.config = ControllerConfig(**st["config"])
        self.last_date = st["last_date"]
        self.regime_label = st["regime_label"]
        self.regime_history = st["regime_history"]
        self.records = {k: StrategyRecord.from_dict(v) for k, v in st["records"].items()}
        self.monitors = {k: {n: _MONITORS[n].from_state(m) for n, m in d.items()} for k, d in st["monitors"].items()}
        self.allocator = Allocator.from_state(st["allocator"])
        self.regime_ledger = RegimeLedger.from_state(st["regime_ledger"])
        self.reality_gap = RealityGap.from_state(st["reality_gap"])
        self.last_weights = {k: float(v) for k, v in st["last_weights"].items()}

    def save(self) -> None:
        """Write state atomically and flush buffered decision-log lines."""
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_name(self.state_path.name + ".tmp")
        tmp.write_text(json.dumps(self.to_state(), allow_nan=True))
        os.replace(tmp, self.state_path)
        if self._log_buffer:
            with self.log_path.open("a") as fh:
                fh.write("\n".join(self._log_buffer) + "\n")
            self._log_buffer = []

    # ------------------------------------------------------------------ pieces of a step
    def _regime(self, ctx: dict) -> str:
        if ctx.get("regime") is not None:
            label = str(ctx["regime"])
            if label not in LABELS:
                raise ValueError(f"unknown regime label {label!r}")
            return label
        if ctx.get("index_return") is None:
            return "normal"
        h = self.regime_history
        for k in h:
            v = ctx.get(k)
            h[k].append(float(v) if v is not None and np.isfinite(v) else None)

        def ser(k: str) -> Optional[pd.Series]:
            s = pd.Series(h[k], dtype=float)
            return s if s.notna().any() else None

        return str(self.detector.classify(ser("index_return"), ser("index_iv30"), ser("avg_corr")).iloc[-1])

    @staticmethod
    def _accumulate(rec: StrategyRecord, x: float) -> None:
        s = rec.stats
        s["n"] = s.get("n", 0) + 1
        for p in (1, 2, 3, 4):
            s[f"s{p}"] = s.get(f"s{p}", 0.0) + x ** p

    def _reference(self, rec: StrategyRecord, bt: dict) -> Optional[tuple[float, float]]:
        """(mean, std) of daily net returns the drift detectors compare against. Frozen once set."""
        s = rec.stats
        if "ref_mean" in s:
            return s["ref_mean"], s["ref_std"]
        mean, std = bt.get("mean"), bt.get("std")
        if mean is None or std is None or not (np.isfinite(mean) and np.isfinite(std) and std > 0):
            if s.get("n", 0) < self.config.min_ref_obs:
                return None
            mean, std, _, _ = _moments_from_sums(s["n"], s["s1"], s["s2"], s["s3"], s["s4"])
            if not (np.isfinite(std) and std > 0):
                return None
            s["ref_source"] = "own pre-monitor returns"
            s["ref_n"] = int(s["n"])
            s["ref_sharpe"] = float(mean / std)                    # unshrunk, for the Sharpe monitor
            mean = mean - self.config.ref_se_mult * std / np.sqrt(s["n"])   # lower bound: estimation error
        else:
            s["ref_source"] = "backtest"
            s["ref_n"] = int(bt.get("n_obs", 0) or 0)
            s["ref_sharpe"] = float(mean / std)
        s["ref_mean"], s["ref_std"] = float(mean), float(std)
        return s["ref_mean"], s["ref_std"]

    def _ensure_monitors(self, rec: StrategyRecord, bt: dict) -> None:
        """Create the monitors a state needs once a reference exists: PAPER gets the Sharpe monitor,
        LIVE and PROBATION get all four."""
        if rec.state not in (State.PAPER.value,) + _HOLDING:
            return
        ref = self._reference(rec, bt)
        if ref is None:
            return
        c, (mean, std) = self.config, ref
        mons = self.monitors.setdefault(rec.id, {})
        if "sharpe_decay" not in mons:
            mons["sharpe_decay"] = SharpeDecayMonitor(
                backtest_sharpe=float(rec.stats.get("ref_sharpe", mean / std)),
                backtest_n=int(rec.stats.get("ref_n", 0) or bt.get("n_obs", 0) or 0),
                skew=float(bt.get("skew", 0.0)), kurt=float(bt.get("kurt", 3.0)),
                window=c.sharpe_window, min_obs=c.sharpe_min_obs, alpha=c.sharpe_alpha)
        if rec.state in _HOLDING and "page_hinkley" not in mons:
            mons["page_hinkley"] = PageHinkley(mean=mean, std=std, delta=c.ph_delta, threshold=c.ph_threshold)
            mons["cusum"] = CusumDetector(mean=mean, std=std, k=c.cusum_k, h=c.cusum_h)
            mons["drawdown_guard"] = DrawdownGuard(mean=mean, std=std, k=c.dd_k, horizon=c.dd_horizon)

    def _evidence(self, rec: StrategyRecord, bt: dict, x: float, fired: list[str],
                  research_trials: int = 0) -> Evidence:
        mons = self.monitors.get(rec.id, {})
        dsr, n_obs = float("nan"), 0
        pbo = bt.get("pbo", self.config.default_pbo)
        if rec.state == State.INCUBATE.value:
            if rec.trials == 1 and bt.get("dsr_prob") is not None:
                dsr, n_obs = float(bt["dsr_prob"]), int(bt.get("n_obs", 0))
            else:
                s = rec.stats
                n_obs = int(s.get("n", 0))
                every = max(int(self.gates.gate_every), 1)
                if n_obs >= max(self.gates.min_obs, 3) and (n_obs - self.gates.min_obs) % every == 0:
                    mean, std, skew, kurt = _moments_from_sums(n_obs, s["s1"], s["s2"], s["s3"], s["s4"])
                    if np.isfinite(std) and std > 0:
                        looks = int(s.get("looks", 0))
                        n_trials = max(int(research_trials), sum(r.trials for r in self.records.values())) + looks
                        dsr = _deflated_sharpe_prob(mean / std, n_obs, skew, kurt, n_trials)
                        s["looks"] = looks + 1
        sharpe = mons.get("sharpe_decay")
        dd = mons.get("drawdown_guard")
        return Evidence(dsr_prob=dsr, n_obs=n_obs, pbo=float("nan") if pbo is None else float(pbo),
                        sharpe_alarm=bool(sharpe.alarm) if sharpe is not None else False,
                        cost_ratio=self.reality_gap.cost_ratio(rec.id),
                        drift_alarms=tuple(n for n in fired if n != "drawdown_guard"),
                        drawdown_alarm=bool(dd.alarm) if dd is not None else False, ret=x)

    def _after_transition(self, rec: StrategyRecord, tr: dict) -> None:
        """Reset monitors and running statistics as each transition requires."""
        mons = self.monitors.get(rec.id, {})
        to = tr["to"]
        if to == State.LIVE.value and tr["from"] == State.PAPER.value:
            for m in mons.values():
                m.reset()
        elif to in _HOLDING:  # LIVE <-> PROBATION: fresh drift tests, drawdown keeps its history
            for name, m in mons.items():
                if name != "drawdown_guard":
                    m.reset()
                elif to == State.PROBATION.value:
                    m.rearm()   # the breach that caused the probation must not fire again tomorrow
        elif to == State.RETIRED.value:
            self.monitors.pop(rec.id, None)
        elif to == State.INCUBATE.value:  # re-entry: evidence AND the drift reference start from zero
            for k in ("n", "s1", "s2", "s3", "s4", "ref_mean", "ref_std", "ref_source", "ref_n", "ref_sharpe",
                      "probation_n", "probation_sum"):
                rec.stats.pop(k, None)

    # ------------------------------------------------------------------ step
    def step(self, date, net_returns: pd.Series, context: Optional[dict] = None, persist: bool = True) -> Decision:
        """Run one day of adaptation. See the class docstring for context keys.

        net_returns: Series by strategy id of the NET returns realized on `date` (NaN = not reported).
        Dates must be strictly increasing across calls. Returns the Decision for this close.
        """
        ctx = context or {}
        ds = str(pd.Timestamp(date).date())
        if self.last_date is not None and ds <= self.last_date:
            raise ValueError(f"step dates must increase: got {ds} after {self.last_date}")
        r = pd.Series(net_returns, dtype=float)
        r.index = r.index.map(str)
        backtests: dict = ctx.get("backtest") or {}
        changes: list[dict] = []

        init = ctx.get("initial_state") or {}
        for sid in r.index:
            if sid not in self.records:
                st = State(init.get(sid, self.config.initial_state)).value
                self.records[sid] = StrategyRecord(id=sid, state=st, since=ds,
                                                   capital_multiplier=self.gates.multiplier(st))
                changes.append({"strategy": sid, "change": "registered", "reason": f"first seen, state {st}"})

        # 1. regime: today's returns belong to the label known when their positions were set
        prev_label = self.regime_label
        self.regime_ledger.update(prev_label if self.last_date is not None else None, r)
        self.regime_label = self._regime(ctx)
        if self.regime_label != prev_label:
            changes.append({"change": "regime", "from": prev_label, "to": self.regime_label,
                            "reason": "regime label changed (stress score crossed a threshold or caller supplied a new label)"})

        # 2. reality gap, then drift monitors
        for sid, c in (ctx.get("costs") or {}).items():
            self.reality_gap.record(str(sid), c.get("modeled", np.nan), c.get("realized", np.nan),
                                    c.get("expected_pnl", np.nan), c.get("realized_pnl", np.nan))
        alarms: dict[str, list[str]] = {}
        for sid in sorted(self.records):
            rec = self.records[sid]
            x = float(r.get(sid, np.nan))
            bt = backtests.get(sid) or {}
            fired: list[str] = []
            if np.isfinite(x):
                if rec.state == State.INCUBATE.value or "ref_mean" not in rec.stats:
                    self._accumulate(rec, x)
                self._ensure_monitors(rec, bt)
                for name, m in self.monitors.get(sid, {}).items():
                    was = bool(m.alarm)
                    now = bool(m.update(x))
                    if rec.state in _HOLDING and now and (not was or name == "drawdown_guard"):
                        fired.append(name)
            if fired:
                alarms[sid] = fired

            # 3. lifecycle
            tr = advance(rec, ds, self._evidence(rec, bt, x, fired, int(ctx.get("n_trials") or 0)), self.gates)
            if tr is not None:
                self._after_transition(rec, tr)
                self._ensure_monitors(rec, bt)
                changes.append({"strategy": sid, "change": "lifecycle", "from": tr["from"], "to": tr["to"],
                                "reason": tr["reason"]})
        transitions = [{"date": ds, "strategy": c["strategy"], "from": c["from"], "to": c["to"],
                        "reason": c["reason"]} for c in changes if c.get("change") == "lifecycle"]

        # 4. multipliers
        ids = sorted(self.records)
        life = pd.Series({sid: self.records[sid].capital_multiplier for sid in ids}, dtype=float)
        reg = pd.Series(1.0, index=ids)
        if self.config.use_regime and ids:
            mult = self.regime_ledger.multipliers(self.regime_label, self.config.regime_prior_obs)
            reg = pd.Series({sid: mult.get(sid, 1.0) for sid in ids}, dtype=float)

        # 5. allocator
        eligible = [sid for sid in ids if self.records[sid].state in _HOLDING]
        alloc = self.allocator.update(ds, r, eligible=eligible).reindex(ids).fillna(0.0)

        # 6. final weights
        final = alloc * life * reg
        gross = float(final.sum())
        if ids:   # caps apply to the FINAL weights: the regime multiplier can push past the allocator's caps
            ac = self.allocator.config
            total = self.config.gross_cap if self.config.gross_cap > 0 else float("inf")
            capped = _enforce_caps(final.to_numpy(dtype=float), np.array([_group(i) for i in ids]),
                                   ac.max_weight, ac.max_group_weight, total, redistribute=False)
            final = pd.Series(capped, index=ids)
        for sid in ids:
            old, new = self.last_weights.get(sid, 0.0), float(final[sid])
            if abs(new - old) > 1e-6:
                changes.append({"strategy": sid, "change": "weight", "from": round(old, 6), "to": round(new, 6),
                                "reason": f"allocator {alloc[sid]:.4f} x lifecycle {life[sid]:.2f} "
                                          f"({self.records[sid].state}) x regime {reg[sid]:.2f} ({self.regime_label})"
                                          + (", clipped to the weight caps" if float(final.sum()) < gross - 1e-9 else "")})
        self.last_weights = {sid: float(final[sid]) for sid in ids}
        self.last_date = ds

        dec = Decision(date=ds, weights=final.rename("weight"), cash=1.0 - float(final.sum()),
                       regime=self.regime_label, allocator_weights=alloc, lifecycle_multiplier=life,
                       regime_multiplier=reg, transitions=transitions, alarms=alarms, changes=changes)
        self._log_buffer.append(json.dumps(dec.to_dict()))
        if persist:
            self.save()
        return dec

    # ------------------------------------------------------------------ replay
    def replay(self, net_returns: pd.DataFrame, context: Optional[dict] = None) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Backtest the adaptation: run step() over every row of net_returns (date x strategy id).

        context: 'backtest' and 'initial_state' as in step() (static, pre-sample evidence); 'regime' a
        Series of labels by date, or 'index_returns' (plus optional 'index_iv30', 'avg_corr') Series from
        which labels are computed with the causal RegimeDetector; 'costs' a dict with 'modeled' and
        'realized' DataFrames (date x strategy).

        Returns (weights, transitions). weights[t] are decided at close t; apply them to the returns of
        t+1 (see portfolio_returns). transitions has columns date, strategy, from, to, reason.
        State and the decision log are written once at the end.
        """
        ctx = dict(context or {})
        labels = ctx.pop("regime", None)
        idx_ret = ctx.pop("index_returns", None)
        iv, corr = ctx.pop("index_iv30", None), ctx.pop("avg_corr", None)
        costs = ctx.pop("costs", None)
        if labels is None and idx_ret is not None:
            labels = self.detector.classify(idx_ret, iv, corr)
        if labels is not None:
            labels = labels.reindex(net_returns.index)
        rows: list[pd.Series] = []
        trans: list[dict] = []
        for i, (date, row) in enumerate(net_returns.iterrows()):
            day = dict(ctx)
            if labels is not None and isinstance(labels.iloc[i], str):
                day["regime"] = labels.iloc[i]
            if costs is not None and date in costs["modeled"].index:
                m, re_ = costs["modeled"].loc[date], costs["realized"].loc[date]
                day["costs"] = {sid: {"modeled": m[sid], "realized": re_.get(sid, np.nan)} for sid in m.index}
            dec = self.step(date, row, day, persist=False)
            rows.append(dec.weights)
            trans.extend(dec.transitions)
        self.save()
        weights = pd.DataFrame(rows, index=net_returns.index).reindex(columns=sorted(self.records)).fillna(0.0)
        return weights, pd.DataFrame(trans, columns=["date", "strategy", "from", "to", "reason"])


def portfolio_returns(weights: pd.DataFrame, net_returns: pd.DataFrame) -> pd.Series:
    """Daily return of the adaptive book: weights decided at close t earn the returns of t+1."""
    w = held(weights.reindex(columns=net_returns.columns).fillna(0.0)).fillna(0.0)
    return (w * net_returns.fillna(0.0)).sum(axis=1)
