"""Strategy lifecycle: INCUBATE -> PAPER -> LIVE -> PROBATION -> RETIRED, with explicit gates.

advance() is called once per trading day per strategy with the evidence known at that close. It
mutates the record and returns the transition (or None). Evidence is supplied by the caller: this
module holds no statistics of its own, only the rules.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Optional


class State(str, Enum):
    INCUBATE = "INCUBATE"    # research only, no capital
    PAPER = "PAPER"          # paper traded, no capital
    LIVE = "LIVE"            # full capital multiplier
    PROBATION = "PROBATION"  # reduced capital after a drift alarm
    RETIRED = "RETIRED"      # no capital, cooling down


@dataclass(frozen=True)
class Gates:
    """Promotion and demotion gates. Every threshold is explicit here.

    INCUBATE -> PAPER     : dsr_prob >= min_dsr_prob AND n_obs >= min_obs AND pbo <= max_pbo
                            (a missing or NaN input fails the gate). When the controller computes the
                            deflated Sharpe itself it looks only every gate_every observations and
                            counts every look as one more trial, so daily retesting cannot buy a pass.
    PAPER -> LIVE         : days in PAPER >= min_paper_days AND the Sharpe monitor is not alarming
                            AND reality-gap cost ratio <= max_cost_ratio.
    LIVE -> PROBATION     : any drift alarm or the drawdown guard (capital multiplier probation_multiplier).
    LIVE -> RETIRED       : an alarm that brings lifetime alarms to max_lifetime_alarms (repeat offender).
    PROBATION -> LIVE     : probation_clean_days days without a new alarm AND positive mean net return
                            over the probation.
    PROBATION -> RETIRED  : a second (new) drift alarm, a NEW drawdown-guard breach (the guard is
                            re-armed on entry to probation, so the breach that caused the probation
                            does not count again), or max_probation_days elapsed without earning
                            reinstatement.
    RETIRED -> INCUBATE   : after cooldown_days; the record's trial count increases by one, so the
                            re-entry is deflated as a new trial.
    """

    min_dsr_prob: float = 0.90
    min_obs: int = 250
    gate_every: int = 21
    max_pbo: float = 0.35
    min_paper_days: int = 40
    max_cost_ratio: float = 1.5
    probation_multiplier: float = 0.25
    probation_clean_days: int = 20
    max_probation_days: int = 120
    max_lifetime_alarms: int = 4
    cooldown_days: int = 120

    def multiplier(self, state: str) -> float:
        """Capital multiplier of a lifecycle state."""
        s = State(state)
        if s is State.LIVE:
            return 1.0
        if s is State.PROBATION:
            return self.probation_multiplier
        return 0.0


@dataclass
class Evidence:
    """Inputs to the gates for one strategy on one day, all known at that close."""

    dsr_prob: float = float("nan")         # OOS deflated Sharpe probability
    n_obs: int = 0                         # OOS observations behind dsr_prob
    pbo: float = float("nan")              # probability of backtest overfitting
    sharpe_alarm: bool = False             # SharpeDecayMonitor currently alarming
    cost_ratio: float = 1.0                # RealityGap.cost_ratio
    drift_alarms: tuple[str, ...] = ()     # names of drift detectors that fired today
    drawdown_alarm: bool = False           # DrawdownGuard alarm
    ret: float = float("nan")              # today's net return (used for the probation mean)


@dataclass
class StrategyRecord:
    """Lifecycle record of one strategy id ('pattern|key' or 'pattern')."""

    id: str
    state: str = State.INCUBATE.value
    since: str = ""                                   # ISO date of entry into the current state
    stats: dict = field(default_factory=dict)         # free-form running statistics
    alarms: int = 0                                   # drift alarms in the current life
    capital_multiplier: float = 0.0
    history: list = field(default_factory=list)       # transitions: {date, from, to, reason}
    trials: int = 1                                   # times this id entered INCUBATE
    days_in_state: int = 0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "StrategyRecord":
        return cls(**d)


def _move(rec: StrategyRecord, date: str, to: State, reason: str, gates: Gates) -> dict:
    tr = {"date": date, "strategy": rec.id, "from": rec.state, "to": to.value, "reason": reason}
    rec.history.append({k: tr[k] for k in ("date", "from", "to", "reason")})
    rec.state, rec.since, rec.days_in_state = to.value, date, 0
    rec.capital_multiplier = gates.multiplier(to.value)
    return tr


def advance(rec: StrategyRecord, date: str, ev: Evidence, gates: Optional[Gates] = None) -> Optional[dict]:
    """Apply one day of evidence. Returns {date, strategy, from, to, reason} on a transition, else None.

    At most one transition per call. `date` is an ISO date string.
    """
    g = gates or Gates()
    if not rec.since:
        rec.since = date
    rec.days_in_state += 1
    rec.capital_multiplier = g.multiplier(rec.state)
    state = State(rec.state)
    alarm_names = tuple(ev.drift_alarms) + (("drawdown_guard",) if ev.drawdown_alarm else ())

    if state is State.INCUBATE:
        ok = (math.isfinite(ev.dsr_prob) and ev.dsr_prob >= g.min_dsr_prob and ev.n_obs >= g.min_obs
              and math.isfinite(ev.pbo) and ev.pbo <= g.max_pbo)
        if ok:
            return _move(rec, date, State.PAPER,
                         f"DSR prob {ev.dsr_prob:.3f} >= {g.min_dsr_prob}, n_obs {ev.n_obs} >= {g.min_obs}, "
                         f"PBO {ev.pbo:.2f} <= {g.max_pbo} (trial {rec.trials})", g)
        return None

    if state is State.PAPER:
        if (rec.days_in_state >= g.min_paper_days and not ev.sharpe_alarm
                and math.isfinite(ev.cost_ratio) and ev.cost_ratio <= g.max_cost_ratio):
            return _move(rec, date, State.LIVE,
                         f"{rec.days_in_state} paper days >= {g.min_paper_days}, Sharpe monitor quiet, "
                         f"cost ratio {ev.cost_ratio:.2f} <= {g.max_cost_ratio}", g)
        return None

    if state is State.LIVE:
        if alarm_names:
            rec.alarms += 1
            names = ", ".join(alarm_names)
            if rec.alarms >= g.max_lifetime_alarms:
                return _move(rec, date, State.RETIRED,
                             f"alarm ({names}); lifetime alarms {rec.alarms} >= {g.max_lifetime_alarms}", g)
            rec.stats["probation_n"], rec.stats["probation_sum"] = 0, 0.0
            return _move(rec, date, State.PROBATION,
                         f"drift alarm ({names}); capital cut to {g.probation_multiplier:.2f}", g)
        return None

    if state is State.PROBATION:
        if ev.drawdown_alarm:
            rec.alarms += 1
            return _move(rec, date, State.RETIRED, "drawdown guard breached in probation", g)
        if ev.drift_alarms:
            rec.alarms += 1
            return _move(rec, date, State.RETIRED,
                         f"second drift alarm in probation ({', '.join(ev.drift_alarms)})", g)
        if math.isfinite(ev.ret):
            rec.stats["probation_n"] = rec.stats.get("probation_n", 0) + 1
            rec.stats["probation_sum"] = rec.stats.get("probation_sum", 0.0) + float(ev.ret)
        n = rec.stats.get("probation_n", 0)
        mean = rec.stats.get("probation_sum", 0.0) / n if n else float("nan")
        if rec.days_in_state >= g.probation_clean_days and n > 0 and mean > 0:
            return _move(rec, date, State.LIVE,
                         f"{rec.days_in_state} clean days >= {g.probation_clean_days}, "
                         f"probation mean {mean:.2e} > 0", g)
        if rec.days_in_state >= g.max_probation_days:
            return _move(rec, date, State.RETIRED,
                         f"{rec.days_in_state} probation days without a positive mean", g)
        return None

    # RETIRED
    if rec.days_in_state >= g.cooldown_days:
        rec.trials += 1
        rec.alarms = 0
        return _move(rec, date, State.INCUBATE,
                     f"cooldown of {g.cooldown_days} days served; re-enters as trial {rec.trials}", g)
    return None
