"""Drift detection on daily NET strategy returns, plus the reality-gap ledger.

All detectors are online: update(x) consumes the return realized on one day and returns the alarm
state known at that close. Nothing here looks ahead. Returns are fractions of allocated capital per day.

The module also hosts the private statistics helpers (per-period Sharpe, Probabilistic Sharpe with
skew and kurtosis correction, expected maximum Sharpe of n trials, deflated Sharpe probability) that
the rest of the adapt layer imports, so the layer has no dependency on the measurement package.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy.stats import norm

_EULER_GAMMA = 0.5772156649015329


# --------------------------------------------------------------------------------------------------
# private statistics helpers (_stats)
# --------------------------------------------------------------------------------------------------
def _sharpe(x: Any) -> float:
    """Per-period (not annualized) Sharpe: mean / sample std (ddof=1). NaN if undefined."""
    a = np.asarray(x, dtype=float)
    a = a[np.isfinite(a)]
    if a.size < 2:
        return float("nan")
    s = a.std(ddof=1)
    return float(a.mean() / s) if s > 0 else float("nan")


def _moments_from_sums(n: float, s1: float, s2: float, s3: float, s4: float) -> tuple[float, float, float, float]:
    """(mean, std ddof=1, skewness, kurtosis non-excess) from raw power sums. NaN where undefined."""
    nan = float("nan")
    if n < 2:
        return nan, nan, nan, nan
    m = s1 / n
    m2 = max(s2 / n - m * m, 0.0)
    if m2 <= 0:
        return m, 0.0, nan, nan
    m3 = s3 / n - 3 * m * s2 / n + 2 * m ** 3
    m4 = s4 / n - 4 * m * s3 / n + 6 * m * m * s2 / n - 3 * m ** 4
    std = math.sqrt(m2 * n / (n - 1))
    return m, std, m3 / m2 ** 1.5, m4 / m2 ** 2


def _sharpe_var(sr: float, n: float, skew: float = 0.0, kurt: float = 3.0) -> float:
    """Variance of the per-period Sharpe estimator (Mertens 2002, as used by Bailey and Lopez de Prado):
    (1 - skew * SR + (kurt - 1) / 4 * SR^2) / (n - 1), kurt = non-excess kurtosis."""
    if not np.isfinite(skew):
        skew = 0.0
    if not np.isfinite(kurt):
        kurt = 3.0
    v = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr
    return max(v, 1e-12) / max(n - 1.0, 1.0)


def _psr(sr: float, n: float, skew: float = 0.0, kurt: float = 3.0, sr_benchmark: float = 0.0) -> float:
    """Probabilistic Sharpe Ratio: P(true per-period SR > sr_benchmark) given the estimate sr over n obs."""
    if not np.isfinite(sr) or n < 2:
        return float("nan")
    return float(norm.cdf((sr - sr_benchmark) / math.sqrt(_sharpe_var(sr, n, skew, kurt))))


def _expected_max_sharpe(n_trials: float, sr_std: float) -> float:
    """Expected maximum of n_trials independent Sharpe estimates with true SR 0 and cross-trial std sr_std
    (Bailey and Lopez de Prado 2014): sr_std * ((1 - g) * Z(1 - 1/N) + g * Z(1 - 1/(N e))), g = Euler gamma.
    Returns 0 for a single trial."""
    if n_trials <= 1 or not np.isfinite(sr_std):
        return 0.0
    n_trials = float(n_trials)
    a = norm.ppf(1.0 - 1.0 / n_trials)
    b = norm.ppf(1.0 - 1.0 / (n_trials * math.e))
    return float(sr_std * ((1.0 - _EULER_GAMMA) * a + _EULER_GAMMA * b))


def _deflated_sharpe_prob(sr: float, n: float, skew: float = 0.0, kurt: float = 3.0, n_trials: float = 1.0,
                          sr_std: Optional[float] = None) -> float:
    """Deflated Sharpe probability: PSR against the expected max Sharpe of n_trials.

    Approximation: when the cross-trial Sharpe std is not supplied it is set to the null sampling std
    sqrt(1 / (n - 1)), which assumes independent trials of equal length with true Sharpe 0.
    """
    if not np.isfinite(sr) or n < 2:
        return float("nan")
    if sr_std is None:
        sr_std = math.sqrt(1.0 / (n - 1.0))
    return _psr(sr, n, skew, kurt, _expected_max_sharpe(n_trials, sr_std))


@lru_cache(maxsize=512)
def _expected_mdd_units(sharpe_milli: int, horizon: int, n_paths: int = 2000, seed: int = 0) -> float:
    """E[max drawdown] / sigma for i.i.d. Gaussian daily returns with per-period Sharpe sharpe_milli / 1000
    over `horizon` days, drawdown measured on the additive cumulative return. Seeded Monte Carlo
    (standard error about 1 to 2 percent with 2000 paths), cached."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_paths, horizon)) + sharpe_milli / 1000.0
    cum = np.cumsum(z, axis=1)
    peak = np.maximum(np.maximum.accumulate(cum, axis=1), 0.0)
    return float((peak - cum).max(axis=1).mean())


def expected_max_drawdown(mean: float, std: float, horizon: int = 252) -> float:
    """Backtest-implied expected max drawdown (return units, additive) over `horizon` days for i.i.d.
    Gaussian daily returns with the given mean and std. Approximation: ignores fat tails and
    autocorrelation, both of which make real drawdowns larger."""
    if not (np.isfinite(mean) and np.isfinite(std)) or std <= 0:
        return float("nan")
    s = float(np.clip(mean / std, -0.5, 1.0))
    return std * _expected_mdd_units(int(round(s * 1000)), int(horizon))


# --------------------------------------------------------------------------------------------------
# detectors
# --------------------------------------------------------------------------------------------------
class _Stateful:
    """JSON round trip for the dataclass detectors."""

    def to_state(self) -> dict:
        return asdict(self)  # type: ignore[call-overload]

    @classmethod
    def from_state(cls, state: dict):
        return cls(**state)


@dataclass
class PageHinkley(_Stateful):
    """Page-Hinkley test for a DOWNWARD mean shift in standardized net returns.

    z_t = (x_t - mean) / std with mean, std the expected (backtest) daily moments, so z has mean 0 and
    unit variance if live matches the backtest. The reference level is the running mean of z shrunk
    toward the backtest value 0 with `prior_obs` pseudo observations (classic Page-Hinkley uses the raw
    running mean; the shrinkage anchors it to the backtest):
        ref_t = sum(z) / (prior_obs + t)
        m_t   = m_{t-1} + z_t - ref_t + delta,   M_t = max(M_{t-1}, m_t)
        alarm when M_t - m_t > threshold
    delta and threshold are in units of backtest daily std. With delta=0.15, threshold=20 the in-control
    average run length is roughly 12,000 days (Siegmund approximation for the equivalent CUSUM; in
    simulation about 11 percent of 1500-day in-control Gaussian paths alarm), and a drop of 0.5 std in
    the mean is detected after about 60 days. The alarm latches until reset().
    """

    mean: float = 0.0
    std: float = 1.0
    delta: float = 0.15
    threshold: float = 20.0
    prior_obs: float = 250.0
    min_obs: int = 10
    n: int = 0
    z_sum: float = 0.0
    cum: float = 0.0
    cum_max: float = 0.0
    alarm: bool = False

    @property
    def statistic(self) -> float:
        return self.cum_max - self.cum

    def update(self, x: float) -> bool:
        if not np.isfinite(x) or not self.std > 0:
            return self.alarm
        z = (float(x) - self.mean) / self.std
        self.n += 1
        self.z_sum += z
        self.cum += z - self.z_sum / (self.prior_obs + self.n) + self.delta
        self.cum_max = max(self.cum_max, self.cum)
        if self.n >= self.min_obs and self.statistic > self.threshold:
            self.alarm = True
        return self.alarm

    def reset(self) -> None:
        self.n, self.z_sum, self.cum, self.cum_max, self.alarm = 0, 0.0, 0.0, 0.0, False


@dataclass
class CusumDetector(_Stateful):
    """One-sided tabular CUSUM for a DOWNWARD mean shift against the fixed backtest mean.

    z_t = (x_t - mean) / std;  g_t = max(0, g_{t-1} - z_t - k);  alarm when g_t > h.
    k (slack) and h (decision interval) are in units of backtest daily std. k = half the smallest shift
    worth detecting. The alarm latches until reset().
    """

    mean: float = 0.0
    std: float = 1.0
    k: float = 0.15
    h: float = 20.0
    n: int = 0
    g: float = 0.0
    alarm: bool = False

    @property
    def statistic(self) -> float:
        return self.g

    def update(self, x: float) -> bool:
        if not np.isfinite(x) or not self.std > 0:
            return self.alarm
        z = (float(x) - self.mean) / self.std
        self.n += 1
        self.g = max(0.0, self.g - z - self.k)
        if self.g > self.h:
            self.alarm = True
        return self.alarm

    def reset(self) -> None:
        self.n, self.g, self.alarm = 0, 0.0, False


@dataclass
class SharpeDecayMonitor(_Stateful):
    """Live rolling Sharpe against the backtest Sharpe, with a probabilistic test.

    p_value = P(rolling live Sharpe <= observed | live returns come from the backtest distribution)
            = Phi((SR_live - SR_bt) / se),  se^2 = V / (n - 1) + V / (backtest_n - 1),
            V = 1 - skew * SR_bt + (kurt - 1) / 4 * SR_bt^2   (Sharpe values are per period).
    The second variance term (estimation error of the backtest Sharpe) is dropped when backtest_n is 0.
    Alarm (not latched) while p_value < alpha. The test is repeated daily on overlapping windows, so
    the realized false alarm rate is many times alpha; the default alpha is strict for that reason.
    Measured false alarm rates (share of 1500-day in-control Gaussian paths with at least one alarm,
    true daily Sharpe 0.1) are in the README: 13 to 15 percent when the reference Sharpe is known
    exactly (backtest_n = 0), about 7 percent when backtest_n carries the size (290) of the
    sample the reference was estimated from. Always pass backtest_n when the reference is an estimate:
    with backtest_n = 0 the reference is treated as exact. Normal approximation to the Sharpe estimator.
    """

    backtest_sharpe: float = 0.0
    backtest_n: int = 0
    skew: float = 0.0
    kurt: float = 3.0
    window: int = 126
    min_obs: int = 30
    alpha: float = 0.001
    buf: list = field(default_factory=list)
    p_value: float = 1.0
    live_sharpe: float = float("nan")
    alarm: bool = False

    def probability(self) -> float:
        """Probability that a sample from the backtest distribution shows a Sharpe this low or lower."""
        return self.p_value

    def update(self, x: float) -> bool:
        if not np.isfinite(x):
            return self.alarm
        self.buf.append(float(x))
        if len(self.buf) > self.window:
            del self.buf[: len(self.buf) - self.window]
        n = len(self.buf)
        if n < self.min_obs:
            self.p_value, self.alarm = 1.0, False
            return self.alarm
        sr = _sharpe(self.buf)
        if not np.isfinite(sr):
            self.p_value, self.alarm = 1.0, False
            return self.alarm
        var = _sharpe_var(self.backtest_sharpe, n, self.skew, self.kurt)
        if self.backtest_n and self.backtest_n > 1:
            var += _sharpe_var(self.backtest_sharpe, self.backtest_n, self.skew, self.kurt)
        self.live_sharpe = sr
        self.p_value = float(norm.cdf((sr - self.backtest_sharpe) / math.sqrt(var)))
        self.alarm = bool(self.p_value < self.alpha)
        return self.alarm

    def reset(self) -> None:
        self.buf, self.p_value, self.live_sharpe, self.alarm = [], 1.0, float("nan"), False


@dataclass
class DrawdownGuard(_Stateful):
    """Kill switch: alarm when the live drawdown exceeds k times the backtest-implied expected max drawdown.

    Drawdown is measured on the additive cumulative net return (fraction of allocated capital).
    The expected max drawdown comes from expected_max_drawdown(mean, std, T) with
    T = max(horizon, days observed rounded up to a multiple of 63), so the limit widens as the
    track record lengthens (a longer life is expected to contain a deeper drawdown). The alarm latches.

    rearm() (called when the strategy is moved to probation) clears the latch and raises the trigger to
    `rearm_mult` times the larger of the current drawdown and the limit, so the SAME breach cannot fire
    again on the next step: only a drawdown that keeps deepening does. The raised trigger is dropped as
    soon as the drawdown is back inside the ordinary limit.
    """

    mean: float = 0.0
    std: float = 1.0
    k: float = 2.0
    horizon: int = 252
    max_horizon: int = 2520
    n: int = 0
    cum: float = 0.0
    peak: float = 0.0
    alarm: bool = False
    rearm_mult: float = 1.25
    rearm_level: float = 0.0

    @property
    def limit(self) -> float:
        t = min(max(self.horizon, 63 * math.ceil(self.n / 63)), max(self.horizon, self.max_horizon))
        return self.k * expected_max_drawdown(self.mean, self.std, t)

    @property
    def drawdown(self) -> float:
        return self.peak - self.cum

    def update(self, x: float) -> bool:
        if not np.isfinite(x):
            return self.alarm
        self.n += 1
        self.cum += float(x)
        self.peak = max(self.peak, self.cum)
        lim = self.limit
        if np.isfinite(lim):
            if self.drawdown <= lim:
                self.rearm_level = 0.0
            if self.drawdown > max(lim, self.rearm_level):
                self.alarm = True
        return self.alarm

    def rearm(self) -> None:
        """Clear the latch after the alarm was acted on; a new alarm needs a further deepening."""
        lim = self.limit
        base = max(self.drawdown, lim) if np.isfinite(lim) else self.drawdown
        self.rearm_level = self.rearm_mult * base
        self.alarm = False

    def reset(self) -> None:
        self.n, self.cum, self.peak, self.alarm, self.rearm_level = 0, 0.0, 0.0, False, 0.0


# --------------------------------------------------------------------------------------------------
# reality gap
# --------------------------------------------------------------------------------------------------
class RealityGap:
    """Ledger of realized vs modeled trading costs and realized vs expected PnL, per strategy.

    Records are exponentially weighted (halflife in records) so the ratios track current conditions.
    Units are whatever the caller uses consistently (fraction of capital or currency).
    cost_ratio = shrunk(realized cost / modeled cost): the raw ratio is shrunk toward 1 with
    `prior_obs` pseudo records, ratio = (n_eff * raw + prior_obs) / (n_eff + prior_obs).
    cost_multiplier() is that ratio clipped to [floor, cap]; the cost model multiplies its estimates by it.
    """

    _KEYS = ("n", "modeled", "realized", "exp_pnl", "real_pnl", "n_pnl")

    def __init__(self, halflife: float = 60.0, prior_obs: float = 20.0, floor: float = 0.5, cap: float = 3.0):
        self.halflife = float(halflife)
        self.prior_obs = float(prior_obs)
        self.floor = float(floor)
        self.cap = float(cap)
        self._s: dict[str, dict[str, float]] = {}

    def record(self, strategy: str, modeled_cost: float, realized_cost: float,
               expected_pnl: float = float("nan"), realized_pnl: float = float("nan")) -> None:
        """Add one observation (one day or one fill batch). Non-finite cost pairs are ignored."""
        s = self._s.setdefault(str(strategy), dict.fromkeys(self._KEYS, 0.0))
        g = 0.5 ** (1.0 / self.halflife)
        if np.isfinite(modeled_cost) and np.isfinite(realized_cost):
            s["n"] = g * s["n"] + 1.0
            s["modeled"] = g * s["modeled"] + float(modeled_cost)
            s["realized"] = g * s["realized"] + float(realized_cost)
        if np.isfinite(expected_pnl) and np.isfinite(realized_pnl):
            s["n_pnl"] = g * s["n_pnl"] + 1.0
            s["exp_pnl"] = g * s["exp_pnl"] + float(expected_pnl)
            s["real_pnl"] = g * s["real_pnl"] + float(realized_pnl)

    def _agg(self, strategy: Optional[str]) -> dict[str, float]:
        if strategy is not None:
            return self._s.get(str(strategy), dict.fromkeys(self._KEYS, 0.0))
        return {k: float(sum(s[k] for s in self._s.values())) for k in self._KEYS}

    def cost_ratio(self, strategy: Optional[str] = None) -> float:
        """Shrunk realized / modeled cost. 1.0 with no evidence. strategy=None pools all strategies."""
        a = self._agg(strategy)
        if a["n"] <= 0 or a["modeled"] <= 0:
            return 1.0
        raw = a["realized"] / a["modeled"]
        return float((a["n"] * raw + self.prior_obs) / (a["n"] + self.prior_obs))

    def cost_multiplier(self, strategy: Optional[str] = None) -> float:
        """cost_ratio clipped to [floor, cap], for direct use by the cost model."""
        return float(np.clip(self.cost_ratio(strategy), self.floor, self.cap))

    def pnl_ratio(self, strategy: Optional[str] = None) -> float:
        """Realized / expected PnL (EW sums). NaN when expected PnL is not positive."""
        a = self._agg(strategy)
        return float(a["real_pnl"] / a["exp_pnl"]) if a["exp_pnl"] > 0 else float("nan")

    def pnl_gap(self, strategy: Optional[str] = None) -> float:
        """EW mean of (realized - expected) PnL per record. 0.0 with no evidence."""
        a = self._agg(strategy)
        return float((a["real_pnl"] - a["exp_pnl"]) / a["n_pnl"]) if a["n_pnl"] > 0 else 0.0

    def summary(self) -> pd.DataFrame:
        """One row per strategy: n_eff, cost_ratio, cost_multiplier, pnl_ratio, pnl_gap."""
        rows = {k: {"n_eff": s["n"], "cost_ratio": self.cost_ratio(k), "cost_multiplier": self.cost_multiplier(k),
                    "pnl_ratio": self.pnl_ratio(k), "pnl_gap": self.pnl_gap(k)} for k, s in sorted(self._s.items())}
        return pd.DataFrame.from_dict(rows, orient="index",
                                      columns=["n_eff", "cost_ratio", "cost_multiplier", "pnl_ratio", "pnl_gap"])

    def to_state(self) -> dict:
        return {"halflife": self.halflife, "prior_obs": self.prior_obs, "floor": self.floor, "cap": self.cap,
                "sums": {k: dict(v) for k, v in self._s.items()}}

    @classmethod
    def from_state(cls, state: dict) -> "RealityGap":
        out = cls(state["halflife"], state["prior_obs"], state["floor"], state["cap"])
        out._s = {k: {kk: float(vv) for kk, vv in v.items()} for k, v in state.get("sums", {}).items()}
        return out
