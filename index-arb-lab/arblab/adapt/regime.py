"""Causal market-regime classification and regime-conditional strategy statistics.

Everything at row t uses data up to and including the close of t (expanding ranks and quantiles,
exponentially weighted and trailing windows). Truncating the input never changes earlier labels.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Union

import numpy as np
import pandas as pd

from ..utils import ewm_vol

LABELS: tuple[str, ...] = ("calm", "normal", "stressed", "crisis")
ALL = "all"  # pseudo regime holding the unconditional statistics


@dataclass(frozen=True)
class RegimeConfig:
    """Parameters of the detector. The q_* levels are compared with the stress score in [0, 1]:
    score = level + w_vov * (vov_pct - 0.5) + w_trend * (down_trend_pct - 0.5), where level is the
    weighted mean (w_vol, w_iv, w_corr, renormalized over what is available) of expanding percentile
    ranks of realized vol, implied vol and correlation."""

    vol_halflife: int = 20        # days, EW realized vol of index returns
    vov_window: int = 20          # days, std of daily log changes of the EW vol (vol of vol)
    trend_window: int = 60        # days, trailing t-statistic of the mean index return
    min_history: int = 60         # days before any label other than 'normal' is issued
    q_calm: float = 0.30          # score at or below this level -> calm
    q_stressed: float = 0.75      # score above this level -> stressed
    q_crisis: float = 0.92        # score above this level -> crisis
    min_dwell: int = 5            # days a state must be held before a move to a LOWER severity
    fast_escalation: bool = True  # moves to higher severity ignore the dwell (risk first)
    w_vol: float = 0.60           # level weights
    w_iv: float = 0.25
    w_corr: float = 0.15
    w_vov: float = 0.04           # tilt amplitudes: each moves the score by at most +-w/2
    w_trend: float = 0.08

def _expanding_pct(x: pd.Series, min_periods: int) -> pd.Series:
    """Percentile rank in (0, 1] of x[t] within x[0..t] (inclusive). Causal."""
    return x.expanding(min_periods=min_periods).rank(pct=True)


class RegimeDetector:
    """Causal classifier of market state into {'calm', 'normal', 'stressed', 'crisis'}.

    Stress score = level + tilt. level = weighted mean of the expanding percentile ranks of EW realized
    vol, index implied vol (optional) and average pairwise correlation (optional). tilt adds a small
    amount for high vol of vol and for a negative trailing trend t-statistic (see RegimeConfig).
    Every feature is a rank against its own history up to that day, so regimes are RELATIVE to what
    has been seen so far (the first high-vol episode of a short history can be labelled crisis).
    Hysteresis enforces a minimum dwell before any move to a lower severity.
    """

    def __init__(self, config: Optional[RegimeConfig] = None):
        self.config = config or RegimeConfig()

    def features(self, index_returns: pd.Series, index_iv30: Optional[pd.Series] = None,
                 avg_corr: Optional[pd.Series] = None) -> pd.DataFrame:
        """Feature frame indexed like index_returns: vol (annualized), vol_pct, vov_pct, trend,
        trend_pct (percentile of the down trend), optional iv_pct and corr_pct, level and score."""
        c = self.config
        r = index_returns.astype(float)
        mp = c.min_history
        vol = ewm_vol(r, halflife=c.vol_halflife, annualize=True)
        vov = np.log(vol.where(vol > 0)).diff().rolling(c.vov_window, min_periods=c.vov_window).std()
        sd = r.rolling(c.trend_window, min_periods=c.trend_window).std()
        trend = r.rolling(c.trend_window, min_periods=c.trend_window).mean() / sd.where(sd > 0) * np.sqrt(c.trend_window)
        f = pd.DataFrame({"vol": vol, "vol_pct": _expanding_pct(vol, mp), "vov_pct": _expanding_pct(vov, mp),
                          "trend": trend, "trend_pct": _expanding_pct(-trend, mp)}, index=r.index)
        level = {"vol_pct": c.w_vol}
        if index_iv30 is not None:
            f["iv_pct"] = _expanding_pct(index_iv30.reindex(r.index).astype(float), mp)
            level["iv_pct"] = c.w_iv
        if avg_corr is not None:
            f["corr_pct"] = _expanding_pct(avg_corr.reindex(r.index).astype(float), mp)
            level["corr_pct"] = c.w_corr
        w = pd.Series(level)
        x = f[w.index]
        den = x.notna().mul(w, axis=1).sum(axis=1)
        f["level"] = (x.mul(w, axis=1).sum(axis=1) / den.where(den > 0)).where(f["vol_pct"].notna())
        tilt = c.w_vov * (f["vov_pct"].fillna(0.5) - 0.5) + c.w_trend * (f["trend_pct"].fillna(0.5) - 0.5)
        f["score"] = (f["level"] + tilt).clip(0.0, 1.0)
        return f

    def raw_codes(self, score: pd.Series) -> pd.Series:
        """Severity code 0..3 per day before hysteresis. The score is built from expanding percentile
        ranks, so comparing it with q_calm / q_stressed / q_crisis applies causal expanding-quantile
        thresholds to the underlying features. Days without a score (warm-up) are 'normal'."""
        c = self.config
        code = pd.Series(1, index=score.index, dtype=int)
        code = code.mask(score <= c.q_calm, 0)
        code = code.mask(score > c.q_stressed, 2)
        code = code.mask(score > c.q_crisis, 3)
        return code.where(score.notna(), 1).astype(int)

    def classify(self, index_returns: pd.Series, index_iv30: Optional[pd.Series] = None,
                 avg_corr: Optional[pd.Series] = None) -> pd.Series:
        """Series of labels (object dtype) indexed like index_returns, known at each close."""
        f = self.features(index_returns, index_iv30, avg_corr)
        raw = self.raw_codes(f["score"]).to_numpy()
        c = self.config
        out = np.empty(len(raw), dtype=int)
        state, dwell = 1, 0
        for i, target in enumerate(raw):  # sequential state machine, O(n)
            dwell += 1
            up = target > state
            if target != state and ((up and c.fast_escalation) or dwell > c.min_dwell):
                state, dwell = int(target), 0
            out[i] = state
        return pd.Series(np.asarray(LABELS, dtype=object)[out], index=index_returns.index, name="regime")


def _stats_frame(n: pd.DataFrame, s1: pd.DataFrame, s2: pd.DataFrame) -> pd.DataFrame:
    """Build the (strategy, regime) stats frame from count, sum and sum-of-squares tables
    (rows = regime, columns = strategy). Adds the pooled ALL row."""
    if n.shape[1] == 0:
        empty = pd.MultiIndex.from_arrays([[], []], names=["strategy", "regime"])
        return pd.DataFrame(columns=["mean", "std", "sharpe", "obs"], index=empty, dtype=float)
    n = n.copy()
    s1 = s1.copy()
    s2 = s2.copy()
    n.loc[ALL], s1.loc[ALL], s2.loc[ALL] = n.sum(), s1.sum(), s2.sum()
    mean = s1 / n.where(n > 0)
    var = (s2 - n * mean ** 2) / (n - 1).where(n > 1)
    std = np.sqrt(var.clip(lower=0.0))
    sharpe = mean / std.where(std > 0)
    out = pd.concat({"mean": mean, "std": std, "sharpe": sharpe, "obs": n}, axis=1).stack(level=1, future_stack=True)
    out.index = out.index.set_names(["regime", "strategy"])
    out = out.swaplevel().sort_index()
    out["obs"] = out["obs"].fillna(0).astype(int)
    return out[["mean", "std", "sharpe", "obs"]]


def regime_stats(returns: Union[pd.DataFrame, pd.Series], labels: pd.Series, lag: int = 1) -> pd.DataFrame:
    """Per-regime mean, std, per-period Sharpe and observation count for each strategy.

    returns: date x strategy daily NET returns (a Series is treated as one strategy).
    labels : regime label known at each close. With lag=1 (default) the return of day t is attributed
             to the label at close t-1, the label that was known when the position earning it was set.
    Output : DataFrame indexed by (strategy, regime) with columns mean, std, sharpe, obs; regime also
             includes 'all' (unconditional over labelled days). mean and std are per day, Sharpe is
             per period (not annualized).
    """
    if isinstance(returns, pd.Series):
        returns = returns.to_frame(returns.name if returns.name is not None else "strategy")
    lab = labels.reindex(returns.index).shift(lag)
    valid = returns.where(lab.notna(), np.nan)
    key = lab.fillna("normal")
    n = valid.notna().groupby(key).sum().reindex(LABELS, fill_value=0).astype(float)
    s1 = valid.fillna(0.0).groupby(key).sum().reindex(LABELS, fill_value=0.0)
    s2 = (valid ** 2).fillna(0.0).groupby(key).sum().reindex(LABELS, fill_value=0.0)
    return _stats_frame(n, s1, s2)


class RegimeLedger:
    """Online accumulator of the same statistics as regime_stats, one day at a time.

    update(label, returns) attributes today's returns to `label`, which must be the label that was
    known when the positions earning them were set (yesterday's close). JSON-serializable.
    """

    def __init__(self) -> None:
        self._s: dict[str, dict[str, list[float]]] = {}  # strategy -> label -> [n, sum, sum of squares]

    def update(self, label: Optional[str], returns: pd.Series) -> None:
        if label is None:
            return
        for sid, x in returns.items():
            if np.isfinite(x):
                a = self._s.setdefault(str(sid), {}).setdefault(str(label), [0.0, 0.0, 0.0])
                a[0] += 1.0
                a[1] += float(x)
                a[2] += float(x) * float(x)

    def stats(self) -> pd.DataFrame:
        """Same layout as regime_stats()."""
        ids = sorted(self._s)

        def table(j: int) -> pd.DataFrame:
            return pd.DataFrame({sid: {lab: self._s[sid].get(lab, [0.0, 0.0, 0.0])[j] for lab in LABELS} for sid in ids},
                                index=list(LABELS), columns=ids, dtype=float)

        return _stats_frame(table(0), table(1), table(2))

    def multipliers(self, current_label: str, prior_obs: float = 60) -> dict[str, float]:
        """regime_multiplier(self.stats(), current_label, prior_obs) as a dict, without building frames."""
        out: dict[str, float] = {}
        for sid, d in self._s.items():
            n, s1, s2 = d.get(current_label, [0.0, 0.0, 0.0])
            tot = [sum(v[j] for v in d.values()) for j in range(3)]
            out[sid] = _shrunk_multiplier(n, _sr_from_sums(n, s1, s2), _sr_from_sums(*tot), prior_obs)
        return out

    def to_state(self) -> dict:
        return {sid: {lab: list(v) for lab, v in d.items()} for sid, d in self._s.items()}

    @classmethod
    def from_state(cls, state: dict) -> "RegimeLedger":
        out = cls()
        out._s = {sid: {lab: [float(x) for x in v] for lab, v in d.items()} for sid, d in state.items()}
        return out


def _sr_from_sums(n: float, s1: float, s2: float) -> float:
    """Per-period Sharpe (ddof=1) from count, sum and sum of squares. NaN if undefined."""
    if n < 2:
        return float("nan")
    mean = s1 / n
    var = (s2 - n * mean * mean) / (n - 1)
    return mean / var ** 0.5 if var > 0 else float("nan")


def _shrunk_multiplier(n: float, s_reg: float, s_all: float, prior_obs: float) -> float:
    if n < 2 or not np.isfinite(s_reg):
        return 1.0
    if s_reg <= 0:
        raw = 0.0
    elif np.isfinite(s_all) and s_all > 0:
        raw = min(1.5, s_reg / s_all)
    else:
        raw = 1.0
    return float(np.clip((n * raw + prior_obs) / (n + prior_obs), 0.0, 1.5))


def _one_multiplier(stats: pd.DataFrame, current_label: str, prior_obs: float) -> float:
    """Multiplier for a single strategy from its regime-indexed stats frame."""
    if current_label not in stats.index:
        return 1.0
    row = stats.loc[current_label]
    s_all = float(stats.loc[ALL, "sharpe"]) if ALL in stats.index else float("nan")
    return _shrunk_multiplier(float(row["obs"]), float(row["sharpe"]), s_all, prior_obs)


def regime_multiplier(strategy_stats: pd.DataFrame, current_label: str,
                      prior_obs: float = 60) -> Union[float, pd.Series]:
    """Capital multiplier in [0, 1.5] for the current regime, shrunk toward 1.

    raw = 0 if the strategy's Sharpe in this regime is <= 0; min(1.5, SR_regime / SR_all) if its
    unconditional Sharpe is positive; 1 otherwise. multiplier = (n * raw + prior_obs) / (n + prior_obs)
    with n the observations in this regime, so few observations leave it near 1.

    strategy_stats: output of regime_stats / RegimeLedger.stats (returns a Series by strategy), or the
    slice for one strategy indexed by regime (returns a float).
    """
    if isinstance(strategy_stats.index, pd.MultiIndex):
        ids = strategy_stats.index.get_level_values(0).unique()
        return pd.Series({sid: _one_multiplier(strategy_stats.xs(sid, level=0), current_label, prior_obs)
                          for sid in ids}, dtype=float, name="regime_multiplier")
    return _one_multiplier(strategy_stats, current_label, prior_obs)
