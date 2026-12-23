"""Performance and overfitting statistics.

Conventions
- Inputs are DAILY simple returns per unit of allocated capital unless stated. NaN rows are dropped.
- "Annualized" means scaled with `periods` (default 252 trading days): mean * periods, vol * sqrt(periods).
- "Per-period Sharpe" means mean / std of the daily series, NOT annualized. PSR, DSR, MinTRL and
  expected_max_sharpe all work in per-period units, as in Bailey and Lopez de Prado (2012, 2014).
- Undefined ratios (fewer than 2 observations, zero volatility) return 0.0 for Sharpe-like numbers and
  NaN for probabilities, so that callers can rank without special cases but cannot promote on missing data.
"""
from __future__ import annotations

from itertools import combinations
from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats

from .utils import TRADING_DAYS

EULER_GAMMA = 0.5772156649015329

__all__ = [
    "sharpe", "sharpe_per_period", "sortino", "max_drawdown", "calmar", "hit_rate", "turnover_stats",
    "skewness", "kurtosis", "psr", "expected_max_sharpe", "dsr", "min_track_record_length", "pbo_cscv",
    "alpha_half_life", "bootstrap_sharpe_ci", "shrink_means", "benjamini_hochberg", "summary",
    "between_variance", "t_pvalue", "dsr_from_moments",
]


def _clean(returns) -> np.ndarray:
    """1-D float array with NaN and inf removed."""
    x = np.asarray(returns, dtype=float).ravel()
    return x[np.isfinite(x)]


# --------------------------------------------------------------------------------------------------------------
# basic statistics
# --------------------------------------------------------------------------------------------------------------
def sharpe_per_period(returns) -> float:
    """Non-annualized Sharpe: mean / sample std (ddof=1). 0.0 when undefined."""
    x = _clean(returns)
    if x.size < 2:
        return 0.0
    sd = x.std(ddof=1)
    if not sd > 1e-15:
        return 0.0
    return float(x.mean() / sd)


def sharpe(returns, periods: int = TRADING_DAYS) -> float:
    """Annualized Sharpe ratio of excess returns (inputs are already financing-adjusted): per-period * sqrt(periods)."""
    return sharpe_per_period(returns) * float(np.sqrt(periods))


def sortino(returns, periods: int = TRADING_DAYS, target: float = 0.0) -> float:
    """Annualized Sortino: (mean - target) / downside deviation, where the downside deviation is
    sqrt(mean(min(r - target, 0)^2)) over ALL observations. 0.0 when undefined (no downside)."""
    x = _clean(returns)
    if x.size < 2:
        return 0.0
    dd = np.sqrt(np.mean(np.minimum(x - target, 0.0) ** 2))
    if not dd > 1e-15:
        return 0.0
    return float((x.mean() - target) / dd * np.sqrt(periods))


def max_drawdown(returns, compound: bool = False) -> float:
    """Maximum peak-to-trough loss as a POSITIVE number, in units of capital.

    compound=False (default): additive equity, cumsum of returns on constant capital, which matches
    pattern returns that are stated per unit of allocated capital. compound=True: geometric equity,
    drawdown as a fraction of the running peak.
    """
    x = _clean(returns)
    if x.size == 0:
        return 0.0
    if compound:
        eq = np.concatenate([[1.0], np.cumprod(1.0 + x)])
        peak = np.maximum.accumulate(eq)
        return float(np.max(1.0 - eq / peak))
    eq = np.concatenate([[0.0], np.cumsum(x)])
    return float(np.max(np.maximum.accumulate(eq) - eq))


def calmar(returns, periods: int = TRADING_DAYS) -> float:
    """Annualized mean return divided by the (additive) maximum drawdown. 0.0 when there is no drawdown."""
    x = _clean(returns)
    mdd = max_drawdown(x)
    if x.size == 0 or not mdd > 1e-15:
        return 0.0
    return float(x.mean() * periods / mdd)


def hit_rate(returns) -> float:
    """Fraction of ACTIVE days (nonzero return) with a positive return. NaN if never active."""
    x = _clean(returns)
    x = x[x != 0.0]
    if x.size == 0:
        return float("nan")
    return float(np.mean(x > 0.0))


def skewness(returns) -> float:
    """Sample skewness (biased, Fisher-Pearson g1). 0.0 when undefined."""
    x = _clean(returns)
    if x.size < 3 or not x.std() > 1e-15:
        return 0.0
    d = x - x.mean()
    m2 = float(np.mean(d * d))
    return float(np.mean(d * d * d) / m2 ** 1.5)


def kurtosis(returns, excess: bool = False) -> float:
    """Sample kurtosis (biased). excess=False returns the raw fourth standardized moment (normal = 3)."""
    x = _clean(returns)
    if x.size < 4 or not x.std() > 1e-15:
        return 0.0 if excess else 3.0
    d = x - x.mean()
    m2 = float(np.mean(d * d))
    k = float(np.mean(d ** 4) / (m2 * m2))
    return k - 3.0 if excess else k


def turnover_stats(gross, net, turnover, periods: int = TRADING_DAYS) -> dict:
    """Turnover-adjusted statistics. All three inputs are daily Series per unit capital on the same index;
    `turnover` is notional traded per day per unit capital (sum over legs).

    Returns
    - annual_turnover        : mean daily turnover * periods (times capital per year)
    - gross_bps_per_turn     : gross PnL per unit notional traded, in bps (profit per dollar traded)
    - net_bps_per_turn       : same for net PnL
    - cost_bps_per_turn      : realized cost per unit notional traded, in bps
    - breakeven_cost_bps     : cost per unit notional traded at which net PnL would be zero (= gross_bps_per_turn)
    - cost_drag_annual       : annualized (gross - net) mean return
    - avg_holding_days       : 2 / mean daily turnover (a round trip trades 2x the position); inf if no trading
    """
    df = pd.concat([pd.Series(gross), pd.Series(net), pd.Series(turnover)], axis=1, keys=["g", "n", "t"]).fillna(0.0)
    tot_turn = float(df["t"].abs().sum())
    mean_turn = float(df["t"].abs().mean()) if len(df) else 0.0
    g, n = float(df["g"].sum()), float(df["n"].sum())
    per = (lambda v: 1e4 * v / tot_turn) if tot_turn > 0 else (lambda v: float("nan"))
    return {
        "annual_turnover": mean_turn * periods,
        "gross_bps_per_turn": per(g),
        "net_bps_per_turn": per(n),
        "cost_bps_per_turn": per(g - n),
        "breakeven_cost_bps": per(g),
        "cost_drag_annual": float((df["g"] - df["n"]).mean() * periods) if len(df) else 0.0,
        "avg_holding_days": 2.0 / mean_turn if mean_turn > 0 else float("inf"),
    }


# --------------------------------------------------------------------------------------------------------------
# Sharpe inference: PSR, DSR, MinTRL
# --------------------------------------------------------------------------------------------------------------
def _sr_moments(returns) -> tuple[float, float, float, int]:
    """(per-period Sharpe, skew, raw kurtosis, n)."""
    x = _clean(returns)
    return sharpe_per_period(x), skewness(x), kurtosis(x), int(x.size)


def _sr_var_factor(sr: float, g3: float, g4: float) -> float:
    """n-1 times the asymptotic variance of the per-period Sharpe estimator under non-normal iid returns
    (Mertens 2002): 1 - skew * SR + (kurt - 1) / 4 * SR^2."""
    return max(1.0 - g3 * sr + (g4 - 1.0) / 4.0 * sr * sr, 1e-12)


def psr(returns, sr_benchmark: float = 0.0) -> float:
    """Probabilistic Sharpe Ratio (Bailey and Lopez de Prado 2012).

    P(true per-period Sharpe > sr_benchmark) = Phi((SR - SR*) * sqrt(n - 1) / sqrt(1 - g3*SR + (g4-1)/4*SR^2)),
    with SR, skew g3 and raw kurtosis g4 estimated from `returns`. `sr_benchmark` is PER-PERIOD
    (annualized / sqrt(252)). Assumes iid returns; serial correlation makes it optimistic. NaN if n < 3.
    """
    sr, g3, g4, n = _sr_moments(returns)
    if n < 3:
        return float("nan")
    z = (sr - sr_benchmark) * np.sqrt(n - 1) / np.sqrt(_sr_var_factor(sr, g3, g4))
    return float(stats.norm.cdf(z))


def expected_max_sharpe(n_trials: float, var_sr: float) -> float:
    """Expected maximum of n_trials iid normal Sharpe estimates with mean 0 and variance var_sr:

        sqrt(var_sr) * ((1 - gamma) * Phi^-1(1 - 1/N) + gamma * Phi^-1(1 - 1/(N e)))

    with gamma the Euler-Mascheroni constant (Bailey and Lopez de Prado 2014). The result is in the units of
    sqrt(var_sr) (per-period if var_sr is the variance of per-period Sharpes). Approximation: accurate for
    large N, assumes independent trials (correlated trials make it conservative). 0.0 for N <= 1.
    """
    n = float(n_trials)
    if not n > 1.0 or not var_sr > 0.0:
        return 0.0
    a = stats.norm.ppf(1.0 - 1.0 / n)
    b = stats.norm.ppf(1.0 - 1.0 / (n * np.e))
    return float(np.sqrt(var_sr) * ((1.0 - EULER_GAMMA) * a + EULER_GAMMA * b))


def dsr(returns, n_trials: float, var_sr_trials: float | None = None) -> float:
    """Deflated Sharpe Ratio: PSR against the expected maximum Sharpe of `n_trials` zero-edge trials.

    var_sr_trials is the variance of PER-PERIOD Sharpe estimates across the trials. If None, the sampling
    variance of a zero-edge Sharpe estimate on this sample length, 1 / (n - 1), is used (the variance the
    trials would show if all were independent with no edge). NaN if n < 3.
    """
    x = _clean(returns)
    if x.size < 3:
        return float("nan")
    v = 1.0 / (x.size - 1) if var_sr_trials is None else float(var_sr_trials)
    return psr(x, sr_benchmark=expected_max_sharpe(n_trials, v))


def dsr_from_moments(sr, skew, kurt, n, n_trials: float):
    """Vectorized Deflated Sharpe from sample moments: per-period Sharpe `sr`, skewness, raw kurtosis and
    sample size `n` (arrays or scalars), against the expected maximum of `n_trials` zero-edge trials with
    the null sampling variance 1 / (n - 1) of each series. Equals dsr(returns, n_trials) on the same
    sample. NaN where n < 3."""
    sr, g3, g4, n = (np.asarray(v, dtype=float) for v in (sr, skew, kurt, n))
    nn = float(n_trials)
    c = 0.0
    if nn > 1.0:
        c = (1.0 - EULER_GAMMA) * stats.norm.ppf(1.0 - 1.0 / nn) + EULER_GAMMA * stats.norm.ppf(1.0 - 1.0 / (nn * np.e))
    with np.errstate(invalid="ignore", divide="ignore"):
        root = np.sqrt(np.where(n > 1, n - 1.0, np.nan))
        factor = np.maximum(1.0 - g3 * sr + (g4 - 1.0) / 4.0 * sr * sr, 1e-12)
        z = (sr - c / root) * root / np.sqrt(factor)
    out = stats.norm.cdf(z)
    return np.where(n >= 3, out, np.nan)


def t_pvalue(mean, se, n):
    """One-sided p-value of H0: true mean <= 0 from a sample mean, its standard error and the sample
    size: P(T_{n-1} >= mean / se), Student t with n - 1 degrees of freedom. Vectorized. This is the exact
    small-sample reference under normal returns and stays close to nominal under symmetric fat tails,
    unlike the normal approximation behind the Probabilistic Sharpe Ratio, which is badly
    anti-conservative in the far tail at small n (that tail is where Benjamini-Hochberg lives).
    Caveat: with strongly negative skew (short-volatility payoffs) it is still mildly optimistic.
    NaN where n < 2 or se is not positive."""
    mean, se, n = (np.asarray(v, dtype=float) for v in (mean, se, n))
    ok = (n >= 2) & np.isfinite(mean) & np.isfinite(se) & (se > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = stats.t.sf(np.where(ok, mean / np.where(ok, se, 1.0), 0.0), np.where(ok, n - 1.0, 1.0))
    return np.where(ok, p, np.nan)


def min_track_record_length(returns, sr_benchmark: float = 0.0, confidence: float = 0.95) -> float:
    """Minimum number of observations for PSR(sr_benchmark) to reach `confidence`, given the observed
    per-period Sharpe, skew and kurtosis:

        MinTRL = 1 + (1 - g3*SR + (g4-1)/4*SR^2) * (z_conf / (SR - SR*))^2

    Unit: periods (days for daily returns). inf if the observed Sharpe does not exceed the benchmark.
    """
    sr, g3, g4, n = _sr_moments(returns)
    if n < 3 or not sr > sr_benchmark:
        return float("inf")
    z = stats.norm.ppf(confidence)
    return float(1.0 + _sr_var_factor(sr, g3, g4) * (z / (sr - sr_benchmark)) ** 2)


# --------------------------------------------------------------------------------------------------------------
# Probability of Backtest Overfitting (CSCV)
# --------------------------------------------------------------------------------------------------------------
def _sr_from_sums(s1: np.ndarray, s2: np.ndarray, n: int) -> np.ndarray:
    """Per-period Sharpe from sums and sums of squares over n rows (0 where variance is zero)."""
    mean = s1 / n
    var = np.maximum(s2 - n * mean * mean, 0.0) / max(n - 1, 1)
    sd = np.sqrt(var)
    return np.divide(mean, sd, out=np.zeros_like(mean), where=sd > 1e-15)


def pbo_cscv(returns_matrix: pd.DataFrame, n_splits: int = 10) -> dict:
    """Probability of Backtest Overfitting by combinatorially symmetric cross validation
    (Bailey, Borwein, Lopez de Prado, Zhu 2017).

    returns_matrix: date x config daily returns (NaN treated as a flat day, 0). Rows are cut into n_splits
    contiguous equal blocks (n_splits is rounded down to an even number, trailing remainder rows dropped).
    For every way of choosing half the blocks as in-sample (IS), the config with the best IS Sharpe is
    located in the out-of-sample (OOS) Sharpe ranking: w = rank / (N + 1), logit = ln(w / (1 - w)).

    Returns dict
    - pbo                   : share of combinations with logit < 0 (best IS config below the OOS median),
                              ties at exactly 0 counted half. NaN if fewer than 2 configs or too few rows.
    - logits                : np.ndarray, one per combination (the logit distribution)
    - degradation_slope     : OLS slope of OOS Sharpe on IS Sharpe of the IS-best config (annualized units
                              cancel, so the slope is unit free); below 1 means performance degrades
    - degradation_intercept : intercept of the same regression, per-period Sharpe
    - prob_oos_loss         : share of combinations where the IS-best config has negative OOS Sharpe
    - is_sharpe_best, oos_sharpe_best : per-period Sharpe arrays behind the regression
    - n_combos, n_configs, n_splits, block_len
    """
    x = np.nan_to_num(np.asarray(returns_matrix, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    if x.ndim != 2:
        raise ValueError("returns_matrix must be 2-D (date x config)")
    t, n_cfg = x.shape
    s = int(n_splits) - int(n_splits) % 2
    empty = {"pbo": float("nan"), "logits": np.array([]), "degradation_slope": float("nan"),
             "degradation_intercept": float("nan"), "prob_oos_loss": float("nan"),
             "is_sharpe_best": np.array([]), "oos_sharpe_best": np.array([]),
             "n_combos": 0, "n_configs": n_cfg, "n_splits": s, "block_len": 0}
    if s < 2 or n_cfg < 2 or t // max(s, 1) < 2:
        return empty
    blk = t // s
    xb = x[: blk * s].reshape(s, blk, n_cfg)
    b1, b2 = xb.sum(axis=1), (xb * xb).sum(axis=1)                      # (s, n_cfg)
    combos = np.array(list(combinations(range(s), s // 2)))             # (C, s/2)
    m = np.zeros((len(combos), s))
    m[np.arange(len(combos))[:, None], combos] = 1.0
    n_half = blk * (s // 2)
    is1, is2 = m @ b1, m @ b2
    sr_is = _sr_from_sums(is1, is2, n_half)
    sr_oos = _sr_from_sums(b1.sum(axis=0) - is1, b2.sum(axis=0) - is2, n_half)
    best = sr_is.argmax(axis=1)
    rows = np.arange(len(combos))
    w = stats.rankdata(sr_oos, axis=1)[rows, best] / (n_cfg + 1.0)
    logits = np.log(w / (1.0 - w))
    is_b, oos_b = sr_is[rows, best], sr_oos[rows, best]
    if np.ptp(is_b) > 1e-15:
        slope, intercept = np.polyfit(is_b, oos_b, 1)
    else:
        slope, intercept = float("nan"), float("nan")
    return {
        "pbo": float(np.mean(logits < 0.0) + 0.5 * np.mean(logits == 0.0)),
        "logits": logits,
        "degradation_slope": float(slope),
        "degradation_intercept": float(intercept),
        "prob_oos_loss": float(np.mean(oos_b < 0.0)),
        "is_sharpe_best": is_b,
        "oos_sharpe_best": oos_b,
        "n_combos": int(len(combos)),
        "n_configs": int(n_cfg),
        "n_splits": s,
        "block_len": int(blk),
    }


# --------------------------------------------------------------------------------------------------------------
# alpha decay
# --------------------------------------------------------------------------------------------------------------
def alpha_half_life(returns, min_obs: int = 60, n_grid: int = 60, significance: float = 0.05) -> float:
    """Half-life in trading days of the expected daily return, from the fit r_t = a * exp(-lambda * t) + noise.

    lambda is profiled over a log-spaced grid of half-lives (min_obs / 4 up to 20 * n); for each lambda the
    amplitude a is closed-form OLS. Returns ln(2) / lambda. Returns inf (no measurable decay) when there are
    fewer than min_obs observations, the fitted initial edge a is not positive, or the decaying fit does not
    beat a constant mean by a likelihood-ratio test at `significance` (1 degree of freedom, Gaussian noise).
    Approximation: a single-exponential model on iid noise; it will not see cyclical or regime-driven edges.
    """
    x = _clean(returns)
    n = x.size
    if n < max(int(min_obs), 8):
        return float("inf")
    t = np.arange(n, dtype=float)
    hl = np.geomspace(max(min_obs / 4.0, 2.0), 20.0 * n, int(n_grid))
    basis = np.exp(-np.log(2.0) / hl[:, None] * t[None, :])               # (grid, n)
    a = basis @ x / (basis * basis).sum(axis=1)
    sse = ((x[None, :] - a[:, None] * basis) ** 2).sum(axis=1)
    sse0 = float(((x - x.mean()) ** 2).sum())
    k = int(sse.argmin())
    if not a[k] > 0.0 or not sse[k] > 0.0 or sse0 <= sse[k]:
        return float("inf")
    lr = n * np.log(sse0 / sse[k])
    if lr < stats.chi2.ppf(1.0 - significance, 1):
        return float("inf")
    return float(hl[k])


# --------------------------------------------------------------------------------------------------------------
# bootstrap, shrinkage, multiple testing
# --------------------------------------------------------------------------------------------------------------
def bootstrap_sharpe_ci(returns, block: int = 10, n: int = 1000, seed: int = 0, ci: float = 0.95,
                        periods: int = TRADING_DAYS) -> tuple[float, float]:
    """Percentile confidence interval (lo, hi) of the ANNUALIZED Sharpe by the stationary bootstrap
    (Politis and Romano 1994): blocks with geometric length of mean `block` days, wrapping around the sample,
    so serial correlation up to roughly `block` days is preserved. Deterministic for a given seed.
    (nan, nan) if fewer than 3 observations.
    """
    x = _clean(returns)
    t = x.size
    if t < 3:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    jump = rng.random((n, t)) < 1.0 / max(float(block), 1.0)
    jump[:, 0] = True
    starts = rng.integers(0, t, size=(n, t))
    pos = np.arange(t)
    last = np.maximum.accumulate(np.where(jump, pos, 0), axis=1)          # column of the latest block start
    idx = (np.take_along_axis(starts, last, axis=1) + pos - last) % t
    samp = x[idx]
    sd = samp.std(axis=1, ddof=1)
    sr = np.divide(samp.mean(axis=1), sd, out=np.zeros(n), where=sd > 1e-15) * np.sqrt(periods)
    lo, hi = np.quantile(sr, [(1.0 - ci) / 2.0, 1.0 - (1.0 - ci) / 2.0])
    return float(lo), float(hi)


def between_variance(m, v) -> float:
    """Between-candidate variance tau^2 of the normal-normal model m_i ~ N(theta_i, v_i), theta_i ~
    N(mu, tau^2), by the precision-weighted moment estimator of DerSimonian and Laird:

        w_i = 1 / v_i,  mu_w = sum(w m) / sum(w),  Q = sum(w (m - mu_w)^2),
        tau^2 = max(0, (Q - (k - 1)) / (sum(w) - sum(w^2) / sum(w))).

    A candidate with a huge sampling variance gets a tiny weight, so one noisy key cannot zero the
    between-key variance (the unweighted estimate max(0, var(m) - mean(v)) does exactly that). With
    equal v the two estimators coincide. Entries with v = 0 are exact and cannot be weighted; if any is
    present the unweighted estimate is used. `m`, `v` are 1-D arrays of finite values."""
    m, v = np.asarray(m, dtype=float), np.asarray(v, dtype=float)
    if m.size < 2:
        return 0.0
    if np.any(v <= 0.0):
        return max(float(m.var(ddof=1) - v.mean()), 0.0)
    w = 1.0 / v
    sw = float(w.sum())
    mu = float((w * m).sum() / sw)
    q = float((w * (m - mu) ** 2).sum())
    denom = sw - float((w * w).sum()) / sw
    return max((q - (m.size - 1)) / denom, 0.0) if denom > 0.0 else 0.0


def shrink_means(means, ses):
    """Empirical-Bayes (James-Stein style, normal-normal) shrinkage of per-candidate mean returns toward the
    group mean.

    Model: m_i ~ N(theta_i, se_i^2), theta_i ~ N(mu, tau^2). tau^2 is the precision-weighted moment
    estimate of between_variance() (equal to max(0, var(m) - se^2) when all se are equal); mu is the
    precision-weighted mean with weights 1 / (tau^2 + se_i^2);
    shrunk_i = mu + tau^2 / (tau^2 + se_i^2) * (m_i - mu). With tau^2 = 0 every candidate collapses to mu.
    Units follow the inputs. NaN entries stay NaN and are ignored in the group estimates. Returns the same
    type as `means` (Series keeps its index, otherwise ndarray).
    """
    m = np.asarray(means, dtype=float)
    se = np.broadcast_to(np.asarray(ses, dtype=float), m.shape)
    out = np.full(m.shape, np.nan)
    ok = np.isfinite(m) & np.isfinite(se)
    if ok.sum() == 1:
        out[ok] = m[ok]
    elif ok.sum() > 1:
        mo, v = m[ok], se[ok] ** 2
        tau2 = between_variance(mo, v)
        denom = tau2 + v
        if np.all(denom <= 0.0):                                          # no noise and no spread
            out[ok] = mo
        else:
            wts = np.where(denom > 0.0, 1.0 / np.where(denom > 0.0, denom, 1.0), 0.0)
            if tau2 == 0.0 and np.any(v == 0.0):
                wts = (v == 0.0).astype(float)
            mu = float((wts * mo).sum() / wts.sum())
            b = np.where(denom > 0.0, tau2 / np.where(denom > 0.0, denom, 1.0), 1.0)
            out[ok] = mu + b * (mo - mu)
    if isinstance(means, pd.Series):
        return pd.Series(out, index=means.index, name=means.name)
    return out


def benjamini_hochberg(pvalues, q: float = 0.10):
    """Benjamini-Hochberg step-up procedure. Returns a boolean mask (same shape, Series keeps its index) of
    rejected hypotheses controlling the false discovery rate at q for independent or positively dependent
    tests. NaN p-values are never rejected and do not count toward the number of tests."""
    p = np.asarray(pvalues, dtype=float)
    flat = p.ravel()
    ok = np.isfinite(flat)
    mask = np.zeros(flat.shape, dtype=bool)
    m = int(ok.sum())
    if m:
        idx = np.flatnonzero(ok)
        order = idx[np.argsort(flat[idx], kind="stable")]
        passed = flat[order] <= q * np.arange(1, m + 1) / m
        if passed.any():
            mask[order[: int(np.flatnonzero(passed).max()) + 1]] = True
    mask = mask.reshape(p.shape)
    if isinstance(pvalues, pd.Series):
        return pd.Series(mask, index=pvalues.index, name=pvalues.name)
    return mask


def summary(returns, periods: int = TRADING_DAYS) -> dict:
    """One-line scorecard of a daily return series. Returns are fractions of capital; Sharpe-like numbers
    are annualized; psr is against a zero benchmark; min_trl_days is at 95% confidence."""
    x = _clean(returns)
    n = int(x.size)
    return {
        "n_obs": n,
        "ann_return": float(x.mean() * periods) if n else 0.0,
        "ann_vol": float(x.std(ddof=1) * np.sqrt(periods)) if n > 1 else 0.0,
        "sharpe": sharpe(x, periods),
        "sortino": sortino(x, periods),
        "max_drawdown": max_drawdown(x),
        "calmar": calmar(x, periods),
        "hit_rate": hit_rate(x),
        "skew": skewness(x),
        "kurtosis": kurtosis(x),
        "psr": psr(x),
        "min_trl_days": min_track_record_length(x),
        "mean_bps_day": float(x.mean() * 1e4) if n else 0.0,
    }


def _objective(name: str | Callable[[pd.Series], float]) -> Callable[[pd.Series], float]:
    """Resolve an objective name to a function of a return Series (used by the walk-forward)."""
    if callable(name):
        return name
    table: dict[str, Callable[[pd.Series], float]] = {
        "sharpe": sharpe, "sortino": sortino, "calmar": calmar,
        "mean": lambda r: float(np.mean(_clean(r))) if len(_clean(r)) else 0.0,
        "psr": lambda r: (lambda v: 0.0 if np.isnan(v) else v)(psr(r)),
    }
    if name not in table:
        raise ValueError(f"unknown objective statistic {name!r}; choose from {sorted(table)}")
    return table[name]

