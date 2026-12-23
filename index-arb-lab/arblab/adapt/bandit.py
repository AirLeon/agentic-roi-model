"""Bandit capital allocation across strategies from their daily NET returns.

Timing: update(date, returns) consumes the returns realized on `date` (known at that close) and
recomputes the weights; weights() are the capital weights to hold from that close, earning the
returns of the next day. Weights are long-only fractions of capital that sum to <= 1; the remainder
is cash.
"""
from __future__ import annotations

import zlib
from dataclasses import asdict, dataclass
from typing import Iterable, Optional

import numpy as np
import pandas as pd

POLICIES = ("thompson", "hedge")


@dataclass
class AllocatorConfig:
    """Allocator parameters. Returns are daily fractions of allocated capital."""

    max_weight: float = 0.35         # cap per strategy
    max_group_weight: float = 0.60   # cap per pattern group (id prefix before '|')
    vol_halflife: float = 20.0       # days, EW vol used to standardize and to inverse-vol tilt
    min_vol_obs: int = 5             # returns needed before a strategy can be standardized or held
    forgetting: float = 0.995        # per-day decay of evidence (half-life ln(.5)/ln(forgetting) days)
    prior_kappa: float = 20.0        # NIG prior: pseudo observations at a mean of zero (skeptical)
    prior_alpha: float = 3.0         # NIG prior shape
    prior_beta: float = 2.0          # NIG prior scale; E[sigma^2] = beta / (alpha - 1) = 1 in z units
    n_draws: int = 512               # posterior draws per strategy
    temperature: float = 0.05        # softmax temperature in daily-Sharpe units; <= 0 means argmax
    hurdle: float = 0.0              # daily Sharpe of the cash arm
    eta: float = 0.05                # hedge learning rate per unit of standardized return
    mix_floor: float = 0.02          # hedge uniform mixing (fixed share), keeps every arm recoverable
    z_clip: float = 5.0              # clip of standardized returns fed to the learners
    gate_min_obs: float = 20.0       # hedge: effective obs before the positive-mean gate applies
    turnover_band: float = 0.02      # a weight moves only when the target differs by more than this
    seed: int = 7


def _group(sid: str) -> str:
    return sid.split("|", 1)[0]


def _enforce_caps(w: np.ndarray, groups: np.ndarray, max_w: float, max_g: float, total: float,
                  redistribute: bool) -> np.ndarray:
    """Clip to the per-strategy and per-group caps and to sum <= total. With redistribute=True the
    clipped excess is re-offered pro rata to strategies with room (water filling); whatever cannot
    be placed stays in cash. The returned vector always satisfies every cap."""
    w = np.clip(np.asarray(w, dtype=float), 0.0, None)
    uniq = np.unique(groups) if len(w) else np.array([])
    for _ in range(50):
        w = np.minimum(w, max_w)
        for gname in uniq:
            m = groups == gname
            gs = w[m].sum()
            if gs > max_g:
                w[m] *= max_g / gs
        s = w.sum()
        if s > total + 1e-15:
            w *= total / s
        deficit = total - w.sum()
        if not redistribute or deficit < 1e-10:
            break
        gsum = {gname: w[groups == gname].sum() for gname in uniq}
        room = np.array([min(max_w - w[i], max_g - gsum[groups[i]]) for i in range(len(w))])
        free = (w > 0) & (room > 1e-12)
        if not free.any():
            break
        w[free] += deficit * w[free] / w[free].sum()
    return w


class Allocator:
    """Online capital allocator with two policies.

    Both learn on standardized returns z_t = clip(x_t / vol_{t-1}, +-z_clip), where vol_{t-1} is the
    strategy's own EW daily vol estimated BEFORE x_t, so arms with different scales are comparable
    and the mean of z is a daily Sharpe.

    'thompson': Normal-Inverse-Gamma posterior on (mean, variance) of z built from exponentially
        discounted sufficient statistics (n, sum z, sum z^2 each multiplied by `forgetting` per day),
        so old evidence decays and the posterior relaxes toward the skeptical prior. Each of n_draws
        seeded posterior draws scores every arm by mu / sigma (risk adjusted); a cash arm scores
        `hurdle`. The preference is the average over draws of softmax(score / temperature) (argmax
        when temperature <= 0), a smooth probability-of-being-best. Because cash is only one arm
        among N, that alone would leave about N / (N + 1) of capital invested even when every arm is
        losing. Two evidence gates fix that: an arm whose posterior mean is not above the hurdle
        gets nothing (the rule the hedge policy already applies), and the invested total is scaled by
        max over arms of P(score > hurdle), the probability, over the same posterior draws, that the
        best arm beats cash. Whatever the gates remove stays in cash, like cash's own share.
    'hedge': exponentiated gradient / multiplicative weights, log w += eta * z, followed by uniform
        mixing w = (1 - mix_floor) * w + mix_floor / N (fixed share). Arms whose posterior mean
        (same discounted statistics) is not positive are gated to zero and their share stays in cash.

    Common post-processing: inverse-vol tilt that preserves the invested total (each unit of
    preference carries equal risk; no leverage), per-strategy and per-group caps with water filling,
    a turnover band, and a final cap check. The randomness is common across calls (fixed seed per
    strategy id), so weights are a deterministic, smooth function of the evidence.
    """

    def __init__(self, policy: str = "thompson", config: Optional[AllocatorConfig] = None):
        if policy not in POLICIES:
            raise ValueError(f"policy must be one of {POLICIES}")
        self.policy = policy
        self.config = config or AllocatorConfig()
        self._stats: dict[str, dict[str, float]] = {}
        self._current: dict[str, float] = {}
        self._target: dict[str, float] = {}
        self._last_date: Optional[str] = None

    # ------------------------------------------------------------------ evidence
    def _new_stat(self) -> dict[str, float]:
        logs = [s["logw"] for s in self._stats.values()]
        return {"n_vol": 0.0, "var": 0.0, "n": 0.0, "s1": 0.0, "s2": 0.0,
                "logw": float(np.mean(logs)) if logs else 0.0}

    def update(self, date, returns: pd.Series, eligible: Optional[Iterable[str]] = None) -> pd.Series:
        """Consume the net returns realized on `date` (Series by strategy id, NaN = no observation) and
        recompute the weights. `eligible` restricts which strategies may hold capital (default: all
        known); evidence is still learned for every strategy observed. Returns the new weights."""
        c = self.config
        a_vol = 1.0 - 0.5 ** (1.0 / c.vol_halflife)
        for s in self._stats.values():  # evidence decays with calendar time for every arm
            s["n"] *= c.forgetting
            s["s1"] *= c.forgetting
            s["s2"] *= c.forgetting
        for sid, x in returns.items():
            sid = str(sid)
            s = self._stats.get(sid)
            if s is None:
                s = self._stats[sid] = self._new_stat()
            if not np.isfinite(x):
                continue
            x = float(x)
            if s["n_vol"] >= c.min_vol_obs and s["var"] > 0:
                z = float(np.clip(x / np.sqrt(s["var"]), -c.z_clip, c.z_clip))
                s["n"] += 1.0
                s["s1"] += z
                s["s2"] += z * z
                s["logw"] += c.eta * z
            s["var"] = x * x if s["n_vol"] == 0 else (1.0 - a_vol) * s["var"] + a_vol * x * x
            s["n_vol"] += 1.0
        self._fixed_share()
        self._last_date = str(pd.Timestamp(date).date())
        ids = sorted(self._stats)
        elig = set(ids) if eligible is None else {str(e) for e in eligible} & set(ids)
        self._rebalance(ids, elig)
        return self.weights()

    def _fixed_share(self) -> None:
        """Hedge state: normalize, then mix with uniform so no arm's weight collapses to zero."""
        if not self._stats:
            return
        ids = sorted(self._stats)
        lw = np.array([self._stats[i]["logw"] for i in ids])
        w = np.exp(lw - lw.max())
        w /= w.sum()
        w = (1.0 - self.config.mix_floor) * w + self.config.mix_floor / len(ids)
        for i, v in zip(ids, np.log(w)):
            self._stats[i]["logw"] = float(v)

    # ------------------------------------------------------------------ posterior
    def posterior(self) -> pd.DataFrame:
        """NIG posterior parameters per strategy in z units: mu (posterior mean of the daily Sharpe),
        kappa, alpha, beta, n_eff (discounted observations) and vol (EW daily vol of raw returns)."""
        c = self.config
        ids = sorted(self._stats)
        n = np.array([self._stats[i]["n"] for i in ids], dtype=float)
        s1 = np.array([self._stats[i]["s1"] for i in ids], dtype=float)
        s2 = np.array([self._stats[i]["s2"] for i in ids], dtype=float)
        nv = np.array([self._stats[i]["n_vol"] for i in ids], dtype=float)
        var = np.array([self._stats[i]["var"] for i in ids], dtype=float)
        kappa = c.prior_kappa + n
        xbar = np.divide(s1, n, out=np.zeros_like(s1), where=n > 0)
        ss = np.clip(s2 - n * xbar ** 2, 0.0, None)
        beta = c.prior_beta + 0.5 * ss + 0.5 * c.prior_kappa * n * xbar ** 2 / kappa
        vol = np.where((nv >= c.min_vol_obs) & (var > 0), np.sqrt(var), np.nan)
        return pd.DataFrame({"mu": s1 / kappa, "kappa": kappa, "alpha": c.prior_alpha + 0.5 * n, "beta": beta,
                             "n_eff": n, "vol": vol}, index=ids)

    def _draws(self, sid: str, alpha: float) -> tuple[np.ndarray, np.ndarray]:
        """Seeded standard normal and Gamma(alpha) draws for one strategy. The stream depends only on
        (seed, strategy id), so adding or removing other strategies never changes it."""
        rng = np.random.default_rng([self.config.seed, zlib.crc32(sid.encode())])
        eps = rng.standard_normal(self.config.n_draws)
        gam = rng.standard_gamma(alpha, self.config.n_draws)
        return eps, gam

    def _preference(self, ids: list[str], post: pd.DataFrame) -> np.ndarray:
        """Raw preference per strategy in `ids` (sums to <= 1, remainder = cash)."""
        c = self.config
        if not ids:
            return np.zeros(0)
        p = post.loc[ids]
        if self.policy == "hedge":
            lw = np.array([self._stats[i]["logw"] for i in ids])
            w = np.exp(lw - lw.max())
            w /= w.sum()
            gate = (p["n_eff"].to_numpy() < c.gate_min_obs) | (p["mu"].to_numpy() > 0)
            return np.where(gate, w, 0.0)
        score = np.empty((c.n_draws, len(ids) + 1))
        for j, sid in enumerate(ids):
            eps, gam = self._draws(sid, float(p.at[sid, "alpha"]))
            sigma2 = p.at[sid, "beta"] / gam
            mu = p.at[sid, "mu"] + np.sqrt(sigma2 / p.at[sid, "kappa"]) * eps
            score[:, j] = mu / np.sqrt(sigma2)
        score[:, -1] = c.hurdle
        if c.temperature > 0:
            e = np.exp((score - score.max(axis=1, keepdims=True)) / c.temperature)
            prob = (e / e.sum(axis=1, keepdims=True)).mean(axis=0)
        else:
            prob = np.bincount(score.argmax(axis=1), minlength=score.shape[1]) / c.n_draws
        beats_cash = (score[:, :-1] > c.hurdle).mean(axis=0)            # P(arm beats cash) per arm
        gate = p["mu"].to_numpy(dtype=float) > c.hurdle                 # same rule as the hedge policy
        return prob[:-1] * gate * float(beats_cash.max())

    # ------------------------------------------------------------------ weights
    def _rebalance(self, ids: list[str], eligible: set[str]) -> None:
        c = self.config
        post = self.posterior()
        act = [i for i in ids if i in eligible and np.isfinite(post.at[i, "vol"])]
        target = dict.fromkeys(ids, 0.0)
        if act:
            pref = self._preference(act, post)
            total = float(min(1.0, pref.sum()))
            iv = pref / post.loc[act, "vol"].to_numpy()
            if iv.sum() > 0:
                w = total * iv / iv.sum()
                groups = np.array([_group(i) for i in act])
                w = _enforce_caps(w, groups, c.max_weight, c.max_group_weight, total, redistribute=True)
                target.update(dict(zip(act, w.tolist())))
        cur = np.array([self._current.get(i, 0.0) if i in eligible else 0.0 for i in ids])
        tgt = np.array([target[i] for i in ids])
        new = np.where(np.abs(tgt - cur) > c.turnover_band, tgt, cur)
        new = _enforce_caps(new, np.array([_group(i) for i in ids]), c.max_weight, c.max_group_weight, 1.0,
                            redistribute=False)
        self._target = target
        self._current = dict(zip(ids, new.tolist()))

    def weights(self) -> pd.Series:
        """Current capital weights by strategy id (>= 0, sum <= 1; 1 - sum is cash)."""
        return pd.Series(self._current, dtype=float, name="weight").sort_index()

    def target_weights(self) -> pd.Series:
        """Weights before the turnover band (diagnostic)."""
        return pd.Series(self._target, dtype=float, name="target").sort_index()

    # ------------------------------------------------------------------ state
    def to_state(self) -> dict:
        """JSON-serializable state."""
        return {"policy": self.policy, "config": asdict(self.config), "last_date": self._last_date,
                "stats": {k: dict(v) for k, v in self._stats.items()},
                "current": dict(self._current), "target": dict(self._target)}

    @classmethod
    def from_state(cls, state: dict) -> "Allocator":
        out = cls(state["policy"], AllocatorConfig(**state["config"]))
        out._stats = {k: {kk: float(vv) for kk, vv in v.items()} for k, v in state["stats"].items()}
        out._current = {k: float(v) for k, v in state["current"].items()}
        out._target = {k: float(v) for k, v in state.get("target", {}).items()}
        out._last_date = state.get("last_date")
        return out
