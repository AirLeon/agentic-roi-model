"""Tests for arblab.metrics and arblab.backtest. Fixtures are self-contained (stub patterns, stub costs)."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from arblab import backtest as bt
from arblab import metrics as mt
from arblab.patterns.base import Pattern
from arblab.types import MarketData, PatternOutput
from arblab.utils import held, traded


# --------------------------------------------------------------------------------------------------------------
# fixtures
# --------------------------------------------------------------------------------------------------------------
def make_md(n: int = 900, k: int = 4, phi: float = 0.25, seed: int = 7) -> MarketData:
    """Tiny panel. Stock returns follow r_t = phi * r_{t-1} + eps, so one-day momentum has a real edge."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2018-01-01", periods=n)
    tick = [f"S{i}" for i in range(k)]
    eps = rng.normal(0.0, 0.01, (n, k))
    r = np.zeros((n, k))
    for t in range(1, n):
        r[t] = phi * r[t - 1] + eps[t]
    close = pd.DataFrame(100.0 * np.exp(np.cumsum(r, axis=0)), index=dates, columns=tick)
    dv = pd.DataFrame(1e7 * np.exp(rng.normal(0.0, 0.3, (n, k))), index=dates, columns=tick)
    w = pd.DataFrame(1.0 / k, index=dates, columns=tick)
    idx = pd.Series(100.0 * np.exp(np.cumsum(r.mean(axis=1))), index=dates)
    const = lambda v: pd.Series(v, index=dates)  # noqa: E731
    md = MarketData(dates=dates, close=close, dollar_volume=dv, index_level=idx, index_weights=w, etf_price=idx / 10,
                    etf_nav=idx / 10, fut_price=idx, fut_dte=const(30.0), rate=const(0.03),
                    index_div_yield=const(0.015))
    md.validate()
    return md


class StubCost:
    """Flat cost per unit notional traded, summed over legs."""

    def __init__(self, bps: float = 1.0):
        self.bps = bps

    def apply(self, out: PatternOutput, md: MarketData, capital_usd: float):
        total = sum(v.abs() for v in out.turnover.values()) * self.bps * 1e-4
        return SimpleNamespace(net=out.gross - total, total=total, spread=total)


def _output(name: str, pos: pd.DataFrame, ret: pd.DataFrame, params: dict) -> PatternOutput:
    pos = pos.fillna(0.0)
    return PatternOutput(pattern=name, gross=(held(pos) * ret).fillna(0.0), turnover={"stock": traded(pos)},
                         signal=pos, params=params)


class EdgePattern(Pattern):
    """Momentum on the trailing `lookback`-day return. lookback=1 captures the planted AR(1) edge."""

    name = "stub_edge"
    legs = ("stock",)

    @classmethod
    def default_params(cls) -> dict:
        return {"lookback": 1}

    @classmethod
    def param_grid(cls) -> list[dict]:
        return [{"lookback": 1}, {"lookback": 10}, {"lookback": 40}]

    def run(self, md: MarketData) -> PatternOutput:
        ret = md.close.pct_change()
        pos = np.sign(ret.rolling(self.params["lookback"]).sum())
        return _output(self.name, pos, ret, self.params)


class NoisePattern(Pattern):
    """Positions from the sign of iid dollar-volume noise: causal, no edge."""

    name = "stub_noise"
    legs = ("stock",)

    @classmethod
    def default_params(cls) -> dict:
        return {"lag": 0}

    @classmethod
    def param_grid(cls) -> list[dict]:
        return [{"lag": i} for i in range(6)]

    def run(self, md: MarketData) -> PatternOutput:
        x = np.log(md.dollar_volume).shift(self.params["lag"])
        pos = np.sign(x - x.expanding(5).median())
        return _output(self.name, pos, md.close.pct_change(), self.params)


class PeekPattern(Pattern):
    """Deliberately uses tomorrow's return. Must fail the truncation test."""

    name = "stub_peek"
    legs = ("stock",)

    def run(self, md: MarketData) -> PatternOutput:
        ret = md.close.pct_change()
        return _output(self.name, np.sign(ret.shift(-1)), ret, self.params)


class NeedsOptions(Pattern):
    name = "stub_needs_iv"
    requires = ("iv30",)

    def run(self, md: MarketData) -> PatternOutput:  # pragma: no cover
        raise AssertionError("must be skipped")


@pytest.fixture(scope="module")
def md() -> MarketData:
    return make_md()


def iid(n: int, mu: float = 0.0, sd: float = 0.01, seed: int = 0) -> pd.Series:
    return pd.Series(np.random.default_rng(seed).normal(mu, sd, n))


# --------------------------------------------------------------------------------------------------------------
# metrics: basics
# --------------------------------------------------------------------------------------------------------------
def test_basic_stats_hand_computed():
    r = pd.Series([0.01, -0.02, 0.03, 0.0, np.nan, 0.01])
    x = np.array([0.01, -0.02, 0.03, 0.0, 0.01])
    assert mt.sharpe(r) == pytest.approx(x.mean() / x.std(ddof=1) * np.sqrt(252))
    assert mt.sortino(r) == pytest.approx(x.mean() / np.sqrt((0.02**2) / 5) * np.sqrt(252))
    assert mt.max_drawdown(r) == pytest.approx(0.02)
    assert mt.max_drawdown(r, compound=True) == pytest.approx(0.02)
    assert mt.calmar(r) == pytest.approx(x.mean() * 252 / 0.02)
    assert mt.hit_rate(r) == pytest.approx(3 / 4)
    assert mt.sharpe(pd.Series([0.01, 0.01, 0.01])) == 0.0
    assert mt.sharpe(pd.Series([], dtype=float)) == 0.0
    assert np.isnan(mt.hit_rate(pd.Series([0.0, 0.0])))


def test_skew_kurtosis_normal_and_summary():
    r = iid(200_000, seed=1)
    assert abs(mt.skewness(r)) < 0.03
    assert mt.kurtosis(r) == pytest.approx(3.0, abs=0.06)
    assert mt.kurtosis(r, excess=True) == pytest.approx(0.0, abs=0.06)
    s = mt.summary(iid(1000, mu=0.001, seed=2))
    assert {"sharpe", "sortino", "max_drawdown", "calmar", "hit_rate", "skew", "kurtosis", "psr", "n_obs"} <= set(s)
    assert s["n_obs"] == 1000 and s["sharpe"] > 0 and 0.5 < s["psr"] <= 1.0


def test_turnover_stats():
    gross = pd.Series([0.002, 0.0, 0.002, 0.0])
    turn = pd.Series([1.0, 0.0, 1.0, 0.0])
    net = gross - turn * 5e-4
    ts = mt.turnover_stats(gross, net, turn)
    assert ts["gross_bps_per_turn"] == pytest.approx(20.0)
    assert ts["cost_bps_per_turn"] == pytest.approx(5.0)
    assert ts["net_bps_per_turn"] == pytest.approx(15.0)
    assert ts["annual_turnover"] == pytest.approx(126.0)
    assert ts["avg_holding_days"] == pytest.approx(4.0)


# --------------------------------------------------------------------------------------------------------------
# metrics: PSR / DSR / MinTRL
# --------------------------------------------------------------------------------------------------------------
def test_psr_zero_edge_is_one_half():
    r = iid(2000, seed=3)
    assert mt.psr(r - r.mean()) == pytest.approx(0.5, abs=1e-9)
    vals = [mt.psr(iid(500, seed=s)) for s in range(300)]
    assert np.mean(vals) == pytest.approx(0.5, abs=0.05)           # PSR is uniform under the null
    assert np.mean(np.array(vals) > 0.95) == pytest.approx(0.05, abs=0.04)


def test_psr_formula_and_monotonicity():
    r = iid(1000, mu=0.0008, seed=4)
    x = r.to_numpy()
    sr = x.mean() / x.std(ddof=1)
    from scipy import stats
    g3, g4 = stats.skew(x), stats.kurtosis(x, fisher=False)
    want = stats.norm.cdf((sr - 0.02) * np.sqrt(999) / np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr**2))
    assert mt.psr(r, 0.02) == pytest.approx(want)
    assert mt.psr(r, 0.0) > mt.psr(r, 0.02) > mt.psr(r, 0.1)
    # negative skew and fat tails lower confidence in the same positive Sharpe
    z = np.random.default_rng(5).standard_normal(4000)
    sym = z
    neg = -(np.exp(0.5 * z) - np.exp(0.125))                      # left-skewed, fat-tailed
    scale = lambda v, s: (v - v.mean()) / v.std(ddof=1) + s  # noqa: E731
    assert mt.psr(scale(neg, 0.05)) < mt.psr(scale(sym, 0.05))


def test_expected_max_sharpe_matches_simulation():
    assert mt.expected_max_sharpe(1, 1.0) == 0.0
    sim = np.random.default_rng(6).standard_normal((20000, 100)).max(axis=1).mean()
    assert mt.expected_max_sharpe(100, 1.0) == pytest.approx(sim, rel=0.03)
    assert mt.expected_max_sharpe(100, 0.04) == pytest.approx(0.2 * mt.expected_max_sharpe(100, 1.0))
    assert mt.expected_max_sharpe(1000, 1.0) > mt.expected_max_sharpe(100, 1.0)


def test_dsr_decreases_with_trials():
    r = iid(1000, mu=0.001, seed=7)
    v = [mt.dsr(r, n, 0.001) for n in (1, 2, 10, 100, 10_000)]
    assert v[0] == pytest.approx(mt.psr(r))
    assert all(a > b for a, b in zip(v, v[1:]))
    assert mt.dsr(r, 100) == pytest.approx(mt.psr(r, mt.expected_max_sharpe(100, 1 / 999)))
    # the best of many pure-noise trials looks good on PSR but not on DSR
    trials = np.random.default_rng(8).normal(0, 0.01, (1000, 200))
    sr = trials.mean(axis=0) / trials.std(axis=0, ddof=1)
    best = trials[:, sr.argmax()]
    assert mt.psr(best) > 0.97
    assert mt.dsr(best, 200, sr.var(ddof=1)) < 0.9


def test_min_track_record_length():
    r = iid(2000, mu=0.001, seed=9)
    n_min = mt.min_track_record_length(r, 0.0, 0.95)
    assert np.isfinite(n_min) and n_min > 1
    # consistency with PSR: at exactly n_min observations PSR equals the confidence level
    x = r.to_numpy()
    sr = x.mean() / x.std(ddof=1)
    from scipy import stats
    g3, g4 = stats.skew(x), stats.kurtosis(x, fisher=False)
    assert stats.norm.cdf(sr * np.sqrt(n_min - 1) / np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr**2)) == pytest.approx(0.95)
    assert mt.min_track_record_length(-r) == float("inf")


# --------------------------------------------------------------------------------------------------------------
# metrics: PBO, half-life, bootstrap, shrinkage, BH
# --------------------------------------------------------------------------------------------------------------
def test_pbo_noise_vs_dominant():
    rng = np.random.default_rng(10)
    idx = pd.bdate_range("2015-01-01", periods=1000)
    noise = pd.DataFrame(rng.normal(0, 0.01, (1000, 30)), index=idx)
    res = mt.pbo_cscv(noise, n_splits=10)
    assert res["n_combos"] == 252 and len(res["logits"]) == 252
    pbos = [mt.pbo_cscv(pd.DataFrame(np.random.default_rng(s).normal(0, 0.01, (1000, 30))))["pbo"] for s in range(12)]
    assert 0.35 < np.mean(pbos) < 0.75                            # no config is truly better: about one half
    dom = noise.copy()
    dom[0] = dom[0] + 0.003                                       # one config with a real edge
    rd = mt.pbo_cscv(dom, n_splits=10)
    assert rd["pbo"] < 0.05 and rd["prob_oos_loss"] < 0.05
    assert rd["pbo"] < np.mean(pbos)
    assert np.isnan(mt.pbo_cscv(noise.iloc[:, :1])["pbo"])
    assert mt.pbo_cscv(noise, n_splits=11)["n_splits"] == 10


def test_pbo_matches_naive_loop():
    rng = np.random.default_rng(11)
    x = rng.normal(0, 0.01, (120, 5))
    res = mt.pbo_cscv(pd.DataFrame(x), n_splits=4)
    from itertools import combinations
    from scipy.stats import rankdata
    blocks = np.split(x, 4)
    logits = []
    for c in combinations(range(4), 2):
        a = np.vstack([blocks[i] for i in c])
        b = np.vstack([blocks[i] for i in range(4) if i not in c])
        best = (a.mean(0) / a.std(0, ddof=1)).argmax()
        w = rankdata(b.mean(0) / b.std(0, ddof=1))[best] / 6.0
        logits.append(np.log(w / (1 - w)))
    assert np.allclose(res["logits"], logits)


def test_alpha_half_life():
    rng = np.random.default_rng(12)
    t = np.arange(1500)
    decaying = 0.004 * np.exp(-np.log(2) / 150 * t) + rng.normal(0, 0.004, 1500)
    hl = mt.alpha_half_life(decaying)
    assert 90 < hl < 250
    assert mt.alpha_half_life(0.001 + rng.normal(0, 0.004, 1500)) == float("inf")   # steady edge
    assert mt.alpha_half_life(rng.normal(0, 0.004, 1500)) == float("inf")           # no edge
    assert mt.alpha_half_life(decaying[:20]) == float("inf")


def test_bootstrap_sharpe_ci():
    r = iid(1500, mu=0.001, seed=13)
    lo, hi = mt.bootstrap_sharpe_ci(r, block=10, n=500, seed=1)
    assert lo < mt.sharpe(r) < hi
    assert (lo, hi) == mt.bootstrap_sharpe_ci(r, block=10, n=500, seed=1)
    assert (lo, hi) != mt.bootstrap_sharpe_ci(r, block=10, n=500, seed=2)
    # width is close to the asymptotic iid standard error: 2 * 1.96 * sqrt(252 / n)
    assert (hi - lo) == pytest.approx(2 * 1.96 * np.sqrt(252 / 1500), rel=0.25)
    assert mt.bootstrap_sharpe_ci(r, n=300, ci=0.5)[1] - mt.bootstrap_sharpe_ci(r, n=300, ci=0.5)[0] < hi - lo


def test_shrink_means():
    m = pd.Series([0.0, 1.0, 2.0, 3.0, 10.0], index=list("abcde"))
    out = mt.shrink_means(m, np.full(5, 1.0))
    tau2 = m.var(ddof=1) - 1.0
    want = m.mean() + tau2 / (tau2 + 1.0) * (m - m.mean())
    assert isinstance(out, pd.Series) and list(out.index) == list("abcde")
    assert np.allclose(out, want)
    assert (np.abs(out - m.mean()) < np.abs(m - m.mean())).all()
    # noise dominates: everything collapses to the group mean
    assert np.allclose(mt.shrink_means(np.array([1.0, 2.0, 3.0]), np.array([10.0, 10.0, 10.0])), 2.0)
    # noisier estimates are shrunk harder; no noise means no shrinkage
    o = mt.shrink_means(np.array([-5.0, 0.0, 5.0, 5.0]), np.array([0.1, 0.1, 0.1, 3.0]))
    assert abs(o[3] - 5.0) > abs(o[2] - 5.0)
    assert np.allclose(mt.shrink_means(np.array([1.0, 5.0]), np.zeros(2)), [1.0, 5.0])
    assert np.isnan(mt.shrink_means(np.array([1.0, np.nan, 3.0]), np.ones(3))[1])


def test_benjamini_hochberg_known_example():
    p = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.060, 0.074, 0.205, 0.212, 0.216])
    assert mt.benjamini_hochberg(p, q=0.05).tolist() == [True, True] + [False] * 8
    # step-up: 0.04 > 0.05 * 3/4 fails alone, but 0.045 <= 0.05 * 4/4 rescues every smaller p-value
    assert mt.benjamini_hochberg(np.array([0.045, 0.01, 0.04, 0.02]), q=0.05).all()
    shuffled = pd.Series([0.9, 0.001, np.nan, 0.03, 0.02], index=list("vwxyz"))
    got = mt.benjamini_hochberg(shuffled, q=0.05)
    assert got.tolist() == [False, True, False, True, True] and list(got.index) == list("vwxyz")
    assert not mt.benjamini_hochberg(np.array([0.5, 0.6]), 0.05).any()
    # false discovery rate under the global null stays at or below q
    rng = np.random.default_rng(14)
    any_rej = [mt.benjamini_hochberg(rng.random(50), 0.1).any() for _ in range(400)]
    assert np.mean(any_rej) < 0.15


# --------------------------------------------------------------------------------------------------------------
# backtest: run_pattern
# --------------------------------------------------------------------------------------------------------------
def test_run_pattern_accounting(md):
    res = bt.run_pattern(EdgePattern(), md, StubCost(2.0))
    out = EdgePattern().run(md)
    assert res.gross.index.equals(md.dates) and list(res.gross.columns) == md.tickers
    assert np.allclose(res.net, res.gross - res.cost)
    assert np.allclose(res.cost, out.turnover["stock"] * 2e-4)
    assert np.allclose(res.portfolio_net, res.portfolio_gross - res.portfolio_cost)
    assert np.allclose(res.cost_components["spread"], res.portfolio_cost)
    # equal weight over active keys only
    t = 300
    act = res.active.iloc[t]
    assert act.any()
    assert res.portfolio_net.iloc[t] == pytest.approx(res.net.iloc[t][act].mean())
    assert metrics_sharpe_gap(res) > 0
    s = res.summary()
    assert s["sharpe"] < s["gross_sharpe"] and s["cost_bps_per_turn"] == pytest.approx(2.0)


def metrics_sharpe_gap(res: bt.BacktestResult) -> float:
    return mt.sharpe(res.portfolio_gross) - mt.sharpe(res.portfolio_net)


def test_portfolio_ignores_inactive_keys(md):
    class OneKey(Pattern):
        name = "stub_one_key"

        def run(self, m: MarketData) -> PatternOutput:
            ret = m.close.pct_change()
            pos = pd.DataFrame(0.0, index=m.dates, columns=m.tickers)
            pos.iloc[100:200, 0] = 1.0
            return _output(self.name, pos, ret, {})

    res = bt.run_pattern(OneKey(), md, StubCost(0.0))
    assert res.n_active.max() == 1
    assert np.allclose(res.portfolio_gross, res.gross.iloc[:, 0])           # not diluted by 3 flat keys
    assert (res.portfolio_gross.iloc[:101] == 0).all() and (res.portfolio_gross.iloc[201:] == 0).all()
    assert res.portfolio_gross.iloc[101] == pytest.approx(md.close.pct_change().iloc[101, 0])  # earns t -> t+1


# --------------------------------------------------------------------------------------------------------------
# backtest: truncation invariance
# --------------------------------------------------------------------------------------------------------------
def test_truncation_check(md):
    good = bt.truncation_check(EdgePattern(), md, n_cuts=3, seed=0)
    assert good and good.ok and len(good.cuts) == 3 and not good.failures
    assert max(good.max_abs_diff.values()) <= 1e-9
    assert bt.truncation_check(NoisePattern(lag=2), md)
    bad = bt.truncation_check(PeekPattern(), md, n_cuts=3, seed=0)
    assert not bad and not bad.ok and bad.failures
    assert bt.truncation_check(EdgePattern(), md, seed=1).cuts != good.cuts


def test_truncation_check_catches_full_sample_fit(md):
    class FullSampleZ(Pattern):
        name = "stub_full_sample"

        def run(self, m: MarketData) -> PatternOutput:
            ret = m.close.pct_change()
            z = (ret - ret.mean()) / ret.std()                       # full-sample normalization: lookahead
            return _output(self.name, z.clip(-1, 1), ret, {})

    assert not bt.truncation_check(FullSampleZ(), md)


# --------------------------------------------------------------------------------------------------------------
# backtest: ledger and walk-forward
# --------------------------------------------------------------------------------------------------------------
def test_trial_ledger_persists(tmp_path):
    path = tmp_path / "sub" / "trials.json"
    led = bt.TrialLedger(path)
    led.record_many("a", [{"x": 1}, {"x": 2}], [0.01, 0.03])
    led.record_many("b", [{"y": 1}], [0.02])
    assert led.total == 3 and led.count("a") == 2
    led.record_many("a", [{"x": 1}], [0.011])                        # same config again: not a new trial
    assert led.total == 3 and led.n_evaluations == 4
    again = bt.TrialLedger(path)
    assert again.total == 3 and again.n_evaluations == 4
    assert again.var_sr() == pytest.approx(np.var([0.011, 0.03, 0.02], ddof=1))
    assert json.loads(path.read_text())["total"] == 3
    strict = bt.TrialLedger(path, count_repeats=True)
    assert strict.total == 4
    assert bt.TrialLedger().var_sr() is None


def test_walk_forward_edge_pattern(md, tmp_path):
    led = bt.TrialLedger(tmp_path / "t.json")
    wf = bt.walk_forward(EdgePattern, md, StubCost(1.0), train_days=252, test_days=63, step=63, ledger=led)
    n = len(md.dates)
    assert wf.n_folds == int(np.ceil((n - 252) / 63))
    assert wf.oos_net.index.equals(md.dates[252:]) and wf.oos_net.index.is_unique
    assert wf.oos_net_by_key.index.equals(wf.oos_net.index) and list(wf.oos_net_by_key.columns) == md.tickers
    assert (np.array(wf.chosen) == 0).all() and wf.live_params == {"lookback": 1}
    assert wf.oos_sharpe > 2.0 and wf.psr > 0.99 and wf.dsr > 0.95
    assert wf.n_trials_run == 3 and wf.n_trials_cumulative == 3 and led.total == 3
    assert wf.returns_matrix.shape == (n, 3)
    assert wf.sharpe_gap == pytest.approx(wf.is_sharpe - wf.oos_sharpe)
    # OOS rows are exactly the chosen config's returns on those rows
    assert np.allclose(wf.oos_net, wf.results[0].portfolio_net.iloc[252:])
    assert wf.pbo()["pbo"] < 0.1
    assert wf.summary()["n_folds"] == wf.n_folds
    # a second pattern adds to the cumulative count, and persisted counts survive a reload
    wf2 = bt.walk_forward(NoisePattern, md, StubCost(1.0), train_days=252, ledger=bt.TrialLedger(tmp_path / "t.json"))
    assert wf2.n_trials_cumulative == 9
    assert bt.TrialLedger(tmp_path / "t.json").total == 9


def test_walk_forward_noise_pattern(md):
    led = bt.TrialLedger()
    wf = bt.walk_forward(NoisePattern, md, StubCost(1.0), train_days=252, ledger=led)
    assert wf.dsr < 0.9 and abs(wf.oos_sharpe) < 2.0
    assert wf.is_sharpe > wf.oos_sharpe                              # picking the best of 6 noise configs
    assert wf.sharpe_gap > 0
    assert len(set(wf.chosen)) > 1                                   # selection is unstable on noise
    # more recorded trials deflate the same OOS series further
    big = bt.TrialLedger()
    rng = np.random.default_rng(0)
    big.record_many("other", [{"i": i} for i in range(500)], rng.normal(0, 0.04, 500))
    wf_big = bt.walk_forward(NoisePattern, md, StubCost(1.0), train_days=252, ledger=big)
    assert wf_big.n_trials_cumulative == 506 and wf_big.dsr < wf.dsr
    assert np.allclose(wf_big.oos_net, wf.oos_net)


def test_walk_forward_selection_is_causal(md):
    """Fold choices and OOS returns on rows <= t must not change when the panel is cut at t."""
    kw = dict(train_days=252, test_days=63, step=63)
    full = bt.walk_forward(NoisePattern, md, StubCost(1.0), ledger=bt.TrialLedger(), **kw)
    cut = 252 + 63 * 5 - 1
    part = bt.walk_forward(NoisePattern, md.upto(cut), StubCost(1.0), ledger=bt.TrialLedger(), **kw)
    assert part.n_folds == 5 and part.chosen == full.chosen[:5]
    assert np.allclose(part.oos_net, full.oos_net.loc[part.oos_net.index])


def test_walk_forward_objectives_and_edge_cases(md):
    led = bt.TrialLedger()
    for obj in ("net_mean", "gross_sharpe", "net_sortino", lambda r: float(r.mean())):
        wf = bt.walk_forward(EdgePattern, md, StubCost(1.0), train_days=252, objective=obj, ledger=led)
        assert (np.array(wf.chosen) == 0).all()
    # review fix (statistics): each objective is a different way of running the walk-forward, so each
    # adds len(grid) trials. The old expectation (3, objectives are free) was the defect: tuning the
    # walk-forward itself could not raise the deflation hurdle.
    assert led.total == 12
    again = bt.walk_forward(EdgePattern, md, StubCost(1.0), train_days=252, objective="net_mean", ledger=led)
    assert led.total == 12 and again.n_trials_cumulative == 12       # identical rerun: no new trial
    with pytest.raises(ValueError):
        bt.walk_forward(EdgePattern, md, StubCost(), objective="bogus", ledger=led)
    with pytest.raises(ValueError):
        bt.walk_forward(EdgePattern, md, StubCost(), test_days=63, step=21, ledger=led)
    short = bt.walk_forward(EdgePattern, md.upto(100), StubCost(), train_days=252, ledger=led)
    assert short.n_folds == 0 and short.oos_net.empty and np.isnan(short.dsr)
    exp = bt.walk_forward(EdgePattern, md, StubCost(1.0), train_days=252, expanding=True, ledger=led)
    assert (exp.folds["train_start"] == md.dates[0]).all()
    gap = bt.walk_forward(EdgePattern, md, StubCost(1.0), train_days=252, test_days=21, step=63, ledger=led)
    assert len(gap.oos_net) < len(exp.oos_net) and gap.oos_net.index.is_unique


def test_evaluate_all(md):
    led = bt.TrialLedger()
    res = bt.evaluate_all(md, StubCost(1.0), patterns=[EdgePattern, NoisePattern, NeedsOptions], ledger=led,
                          train_days=252)
    assert set(res) == {"stub_edge", "stub_noise"}                   # iv30 missing: skipped
    assert led.total == 9
    assert all(r.n_trials_cumulative == 9 for r in res.values())     # order independent deflation
    assert res["stub_edge"].dsr > 0.95 > res["stub_noise"].dsr
    by_name = bt.evaluate_all(md, StubCost(1.0), patterns={"e": EdgePattern}, ledger=bt.TrialLedger(), train_days=252)
    assert list(by_name) == ["e"]
