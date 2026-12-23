"""Tests for the self-adaptation layer (arblab.adapt). Fixtures are small and synthetic."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from arblab.adapt.bandit import Allocator, AllocatorConfig
from arblab.adapt.controller import AdaptiveController, ControllerConfig, portfolio_returns
from arblab.adapt.drift import (CusumDetector, DrawdownGuard, PageHinkley, RealityGap, SharpeDecayMonitor,
                                _deflated_sharpe_prob, _expected_max_sharpe, _psr, _sharpe,
                                expected_max_drawdown)
from arblab.adapt.lifecycle import Evidence, Gates, State, StrategyRecord, advance
from arblab.adapt.regime import LABELS, RegimeDetector, RegimeLedger, regime_multiplier, regime_stats

VOL = 0.01


def _dates(n: int) -> pd.DatetimeIndex:
    return pd.bdate_range("2015-01-01", periods=n)


# ----------------------------------------------------------------------------- stats helpers
def test_stats_helpers():
    x = np.random.default_rng(0).normal(0.001, 0.01, 1000)
    sr = _sharpe(x)
    assert sr == pytest.approx(x.mean() / x.std(ddof=1))
    assert _psr(0.0, 500) == pytest.approx(0.5)
    assert _psr(0.1, 500) > 0.98
    assert _psr(0.1, 500, skew=-2.0, kurt=12.0) < _psr(0.1, 500)       # fat left tail lowers confidence
    assert _expected_max_sharpe(1, 0.05) == 0.0
    assert _expected_max_sharpe(100, 0.05) > _expected_max_sharpe(10, 0.05) > 0
    assert _expected_max_sharpe(100, 0.05) == pytest.approx(0.05 * 2.53, rel=0.02)
    assert _deflated_sharpe_prob(0.1, 500, n_trials=1) == pytest.approx(_psr(0.1, 500))
    assert _deflated_sharpe_prob(0.1, 500, n_trials=50) < _deflated_sharpe_prob(0.1, 500, n_trials=2)


# ----------------------------------------------------------------------------- regime
def _index_returns(n: int = 1200, seed: int = 1) -> pd.Series:
    rng = np.random.default_rng(seed)
    vol = np.full(n, 0.008)
    vol[500:560] = 0.035          # crisis block
    vol[900:1000] = 0.004         # calm block
    return pd.Series(rng.standard_normal(n) * vol, index=_dates(n))


def test_regime_labels_and_causality():
    r = _index_returns()
    det = RegimeDetector()
    lab = det.classify(r)
    assert set(lab.unique()) <= set(LABELS)
    assert (lab.iloc[:60] == "normal").all()
    assert (lab.iloc[515:555] == "crisis").mean() > 0.8
    assert (lab.iloc[930:1000] == "calm").mean() > 0.5
    # truncation invariance: labels up to t do not depend on data after t
    for cut in (300, 530, 950):
        pd.testing.assert_series_equal(det.classify(r.iloc[:cut]), lab.iloc[:cut])
    # dwell: a move to lower severity needs more than min_dwell days in state
    code = lab.map({k: i for i, k in enumerate(LABELS)}).to_numpy()
    chg = np.flatnonzero(np.diff(code) != 0) + 1
    down = [c for c in chg if code[c] < code[c - 1]]
    prev = {c: chg[chg < c].max() if (chg < c).any() else 0 for c in down}
    assert all(c - prev[c] > det.config.min_dwell for c in down)
    # optional inputs are accepted
    iv = (r.abs().ewm(halflife=10).mean() * 20).rename("iv")
    corr = pd.Series(0.3, index=r.index)
    assert len(det.classify(r, iv, corr)) == len(r)


def test_regime_stats_and_multiplier():
    n = 800
    idx = _dates(n)
    rng = np.random.default_rng(3)
    lab = pd.Series(np.where(np.arange(n) % 200 < 100, "calm", "stressed"), index=idx)
    known = lab.shift(1)                                  # label known when the position was set
    good_in_calm = pd.Series(rng.standard_normal(n) * VOL, index=idx) + np.where(known == "calm", 0.004, -0.004)
    flat = pd.Series(rng.standard_normal(n) * VOL + 0.001, index=idx)
    rets = pd.DataFrame({"a|X": good_in_calm, "b": flat})
    st = regime_stats(rets, lab)
    assert st.loc[("a|X", "calm"), "mean"] > 0.002 > -0.002 > st.loc[("a|X", "stressed"), "mean"]
    assert st.loc[("a|X", "calm"), "obs"] + st.loc[("a|X", "stressed"), "obs"] == st.loc[("a|X", "all"), "obs"] == n - 1
    m_calm = regime_multiplier(st, "calm")
    m_str = regime_multiplier(st, "stressed")
    assert 1.0 < m_calm["a|X"] <= 1.5 and 0.0 <= m_str["a|X"] < 0.5
    assert ((m_calm >= 0) & (m_calm <= 1.5)).all()
    # shrinkage toward 1 with few observations in the regime
    few = regime_stats(rets.iloc[:108], lab.iloc[:108])   # only 7 stressed observations
    assert regime_multiplier(few.xs("a|X", level=0), "stressed") > 0.85
    assert regime_multiplier(st.xs("a|X", level=0), "crisis") == 1.0   # never observed
    # online ledger equals the batch computation
    led = RegimeLedger()
    for t in range(1, n):
        led.update(lab.iloc[t - 1], rets.iloc[t])
    led = RegimeLedger.from_state(json.loads(json.dumps(led.to_state())))
    pd.testing.assert_frame_equal(led.stats(), st, check_exact=False, rtol=1e-9)
    assert led.multipliers("stressed") == pytest.approx(m_str.to_dict())


# ----------------------------------------------------------------------------- bandit
def _flip_returns(n: int = 1200, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, 4)) * VOL
    x[: n // 2, 0] += 0.2 * VOL      # 'a|X' good first half (daily Sharpe +0.2)
    x[n // 2:, 0] -= 0.2 * VOL       # then its mean flips negative
    x[:, 1] += 0.05 * VOL
    return pd.DataFrame(x, index=_dates(n), columns=["a|X", "a|Y", "b|X", "c"])


@pytest.mark.parametrize("policy", ["thompson", "hedge"])
def test_allocator_shifts_and_caps(policy):
    rets = _flip_returns()
    cfg = AllocatorConfig(forgetting=0.98, max_weight=0.4, max_group_weight=0.5)
    al = Allocator(policy, cfg)
    hist = []
    for d, row in rets.iterrows():
        al.update(d, row)
        hist.append(al.weights())
    w = pd.DataFrame(hist, index=rets.index)
    n = len(rets)
    first = w.iloc[n // 2 - 150: n // 2].mean()
    last = w.iloc[-150:].mean()
    assert first["a|X"] > first[["b|X", "c"]].max()               # tilted to the genuinely better arm
    assert first["a|X"] > 0.25
    assert last["a|X"] < 0.10 and last["a|X"] < 0.3 * first["a|X"]  # and away after the flip
    assert (w >= -1e-12).all().all()
    assert (w.max() <= cfg.max_weight + 1e-9).all()
    assert (w[["a|X", "a|Y"]].sum(axis=1) <= cfg.max_group_weight + 1e-9).all()
    assert (w.sum(axis=1) <= 1 + 1e-9).all()
    # turnover band: fewer trading days and less turnover than the same allocator without a band
    free = Allocator(policy, AllocatorConfig(forgetting=0.98, max_weight=0.4, max_group_weight=0.5, turnover_band=0.0))
    hist0 = []
    for d, row in rets.iterrows():
        free.update(d, row)
        hist0.append(free.weights())
    w0 = pd.DataFrame(hist0, index=rets.index)
    to, to0 = w.diff().abs().sum(axis=1), w0.diff().abs().sum(axis=1)
    assert (to > 0).mean() < 0.75 * (to0 > 0).mean() and to.sum() < to0.sum()


def test_allocator_cash_when_nothing_works_and_eligibility():
    rng = np.random.default_rng(5)
    n = 500
    rets = pd.DataFrame(rng.standard_normal((n, 3)) * VOL - 0.3 * VOL, index=_dates(n), columns=["a", "b", "c"])
    for policy in ("thompson", "hedge"):
        al = Allocator(policy, AllocatorConfig(forgetting=0.99))
        for d, row in rets.iterrows():
            al.update(d, row, eligible=["a", "b"])
        w = al.weights()
        assert w["c"] == 0.0                         # not eligible
        assert w.sum() < 0.25                        # negative means -> mostly cash


def test_allocator_state_round_trip():
    rets = _flip_returns(300)
    for policy in ("thompson", "hedge"):
        a = Allocator(policy)
        for d, row in rets.iloc[:200].iterrows():
            a.update(d, row)
        b = Allocator.from_state(json.loads(json.dumps(a.to_state())))
        pd.testing.assert_series_equal(a.weights(), b.weights())
        for d, row in rets.iloc[200:].iterrows():
            wa, wb = a.update(d, row), b.update(d, row)
        pd.testing.assert_series_equal(wa, wb)
        assert a.to_state() == b.to_state()


# ----------------------------------------------------------------------------- drift
@pytest.mark.parametrize("cls", [PageHinkley, CusumDetector])
def test_mean_shift_detectors(cls):
    mu, sd, n = 0.001, VOL, 500
    false_alarms, detected, delays = 0, 0, []
    for seed in range(100):
        rng = np.random.default_rng(seed)
        quiet = cls(mean=mu, std=sd)
        false_alarms += any([quiet.update(x) for x in rng.normal(mu, sd, n)])
        det = cls(mean=mu, std=sd)
        x = np.concatenate([rng.normal(mu, sd, 250), rng.normal(mu - 1.0 * sd, sd, 150)])
        fired = np.array([det.update(v) for v in x])
        if fired.any() and fired.argmax() >= 250:
            detected += 1
            delays.append(fired.argmax() - 250)
    assert false_alarms / 100 <= 0.10            # stationary noise: at most 10% of 500-day paths alarm
    assert detected >= 97                        # planted 1-sigma drop is caught
    assert np.median(delays) < 45
    d = cls(mean=mu, std=sd)
    for v in np.full(60, mu - 2 * sd):
        d.update(v)
    assert d.alarm
    d2 = cls.from_state(json.loads(json.dumps(d.to_state())))
    assert d2.alarm and d2.statistic == d.statistic
    d.reset()
    assert not d.alarm and d.statistic == 0.0


def test_sharpe_decay_monitor():
    mu, sd = 0.0015, VOL
    fa = 0
    for seed in range(100):
        rng = np.random.default_rng(1000 + seed)
        m = SharpeDecayMonitor(backtest_sharpe=mu / sd, backtest_n=1000)
        fa += any([m.update(x) for x in rng.normal(mu, sd, 300)])
    assert fa / 100 <= 0.10
    rng = np.random.default_rng(7)
    m = SharpeDecayMonitor(backtest_sharpe=mu / sd, backtest_n=1000)
    out = [m.update(x) for x in rng.normal(mu - 0.6 * sd, sd, 250)]
    assert any(out) and 0.0 <= m.probability() < 0.01
    m.reset()
    assert not m.alarm and m.probability() == 1.0


def test_drawdown_guard_and_expected_mdd():
    # zero drift: E[MDD] of a discrete Gaussian walk is a little below sqrt(pi/2) * sigma * sqrt(T)
    e0 = expected_max_drawdown(0.0, VOL, 252)
    assert 0.85 * 1.2533 * VOL * np.sqrt(252) < e0 < 1.2533 * VOL * np.sqrt(252)
    assert expected_max_drawdown(0.001, VOL, 252) < e0                 # positive drift shrinks drawdowns
    g = DrawdownGuard(mean=0.001, std=VOL, k=2.0)
    rng = np.random.default_rng(11)
    assert not any([g.update(x) for x in rng.normal(0.001, VOL, 252)])
    out = [g.update(-0.01) for _ in range(60)]
    assert out[-1] and g.drawdown > g.limit
    assert g.update(0.05)                                              # latched
    g.reset()
    assert not g.alarm


def test_reality_gap():
    rg = RealityGap(halflife=60, prior_obs=20)
    assert rg.cost_ratio("s") == 1.0
    for _ in range(5):
        rg.record("s", modeled_cost=1.0, realized_cost=2.0, expected_pnl=10.0, realized_pnl=6.0)
    few = rg.cost_ratio("s")
    for _ in range(400):
        rg.record("s", modeled_cost=1.0, realized_cost=2.0, expected_pnl=10.0, realized_pnl=6.0)
    many = rg.cost_ratio("s")
    assert 1.0 < few < many < 2.0 and many > 1.75                       # shrinks toward 1 with little data
    assert rg.pnl_ratio("s") == pytest.approx(0.6)
    assert rg.pnl_gap("s") == pytest.approx(-4.0)
    for _ in range(400):
        rg.record("t", 1.0, 10.0)
    assert rg.cost_multiplier("t") == 3.0                               # clipped
    rg2 = RealityGap.from_state(json.loads(json.dumps(rg.to_state())))
    assert rg2.cost_ratio() == pytest.approx(rg.cost_ratio())
    assert list(rg.summary().index) == ["s", "t"]


# ----------------------------------------------------------------------------- lifecycle
def test_lifecycle_gates():
    g = Gates()
    rec = StrategyRecord(id="p|K")
    day = iter(pd.bdate_range("2020-01-01", periods=2000).strftime("%Y-%m-%d"))
    ok = Evidence(dsr_prob=0.95, n_obs=300, pbo=0.2)
    # each failing input blocks INCUBATE -> PAPER
    for bad in (Evidence(dsr_prob=0.89, n_obs=300, pbo=0.2), Evidence(dsr_prob=0.95, n_obs=249, pbo=0.2),
                Evidence(dsr_prob=0.95, n_obs=300, pbo=0.36), Evidence(dsr_prob=0.95, n_obs=300)):
        assert advance(rec, next(day), bad, g) is None and rec.state == "INCUBATE"
    assert advance(rec, next(day), ok, g)["to"] == "PAPER" and rec.capital_multiplier == 0.0
    # PAPER needs 40 days, quiet monitor, cost ratio <= 1.5
    for _ in range(39):
        assert advance(rec, next(day), Evidence(), g) is None
    assert advance(rec, next(day), Evidence(sharpe_alarm=True), g) is None
    assert advance(rec, next(day), Evidence(cost_ratio=1.6), g) is None
    assert advance(rec, next(day), Evidence(cost_ratio=1.4), g)["to"] == "LIVE"
    assert rec.capital_multiplier == 1.0
    # LIVE -> PROBATION on any drift alarm
    assert advance(rec, next(day), Evidence(), g) is None
    tr = advance(rec, next(day), Evidence(drift_alarms=("cusum",)), g)
    assert tr["to"] == "PROBATION" and "cusum" in tr["reason"] and rec.capital_multiplier == 0.25
    # PROBATION -> LIVE after 20 clean days with positive mean
    for _ in range(19):
        assert advance(rec, next(day), Evidence(ret=0.001), g) is None
    assert advance(rec, next(day), Evidence(ret=0.001), g)["to"] == "LIVE"
    # again to PROBATION; clean days with a negative mean do not reinstate
    assert advance(rec, next(day), Evidence(drift_alarms=("page_hinkley",)), g)["to"] == "PROBATION"
    for _ in range(25):
        assert advance(rec, next(day), Evidence(ret=-0.001), g) is None
    # second alarm in probation retires
    assert advance(rec, next(day), Evidence(drift_alarms=("sharpe_decay",)), g)["to"] == "RETIRED"
    assert rec.capital_multiplier == 0.0
    # cooldown, then re-entry as a new trial
    for _ in range(g.cooldown_days - 1):
        assert advance(rec, next(day), ok, g) is None
    tr = advance(rec, next(day), ok, g)
    assert tr["to"] == "INCUBATE" and rec.trials == 2 and rec.alarms == 0
    assert [h["to"] for h in rec.history] == ["PAPER", "LIVE", "PROBATION", "LIVE", "PROBATION", "RETIRED", "INCUBATE"]
    assert all(h["reason"] for h in rec.history)
    assert StrategyRecord.from_dict(json.loads(json.dumps(rec.to_dict()))) == rec


def test_lifecycle_drawdown_guard_retires_from_probation():
    rec = StrategyRecord(id="x", state=State.LIVE.value)
    assert advance(rec, "2020-01-01", Evidence(drawdown_alarm=True))["to"] == "PROBATION"
    tr = advance(rec, "2020-01-02", Evidence(drawdown_alarm=True))
    assert tr["to"] == "RETIRED" and "drawdown" in tr["reason"]


# ----------------------------------------------------------------------------- controller
GOOD = ["basis|A", "nav|B", "resid|C"]
NOISE = ["lead|D", "disp|E", "skew|F"]
DECAY = "vrp|G"
SR = 0.12   # per-day Sharpe of the good strategies (about 1.9 annualized)


def _strategy_returns(n: int = 1500, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cols = GOOD + NOISE + [DECAY]
    x = rng.standard_normal((n, len(cols))) * VOL
    x[:, :3] += SR * VOL
    x[: n // 2, 6] += SR * VOL
    x[n // 2:, 6] -= 0.2 * VOL          # decays to a negative mean halfway
    return pd.DataFrame(x, index=_dates(n), columns=cols)


def _context() -> dict:
    bt = {s: {"mean": SR * VOL, "std": VOL, "n_obs": 750, "dsr_prob": 0.97, "pbo": 0.2} for s in GOOD + [DECAY]}
    bt.update({s: {"mean": 0.04 * VOL, "std": VOL, "n_obs": 750, "dsr_prob": 0.93, "pbo": 0.3} for s in NOISE})
    return {"backtest": bt}


def _sr(x: pd.Series) -> float:
    return float(x.mean() / x.std(ddof=1))


def test_controller_replay(tmp_path):
    rets = _strategy_returns()
    idx = pd.Series(np.random.default_rng(9).standard_normal(len(rets)) * 0.01, index=rets.index)
    ctx = {**_context(), "index_returns": idx}
    # cooldown longer than the sample so a retired strategy cannot re-enter incubation inside the test
    cfg = ControllerConfig()
    cfg.gates["cooldown_days"] = 5000
    ctl = AdaptiveController(tmp_path / "state.json", cfg)
    w, trans = ctl.replay(rets, ctx)
    assert list(w.index) == list(rets.index) and set(w.columns) == set(rets.columns)
    assert (w >= 0).all().all() and (w.sum(axis=1) <= 1 + 1e-9).all()
    # gates: nothing holds capital before PAPER (day 1) + 40 paper days
    assert (w.iloc[:40].sum(axis=1) == 0).all() and w.iloc[60:].sum(axis=1).min() > 0
    first = trans.groupby("strategy").head(2)
    assert (first.groupby("strategy")["to"].apply(list).map(lambda v: v == ["PAPER", "LIVE"])).all()
    # the decayed strategy is caught, after the decay started, and stripped of capital
    assert ctl.records[DECAY].state in ("PROBATION", "RETIRED")
    hit = trans[(trans.strategy == DECAY) & (trans.to == "PROBATION")]
    assert len(hit) and pd.Timestamp(hit.date.iloc[0]) > rets.index[len(rets) // 2]
    assert w[DECAY].iloc[-100:].mean() < 0.25 * w[DECAY].iloc[300:700].mean()
    assert all(ctl.records[s].state == "LIVE" for s in GOOD)
    assert trans.reason.str.len().min() > 0
    # adaptive book vs equal weight, same days
    live = slice(60, None)
    adaptive = portfolio_returns(w, rets).iloc[live]
    equal = rets.mean(axis=1).iloc[live]
    assert _sr(adaptive) >= _sr(equal) - 0.01
    assert _sr(adaptive) > 0.05
    # state and decision log on disk
    state = json.loads((tmp_path / "state.json").read_text())
    assert state["records"][DECAY]["state"] == ctl.records[DECAY].state
    lines = (tmp_path / "state.log.jsonl").read_text().strip().split("\n")
    assert len(lines) == len(rets)
    logged = [c for ln in lines for c in json.loads(ln)["changes"]]
    assert all(c.get("reason") for c in logged)
    assert {"lifecycle", "weight", "registered"} <= {c["change"] for c in logged}


def test_controller_causality(tmp_path):
    rets = _strategy_returns(700, seed=2)
    cut = 450
    alt = rets.copy()
    alt.iloc[cut:] = np.random.default_rng(99).standard_normal(alt.iloc[cut:].shape) * 0.05 - 0.01
    wa, ta = AdaptiveController(tmp_path / "a.json").replay(rets, _context())
    wb, tb = AdaptiveController(tmp_path / "b.json").replay(alt, _context())
    pd.testing.assert_frame_equal(wa.iloc[:cut], wb.iloc[:cut])
    pd.testing.assert_frame_equal(ta[ta.date <= str(rets.index[cut - 1].date())],
                                  tb[tb.date <= str(rets.index[cut - 1].date())])
    assert not wa.iloc[cut + 50:].equals(wb.iloc[cut + 50:])
    # weights at close t earn t+1: portfolio return on day t uses weights from t-1 only
    pr = portfolio_returns(wa, rets)
    assert pr.iloc[100] == pytest.approx(float((wa.iloc[99] * rets.iloc[100]).sum()))


def test_controller_step_persistence_and_resume(tmp_path):
    rets = _strategy_returns(260, seed=4)
    ctx = _context()
    idx = np.random.default_rng(3).standard_normal(len(rets)) * 0.01
    full = AdaptiveController(tmp_path / "full.json")
    part = AdaptiveController(tmp_path / "part.json")
    out_full, out_part = [], []
    for i, (d, row) in enumerate(rets.iterrows()):
        day = {**ctx, "index_return": idx[i]}
        out_full.append(full.step(d, row, day).weights)
        if i == 150:                                   # restart from disk mid-way
            part = AdaptiveController(tmp_path / "part.json")
        out_part.append(part.step(d, row, day).weights)
    pd.testing.assert_frame_equal(pd.DataFrame(out_full), pd.DataFrame(out_part))
    assert json.loads((tmp_path / "full.json").read_text()) == json.loads((tmp_path / "part.json").read_text())
    with pytest.raises(ValueError):
        full.step(rets.index[-1], rets.iloc[-1], ctx)  # dates must increase


def test_controller_self_computed_gate_counts_trials(tmp_path):
    """Without caller evidence the controller deflates its own Sharpe by every trial it tracks."""
    rng = np.random.default_rng(21)
    n = 400
    rets = pd.DataFrame(rng.standard_normal((n, 6)) * VOL, index=_dates(n), columns=[f"n|{i}" for i in range(6)])
    rets["g|0"] = rng.standard_normal(n) * VOL + 0.25 * VOL
    ctl = AdaptiveController(tmp_path / "s.json", ControllerConfig(default_pbo=0.2))
    w, trans = ctl.replay(rets)
    assert ctl.records["g|0"].state in ("PAPER", "LIVE")
    assert all(ctl.records[c].state == "INCUBATE" for c in rets.columns if c.startswith("n|"))
    first = trans[trans.strategy == "g|0"].iloc[0]
    assert first.to == "PAPER" and pd.Timestamp(first.date) >= rets.index[249]   # n_obs >= 250 gate
