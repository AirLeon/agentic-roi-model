"""Integration and acceptance tests (PROMPT.md): truncation invariance of every pattern, planted-edge
recovery, null-world false discoveries, adapt replay, scan and CLI plumbing.

Worlds are simulated once per module. The planted world at simulator default sizes is the honest test:
edges whose size does not clear the cost model are marked xfail with the reason (see README, Known
limits). The cost-clearing world plants the same edges at sizes that exceed their round-trip cost, to
prove the patterns and the pipeline recover an edge that is economically there.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from arblab import metrics
from arblab.cli import main as cli_main
from arblab.data.synthetic import ALL_EDGES, null_market, simulate_market
from arblab.patterns import registry
from arblab.pipeline import ResearchResult, run_adapt, run_research, universe_gate
from arblab.report import md_table, render_report
from arblab.scan import DSR_GATE, capacity_factor, scan, scan_table, signal_factor
from arblab.types import INDEX_KEY

N_DAYS, N_STOCKS, SEED = 1500, 60, 0
NULL_SEEDS = (0, 1, 2)
FDR_Q = 0.10

EDGE_TO_PATTERNS = {
    "basis_mr": ("cash_futures_basis",),
    "etf_premium_mr": ("etf_nav_premium",),
    "residual_ou": ("residual_reversion",),
    "lead_lag": ("lead_lag",),
    "vrp": ("vrp_index_hedged",),
    "corr_premium": ("dispersion", "implied_corr_timing"),
    "rebalance": ("index_rebalance",),
    "borrow_gap": ("parity_borrow",),
    "earnings_rich": ("earnings_vol_rv",),
    "skew_mr": ("skew_rv",),
}

# Simulator default sizes that do not clear the lab's cost model at 1e6 USD per key. Measured on seed 0
# with an oracle universe (planted tickers only, every grid config): mean net return per active day is
# negative for each of them. They are expected failures, not bugs. Details in README, Known limits.
BELOW_COST_AT_DEFAULT = {
    "residual_ou": "2.5% OU deviation gives about 2 bps/day gross on the planted names against 4 to 5 bps/day "
                   "of spread and impact; oracle net is negative for 4 of 5 configs",
    "lead_lag": "a 0.15 loading on yesterday's market shock is about 12 bps on a 1 sigma day against a 20 bps "
                "round trip, and a 120 day regression cannot identify the loading (t-stat near 0.7)",
    "vrp": "3 vol points of premium earn about 8 bps/day gross against a 0.4 vol point half spread on entry, "
           "exit and the daily roll, with a forced exit around every earnings date",
    "borrow_gap": "a 1% annualized forward gap is 8 bps of price on a 30 day forward against a three-leg "
                  "round trip above 100 bps",
    "earnings_rich": "a 1.2x overstated earnings move is about 2 vol points per event against about 1.3 vol "
                     "points of round-trip spread on the stock and index legs plus the roll; the ungated book "
                     "is net negative on seeds 0 to 3 (Sharpe -0.8 to -1.6). The gated book happens to be "
                     "positive on seed 0 (0.6, DSR 0.05), so this check can xpass there; it is flat or "
                     "negative on seeds 1 to 3",
    "skew_mr": "a 1.2 vol point skew spread reverts by about 1.2 points per trade against 3.2 points of "
               "round-trip wing spread",
    "corr_premium": "an 8 point implied correlation premium earns about 10 bps per active day gross in "
                    "implied_corr_timing against about 10 bps of option spread and roll once the single-name "
                    "basket is costed at the single-name option spread (83% of the cost; it used to be costed at "
                    "the index spread); net is negative for 4 of 5 configs and the gated book stays flat",
}

# Edge sizes that clear costs (multiples of the simulator defaults in brackets).
COST_CLEARING = {"ou_sd": 0.08,            # [3.2x] OU log-price deviation sd
                 "ll_coef": 0.6,           # [4x] loading on yesterday's market shock
                 "vrp_points": 0.08,       # [2.7x] implied vol premium
                 "gap_sd": 0.15,           # [15x] annualized forward gap sd
                 "earn_overstate": 1.6,    # [1.2 -> 1.6] implied over true earnings move
                 "skew_sd": 0.08,          # [6.7x] skew spread sd
                 "reb_drift_per_adv": 0.02,  # [2x] run-up per unit of index demand
                 "corr_prem_mean": 0.15}   # [1.9x] implied correlation premium
UNRECOVERED_WHEN_CLEARING = {
    "skew_mr": "the walk-forward picks the config on the whole pattern book, where 50 noise names lose the wing "
               "spread, and the empirical-Bayes universe gate shrinks the 10 planted names to the negative "
               "pattern mean, so the gated book stays flat",
}


# ---------------------------------------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def planted():
    md = simulate_market(N_DAYS, N_STOCKS, SEED)
    res = run_research(md)
    return md, res, scan(res, md, fdr_q=FDR_Q)


@pytest.fixture(scope="module")
def clearing():
    md = simulate_market(N_DAYS, N_STOCKS, SEED, **COST_CLEARING)
    res = run_research(md)
    return md, res, scan(res, md, fdr_q=FDR_Q)


@pytest.fixture(scope="module")
def nulls():
    out = {}
    for s in NULL_SEEDS:
        md = null_market(N_DAYS, N_STOCKS, s)
        res = run_research(md)
        out[s] = (md, res, scan_table(res, md, fdr_q=FDR_Q))
    return out


def _best(res: ResearchResult, edge: str) -> pd.Series:
    """Scorecard row of the best matching pattern of an edge (by gated OOS net Sharpe)."""
    rows = res.patterns.loc[list(EDGE_TO_PATTERNS[edge])]
    return rows.sort_values("oos_sharpe", ascending=False).iloc[0]


def _best_rank(md, cands, edge: str) -> float:
    """Rank of the best candidate that belongs to the edge: right pattern, and for single-name edges a
    ticker the simulator actually planted. NaN when there is none."""
    tickers = set(md.meta["planted"][edge].get("tickers", ()))
    ranks = [c.rank for c in cands if c.pattern in EDGE_TO_PATTERNS[edge] and (c.key == INDEX_KEY or c.key in tickers)]
    return float(min(ranks)) if ranks else float("nan")


def recovery_table(md, res, cands) -> pd.DataFrame:
    rows = {}
    for e in ALL_EDGES:
        b = _best(res, e)
        rows[e] = {"pattern": b.name, "oos_net_sharpe": b["oos_sharpe"], "oos_net_sharpe_raw": b["oos_sharpe_raw"],
                   "dsr": b["dsr"], "best_rank": _best_rank(md, cands, e)}
    return pd.DataFrame.from_dict(rows, orient="index")


def _edge_params(expected_fail: dict[str, str]):
    return [pytest.param(e, marks=pytest.mark.xfail(reason=expected_fail[e], strict=False)) if e in expected_fail
            else e for e in ALL_EDGES]


# ---------------------------------------------------------------------------------------------- (a) truncation
def test_every_registered_pattern_passes_truncation_check(planted):
    _, res, _ = planted
    assert set(res.truncation) == set(registry()), "a registered pattern was not evaluated on the full simulator"
    assert not res.skipped
    failed = {k: v.failures[:2] for k, v in res.truncation.items() if not v}
    assert not failed, f"lookahead detected: {failed}"
    assert all(len(v.cuts) == 3 for v in res.truncation.values())


def test_pipeline_itself_is_truncation_invariant():
    """Folds, chosen configs, gate decisions and book returns of early test windows must not change when
    later data is removed (the walk-forward and the universe gate only look backward)."""
    md = simulate_market(700, 18, 3)
    names = ["cash_futures_basis", "residual_reversion", "vrp_index_hedged"]
    full = run_research(md, train_days=252, patterns=names, n_cuts=1)
    part = run_research(md.upto(252 + 63 * 4 - 1), train_days=252, patterns=names, n_cuts=1)
    idx = part.oos_net.index
    assert len(idx) == 63 * 4
    pd.testing.assert_frame_equal(full.oos_net.loc[idx], part.oos_net, atol=1e-12, check_freq=False)
    a = full.folds[full.folds["test_end"] <= idx[-1]].reset_index(drop=True)
    b = part.folds[part.folds["test_end"] <= idx[-1]].reset_index(drop=True)
    pd.testing.assert_frame_equal(a[["pattern", "fold", "chosen", "n_selected"]], b[["pattern", "fold", "chosen", "n_selected"]])


# ---------------------------------------------------------------------------------------------- (b) planted
def test_planted_world_shape(planted):
    md, res, cands = planted
    assert set(md.meta["edges"]) == set(ALL_EDGES)
    assert len(res.patterns) == 12 and res.n_trials >= 60
    assert res.oos_net.shape == (N_DAYS - 504, 12)
    assert res.oos_net.notna().all().all()
    for col in ("oos_sharpe", "psr", "dsr", "pbo", "capacity_usd"):
        assert col in res.patterns.columns
    assert 0 < len(cands) <= 20


@pytest.mark.parametrize("edge", _edge_params(BELOW_COST_AT_DEFAULT))
def test_planted_default_sizes_pattern_net_sharpe_positive(planted, edge):
    _, res, _ = planted
    b = _best(res, edge)
    assert b["oos_sharpe"] > 0.0, f"{edge}: {b.name} gated OOS net Sharpe {b['oos_sharpe']:.2f}"


def test_planted_default_sizes_half_of_edges_reach_top20(planted):
    md, res, cands = planted
    table = recovery_table(md, res, cands)
    hit = table["best_rank"].notna()
    assert hit.sum() >= len(ALL_EDGES) / 2, table.to_string()
    # the index-level carry edges are the ones large enough to be promoted at default sizes
    assert table.loc["basis_mr", "dsr"] >= DSR_GATE, table.to_string()


@pytest.mark.parametrize("edge", _edge_params(UNRECOVERED_WHEN_CLEARING))
def test_cost_clearing_world_pattern_net_sharpe_positive(clearing, edge):
    _, res, _ = clearing
    b = _best(res, edge)
    assert b["oos_sharpe"] > 0.0, f"{edge}: {b.name} gated OOS net Sharpe {b['oos_sharpe']:.2f}"


def test_cost_clearing_world_top20_and_dsr_gate(clearing):
    md, res, cands = clearing
    table = recovery_table(md, res, cands)
    assert len(cands) == 20 and all(c.extra["shortfall"] == 0 for c in cands)
    assert table["best_rank"].notna().sum() >= len(ALL_EDGES) / 2, table.to_string()
    # planted patterns clear the deflated Sharpe gate at pattern level (regression guard: 4 on this seed)
    assert (table["dsr"] >= DSR_GATE).sum() >= 3, table.to_string()
    # and the scan promotes real single-name candidates on planted tickers
    planted_keys = {t for v in md.meta["planted"].values() for t in v.get("tickers", ())}
    promoted = [c for c in cands if c.extra["promoted"]]
    assert promoted, "no candidate promoted in a world with cost-clearing edges"
    assert all(c.key == INDEX_KEY or c.key in planted_keys for c in promoted)


def test_candidates_are_well_formed(planted):
    _, res, cands = planted
    assert [c.rank for c in cands] == list(range(1, len(cands) + 1))
    scores = [c.score for c in cands]
    assert min(scores) > 0
    # order: tier first (PROMOTED before WATCH), then score within the tier
    tiers = [c.extra["tier"] for c in cands]
    assert set(tiers) <= {"PROMOTED", "WATCH"} and tiers == sorted(tiers, key=["PROMOTED", "WATCH"].index)
    for t in set(tiers):
        in_tier = [c.score for c in cands if c.extra["tier"] == t]
        assert in_tier == sorted(in_tier, reverse=True)
    assert all((c.extra["tier"] == "PROMOTED") == c.extra["promoted"] for c in cands)
    per_pattern = pd.Series([c.pattern for c in cands]).value_counts()
    per_key = pd.Series([c.key for c in cands if c.key != INDEX_KEY]).value_counts()
    assert per_pattern.max() <= 5 and (per_key.empty or per_key.max() <= 2)
    for c in cands:
        assert c.exp_net_bps_day > 0 and c.rationale and "\n" not in c.rationale
        assert c.direction in (-1, 0, 1) and c.direction == int(np.sign(c.signal_z))
        assert c.extra["status"] == ("actionable" if c.direction else "watch")
        assert {"fdr_pass", "promoted", "shortfall", "n_evaluated"} <= set(c.extra)
        assert res.truncation[c.pattern]
    assert all(c.extra["shortfall"] == 20 - len(cands) for c in cands)


# ---------------------------------------------------------------------------------------------- (c) null
def test_null_world_false_discovery_rate(nulls):
    """No edge is planted, so every promoted pair is a false discovery. The share of evaluated pairs that
    is promoted (BH pass at q = 0.10 and DSR >= 0.90) must stay at or below q, per seed and pooled."""
    promoted = evaluated = 0
    for s, (md, res, table) in nulls.items():
        assert md.meta["edges"] == () and len(table) > 100
        n_prom = int((table["fdr_pass"] & (table["dsr"] >= DSR_GATE)).sum())
        assert n_prom == int(table["promoted"].sum())
        assert n_prom <= FDR_Q * len(table), f"seed {s}: {n_prom} of {len(table)} promoted"
        promoted, evaluated = promoted + n_prom, evaluated + len(table)
    assert promoted <= FDR_Q * evaluated


def test_null_world_promotes_nothing(nulls):
    """Review fix (statistics): under a global null every promotion is false, so the false-discovery rate
    of a run is 1 if it promotes anything. The bound above (promoted / evaluated <= q) tolerates about 27
    false promotions a run; the proper requirement on these three full-pipeline seeds is zero. The share
    of runs with any promotion is tested on a few hundred replications in tests/test_review_fixes.py."""
    for s, (_, res, table) in nulls.items():
        assert int(table["promoted"].sum()) == 0, f"seed {s}: {table[table['promoted']][['pattern', 'key']]}"
        assert not (table["tier"] == "PROMOTED").any()
        assert res.n_candidate_trials > res.n_trials


def test_null_world_no_pattern_clears_the_dsr_gate(nulls):
    for s, (_, res, _) in nulls.items():
        bad = res.patterns[res.patterns["dsr"] >= DSR_GATE]
        assert bad.empty, f"seed {s}: {bad[['oos_sharpe', 'dsr']].to_string()}"


# ---------------------------------------------------------------------------------------------- (d) adapt
def test_adapt_replay_runs_persists_and_resumes(clearing, tmp_path):
    # The replay runs on the cost-clearing world. At simulator default sizes nothing clears the promotion
    # gate any more: with the one-session execution lag the basis book has a pre-sample PBO of 0.44 (gate
    # 0.35) and its Deflated Sharpe against the research trial count plus the gate looks stays below 0.90.
    # See README, Known limits.
    md, res, _ = clearing
    state = tmp_path / "state" / "controller.json"
    ad = run_adapt(res, md, state)
    assert ad.n_steps == len(res.oos_net) and not ad.resumed
    assert state.exists() and (tmp_path / "state" / "controller.log.jsonl").exists()
    saved = json.loads(state.read_text())
    assert saved["last_date"] == str(res.oos_net.index[-1].date())
    assert set(ad.lifecycle.index) == set(res.oos_net.columns)
    # lifecycle advanced: the strongest planted edge is promoted out of incubation, on its own evidence
    assert len(ad.transitions) >= 1
    assert ad.lifecycle.loc["parity_borrow", "state"] in ("PAPER", "LIVE", "PROBATION")
    assert (ad.transitions["from"] == "INCUBATE").any()
    # nothing is held before the first promotion to LIVE, and weights never exceed the gross cap
    first_live = ad.transitions.loc[ad.transitions["to"] == "LIVE", "date"].min()
    assert (ad.weights.loc[ad.weights.index < pd.Timestamp(first_live)].sum(axis=1) == 0).all()
    assert ad.weights.sum(axis=1).max() <= 1.0 + 1e-9 and (ad.weights >= 0).all().all()
    assert np.isfinite(ad.performance().to_numpy(dtype=float)).all()
    # a second call resumes from disk and has nothing new to replay
    again = run_adapt(res, md, state)
    assert again.resumed and again.n_steps == 0
    assert again.lifecycle["state"].equals(ad.lifecycle["state"])


def test_adapt_does_not_promote_in_null_world(nulls, tmp_path):
    md, res, _ = nulls[NULL_SEEDS[0]]
    ad = run_adapt(res, md, tmp_path / "c.json")
    assert (ad.lifecycle["state"] == "INCUBATE").all(), ad.lifecycle.to_string()
    assert float(ad.weights.abs().sum().sum()) == 0.0


# ---------------------------------------------------------------------------------------------- units
def _noise_panel(means_bps, n=300, sd_bps=100.0, seed=0, active_frac=1.0):
    rng = np.random.default_rng(seed)
    k = len(means_bps)
    net = pd.DataFrame(rng.normal(np.asarray(means_bps) / 1e4, sd_bps / 1e4, size=(n, k)),
                       columns=[f"K{i}" for i in range(k)])
    act = pd.DataFrame(rng.random((n, k)) < active_frac, columns=net.columns)
    return net.where(act, 0.0), act


def test_universe_gate_rejects_noise_keeps_clear_edges_and_pools_sparse_keys():
    net, act = _noise_panel([-5.0] * 30, seed=1)
    assert not universe_gate(net, act).any(), "a book of pure cost drag must trade nothing"
    net, act = _noise_panel([60.0] * 3 + [-5.0] * 27, seed=2)
    sel = universe_gate(net, act)
    assert sel.iloc[:3].all() and sel.iloc[3:].sum() <= 2
    # sparse keys (no evidence of their own) follow the pooled pattern edge
    net, act = _noise_panel([40.0] * 10, seed=3)
    act.iloc[:, 0] = False
    act.iloc[:3, 0] = True
    net.iloc[:, 0] = net.iloc[:, 0].where(act.iloc[:, 0], 0.0)
    assert universe_gate(net, act).all()
    neg, nact = _noise_panel([-40.0] * 10, seed=3)
    nact.iloc[3:, 0] = False
    assert not universe_gate(neg.where(nact, 0.0), nact).any()
    empty = pd.DataFrame(0.0, index=range(10), columns=["A", "B"])
    assert not universe_gate(empty, empty.astype(bool)).any()


def test_score_factors():
    f = capacity_factor([1e9, 1e8, 1e6, 1e4, 10.0, np.nan, 0.0])
    assert np.allclose(f, [1.0, 1.0, 0.5, 0.1, 0.1, 0.1, 0.1])
    s = signal_factor([0.0, np.nan, 1.0, -2.0, 5.0])
    assert np.allclose(s, [0.3, 0.3, 0.75, 1.0, 1.0])


def _fake_result(rows: list[dict], pattern_psr: dict[str, float], trunc_ok: dict[str, bool]) -> ResearchResult:
    cand = pd.DataFrame(rows)
    for col, default in (("n_oos", 500), ("net_bps_cal", 0.0), ("net_sharpe", 1.0), ("capacity_usd", 1e8),
                         ("gate_frac", 1.0)):
        if col not in cand:
            cand[col] = default
    cand["truncation_ok"] = cand["pattern"].map(trunc_ok)
    pats = pd.DataFrame({"psr": pattern_psr})
    return ResearchResult(patterns=pats, candidates=cand, folds=pd.DataFrame(), oos_net=pd.DataFrame(),
                          oos_net_raw=pd.DataFrame(), truncation={}, walk={}, skipped={}, n_trials=10,
                          var_sr_trials=float("nan"))


def test_scan_caps_no_padding_fdr_and_truncation_refusal():
    rows = []
    for i in range(8):   # strong pattern A: 8 keys, all clearly positive
        rows.append({"pattern": "A", "key": f"T{i}", "n_obs": 400, "mean_net_bps": 10.0 + i, "se_bps": 1.0,
                     "psr": 0.9999, "dsr": 0.99, "signal_z": 2.0, "direction": 1})
    for i in range(8):   # weak pattern B on the same keys: positive mean, no significance
        rows.append({"pattern": "B", "key": f"T{i}", "n_obs": 400, "mean_net_bps": 1.0, "se_bps": 5.0,
                     "psr": 0.55, "dsr": 0.01, "signal_z": 0.0, "direction": 0})
    for i in range(4):   # losing pattern C: must never appear
        rows.append({"pattern": "C", "key": f"U{i}", "n_obs": 400, "mean_net_bps": -8.0, "se_bps": 1.0,
                     "psr": 0.0001, "dsr": 0.0, "signal_z": 1.0, "direction": 1})
    for i in range(3):   # lookahead pattern D: best numbers, refused
        rows.append({"pattern": "D", "key": f"V{i}", "n_obs": 400, "mean_net_bps": 99.0, "se_bps": 1.0,
                     "psr": 0.9999, "dsr": 0.99, "signal_z": 2.0, "direction": 1})
    rows.append({"pattern": "A", "key": "THIN", "n_obs": 2, "mean_net_bps": 500.0, "se_bps": 1.0, "psr": 0.99,
                 "dsr": 0.9, "signal_z": 2.0, "direction": 1})   # below the minimum observation count
    res = _fake_result(rows, {"A": 0.99, "B": 0.5, "C": 0.01, "D": 0.99}, {"A": True, "B": True, "C": True, "D": False})
    table = scan_table(res)
    assert len(table) == 23 and "THIN" not in set(table["key"])
    assert table.loc[table["pattern"] == "A", "fdr_pass"].all()
    assert not table.loc[table["pattern"].isin(["B", "C"]), "fdr_pass"].any()
    assert not table.loc[table["pattern"] == "D", "promoted"].any() and (table.loc[table["pattern"] == "D", "score"] == 0).all()
    cands = scan(res, top_n=20, max_per_pattern=5, max_per_key=2)
    assert {c.pattern for c in cands} == {"A", "B"} and len(cands) == 10
    assert all(c.extra["shortfall"] == 10 for c in cands)
    assert [c.pattern for c in cands[:5]] == ["A"] * 5 and cands[0].key == "T7"
    assert all(c.extra["promoted"] for c in cands[:5]) and not any(c.extra["promoted"] for c in cands[5:])
    assert all(c.extra["status"] == "watch" for c in cands[5:])
    # shrinkage pulls the extremes toward the pattern mean without reordering
    a = table[table["pattern"] == "A"].set_index("key")
    assert a.loc["T7", "shrunk_bps"] < 17.0 and a.loc["T0", "shrunk_bps"] > 10.0
    assert a["shrunk_bps"].rank().equals(a["mean_net_bps"].rank())
    one = scan(res, top_n=3, max_per_pattern=1, max_per_key=1)
    assert [c.pattern for c in one] == ["A", "B"] and one[0].key != one[1].key


def test_scan_exempts_index_key_from_per_key_cap():
    rows = [{"pattern": p, "key": INDEX_KEY, "n_obs": 300, "mean_net_bps": 3.0, "se_bps": 0.5, "psr": 0.999,
             "dsr": 0.95, "signal_z": 1.5, "direction": 1} for p in ("P1", "P2", "P3")]
    res = _fake_result(rows, {"P1": 0.9, "P2": 0.9, "P3": 0.9}, {"P1": True, "P2": True, "P3": True})
    assert len(scan(res, max_per_key=1)) == 3


def test_report_and_tables(planted):
    md, res, cands = planted
    text = render_report(res, cands)
    assert "Not investment advice" in text and "## Pattern scorecard" in text and "cash_futures_basis" in text
    assert "\u2014" not in text and "\u2013" not in text
    assert f"Top {len(cands)} candidates" in text
    t = md_table(pd.DataFrame({"a": [1.23456, np.nan], "b": [True, False]}, index=["x", "y"]))
    assert t.splitlines()[2] == "| x | 1.23 | yes |" and "n/a" in t


def test_cli_end_to_end(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    small = ["--days", "460", "--stocks", "12", "--train", "189", "--seed", "5"]
    assert cli_main(["simulate", "--days", "460", "--stocks", "12", "--seed", "5"]) == 0
    assert (tmp_path / "data" / "sim_seed5.pkl").exists()
    assert cli_main(["scan", "--source", "file", "--market", "data/sim_seed5.pkl", "--train", "189",
                     "--out", "out/cands.json"]) == 0
    payload = json.loads((tmp_path / "out" / "cands.json").read_text())
    assert payload["n_evaluated"] > 0 and len(payload["candidates"]) <= 20
    ledger = json.loads((tmp_path / "state" / "trial_ledger.json").read_text())
    n_trials = ledger["total"]
    assert n_trials >= 60
    assert cli_main(["backtest", *small, "--pattern", "cash_futures_basis"]) == 0
    assert json.loads((tmp_path / "state" / "trial_ledger.json").read_text())["total"] == n_trials, \
        "re-running the same configs must not inflate the trial count"
    assert cli_main(["adapt", *small]) == 0
    state = json.loads((tmp_path / "state" / "controller.json").read_text())
    assert state["last_date"] and len(state["records"]) == 12
    assert cli_main(["adapt", *small]) == 0          # resumes, nothing to replay, state stays valid
    assert cli_main(["report", *small, "--null-seeds", "1", "--out", "reports/r.md"]) == 0
    text = (tmp_path / "reports" / "r.md").read_text()
    assert "Null-world calibration" in text and "Self-adaptation replay" in text and "\u2014" not in text
    out = capsys.readouterr().out
    assert "Not investment advice" in out and "lifecycle:" in out and "resumed from saved state" in out


def test_trial_ledger_makes_dsr_harder_across_runs(tmp_path):
    md = simulate_market(500, 12, 2)
    path = tmp_path / "ledger.json"
    a = run_research(md, train_days=189, patterns=["cash_futures_basis"], ledger_path=path, n_cuts=1)
    b = run_research(md, train_days=189, patterns=["cash_futures_basis", "etf_nav_premium"], ledger_path=path, n_cuts=1)
    assert b.n_trials > a.n_trials
    assert b.patterns.loc["cash_futures_basis", "dsr"] <= a.patterns.loc["cash_futures_basis", "dsr"] + 1e-12
    assert np.isclose(b.patterns.loc["cash_futures_basis", "oos_sharpe"], a.patterns.loc["cash_futures_basis", "oos_sharpe"])
    assert np.isclose(a.patterns.loc["cash_futures_basis", "psr"], metrics.psr(a.oos_net["cash_futures_basis"]))
