"""Regression tests for the adversarial review findings (lookahead, PnL and cost math, statistics,
adaptation) and for the live-data and candidate-tier integration.

Each test reproduces the reviewer's evidence in a small deterministic form and asserts the corrected
behaviour. Timing rule everywhere: row t is known at close t; a position decided at close t earns t -> t+1.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from arblab import backtest as bt
from arblab import metrics as mt
from arblab.adapt.bandit import Allocator
from arblab.adapt.controller import AdaptiveController
from arblab.adapt.drift import CusumDetector, DrawdownGuard, PageHinkley, SharpeDecayMonitor
from arblab.backtest import TrialLedger, book_weights, liquidation_cost, run_pattern, walk_forward
from arblab.cli import main as cli_main
from arblab.costs import CostModel
from arblab.data.synthetic import null_market, simulate_market
from arblab.patterns import registry
from arblab.patterns.base import Pattern
from arblab.patterns.cash_futures_basis import CashFuturesBasis, etf_returns, fut_returns
from arblab.patterns.etf_nav_premium import EtfNavPremium
from arblab.patterns.implied_corr_timing import ImpliedCorrTiming
from arblab.patterns.index_rebalance import IndexRebalance
from arblab.patterns.lead_lag import LeadLag
from arblab.patterns.parity_borrow import ATM_VEGA_PER_NOTIONAL, ParityBorrow
from arblab.patterns.residual_reversion import ResidualReversion
from arblab.patterns.skew_rv import SkewRv
from arblab.patterns.sparse_basket_arb import SparseBasketArb
from arblab.patterns.dispersion import Dispersion
from arblab.pipeline import (MIN_TEST_OBS, ResearchResult, combine_results, run_adapt, run_research)
from arblab.scan import DSR_GATE, TIERS, scan, scan_table, tier_counts
from arblab.types import INDEX_KEY, MarketData, PatternOutput


@pytest.fixture(scope="module")
def sim():
    return simulate_market(900, 40, seed=1)


@pytest.fixture(scope="module")
def sim_res(sim):
    """Full research run on the small planted world (all 12 patterns), shared by several tests."""
    return run_research(sim, train_days=252, n_cuts=1)


@pytest.fixture(scope="module")
def null11():
    return null_market(n_days=1300, n_stocks=40, seed=11)


# ============================================================================================================
# lookahead
# ============================================================================================================
def _toy_dilution(md):
    """Key 0 is always held and has an exactly zero mean return; every other key ENTERS (cost only, no
    return) at the close of the days on which key 0 lost more than 0.5%: row-t information."""
    tk = md.tickers
    r = np.random.default_rng(0).normal(0, 0.01, len(md.dates))
    r -= r.mean()

    class Toy(Pattern):
        name = "toy_dilution"

        def run(self, m):
            pos = pd.DataFrame(0.0, index=m.dates, columns=tk)
            pos[tk[0]] = 1.0
            for j in range(1, len(tk)):
                pos.iloc[:, j] = (r < -0.005).astype(float)
            gross = pd.DataFrame(0.0, index=m.dates, columns=tk)
            gross[tk[0]] = r
            gross.iloc[0] = 0.0
            return PatternOutput("toy_dilution", gross, {"stock": pos.diff().abs().fillna(pos.abs())}, pos.copy())

    return Toy(), r


def test_book_weights_do_not_use_close_t_entries():
    """Finding (lookahead, major): keys entering at close t used to be counted in the denominator that
    scales the (t-1 -> t) return of the keys already held, so a zero-edge book showed a Sharpe above 6."""
    md = null_market(n_days=600, n_stocks=12, seed=1)
    toy, r = _toy_dilution(md)
    res = run_pattern(toy, md, CostModel())
    tk0 = md.tickers[0]
    # the weight of the held key on day t is fixed by positions decided at close t-1: 1 / (1 + 11 entrants
    # of yesterday), whatever happens on day t
    loss_prev = np.r_[False, (r < -0.005)[:-1]]
    assert np.allclose(res.weight[tk0].iloc[1:], (1.0 / (1.0 + 11.0 * loss_prev))[1:])
    assert np.allclose(res.portfolio_gross.iloc[1:], (r / (1.0 + 11.0 * loss_prev))[1:])
    # so a zero-edge book has no edge (the old weighting showed 21 bps a day, Sharpe 6.3)
    assert abs(res.portfolio_gross.mean()) < 1e-4 and abs(mt.sharpe(res.portfolio_gross)) < 1.0
    # the old construction (mean over cells with a gross return or a cost) is the one that leaks
    old_active = (res.gross != 0) | (res.cost != 0)
    n = old_active.sum(axis=1)
    old = res.gross.where(old_active, 0.0).sum(axis=1) / n.where(n > 0, 1)
    assert mt.sharpe(old) > 3.0
    # entry costs are still charged, at the weight the entrant has in the next day's book
    entering = res.pos_on & ~res.held
    assert entering.to_numpy().any() and (res.portfolio_cost >= 0).all() and res.portfolio_cost.sum() > 0
    w = book_weights(res.held, res.pos_on, res.active)
    assert np.allclose(w.where(entering, 0.0).sum(axis=1), entering.sum(axis=1) / res.pos_on.sum(axis=1).clip(lower=1))


def test_book_weights_unit():
    held = pd.DataFrame({"a": [False, True, True], "b": [False, False, True], "c": [False, False, False]})
    on = pd.DataFrame({"a": [True, True, False], "b": [False, True, True], "c": [False, True, False]})
    w = book_weights(held, on)
    assert w.iloc[0].tolist() == [1.0, 0.0, 0.0]                 # a enters alone: charged at 1 / n_on
    assert np.allclose(w.iloc[1], [1.0, 1 / 3, 1 / 3])           # a held alone at weight 1; b, c enter a 3-key book
    assert np.allclose(w.iloc[2], [0.5, 0.5, 0.0])               # a, b held: 1 / n_held each


def test_gated_book_uses_causal_weights(sim):
    """The gated book of the pipeline follows the same rule (pipeline._gated_book)."""
    from arblab.pipeline import _gated_book, universe_gate

    wf = walk_forward(ResidualReversion, sim, CostModel(), train_days=252, ledger=TrialLedger())
    book = _gated_book(wf)[0]
    idx = wf.returns_matrix.index
    row = wf.folds.iloc[1]
    r = wf.results[int(row.chosen)]
    a, b = idx.get_loc(row.train_start), idx.get_loc(row.train_end) + 1
    c, d = idx.get_loc(row.test_start), idx.get_loc(row.test_end) + 1
    sel = universe_gate(r.net.iloc[a:b], r.active.iloc[a:b]).to_numpy()
    held = r.held.iloc[c + 1:d] & sel
    n = held.sum(axis=1)
    # gross part of the book on interior test rows = mean over gated keys that carried a position
    exp_gross = (r.gross.iloc[c + 1:d].where(held, 0.0).sum(axis=1) / n.where(n > 0, 1))
    w = book_weights(r.held.iloc[c:d] & sel, r.pos_on.iloc[c:d] & sel, r.active.iloc[c:d] & sel)
    assert np.allclose((r.gross.iloc[c:d] * w).sum(axis=1).iloc[1:], exp_gross)
    assert np.allclose(book.loc[idx[c + 1]:idx[d - 1]], (r.net.iloc[c:d] * w).sum(axis=1).iloc[1:])


@pytest.mark.parametrize("cls", [SkewRv, EtfNavPremium, CashFuturesBasis])
def test_same_print_leak_is_closed_by_the_execution_lag(cls, null11):
    """Finding (lookahead, major): signal and fill shared the same noisy quote, so iid quote noise was
    booked as PnL (null-world gross Sharpe 3 to 34). The decision is now filled one row later."""
    cheap = CostModel().scaled(0.1)
    lagged = run_pattern(cls(), null11, cheap)
    same = run_pattern(cls(exec_lag=0), null11, cheap)
    assert cls.default_params()["exec_lag"] == 1
    assert mt.sharpe(same.portfolio_gross) > 3.0, "the same-print diagnostic should still show the leak"
    assert abs(mt.sharpe(lagged.portfolio_gross)) < 1.5
    assert mt.sharpe(lagged.portfolio_net) < 1.0, "cheap costs must not turn the null world profitable"
    # the executed position at row t is the decision of row t - 1
    a, b = cls(exec_lag=0).run(null11), cls().run(null11)
    assert np.allclose(b.signal.iloc[1:].to_numpy(), a.signal.iloc[:-1].to_numpy())


def test_null_world_has_no_gross_edge_in_any_pattern(null11):
    """Null-world acceptance: no pattern shows a material gross Sharpe, and costs scaled down to 10%
    (what CostModel.recalibrate can reach) do not produce a net edge either."""
    rows = {}
    for name, cls in registry().items():
        full = run_pattern(cls(), null11, CostModel())
        cheap = run_pattern(cls(), null11, CostModel().scaled(0.1))
        rows[name] = (mt.sharpe(full.portfolio_gross), mt.sharpe(cheap.portfolio_net))
    table = pd.DataFrame(rows, index=["gross_sharpe", "net_sharpe_costs_x0.1"]).T
    assert len(table) == 12
    assert (table["gross_sharpe"].abs() < 1.5).all(), table.to_string()
    assert (table["net_sharpe_costs_x0.1"] < 1.5).all(), table.to_string()


def test_static_index_weights_are_flagged_and_refused(sim):
    """Finding (lookahead, major): real-data panels carry today's weights on every row. The truncation
    check cannot see it (a constant frame is truncation invariant), so the panel's own flag is used."""
    from dataclasses import replace

    w = sim.index_weights
    static = pd.DataFrame(np.tile(w.iloc[-1].to_numpy(), (len(w), 1)), index=w.index, columns=w.columns)
    md = replace(sim, index_weights=static, meta={**sim.meta, "weights_static": True})
    names = ["sparse_basket_arb", "dispersion", "implied_corr_timing", "residual_reversion", "cash_futures_basis"]
    res = run_research(md, train_days=252, patterns=names, n_cuts=1)
    assert all(res.truncation[n] for n in names), "truncation invariance holds and still cannot see the problem"
    flagged = res.patterns["data_lookahead"]
    assert flagged[["sparse_basket_arb", "dispersion", "implied_corr_timing"]].all()
    assert not flagged[["residual_reversion", "cash_futures_basis"]].any()
    assert res.meta["data_lookahead"] == ["dispersion", "implied_corr_timing", "sparse_basket_arb"]
    assert res.meta["caveats"] and "static snapshot" in res.meta["caveats"][0]
    table = scan_table(res)
    bad = table[table["pattern"].isin(["sparse_basket_arb", "dispersion", "implied_corr_timing"])]
    assert len(bad) and (bad["tier"] == "REFUSED").all() and (bad["score"] == 0).all() and not bad["promoted"].any()
    assert not {c.pattern for c in scan(res, fill=True)} & set(bad["pattern"])
    # point-in-time weights: nothing is flagged
    clean = run_research(sim, train_days=252, patterns=["sparse_basket_arb"], n_cuts=1)
    assert not clean.patterns["data_lookahead"].any() and not clean.meta["caveats"]
    for cls in (SparseBasketArb, Dispersion, ImpliedCorrTiming):
        assert cls.uses_index_weights


class _Switcher(Pattern):
    """Two configs, each profitable in alternating 63-row blocks, so the walk-forward keeps switching."""

    name = "stub_switcher"

    @classmethod
    def default_params(cls):
        return {"phase": 0}

    @classmethod
    def param_grid(cls):
        return [{"phase": 0}, {"phase": 1}]

    def run(self, md):
        n = len(md.dates)
        block = (np.arange(n) // 63) % 2
        good = block == self.params["phase"]
        pos = pd.DataFrame(1.0, index=md.dates, columns=md.tickers[:3])
        noise = np.random.default_rng(0).normal(0.0, 0.002, (n, 3))
        ret = pd.DataFrame(np.where(good, 0.002, -0.002)[:, None] + noise, index=md.dates, columns=pos.columns)
        gross = (pos.shift(1) * ret).fillna(0.0)
        return PatternOutput(self.name, gross, {"stock": pos.diff().abs().fillna(pos.abs())}, pos.copy(),
                             meta={"exposure": {"stock": pos.abs()}})


def test_fold_boundary_config_switch_is_costed(sim):
    """Finding (lookahead, minor): the stitched OOS series spliced a new config in without paying for the
    liquidation of the old book and the establishment of the new one."""
    cm = CostModel()
    wf = walk_forward(_Switcher, sim, cm, train_days=63, test_days=63, step=63, ledger=TrialLedger())
    assert len(set(wf.chosen)) == 2
    switches = [f for f in range(1, len(wf.chosen)) if wf.chosen[f] != wf.chosen[f - 1]]
    assert switches and (wf.folds.loc[switches, "switch_cost"] > 0).all()
    assert (wf.folds.loc[[f for f in range(len(wf.chosen)) if f not in switches], "switch_cost"] == 0).all()
    f = switches[0]
    c = sim.dates.get_loc(wf.folds.loc[f, "test_start"])
    new, old = wf.results[wf.chosen[f]], wf.results[wf.chosen[f - 1]]
    liq = liquidation_cost(new, [c - 1], cm, sim)
    assert liq is not None and (liq.iloc[0] > 0).all()
    expect = liquidation_cost(old, [c - 1], cm, sim).iloc[0].mean() + liq.iloc[0].mean()   # 3 keys each, equal weight
    assert wf.folds.loc[f, "switch_cost"] == pytest.approx(expect)
    assert wf.oos_net.iloc[c - 63] == pytest.approx(new.portfolio_net.iloc[c] - expect)
    assert wf.oos_cost.iloc[c - 63] == pytest.approx(new.portfolio_cost.iloc[c] + expect)
    # a pattern that never switches pays nothing, and the stitched series is the config's own series
    still = walk_forward(_Switcher, sim, cm, train_days=63, ledger=TrialLedger(), grid=[{"phase": 0}])
    assert (still.folds["switch_cost"] == 0).all()
    assert np.allclose(still.oos_net, still.results[0].portfolio_net.iloc[63:])


def test_gate_changes_at_a_fold_boundary_are_costed(sim_res):
    res = sim_res
    assert "gate_switch_cost" in res.folds and (res.folds["gate_switch_cost"] >= 0).all()
    assert res.folds["gate_switch_cost"].sum() > 0, "keys entered or left the gate with a position on at no cost"
    assert (res.patterns["switch_cost_bps"] >= 0).all()


# ============================================================================================================
# pnl and cost math
# ============================================================================================================
def _riskless(q: float = 0.0, n: int = 260) -> MarketData:
    """Every asset earns exactly the rate, the future sits at carry fair value: zero economic edge."""
    dates = pd.bdate_range("2024-01-01", periods=n)
    r = 0.04
    dt = np.r_[0, np.diff(dates.values).astype("timedelta64[D]").astype(float)] / 365
    tr, pidx = np.exp(np.cumsum(r * dt)), np.exp(np.cumsum((r - q) * dt))
    close = pd.DataFrame({k: 100 * tr for k in ("A", "B")}, index=dates)
    dte = pd.Series(400 - np.cumsum(dt * 365), index=dates)          # no roll in the sample
    idx = pd.Series(1000 * pidx, index=dates)
    md = MarketData(dates=dates, close=close, dollar_volume=close * 0 + 1e9, index_level=idx,
                    index_weights=close * 0 + 0.5, etf_price=idx / 10, etf_nav=idx / 10,
                    fut_price=idx * np.exp((r - q) * dte / 365), fut_dte=dte, rate=pd.Series(r, index=dates),
                    index_div_yield=pd.Series(q, index=dates),
                    index_events=pd.DataFrame({"ticker": ["A", "B"], "announce_date": [dates[70]] * 2,
                                               "effective_date": [dates[250]] * 2, "kind": ["add", "delete"],
                                               "demand_adv": [5.0, -5.0]}))
    md.validate()
    return md


def test_cash_leg_carry_is_counted_once():
    """Finding (pnl_cost_math, critical): an unfunded stock return was booked against a future that
    embeds carry, so a forced long earned a phantom +rate a year and a forced short lost it."""
    md = _riskless()
    out = IndexRebalance(revert_scale=0.0).run(md)
    held_days = (out.meta["position"].shift(1).abs() > 0).sum()
    assert held_days["A"] > 150 and held_days["B"] > 150                     # forced long A, forced short B
    assert out.gross.sum().abs().max() < 2e-5, out.gross.sum().to_dict()      # was +0.0273 and -0.0273
    br = CostModel().apply(out, md)
    assert np.allclose(br.financing.sum(), 0.004 * held_days / 252)          # only the spread is a cost
    # ETF against the future at fair value with dividends: zero with the funded leg (default), a phantom
    # drift of (rate - div) with the raw price return
    md2 = _riskless(q=0.013)
    assert abs((etf_returns(md2, True) - fut_returns(md2)).sum()) < 2e-5
    assert (etf_returns(md2, False) - fut_returns(md2)).sum() > 0.02
    for cls in (CashFuturesBasis, EtfNavPremium):
        assert cls.default_params()["fund_cash_leg"] is True
    # a dividend-adjusted ETF series (the live panels) already holds the dividend
    md3 = _riskless(q=0.013)
    md3.meta["etf_price_adjusted"] = True
    assert np.allclose((etf_returns(md3, True) - md3.etf_price.pct_change()).dropna(),
                       -(md3.rate.shift(1) * pd.Series(md3.dates, index=md3.dates).diff().dt.days / 365).dropna())


def test_funded_legs_in_stock_hedged_patterns():
    """lead_lag, sparse_basket_arb and residual_reversion book the cash legs as funded excess returns."""
    md = _riskless(q=0.013)
    dt = pd.Series(md.dates, index=md.dates).diff().dt.days.fillna(0.0) / 365
    carry = md.rate.shift(1).fillna(0.0) * dt
    sim = simulate_market(400, 12, seed=4)
    for cls in (LeadLag, SparseBasketArb):
        out = cls().run(sim)
        key = out.meta["position"].abs().sum().idxmax()
        pos = out.meta["position"][key].shift(1).fillna(0.0)
        on = pos != 0
        assert on.any()
        c = sim.rate.shift(1).fillna(0.0) * pd.Series(sim.dates, index=sim.dates).diff().dt.days.fillna(0.0) / 365
        if cls is SparseBasketArb:
            raw = (out.meta["weights"].shift(1).fillna(0.0) * sim.close.pct_change().fillna(0.0)).sum(axis=1) - fut_returns(sim).fillna(0.0)
        else:
            beta = out.meta["beta"][key].clip(-1.0, 4.0).fillna(0.0).shift(1).fillna(0.0)
            raw = sim.close[key].pct_change().fillna(0.0) - beta * fut_returns(sim).fillna(0.0)
        assert np.allclose(out.gross[key][on], (pos * (raw - c))[on], atol=1e-12)
    # residual reversion in the riskless world: stock and ETF hedge both at fair value earn nothing
    rr = ResidualReversion()
    stock_excess = md.close.pct_change().sub(carry, axis=0)
    assert stock_excess.abs().max().max() < 1e-6
    assert etf_returns(md, True).abs().max() < 1e-6
    assert rr.run(md).gross.abs().to_numpy().max() < 1e-6


def test_option_cost_and_capacity_follow_the_leg_not_the_key(sim):
    """Finding (pnl_cost_math, critical): the single-name basket of implied_corr_timing was costed at the
    index option spread and sized against the index vega ADV because it reports under INDEX_KEY."""
    cm = CostModel()
    out = ImpliedCorrTiming().run(sim)
    tv = out.turnover["option"][INDEX_KEY]
    tv_idx = out.meta["option_index_turnover"][INDEX_KEY]
    assert (tv_idx <= tv + 1e-12).all() and tv_idx.sum() > 0 and (tv - tv_idx).sum() > 0
    br = cm.apply(out, sim)
    by_leg = (tv - tv_idx) * cm.opt_half_spread_vol + tv_idx * cm.index_opt_half_spread_vol
    assert np.allclose(br.by_leg["option"][INDEX_KEY], by_leg)
    old = tv * cm.index_opt_half_spread_vol
    assert br.by_leg["option"][INDEX_KEY].sum() > 1.8 * old.sum()            # reviewer: ratio 2.03
    # capacity: the tightest single name against the single-name vega ADV, not the index ADV
    cap = float(cm.capacity_usd(out, sim)[INDEX_KEY])
    name_turn = out.meta["capacity_turnover"]["option"][INDEX_KEY]
    q = (name_turn[name_turn > 0] / cm.opt_vega_adv_usd).quantile(0.95)
    assert cap == pytest.approx(0.02 / q)
    old_cap = 0.02 / (tv[tv > 0] / cm.index_opt_vega_adv_usd).quantile(0.95)
    assert cap < old_cap / 20
    # the index hedge of single-name vol patterns pays the INDEX spread although it sits under a ticker key
    for cls in (Dispersion, SkewRv, registry()["vrp_index_hedged"], registry()["earnings_vol_rv"]):
        o = cls().run(sim)
        ti, t = o.meta["option_index_turnover"], o.turnover["option"]
        assert ti.to_numpy().sum() > 0 and (ti <= t + 1e-12).all().all()
        cost = cm.apply(o, sim).by_leg["option"]
        assert np.allclose(cost, (t - ti) * cm.opt_half_spread_vol + ti * cm.index_opt_half_spread_vol)
        assert cost.to_numpy().sum() < (t * cm.opt_half_spread_vol).to_numpy().sum()
    # legacy outputs without the split keep the key rule (INDEX_KEY = index vega)
    legacy = PatternOutput("x", out.gross, {"option": out.turnover["option"]}, out.signal)
    assert np.allclose(cm.apply(legacy, sim).by_leg["option"][INDEX_KEY], old)


def test_financing_uses_exact_holdings(sim):
    """Finding (pnl_cost_math, major): the cumulative-turnover proxy charged financing on notional that
    was never held (2.0 for a 1.0 parity position, 1.9x for lead_lag)."""
    cm = CostModel()
    out = ParityBorrow().run(sim)
    br = cm.apply(out, sim)
    held = out.meta["exposure"]["stock"].shift(1).fillna(0.0)
    assert held.to_numpy().sum() > 0 and set(np.unique(held.to_numpy())) <= {0.0, 1.0}
    assert np.allclose(br.financing, held * cm.financing_spread / 252)
    assert br.financing[held > 0].stack().median() == pytest.approx(1.0 * 0.004 / 252)   # was 2.0 * 0.004 / 252
    out = LeadLag().run(sim)
    br = cm.apply(out, sim)
    pos = out.meta["position"].abs().shift(1).fillna(0.0)
    assert np.allclose(br.financing, pos * cm.financing_spread / 252)
    proxy = cm._held_proxy(out.turnover["stock"], cm.financing_max_gross, cm._on_mask(out, pos.index, pos.columns))
    assert proxy.shift(1).fillna(0.0).to_numpy().sum() > 1.3 * pos.to_numpy().sum()       # what the proxy charged
    # every registered pattern reports its exposures, so the proxy is a fallback only
    for name, cls in registry().items():
        expo = cls().run(sim).meta.get("exposure")
        assert isinstance(expo, dict) and expo, name
        assert set(expo) <= {"stock", "etf", "future", "option", "option_index"}, name


def test_parity_synthetic_pays_the_option_spread(sim):
    """Finding (pnl_cost_math, major): the two option legs were costed as stock notional and the option
    turnover was hard-coded to zero."""
    cm = CostModel()
    out = ParityBorrow().run(sim)
    pos = out.meta["exposure"]["stock"]
    d_pos = pos.diff().abs().fillna(pos.abs())
    assert np.allclose(out.turnover["stock"], d_pos)
    assert np.allclose(out.turnover["option"], 2 * ATM_VEGA_PER_NOTIONAL * (d_pos + pos.shift(1).fillna(0.0) / 21))
    assert ATM_VEGA_PER_NOTIONAL == pytest.approx(0.1144, abs=2e-4)
    br = cm.apply(out, sim)
    opt = br.by_leg["option"].to_numpy().sum()
    assert opt > 0
    entry = d_pos.to_numpy().sum()
    # one ATM option costs half spread x vega = 4.6 bps of notional; two per synthetic, plus the re-strike
    assert opt >= entry * 2 * ATM_VEGA_PER_NOTIONAL * cm.opt_half_spread_vol
    assert np.isfinite(cm.capacity_usd(out, sim)).any()


def test_short_etf_positions_pay_borrow(sim):
    """Finding (pnl_cost_math, minor): borrow on short ETF legs was silently zero."""
    cm = CostModel()
    for cls, short_sign in ((CashFuturesBasis, 1.0), (EtfNavPremium, -1.0)):
        out = cls().run(sim)
        pos = out.meta["position"][INDEX_KEY]
        short_days = (pos.shift(1) * short_sign > 0)
        assert short_days.sum() > 20
        br = cm.apply(out, sim)
        assert np.allclose(br.borrow[INDEX_KEY], short_days.astype(float) * cm.borrow_default / 252)
        assert br.borrow[INDEX_KEY].sum() > 0
    out = ResidualReversion().run(sim)
    pos, beta = out.meta["position"], out.meta["beta"].fillna(0.0)
    etf_short = (pos * beta).clip(lower=0.0).shift(1).fillna(0.0)
    stock_short = (-pos).clip(lower=0.0).shift(1).fillna(0.0)
    assert etf_short.to_numpy().sum() > 0
    assert np.allclose(out.short_stock, etf_short + stock_short)


# ============================================================================================================
# statistics
# ============================================================================================================
N_OBS_MIX = np.array([5, 12, 22, 30, 30, 45, 60, 116, 116, 250, 400])   # shape of the real null-world scan table


def _null_candidates(rng, k: int, n_obs, n_cand: int, dist: str = "normal") -> ResearchResult:
    """Fake research result with k zero-mean iid keys of one pattern (per-key returns of length n_obs)."""
    n_obs = np.broadcast_to(np.asarray(n_obs), (k,)).astype(int)
    n_max = int(n_obs.max())
    x = rng.standard_normal((k, n_max)) if dist == "normal" else rng.standard_t(3, (k, n_max))
    x = np.where(np.arange(n_max)[None, :] < n_obs[:, None], x * 0.01, np.nan)
    mean = np.nanmean(x, axis=1)
    sd = np.nanstd(x, axis=1, ddof=1)
    d = x - mean[:, None]
    m2 = np.nanmean(d ** 2, axis=1)
    skew, kurt = np.nanmean(d ** 3, axis=1) / m2 ** 1.5, np.nanmean(d ** 4, axis=1) / m2 ** 2
    sr = mean / sd
    cand = pd.DataFrame({
        "pattern": "null", "key": [f"K{i}" for i in range(k)], "n_obs": n_obs, "n_oos": 1000,
        "mean_net_bps": mean * 1e4, "se_bps": sd / np.sqrt(n_obs) * 1e4, "net_bps_cal": mean * 1e4,
        "net_sharpe": sr * np.sqrt(252), "psr": mt.dsr_from_moments(sr, skew, kurt, n_obs, 1),
        "dsr": mt.dsr_from_moments(sr, skew, kurt, n_obs, n_cand), "sr_pp": sr, "skew": skew, "kurt": kurt,
        "capacity_usd": 1e8, "signal_z": 1.0, "direction": 1, "truncation_ok": True, "data_lookahead": False,
        "gate_frac": 1.0, "panel": ""})
    return ResearchResult(patterns=pd.DataFrame({"psr": {"null": 0.5}}), candidates=cand, folds=pd.DataFrame(),
                          oos_net=pd.DataFrame(), oos_net_raw=pd.DataFrame(), truncation={}, walk={}, skipped={},
                          n_trials=61, var_sr_trials=float("nan"), n_candidate_trials=n_cand)


def test_moment_helpers_match_the_series_versions():
    x = np.random.default_rng(0).normal(0.001, 0.01, 300)
    sr, g3, g4 = mt.sharpe_per_period(x), mt.skewness(x), mt.kurtosis(x)
    assert mt.dsr_from_moments(sr, g3, g4, 300, 61) == pytest.approx(mt.dsr(x, 61))
    assert mt.dsr_from_moments(sr, g3, g4, 300, 1) == pytest.approx(mt.psr(x))
    from scipy import stats

    want = stats.ttest_1samp(x, 0.0, alternative="greater").pvalue
    assert float(mt.t_pvalue(x.mean(), x.std(ddof=1) / np.sqrt(300), 300)) == pytest.approx(want)
    assert np.isnan(mt.t_pvalue(1.0, 0.0, 10)) and np.isnan(mt.t_pvalue(1.0, 1.0, 1))


@pytest.mark.parametrize("dist", ["normal", "t3"])
def test_bh_controls_false_discoveries_under_a_global_null(dist):
    """Finding (statistics, major): with p = 1 - PSR on as few as 5 active days, BH rejected something in
    96% of global-null runs at the minimum sample (nominal 10%). The scan now uses a one-sided Student t
    p-value and gives none below MIN_TEST_OBS active days."""
    q, reps, k = 0.10, 160, 200
    rng = np.random.default_rng(7)
    any_bh_min = any_bh_mix = any_promoted = old_any = 0
    for _ in range(reps):
        t = scan_table(_null_candidates(rng, k, MIN_TEST_OBS, 5 * k, dist), fdr_q=q)      # minimum sample
        any_bh_min += bool(t["fdr_pass"].any())
        res = _null_candidates(rng, k, rng.choice(N_OBS_MIX, k), 5 * k, dist)             # realistic mix
        t = scan_table(res, fdr_q=q)
        any_bh_mix += bool(t["fdr_pass"].any())
        any_promoted += bool(t["promoted"].any())
        assert t.loc[t["n_obs"] < MIN_TEST_OBS, "p_value"].isna().all()
        assert not t.loc[t["n_obs"] < MIN_TEST_OBS, "fdr_pass"].any()
        old_p = 1.0 - res.candidates["psr"]                                               # the old rule
        old_any += bool(mt.benjamini_hochberg(old_p, q=q).any())
    slack = 3 * np.sqrt(q * (1 - q) / reps)                                               # binomial noise
    assert any_bh_min / reps <= q + slack, f"P(any BH rejection) at n_obs={MIN_TEST_OBS}: {any_bh_min / reps:.3f}"
    assert any_bh_mix / reps <= q + slack, f"P(any BH rejection), n_obs mix: {any_bh_mix / reps:.3f}"
    assert any_promoted / reps <= q, f"P(any promoted) under the global null: {any_promoted / reps:.3f}"
    assert old_any / reps > 2 * q, "the old normal-approximation p-value should fail this calibration"
    # at the old minimum sample (5 active days) the old rule rejected something in nearly every null run
    worst = sum(bool(mt.benjamini_hochberg(1.0 - _null_candidates(rng, k, 5, 5 * k, dist).candidates["psr"], q=q).any())
                for _ in range(60))
    assert worst / 60 > 0.8


def test_candidate_level_deflated_sharpe_counts_candidate_trials(sim, sim_res):
    """Finding (statistics, major): per-key DSR was deflated by the 61 parameter sets although about
    275 (pattern, key) pairs are evaluated and the best surfaced."""
    res = sim_res
    c = res.candidates
    n_keys = c[c["n_obs"] >= 5].groupby("pattern").size()
    n_cfg = res.patterns["n_configs"]
    assert res.n_trials == int(n_cfg.sum()) == 61
    assert res.n_candidate_trials == int((n_keys * n_cfg.reindex(n_keys.index)).sum()) > 10 * res.n_trials
    row = c[(c["pattern"] == "residual_reversion") & (c["n_obs"] >= 60)].iloc[0]
    wf = res.walk["residual_reversion"]
    x = wf.oos_net_by_key[row["key"]][wf.oos_active[row["key"]]]
    assert row["dsr"] == pytest.approx(mt.dsr(x, res.n_candidate_trials))
    assert row["dsr"] < mt.dsr(x, res.n_trials) or row["dsr"] == 0.0
    assert row["dsr"] == pytest.approx(float(mt.dsr_from_moments(row["sr_pp"], row["skew"], row["kurt"], row["n_obs"],
                                                               res.n_candidate_trials)))
    # the pattern book keeps the parameter-set count
    book = res.oos_net["cash_futures_basis"]
    assert res.patterns.loc["cash_futures_basis", "dsr"] == pytest.approx(mt.dsr(book, 61, 1.0 / (len(book) - 1)))
    # a larger universe raises the hurdle: the count scales with the number of keys
    small = run_research(simulate_market(900, 12, seed=1), train_days=252, patterns=["residual_reversion"], n_cuts=1)
    assert small.n_candidate_trials == 5 * int((small.candidates["n_obs"] >= 5).sum())
    assert 5 * int(n_keys["residual_reversion"]) > 2 * small.n_candidate_trials
    # and with that count a global null rarely shows any key above the gate, whatever the universe size
    rng = np.random.default_rng(3)
    hits = sum(bool((_null_candidates(rng, 2500, 250, 5 * 2500).candidates["dsr"] >= DSR_GATE).any())
               for _ in range(40))
    assert hits <= 4                                                # was 0.45 with n_trials = 61


def test_trial_identity_includes_walk_forward_cost_and_data(tmp_path):
    """Finding (statistics, major): re-tuning the walk-forward itself (train window, objective, costs,
    data set) added zero trials, so the best of 15 variants cleared the gate against a hurdle for 5."""
    md = null_market(500, 12, seed=0)
    led = TrialLedger(tmp_path / "ledger.json")
    cm = CostModel()
    walk_forward(EtfNavPremium, md, cm, train_days=126, ledger=led)
    assert led.total == 5
    walk_forward(EtfNavPremium, md, cm, train_days=126, ledger=led)
    assert led.total == 5 and led.n_evaluations == 10                # identical rerun: no new trial
    walk_forward(EtfNavPremium, md, cm, train_days=189, ledger=led)
    assert led.total == 10                                           # another train window
    walk_forward(EtfNavPremium, md, cm, train_days=189, objective="net_mean", ledger=led)
    assert led.total == 15                                           # another objective
    walk_forward(EtfNavPremium, md, cm.scaled(0.5), train_days=189, ledger=led)
    assert led.total == 20                                           # another cost model
    walk_forward(EtfNavPremium, md, cm, train_days=189, capital_usd=5e6, ledger=led)
    assert led.total == 25                                           # another capital
    walk_forward(EtfNavPremium, null_market(500, 12, seed=1), cm, train_days=189, ledger=led)
    assert led.total == 30                                           # another data set
    # the same panel with more sessions appended is the same data set (the daily loop must not inflate)
    assert bt.data_fingerprint(md.upto(400)) == bt.data_fingerprint(md)
    walk_forward(EtfNavPremium, md.upto(450), cm, train_days=189, ledger=led)
    assert led.total == 30
    # persisted, including the candidate-trial counts
    led.record_candidates("etf_nav_premium", 1, "ctx")
    again = TrialLedger(tmp_path / "ledger.json")
    assert again.total == 30 and again.cands == led.cands
    assert json.loads((tmp_path / "ledger.json").read_text())["version"] == 2
    # the deflation hurdle follows: the same OOS series against more trials has a lower DSR
    a = walk_forward(EtfNavPremium, md, cm, train_days=126, ledger=TrialLedger())
    b = walk_forward(EtfNavPremium, md, cm, train_days=126, ledger=led)
    assert b.n_trials_cumulative == 30 > a.n_trials_cumulative == 5 and b.dsr < a.dsr


def test_shrinkage_cannot_rank_a_losing_key():
    """Finding (statistics, major): one noisy key zeroed the between-key variance, every key collapsed to
    the pattern mean and a key at -20 +/- 1 bps was ranked with a positive expectancy."""
    out = mt.shrink_means([10, 10, 10, 10, -30, 0], [1, 1, 1, 1, 1, 60])
    assert out[4] < -25 and np.allclose(out[:4], 10, atol=0.2)       # was 2.0 for all six
    assert mt.between_variance(np.array([0.0, 1.0, 2.0, 3.0, 10.0]), np.ones(5)) == pytest.approx(
        np.var([0, 1, 2, 3, 10], ddof=1) - 1.0)                      # equal se: the classic estimate
    rng = np.random.default_rng(0)
    rows = []
    spec = {"A": (10, 1, 400), "B": (10, 1, 400), "C": (10, 1, 400), "LOSER": (-20, 1, 400), "NOISY": (0, 60, 6)}
    for k, (m, se, n) in spec.items():
        x = rng.standard_normal(n)
        x = ((x - x.mean()) / x.std(ddof=1) * se * np.sqrt(n) + m) / 1e4
        rows.append({"pattern": "p", "key": k, "n_obs": n, "n_oos": 1000, "mean_net_bps": m, "se_bps": se,
                     "net_bps_cal": m * n / 1000, "net_sharpe": mt.sharpe(x), "psr": mt.psr(x), "dsr": mt.dsr(x, 61),
                     "capacity_usd": 1e8, "signal_z": 2.0, "direction": 1, "truncation_ok": True, "gate_frac": 1.0})
    res = ResearchResult(patterns=pd.DataFrame({"psr": [0.99]}, index=["p"]), candidates=pd.DataFrame(rows),
                         folds=pd.DataFrame(), oos_net=pd.DataFrame(), oos_net_raw=pd.DataFrame(), truncation={},
                         walk={}, skipped={}, n_trials=61, var_sr_trials=0.5)
    cands = scan(res)
    assert [c.key for c in cands] == ["A", "B", "C"] or {c.key for c in cands} == {"A", "B", "C"}
    table = scan_table(res).set_index("key")
    assert table.loc["LOSER", "score"] == 0 and table.loc["LOSER", "tier"] == "BELOW_COST"
    assert table.loc["LOSER", "exp_bps"] < -15 and not table.loc["LOSER", "own_ok"]
    assert table.loc["NOISY", "score"] == 0 and np.isnan(table.loc["NOISY", "p_value"])
    # a key whose own mean is negative is never listed with a positive expectancy, even when filling
    filled = {c.key: c for c in scan(res, fill=True)}
    assert filled["LOSER"].exp_net_bps_day < 0 and filled["LOSER"].extra["tier"] == "BELOW_COST"
    assert "not tradable" in filled["LOSER"].rationale


def test_null_world_is_a_null_for_the_quote_driven_books():
    """Finding (statistics, major): etf_nav_premium showed PSR >= 0.985 on six of six null seeds, because
    the iid premium noise was tradable on the same print. With the execution lag the pattern-level PSR
    is no longer piled up near 1, and a run of the pattern alone does not clear the DSR gate."""
    cm = CostModel()
    psr, dsr = [], []
    for seed in range(20):
        md = null_market(n_days=600, n_stocks=6, seed=seed)
        for cls in (EtfNavPremium, CashFuturesBasis):
            wf = walk_forward(cls, md, cm, train_days=252, ledger=TrialLedger())
            psr.append(wf.psr)
            dsr.append(wf.dsr)
    psr, dsr = np.array(psr), np.array(dsr)
    assert len(psr) == 40
    assert (psr > 0.95).mean() <= 0.10, f"share of null books with PSR > 0.95: {(psr > 0.95).mean():.2f}"
    assert (dsr >= DSR_GATE).sum() == 0


def test_cross_trial_variance_is_not_used_as_the_null_dispersion(sim):
    """Finding (statistics, minor): the ledger variance mixes cost differences between patterns and was
    always replaced by the cap. The hurdle now states what it uses, and the uncapped path refuses a
    variance that is not a null dispersion instead of driving every DSR to zero."""
    led = TrialLedger()
    wf = walk_forward(CashFuturesBasis, sim, CostModel(), train_days=252, ledger=led)
    n = int(wf.oos_net.notna().sum())
    assert wf.var_sr_trials == pytest.approx(1.0 / (n - 1))
    assert wf.dsr == pytest.approx(mt.dsr(wf.oos_net, led.total, 1.0 / (n - 1)))
    led.record_many("costly", [{"i": i} for i in range(20)], np.linspace(-3.0, 0.0, 20))   # net Sharpe of -40 a year
    assert led.var_sr() > 25.0 / (n - 1)
    capped = walk_forward(CashFuturesBasis, sim, CostModel(), train_days=252, ledger=led)
    assert capped.var_sr_trials == pytest.approx(1.0 / (n - 1)) and capped.dsr > 0
    with pytest.raises(ValueError, match="cross-trial Sharpe variance"):
        walk_forward(CashFuturesBasis, sim, CostModel(), train_days=252, ledger=led, cap_trial_variance=False)


# ============================================================================================================
# adaptation
# ============================================================================================================
def _dates(n: int, start: str = "2019-01-01") -> pd.DatetimeIndex:
    return pd.bdate_range(start, periods=n)


def test_weight_caps_hold_on_final_weights(tmp_path):
    """Finding (adaptation, major): the regime multiplier (up to 1.5) was applied after the allocator's
    caps, so single weights reached 0.42 against a cap of 0.35 and a group 0.69 against 0.60."""
    rng = np.random.default_rng(5)
    n = 500
    idx = _dates(n)
    lab = pd.Series(np.where((np.arange(n) // 50) % 2 == 0, "calm", "stressed"), index=idx)
    prev = lab.shift(1).fillna("calm")
    ids = ["a|1", "a|2", "b|1"]
    net = pd.DataFrame(rng.normal(0, 0.01, (n, 3)), index=idx, columns=ids)
    net = net.add(np.where(prev == "calm", 0.003, 0.0002), axis=0)
    c = AdaptiveController(tmp_path / "w.json")
    w, _ = c.replay(net, {"regime": lab, "initial_state": {i: "LIVE" for i in ids},
                          "backtest": {i: {"mean": 0.0016, "std": 0.01} for i in ids}})
    cfg = c.allocator.config
    assert w.to_numpy().max() > 0.2, "the scenario should put real weight on the strategies"
    assert w.to_numpy().max() <= cfg.max_weight + 1e-9
    assert (w["a|1"] + w["a|2"]).max() <= cfg.max_group_weight + 1e-9
    assert w.sum(axis=1).max() <= c.config.gross_cap + 1e-9 and (w >= 0).all().all()
    # the regime multiplier did try to push past the cap
    log = [json.loads(line) for line in (tmp_path / "w.log.jsonl").read_text().splitlines()]
    assert any("clipped to the weight caps" in ch.get("reason", "") for d in log for ch in d["changes"])


def test_thompson_allocator_goes_to_cash_when_every_arm_loses():
    """Finding (adaptation, major): cash was one softmax arm among N, so about N / (N + 1) of capital
    stayed invested in arms that were all losing (0.48 to 0.66 at a daily Sharpe of -0.10)."""
    def invested(sr: float, seed: int, k: int = 5, n: int = 500) -> float:
        rng = np.random.default_rng(seed)
        al = Allocator("thompson")
        w = None
        for d in _dates(n, "2020-01-01"):
            w = al.update(d, pd.Series(rng.normal(sr * 0.01, 0.01, k), index=[f"g{i}|x" for i in range(k)]))
        return float(w.sum())

    losing = [invested(-0.10, s) for s in range(3)]
    assert max(losing) <= 0.10, losing
    assert invested(0.10, 0) > 0.6, "arms with a real edge must still be funded"


def test_drawdown_alarm_leads_to_probation_not_instant_retirement(tmp_path):
    """Finding (adaptation, major): the latched drawdown alarm retired the strategy on the first probation
    day whatever it earned, so the documented 20 clean day reinstatement was unreachable."""
    g = DrawdownGuard(mean=0.001, std=0.01)
    for _ in range(50):
        g.update(0.001)
    while not g.update(-0.03):
        pass
    assert g.alarm and g.drawdown > g.limit
    dd = g.drawdown
    g.rearm()
    assert not g.alarm and g.rearm_level == pytest.approx(1.25 * dd)
    assert not g.update(0.001) and not g.update(-0.001)             # the same breach does not fire again
    while g.drawdown <= 1.25 * dd:
        fired = g.update(-0.02)
    assert fired and g.alarm                                         # a deepening drawdown does
    state = DrawdownGuard.from_state(g.to_state())
    assert state.rearm_level == g.rearm_level

    def replay(tail: np.ndarray, name: str):
        x = np.r_[np.full(60, 0.001), [-0.25], tail]              # one crash day breaches the guard
        net = pd.DataFrame({"s|1": x}, index=_dates(len(x)))
        c = AdaptiveController(tmp_path / f"{name}.json")
        _, tr = c.replay(net, {"initial_state": {"s|1": "LIVE"}, "backtest": {"s|1": {"mean": 0.001, "std": 0.01}}})
        return c, tr

    c, tr = replay(np.full(30, 0.002), "recover")
    assert tr["to"].tolist() == ["PROBATION", "LIVE"], tr.to_string()
    assert "drawdown_guard" in tr["reason"].iloc[0] and "20 clean days" in tr["reason"].iloc[1]
    days = (pd.Timestamp(tr["date"].iloc[1]) - pd.Timestamp(tr["date"].iloc[0])).days
    assert days >= 20 and c.records["s|1"].alarms == 1               # one event, counted once
    c, tr = replay(np.full(30, -0.02), "deepen")
    assert tr["to"].tolist()[:2] == ["PROBATION", "RETIRED"]
    gap = (pd.Timestamp(tr["date"].iloc[1]) - pd.Timestamp(tr["date"].iloc[0])).days
    assert gap >= 1 and "probation" in tr["reason"].iloc[1]


def _monitors_from_own_reference(tmp_path, ref: np.ndarray, tag: str) -> dict:
    """The monitors the controller builds for a LIVE strategy whose reference is its own pre-live sample."""
    from arblab.adapt.lifecycle import StrategyRecord

    c = AdaptiveController(tmp_path / f"m{tag}.json")
    rec = StrategyRecord(id="s", state="LIVE")
    for x in ref:
        c._accumulate(rec, float(x))
    c._ensure_monitors(rec, {})
    assert rec.stats["ref_source"] == "own pre-monitor returns" and rec.stats["ref_n"] == len(ref)
    return c.monitors["s"]


def test_drift_reference_accounts_for_its_estimation_error(tmp_path):
    """Finding (adaptation, major): detectors anchored on about 290 own returns treated that estimate as
    exact, so a stationary strategy alarmed in about one path in three over 1500 days."""
    rng = np.random.default_rng(0)
    ref = rng.normal(0.001, 0.01, 290)
    m = _monitors_from_own_reference(tmp_path, ref, "a")
    mean, std = ref.mean(), ref.std(ddof=1)
    lower = mean - std / np.sqrt(290)
    assert m["page_hinkley"].mean == pytest.approx(lower) and m["cusum"].mean == pytest.approx(lower)
    assert m["drawdown_guard"].mean == pytest.approx(lower)
    assert m["sharpe_decay"].backtest_n == 290 and m["sharpe_decay"].backtest_sharpe == pytest.approx(mean / std)
    # seeded false-alarm rate of the two mean-shift detectors on stationary paths with an ESTIMATED reference
    fired = old_fired = 0
    n_paths = 200
    for s in range(n_paths):
        r = np.random.default_rng(100 + s)
        ref, x = r.normal(0.001, 0.01, 290), r.normal(0.001, 0.01, 1500)
        mu, sd = ref.mean(), ref.std(ddof=1)
        new = [PageHinkley(mean=mu - sd / np.sqrt(290), std=sd), CusumDetector(mean=mu - sd / np.sqrt(290), std=sd)]
        old = [PageHinkley(mean=mu, std=sd), CusumDetector(mean=mu, std=sd)]
        for v in x:
            for d in new + old:
                d.update(float(v))
        fired += any(d.alarm for d in new)
        old_fired += any(d.alarm for d in old)
    assert fired / n_paths <= 0.15, f"false alarm rate with the corrected reference: {fired / n_paths:.3f}"
    assert old_fired / n_paths > 1.5 * max(fired / n_paths, 0.05), (old_fired, fired)
    # the Sharpe monitor widens its standard error with the reference sample size
    a = SharpeDecayMonitor(backtest_sharpe=0.1, backtest_n=0)
    b = SharpeDecayMonitor(backtest_sharpe=0.1, backtest_n=290)
    for v in np.random.default_rng(1).normal(-0.001, 0.01, 126):
        a.update(float(v))
        b.update(float(v))
    assert b.p_value > a.p_value


def test_reentry_rebuilds_the_drift_reference(tmp_path):
    """Finding (adaptation, minor): after RETIRED -> INCUBATE the frozen reference of the first life was
    kept, so the second life was monitored against the sample that had already failed."""
    from arblab.adapt.lifecycle import StrategyRecord

    c = AdaptiveController(tmp_path / "r.json")
    rec = StrategyRecord(id="s", state="INCUBATE")
    rec.stats.update({"n": 300, "s1": 0.3, "s2": 0.03, "s3": 0.0, "s4": 0.0, "ref_mean": 0.001, "ref_std": 0.01,
                      "ref_source": "own pre-monitor returns", "ref_n": 290, "ref_sharpe": 0.1, "probation_n": 3,
                      "probation_sum": 0.01, "looks": 4})
    c._after_transition(rec, {"from": "RETIRED", "to": "INCUBATE"})
    assert set(rec.stats) == {"looks"}, "everything but the look count must start from zero"
    for x in np.random.default_rng(2).normal(0.002, 0.01, 40):
        c._accumulate(rec, float(x))
    rec.state = "PAPER"
    assert c._reference(rec, {}) is not None and rec.stats["ref_n"] == 40


def test_promotion_gate_deflates_by_research_trials_and_looks(tmp_path):
    """Finding (adaptation, minor): the controller deflated by the number of strategies (12 at most) and
    retested every day from day 250."""
    rng = np.random.default_rng(3)
    n = 600
    net = pd.DataFrame({"p": rng.normal(0.0012, 0.01, n)}, index=_dates(n))
    ctx = {"backtest": {"p": {"pbo": 0.1}}}

    def first_promotion(n_trials, name):
        c = AdaptiveController(tmp_path / f"{name}.json")
        _, tr = c.replay(net, dict(ctx, **({"n_trials": n_trials} if n_trials else {})))
        return c, (tr["date"].iloc[0] if len(tr) else None)

    c_few, d_few = first_promotion(0, "few")
    c_many, d_many = first_promotion(5000, "many")
    assert d_few is not None, "the scenario should promote against a single trial"
    assert d_many is None or pd.Timestamp(d_many) > pd.Timestamp(d_few)      # research trials raise the hurdle
    # the gate is evaluated every gate_every observations only, and every look is counted
    gates = c_many.gates
    looks = c_many.records["p"].stats.get("looks", 0)
    assert gates.gate_every == 21
    if d_many is None:
        assert looks == 1 + (n - gates.min_obs) // gates.gate_every
    promo_n = c_few.records["p"].history[0]["reason"]
    n_obs = int(promo_n.split("n_obs ")[1].split(" ")[0])
    assert (n_obs - gates.min_obs) % gates.gate_every == 0
    # deflating by the looks: the same statistics pass with 0 looks and can fail with many
    from arblab.adapt.drift import _deflated_sharpe_prob

    assert _deflated_sharpe_prob(0.12, 500, n_trials=61 + 12) < _deflated_sharpe_prob(0.12, 500, n_trials=61)


def _fake_research(net: pd.DataFrame, realloc: float | None = None) -> SimpleNamespace:
    pats = pd.DataFrame({"pbo_pre": {c: 0.1 for c in net}})
    if realloc is not None:
        pats["realloc_cost"] = realloc
    return SimpleNamespace(oos_net=net, patterns=pats, n_trials=6)


def _adapt_world(n: int = 620, k: int = 4, seed: int = 3):
    full = pd.bdate_range("2017-01-01", periods=n + 300)
    rng = np.random.default_rng(seed)
    md = SimpleNamespace(index_level=pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, n + 300))), index=full),
                         index_iv30=None)
    net = pd.DataFrame(rng.normal(0.0018, 0.01, (n, k)), index=full[300:], columns=[f"p{i}" for i in range(k)])
    return md, net


def test_adapt_resume_equals_a_single_replay(tmp_path):
    """Finding (adaptation, major): a resumed run dropped the return of its first day (the weights decided
    at the last close of the previous run were not carried over) and reported only the resumed slice."""
    md, net = _adapt_world()
    full = run_adapt(_fake_research(net), md, tmp_path / "full.json", reset=True)
    cut = 480
    assert full.weights.iloc[cut - 1].sum() > 0.1, "capital should be invested at the cut for the test to bite"
    p1 = run_adapt(_fake_research(net.iloc[:cut]), md, tmp_path / "part.json", reset=True)
    p2 = run_adapt(_fake_research(net), md, tmp_path / "part.json")
    assert p1.n_steps == cut and p2.n_steps == len(net) - cut and p2.resumed
    assert np.allclose(pd.concat([p1.weights, p2.weights]), full.weights)
    # the resumed result holds the FULL history and equals the single replay, first resumed day included
    assert p2.adaptive.index.equals(full.adaptive.index)
    assert np.allclose(p2.adaptive, full.adaptive) and np.allclose(p2.equal_weight, full.equal_weight)
    assert abs(full.adaptive.iloc[cut]) > 0
    assert p2.performance().loc["adaptive", "n_obs"] == len(net)
    # a third call with nothing new keeps the history
    p3 = run_adapt(_fake_research(net), md, tmp_path / "part.json")
    assert p3.n_steps == 0 and np.allclose(p3.adaptive, full.adaptive)
    assert (tmp_path / "part.returns.csv").exists()
    run_adapt(_fake_research(net.iloc[:50]), md, tmp_path / "part.json", reset=True)
    assert len(pd.read_csv(tmp_path / "part.returns.csv")) == 50        # reset drops the old history


def test_adaptive_book_pays_for_reallocation(tmp_path):
    """Finding (adaptation, minor): moving capital between pattern books changed positions at no cost
    while the equal-weight benchmark never trades."""
    md, net = _adapt_world()
    free = run_adapt(_fake_research(net, 0.0), md, tmp_path / "free.json", reset=True)
    paid = run_adapt(_fake_research(net, 0.002), md, tmp_path / "paid.json", reset=True)
    assert np.allclose(free.weights, paid.weights)
    turn = paid.weights.diff().abs().fillna(paid.weights.abs()).sum(axis=1)
    assert turn.sum() > 0.5
    assert np.allclose(paid.realloc_cost, 0.002 * turn)
    assert np.allclose(paid.adaptive, free.adaptive - 0.002 * turn)
    assert np.allclose(paid.equal_weight, free.equal_weight)
    perf = paid.performance()
    assert perf.loc["adaptive", "realloc_cost_ann"] > 0 and perf.loc["equal_weight", "realloc_cost_ann"] == 0
    assert (free.realloc_cost == 0).all()


def test_research_reports_a_reallocation_cost(sim_res):
    rc = sim_res.patterns["realloc_cost"]
    assert (rc > 0).all() and (rc < 0.05).all()
    assert rc["residual_reversion"] > rc["cash_futures_basis"]       # single stocks cost more than ETF and future


# ============================================================================================================
# integration: candidate tiers and the live data hook
# ============================================================================================================
def test_scan_fills_to_twenty_with_explicit_tiers(sim, sim_res):
    res = sim_res
    table = scan_table(res, sim)
    counts = tier_counts(table)
    assert sum(counts.values()) == len(table) and set(counts) == set(TIERS) | {"REFUSED"}
    strict = scan(res, sim)                                          # default: never padded
    assert all(c.extra["tier"] in ("PROMOTED", "WATCH") and c.exp_net_bps_day > 0 for c in strict)
    cands = scan(res, sim, fill=True)
    assert len(cands) == 20 and [c.rank for c in cands] == list(range(1, 21))
    tiers = [c.extra["tier"] for c in cands]
    assert set(tiers) <= set(TIERS) and tiers == sorted(tiers, key=TIERS.index)      # tier first
    for t in TIERS:
        sc = [c.score for c in cands if c.extra["tier"] == t]
        assert sc == sorted(sc, reverse=True)                                        # then score
    below = [c for c in cands if c.extra["tier"] == "BELOW_COST"]
    assert below, "this small world should need filling"
    assert all(c.exp_net_bps_day <= 0 and c.score == 0 and not c.extra["promoted"] for c in below)
    assert all("not tradable" in c.rationale for c in below)
    exp = [c.exp_net_bps_day for c in below if not c.extra["cap_relaxed"]]
    assert exp == sorted(exp, reverse=True)                                          # best of the rest first
    for c in cands:
        assert c.extra["tier_counts"] == counts and c.extra["shortfall"] == 0
        assert (c.extra["tier"] == "PROMOTED") == c.extra["promoted"]
        if c.extra["promoted"]:
            assert c.extra["fdr_pass"] and c.dsr >= DSR_GATE and c.exp_net_bps_day > 0
    # filling never drops or reorders the capped positive list; it can only add (cap-relaxed) entries
    kept = [(c.key, c.pattern) for c in cands if c.extra["tier"] != "BELOW_COST" and not c.extra["cap_relaxed"]]
    assert kept == [(c.key, c.pattern) for c in strict]
    assert all(c.extra["n_positive"] >= len(strict) for c in cands)
    # a positive pair cut only by a cap outranks every BELOW_COST pair
    n_pos = cands[0].extra["n_positive"]
    assert all(c.extra["tier"] != "BELOW_COST" for c in cands[:n_pos])


def test_cli_scan_prints_tiers_and_counts(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert cli_main(["scan", "--days", "460", "--stocks", "12", "--train", "189", "--seed", "5",
                     "--out", "out/c.json"]) == 0
    out = capsys.readouterr().out
    assert "tiers over all evaluated pairs:" in out and "PROMOTED" in out and "WATCH" in out and "BELOW_COST" in out
    assert "listed 20:" in out and "candidate trials" in out
    payload = json.loads((tmp_path / "out" / "c.json").read_text())
    assert len(payload["candidates"]) == 20 and set(payload["tier_counts"]) == set(TIERS) | {"REFUSED"}
    assert all(c["extra"]["tier"] in TIERS for c in payload["candidates"])
    listed = [c["extra"]["tier"] for c in payload["candidates"]]
    assert listed == sorted(listed, key=TIERS.index)
    if "BELOW_COST" in listed:
        assert "BELOW_COST: net expectancy" in out and "not tradable" in out


@pytest.fixture(scope="module")
def live_dir(tmp_path_factory):
    """Small offline live panels (the same synthetic Yahoo-style world tests/test_live.py uses), saved the
    way `python -m arblab.data.live` saves the real ones."""
    from test_live import DATES, fetchers, make_world

    from arblab.data import live

    panels = live.build_live_panels(n_stocks=9, asof=DATES[-2], **fetchers(make_world()))
    d = tmp_path_factory.mktemp("live")
    live.save_panels(panels, d)
    return d


def test_live_source_runs_both_panels_with_one_ledger_and_one_bh_pass(live_dir, tmp_path, monkeypatch, capsys):
    from arblab.data import live

    monkeypatch.chdir(tmp_path)
    args = ["--source", "live", "--live-dir", str(live_dir), "--train", "126", "--test", "42"]
    assert cli_main(["scan", *args, "--out", "out/live.json"]) == 0
    out = capsys.readouterr().out
    assert "scan on live data" in out and "one Benjamini-Hochberg pass over all pairs" in out
    assert "equity panel skips cash_futures_basis (unmeasurable:" in out
    assert "vol panel skips etf_nav_premium (unmeasurable:" in out
    assert "equity panel skips skew_rv (unavailable:" in out
    assert "DATA LOOKAHEAD" in out and "static snapshot" in out
    assert "tiers over all evaluated pairs:" in out and "listed" in out
    payload = json.loads((tmp_path / "out" / "live.json").read_text())
    cands = payload["candidates"]
    assert cands and all(c["extra"]["tier"] in TIERS for c in cands)
    # weight-reading patterns are refused on the static-weight panels; the rest come from both panels
    pats = {c["pattern"] for c in cands}
    assert not pats & {"sparse_basket_arb", "dispersion", "implied_corr_timing"}
    assert pats <= {"residual_reversion", "lead_lag", "vrp_index_hedged"}
    assert {c["extra"]["panel"] for c in cands} <= {"equity", "vol"}
    # one shared ledger: 3 patterns per panel, each recorded once with its own data fingerprint
    ledger = json.loads((tmp_path / "state" / "trial_ledger.json").read_text())
    panels = live.load_panels(live_dir)
    n_configs = sum(len(registry()[p].param_grid()) for k in ("equity", "vol") for p in live.live_patterns(panels[k]))
    assert ledger["total"] == n_configs == payload["n_trials"]
    assert len(ledger["cands"]) == 6 and payload["n_candidate_trials"] == ledger["n_candidate_trials"]
    # the merged result deflates every key by the final cumulative count, whatever the panel order
    from arblab.pipeline import run_research as rr

    led = TrialLedger()
    parts = [rr(panels[k], CostModel(), ledger_path=led, train_days=126, test_days=42, step=42,
                patterns=live.live_patterns(panels[k]), n_cuts=1) for k in ("vol", "equity")]
    assert parts[0].n_trials < parts[1].n_trials == n_configs
    merged = combine_results(parts, ["vol", "equity"])
    assert merged.n_trials == n_configs and merged.n_candidate_trials == led.n_candidate_trials
    assert set(merged.patterns["panel"]) == {"equity", "vol"} and len(merged.patterns) == 6
    c = merged.candidates
    assert np.allclose(c["dsr"].fillna(-1), pd.Series(mt.dsr_from_moments(
        c["sr_pp"], c["skew"], c["kurt"], c["n_obs"], merged.n_candidate_trials)).fillna(-1))
    table = scan_table(merged)
    # ONE BH pass: the mask equals BH on the pooled p-values of both panels
    assert table["fdr_pass"].tolist() == mt.benjamini_hochberg(table["p_value"], q=0.10).tolist()
    assert set(table["panel"]) == {"equity", "vol"}
    # backtest, adapt and report accept the live source too
    assert cli_main(["backtest", *args, "--no-ledger"]) == 0
    assert "data_lookahead" in capsys.readouterr().out
    assert cli_main(["adapt", *args, "--no-ledger", "--reset"]) == 0
    assert "lifecycle:" in capsys.readouterr().out
    assert cli_main(["report", *args, "--no-ledger", "--null-seeds", "0", "--out", "reports/live.md"]) == 0
    text = (tmp_path / "reports" / "live.md").read_text()
    assert "Data lookahead" in text and "All evaluated pairs by tier" in text and "\u2014" not in text
    assert "unmeasurable" in text


def test_no_em_dashes_in_changed_files():
    root = __import__("pathlib").Path(__file__).resolve().parents[1]
    for path in list((root / "arblab").rglob("*.py")) + list((root / "tests").glob("*.py")) + [root / "README.md"]:
        text = path.read_text()
        assert "\u2014" not in text and "\u2013" not in text, path
