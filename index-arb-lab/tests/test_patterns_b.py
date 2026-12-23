"""Tests for the volatility and parity patterns (7 to 12). Fixtures are local to this file."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from arblab.patterns import registry
from arblab.patterns.dispersion import Dispersion, _days_since, _hysteresis, _implied_corr
from arblab.patterns.earnings_vol_rv import EarningsVolRv
from arblab.patterns.implied_corr_timing import ImpliedCorrTiming
from arblab.patterns.parity_borrow import ParityBorrow
from arblab.patterns.skew_rv import SkewRv
from arblab.patterns.vrp_index_hedged import VrpIndexHedged
from arblab.types import INDEX_KEY, LEG_CLASSES, MarketData

PATTERNS = [Dispersion, ImpliedCorrTiming, VrpIndexHedged, ParityBorrow, EarningsVolRv, SkewRv]
T, N = 600, 12
JUMP_SD = 0.05          # earnings-day jump, daily return units
TENOR = 21


def _ar1(rng: np.random.Generator, n: int, phi: float, sd: float) -> np.ndarray:
    e = rng.normal(0.0, sd, n)
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x


def _martingale_gap(rng: np.random.Generator, n: int, k: int, sd: float = 2e-3, p_reset: float = 0.05) -> np.ndarray:
    """Gap path under which the parity package PnL is a martingale: the expected gap change times
    30/365 offsets the carry gap/252. Explosive drift between random resets to zero."""
    kk = (365.0 / 30.0) / 252.0
    drift = (kk + p_reset) / (1.0 - p_reset)
    g = np.zeros((n, k))
    for t in range(1, n):
        reset = rng.random(k) < p_reset
        g[t] = np.where(reset, 0.0, g[t - 1] * (1.0 + drift)) + rng.normal(0.0, sd, k)
    return g


def make_md(seed: int = 0, n_t: int = T, n: int = N, index_iv_mult=1.0, stock_iv_mult=None,
            earn_implied_mult: float = 1.0, skew_phi: float = 1.0, gap_mode: str = "martingale") -> MarketData:
    """Small one-factor market. By default it is a FAIR world: implied variance equals the true
    conditional variance of the next return and is a martingale, so variance trades have zero mean.

    index_iv_mult     : scalar or length n_t array multiplying the fair index IV (rich index vol).
    stock_iv_mult     : length n array multiplying fair stock IVs (rich single-name vol).
    earn_implied_mult : multiplier on the earnings jump variance priced into IV (1 = fair).
    skew_phi          : AR(1) coefficient of the stock skew spread (1 = random walk, no edge).
    gap_mode          : 'martingale' (no edge) or 'revert' (dislocations that converge).
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-04", periods=n_t)
    tk = [f"S{i:02d}" for i in range(n)]
    caps = rng.lognormal(0.0, 0.6, n)
    w = caps / caps.sum()
    beta = rng.uniform(0.7, 1.3, n)

    def var_path(v0, k):  # variance martingale, daily vol of vol 3%
        s = 0.03
        return v0 * np.exp(np.cumsum(rng.normal(0.0, s, (n_t, k)) - 0.5 * s * s, axis=0))

    vf = var_path(0.15 ** 2, 1)[:, 0]                         # annualized factor variance
    vi = var_path(rng.uniform(0.15, 0.30, n) ** 2, n)         # annualized idio variances

    earn = np.zeros((n_t, n), dtype=bool)
    offs = rng.integers(20, 60, n)
    for j in range(n):
        earn[offs[j]::63, j] = True
    # rows whose next 21 sessions contain an earnings row: t in [E-21, E-1]
    pre = np.zeros((n_t, n), dtype=bool)
    for j in range(n):
        for e in np.flatnonzero(earn[:, j]):
            pre[max(e - TENOR, 0):e, j] = True
    jump_var_ann = JUMP_SD ** 2 * 252.0 / TENOR               # jump variance spread over the tenor, annualized

    ef, ei = rng.normal(size=n_t), rng.normal(size=(n_t, n))
    ret = np.zeros((n_t, n))
    ret[1:] = (beta * np.sqrt(vf[:-1, None] / 252.0) * ef[1:, None] + np.sqrt(vi[:-1] / 252.0) * ei[1:])
    ret = ret + earn * rng.normal(0.0, JUMP_SD, (n_t, n))
    iret = ret @ w

    stock_var = beta ** 2 * vf[:, None] + vi
    iv = np.sqrt(stock_var + pre * jump_var_ann * earn_implied_mult)
    if stock_iv_mult is not None:
        iv = iv * np.asarray(stock_iv_mult)
    index_var = (w @ beta) ** 2 * vf + (vi * w ** 2).sum(axis=1) + (pre * w ** 2).sum(axis=1) * jump_var_ann
    index_iv = np.sqrt(index_var) * index_iv_mult

    close = pd.DataFrame(100.0 * np.cumprod(1.0 + ret, axis=0), index=dates, columns=tk)
    level = pd.Series(1000.0 * np.cumprod(1.0 + iret), index=dates)
    rate = pd.Series(0.03, index=dates)
    div = pd.Series(0.015, index=dates)
    dte = pd.Series(90.0 - (np.arange(n_t) % 63) * 365.0 / 252.0, index=dates)
    nav = level / 10.0

    iskew = 0.05 + np.cumsum(rng.normal(0.0, 0.002, n_t))
    sbeta = rng.uniform(0.5, 1.5, n)
    resid = np.zeros((n_t, n))
    e = rng.normal(0.0, 0.003, (n_t, n))
    for t in range(1, n_t):
        resid[t] = skew_phi * resid[t - 1] + e[t]
    skew = 0.04 + sbeta * iskew[:, None] + resid

    if gap_mode == "martingale":
        gap = _martingale_gap(rng, n_t, n)
    else:
        gap = np.zeros((n_t, n))
        shock = (rng.random((n_t, n)) < 0.02) * -rng.uniform(0.03, 0.08, (n_t, n))
        for t in range(1, n_t):
            gap[t] = 0.9 * gap[t - 1] + shock[t]
        gap = gap + rng.normal(0.0, 2e-4, (n_t, n))

    md = MarketData(
        dates=dates, close=close,
        dollar_volume=pd.DataFrame(5e7, index=dates, columns=tk),
        index_level=level, index_weights=pd.DataFrame(np.tile(w, (n_t, 1)), index=dates, columns=tk),
        etf_price=nav * (1.0 + _ar1(rng, n_t, 0.7, 2e-4)), etf_nav=nav,
        fut_price=level * np.exp((rate - div) * dte / 365.0) * (1.0 + _ar1(rng, n_t, 0.7, 2e-4)),
        fut_dte=dte, rate=rate, index_div_yield=div,
        iv30=pd.DataFrame(iv, index=dates, columns=tk), index_iv30=pd.Series(index_iv, index=dates),
        skew25=pd.DataFrame(skew, index=dates, columns=tk), index_skew25=pd.Series(iskew, index=dates),
        implied_fwd_gap=pd.DataFrame(gap, index=dates, columns=tk),
        borrow_fee=pd.DataFrame(0.0, index=dates, columns=tk),
        earnings=pd.DataFrame(earn, index=dates, columns=tk),
    )
    md.validate()
    return md


@pytest.fixture(scope="module")
def md() -> MarketData:
    return make_md(seed=1)


def _tstat(out) -> tuple[float, float]:
    """Mean and t-stat of the daily gross summed across keys."""
    x = out.gross.sum(axis=1).to_numpy()
    sd = x.std(ddof=1)
    return float(x.mean()), float(x.mean() / sd * np.sqrt(len(x))) if sd > 0 else 0.0


# --------------------------------------------------------------------------- contract tests
def test_registry_discovers_all():
    reg = registry()
    for cls in PATTERNS:
        assert reg[cls.name] is cls
        assert cls.__module__.endswith("." + cls.name)


@pytest.mark.parametrize("cls", PATTERNS)
def test_metadata(cls):
    assert 3 <= len(cls.param_grid()) <= 6
    assert cls.param_grid()[0] == cls.default_params()
    assert all(set(g) == set(cls.default_params()) for g in cls.param_grid())
    assert cls.thesis and cls.failure_mode and cls.family
    assert set(cls.legs) <= set(LEG_CLASSES)
    for text in (cls.thesis, cls.failure_mode, cls.__doc__):
        assert "\u2014" not in text


@pytest.mark.parametrize("cls", PATTERNS)
def test_shapes_and_no_nan(cls, md):
    pat = cls()
    assert pat.available(md)
    out = pat.run(md)
    keys = [INDEX_KEY] if cls is ImpliedCorrTiming else md.tickers
    frames = [out.gross, out.signal, *out.turnover.values()]
    if out.short_stock is not None:
        frames.append(out.short_stock)
    for f in frames:
        assert f.index.equals(md.dates)
        assert list(f.columns) == keys
        assert np.isfinite(f.to_numpy(dtype=float)).all()
    assert set(out.turnover) <= set(LEG_CLASSES)
    assert all((f.to_numpy() >= 0).all() for f in out.turnover.values())
    assert out.pattern == cls.name
    assert (out.signal != 0).to_numpy().any(), "fixture should make the pattern trade"
    assert (out.gross.iloc[0] == 0).all()


@pytest.mark.parametrize("cls", PATTERNS)
def test_truncation_invariance(cls, md):
    for params in cls.param_grid()[:2]:
        full = cls(**params).run(md)
        for cut in (217, 388, 541):
            part = cls(**params).run(md.upto(cut))
            assert len(part.gross) == cut + 1
            for name in ("gross", "signal"):
                a = getattr(part, name).to_numpy()
                b = getattr(full, name).iloc[: cut + 1].to_numpy()
                assert np.allclose(a, b, atol=1e-10), f"{cls.name}.{name} leaks future data at cut {cut}"
            for leg, f in part.turnover.items():
                assert np.allclose(f.to_numpy(), full.turnover[leg].iloc[: cut + 1].to_numpy(), atol=1e-10)


@pytest.mark.parametrize("cls", PATTERNS)
def test_no_turnover_or_pnl_when_flat(cls, md):
    """With an unreachable entry threshold the signal stays flat: no position, no turnover, no PnL."""
    never = {"rich_ratio": 1e9, "cheap_ratio": 0.0} if cls is EarningsVolRv else {"entry": 1e9}
    out = cls(**never).run(md)
    assert (out.signal == 0).all().all()
    assert (out.gross == 0).all().all()
    assert all((f == 0).all().all() for f in out.turnover.values())


@pytest.mark.parametrize("cls", PATTERNS)
def test_turnover_only_when_position(cls, md):
    """Turnover on day t needs a position at close t or a position held into t."""
    out = cls().run(md)
    active = (out.signal != 0) | (out.signal.shift(1).fillna(0.0) != 0)
    tot = sum(out.turnover.values())
    assert (tot.where(~active, 0.0) == 0).all().all()
    assert (out.gross.where(out.signal.shift(1).fillna(0.0) == 0, 0.0) == 0).all().all()


# --------------------------------------------------------------------------- helper unit tests
def test_implied_corr_exact():
    rng = np.random.default_rng(3)
    dates = pd.bdate_range("2022-01-03", periods=5)
    s = pd.DataFrame(rng.uniform(0.15, 0.5, (5, 6)), index=dates)
    w = pd.DataFrame(rng.uniform(0.5, 2.0, (5, 6)), index=dates)
    w = w.div(w.sum(axis=1), axis=0)
    rho = 0.37
    own = (w ** 2 * s ** 2).sum(axis=1)
    idx = np.sqrt(own + rho * ((w * s).sum(axis=1) ** 2 - own))
    assert np.allclose(_implied_corr(idx, s, w), rho)
    # a missing name is dropped and the remaining weights renormalized
    s2 = s.copy()
    s2.iloc[:, 0] = np.nan
    w5 = w.iloc[:, 1:].div(w.iloc[:, 1:].sum(axis=1), axis=0)
    own5 = (w5 ** 2 * s.iloc[:, 1:] ** 2).sum(axis=1)
    idx5 = np.sqrt(own5 + rho * ((w5 * s.iloc[:, 1:]).sum(axis=1) ** 2 - own5))
    assert np.allclose(_implied_corr(idx5, s2, w), rho)


def test_hysteresis_band():
    z = pd.DataFrame({"a": [0.0, 1.2, 0.8, 0.4, 0.2, -0.4, -1.5, -0.6, np.nan, 2.0]})
    st = _hysteresis(z, entry=1.0, exit_=0.3)["a"].tolist()
    assert st == [0, 1, 1, 1, 0, 0, -1, -1, 0, 1]
    assert _hysteresis(z, 1.0, 0.3, allow_neg=False)["a"].tolist() == [0, 1, 1, 1, 0, 0, 0, 0, 0, 1]


def test_days_since():
    e = pd.DataFrame({"a": [False, True, False, False, True, False]})
    d = _days_since(e)["a"]
    assert np.isnan(d.iloc[0]) and d.iloc[1:].tolist() == [0, 1, 2, 0, 1]


# --------------------------------------------------------------------------- edge present / absent
def _rich_index_mult(n_t: int = T) -> np.ndarray:
    """Index IV persistently rich (mean 1.35x fair) with a mean-reverting AR(1) component."""
    phi = 0.95
    return 1.35 + 0.12 * _ar1(np.random.default_rng(99), n_t, phi, np.sqrt(1.0 - phi ** 2))


EDGE_WORLDS = {
    "dispersion": dict(index_iv_mult=_rich_index_mult()),
    "implied_corr_timing": dict(index_iv_mult=1.15),
    "vrp_index_hedged": dict(stock_iv_mult=np.where(np.arange(N) % 4 == 0, 1.30, 1.0)),
    "parity_borrow": dict(gap_mode="revert"),
    "earnings_vol_rv": dict(earn_implied_mult=3.0),
    "skew_rv": dict(skew_phi=0.9),
}


@pytest.mark.parametrize("cls", PATTERNS)
def test_edge_present_is_found(cls):
    out = cls().run(make_md(seed=11, **EDGE_WORLDS[cls.name]))
    mean, t = _tstat(out)
    assert mean > 0 and t > 2.0, f"{cls.name}: mean {mean:.2e}, t {t:.2f}"


@pytest.mark.parametrize("cls", PATTERNS)
@pytest.mark.parametrize("seed", [5, 6, 7])
def test_edge_absent_is_not_found(cls, seed):
    out = cls().run(make_md(seed=seed))
    assert (out.signal != 0).to_numpy().any()
    _, t = _tstat(out)
    assert abs(t) < 3.0, f"{cls.name}: t {t:.2f} in a world with no edge"


def test_edge_direction_matches_world():
    """The planted worlds are traded in the intended direction."""
    out = Dispersion().run(make_md(seed=11, **EDGE_WORLDS["dispersion"]))
    assert out.signal.to_numpy().max() > 0                       # rich implied correlation: dispersion on
    out = VrpIndexHedged().run(make_md(seed=11, **EDGE_WORLDS["vrp_index_hedged"]))
    rich = np.arange(N) % 4 == 0
    days_on = (out.signal > 0).sum()
    assert days_on[rich].mean() > 5 * max(days_on[~rich].mean(), 1.0)
    out = EarningsVolRv().run(make_md(seed=11, **EDGE_WORLDS["earnings_vol_rv"]))
    assert (out.signal > 0).sum().sum() > 5 * (out.signal < 0).sum().sum()


# --------------------------------------------------------------------------- pattern specific
def _gap_md(gap: np.ndarray, fee: float | None = None) -> MarketData:
    base = make_md(seed=2, n_t=len(gap), n=3)
    g = pd.DataFrame(np.repeat(gap[:, None], 3, axis=1), index=base.dates, columns=base.tickers)
    base.implied_fwd_gap = g
    base.borrow_fee = None if fee is None else g * 0.0 + fee
    return base


def test_parity_reversal_sign_convention():
    """Gap dislocates to -5% and converges to 0: the reversal (long synthetic, short stock) earns
    positive carry and positive mark to market on every day it is held."""
    rng = np.random.default_rng(0)
    n = 260
    gap = rng.normal(0.0, 1e-4, n)
    gap[150:181] += np.linspace(-0.05, 0.0, 31)
    md_ = _gap_md(gap)
    out = ParityBorrow().run(md_)
    pos = np.sign(out.signal["S00"])
    assert pos.iloc[150] == 1 and (pos.iloc[:150] == 0).all()   # enters at the close of the shock day
    on = out.short_stock["S00"] > 0
    assert on.sum() >= 5 and not on.iloc[150] and on.iloc[151]  # earns from the next day
    assert (out.short_stock["S00"][on] == 1.0).all()
    assert (out.gross["S00"][on] > 0).all() and (out.gross["S00"][~on] == 0).all()
    # exact accounting on the first held day
    exp = -gap[150] / 252.0 + (gap[151] - gap[150]) * 30.0 / 365.0
    assert np.isclose(out.gross["S00"].iloc[151], exp)
    # review fix (pnl_cost_math): the synthetic forward is costed as two ATM options in the option leg
    # (gross vega), not as stock notional at the stock spread with a hard-coded zero option turnover
    from arblab.patterns.parity_borrow import ATM_VEGA_PER_NOTIONAL
    assert np.isclose(ATM_VEGA_PER_NOTIONAL, 0.3989422804 * np.sqrt(30.0 / 365.0))
    assert np.isclose(out.turnover["stock"]["S00"].iloc[150], 1.0)
    assert np.isclose(out.turnover["option"]["S00"].iloc[150], 2.0 * ATM_VEGA_PER_NOTIONAL)
    assert np.isclose(out.turnover["option"]["S00"].iloc[152], 2.0 * ATM_VEGA_PER_NOTIONAL / 21.0)   # re-strike
    assert (out.turnover["option"]["S00"][~on & ~on.shift(-1, fill_value=False)] == 0).all()


def test_parity_conversion_and_borrow():
    rng = np.random.default_rng(1)
    n = 260
    gap = rng.normal(0.0, 1e-4, n)
    gap[150:181] += np.linspace(0.05, 0.0, 31)
    out = ParityBorrow().run(_gap_md(gap))
    on = np.sign(out.signal["S00"]).shift(1) == -1
    assert on.sum() >= 5 and (out.gross["S00"][on] > 0).all()   # long stock, short synthetic
    assert (out.short_stock == 0).all().all()
    assert (ParityBorrow(allow_conversion=False).run(_gap_md(gap)).signal == 0).all().all()
    # a negative gap fully explained by the borrow fee is not traded
    neg = rng.normal(0.0, 1e-4, n)
    shock = np.zeros(n)
    shock[150:181] = np.linspace(-0.05, 0.0, 31)
    md_ = _gap_md(neg + shock)
    md_.borrow_fee = md_.implied_fwd_gap * 0.0 + (-shock)[:, None]
    assert (ParityBorrow().run(md_).signal == 0).all().all()
    # net_borrow_in_gross moves the fee from short_stock into gross
    md_fee = _gap_md(neg + shock, fee=0.01)
    a, b = ParityBorrow().run(md_fee), ParityBorrow(net_borrow_in_gross=True).run(md_fee)
    held_ = a.short_stock["S00"]
    assert held_.sum() > 0 and (b.short_stock == 0).all().all()
    assert np.allclose((a.gross - b.gross)["S00"], held_ * 0.01 / 252.0)


def test_dispersion_structure():
    p = Dispersion.default_params()
    out = Dispersion().run(make_md(seed=11, **EDGE_WORLDS["dispersion"]))
    n_on = (out.signal != 0).sum(axis=1)
    assert 0 < n_on.max() <= p["n_names"]
    assert (Dispersion(allow_reverse=False).run(make_md(seed=5)).signal >= 0).all().all()


def test_implied_corr_timing_caps_and_band():
    p = ImpliedCorrTiming.default_params()
    out = ImpliedCorrTiming().run(make_md(seed=11, **EDGE_WORLDS["implied_corr_timing"]))
    u = out.meta["position"]
    assert u.abs().max() <= p["cap"] + 1e-12 and u.max() > 0
    moves = u.diff().abs()
    changed = moves[(moves > 0) & (u != 0) & (u.shift(1) != 0)]
    assert (changed > p["trade_band"]).all()                    # resizes only outside the no-trade band


def test_vrp_earnings_filter():
    md_ = make_md(seed=11, stock_iv_mult=np.full(N, 1.0) + 0.3 * (np.arange(N) == 0))
    out = VrpIndexHedged().run(md_)
    p = VrpIndexHedged.default_params()
    dsl = _days_since(md_.earnings)
    blocked = (dsl < p["post_earn_days"]) | ((dsl >= 63 - 21 - p["earn_buffer"]) & (dsl <= 63 + p["earn_buffer"]))
    assert (out.signal["S00"] != 0).sum() > 100
    assert (out.signal.where(blocked, 0.0) == 0).all().all()
    md_.earnings = None                                          # optional field: runs without it
    assert (VrpIndexHedged().run(md_).signal["S00"] != 0).sum() > (out.signal["S00"] != 0).sum()


def test_earnings_window_and_exit():
    md_ = make_md(seed=11, **EDGE_WORLDS["earnings_vol_rv"])
    p = EarningsVolRv.default_params()
    out = EarningsVolRv().run(md_)
    dsl = _days_since(md_.earnings)
    on = out.signal != 0
    assert on.to_numpy().any()
    assert (dsl.where(on) >= 63 - p["pre_days"]).where(on, True).all().all()
    assert not (on & md_.earnings).to_numpy().any()             # flat at the close of the earnings row
    # the position held into the earnings row earns that day's PnL
    held_into = on.shift(1, fill_value=False) & md_.earnings
    assert held_into.to_numpy().any() and (out.gross.where(held_into) != 0).where(held_into, True).all().all()
    # nothing trades before min_events earnings rows have been observed
    n_ev = md_.earnings.cumsum()
    assert not (on & (n_ev < p["min_events"])).to_numpy().any()


def test_skew_sign_convention():
    """Stock skew spikes above its index-implied level and decays: short the spread (+1) and earn."""
    md_ = make_md(seed=2, n_t=300, n=3)
    rng = np.random.default_rng(4)
    sk = 0.04 + md_.index_skew25.to_numpy()[:, None] + rng.normal(0.0, 2e-4, (300, 3))
    sk[200:221, 0] += np.linspace(0.03, 0.0, 21)
    md_.skew25 = pd.DataFrame(sk, index=md_.dates, columns=md_.tickers)
    out = SkewRv().run(md_)
    # review fix (lookahead): the decision made on the row 200 quotes is filled at the close of row 201
    # (exec_lag = 1), so the quote that triggers is never the quote that fills
    assert out.signal["S00"].iloc[200] == 0 and out.signal["S00"].iloc[201] > 0
    assert SkewRv(exec_lag=0).run(md_).signal["S00"].iloc[200] > 0   # same-print diagnostic
    assert out.gross["S00"].iloc[201:215].sum() > 0.015         # most of the 3 vol point spike is captured
    half = SkewRv(vega_scale=0.5).run(md_)
    assert np.allclose(half.gross, 0.5 * out.gross) and np.allclose(half.turnover["option"], 0.5 * out.turnover["option"])
