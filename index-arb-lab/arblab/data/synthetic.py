"""Synthetic market simulator with independently switchable planted edges.

Purpose: give the lab a world where the truth is known. `null_market` has no exploitable relation
(anything the pipeline "finds" there is a false discovery); `simulate_market` plants edges that the
pipeline must recover.

Timing: every value at row t is known at the close of t. Latent states that drive the return of
day t+1 (vol states, OU deviations, skew spread) are dated t, so implied vols at t are honest
conditional forecasts of returns after t.

Units: returns are simple daily returns; vols, rates, fees, yields and gaps are annualized decimals;
`fut_dte` is calendar days; implied variance uses a 21-session window annualized with 252.

Random streams: each model component draws from its own generator seeded by (seed, component id),
so switching an edge on or off never changes the draws of any other component. A null world and a
planted world with the same seed share the same underlying noise.
"""
from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from ..types import MarketData

ALL_EDGES: tuple[str, ...] = (
    "basis_mr", "etf_premium_mr", "residual_ou", "lead_lag", "vrp", "corr_premium",
    "rebalance", "borrow_gap", "earnings_rich", "skew_mr",
)

SECTORS: tuple[str, ...] = ("Tech", "Financials", "Health", "Energy", "Consumer", "Industrials")
IV_WINDOW = 21          # sessions covered by the 30-calendar-day implied vol
EARNINGS_PERIOD = 63    # sessions between earnings dates of one stock
YEAR = 252

DEFAULT_PARAMS: dict = {
    "start": "2019-01-02",
    # ---- factor model ----
    "mkt_vol": 0.15,            # sqrt of the long-run mean of annualized market variance
    "mkt_logvol_sd": 0.35,      # stationary sd of log market vol
    "mkt_vol_hl": 40.0,         # half-life (sessions) of log market vol
    "idio_scale_sd": 0.20,      # stationary sd of the log common scale of sector and idio vol
    "idio_scale_hl": 60.0,
    "sector_vol": 0.08,         # annualized vol of each sector factor at scale 1
    "idio_vol_median": 0.22,
    "equity_premium": 0.05,     # annual drift per unit beta on top of the rate
    "rate": 0.04,
    "div_yield": 0.013,
    "index_start": 4000.0,
    "etf_fee": 0.0009,          # annual ETF fee drag on NAV
    # ---- noise at bid/ask scale (present in every world) ----
    "basis_noise": 1.0e-4,      # sd of iid futures basis noise (fraction of fair value)
    "premium_noise": 1.5e-4,    # sd of iid ETF premium noise
    "iv_noise": 0.005,          # relative sd of iid multiplicative IV noise
    "skew_noise": 0.002,        # sd of iid skew noise (vol units)
    "gap_noise": 0.001,         # sd of iid implied forward gap noise (annualized)
    "events_per_year": 4.0,
    # ---- planted edge sizes ----
    "basis_hl": 5.0, "basis_sd": 15.0e-4,
    "premium_hl": 3.0, "premium_sd": 10.0e-4,
    "ou_n": 10, "ou_hl": 8.0, "ou_sd": 0.025,          # sd of the log-price deviation
    "ll_n": 10, "ll_coef": 0.15,
    "vrp_n": 15, "vrp_points": 0.03,
    "corr_prem_mean": 0.08, "corr_prem_sd": 0.03, "corr_prem_hl": 30.0,
    "reb_drift_per_adv": 0.01,   # run-up per unit of demand_adv (mean abs demand 3 gives about 3%)
    "reb_revert_frac": 1.0 / 3.0, "reb_revert_days": 10,
    "gap_n": 8, "gap_sd": 0.01, "gap_hl": 15.0,
    "earn_n": 12, "earn_overstate": 1.20,
    "skew_n": 10, "skew_sd": 0.012, "skew_hl": 10.0, "skew_ret_coef": 0.08, "skew_iv_coef": 0.5,
}

_STREAMS = {name: i for i, name in enumerate((
    "static", "mkt_vol", "idio_scale", "mkt", "sector", "idio", "rate", "div", "earn_jump", "events",
    "volume", "basis_noise", "premium_noise", "iv_noise", "index_iv_noise", "skew_common", "skew_noise",
    "index_skew_noise", "gap_noise", "borrow", "sub_ou", "sub_ll", "sub_vrp", "sub_gap", "sub_earn",
    "sub_skew", "e_basis", "e_premium", "e_ou", "e_corr", "e_gap", "e_skew",
))}


def _rng(seed: int, name: str) -> np.random.Generator:
    """Independent generator for one model component."""
    return np.random.default_rng([int(seed), _STREAMS[name]])


def _phi(half_life: float) -> float:
    """AR(1) coefficient with the given half-life in sessions."""
    return float(0.5 ** (1.0 / half_life))


def _ar1(rng: np.random.Generator, shape, phi: float, sd: float) -> np.ndarray:
    """Zero-mean stationary Gaussian AR(1) along axis 0 with stationary sd `sd`."""
    e = rng.standard_normal(shape) * sd * np.sqrt(1.0 - phi * phi)
    e[0] = e[0] / np.sqrt(1.0 - phi * phi)
    return lfilter([1.0], [1.0, -phi], e, axis=0)


def _fwd_mean_exp2(x: np.ndarray, mu: float, phi: float, sd: float, horizon: int) -> np.ndarray:
    """Mean over h = 0..horizon-1 of E[exp(2 x[t+h]) | x[t]] for a Gaussian AR(1) with mean mu.

    Exact: x[t+h] | x[t] ~ N(mu + phi^h (x[t]-mu), sd^2 (1 - phi^(2h))).
    """
    h = np.arange(horizon)
    ph = phi ** h
    m = mu + np.outer(x - mu, ph)
    v = sd * sd * (1.0 - ph * ph)
    return np.exp(2.0 * m + 2.0 * v).mean(axis=1)


def _subset(seed: int, name: str, n_stocks: int, k: int) -> np.ndarray:
    """Sorted random ticker positions for an edge subset (size capped at a third of the universe)."""
    k = int(max(1, min(k, max(1, n_stocks // 3))))
    return np.sort(_rng(seed, name).choice(n_stocks, size=k, replace=False))


def _third_fridays(first: pd.Timestamp, last: pd.Timestamp) -> pd.DatetimeIndex:
    """Quarterly (Mar, Jun, Sep, Dec) third Fridays covering [first, last] plus one beyond."""
    out = []
    for y in range(first.year, last.year + 2):
        for m in (3, 6, 9, 12):
            d = pd.Timestamp(year=y, month=m, day=1)
            d = d + pd.Timedelta(days=(4 - d.dayofweek) % 7 + 14)
            out.append(d)
    return pd.DatetimeIndex(out)


def simulate_market(n_days: int = 1500, n_stocks: int = 60, seed: int = 0,
                    edges: Optional[Iterable[str]] = None, **kw) -> MarketData:
    """Simulate a full MarketData panel.

    edges: iterable of names from ALL_EDGES to plant; None means all, empty means the null world.
    kw: overrides for keys of DEFAULT_PARAMS (unknown keys raise).
    meta['edges'] lists the active edges, meta['planted'] gives per-edge details (tickers, sizes).

    Approximations (stated, not hidden):
    - index weights are float-cap weights from total-return closes; the index is a price index whose
      return is the weighted constituent total return minus the dividend yield accrual.
    - implied variances use the weights and fees of day t for the whole 21-session window, and add
      the unconditional variance of planted return components (OU, lead-lag).
    """
    unknown = set(kw) - set(DEFAULT_PARAMS)
    if unknown:
        raise TypeError(f"unknown simulator parameters: {sorted(unknown)}")
    p = {**DEFAULT_PARAMS, **kw}
    active = tuple(ALL_EDGES) if edges is None else tuple(e for e in ALL_EDGES if e in set(edges))
    bad = set(edges or ()) - set(ALL_EDGES)
    if bad:
        raise ValueError(f"unknown edges: {sorted(bad)}")
    on = set(active)
    T, N = int(n_days), int(n_stocks)
    if T < 30 or N < 6:
        raise ValueError("need n_days >= 30 and n_stocks >= 6")
    planted: dict[str, dict] = {}

    dates = pd.bdate_range(p["start"], periods=T)
    tickers = [f"S{i:03d}" for i in range(N)]
    names = lambda idx: [tickers[i] for i in idx]  # noqa: E731

    # ---------------- static cross-section ----------------
    rs = _rng(seed, "static")
    beta = np.clip(rs.normal(1.0, 0.30, N), 0.4, 1.9)
    gamma = rs.uniform(0.6, 1.4, N)
    idio = np.clip(p["idio_vol_median"] * np.exp(rs.normal(0.0, 0.30, N)), 0.12, 0.45)
    sec_id = rs.permutation(np.arange(N) % len(SECTORS))
    cap0 = 2.0e10 * np.exp(rs.normal(0.0, 1.0, N))
    price0 = rs.uniform(20.0, 300.0, N)
    turn = 0.004 * np.exp(rs.normal(0.0, 0.3, N))          # daily dollar turnover as a fraction of cap
    earn_off = rs.integers(5, 5 + EARNINGS_PERIOD, N)
    earn_sd = rs.uniform(0.03, 0.07, N)                    # sd of the earnings-day jump return
    skew_lvl = rs.uniform(0.02, 0.05, N)
    shares = cap0 / price0

    # ---------------- latent vol states (dated t, drive day t+1) ----------------
    phi_m, s_m = _phi(p["mkt_vol_hl"]), p["mkt_logvol_sd"]
    mu_m = np.log(p["mkt_vol"]) - s_m * s_m                # so E[exp(2x)] = mkt_vol^2
    x = mu_m + _ar1(_rng(seed, "mkt_vol"), T, phi_m, s_m)
    phi_c, s_c = _phi(p["idio_scale_hl"]), p["idio_scale_sd"]
    mu_c = -s_c * s_c                                      # so E[exp(2y)] = 1
    y = mu_c + _ar1(_rng(seed, "idio_scale"), T, phi_c, s_c)
    prev = lambda a: np.concatenate([a[:1], a[:-1]])       # noqa: E731  state known the day before
    sig_m = np.exp(prev(x)) / np.sqrt(YEAR)                # daily market vol applying to day t
    scale = np.exp(prev(y)) / np.sqrt(YEAR)
    A_m = _fwd_mean_exp2(x, mu_m, phi_m, s_m, IV_WINDOW)   # annualized E market var over t+1..t+21
    A_c = _fwd_mean_exp2(y, mu_c, phi_c, s_c, IV_WINDOW)   # E squared idio scale over the same window

    # ---------------- rates ----------------
    rate = p["rate"] + _ar1(_rng(seed, "rate"), T, _phi(250.0), 0.003)
    divy = p["div_yield"] + _ar1(_rng(seed, "div"), T, _phi(250.0), 0.001)

    # ---------------- factor returns ----------------
    mkt = sig_m * _rng(seed, "mkt").standard_normal(T)                       # demeaned market shock
    sec = p["sector_vol"] * scale[:, None] * _rng(seed, "sector").standard_normal((T, len(SECTORS)))
    eps = idio[None, :] * scale[:, None] * _rng(seed, "idio").standard_normal((T, N))
    drift = (prev(rate)[:, None] + p["equity_premium"] * beta[None, :]) / YEAR
    ret = drift + mkt[:, None] * beta[None, :] + sec[:, sec_id] * gamma[None, :] + eps

    # ---------------- earnings (schedule extends past the panel for IV windows) ----------------
    t_ext = np.arange(T + IV_WINDOW + 1)[:, None]
    earn_ext = (t_ext >= earn_off[None, :]) & ((t_ext - earn_off[None, :]) % EARNINGS_PERIOD == 0)
    earn = earn_ext[:T]
    ret = ret + earn * earn_sd[None, :] * _rng(seed, "earn_jump").standard_normal((T, N))

    # extra annualized variance per stock from planted return components (unconditional)
    extra_var = np.zeros(N)
    lam = np.zeros(N)                                       # loading on yesterday's market shock

    # ---------------- planted: OU residual ----------------
    ou_idx = _subset(seed, "sub_ou", N, p["ou_n"])
    if "residual_ou" in on:
        ph = _phi(p["ou_hl"])
        u = _ar1(_rng(seed, "e_ou"), (T, len(ou_idx)), ph, p["ou_sd"])
        du = np.diff(u, axis=0, prepend=u[:1])
        ret[:, ou_idx] += du
        extra_var[ou_idx] += YEAR * 2.0 * p["ou_sd"] ** 2 * (1.0 - ph)
        planted["residual_ou"] = {"tickers": names(ou_idx), "half_life_days": p["ou_hl"],
                                  "log_price_sd": p["ou_sd"]}

    # ---------------- planted: lead-lag ----------------
    ll_idx = _subset(seed, "sub_ll", N, p["ll_n"])
    if "lead_lag" in on:
        lam[ll_idx] = p["ll_coef"]
        lagged = np.concatenate([[0.0], mkt[:-1]])
        ret += lagged[:, None] * lam[None, :]
        planted["lead_lag"] = {"tickers": names(ll_idx), "coef": p["ll_coef"]}

    # ---------------- planted: skew spread (drives next-day return and IV) ----------------
    sk_idx = _subset(seed, "sub_skew", N, p["skew_n"])
    skew_spread = np.zeros((T, N))
    if "skew_mr" in on:
        skew_spread[:, sk_idx] = _ar1(_rng(seed, "e_skew"), (T, len(sk_idx)), _phi(p["skew_hl"]), p["skew_sd"])
        ret += p["skew_ret_coef"] * prev(skew_spread)
        planted["skew_mr"] = {"tickers": names(sk_idx), "half_life_days": p["skew_hl"],
                              "spread_sd": p["skew_sd"], "next_day_return_coef": p["skew_ret_coef"],
                              "iv_coef": p["skew_iv_coef"]}

    # ---------------- index events ----------------
    re = _rng(seed, "events")
    n_ev = int(min(round(p["events_per_year"] * T / YEAR), N // 3)) if T >= 80 else 0
    member = np.ones((T, N), dtype=bool)
    ev_rows = []
    reb = np.zeros((T, N))
    if n_ev > 0:
        small = np.argsort(cap0)[: max(n_ev, N // 2)]
        ev_tk = re.choice(small, size=n_ev, replace=False)
        ann = np.sort(re.integers(40, T - 11, n_ev))
        gap = re.integers(5, 11, n_ev)
        is_add = re.permutation(np.arange(n_ev) % 2 == 0)
        mag = re.uniform(1.0, 5.0, n_ev)
        for k in range(n_ev):
            i, a, e = int(ev_tk[k]), int(ann[k]), int(ann[k] + gap[k])
            d = float(mag[k]) if is_add[k] else -float(mag[k])
            if is_add[k]:
                member[:e, i] = False
            else:
                member[e:, i] = False
            total = p["reb_drift_per_adv"] * d
            reb[a + 1:e + 1, i] += total / (e - a)
            r1 = min(T, e + 1 + int(p["reb_revert_days"]))
            reb[e + 1:r1, i] -= total * p["reb_revert_frac"] / p["reb_revert_days"]
            ev_rows.append((tickers[i], dates[a], dates[e], "add" if is_add[k] else "delete", d))
    index_events = pd.DataFrame(ev_rows, columns=["ticker", "announce_date", "effective_date", "kind", "demand_adv"])
    if "rebalance" in on:
        ret += reb
        planted["rebalance"] = {"tickers": list(index_events["ticker"]),
                                "drift_per_demand_adv": p["reb_drift_per_adv"],
                                "revert_frac": p["reb_revert_frac"], "revert_days": p["reb_revert_days"]}

    # ---------------- prices, weights, index ----------------
    ret[0] = 0.0
    ret = np.maximum(ret, -0.5)
    close = price0[None, :] * np.cumprod(1.0 + ret, axis=0)
    cap = shares[None, :] * close
    wcap = cap * member
    w = wcap / wcap.sum(axis=1, keepdims=True)
    idx_ret = (prev(w) * ret).sum(axis=1) - prev(divy) / YEAR
    idx_ret[0] = 0.0
    index_level = p["index_start"] * np.cumprod(1.0 + idx_ret)

    # ---------------- futures ----------------
    exp_dates = _third_fridays(dates[0], dates[-1])
    front = exp_dates[np.searchsorted(exp_dates.values, dates.values, side="left")]
    dte = np.asarray((front - dates).days, dtype=float)
    fair = index_level * np.exp((rate - divy) * dte / 365.0)
    basis = p["basis_noise"] * _rng(seed, "basis_noise").standard_normal(T)
    if "basis_mr" in on:
        basis = basis + _ar1(_rng(seed, "e_basis"), T, _phi(p["basis_hl"]), p["basis_sd"])
        planted["basis_mr"] = {"half_life_days": p["basis_hl"], "sd": p["basis_sd"]}
    basis = np.where(dte == 0, 0.0, basis)                 # the future settles to cash at expiry
    fut_price = fair * (1.0 + basis)

    # ---------------- ETF ----------------
    etf_nav = index_level / 10.0 * np.exp(-p["etf_fee"] * np.arange(T) / YEAR)
    prem = p["premium_noise"] * _rng(seed, "premium_noise").standard_normal(T)
    if "etf_premium_mr" in on:
        prem = prem + _ar1(_rng(seed, "e_premium"), T, _phi(p["premium_hl"]), p["premium_sd"])
        planted["etf_premium_mr"] = {"half_life_days": p["premium_hl"], "sd": p["premium_sd"]}
    etf_price = etf_nav * (1.0 + prem)

    # ---------------- dollar volume ----------------
    dvol = cap * turn[None, :] * np.exp(0.3 * _rng(seed, "volume").standard_normal((T, N)) - 0.045) * (1.0 + earn)

    # ---------------- implied vols ----------------
    cs = np.vstack([np.zeros((1, N)), np.cumsum(earn_ext, axis=0)])
    n_earn_fwd = cs[np.arange(T) + IV_WINDOW + 1] - cs[np.arange(T) + 1]   # earnings in t+1..t+21
    jump_true = n_earn_fwd * (earn_sd ** 2)[None, :] * YEAR / IV_WINDOW
    diffusive = (np.outer(A_m, beta ** 2 + lam ** 2)
                 + np.outer(A_c, (gamma * p["sector_vol"]) ** 2 + idio ** 2) + extra_var[None, :])
    fair_var = diffusive + jump_true                        # unbiased forecast of 252 * mean r^2
    er_idx = _subset(seed, "sub_earn", N, p["earn_n"])
    over = np.ones(N)
    if "earnings_rich" in on:
        over[er_idx] = p["earn_overstate"]
        planted["earnings_rich"] = {"tickers": names(er_idx), "implied_move_ratio": p["earn_overstate"]}
    s_iv = p["iv_noise"]
    noise = np.exp(2.0 * s_iv * _rng(seed, "iv_noise").standard_normal((T, N)) - 2.0 * s_iv * s_iv)
    iv = np.sqrt((diffusive + jump_true * (over ** 2)[None, :]) * noise)
    vrp_idx = _subset(seed, "sub_vrp", N, p["vrp_n"])
    if "vrp" in on:
        iv[:, vrp_idx] += p["vrp_points"]
        planted["vrp"] = {"tickers": names(vrp_idx), "vol_points": p["vrp_points"]}
    if "skew_mr" in on:
        iv = iv + p["skew_iv_coef"] * skew_spread
    iv = np.maximum(iv, 0.03)

    # index: unbiased forecast of index variance plus an optional implied correlation premium
    onehot = (sec_id[None, :] == np.arange(len(SECTORS))[:, None]).astype(float)      # sector x stock
    sec_load = (w * gamma[None, :]) @ onehot.T                                         # T x sector
    idx_fair = (A_m * ((w @ beta) ** 2 + (w @ lam) ** 2)
                + A_c * (p["sector_vol"] ** 2 * (sec_load ** 2).sum(axis=1) + (w ** 2) @ (idio ** 2))
                + (w ** 2 * (extra_var[None, :] + jump_true)).sum(axis=1))
    sd_fair = np.sqrt(fair_var)
    cross = (w * sd_fair).sum(axis=1) ** 2 - (w ** 2 * fair_var).sum(axis=1)
    corr_prem = np.zeros(T)
    if "corr_premium" in on:
        corr_prem = p["corr_prem_mean"] + _ar1(_rng(seed, "e_corr"), T, _phi(p["corr_prem_hl"]), p["corr_prem_sd"])
        planted["corr_premium"] = {"mean": p["corr_prem_mean"], "sd": p["corr_prem_sd"],
                                   "half_life_days": p["corr_prem_hl"]}
    inoise = np.exp(2.0 * s_iv * _rng(seed, "index_iv_noise").standard_normal(T) - 2.0 * s_iv * s_iv)
    index_iv = np.sqrt(np.maximum(idx_fair + corr_prem * cross, 1e-6) * inoise)
    fair_corr = (idx_fair - (w ** 2 * fair_var).sum(axis=1)) / cross

    # ---------------- skew ----------------
    g = np.exp(_ar1(_rng(seed, "skew_common"), T, _phi(250.0), 0.15))
    skew = (skew_lvl[None, :] * g[:, None] + skew_spread
            + p["skew_noise"] * _rng(seed, "skew_noise").standard_normal((T, N)))
    index_skew = 0.06 * g + 0.5 * p["skew_noise"] * _rng(seed, "index_skew_noise").standard_normal(T)

    # ---------------- borrow and implied forward gap ----------------
    rb = _rng(seed, "borrow")
    n_htb = max(1, N // 12)
    htb_idx = np.sort(rb.choice(N, size=n_htb, replace=False))
    fee = np.full((T, N), 0.0025)
    fee[:, htb_idx] = rb.uniform(0.03, 0.12, n_htb)[None, :] * np.exp(_ar1(rb, (T, n_htb), _phi(60.0), 0.3))
    gap = -fee + p["gap_noise"] * _rng(seed, "gap_noise").standard_normal((T, N))
    gap_idx = _subset(seed, "sub_gap", N, p["gap_n"])
    if "borrow_gap" in on:
        gap[:, gap_idx] += _ar1(_rng(seed, "e_gap"), (T, len(gap_idx)), _phi(p["gap_hl"]), p["gap_sd"])
        planted["borrow_gap"] = {"tickers": names(gap_idx), "sd": p["gap_sd"], "half_life_days": p["gap_hl"]}

    # ---------------- assemble ----------------
    df = lambda a: pd.DataFrame(a, index=dates, columns=tickers)   # noqa: E731
    sr = lambda a, n: pd.Series(np.asarray(a), index=dates, name=n)  # noqa: E731
    meta = {
        "source": "synthetic", "seed": int(seed), "edges": active, "planted": planted, "params": dict(p),
        "earnings_period": EARNINGS_PERIOD, "iv_window": IV_WINDOW,
        "hard_to_borrow": names(htb_idx),
        "truth": {
            "beta": pd.Series(beta, index=tickers), "idio_vol": pd.Series(idio, index=tickers),
            "earnings_jump_sd": pd.Series(earn_sd, index=tickers),
            "fair_implied_corr": sr(fair_corr, "fair_implied_corr"),
            "corr_premium": sr(corr_prem, "corr_premium"),
            "fut_expiry": pd.Series(front, index=dates, name="fut_expiry"),
        },
    }
    md = MarketData(
        dates=dates, close=df(close), dollar_volume=df(dvol), index_level=sr(index_level, "index_level"),
        index_weights=df(w), etf_price=sr(etf_price, "etf_price"), etf_nav=sr(etf_nav, "etf_nav"),
        fut_price=sr(fut_price, "fut_price"), fut_dte=sr(dte, "fut_dte"), rate=sr(rate, "rate"),
        index_div_yield=sr(divy, "index_div_yield"), iv30=df(iv), index_iv30=sr(index_iv, "index_iv30"),
        skew25=df(skew), index_skew25=sr(index_skew, "index_skew25"), implied_fwd_gap=df(gap),
        borrow_fee=df(fee), earnings=df(earn.copy()), index_events=index_events,
        sector=pd.Series([SECTORS[k] for k in sec_id], index=tickers, name="sector"), meta=meta,
    )
    md.validate()
    return md


def null_market(n_days: int = 1500, n_stocks: int = 60, seed: int = 0, **kw) -> MarketData:
    """World with no planted edge: same model and same noise draws as simulate_market, edges off."""
    return simulate_market(n_days=n_days, n_stocks=n_stocks, seed=seed, edges=(), **kw)
