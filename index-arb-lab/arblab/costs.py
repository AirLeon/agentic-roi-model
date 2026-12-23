"""Transaction cost model: spread, square-root impact, borrow and financing, with recalibration from fills.

All costs are returned as fractions of the capital allocated to a key per day (same unit as
PatternOutput.gross), so `net = gross - total`. Parameters named `_bps` are basis points of traded
notional, `_vol` are implied-vol decimals, `_usd` are dollars. Everything is causal: the cost booked at
row t uses market data from rows <= t only.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np
import pandas as pd

from .types import INDEX_KEY, LEG_CLASSES, MarketData, PatternOutput
from .utils import TRADING_DAYS

MULT_KEYS = LEG_CLASSES + ("borrow", "financing")


def _ones() -> dict[str, float]:
    return {k: 1.0 for k in MULT_KEYS}


@dataclass
class CostBreakdown:
    """date x key cost frames, fractions of allocated capital per day. total = spread + impact + borrow
    + financing; net = gross - total. `by_leg` holds spread + impact per leg class."""

    spread: pd.DataFrame
    impact: pd.DataFrame
    borrow: pd.DataFrame
    financing: pd.DataFrame
    total: pd.DataFrame
    net: pd.DataFrame
    by_leg: dict[str, pd.DataFrame] = field(default_factory=dict)

    def summary_bps(self) -> pd.DataFrame:
        """Mean daily cost per key in bps of capital, one column per component."""
        parts = {"spread": self.spread, "impact": self.impact, "borrow": self.borrow,
                 "financing": self.financing, "total": self.total}
        return pd.DataFrame({k: v.mean() * 1e4 for k, v in parts.items()})


@dataclass
class CostModel:
    """Per-leg-class cost parameters. See `apply` for the formulas."""

    # stock leg
    stock_half_spread_min_bps: float = 1.0     # half spread of the most liquid names
    stock_half_spread_max_bps: float = 25.0
    stock_spread_ref_adv_usd: float = 1e9      # ADV at or above which the minimum half spread applies
    impact_k: float = 0.5                      # square-root law coefficient (cost in units of daily sigma)
    adv_window: int = 20
    vol_window: int = 20
    default_sigma_daily: float = 0.02          # used until vol_window has enough history
    fallback_adv_usd: float = 1e7              # used where a ticker has no dollar volume yet
    # liquid defaults for INDEX_KEY (basket traded as a program) and non-ticker keys
    index_adv_usd: float = 2e10
    index_sigma_daily: float = 0.01
    # etf and future legs
    etf_half_spread_bps: float = 0.5
    etf_adv_usd: float = 2e10
    fut_half_spread_bps: float = 0.25
    fut_adv_usd: float = 1e11
    fut_roll_cost_bps: float = 0.5             # calendar-spread crossing cost per roll, bps of held notional
    fut_max_gross: float = 1.0                 # cap for the held-future proxy (multiples of capital)
    # option leg (turnover unit = vega per unit capital, cost = vega * half spread in vol)
    opt_half_spread_vol: float = 0.004
    index_opt_half_spread_vol: float = 0.0015
    opt_vega_adv_usd: float = 5e6              # rough daily tradable vega (USD per 1.00 vol), single name
    index_opt_vega_adv_usd: float = 2e9
    # carry costs
    borrow_default: float = 0.003              # annualized general-collateral borrow fee
    financing_spread: float = 0.004            # annualized funding spread over `md.rate` on held stock/etf
    financing_max_gross: float = 2.0           # cap for the held stock + etf proxy (multiples of capital)
    mult: dict[str, float] = field(default_factory=_ones)
    # rolling liquidity of the last panel seen (identity checked on the source frames); not a parameter
    _liq_cache: dict = field(default_factory=dict, init=False, repr=False, compare=False)

    # ------------------------------------------------------------------ helpers
    def _m(self, leg: str) -> float:
        return float(self.mult.get(leg, 1.0))

    def _stock_liquidity(self, md: MarketData, index: pd.Index, keys: pd.Index) -> tuple[pd.DataFrame, pd.DataFrame]:
        """(ADV in USD, daily sigma) per key, trailing windows ending at t inclusive."""
        c = self._liq_cache
        src = (md.dollar_volume, md.close, md.index_level)
        if c.get("src") is None or any(a is not b for a, b in zip(c["src"], src)) \
                or c.get("win") != (self.adv_window, self.vol_window):
            mp = max(5, self.vol_window // 2)
            c.clear()
            c.update(src=src, win=(self.adv_window, self.vol_window),
                     adv=md.dollar_volume.rolling(self.adv_window, min_periods=1).mean(),
                     sig=md.close.pct_change().rolling(self.vol_window, min_periods=mp).std(),
                     isig=md.index_level.pct_change().rolling(self.vol_window, min_periods=mp).std())
        adv, sig, isig = c["adv"], c["sig"], c["isig"]
        adv = adv.reindex(index=index, columns=keys)
        sig = sig.reindex(index=index, columns=keys)
        is_ticker = np.array([k in md.close.columns for k in keys], dtype=bool)
        for j, k in enumerate(keys):
            if not is_ticker[j]:
                adv[k] = self.index_adv_usd
                sig[k] = isig.reindex(index).fillna(self.index_sigma_daily)
        adv = adv.where(adv > 0).fillna(self.fallback_adv_usd)
        sig = sig.where(sig > 0).fillna(self.default_sigma_daily)
        return adv, sig

    def stock_half_spread_bps(self, adv_usd):
        """Half spread in bps as a function of ADV: min * sqrt(ref / ADV), clipped to [min, max]."""
        hs = self.stock_half_spread_min_bps * np.sqrt(self.stock_spread_ref_adv_usd / adv_usd)
        return np.clip(hs, self.stock_half_spread_min_bps, self.stock_half_spread_max_bps)

    @staticmethod
    def _leg(out: PatternOutput, leg: str, index: pd.Index, keys: pd.Index) -> pd.DataFrame:
        tv = out.turnover.get(leg)
        if tv is None:
            return pd.DataFrame(0.0, index=index, columns=keys)
        return tv.reindex(index=index, columns=keys).abs().fillna(0.0)

    @staticmethod
    def _held_proxy(tv: pd.DataFrame, cap: float, on: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """Gross held notional proxy for row t (position carried out of the close of t).

        APPROXIMATION (PatternOutput carries no positions). With `on` (bool, True while the pattern
        reports a nonzero signal, i.e. a position is on): min(turnover accumulated since the last flat
        row, cap) while on, 0 when flat. Without `on`: min(cumulative turnover, cap), which is exact for
        open-and-hold only and never releases the position. Both are causal."""
        c = tv.cumsum()
        if on is None:
            return c.clip(upper=cap)
        base = c.where(~on).ffill().fillna(0.0)
        return (c - base).clip(upper=cap).where(on, 0.0)

    @staticmethod
    def _meta_frame(out: PatternOutput, name: str, index: pd.Index, keys: pd.Index,
                    sub: Optional[str] = None) -> Optional[pd.DataFrame]:
        """Non-negative date x key frame stored in out.meta[name] (or out.meta[name][sub]); None if absent."""
        meta = out.meta if isinstance(out.meta, dict) else {}
        v = meta.get(name)
        if sub is not None:
            v = v.get(sub) if isinstance(v, dict) else None
        if not isinstance(v, pd.DataFrame):
            return None
        return v.reindex(index=index, columns=keys).abs().fillna(0.0)

    def _option_split(self, out: PatternOutput, index: pd.Index, keys: pd.Index,
                      tv_o: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """(single-name vega, index vega) traded. The option leg class is split by UNDERLYING, not by
        output key: a pattern states which part of its 'option' turnover is index option vega in
        out.meta['option_index_turnover'] (date x key, same unit). Without that frame the legacy rule
        applies: everything reported under INDEX_KEY is index vega, everything else single-name vega."""
        idx = self._meta_frame(out, "option_index_turnover", index, keys)
        if idx is None:
            is_index = np.array([k == INDEX_KEY for k in keys], dtype=bool)
            idx = tv_o * is_index.astype(float)[None, :]
        idx = idx.clip(upper=tv_o)
        return tv_o - idx, idx

    def held_exposure(self, out: PatternOutput, index: pd.Index, keys: pd.Index) -> tuple[pd.DataFrame, pd.DataFrame]:
        """(cash notional, future notional) held over (t-1 -> t) per unit capital, date x key.

        Order of preference: an explicit out.meta['held_cash'] / ['held_future'] frame (already aligned
        with returns); the exact holdings a pattern reports in out.meta['exposure'] (leg -> notional
        carried out of each close, shifted one row here); and only as a last resort the cumulative
        turnover proxy (_held_proxy), which overstates holdings for any pattern that resizes or rolls."""
        on = self._on_mask(out, index, keys)
        expo = out.meta.get("exposure") if isinstance(out.meta, dict) else None
        cash = self._meta_frame(out, "held_cash", index, keys)
        fut = self._meta_frame(out, "held_future", index, keys)
        if cash is None:
            if isinstance(expo, dict):
                parts = [self._meta_frame(out, "exposure", index, keys, leg) for leg in ("stock", "etf")]
                cash = sum((x for x in parts if x is not None), pd.DataFrame(0.0, index=index, columns=keys))
                cash = cash.shift(1).fillna(0.0)
            else:
                tv = self._leg(out, "stock", index, keys) + self._leg(out, "etf", index, keys)
                cash = self._held_proxy(tv, self.financing_max_gross, on).shift(1).fillna(0.0)
        if fut is None:
            if isinstance(expo, dict):
                fut = self._meta_frame(out, "exposure", index, keys, "future")
                fut = pd.DataFrame(0.0, index=index, columns=keys) if fut is None else fut
                fut = fut.shift(1).fillna(0.0)
            else:
                fut = self._held_proxy(self._leg(out, "future", index, keys), self.fut_max_gross, on).shift(1).fillna(0.0)
        return cash, fut

    @staticmethod
    def _on_mask(out: PatternOutput, index: pd.Index, keys: pd.Index) -> Optional[pd.DataFrame]:
        """True where the pattern's signal is nonzero (a position is on). None when the signal is never
        nonzero, in which case the caller falls back to the cumulative proxy."""
        sig = getattr(out, "signal", None)
        if sig is None:
            return None
        on = sig.reindex(index=index, columns=keys).fillna(0.0) != 0.0
        return on if bool(on.to_numpy().any()) else None

    # ------------------------------------------------------------------ main
    def apply(self, out: PatternOutput, md: MarketData, capital_usd: float = 1e6) -> CostBreakdown:
        """Cost every leg of a pattern run. Formulas (tv = turnover per unit capital on day t):

        stock : tv * (half_spread_bps(ADV) / 1e4 + impact_k * sigma_daily * sqrt(tv * capital / ADV))
                ADV = trailing `adv_window` mean of dollar volume; INDEX_KEY uses liquid defaults.
        etf   : tv * (etf_half_spread_bps / 1e4 + impact with etf_adv_usd and index sigma)
        future: same with fut_* parameters, plus fut_roll_cost_bps on the future notional held into a
                roll day (days where md.fut_dte increases).
        option: vega traded * half spread in vol. The spread is chosen by UNDERLYING: index option vega
                (out.meta['option_index_turnover'], see _option_split) pays index_opt_half_spread_vol,
                single-name vega pays opt_half_spread_vol, whatever key the pattern reports under.
                No impact term.
        borrow: short_stock[t] * fee[t-1] / 252, fee = md.borrow_fee when present else borrow_default
                (keys without a fee column, such as the ETF under INDEX_KEY, use borrow_default).
        financing: financing_spread / 252 on the stock + etf notional held over (t-1 -> t).
                This is ONLY the spread over the benchmark rate. The benchmark rate itself is not a
                cost here: patterns book cash legs as funded excess returns (cash return minus
                rate * dt) in gross, so the rate is counted exactly once, there.
        Held notionals come from held_exposure(): exact holdings reported by the pattern in
        out.meta['exposure'] (or 'held_cash' / 'held_future'), else the cumulative-turnover proxy.
        Per-leg multipliers in `mult` scale each component (set by recalibrate / scaled).
        """
        index, keys = out.gross.index, out.gross.columns
        zero = pd.DataFrame(0.0, index=index, columns=keys)
        adv, sig = self._stock_liquidity(md, index, keys)
        isig = sig[INDEX_KEY] if INDEX_KEY in sig.columns else (
            md.index_level.pct_change().rolling(self.vol_window, min_periods=max(5, self.vol_window // 2)).std()
            .reindex(index).fillna(self.index_sigma_daily))

        def sqrt_impact(tv: pd.DataFrame, adv_, sigma_) -> pd.DataFrame:
            part = np.sqrt(tv * capital_usd / adv_)
            return tv * part.mul(sigma_, axis=0) * self.impact_k if isinstance(sigma_, pd.Series) \
                else tv * part * sigma_ * self.impact_k

        tv_s, tv_e = self._leg(out, "stock", index, keys), self._leg(out, "etf", index, keys)
        tv_f, tv_o = self._leg(out, "future", index, keys), self._leg(out, "option", index, keys)

        sp_s = tv_s * self.stock_half_spread_bps(adv) / 1e4 * self._m("stock")
        im_s = sqrt_impact(tv_s, adv, sig) * self._m("stock")
        sp_e = tv_e * self.etf_half_spread_bps / 1e4 * self._m("etf")
        im_e = sqrt_impact(tv_e, self.etf_adv_usd, isig) * self._m("etf")
        sp_f = tv_f * self.fut_half_spread_bps / 1e4
        held_c, held_f = self.held_exposure(out, index, keys)
        roll_day = (md.fut_dte.diff() > 0).reindex(index).fillna(False).astype(float)
        sp_f = (sp_f + held_f.mul(roll_day, axis=0) * self.fut_roll_cost_bps / 1e4) * self._m("future")
        im_f = sqrt_impact(tv_f, self.fut_adv_usd, isig) * self._m("future")
        tv_o_name, tv_o_index = self._option_split(out, index, keys, tv_o)
        sp_o = (tv_o_name * self.opt_half_spread_vol + tv_o_index * self.index_opt_half_spread_vol) * self._m("option")

        spread = sp_s + sp_e + sp_f + sp_o
        impact = im_s + im_e + im_f

        if out.short_stock is not None:
            short = out.short_stock.reindex(index=index, columns=keys).abs().fillna(0.0)
            fee = pd.DataFrame(self.borrow_default, index=index, columns=keys)
            if md.borrow_fee is not None:
                bf = md.borrow_fee.reindex(index=index, columns=keys)
                fee = bf.where(bf.notna(), fee)
            borrow = short * fee.shift(1).bfill(limit=1) / TRADING_DAYS * self._m("borrow")
        else:
            borrow = zero.copy()

        financing = held_c * self.financing_spread / TRADING_DAYS * self._m("financing")

        total = spread + impact + borrow + financing
        by_leg = {"stock": sp_s + im_s, "etf": sp_e + im_e, "future": sp_f + im_f, "option": sp_o}
        return CostBreakdown(spread=spread, impact=impact, borrow=borrow, financing=financing, total=total,
                             net=out.gross - total, by_leg=by_leg)

    # ------------------------------------------------------------------ stress / sizing
    def scaled(self, mult: float) -> "CostModel":
        """Copy with every cost component multiplied by `mult` (stress test, e.g. 2.0 = costs doubled)."""
        return replace(self, mult={k: self._m(k) * float(mult) for k in MULT_KEYS})

    def breakeven_edge_bps(self, leg_mix: dict[str, float], adv_usd: Optional[float] = None,
                           sigma_daily: Optional[float] = None, capital_usd: float = 1e6,
                           index_key: bool = False, round_trip: bool = True) -> float:
        """Gross edge per trade, in bps of capital, needed to pay trading costs for one position.

        leg_mix: one-way entry size per leg class (notional per unit capital; vega per unit capital for
        'option'). round_trip doubles it (entry + exit). Stock liquidity defaults to the index defaults
        when `index_key`, else to adv_usd / sigma_daily (defaults: spread reference ADV, default sigma).
        Excludes borrow and financing, which accrue with holding time.
        """
        unknown = set(leg_mix) - set(LEG_CLASSES)
        if unknown:
            raise ValueError(f"unknown leg classes: {sorted(unknown)}")
        adv_s = adv_usd if adv_usd is not None else (self.index_adv_usd if index_key else self.stock_spread_ref_adv_usd)
        sg_s = sigma_daily if sigma_daily is not None else (self.index_sigma_daily if index_key else self.default_sigma_daily)

        def lin(tv: float, hs_bps: float, adv_: float, sg: float) -> float:
            return tv * (hs_bps / 1e4 + self.impact_k * sg * np.sqrt(tv * capital_usd / adv_))

        cost = 0.0
        tv = abs(leg_mix.get("stock", 0.0))
        cost += self._m("stock") * lin(tv, float(self.stock_half_spread_bps(adv_s)), adv_s, sg_s)
        tv = abs(leg_mix.get("etf", 0.0))
        cost += self._m("etf") * lin(tv, self.etf_half_spread_bps, self.etf_adv_usd, self.index_sigma_daily)
        tv = abs(leg_mix.get("future", 0.0))
        cost += self._m("future") * lin(tv, self.fut_half_spread_bps, self.fut_adv_usd, self.index_sigma_daily)
        hs = self.index_opt_half_spread_vol if index_key else self.opt_half_spread_vol
        cost += self._m("option") * abs(leg_mix.get("option", 0.0)) * hs
        return float(1e4 * cost * (2.0 if round_trip else 1.0))

    def capacity_usd(self, out: PatternOutput, md: MarketData, max_adv_frac: float = 0.02,
                     quantile: float = 0.95) -> pd.Series:
        """Capital per key at which the `quantile` busiest trading day uses `max_adv_frac` of ADV in the
        tightest leg: capacity = max_adv_frac / quantile_t(turnover_t / ADV_t), minimum across legs.
        The option leg is split by underlying (see _option_split): single-name vega is measured against
        opt_vega_adv_usd and index vega against index_opt_vega_adv_usd, both rough defaults. A pattern
        whose key aggregates several instruments can give the binding per-instrument turnover in
        out.meta['capacity_turnover'] = {'option': frame, 'option_index': frame, ...} (for example the
        largest single-name vega traded per day of a basket); it replaces the aggregate for that leg.
        Keys that never trade return NaN. Uses the whole run, so it is a descriptive statistic, not a
        tradable signal."""
        index, keys = out.gross.index, out.gross.columns
        adv, _ = self._stock_liquidity(md, index, keys)
        tv_name, tv_index = self._option_split(out, index, keys, self._leg(out, "option", index, keys))
        legs = {"stock": (self._leg(out, "stock", index, keys), adv),
                "etf": (self._leg(out, "etf", index, keys), self.etf_adv_usd),
                "future": (self._leg(out, "future", index, keys), self.fut_adv_usd),
                "option": (tv_name, self.opt_vega_adv_usd),
                "option_index": (tv_index, self.index_opt_vega_adv_usd)}
        caps = []
        for leg, (tv, adv_) in legs.items():
            override = self._meta_frame(out, "capacity_turnover", index, keys, leg)
            tv = tv if override is None else override
            use = tv / adv_
            q = use.where(tv > 0).quantile(quantile)
            caps.append(max_adv_frac / q.where(q > 0))
        return pd.concat(caps, axis=1).min(axis=1).reindex(keys).rename("capacity_usd")

    # ------------------------------------------------------------------ adaptation
    def recalibrate(self, fills: pd.DataFrame, prior_n: float = 20.0,
                    ratio_bounds: tuple[float, float] = (0.1, 10.0)) -> "CostModel":
        """New model with per-leg multipliers updated from realized fills.

        fills columns: leg, key, notional, model_cost_bps, realized_cost_bps (model cost as produced by THIS
        model, multipliers included). Per leg: ratio = median(realized / model) over fills with positive
        model cost, clipped to `ratio_bounds`, shrunk toward 1 with weight n / (n + prior_n):
            mult_new = mult_old * (w * ratio + (1 - w)).
        Legs without usable fills keep their multiplier. The median makes it robust to outlier fills.
        """
        need = {"leg", "model_cost_bps", "realized_cost_bps"}
        missing = need - set(fills.columns)
        if missing:
            raise ValueError(f"fills is missing columns: {sorted(missing)}")
        new = dict(_ones(), **self.mult)
        f = fills[np.isfinite(fills["model_cost_bps"]) & np.isfinite(fills["realized_cost_bps"])
                  & (fills["model_cost_bps"] > 0)]
        if len(f):
            ratio = (f["realized_cost_bps"] / f["model_cost_bps"]).clip(*ratio_bounds)
            g = ratio.groupby(f["leg"])
            med, n = g.median(), g.size()
            for leg in med.index:
                if leg not in MULT_KEYS:
                    continue
                w = n[leg] / (n[leg] + prior_n)
                new[leg] = float(new[leg] * (w * med[leg] + (1.0 - w)))
        return replace(self, mult=new)
