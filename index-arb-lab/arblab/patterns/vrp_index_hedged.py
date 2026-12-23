"""Pattern 9: vrp_index_hedged. Single-name variance risk premium net of its index-vol beta."""
from __future__ import annotations

from ..types import MarketData, PatternOutput
from ..utils import ewm_vol, simple_returns, var_swap_pnl
from .base import Pattern
from .dispersion import _beta_vol, _clean, _days_since, _earnings_in_tenor, _hedged_var_legs, _hysteresis


class VrpIndexHedged(Pattern):
    """Sell the richest index-hedged single-name variance premium (optionally buy the cheapest).

    forecast variance f_i = blend * EWvol(hl_fast)^2 + (1 - blend) * EWvol(hl_slow)^2 (annualized).
    VRP in vol units: vrp_i = (iv_i^2 - f_i) / (2 iv_i), the same normalization as utils.var_swap_pnl,
    so it is the expected PnL of 1.0 vega of short variance over one full tenor if f is right.
    hedged_i = vrp_i - beta_vol_i * vrp_index; z = cross-sectional z-score of hedged_i on each day.
    Position +1 (z > entry, held until z < exit): short 1.0 vega of stock variance, long beta_vol
    vega of index variance. Position -1 is the mirror image, only if `allow_long`.
    Vega 1.0 = 1 vol point is 1% of capital. Variance PnL = utils.var_swap_pnl times vega (approximation).
    Earnings filter (causal, no future rows, only if earnings data exists): flat for `post_earn_days`
    rows after an observed earnings row (the event row included), and flat while the next report,
    forecast by quarterly seasonality as 63 rows after the last observed one, is expected inside the
    21 row option tenor plus/minus `earn_buffer`. Inside that window iv30 holds an event premium that
    is not a harvestable VRP, and the constant-maturity proxy would misbook it as carry. Earnings rows
    are also left out of the realized variance forecast. Names with no observed earnings row yet are
    not filtered.
    Turnover (option leg) = abs vega changes on both legs plus 1/21 of held vega per day (roll).
    Signal = z while on, else 0; positive = short the stock's hedged variance.
    """

    name = "vrp_index_hedged"
    family = "vol"
    legs = ("option",)
    requires = ("iv30", "index_iv30")
    thesis = ("Single-name implied variance embeds a premium over forecast realized variance. Part is the index "
              "premium times the name's vol beta; the residual is name-specific and is harvested cross-sectionally "
              "with the index variance leg as the hedge.")
    failure_mode = ("Idiosyncratic jumps (guidance, M&A, unscheduled news) hit the short single-name variance. "
                    "The seasonality earnings forecast misses date changes. Vol beta is unstable in stress.")

    @classmethod
    def default_params(cls) -> dict:
        return {"hl_fast": 10, "hl_slow": 60, "blend": 0.5, "beta_window": 120, "entry": 1.0, "exit": 0.25,
                "allow_long": False, "earn_buffer": 5, "post_earn_days": 2}

    @classmethod
    def param_grid(cls) -> list[dict]:
        d = cls.default_params()
        return [d,
                {**d, "entry": 1.5, "exit": 0.5},
                {**d, "allow_long": True},
                {**d, "hl_fast": 5, "hl_slow": 30},
                {**d, "blend": 0.25, "earn_buffer": 10}]

    def run(self, md: MarketData) -> PatternOutput:
        p = self.params
        iv, iiv = md.iv30, md.index_iv30
        ret, iret = simple_returns(md.close), simple_returns(md.index_level)

        if md.earnings is not None:
            ret_f = ret.where(~md.earnings.astype(bool))          # forecast ordinary-day variance only
        else:
            ret_f = ret

        def vrp(r, vol):
            f = p["blend"] * ewm_vol(r, p["hl_fast"]).pow(2) + (1.0 - p["blend"]) * ewm_vol(r, p["hl_slow"]).pow(2)
            return (vol.pow(2) - f) / (2.0 * vol)

        beta = _beta_vol(iv, iiv, p["beta_window"])
        hedged = vrp(ret_f, iv) - beta.mul(vrp(iret, iiv), axis=0)
        block = None
        if md.earnings is not None:
            dsl = _days_since(md.earnings)
            block = (dsl < p["post_earn_days"]) | _earnings_in_tenor(md.earnings, p["earn_buffer"])
            hedged = hedged.where(~block)                         # keep event names out of the cross-section
        cs_sd = hedged.std(axis=1)
        z = hedged.sub(hedged.mean(axis=1), axis=0).div(cs_sd.where(cs_sd > 1e-12), axis=0)
        pos = _hysteresis(z, p["entry"], p["exit"], allow_neg=bool(p["allow_long"]), block=block)

        gross, turn, legs = _hedged_var_legs(-pos, beta, var_swap_pnl(ret, iv), var_swap_pnl(iret, iiv))
        signal = _clean(z.where(pos != 0, 0.0))
        return PatternOutput(pattern=self.name, gross=gross, turnover={"option": turn}, signal=signal,
                             params=dict(p), meta={"hedged_vrp": hedged, **legs})
