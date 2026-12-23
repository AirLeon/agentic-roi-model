"""Pattern 2: ETF premium or discount to NAV, hedged with the index future as basket proxy."""
from __future__ import annotations

from ..types import MarketData, PatternOutput
from ..utils import held, rolling_z, traded
from .base import Pattern
from .cash_futures_basis import etf_returns, fut_returns, hysteresis_state, index_frame


class EtfNavPremium(Pattern):
    """ETF rich or cheap versus its NAV, traded against the future.

    Premium p_t = etf_price_t / etf_nav_t - 1 (decimal). z_t = trailing z-score of p over `window`
    rows ending at t. Band: z > entry -> short ETF, long future; z < -entry -> long ETF, short future;
    flat once |z| < exit.

    Sizing: 1.0 notional in each leg per unit capital when on.
    gross_t = pos_{t-1} * (ret_etf_t - ret_fut_t), pos = +1 meaning long ETF and short future.
    APPROXIMATION: the future stands in for the creation basket, so futures basis noise is unhedged
    risk (zero mean if the basis is fair). Same funding convention (fund_cash_leg=True by default) and
    same execution lag as cash_futures_basis: the premium is built from the ETF print the trade would
    fill at, so the decision made on row t-1 is executed at the close of row t (exec_lag = 1); signal,
    position and turnover at row t describe that executed position. Same-day NAV is assumed observable
    at the close. Short ETF positions are reported in short_stock (borrow).
    """

    name = "etf_nav_premium"
    family = "carry"
    legs = ("etf", "future")
    requires = ()
    thesis = ("Authorized participants arbitrage ETF price back to NAV, so a premium or discount "
              "outside its recent range mean-reverts within days.")
    failure_mode = ("Stale NAV (closed or illiquid underlyings) makes the premium an artifact; creation "
                    "and redemption halts let the gap persist; futures basis moves against the hedge.")

    @classmethod
    def default_params(cls) -> dict:
        return {"window": 60, "entry": 1.5, "exit": 0.5, "fund_cash_leg": True, "exec_lag": 1}

    @classmethod
    def param_grid(cls) -> list[dict]:
        base = cls.default_params()
        return [
            base,
            {**base, "window": 20},
            {**base, "window": 120},
            {**base, "entry": 2.0, "exit": 0.5},
            {**base, "entry": 1.0, "exit": 0.0},
        ]

    def run(self, md: MarketData) -> PatternOutput:
        p = self.params
        premium = md.etf_price / md.etf_nav - 1.0
        z = rolling_z(premium, int(p["window"])).shift(int(p["exec_lag"]))
        state = hysteresis_state(z, float(p["entry"]), float(p["exit"]))
        pos = -state  # +1 = long ETF, short future
        spread_ret = etf_returns(md, bool(p["fund_cash_leg"])) - fut_returns(md)
        gross = held(pos) * spread_ret
        trd = index_frame(traded(pos))
        signal = pos * z.abs().fillna(0.0)
        return PatternOutput(
            pattern=self.name,
            gross=index_frame(gross),
            turnover={"etf": trd, "future": trd.copy()},
            signal=index_frame(signal),
            short_stock=index_frame(held((-pos).clip(lower=0.0))),   # pos -1 is short the ETF
            params=dict(p),
            meta={"notional_per_leg": 1.0, "position": index_frame(pos), "z": index_frame(z),
                  "premium": index_frame(premium),
                  "exposure": {"etf": index_frame(pos.abs()), "future": index_frame(pos.abs())}},
        )
