"""Pattern 10: parity_borrow. Option-implied forward vs carry forward: reversals and conversions."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..types import MarketData, PatternOutput
from ..utils import TRADING_DAYS, held, rolling_z, traded
from .base import Pattern
from .dispersion import ROLL_FRACTION, _clean, _state_machine

TENOR_YEARS = 30.0 / 365.0  # the gap is quoted for a 30 calendar day synthetic forward
# Black-Scholes vega of one ATM option per 1.00 of stock notional and 1.00 of vol: phi(0) * sqrt(T)
ATM_VEGA_PER_NOTIONAL = 0.3989422804014327 * (TENOR_YEARS ** 0.5)


class ParityBorrow(Pattern):
    """Trade the unexplained put-call parity gap.

    Inputs (annualized decimals): gap = implied_fwd_gap = option-implied 30d forward / carry forward - 1,
    negative when the synthetic forward is cheap (options price in a borrow cost). fee = borrow_fee
    (0 if not available). g = gap + fee is the mispricing left after the known borrow fee.

    Sign conventions:
      position +1 = REVERSAL    = long synthetic forward (long call, short put), short 1.0 stock.
      position -1 = CONVERSION  = short synthetic forward, long 1.0 stock.
    Entry: reversal when z(g) < -entry and g < -min_gap; conversion (if allow_conversion) when
    z(gap) > entry and gap > min_gap (the long stock earns no lending fee here, so the raw gap is
    the edge). Exit when the z-score is back inside `exit`. z is against a trailing window.

    Gross per day, per unit stock notional (approximation, constant 30d maturity rolled daily):
      gross_t = -pos_{t-1} * x_{t-1} / 252  +  pos_{t-1} * (x_t - x_{t-1}) * 30/365
    first term = carry accrual (a reversal on a negative gap earns -x per year), second = mark to
    market of the synthetic vs the stock (the reversal gains when the gap rises back toward 0).
    x = gap (raw) by default: the borrow fee is NOT netted in gross because the cost model charges it
    through `short_stock`; netting it here too would double count. With net_borrow_in_gross=True,
    x = g and short_stock is returned as zeros instead.
    short_stock = 1.0 on days a reversal is held.
    Turnover: the stock leg trades |d pos|. The synthetic forward is two ATM options (call and put);
    its net vega is zero but each option pays the option bid-ask, so the 'option' leg reports the GROSS
    vega traded: 2 * ATM_VEGA_PER_NOTIONAL * (|d pos| + |held pos| / 21), the second term being the
    monthly re-strike. ATM_VEGA_PER_NOTIONAL = phi(0) * sqrt(30/365), about 0.114 per unit notional.
    The cost model then applies the single-name option half spread and the vega capacity limit. Only
    the stock leg is financed (meta['exposure']).
    Signal = sign(pos) * |z| while on, else 0.
    """

    name = "parity_borrow"
    family = "carry"
    legs = ("stock", "option")
    requires = ("implied_fwd_gap",)
    thesis = ("Put-call parity ties the option-implied forward to the carry forward net of borrow. A gap beyond "
              "the borrow fee is a financing mispricing: lock it with a reversal or conversion and earn carry "
              "plus convergence.")
    failure_mode = ("The gap is real: borrow fee about to reprice, recall or buy-in risk, special dividend, early "
                    "exercise of American options, hard-to-borrow names with no locate. Stale option quotes.")

    @classmethod
    def default_params(cls) -> dict:
        return {"z_window": 60, "entry": 1.5, "exit": 0.5, "min_gap": 0.005, "allow_conversion": True,
                "net_borrow_in_gross": False}

    @classmethod
    def param_grid(cls) -> list[dict]:
        d = cls.default_params()
        return [d,
                {**d, "entry": 2.0, "exit": 0.75},
                {**d, "z_window": 120},
                {**d, "min_gap": 0.01},
                {**d, "allow_conversion": False}]

    def run(self, md: MarketData) -> PatternOutput:
        p = self.params
        gap = md.implied_fwd_gap
        fee = md.borrow_fee.reindex_like(gap).fillna(0.0) if md.borrow_fee is not None else gap * 0.0
        g = gap + fee
        z_rev, z_conv = rolling_z(g, p["z_window"]), rolling_z(gap, p["z_window"])
        zr, zc, gv, rawv = (x.to_numpy(dtype=float) for x in (z_rev, z_conv, g, gap))
        with np.errstate(invalid="ignore"):
            state = _state_machine((zr < -p["entry"]) & (gv < -p["min_gap"]),
                                   (zc > p["entry"]) & (rawv > p["min_gap"]) & bool(p["allow_conversion"]),
                                   ~(zr < -p["exit"]), ~(zc > p["exit"]))
        pos = pd.DataFrame(state, index=gap.index, columns=gap.columns)

        x = g if p["net_borrow_in_gross"] else gap
        hp = held(pos).fillna(0.0)
        gross = -hp * x.shift(1) / TRADING_DAYS + hp * x.diff() * TENOR_YEARS
        short = hp.clip(lower=0.0) * (0.0 if p["net_borrow_in_gross"] else 1.0)
        opt_turn = 2.0 * ATM_VEGA_PER_NOTIONAL * (traded(pos) + ROLL_FRACTION * hp.abs())
        z_used = z_rev.where(pos > 0, z_conv)
        signal = np.sign(pos) * z_used.abs().where(pos != 0, 0.0)
        return PatternOutput(pattern=self.name, gross=_clean(gross),
                             turnover={"stock": _clean(traded(pos)), "option": _clean(opt_turn)},
                             signal=_clean(signal), short_stock=_clean(short), params=dict(p),
                             meta={"unexplained_gap": g,
                                   "exposure": {"stock": _clean(pos.abs()),
                                                "option": _clean(2.0 * ATM_VEGA_PER_NOTIONAL * pos.abs())}})
