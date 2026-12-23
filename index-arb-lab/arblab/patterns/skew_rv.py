"""Pattern 12: skew_rv. Stock skew vs index skew, traded as a risk-reversal spread."""
from __future__ import annotations

from ..types import MarketData, PatternOutput
from ..utils import held, rolling_z, traded
from .base import Pattern
from .dispersion import ROLL_FRACTION, _beta_vol, _clean, _hysteresis


class SkewRv(Pattern):
    """Mean reversion of the stock skew vs index skew spread (skew = IV 25d put minus IV 25d call).

    b_i = trailing OLS slope of daily stock skew changes on index skew changes, clipped to [0, 3].
    The spread is built causally as the cumulated hedged change,
      spread_i,t = sum_{s<=t} [(skew_i,s - skew_i,s-1) - b_{i,s-1} (iskew_s - iskew_{s-1})],
    i.e. skew25_i - b_i * index_skew25 up to a constant when b is stable. Building it from hedged
    changes keeps beta re-estimation from moving the spread, and makes it exactly the quantity the
    position earns. z = trailing z-score of the spread.
    Position +1 (z > entry, until z < exit) = SHORT the spread: sell stock 25d puts and buy stock
    25d calls, and the opposite risk reversal in the index scaled by b_i. Position -1 is the mirror.
    PnL proxy per day (fraction of capital), hedge ratio frozen at the decision close:
      gross_t = -pos_{t-1} * [(skew_i,t - skew_i,t-1) - b_{i,t-1} (iskew_t - iskew_{t-1})] * vega_scale
    vega_scale = vega per wing in the contract unit; 1.0 means a 1 vol point move of the spread is
    1% of capital. The proxy assumes both risk reversals are delta hedged and ignores gamma, theta,
    vanna and the drift of the strikes away from 25 delta. It is a mark-to-market proxy, not a
    replication.
    Turnover (option leg, vega) = 2 wings * vega_scale * (|d pos| + |d (pos b)|) plus 1/21 of the
    held vega per day for the constant-maturity roll.
    iv30 is used only as a data-quality mask (no trade where the stock has no ATM vol).
    Signal = z while on, else 0; positive = short the stock skew spread.
    Execution lag: z is built from the same skew quotes the risk reversals would fill at, so with a
    same-row fill iid quote noise is both the trigger and the fill and reverts into "PnL" on the next
    row (a null world showed a gross Sharpe above 20 that vanished with one row of delay). With
    exec_lag = 1 (default) the decision made on row t-1 quotes is executed at the close of row t;
    signal, position and turnover at row t describe that executed position. exec_lag = 0 is the
    same-print version, a diagnostic only.
    """

    name = "skew_rv"
    family = "vol"
    legs = ("option",)
    requires = ("skew25", "index_skew25", "iv30")
    thesis = ("Single-name put skew is anchored to index skew through common crash risk. Deviations of the "
              "beta-adjusted spread from its trailing mean revert as hedging flows fade.")
    failure_mode = ("The spread moved for a reason (name-specific crash risk, takeover, credit event). Wing "
                    "bid-ask is wide and the proxy ignores gamma and vanna PnL from spot moves.")

    @classmethod
    def default_params(cls) -> dict:
        return {"z_window": 60, "beta_window": 120, "entry": 1.5, "exit": 0.5, "vega_scale": 1.0, "exec_lag": 1}

    @classmethod
    def param_grid(cls) -> list[dict]:
        d = cls.default_params()
        return [d,
                {**d, "entry": 2.0, "exit": 0.75},
                {**d, "entry": 1.0, "exit": 0.25},
                {**d, "z_window": 120, "beta_window": 250},
                {**d, "z_window": 30}]

    def run(self, md: MarketData) -> PatternOutput:
        p = self.params
        sk, isk = md.skew25, md.index_skew25
        b = _beta_vol(sk, isk, p["beta_window"], lo=0.0, hi=3.0)
        d_spread = sk.diff() - b.shift(1).mul(isk.diff(), axis=0)
        spread = d_spread.fillna(0.0).cumsum().where(sk.notna())
        z = rolling_z(spread, p["z_window"]).shift(int(p["exec_lag"])).where(md.iv30.notna())
        pos = _hysteresis(z, p["entry"], p["exit"])

        hp, hb = held(pos).fillna(0.0), held(pos * b).fillna(0.0)
        gross = -(hp * sk.diff() - hb.mul(isk.diff(), axis=0)) * p["vega_scale"]
        wings = 2.0 * p["vega_scale"]
        turn_idx = wings * (traded(pos * b) + ROLL_FRACTION * hb.abs())
        turn = wings * (traded(pos) + ROLL_FRACTION * hp.abs()) + turn_idx
        signal = _clean(z.where(pos != 0, 0.0))
        return PatternOutput(pattern=self.name, gross=_clean(gross), turnover={"option": _clean(turn)},
                             signal=signal, params=dict(p),
                             meta={"spread": spread, "beta": b, "option_index_turnover": _clean(turn_idx),
                                   "exposure": {"option": _clean(wings * pos.abs()),
                                                "option_index": _clean(wings * (pos * b).abs())}})
