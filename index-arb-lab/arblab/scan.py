"""Candidate scan: rank every (key, pattern) pair from a ResearchResult.

Score = shrunk expected net bps per active day
        * confidence (PSR based)
        * log-capacity factor
        * current-signal factor.
All inputs are out-of-sample statistics of the walk-forward (see pipeline.run_research); the latest signal
is the one known at the last close of the panel, so a candidate describes a position for the next session.

Every listed candidate carries an explicit evidence tier (extra['tier']):
  PROMOTED   : passes Benjamini-Hochberg, Deflated Sharpe >= DSR_GATE and positive shrunk net expectancy.
  WATCH      : positive net expectancy that its own evidence does not contradict, gates not passed.
  BELOW_COST : net expectancy not positive. Listed only when the caller asks for the table to be filled
               (scan(fill=True)), ordered best first, and labeled as not tradable.
Pairs from patterns that failed the truncation check, or that read data which is not point-in-time on the
panel (data_lookahead), are REFUSED: never listed in any tier. Nothing is promoted unless it passes the
gates; filling the table does not change any tier.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from . import metrics
from .pipeline import MIN_CANDIDATE_OBS, MIN_TEST_OBS, ResearchResult
from .types import INDEX_KEY, Candidate, MarketData

DSR_GATE = 0.90           # deflated Sharpe a candidate needs (with fdr_pass) to count as promoted
CONF_PRIOR_OBS = 60.0     # active days at which a key's own PSR gets half the weight in the confidence
FLAT_FACTOR = 0.3         # signal factor of a candidate whose latest signal is flat ('watch')
Z_FULL = 2.0              # |signal| at which the signal factor reaches 1.0
TIERS = ("PROMOTED", "WATCH", "BELOW_COST")
REFUSED = "REFUSED"

__all__ = ["scan", "scan_table", "candidates_frame", "tier_counts", "DSR_GATE", "TIERS"]


def capacity_factor(capacity_usd) -> np.ndarray:
    """Log-capacity factor in [0.1, 1.0]: (log10(capacity) - 4) / 4, so 1e8 USD or more scores 1.0,
    1e6 scores 0.5, and 1e4 or unknown capacity scores the floor 0.1."""
    c = np.asarray(capacity_usd, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        f = (np.log10(np.where(c > 0, c, np.nan)) - 4.0) / 4.0
    return np.clip(np.where(np.isfinite(f), f, 0.1), 0.1, 1.0)


def signal_factor(signal_z) -> np.ndarray:
    """0.5 + 0.5 * min(|z| / Z_FULL, 1) when a signal is on, FLAT_FACTOR when it is flat."""
    z = np.abs(np.nan_to_num(np.asarray(signal_z, dtype=float)))
    return np.where(z > 0, 0.5 + 0.5 * np.minimum(z / Z_FULL, 1.0), FLAT_FACTOR)


def scan_table(result: ResearchResult, md: Optional[MarketData] = None, fdr_q: float = 0.10,
               min_obs: int = MIN_CANDIDATE_OBS, min_test_obs: int = MIN_TEST_OBS) -> pd.DataFrame:
    """Every evaluated (pattern, key) pair with its score and tier, sorted tier first, then best first.

    Evaluated = at least `min_obs` active OOS days. Added columns:
      shrunk_bps   : mean net bps per active day, empirical-Bayes shrunk toward the pattern mean
                     (metrics.shrink_means on the pattern's evaluated keys, precision-weighted tau^2).
      pattern_bps  : the pattern's unshrunk cross-key mean, for reference.
      own_ok       : the key's own evidence does not contradict a positive edge: its raw mean net is
                     positive and its PSR is at least 0.5. Shrinkage toward a positive pattern mean can
                     never turn a key with a negative own mean into a candidate.
      exp_bps      : expected net bps per active day used for ranking and reporting: shrunk_bps when
                     own_ok, else the smaller of shrunk_bps and the raw mean.
      p_value      : one-sided Student t p-value of H0: mean net <= 0 on the active days
                     (metrics.t_pvalue). NaN below `min_test_obs` active days, so such a pair can never
                     pass the FDR step. The normal-approximation 1 - PSR is not used: it is
                     anti-conservative in the far tail at small n.
      fdr_pass     : Benjamini-Hochberg at `fdr_q` across ALL pairs of all patterns (and all panels of a
                     combined result) that have a p-value.
      confidence   : w * PSR + (1 - w) * pattern PSR, w = n_obs / (n_obs + CONF_PRIOR_OBS), where pattern
                     PSR is that of the pattern's gated book. Sparse keys lean on the pattern evidence.
      clean        : the pattern passed the truncation check and reads no non-point-in-time data.
      score        : max(shrunk_bps, 0) * confidence * capacity_factor * signal_factor when clean and
                     own_ok, else 0.
      promoted     : fdr_pass and dsr >= DSR_GATE and clean and exp_bps > 0.
      tier         : 'PROMOTED', 'WATCH' (clean, exp_bps > 0, own_ok, not promoted), 'BELOW_COST' (clean,
                     the rest) or 'REFUSED' (not clean).
      status       : 'actionable' (signal on) or 'watch' (flat); says whether a position is on today, it
                     is not an evidence tier.
    `md` is optional and only used to attach the sector of single-name keys.
    """
    c = result.candidates
    c = c[c["n_obs"] >= min_obs].copy().reset_index(drop=True)
    if "data_lookahead" not in c:
        c["data_lookahead"] = False
    if c.empty:
        for col in ("shrunk_bps", "pattern_bps", "own_ok", "exp_bps", "p_value", "fdr_pass", "confidence",
                    "cap_factor", "sig_factor", "clean", "score", "promoted", "tier", "status", "sector"):
            c[col] = pd.Series(dtype=object if col in ("status", "sector", "tier") else float)
        return c
    c["shrunk_bps"] = np.nan
    c["pattern_bps"] = np.nan
    for _, g in c.groupby("pattern"):
        se = g["se_bps"].where(g["se_bps"] > 0)
        sh = metrics.shrink_means(g["mean_net_bps"].where(se.notna()), se)
        c.loc[g.index, "shrunk_bps"] = sh.fillna(sh.mean() if sh.notna().any() else g["mean_net_bps"].mean())
        c.loc[g.index, "pattern_bps"] = float(g["mean_net_bps"].mean())
    c["own_ok"] = (c["mean_net_bps"] > 0) & (c["psr"].fillna(0.0) >= 0.5)
    c["exp_bps"] = c["shrunk_bps"].where(c["own_ok"], np.minimum(c["shrunk_bps"], c["mean_net_bps"]))
    p = metrics.t_pvalue(c["mean_net_bps"], c["se_bps"], c["n_obs"])
    c["p_value"] = np.where(c["n_obs"] >= min_test_obs, p, np.nan)
    c["fdr_pass"] = metrics.benjamini_hochberg(c["p_value"], q=fdr_q).astype(bool)
    ppsr = result.patterns["psr"].reindex(c["pattern"]).to_numpy(dtype=float)
    ppsr = np.where(np.isfinite(ppsr), ppsr, 0.5)
    w = c["n_obs"] / (c["n_obs"] + CONF_PRIOR_OBS)
    c["confidence"] = (w * c["psr"].fillna(0.5) + (1.0 - w) * ppsr).clip(0.0, 1.0)
    c["cap_factor"] = capacity_factor(c["capacity_usd"])
    c["sig_factor"] = signal_factor(c["signal_z"])
    c["clean"] = c["truncation_ok"].astype(bool) & ~c["data_lookahead"].astype(bool)
    c["score"] = (c["shrunk_bps"].clip(lower=0.0) * c["confidence"] * c["cap_factor"] * c["sig_factor"]
                  ).where(c["clean"] & c["own_ok"], 0.0)
    c["promoted"] = c["fdr_pass"] & (c["dsr"] >= DSR_GATE) & c["clean"] & (c["exp_bps"] > 0)
    c["tier"] = np.select([~c["clean"], c["promoted"], c["score"] > 0], [REFUSED, "PROMOTED", "WATCH"],
                          default="BELOW_COST")
    c["status"] = np.where(c["direction"] != 0, "actionable", "watch")
    sector = md.sector if md is not None and md.sector is not None else pd.Series(dtype=object)
    c["sector"] = [sector.get(k, "") if k != INDEX_KEY else "index" for k in c["key"]]
    c["_tier_rank"] = c["tier"].map({t: i for i, t in enumerate(TIERS + (REFUSED,))})
    c = c.sort_values(["_tier_rank", "score", "exp_bps"], ascending=[True, False, False], kind="stable")
    return c.drop(columns=["_tier_rank"]).reset_index(drop=True)


def tier_counts(table: pd.DataFrame) -> dict[str, int]:
    """Pairs per tier in a scan table (all evaluated pairs, not only the listed ones), plus REFUSED."""
    vc = table["tier"].value_counts() if len(table) else {}
    return {t: int(vc.get(t, 0)) for t in TIERS + (REFUSED,)}


def _usd(x: float) -> str:
    if not np.isfinite(x):
        return "unknown"
    for div, unit in ((1e9, "bn"), (1e6, "m"), (1e3, "k")):
        if x >= div:
            return f"{x / div:.1f}{unit} USD"
    return f"{x:.0f} USD"


def _rationale(r: pd.Series) -> str:
    side = {1: "long", -1: "short", 0: "flat"}[int(r["direction"])]
    if r["tier"] == "PROMOTED":
        gate = "PROMOTED: passes FDR and the DSR gate"
    elif r["tier"] == "WATCH":
        gate = ("WATCH: passes FDR but not the DSR gate" if r["fdr_pass"] else
                "WATCH: does not pass FDR, treat as unproven")
    else:
        gate = "BELOW_COST: net expectancy is not positive after costs, listed to fill the table, not tradable"
    return (f"{r['pattern']} on {r['key']}: expected net edge {r['exp_bps']:.1f} bps/day over {int(r['n_obs'])} "
            f"active OOS days (raw {r['mean_net_bps']:.1f}, shrunk {r['shrunk_bps']:.1f}, pattern mean "
            f"{r['pattern_bps']:.1f}), PSR {r['psr']:.2f}, DSR {r['dsr']:.2f}, capacity {_usd(r['capacity_usd'])}, "
            f"signal {r['signal_z']:+.2f} ({side}); {gate}.")


def scan(result: ResearchResult, md: Optional[MarketData] = None, top_n: int = 20, max_per_pattern: int = 5,
         max_per_key: int = 2, fdr_q: float = 0.10, fill: bool = False) -> list[Candidate]:
    """The next `top_n` best (key, pattern) candidates: tier first (PROMOTED, WATCH, BELOW_COST), then
    score within the tier.

    PROMOTED and WATCH pairs have a positive expected net edge, come from patterns that pass the
    truncation check and read only point-in-time data, and are subject to the diversification caps: at
    most `max_per_pattern` per pattern and `max_per_key` per single-name key (INDEX_KEY is exempt from
    the per-key cap because index-level patterns are distinct structures on the same key; they are still
    bound by the per-pattern cap).

    fill=False (default): the list is never padded with non-positive expectancy. If fewer than `top_n`
    qualify, fewer are returned and every candidate carries extra['shortfall'] = top_n - len(list).
    fill=True: the list is filled to `top_n` whenever enough clean pairs exist. First the caps are
    relaxed for further PROMOTED and WATCH pairs (per pattern, then per key), because a pair with a
    positive expectancy that was cut only by a diversification cap outranks any pair without one. Then
    the remaining slots take the best BELOW_COST pairs (least negative expected net edge first, caps
    applied and then relaxed in the same order), each labeled tier 'BELOW_COST' and described as not
    tradable. Entries admitted past a cap carry extra['cap_relaxed'] = True. Filling never changes a
    tier and never promotes anything.

    Candidate.exp_net_bps_day is the expected net edge per ACTIVE day (exp_bps of scan_table: negative
    for BELOW_COST), n_obs is the number of active OOS days, psr / dsr are per key (dsr uses the
    cumulative candidate-trial count). extra holds: tier, tier_counts (over all evaluated pairs),
    fdr_pass, promoted, status ('actionable' | 'watch'), p_value, confidence, cap_factor, sig_factor,
    raw_bps, shrunk_bps, pattern_bps, net_bps_cal, gate_frac, sector, panel, n_evaluated, n_positive
    (PROMOTED plus WATCH in the list), shortfall, cap_relaxed.
    """
    table = scan_table(result, md, fdr_q=fdr_q)
    counts = tier_counts(table)
    per_pat: dict[str, int] = {}
    per_key: dict[str, int] = {}
    picked: list[tuple[int, bool]] = []
    taken: set[int] = set()

    def take(rows: pd.DataFrame, cap_pattern: bool, cap_key: bool, relaxed: bool) -> None:
        for i, r in rows.iterrows():
            if len(picked) >= top_n:
                return
            if i in taken:
                continue
            if cap_pattern and per_pat.get(r["pattern"], 0) >= max_per_pattern:
                continue
            if cap_key and r["key"] != INDEX_KEY and per_key.get(r["key"], 0) >= max_per_key:
                continue
            per_pat[r["pattern"]] = per_pat.get(r["pattern"], 0) + 1
            per_key[r["key"]] = per_key.get(r["key"], 0) + 1
            taken.add(i)
            picked.append((i, relaxed))

    positive = table[table["tier"].isin(("PROMOTED", "WATCH"))]
    take(positive, True, True, False)
    if fill and len(picked) < top_n:
        # a positive-expectancy pair cut only by a diversification cap still outranks any BELOW_COST pair
        take(positive, False, True, True)
        take(positive, False, False, True)
    n_positive = len(picked)
    if fill and len(picked) < top_n:
        rest = table[table["tier"] == "BELOW_COST"]
        take(rest, True, True, False)
        take(rest, False, True, True)
        take(rest, False, False, True)
    picked.sort(key=lambda x: x[0])        # table order: tier first, then score, then expected edge
    shortfall = max(top_n - len(picked), 0)
    out: list[Candidate] = []
    for rank, (i, relaxed) in enumerate(picked, start=1):
        r = table.loc[i]
        out.append(Candidate(
            rank=rank, key=str(r["key"]), pattern=str(r["pattern"]), score=float(r["score"]),
            direction=int(r["direction"]), signal_z=float(r["signal_z"]), exp_net_bps_day=float(r["exp_bps"]),
            net_sharpe=float(r["net_sharpe"]), psr=float(r["psr"]), dsr=float(r["dsr"]),
            capacity_usd=float(r["capacity_usd"]), n_obs=int(r["n_obs"]), rationale=_rationale(r),
            extra={"tier": str(r["tier"]), "tier_counts": dict(counts),
                   "fdr_pass": bool(r["fdr_pass"]), "promoted": bool(r["promoted"]), "status": str(r["status"]),
                   "p_value": float(r["p_value"]), "confidence": float(r["confidence"]),
                   "cap_factor": float(r["cap_factor"]), "sig_factor": float(r["sig_factor"]),
                   "raw_bps": float(r["mean_net_bps"]), "shrunk_bps": float(r["shrunk_bps"]),
                   "pattern_bps": float(r["pattern_bps"]),
                   "net_bps_cal": float(r["net_bps_cal"]), "gate_frac": float(r["gate_frac"]),
                   "sector": str(r["sector"]), "panel": str(r.get("panel", "") or ""),
                   "n_evaluated": int(len(table)), "n_positive": int(n_positive),
                   "shortfall": int(shortfall), "cap_relaxed": bool(relaxed)}))
    return out


def candidates_frame(cands: list[Candidate]) -> pd.DataFrame:
    """Flat table of a candidate list (one row each) for printing and export."""
    cols = ["rank", "tier", "key", "pattern", "status", "direction", "signal_z", "exp_net_bps_day", "net_sharpe",
            "psr", "dsr", "fdr_pass", "promoted", "capacity_usd", "n_obs", "score", "rationale"]
    rows = [{"rank": c.rank, "tier": c.extra.get("tier", ""), "key": c.key, "pattern": c.pattern,
             "status": c.extra.get("status", ""),
             "direction": c.direction, "signal_z": c.signal_z, "exp_net_bps_day": c.exp_net_bps_day,
             "net_sharpe": c.net_sharpe, "psr": c.psr, "dsr": c.dsr, "fdr_pass": c.extra.get("fdr_pass", False),
             "promoted": c.extra.get("promoted", False), "capacity_usd": c.capacity_usd, "n_obs": c.n_obs,
             "score": c.score, "rationale": c.rationale} for c in cands]
    return pd.DataFrame(rows, columns=cols)
