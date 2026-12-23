"""Self-contained markdown report of one research run (no external assets, no plotting dependency)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .pipeline import GATE_Z, AdaptResult, ResearchResult
from .scan import DSR_GATE, TIERS, candidates_frame, scan_table, tier_counts
from .types import Candidate

__all__ = ["md_table", "render_report", "write_report", "null_calibration"]

DISCLAIMER = ("Research and paper trading only. Not investment advice. Results on simulated data say nothing "
              "about live profitability; results on historical data are not a forecast.")


def _fmt(v, digits: int) -> str:
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        if not np.isfinite(v):
            return "n/a"
        if abs(v) >= 1e5:
            return f"{v:.3g}"
        return f"{v:.{digits}f}"
    return str(v).replace("|", "/").replace("\n", " ")


def md_table(df: pd.DataFrame, digits: int = 2, index: bool = True) -> str:
    """GitHub-flavored markdown table of a DataFrame (floats rounded to `digits`, NaN shown as n/a)."""
    if index:
        df = df.reset_index().rename(columns={"index": df.index.name or ""})
    head = "| " + " | ".join(str(c) for c in df.columns) + " |"
    sep = "| " + " | ".join("---" for _ in df.columns) + " |"
    body = ["| " + " | ".join(_fmt(v, digits) for v in row) + " |" for row in df.itertuples(index=False, name=None)]
    return "\n".join([head, sep] + body)


def null_calibration(rows: list[dict]) -> pd.DataFrame:
    """Table of null-world runs. Each dict needs seed, evaluated, fdr_pass, promoted. Every promotion in
    a zero-edge world is false, so the false-discovery rate of a run is 1 if it promoted anything and 0
    otherwise (`any_promoted`); the quantity to compare with the FDR level q is the SHARE OF RUNS with at
    least one promotion, not promoted / evaluated (`share`, kept for reference: a per-comparison rate)."""
    df = pd.DataFrame(rows)
    if len(df):
        df["share"] = df["promoted"] / df["evaluated"].where(df["evaluated"] > 0)
        df["any_promoted"] = df["promoted"] > 0
    return df


def render_report(result: ResearchResult, candidates: list[Candidate], adapt: Optional[AdaptResult] = None,
                  null: Optional[pd.DataFrame] = None, title: str = "Index-Arb Lab report",
                  notes: Optional[list[str]] = None) -> str:
    """Markdown text: run header, pattern scorecard, ranked candidates with rationale, false-discovery
    accounting, the adapt replay and the standing caveats. All numbers are net of modeled costs unless a
    column says gross; Sharpe is annualized; bps are per day of allocated capital."""
    m = result.meta
    table = scan_table(result)
    out: list[str] = [f"# {title}", "", f"> {DISCLAIMER}", ""]
    out += ["## Run", "",
            f"- Data source: {m.get('source')}; panel {m.get('n_days')} sessions x {m.get('n_tickers')} tickers; "
            f"last close {m.get('asof')}.",
            f"- Walk-forward: train {m.get('train_days')} sessions, test {m.get('test_days')}, step {m.get('step')}; "
            f"capital per key {m.get('capital_usd'):,.0f} USD (used by the impact model only).",
            f"- Trials counted in the ledger: {result.n_trials} (every parameter set ever evaluated, per "
            f"walk-forward setting, cost model and data set); candidate trials (config x key pairs, used to "
            f"deflate per-key Sharpe): {result.n_candidate_trials}.",
            f"- Universe gate: posterior z >= {GATE_Z} on the train window (see arblab/pipeline.py).",
            f"- Timing: row t is known at the close of t; a position decided at close t earns t -> t+1."]
    if m.get("edges") is not None:
        out.append(f"- Simulator edges planted: {', '.join(m['edges']) if m['edges'] else 'none (null world)'}.")
    if result.skipped:
        out.append("- Skipped patterns: " + "; ".join(f"{k} ({v})" for k, v in result.skipped.items()) + ".")
    bad = [k for k, v in result.truncation.items() if not v]
    out.append("- Truncation invariance: " + ("all evaluated patterns pass." if not bad else
                                              "FAILED for " + ", ".join(bad) + " (their candidates are refused)."))
    flagged = m.get("data_lookahead") or []
    if flagged:
        out.append("- Data lookahead: " + ", ".join(flagged) + " read index weights that are a static snapshot on "
                   "this data; their candidates are refused.")
    for line in notes or []:
        out += ["- " + ln for ln in str(line).splitlines() if ln.strip()]
    out += ["", "## Pattern scorecard (out of sample, net of costs)", "",
            "oos_sharpe, psr, dsr and net_bps_day describe the gated book; oos_sharpe_raw trades every key. "
            "pbo is the Probability of Backtest Overfitting across the parameter grid.", ""]
    cols = [c for c in ("family", "data_lookahead", "n_configs", "n_keys", "n_keys_traded", "oos_gross_sharpe",
                        "oos_sharpe_raw", "oos_sharpe", "psr", "dsr", "net_bps_day", "max_drawdown", "pbo",
                        "alpha_half_life_days", "capacity_usd") if c in result.patterns.columns]
    if len(result.patterns):
        out.append(md_table(result.patterns[cols].rename_axis("pattern")))
    counts = tier_counts(table)
    out += ["", f"## Top {len(candidates)} candidates", "",
            "Tiers: PROMOTED = passes the FDR step and the Deflated Sharpe gate with a positive expected net "
            "edge; WATCH = positive expected net edge, gates not passed (unproven); BELOW_COST = expected net "
            "edge not positive, listed only to fill the table, not tradable. Order: tier first, then score.", "",
            "All evaluated pairs by tier: " + ", ".join(f"{counts[t]} {t}" for t in TIERS)
            + f", {counts['REFUSED']} refused (lookahead)."]
    if candidates:
        listed = pd.Series([c.extra.get("tier", "") for c in candidates]).value_counts()
        out += ["Listed: " + ", ".join(f"{int(listed.get(t, 0))} {t}" for t in TIERS) + ".", ""]
        short = candidates[0].extra.get("shortfall", 0)
        if short:
            out += [f"Only {len(candidates)} pairs could be listed; the list is {short} short of the requested "
                    "size.", ""]
        if not int(listed.get("PROMOTED", 0)):
            out += ["Nothing is promoted: no pair passes both gates.", ""]
        f = candidates_frame(candidates)
        out.append(md_table(f.drop(columns=["rationale"]), index=False))
        out += ["", "Why each ranks:", ""] + [f"{c.rank}. {c.rationale}" for c in candidates]
    else:
        out.append("No pair could be listed.")
    n_eval, n_fdr, n_prom = len(table), int(table["fdr_pass"].sum()), int(table["promoted"].sum())
    out += ["", "## Multiple testing", "",
            f"- Evaluated (pattern, key) pairs: {n_eval}. Benjamini-Hochberg passes (one pass over all pairs, "
            f"one-sided Student t p-values, pairs with fewer than 30 active days have none): {n_fdr}. "
            f"Promoted (FDR pass and DSR >= {DSR_GATE}): {n_prom}.",
            f"- Per-key Deflated Sharpe is deflated by {result.n_candidate_trials} candidate trials, pattern books "
            f"by {result.n_trials} trials."]
    if null is not None and len(null):
        out += ["- Null-world calibration (same pipeline, simulator with zero planted edge; every promotion "
                "there is a false discovery, so the rate to compare with q is the share of runs with "
                f"any promotion: {float(null['any_promoted'].mean()):.2f} over {len(null)} runs):", "",
                md_table(null, digits=4, index=False)]
    if adapt is not None:
        out += ["", "## Self-adaptation replay", "",
                f"Controller state: `{adapt.state_path}`; decision log: `{adapt.log_path}`; steps replayed: "
                f"{adapt.n_steps}.", "", md_table(adapt.lifecycle.rename_axis("strategy"), digits=3), ""]
        if len(adapt.transitions):
            out += ["Transitions:", "", md_table(adapt.transitions, index=False), ""]
        if len(adapt.adaptive):
            out += ["Adaptive book vs equal weight (net, full history of the controller state). The adaptive "
                    "book holds cash until a strategy earns promotion, so its return is lower by construction "
                    "when few strategies are live. It is charged a reallocation cost on every weight change; "
                    "equal weight never reallocates.", "",
                    md_table(adapt.performance().rename_axis("book"), digits=4)]
    out += ["", "## What this report does not know", "",
            "- Costs are a model (spread, square-root impact, borrow, financing, option vega spread), not fills.",
            "- Option PnL is a constant-maturity variance proxy, not a replication with real strikes.",
            "- PSR and DSR assume iid returns; serial correlation makes them optimistic.",
            "- Capacity is a turnover over ADV heuristic and the option vega ADV defaults are rough guesses.",
            "- Carry and quote-driven patterns (basis, ETF premium, skew) fill one session after the signal; a "
            "faster desk would see a different, possibly better, edge. Same-print fills are not simulated.",
            *[f"- {c[0].upper() + c[1:]}. Affected patterns are flagged data_lookahead and never ranked."
              for c in (m.get("caveats") or [])],
            "- " + DISCLAIMER, ""]
    return "\n".join(out)


def write_report(path: str | os.PathLike, text: str) -> Path:
    """Write the report text to `path` (parents created) and return the path."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return p
