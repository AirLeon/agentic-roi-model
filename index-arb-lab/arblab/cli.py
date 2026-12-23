"""Command line: python -m arblab {simulate, scan, backtest, adapt, collect, report}.

Every research command builds one or more MarketData panels (--source synthetic | live | file), runs
pipeline.run_research on each and prints net-of-cost, out-of-sample numbers. Research and paper trading only.

Live source: `--source live` loads the two panels built by arblab.data.live ('equity': about 100 large
SPX names against a synthetic fair-value future; 'vol': the names that have a listed Cboe volatility
index). Each panel runs only the patterns it can measure, both share one trial ledger, the candidate
tables are merged and ONE Benjamini-Hochberg pass covers the merged table. Patterns the free daily data
cannot measure (meta['unmeasurable']) or lacks the inputs for (meta['unavailable']) are skipped and the
reason is printed. `--tickers`, `--index NDX` and `--snapshots` use the older single-panel adapter path.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from .costs import CostModel
from .backtest import TrialLedger
from .pipeline import ResearchResult, combine_results, run_adapt, run_research
from .report import DISCLAIMER, md_table, null_calibration, render_report, write_report
from .scan import TIERS, candidates_frame, scan, scan_table, tier_counts
from .types import MarketData

LIVE_DEFAULT_N = 100


def _add_data_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--source", choices=("synthetic", "live", "file"), default="synthetic")
    p.add_argument("--seed", type=int, default=0, help="simulator seed")
    p.add_argument("--days", type=int, default=1500, help="simulated sessions")
    p.add_argument("--stocks", type=int, default=60, help="simulated tickers")
    p.add_argument("--null", action="store_true", help="simulate a world with no planted edge")
    p.add_argument("--market", help="pickle written by `simulate` (with --source file)")
    p.add_argument("--tickers", help="comma separated tickers (live); default: largest SPY holdings")
    p.add_argument("--index", default="SPX", help="index for live data (SPX or NDX)")
    p.add_argument("--range", default="5y", help="history range for live data")
    p.add_argument("--snapshots", help="option snapshot directory to merge into live data")
    p.add_argument("--refresh", action="store_true", help="rebuild the saved live panels from the network")
    p.add_argument("--live-dir", help="directory of the saved live panels (default data/live or $ARBLAB_LIVE_DIR)")


def _add_research_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--train", type=int, default=504, help="walk-forward train sessions")
    p.add_argument("--test", type=int, default=63, help="walk-forward test sessions")
    p.add_argument("--capital", type=float, default=1e6, help="USD per key for the impact model")
    p.add_argument("--state-dir", default="state", help="directory for the trial ledger and controller state")
    p.add_argument("--no-ledger", action="store_true", help="do not persist the trial ledger")


def _legacy_live(args: argparse.Namespace) -> bool:
    """True when the live request needs the single-panel adapter path (custom tickers, NDX, snapshots)."""
    return bool(args.tickers or args.snapshots or str(args.index).upper() != "SPX")


def load_panels(args: argparse.Namespace) -> dict:
    """Panels a command asked for: {name: MarketData}, plus 'quality' for the live source.
    Synthetic and file sources give one panel named ''. Live data needs the saved panels or network."""
    if args.source == "file":
        if not args.market:
            raise SystemExit("--source file needs --market PATH")
        with open(args.market, "rb") as f:
            return {"": pickle.load(f)}
    if args.source == "live":
        from .data import adapters

        try:
            if _legacy_live(args):
                if args.tickers:
                    tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
                    weights = None
                else:
                    hold = adapters.fetch_spy_holdings().sort_values("weight", ascending=False).head(30)
                    tickers, weights = list(hold["ticker"]), hold.set_index("ticker")["weight"]
                return {"": adapters.build_market_data(tickers, index=args.index, range=args.range, weights=weights,
                                                       snapshot_dir=args.snapshots)}
            from .data import live

            panels = live.get_live_panels(refresh=bool(getattr(args, "refresh", False)), n_stocks=LIVE_DEFAULT_N,
                                          range=args.range, directory=getattr(args, "live_dir", None))
        except adapters.FetchError as e:
            raise SystemExit(f"live data unavailable: {e}. Use --source synthetic, or allow the host and retry.")
        out = {k: panels[k] for k in ("equity", "vol") if panels.get(k) is not None}
        if panels.get("quality") is not None:
            out["quality"] = panels["quality"]
        return out
    from .data.synthetic import null_market, simulate_market

    fn = null_market if args.null else simulate_market
    return {"": fn(n_days=args.days, n_stocks=args.stocks, seed=args.seed)}


def load_market(args: argparse.Namespace) -> MarketData:
    """Single panel of a request (the equity panel for the two-panel live source)."""
    panels = load_panels(args)
    return panels[""] if "" in panels else panels["equity"]


def _panel_items(panels: dict) -> list[tuple[str, MarketData]]:
    return [(k, v) for k, v in panels.items() if isinstance(v, MarketData)]


def _research(args: argparse.Namespace, panels, patterns=None) -> tuple[ResearchResult, object, list[str]]:
    """Run the pipeline on every panel with ONE shared trial ledger and merge the results.

    Returns (result, md, notes). `md` carries what the scan and the adapt replay need from the data
    (sector labels of all panels; index level and index implied vol of the first panel). `notes` lists,
    per live panel, which patterns were not run and why."""
    if isinstance(panels, MarketData):
        panels = {"": panels}
    items = _panel_items(panels)
    ledger = TrialLedger(None if args.no_ledger else str(Path(args.state_dir) / "trial_ledger.json"))
    results, labels, notes = [], [], []
    for name, md in items:
        want = patterns
        if md.meta.get("source") == "live" and md.meta.get("panel"):
            from .data import live
            from .patterns import registry

            allowed = live.live_patterns(md)
            want = [p for p in allowed if patterns is None or p in patterns]
            unmeasurable, unavailable = md.meta.get("unmeasurable") or {}, md.meta.get("unavailable") or {}
            for pat in registry():
                if pat in allowed:
                    continue
                why = (f"unmeasurable: {unmeasurable[pat]}" if pat in unmeasurable else
                       f"unavailable: {unavailable[pat]}" if pat in unavailable else
                       f"not meaningful on the {name} panel")
                notes.append(f"{name} panel skips {pat} ({why})")
            if patterns is not None and not want:
                notes.append(f"{name} panel: none of the requested patterns can run here")
                continue
        res = run_research(md, CostModel(), capital_usd=args.capital, ledger_path=ledger, train_days=args.train,
                           test_days=args.test, step=args.test, patterns=want)
        results.append(res)
        labels.append(name or str(md.meta.get("panel") or "panel"))
    if not results:
        raise SystemExit("no pattern can run on the requested data: " + "; ".join(notes))
    result = results[0] if len(results) == 1 else combine_results(results, labels)
    first = items[0][1]
    sectors = [md.sector for _, md in items if md.sector is not None]
    sector = pd.concat(sectors) if sectors else None
    if sector is not None:
        sector = sector[~sector.index.duplicated()]
    md_view = first if len(items) == 1 else SimpleNamespace(sector=sector, index_level=first.index_level,
                                                           index_iv30=first.index_iv30, meta=first.meta)
    return result, md_view, notes


def _data_header(panels: dict, res: ResearchResult, notes: list[str]) -> list[str]:
    """Lines describing the data behind a run: live data quality, skipped patterns, lookahead caveats."""
    out: list[str] = []
    if panels.get("quality") is not None:
        from .data import live

        out.append(live.format_quality(panels["quality"]))
    out += notes
    for k, v in res.skipped.items():
        out.append(f"skipped {k}: {v}")
    for c in res.meta.get("caveats") or []:
        flagged = ", ".join(res.meta.get("data_lookahead") or []) or "none evaluated"
        out.append(f"DATA LOOKAHEAD: {c}. Flagged patterns ({flagged}) are scored in the scorecard but their "
                   "candidates are refused by the scan.")
    return out


def _tier_line(counts: dict) -> str:
    return ", ".join(f"{counts.get(t, 0)} {t}" for t in TIERS) + f", {counts.get('REFUSED', 0)} refused"


def _show(df: pd.DataFrame, digits: int = 3) -> str:
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.max_rows", 200,
                           "display.float_format", lambda v: f"{v:,.{digits}f}" if abs(v) < 1e5 else f"{v:,.3g}"):
        return df.to_string()


def _pattern_table(res: ResearchResult) -> pd.DataFrame:
    cols = ["truncation_ok", "data_lookahead", "n_keys", "n_keys_traded", "oos_gross_sharpe", "oos_sharpe_raw",
            "oos_sharpe", "psr", "dsr", "net_bps_day", "max_drawdown", "pbo", "capacity_usd"]
    return res.patterns[cols] if len(res.patterns) else res.patterns


# ---------------------------------------------------------------------------------------------- commands
def cmd_simulate(args: argparse.Namespace) -> int:
    from .data.synthetic import null_market, simulate_market

    md = (null_market if args.null else simulate_market)(n_days=args.days, n_stocks=args.stocks, seed=args.seed)
    md.validate()
    out = Path(args.out or f"data/sim_seed{args.seed}{'_null' if args.null else ''}.pkl")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump(md, f)
    edges = md.meta.get("edges") or ()
    print(f"simulated {len(md.dates)} sessions x {len(md.tickers)} tickers, seed {args.seed}, "
          f"{md.dates[0].date()} to {md.dates[-1].date()}")
    print("planted edges: " + (", ".join(edges) if edges else "none (null world)"))
    for e, info in (md.meta.get("planted") or {}).items():
        tk = info.get("tickers")
        print(f"  {e}: " + (f"{len(tk)} tickers ({', '.join(list(tk)[:6])}{' ...' if len(tk) > 6 else ''})" if tk else "index level"))
    print(f"wrote {out}")
    return 0


def cmd_backtest(args: argparse.Namespace) -> int:
    panels = load_panels(args)
    res, _, notes = _research(args, panels, patterns=[args.pattern] if args.pattern else None)
    print(f"walk-forward on {res.meta['source']} data, {res.meta['n_days']} sessions, trials in ledger {res.n_trials} "
          f"(candidate trials {res.n_candidate_trials})")
    for line in _data_header(panels, res, notes):
        print(line)
    print(_show(_pattern_table(res)))
    for k, v in res.truncation.items():
        if not v:
            print(f"TRUNCATION FAILURE {k}: {v.failures[:3]}")
    if args.pattern and args.pattern in res.walk:
        print("\nfolds:")
        print(_show(res.folds.drop(columns=["pattern"])))
        print("\nlive params:", res.patterns.loc[args.pattern, "live_params"])
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        res.patterns.drop(columns=["live_params"]).to_csv(args.out)
        print(f"wrote {args.out}")
    print(DISCLAIMER)
    return 0


def cmd_scan(args: argparse.Namespace) -> int:
    panels = load_panels(args)
    res, md, notes = _research(args, panels)
    cands = scan(res, md, top_n=args.top, max_per_pattern=args.max_per_pattern, max_per_key=args.max_per_key,
                 fdr_q=args.fdr, fill=not args.no_fill)
    table = scan_table(res, md, fdr_q=args.fdr)
    counts = tier_counts(table)
    print(f"scan on {res.meta['source']} data as of {res.meta['asof']}: {len(table)} pairs evaluated, "
          f"{int(table['fdr_pass'].sum())} pass FDR at q={args.fdr} (one Benjamini-Hochberg pass over all pairs), "
          f"{res.n_trials} trials and {res.n_candidate_trials} candidate trials in the ledger")
    for line in _data_header(panels, res, notes):
        print(line)
    print(f"tiers over all evaluated pairs: {_tier_line(counts)}")
    if cands:
        listed = pd.Series([c.extra["tier"] for c in cands]).value_counts()
        print(f"listed {len(cands)}: " + ", ".join(f"{int(listed.get(t, 0))} {t}" for t in TIERS))
        f = candidates_frame(cands)
        print(_show(f.drop(columns=["rationale"]).set_index("rank")))
        if not int(listed.get("PROMOTED", 0)):
            print("NOTE: nothing is PROMOTED. No pair passes both the FDR step and the Deflated Sharpe gate.")
        if int(listed.get("BELOW_COST", 0)):
            print(f"NOTE: {int(listed.get('BELOW_COST', 0))} of the listed pairs are BELOW_COST: their expected net "
                  "edge is not positive. They fill the table and are not tradable.")
        if cands[0].extra["shortfall"]:
            print(f"NOTE: only {len(cands)} of {args.top} requested could be listed.")
        print()
        for c in cands:
            print(f"{c.rank:>2}. {c.rationale}")
    else:
        print("no candidate to list")
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.suffix == ".json":
            out.write_text(json.dumps({"asof": res.meta["asof"], "source": res.meta["source"],
                                       "n_evaluated": len(table), "n_trials": res.n_trials,
                                       "n_candidate_trials": res.n_candidate_trials, "tier_counts": counts,
                                       "notes": notes, "caveats": res.meta.get("caveats") or [],
                                       "candidates": [asdict(c) for c in cands]}, indent=1, default=str))
        else:
            out.write_text("# Candidates\n\n> " + DISCLAIMER + "\n\nTiers over all evaluated pairs: "
                           + _tier_line(counts) + ".\n\n"
                           + (md_table(candidates_frame(cands).drop(columns=["rationale"]), index=False) if cands else "")
                           + "\n\n" + "\n".join(f"{c.rank}. {c.rationale}" for c in cands) + "\n")
        print(f"wrote {out}")
    print(DISCLAIMER)
    return 0


def cmd_adapt(args: argparse.Namespace) -> int:
    panels = load_panels(args)
    res, md, notes = _research(args, panels)
    for line in _data_header(panels, res, notes):
        print(line)
    state = Path(args.state_dir) / "controller.json"
    ad = run_adapt(res, md, state, reset=args.reset)
    print(f"adapt replay: {ad.n_steps} steps" + (" (resumed from saved state)" if ad.resumed else ""))
    print("\nlifecycle:")
    print(_show(ad.lifecycle))
    if len(ad.transitions):
        print("\ntransitions:")
        print(_show(ad.transitions))
    if len(ad.adaptive):
        print("\nadaptive vs equal weight (net, full history; adaptive is also net of reallocation cost):")
        print(_show(ad.performance(), 4))
    print(f"\nstate written to {ad.state_path}; decision log {ad.log_path}; returns {ad.returns_path}")
    print(DISCLAIMER)
    return 0


def cmd_collect(args: argparse.Namespace) -> int:
    from .data import snapshots

    tickers = [t.strip() for t in args.tickers.split(",") if t.strip()]
    df = snapshots.collect(tickers, rate=args.rate, directory=args.dir, save=not args.dry_run)
    print(_show(df, 4))
    ok = int((df["error"] == "").sum())
    print(f"{ok} of {len(df)} tickers collected; rate {df.attrs.get('rate'):.4f} ({df.attrs.get('rate_source')}); "
          f"saved to {df.attrs.get('path')}")
    if ok == 0:
        print("nothing collected: the option chain host is unreachable or returned no usable chain")
        return 1
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    panels = load_panels(args)
    res, md, notes = _research(args, panels)
    cands = scan(res, md, top_n=args.top, fill=True)
    ad = run_adapt(res, md, Path(args.state_dir) / "report_replay.json", reset=True)
    null = None
    if args.null_seeds > 0:
        from .data.synthetic import null_market

        rows = []
        for s in range(args.null_seeds):
            nres = run_research(null_market(n_days=args.days, n_stocks=args.stocks, seed=1000 + s), CostModel(),
                                capital_usd=args.capital, train_days=args.train, test_days=args.test, step=args.test)
            t = scan_table(nres)
            rows.append({"seed": 1000 + s, "evaluated": len(t), "fdr_pass": int(t["fdr_pass"].sum()),
                         "promoted": int(t["promoted"].sum())})
        null = null_calibration(rows)
    out = Path(args.out or f"reports/report_{res.meta['source']}_{res.meta['asof']}.md")
    write_report(out, render_report(res, cands, ad, null, notes=_data_header(panels, res, notes)))
    print(f"wrote {out} ({len(cands)} candidates, {len(res.patterns)} patterns)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="arblab", description="Index-Arb Lab: research and paper trading only.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("simulate", help="simulate a market (planted edges or --null) and save it")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--days", type=int, default=1500)
    p.add_argument("--stocks", type=int, default=60)
    p.add_argument("--null", action="store_true")
    p.add_argument("--out")
    p.set_defaults(fn=cmd_simulate)

    p = sub.add_parser("scan", help="rank (ticker, pattern) pairs and print the top candidates")
    _add_data_args(p)
    _add_research_args(p)
    p.add_argument("--top", type=int, default=20)
    p.add_argument("--max-per-pattern", type=int, default=5)
    p.add_argument("--max-per-key", type=int, default=2)
    p.add_argument("--fdr", type=float, default=0.10)
    p.add_argument("--no-fill", action="store_true",
                   help="list only pairs with a positive net expectancy (do not fill with BELOW_COST pairs)")
    p.add_argument("--out", help="write candidates to a .json or .md file")
    p.set_defaults(fn=cmd_scan)

    p = sub.add_parser("backtest", help="walk-forward scorecard of every pattern (or one)")
    _add_data_args(p)
    _add_research_args(p)
    p.add_argument("--pattern")
    p.add_argument("--out", help="write the scorecard as csv")
    p.set_defaults(fn=cmd_backtest)

    p = sub.add_parser("adapt", help="replay the self-adaptation loop and persist its state")
    _add_data_args(p)
    _add_research_args(p)
    p.add_argument("--reset", action="store_true", help="discard saved controller state first")
    p.set_defaults(fn=cmd_adapt)

    p = sub.add_parser("collect", help="snapshot option metrics from free delayed chains")
    p.add_argument("--tickers", required=True, help="comma separated, e.g. AAPL,MSFT,SPX")
    p.add_argument("--dir", help="snapshot directory (default data/snapshots or $ARBLAB_SNAPSHOTS)")
    p.add_argument("--rate", type=float, help="continuous annual rate; default: fetch ^IRX")
    p.add_argument("--dry-run", action="store_true", help="do not write the snapshot")
    p.set_defaults(fn=cmd_collect)

    p = sub.add_parser("report", help="write a self-contained markdown report under reports/")
    _add_data_args(p)
    _add_research_args(p)
    p.add_argument("--top", type=int, default=20)
    p.add_argument("--null-seeds", type=int, default=2, help="null worlds to run for false-discovery calibration")
    p.add_argument("--out")
    p.set_defaults(fn=cmd_report)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entry point. Returns the process exit code."""
    args = build_parser().parse_args(argv)
    np.seterr(all="ignore")
    return int(args.fn(args))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
