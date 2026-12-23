# Live candidates, as of the 2026-12-21 close

Research output from walk-forward backtests on about 5 years of free daily data (1,253 sessions, 2021-12-23 to 2026-12-21, 749 of them out of sample). Not investment advice. No profit is implied, expected or claimed. Generated 2026-12-23 from `data/live/panels.pkl`; companion files: `live_candidates.csv` (the same 20 rows with every check), `live_candidates.json`, `live_candidates.md`, `live_report.md`.

## (a) Verdict

The lab lists 20 candidates and none of them is tradable evidence: 0 PROMOTED, 20 WATCH, 0 BELOW_COST. Across all 183 evaluated pairs the count is 0 PROMOTED, 40 WATCH, 136 BELOW_COST and 7 refused for static-weight lookahead; no pair passes the FDR step at q = 0.10 and the highest Deflated Sharpe in the list is 0.22 against a gate of 0.90. WATCH only means the pair's own net mean was positive out of sample. All 20 are one pattern (lead_lag), their shrunk expected edge is the same 0.31 bps per active day because the lab finds no between-name variation it can separate from noise, the ungated lead_lag book lost money net (Sharpe -0.24) and the gated book did too (-0.34). An independent recompute from the cached panels reproduces the per-name series to rounding, and the stress checks cut the list further: 2 stay WATCH, 6 are downgraded to WATCH_WEAK and 12 to NOISE_LIKELY. For 16 of 20 the net result is zero or negative once the best three days are removed, 9 earned at least half of their total in the four sessions around the 2026-11-20 selloff, the 11 technology names are one correlated bet (median pairwise correlation 0.71), and a placebo signal produces WATCH-grade names at a similar rate. Treat the table as a measurement queue. None of it is a trade.

## (b) Ranked table

Direction and signal z are as of the 2026-12-21 close and describe a position for the 2026-12-22 session. That session has passed and the panel has no bar for it, so every direction below is expired and shown for information only. "Short" means short stock against a long index future, "long" the reverse. Expected net is the empirical-Bayes shrunk mean per active day. Net Sharpe is the per-name series over all 749 OOS sessions. Capacity is the capital at which the 95th percentile trading day uses 2% of ADV.

| Rank | Ticker | Pattern | Lab tier | After review | Direction now | Signal z | Exp net bps/day (shrunk) | Net Sharpe (OOS) | PSR | DSR | Capacity USD | Active days | Flags | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | TXN | lead_lag | WATCH | WATCH | short | -0.57 | 0.31 | 0.75 | 0.90 | 0.03 | 18.4m | 80 | none | D B |
| 2 | INTC | lead_lag | WATCH | NOISE_LIKELY | short | -0.57 | 0.31 | 0.41 | 0.75 | 0.01 | 61.8m | 61 | O K E | D B |
| 3 | KLAC | lead_lag | WATCH | WATCH_WEAK | short | -0.57 | 0.31 | 0.69 | 0.92 | 0.01 | 7.8m | 70 | K | D B |
| 4 | ADI | lead_lag | WATCH | WATCH | short | -0.57 | 0.31 | 0.52 | 0.80 | 0.01 | 10.9m | 77 | none | D B |
| 5 | NVDA | lead_lag | WATCH | NOISE_LIKELY | short | -0.57 | 0.31 | 0.60 | 0.87 | 0.01 | 271.3m | 19 | T K E | B |
| 6 | MRVL | lead_lag | WATCH | WATCH_WEAK | short | -0.57 | 0.31 | 0.45 | 0.79 | 0.00 | 13.3m | 65 | K E | D B |
| 7 | PM | lead_lag | WATCH | WATCH_WEAK | long | +0.57 | 0.31 | 0.89 | 0.95 | 0.03 | 9.1m | 39 | H | B |
| 8 | QCOM | lead_lag | WATCH | NOISE_LIKELY | short | -0.57 | 0.31 | 0.23 | 0.65 | 0.00 | 22.1m | 52 | H O C K | B |
| 9 | MU | lead_lag | WATCH | NOISE_LIKELY | short | -0.57 | 0.31 | 0.14 | 0.60 | 0.00 | 25.8m | 62 | H K E | D B |
| 10 | MO | lead_lag | WATCH | WATCH_WEAK | long | +0.57 | 0.31 | 0.45 | 0.76 | 0.01 | 6.6m | 65 | H K | B |
| 11 | CME | lead_lag | WATCH | NOISE_LIKELY | long | +0.57 | 0.31 | 0.23 | 0.65 | 0.00 | 9.9m | 85 | H C K E | D B |
| 12 | APH | lead_lag | WATCH | NOISE_LIKELY | short | -0.57 | 0.31 | 0.30 | 0.71 | 0.00 | 7.3m | 67 | H R C K | none |
| 13 | AMAT | lead_lag | WATCH | NOISE_LIKELY | short | -0.57 | 0.31 | 0.19 | 0.63 | 0.00 | 14.9m | 55 | H C K E | D B |
| 14 | PG | lead_lag | WATCH | WATCH_WEAK | long | +0.57 | 0.31 | 0.34 | 0.72 | 0.00 | 17.3m | 31 | O K | D B |
| 15 | LRCX | lead_lag | WATCH | NOISE_LIKELY | short | -0.57 | 0.31 | 0.17 | 0.61 | 0.00 | 12.2m | 58 | H C K E | B |
| 16 | MCK | lead_lag | WATCH | NOISE_LIKELY | long | +0.57 | 0.31 | 0.23 | 0.66 | 0.00 | 8.0m | 37 | H K | D B |
| 17 | UNP | lead_lag | WATCH | NOISE_LIKELY | long | +0.57 | 0.31 | 0.13 | 0.58 | 0.00 | 15.1m | 28 | T O K E | B |
| 18 | PFE | lead_lag | WATCH | NOISE_LIKELY | long | +0.57 | 0.31 | 0.03 | 0.52 | 0.00 | 17.0m | 11 | T O C K | B |
| 19 | CB | lead_lag | WATCH | NOISE_LIKELY | long | +0.57 | 0.31 | 0.39 | 0.75 | 0.00 | 5.9m | 14 | T O K E | B |
| 20 | WMT | lead_lag | WATCH | WATCH_WEAK | flat | +0.00 | 0.31 | 1.44 | 1.00 | 0.22 | 17.9m | 51 | O R | B |

Flags (each one counts toward a downgrade):

| Flag | Rule | Count |
|---|---|---|
| T | Thin: fewer than 30 active OOS days, so no p-value | 4 |
| H | Split half: mean net at or below zero in one half of the OOS window | 9 |
| O | One-sided: fewer than 5 active days in one half, evidence from one period only | 7 |
| R | Recent: net at or below zero, or no active day, in the last 250 sessions | 2 |
| C | Cost fragile: costs are 40% or more of gross, so doubling costs removes two thirds or more of the net | 6 |
| K | Concentrated: net at or below zero without the best 3 days | 16 |
| E | Event: half or more of total net earned from 2026-11-19 to 2026-11-24 | 9 |

After review: no flag keeps WATCH, 1 or 2 flags give WATCH_WEAK, 3 or more flags (or a net at or below zero without the single best day) give NOISE_LIKELY. The lab tier is never overwritten. Notes do not count toward a downgrade: D = net at or below zero when the fill is delayed by one session (10 of 20), B = hedge beta today outside 0.3 to 2.0 (19 of 20).

### Recomputed numbers behind the flags

Own implementation of the pattern, costs, fold selection and switch costs in a scratch script; it matches the package per-name OOS net series to 2e-16 and the cost doubling matches `CostModel().scaled(2.0)` exactly.

| Rank | Ticker | Net Sharpe | Active days | Cost share of gross | H1 days / bps per day | H2 days / bps per day | Last 250: days / net bps | Net bps/day at 2x cost | Sharpe at 2x cost | Net bps ex best 3 days | Nov 2026 window share | Net bps, 1 session delay | Hedge beta now |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | TXN | 0.75 | 80 | 18% | 61 / 17.0 | 19 / 4.3 | 12 / 239 | 11.0 | 0.60 | 257 | 0% | -1633 | 2.01 |
| 2 | INTC | 0.41 | 61 | 16% | 0 / n/a | 61 / 21.1 | 61 / 1289 | 17.2 | 0.33 | -274 | 89% | -1787 | 3.20 |
| 3 | KLAC | 0.69 | 70 | 17% | 49 / 23.2 | 21 / 45.1 | 21 / 946 | 23.7 | 0.55 | -160 | 35% | -251 | 2.68 |
| 4 | ADI | 0.52 | 77 | 30% | 63 / 6.3 | 14 / 17.7 | 12 / 425 | 4.8 | 0.30 | 12 | 0% | -1094 | 2.10 |
| 5 | NVDA | 0.60 | 19 | 8% | 5 / 4.4 | 14 / 41.3 | 14 / 578 | 29.0 | 0.55 | -121 | 74% | 441 | 2.87 |
| 6 | MRVL | 0.45 | 65 | 23% | 35 / 6.8 | 30 / 27.8 | 28 / 958 | 11.6 | 0.31 | -609 | 59% | -1563 | 3.46 |
| 7 | PM | 0.89 | 39 | 13% | 12 / -20.8 | 27 / 35.4 | 12 / 546 | 15.4 | 0.76 | 150 | 39% | 293 | 0.05 |
| 8 | QCOM | 0.23 | 52 | 40% | 49 / -4.2 | 3 / 157.3 | 3 / 472 | 1.7 | 0.07 | -400 | 0% | 373 | 2.08 |
| 9 | MU | 0.14 | 62 | 36% | 23 / -23.5 | 39 / 26.1 | 35 / 1304 | 3.3 | 0.06 | -2091 | 212% | -141 | 3.14 |
| 10 | MO | 0.45 | 65 | 24% | 35 / -1.2 | 30 / 21.3 | 30 / 639 | 6.2 | 0.31 | -138 | 30% | 112 | -0.21 |
| 11 | CME | 0.23 | 85 | 45% | 6 / -44.5 | 79 / 6.9 | 48 / 422 | 0.6 | 0.04 | -239 | 61% | -579 | -0.15 |
| 12 | APH | 0.30 | 67 | 48% | 62 / 9.4 | 5 / -36.3 | 5 / -181 | 0.5 | 0.03 | -518 | 0% | 843 | 1.96 |
| 13 | AMAT | 0.19 | 55 | 43% | 26 / -3.3 | 29 / 13.9 | 26 / 388 | 1.4 | 0.05 | -894 | 172% | -278 | 2.91 |
| 14 | PG | 0.34 | 31 | 26% | 0 / n/a | 31 / 6.3 | 31 / 194 | 4.1 | 0.22 | -197 | 13% | -294 | 0.01 |
| 15 | LRCX | 0.17 | 58 | 43% | 7 / -81.0 | 51 / 19.0 | 51 / 967 | 1.8 | 0.04 | -999 | 138% | 167 | 3.06 |
| 16 | MCK | 0.23 | 37 | 35% | 25 / -3.8 | 12 / 24.2 | 12 / 290 | 2.5 | 0.11 | -458 | 0% | -54 | -0.15 |
| 17 | UNP | 0.13 | 28 | 38% | 0 / n/a | 28 / 4.5 | 28 / 126 | 1.7 | 0.05 | -298 | 109% | 110 | 0.28 |
| 18 | PFE | 0.03 | 11 | 71% | 0 / n/a | 11 / 0.8 | 11 / 9 | -1.2 | -0.05 | -180 | 0% | 42 | 0.17 |
| 19 | CB | 0.39 | 14 | 17% | 0 / n/a | 14 / 11.7 | 14 / 164 | 9.3 | 0.31 | -172 | 96% | 121 | -0.14 |
| 20 | WMT | 1.44 | 51 | 10% | 49 / 19.8 | 2 / 3.1 | 0 / 0 | 17.1 | 1.29 | 496 | 0% | 599 | 0.06 |

### Data artifact checks

| Check | Result | Consequence |
|---|---|---|
| Daily moves above 35% | 3 in the panel: NFLX 2022-04-20 (-35.1%), APP 2024-11-07 (+46.3%), ORCL 2025-09-10 (+35.9%). Each came on several times normal dollar volume with no reversal, so they read as earnings gaps, not split errors or bad ticks. None is a listed name and none falls on an active day of a listed name | No candidate changed |
| V-shaped moves | NVDA -14.0% on 2026-11-20 then +31.5% on 2026-11-23, with MU, STX, WDC, AMD, AVGO and the index (-3.7%, +4.7%) moving the same way on about double the recent NVDA dollar volume. Sector event, not a bad tick. It still drives the semiconductor candidates | Flag E on 9 names |
| Static index weights | lead_lag reads no weights, so no listed pair is affected. The 7 pairs that do (dispersion x5, implied_corr_timing, sparse_basket_arb) are refused by the scan and stay out | 7 refused, not listed |
| Survivorship | The universe is today's 99 largest SPY names. Beta-hedged drift of the listed names is positive (median about 6 bps a day) while their positions were mostly net short, so the bias worked against these candidates rather than for them | Noted, no flag |
| Synthetic future | Hedge costs are charged: the future leg costs 0.5 to 80 bps per name over the OOS window (1% to 34% of each name's cost). Adding 3 bps a day of iid basis noise to the hedge moves no per-name Sharpe by more than 0.03 | No flag |
| Hedge size | The regression beta used for the hedge is 2.0 to 3.5 on the 11 technology names and within 0.3 of zero on the 8 defensive longs. The short legs are mostly an index position and the long legs are close to unhedged, which is not the relative-value trade the brief asks for | Note B on 19 names |
| Same-close fill | The signal uses the index return through the close and fills at that same close. With a one-session delay 10 of 20 names lose money, including TXN and ADI | Note D on 10 names |
| Vol index staleness | The 5 single-name vol indices (AAPL, AMZN, GOOGL, GS, IBM) have no forward-filled cell, no run of unchanged prints longer than 1 day and 0.2% to 0.7% unchanged days (VIX 0.4%). No vol-panel pair is listed: vrp_index_hedged is BELOW_COST on all 5 and the other two patterns are refused | No candidate affected |
| Placebo | Replacing the index shock with one that is 2, 5, 10 or 21 sessions stale leaves 33% to 45% of evaluated names with a positive own mean and PSR above 0.5 (real signal: 40 of 72, 56%) and produces single-name PSR values of 0.97 to 0.999. WMT's PSR of 0.999 is inside that range | WATCH is noise-compatible |
| Multiple testing | WMT has the lowest p-value of all 183 pairs (0.006). The smallest of 183 uniform p-values is expected near 0.005 | WMT is what chance delivers |
| Clustering | 11 of 20 are technology (10 semiconductor names plus APH); net returns on jointly active days correlate 0.56 on average (median 0.71). An equal-weight book of the 11 keeps 327 of 788 bps without the Nov 2026 window | Treat as one bet |

## (c) Per-pattern live summary

Net of modeled costs at 1m USD per key, 749 OOS sessions, 12 folds. Gated = keys that pass the universe gate on the train window; raw = every key. Trials = parameter sets counted in the ledger; candidate trials = parameter sets times keys evaluated (used to deflate per-key Sharpe). Raw at 2x costs reruns the walk-forward with `CostModel().scaled(2.0)`, so the chosen configs can differ from the 1x run.

| Pattern | Panel | Net Sharpe gated | Net Sharpe raw | Raw at 2x costs | Gross Sharpe | DSR (gated) | PBO | Trials | Candidate trials | Keys evaluated / traded after gate | Scan tiers | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lead_lag | equity | -0.34 | -0.24 | -0.35 | 0.21 | 0.005 | 0.56 | 5 | 360 | 72 / 12 | 32 BELOW_COST, 40 WATCH | All 20 listed names; book loses net |
| residual_reversion | equity | 0.00 | -0.63 | -1.22 | -0.31 | 0.018 | 0.44 | 5 | 495 | 99 / 0 | 99 BELOW_COST | No key passes the gate; raw book loses net |
| sparse_basket_arb | equity | -0.23 | 0.29 | 0.48 | 0.40 | 0.006 | 0.31 | 6 | 6 | 1 / 1 | 1 REFUSED | Refused: static weights |
| vrp_index_hedged | vol | -0.40 | -0.45 | -0.71 | 0.11 | 0.002 | 0.35 | 5 | 25 | 5 / 2 | 5 BELOW_COST | Below cost on all 5 names |
| dispersion | vol | 0.08 | 0.08 | -0.79 | 0.88 | 0.026 | 0.74 | 5 | 25 | 5 / 5 | 5 REFUSED | Refused: static weights; 5 names only |
| implied_corr_timing | vol | 0.09 | 0.12 | -0.90 | 1.14 | 0.026 | 0.22 | 5 | 5 | 1 / 1 | 1 REFUSED | Refused: static weights; 5 names only |

Ledger totals: 31 trials, 916 candidate trials. No pattern book clears the Deflated Sharpe gate (best 0.026 against 0.90). The residual_reversion gated book is flat because the gate selected no key in any fold, so its 0.00 is an absence of trades, not a result. The adapt replay ran 749 steps and left all six books in INCUBATE with zero capital; the adaptive book stayed in cash (equal weight: net Sharpe -0.24, max drawdown 10.4%).

## (d) What free daily data could not measure

| # | Pattern | Why not measured | Data that unlocks it |
|---|---|---|---|
| 1 | cash_futures_basis | The free ES daily bar closes later than the 16:00 ET cash close; the measured daily basis has a 92 bps standard deviation and is timing noise. The panel carries a synthetic fair-value future, so the pattern has no signal | Synchronized intraday quotes for the future, the ETF or basket and the cash index, plus a financing-spread series (SOFR and implied roll financing) |
| 2 | etf_nav_premium | No history of published NAV; the panel sets NAV equal to price | Intraday ETF quotes against intraday indicative NAV, plus official daily NAV history, for sector, thematic and single-country funds |
| 3 | sparse_basket_arb | Runs, but on today's SPY weights held constant back in time (lookahead), so its pair is refused | Point-in-time index weights and membership; archive the SPY holdings file daily from now |
| 4 | index_rebalance | No feed of adds and deletes with announce and effective dates | Index event calendar (S&P, Nasdaq-100, Russell) with announce date, effective date, add type and index-fund demand |
| 7, 8 | dispersion, implied_corr_timing | Only 5 single-name vol indices exist, which is not the index implied correlation, and the weights are static | Daily option chains for 50 or more constituents and the index, with history, plus point-in-time weights |
| 9 | vrp_index_hedged | Measured on 5 names only, from vol indices that are not tradable instruments | Option chains with real strikes, spreads in vol points and an earnings calendar |
| 10 | parity_borrow | No implied forward; needs call and put quotes at the same strike | Synchronous option chains and stock quotes, broker borrow fees, dividend schedule |
| 11 | earnings_vol_rv | No earnings calendar with history, no chain | Earnings dates with timing (before or after the close) and chains for the bracketing expiry |
| 12 | skew_rv | No 25 delta skew history | Option chains with wings for single names and the index |
| 5, 6 | residual_reversion, lead_lag | Measured, with limits: survivorship-selected universe, synthetic future, same-close fill assumption, no borrow fees | Point-in-time universe, real futures closes at 16:00, a 15:50 index snapshot to test a realistic MOC decision, broker borrow rates |

Free option data has no history. `python -m arblab collect` accrues one snapshot per day, so patterns 7 to 12 need a few hundred days of collection or a purchased history before any of them can be ranked.

## (e) Market state as of 2026-12-21

| Measure | Last | Context from the panel |
|---|---|---|
| Regime detector | stressed | Stress score 0.77 against a 0.75 threshold. Crisis from 2026-11-23 to 2026-12-01, stressed since 2026-12-02. Last 250 sessions: 149 normal, 70 calm, 25 stressed, 6 crisis |
| S&P 500 | 7,349.16 | +6.3% over 20 sessions, 6.0% below the 1 year high; 20 day realized vol 26.6% |
| VIX | 17.00 | 43rd percentile of 5 years; peak 35.89 on 2026-11-20. Implied is now 9.6 points below 20 day realized |
| VIX3M | 19.89 | 48th percentile |
| VIX3M / VIX | 1.17 | Contango, 73rd percentile. Inverted on 10 of the last 60 sessions, last on 2026-12-10 |
| VIX9D | 14.83 | 0.87 of VIX; 60 day range 11.3 to 40.7 |
| DSPX | 34.43 | 60th percentile of its 648 sessions of history, 24th percentile of the last year; 60 day range 34.4 to 43.2 and falling |
| SKEW | 150.70 | 81st percentile; up from 135.6 on 2026-12-15 |
| VVIX | 87.38 | 26th percentile; 60 day high 138.0 |
| 13 week bill | 4.39% | Continuous rate used for carry |

Reading: the market is a month past a volatility shock (index -3.7% on 2026-11-20, semiconductors -12% to -14%, then a +4.7% rebound). Implied vol has normalized faster than realized, the term structure is back in contango, tail pricing (SKEW) is elevated. The listed lead_lag names earned 114% of their combined net on the 77 OOS sessions that followed a stressed or crisis close (10% of sessions) and lost money in calm ones, so the list is a picture of this episode more than of a standing edge.

Cross-reference with `docs/market_context.md` (dated 2026-12-23):

| Topic | Brief says | Panel shows | Status |
|---|---|---|---|
| lead_lag (6) | Headwind at daily bars, expect near zero net | Raw book net Sharpe -0.24, gross +0.21; fails a one-session delay | Agrees |
| residual_reversion (5) | Tailwind from low correlation | Raw book net Sharpe -0.63, gross -0.31; no key passes the gate at 1m USD per key | Not supported by this data |
| Correlation shocks | Three shocks since 2024 (Aug 2024, Apr 2025, Mar 2026); COR1M near record lows in autumn 2026; no December print found | A fourth shock in November 2026 (VIX 35.9) that the brief does not mention | Brief is stale on this point; pull COR1M before using sections 2, 7 and 8 |
| Dispersion level | COR1M at 6 to 8 through autumn 2026 (10th percentile) | No COR1M in the panel; DSPX 34.4, mid range and down from 43.2 | Not directly comparable; pull COR1M |
| Policy rate | Target range 4.00% to 4.25% after the 2026-12-09 hike | 13 week bill at 4.39% (continuous) | Close; the bill sits above the cited range, re-check the rate input |
| Close prints | Lead-lag signals should be tested with and without the final bar | Not testable on daily bars; the delay test above is the nearest proxy and fails | Open |
| Static holdings | SSGA file has current weights only; archive daily | Weights are one snapshot; 7 pairs refused for it | Agrees |

## (f) Next steps toward a paper-trading decision

The lifecycle gates are: INCUBATE to PAPER needs a Deflated Sharpe probability of 0.90 on at least 250 observations and PBO at or below 0.35, evaluated every 21 observations with each look counted as a trial; PAPER to LIVE needs 40 clean paper days and realized costs within 1.5x of the model. Where the candidates stand today:

| Gate input | Requirement | lead_lag today |
|---|---|---|
| Observations | 250 or more | Book has 749 OOS sessions; single names have 11 to 85 active days and add about 19 a year, so a single name needs over a decade to reach 250. The gate has to be run on a book |
| Deflated Sharpe probability | 0.90 or more | 0.005 for the gated book. With 31 trials plus looks, a book needs an annualized net Sharpe of about 3.5 over 250 sessions or about 2.1 over 749 to pass; the raw book is at -0.24 |
| PBO | 0.35 or less | 0.56 on the full sample, 0.26 on the pre-OOS sample |
| Paper days and cost ratio | 40 days, ratio 1.5 or less | Not started; no fills exist |

Steps, in order:

1. Freeze the test. Register one book today: the 2 WATCH and 6 WATCH_WEAK names (TXN, ADI, KLAC, MRVL, PM, MO, PG, WMT), live config (window 120, t_min 2.0, entry 0.75, exit 0.25), equal capital. One trial, no re-selection of names or parameters. Keep the 12 NOISE_LIKELY names in a shadow book for comparison only.
2. Accrue forward evidence. Refresh the panel and run `scan --source live` after every close, and log the signal before the next session. The panel is already one session behind (no 2026-12-22 bar), so nothing here is a live signal. Forward days are the only observations that are free of the selection made in this document.
3. Fix execution realism before trusting any fill. Capture the index return at 15:50 ET and test a signal formed then and filled in the closing auction. If the edge needs the 16:00 print it cannot be traded and the pattern should be retired on live data.
4. Fix the hedge. Cap the hedge beta (for example at 2.0), floor it for the defensive names, or hedge with a sector ETF, then rerun. Each variant is a new trial and goes in the ledger. A candidate whose result depends on a 3x index hedge is an index trade.
5. Run the gate on the frozen book every 21 observations. Promotion to PAPER needs the numbers in the table above. Kill rules, set now: drop a name after 60 new active days with a forward net mean at or below zero; retire the book if its forward 250 session net Sharpe is below zero or if costs run above 1.5x the model.
6. If the book reaches PAPER, record paper fills against the modeled cost and feed them to `CostModel.recalibrate`. Forty clean days and a cost ratio at or below 1.5 are the conditions for LIVE.
7. Unlock the other 10 patterns in parallel: start `python -m arblab collect` daily for option snapshots, archive the SPY holdings file daily for point-in-time weights, and source an index event calendar and synchronized intraday quotes (section d). On current evidence these are more likely to produce a candidate than further work on lead_lag.

This document is research output from backtests on about 5 years of daily data. It is not investment advice and it implies no profit.
